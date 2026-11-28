"""Retrieval over our own posts (Lab 3): posts_clean -> chunks -> embeddings -> pgvector.

All settings come from configs/rag.yaml. The corpus, chunking and embedding sections
hash into `index_version`; every chunk row carries it, so an index built with other
settings never mixes with the one being evaluated or served.

    uv run --env-file .env python -m tse_dzhynsa_bot.rag build          # make index
    uv run --env-file .env python -m tse_dzhynsa_bot.rag search "питання" --k 5

Search is exact (cosine distance over all rows of one index_version, no ANN index):
a few tens of thousands of 384-dim vectors scan in well under a second, and the
evaluation metrics do not depend on an approximate index.
"""

import argparse
import hashlib
import json
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sqlalchemy import text
from sqlalchemy.engine import Engine

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "rag.yaml"
INDEX_SECTIONS = ("corpus", "chunking", "embedding")

DDL = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS rag_chunks (
    index_version TEXT NOT NULL, chunk_id TEXT NOT NULL, channel TEXT NOT NULL,
    post_id BIGINT NOT NULL, day DATE NOT NULL, chunk_no INT NOT NULL, text TEXT NOT NULL,
    embedding vector NOT NULL, PRIMARY KEY (index_version, chunk_id)
);
CREATE TABLE IF NOT EXISTS rag_indexes (
    index_version TEXT PRIMARY KEY, config JSONB NOT NULL, n_posts INT NOT NULL,
    n_chunks INT NOT NULL, data_until DATE, built_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""


def load_config(path: Path = DEFAULT_CONFIG) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def index_version(cfg: dict) -> str:
    """Hash of everything that changes the index content (not top_k, not the LLM)."""
    part = {k: cfg[k] for k in INDEX_SECTIONS}
    blob = json.dumps(part, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def chunk_text(body: str, size: int, overlap: int) -> list[str]:
    """Fixed character windows; neighbours share `overlap` characters."""
    if size <= overlap:
        raise ValueError("chunk_size must be larger than overlap")
    body = body.strip()
    if len(body) <= size:
        return [body] if body else []
    chunks, start = [], 0
    while True:
        chunks.append(body[start : start + size])
        if start + size >= len(body):
            return chunks
        start += size - overlap


def chunk_posts(posts: pd.DataFrame, size: int, overlap: int) -> pd.DataFrame:
    rows = []
    for p in posts.itertuples(index=False):
        for n, piece in enumerate(chunk_text(p.text_clean, size, overlap)):
            rows.append(
                {
                    "chunk_id": f"{p.channel}:{p.id}:{n}",
                    "channel": p.channel,
                    "post_id": int(p.id),
                    "day": p.day,
                    "chunk_no": n,
                    "text": piece,
                }
            )
    cols = ["chunk_id", "channel", "post_id", "day", "chunk_no", "text"]
    return pd.DataFrame(rows, columns=cols)


def to_pgvector(vec: np.ndarray) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"


class Embedder:
    """multilingual-e5 as ONNX + tokenizers (no torch, same runtime as the XLM-R model).

    e5 expects "query: " before questions and "passage: " before documents.
    Sentence vector = mean of token states over the attention mask, L2-normalised.
    """

    def __init__(self, cfg: dict):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        e = cfg["embedding"]
        self.model_name = e["model"]
        get = lambda f: hf_hub_download(e["model"], f, revision=e.get("revision", "main"))  # noqa: E731
        self.tokenizer = Tokenizer.from_file(get("tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=e["max_length"])
        pad_id = self.tokenizer.token_to_id("<pad>") or 0
        self.tokenizer.enable_padding(pad_id=pad_id, pad_token="<pad>")
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            get(e["onnx_file"]), opts, providers=["CPUExecutionProvider"]
        )
        self.input_names = {i.name for i in self.session.get_inputs()}
        self.batch_size = e["batch_size"]

    def _embed(self, texts: list[str], progress: bool = False) -> np.ndarray:
        # batches of similar length: a short post is not padded to the longest one,
        # which is most of the CPU time on Telegram posts (lengths vary 40..4000 chars)
        order = np.argsort([len(t) for t in texts], kind="stable")
        out: np.ndarray | None = None
        t0, n_batches = time.perf_counter(), max(1, -(-len(texts) // self.batch_size))
        for b, i in enumerate(range(0, len(texts), self.batch_size), 1):
            idx = order[i : i + self.batch_size]
            enc = self.tokenizer.encode_batch([texts[j] for j in idx])
            ids = np.array([x.ids for x in enc], dtype=np.int64)
            mask = np.array([x.attention_mask for x in enc], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.input_names:
                feed["token_type_ids"] = np.zeros_like(ids)
            states = self.session.run(None, feed)[0]  # (batch, tokens, dim)
            m = mask[..., None].astype(np.float32)
            vec = (states * m).sum(axis=1) / np.clip(m.sum(axis=1), 1e-9, None)
            if out is None:
                out = np.zeros((len(texts), vec.shape[1]), dtype=np.float32)
            out[idx] = vec / np.linalg.norm(vec, axis=1, keepdims=True)
            if progress and (b % 20 == 0 or b == n_batches):
                done, spent = min(i + self.batch_size, len(texts)), time.perf_counter() - t0
                eta = spent / done * (len(texts) - done)
                print(
                    f"  embedded {done}/{len(texts)}  {done / spent:.0f}/s  eta {eta / 60:.1f} min"
                )
        return out if out is not None else np.zeros((0, 0), dtype=np.float32)

    def passages(self, texts: list[str], progress: bool = False) -> np.ndarray:
        return self._embed([f"passage: {t}" for t in texts], progress)

    def query(self, question: str) -> np.ndarray:
        return self._embed([f"query: {question}"])[0]


def read_corpus(eng: Engine, cfg: dict, limit: int | None = None) -> pd.DataFrame:
    c = cfg["corpus"]
    q = (
        f"SELECT channel, id, day, text_clean FROM {c['table']} "
        "WHERE day >= :since AND (CAST(:until AS date) IS NULL OR day <= :until) "
        "AND length(text_clean) >= :min_chars ORDER BY day, channel, id"
    )
    if limit:
        q += f" LIMIT {int(limit)}"
    params = {"since": c["since"], "until": c.get("until"), "min_chars": c["min_chars"]}
    return pd.read_sql(text(q), eng, params=params)


def build(eng: Engine, cfg: dict, limit: int | None = None) -> dict:
    """Rebuild one index_version from the warehouse: delete its rows, insert all again."""
    version = index_version(cfg)
    posts = read_corpus(eng, cfg, limit)
    chunks = chunk_posts(posts, cfg["chunking"]["chunk_size"], cfg["chunking"]["overlap"])
    print(f"index {version}: {len(posts)} posts -> {len(chunks)} chunks, embedding...")
    embedder = Embedder(cfg) if len(chunks) else None  # loading the model is not timed
    t0 = time.perf_counter()
    vecs = embedder.passages(chunks["text"].tolist(), progress=True) if embedder else []
    embed_s = time.perf_counter() - t0
    rows = [
        {**r, "index_version": version, "embedding": to_pgvector(v)}
        for r, v in zip(chunks.to_dict("records"), vecs, strict=True)
    ]
    insert = text(
        "INSERT INTO rag_chunks (index_version, chunk_id, channel, post_id, day, chunk_no, "
        "text, embedding) VALUES (:index_version, :chunk_id, :channel, :post_id, :day, "
        ":chunk_no, :text, CAST(:embedding AS vector))"
    )
    with eng.begin() as con:
        for stmt in DDL.split(";"):
            if stmt.strip():
                con.execute(text(stmt))
        con.execute(text("DELETE FROM rag_chunks WHERE index_version = :v"), {"v": version})
        for i in range(0, len(rows), 1000):
            con.execute(insert, rows[i : i + 1000])
        con.execute(
            text(
                "INSERT INTO rag_indexes (index_version, config, n_posts, n_chunks, data_until) "
                "VALUES (:v, CAST(:cfg AS jsonb), :np, :nc, :until) "
                "ON CONFLICT (index_version) DO UPDATE SET config = EXCLUDED.config, "
                "n_posts = EXCLUDED.n_posts, n_chunks = EXCLUDED.n_chunks, "
                "data_until = EXCLUDED.data_until, built_at = now()"
            ),
            {
                "v": version,
                "cfg": json.dumps({k: cfg[k] for k in INDEX_SECTIONS}, default=str),
                "np": len(posts),
                "nc": len(chunks),
                "until": posts["day"].max() if len(posts) else None,
            },
        )
        n_db = con.execute(
            text(
                "SELECT count(DISTINCT channel || ':' || post_id) FROM rag_chunks "
                "WHERE index_version = :v"
            ),
            {"v": version},
        ).scalar_one()
    return {
        "index_version": version,
        "documents": int(n_db),
        "chunks": len(chunks),
        "embed_seconds": round(embed_s, 1),
    }


def search(eng: Engine, embedder: Embedder, question: str, k: int, version: str) -> list[dict]:
    q = text(
        "SELECT chunk_id, channel, post_id, day, text, 1 - (embedding <=> CAST(:q AS vector)) "
        "AS score FROM rag_chunks WHERE index_version = :v "
        "ORDER BY embedding <=> CAST(:q AS vector) LIMIT :k"
    )
    params = {"q": to_pgvector(embedder.query(question)), "v": version, "k": k}
    with eng.connect() as con:
        return [dict(r._mapping) for r in con.execute(q, params)]


def main() -> None:
    from tse_dzhynsa_bot.warehouse import engine

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "search"])
    ap.add_argument("question", nargs="?")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--k", type=int)
    ap.add_argument("--limit", type=int, help="build from the first N posts only (smoke test)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    eng = engine()
    if args.cmd == "build":
        info = build(eng, cfg, args.limit)
        print(
            f"index {info['index_version']}: {info['documents']} documents, "
            f"{info['chunks']} chunks, embedded in {info['embed_seconds']} s"
        )
        return
    if not args.question:
        ap.error("search needs a question")
    k = args.k or cfg["retrieval"]["top_k"]
    for hit in search(eng, Embedder(cfg), args.question, k, index_version(cfg)):
        day = hit["day"].isoformat() if isinstance(hit["day"], date) else hit["day"]
        snippet = hit["text"][:120].replace("\n", " ")
        print(f"{hit['score']:.3f}  {hit['chunk_id']}  {day}  {snippet}")


if __name__ == "__main__":
    main()
