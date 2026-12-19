"""Evaluate retrieval and answers on eval/questions_v1.yaml (Lab 3, design.md 5.4, 7.2).

One MLflow run per top_k value (experiment `dzhynsa-lab3-rag`):
- retrieval: hit_rate@k and MRR@k, computed here on post level (a hit = any chunk of a
  relevant post among the top-k chunks); hit@1/3/5/10 are logged on every run as well;
- answers: the LLM answers from the retrieved chunks (prompts/answer_v1.md), an LLM judge
  scores each answer 1-5 against the reference (prompts/judge_v1.md); both prompt hashes and
  the eval set hash are logged; citation_valid_rate = answers whose [chunk ids] were all
  actually retrieved;
- cost: p50/p95 latency, tokens in/out for answer and judge calls separately.

    uv run --env-file .env python -m tse_dzhynsa_bot.rag_eval --top-k 3 5 10
    uv run --env-file .env python -m tse_dzhynsa_bot.rag_eval --top-k 3 5 10 --no-llm
"""

import argparse
import json
import re
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import yaml
from sqlalchemy import text

from tse_dzhynsa_bot import lc, prompts, rag
from tse_dzhynsa_bot.llm import latency_metrics, llm_params, make_client, parse_json
from tse_dzhynsa_bot.train import data_version, git_commit

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = "dzhynsa-lab3-rag"
DEFAULT_EVAL = ROOT / "eval" / "questions_v1.yaml"
CITE = re.compile(r"\[([^\[\]\s]+:\d+:\d+)\]")


def load_questions(path: Path) -> list[dict]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))["questions"]


def post_key(hit: dict) -> str:
    return f"{hit['channel']}:{hit['post_id']}"


def rank_of_first_relevant(hits: list[dict], relevant: set[str]) -> int | None:
    """1-based rank among distinct posts (several chunks of one post count once)."""
    seen: list[str] = []
    for h in hits:
        key = post_key(h)
        if key not in seen:
            seen.append(key)
            if key in relevant:
                return len(seen)
    return None


def retrieval_metrics(ranks: list[int | None], k: int) -> dict[str, float]:
    hit = [r is not None and r <= k for r in ranks]
    rr = [1.0 / r if r is not None and r <= k else 0.0 for r in ranks]
    return {f"hit_rate_at_{k}": float(np.mean(hit)), f"mrr_at_{k}": float(np.mean(rr))}


def format_context(hits: list[dict]) -> str:
    return "\n\n".join(f"[{h['chunk_id']}] ({h['day']}) {h['text']}" for h in hits)


def check_index(eng, version: str) -> int:
    q = text("SELECT n_chunks FROM rag_indexes WHERE index_version = :v")
    with eng.connect() as con:
        n = con.execute(q, {"v": version}).scalar()
    if not n:
        raise SystemExit(f"index {version} not built for this config: run `make index` first")
    return int(n)


def answer_and_judge(qs, hits_by_q, client, judge_client, answer_p, judge_p):
    rows, a_replies, j_replies = [], [], []
    for q, hits in zip(qs, hits_by_q, strict=True):
        context = format_context(hits)
        a = client.chat(answer_p.render(context=context, question=q["question"]))
        j = judge_client.chat(
            judge_p.render(
                question=q["question"], reference=q["reference"], context=context, answer=a.text
            )
        )
        verdict = parse_json(j.text) or {}
        try:
            score = float(verdict.get("score"))
        except (TypeError, ValueError):
            score = float("nan")
        cited = set(CITE.findall(a.text))
        retrieved = {h["chunk_id"] for h in hits}
        rows.append(
            {
                "answer": a.text,
                "judge_score": score,
                "judge_faithful": bool(verdict.get("faithful", False)),
                "judge_reason": verdict.get("reason", j.text[:200]),
                "cited": " ".join(sorted(cited)),
                "citation_valid": bool(cited) and cited <= retrieved,
                "answer_latency_s": round(a.latency_s, 3),
            }
        )
        a_replies.append(a)
        j_replies.append(j)
        print(f"{q['id']}: score={score} cited={len(cited)} {a.latency_s:.1f}s")
    return rows, a_replies, j_replies


def main() -> None:
    from tse_dzhynsa_bot.warehouse import engine

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=rag.DEFAULT_CONFIG)
    ap.add_argument("--eval", type=Path, default=DEFAULT_EVAL)
    ap.add_argument("--top-k", type=int, nargs="+", help="one run per value (default: config)")
    ap.add_argument("--no-llm", action="store_true", help="retrieval metrics only")
    ap.add_argument("--limit", type=int, help="first N questions (smoke test)")
    args = ap.parse_args()

    cfg = rag.load_config(args.config)
    version = rag.index_version(cfg)
    eng = engine()
    n_chunks = check_index(eng, version)
    qs = load_questions(args.eval)[: args.limit]
    eval_rel = args.eval.resolve().relative_to(ROOT).as_posix()
    eval_hash = prompts.file_sha256(args.eval)
    embedder = rag.Embedder(cfg)

    # retrieve once at the largest k; smaller k are prefixes of the same ranking
    ks = args.top_k or [cfg["retrieval"]["top_k"]]
    depth = max([*ks, 10])
    retriever = lc.PgVectorRetriever(
        engine=eng, embeddings=lc.E5Embeddings(embedder=embedder), index_version=version, k=depth
    )  # LangChain retriever over the same pgvector table and SQL as rag.search
    hits_all = [[lc.doc_to_hit(d) for d in retriever.invoke(q["question"])] for q in qs]
    ranks = [
        rank_of_first_relevant(h, set(q["relevant"])) for q, h in zip(qs, hits_all, strict=True)
    ]
    fixed = {}
    for k in (1, 3, 5, 10):
        fixed |= retrieval_metrics(ranks, k)

    answer_p = prompts.load(cfg["prompts"]["answer"])
    judge_p = prompts.load(cfg["prompts"]["judge"])
    judge_cfg = cfg["llm"] | cfg.get("judge", {})
    mlflow.set_experiment(EXPERIMENT)
    table = []
    for k in ks:
        hits_k = [h[:k] for h in hits_all]
        with mlflow.start_run(run_name=f"rag_top_k_{k}") as run:
            mlflow.set_tags({"data_version": data_version(), "git_commit": git_commit()})
            params = {
                "index_version": version,
                "n_chunks": n_chunks,
                "embedding_model": cfg["embedding"]["model"],
                "chunk_size": cfg["chunking"]["chunk_size"],
                "overlap": cfg["chunking"]["overlap"],
                "corpus_since": str(cfg["corpus"]["since"]),
                "top_k": k,
                "eval_set_path": eval_rel,
                "eval_set_sha256": eval_hash[:12],
                "n_questions": len(qs),
            }
            metrics = retrieval_metrics(ranks, k) | fixed
            per_q = pd.DataFrame(
                {
                    "id": [q["id"] for q in qs],
                    "type": [q.get("type", "") for q in qs],
                    "question": [q["question"] for q in qs],
                    "relevant": [" ".join(q["relevant"]) for q in qs],
                    "rank": ranks,
                    "retrieved": [" ".join(h["chunk_id"] for h in hk) for hk in hits_k],
                }
            )
            if not args.no_llm:
                client, judge = make_client(cfg["llm"]), make_client(judge_cfg)
                client.unload()  # first answer of every run is a cold start
                params |= {
                    **llm_params(cfg["llm"]),
                    "judge_model": judge_cfg["model"],
                }
                params |= answer_p.mlflow_params("answer") | judge_p.mlflow_params("judge")
                rows, a_rep, j_rep = answer_and_judge(qs, hits_k, client, judge, answer_p, judge_p)
                per_q = pd.concat([per_q, pd.DataFrame(rows)], axis=1)
                per_q["reference"] = [q["reference"] for q in qs]
                per_q["human_score"] = ""  # filled by hand on a sample to check the judge
                metrics |= {
                    "answer_score_mean": float(np.nanmean(per_q["judge_score"])),
                    "answer_faithful_rate": float(per_q["judge_faithful"].mean()),
                    "citation_valid_rate": float(per_q["citation_valid"].mean()),
                    "judge_parse_failure_rate": float(per_q["judge_score"].isna().mean()),
                }
                metrics |= latency_metrics(a_rep, "answer_") | latency_metrics(j_rep, "judge_")
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            out = ROOT / ".repro" / f"rag_eval_top_k_{k}.csv"
            out.parent.mkdir(exist_ok=True)
            per_q.to_csv(out, index=False, encoding="utf-8-sig")
            mlflow.log_artifact(str(out))
            for p in (answer_p, judge_p):
                mlflow.log_text(p.text, Path(p.path).name)
        table.append(
            {
                "top_k": k,
                "hit_rate": metrics[f"hit_rate_at_{k}"],
                "mrr": metrics[f"mrr_at_{k}"],
                "answer_score": metrics.get("answer_score_mean"),
                "p95_s": metrics.get("answer_latency_p95_s"),
                "run_id": run.info.run_id,
            }
        )

    print("\n| top_k | hit rate | MRR | answer score (1-5) | answer p95, s | run |")
    print("|---|---|---|---|---|---|")
    for r in table:
        score = "-" if r["answer_score"] is None else f"{r['answer_score']:.2f}"
        p95 = "-" if r["p95_s"] is None else f"{r['p95_s']:.1f}"
        print(
            f"| {r['top_k']} | {r['hit_rate']:.3f} | {r['mrr']:.3f} | {score} | {p95} "
            f"| {r['run_id'][:8]} |"
        )
    print(json.dumps({"index_version": version, "ranks": ranks}))


if __name__ == "__main__":
    main()
