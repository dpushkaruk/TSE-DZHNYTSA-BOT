"""LLM baseline on the Lab 2 task: "is this post an ad?" (Lab 3, design.md 5.3).

Same label, same test month, same metrics (test_pr_auc, precision, recall, f1) and the
same MLflow experiment as train.py, so the LLM runs sit next to TF-IDF in the UI.
CPU inference is slow, so the LLM sees a fixed stratified sample of the test month
(all marked ads up to `max_ads`, the rest random non-ads, fixed seed); the TF-IDF
champion is scored on the same sample and logged in the same run for a fair comparison.

    uv run --env-file .env python -m tse_dzhynsa_bot.llm_classify --mode zero_shot
    uv run --env-file .env python -m tse_dzhynsa_bot.llm_classify --mode few_shot
    ... --limit 10     # smoke test on the first 10 posts of the sample

Few-shot examples come from the TRAIN months only (no test leakage): k/2 nearest marked
ads and k/2 nearest non-ads by e5 similarity, so the examples never push one way only.
"""

import argparse
import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sqlalchemy import text

from tse_dzhynsa_bot import prompts, rag
from tse_dzhynsa_bot.features import FEATURE_VERSION
from tse_dzhynsa_bot.llm import latency_metrics, llm_params, make_client, parse_json
from tse_dzhynsa_bot.train import SPLIT, data_version, git_commit, scores

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = "dzhynsa-lab2"  # same experiment as the Lab 2 baselines


def read_period(eng, start, end) -> pd.DataFrame:
    q = text(
        "SELECT * FROM features WHERE feature_version = :v AND day BETWEEN :s AND :e "
        "ORDER BY day, channel, id"
    )
    return pd.read_sql(q, eng, params={"v": FEATURE_VERSION, "s": start, "e": end})


def stratified_sample(df: pd.DataFrame, size: int, max_ads: int, seed: int) -> pd.DataFrame:
    """All ads up to max_ads + random non-ads up to `size`; same rows for the same data."""
    ads = df[df["label_ad"] == 1]
    ads = ads.sample(min(len(ads), max_ads), random_state=seed)
    neg = df[df["label_ad"] == 0]
    neg = neg.sample(min(len(neg), size - len(ads)), random_state=seed)
    return pd.concat([ads, neg]).sample(frac=1, random_state=seed).reset_index(drop=True)


class ExampleBank:
    """Labelled train posts with e5 vectors; nearest k/2 ads + k/2 non-ads per query."""

    def __init__(self, train: pd.DataFrame, cfg: dict, embedder: rag.Embedder):
        c = cfg["classify"]
        ads = train[train["label_ad"] == 1]
        neg = train[train["label_ad"] == 0].sample(
            min(c["bank_negatives"], (train["label_ad"] == 0).sum()), random_state=c["seed"]
        )
        self.rows = pd.concat([ads, neg]).reset_index(drop=True)
        self.embedder = embedder
        self.vecs = self._embed(self.rows["text_clean"].tolist())
        self.chars = c["example_chars"]

    def _embed(self, texts: list[str]) -> np.ndarray:
        # symmetric post-to-post similarity: e5 uses the "query: " prefix on both sides
        return self.embedder._embed([f"query: {t}" for t in texts])

    def examples(self, post: str, k: int) -> str:
        if k <= 0:
            return ""
        sim = self.vecs @ self._embed([post])[0]
        lines = ["Приклади схожих постів з відомою відповіддю:"]
        picked = []
        for label in (1, 0):
            idx = np.where(self.rows["label_ad"].to_numpy() == label)[0]
            picked += [(i, label) for i in idx[np.argsort(-sim[idx])][: k // 2]]
        for n, (i, label) in enumerate(picked, 1):
            body = self.rows.at[i, "text_clean"][: self.chars].replace('"""', "'")
            answer = "реклама" if label else "не реклама"
            lines.append(f'Приклад {n} ({answer}):\n"""\n{body}\n"""')
        return "\n".join(lines) + "\n"


def tfidf_on_sample(sample: pd.DataFrame) -> dict:
    """The registered TF-IDF champion on the same rows, so the comparison is like for like."""
    try:
        from mlflow import MlflowClient

        name = "dzhynsa-tfidf"
        mv = MlflowClient().get_model_version_by_alias(name, "champion")
        model = mlflow.sklearn.load_model(f"models:/{name}@champion")
        prob = model.predict_proba(sample)[:, 1]
        thr = float(mv.tags.get("threshold", 0.5))
        s = scores(sample["label_ad"], prob >= thr, prob)
        return {f"tfidf_same_sample_{k}": v for k, v in s.items()}
    except Exception as e:  # registry not reachable: the LLM run still counts
        print(f"TF-IDF comparison skipped: {e}")
        return {}


def classify(sample: pd.DataFrame, client, prompt, bank, k: int):
    rows, replies = [], []
    for i, post in enumerate(sample.itertuples(index=False), 1):
        examples = bank.examples(post.text_clean, k) if bank else ""
        reply = client.chat(prompt.render(post=post.text_clean, examples=examples))
        out = parse_json(reply.text) or {}
        is_ad = bool(out.get("is_ad", False))
        try:
            p = float(out.get("p", 1.0 if is_ad else 0.0))
        except (TypeError, ValueError):
            p = 1.0 if is_ad else 0.0
        rows.append(
            {
                "channel": post.channel,
                "id": post.id,
                "label_ad": post.label_ad,
                "is_ad": int(is_ad),
                "p": min(max(p, 0.0), 1.0),
                "type": str(out.get("type", "commercial" if is_ad else "none")),
                "parsed": int(bool(out)),
                "reason": out.get("reason", reply.text[:200]),
                "latency_s": round(reply.latency_s, 3),
                "tokens_in": reply.prompt_tokens,
                "tokens_out": reply.completion_tokens,
            }
        )
        replies.append(reply)
        print(f"{i}/{len(sample)} label={post.label_ad} llm={int(is_ad)} {reply.latency_s:.1f}s")
    return pd.DataFrame(rows), replies


def main() -> None:
    from tse_dzhynsa_bot.warehouse import engine

    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["zero_shot", "few_shot"], default="zero_shot")
    ap.add_argument("--config", type=Path, default=rag.DEFAULT_CONFIG)
    ap.add_argument("--limit", type=int, help="first N posts of the sample (smoke test)")
    args = ap.parse_args()
    cfg = rag.load_config(args.config)
    c = cfg["classify"]
    eng = engine()

    sample = stratified_sample(
        read_period(eng, *SPLIT["test"]), c["sample_size"], c["max_ads"], c["seed"]
    )
    if args.limit:
        sample = sample.head(args.limit)
    k = c["few_shot_k"] if args.mode == "few_shot" else 0
    bank = ExampleBank(read_period(eng, *SPLIT["train"]), cfg, rag.Embedder(cfg)) if k else None
    prompt = prompts.load(cfg["prompts"]["classify"])
    llm_cfg = cfg["llm"] | {"max_tokens": c.get("max_tokens", cfg["llm"]["max_tokens"])}
    client = make_client(llm_cfg)
    client.unload()  # the first call of every run is a cold start

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"llm_{args.mode}") as run:
        mlflow.set_tags(
            {
                "model": f"llm_{args.mode}",
                "data_version": data_version(),
                "git_commit": git_commit(),
                "feature_version": FEATURE_VERSION,
                "llm_server": llm_cfg.get("provider", "openai"),
            }
        )
        mlflow.log_params(
            {
                **llm_params(llm_cfg),
                "mode": args.mode,
                "top_k": k,
                "embedding_model": cfg["embedding"]["model"] if k else "none",
                "sample_size": len(sample),
                "sample_ads": int(sample["label_ad"].sum()),
                "seed": c["seed"],
                "split": json.dumps(SPLIT, default=str),
            }
            | prompt.mlflow_params("classify")
        )
        preds, replies = classify(sample, client, prompt, bank, k)
        llm_scores = scores(preds["label_ad"], preds["is_ad"], preds["p"])
        metrics = {f"test_{k_}": v for k_, v in llm_scores.items()}
        metrics |= latency_metrics(replies)
        metrics["parse_failure_rate"] = float(1 - preds["parsed"].mean())
        metrics |= tfidf_on_sample(sample)
        mlflow.log_metrics(metrics)
        out = ROOT / ".repro" / f"llm_{args.mode}_predictions.csv"
        out.parent.mkdir(exist_ok=True)
        preds.to_csv(out, index=False)
        mlflow.log_artifact(str(out))
        mlflow.log_text(prompt.text, "prompt_classify.md")
    print(json.dumps({"run_id": run.info.run_id} | metrics, indent=1))


if __name__ == "__main__":
    main()
