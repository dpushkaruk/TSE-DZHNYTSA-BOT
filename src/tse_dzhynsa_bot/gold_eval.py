"""Score the models on the hand-labelled `dzhynsa` seed set (the project's real target).

The Lab 2/3 metrics use the channels' own ad marks: they tell whether a model recognises
an ad. This set tells whether it finds what the channels did NOT mark. The owner labelled
candidates from mine_dzhynsa.py as:

    ad      commercial ad without the mark (shop, VPN, casino, tariff)
    pol     political dzhynsa (one-sided praise or attack, anonymous "leak", same text in
            several channels)
    no      not paid
    unsure  left out of every metric

    uv run --env-file .env python -m tse_dzhynsa_bot.gold_eval            # TF-IDF + LLM
    uv run --env-file .env python -m tse_dzhynsa_bot.gold_eval --no-llm   # TF-IDF only
    ... --prompt prompts/classify_v3.md   # another prompt version, same posts

Caveat: the candidates were picked partly BY TF-IDF and by the LLM, so their recall here
is optimistic; the comparison between prompts (v2 vs v3) and between ad / pol is fair.
Logged to MLflow experiment `dzhynsa-gold`: one run per invocation, prompt and gold-set sha.
"""

import argparse
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sqlalchemy import text

from tse_dzhynsa_bot import prompts, rag
from tse_dzhynsa_bot.features import FEATURE_VERSION
from tse_dzhynsa_bot.llm import latency_metrics, llm_params, make_client
from tse_dzhynsa_bot.llm_classify import classify
from tse_dzhynsa_bot.train import data_version, git_commit

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = "dzhynsa-gold"
DEFAULT_GOLD = ROOT / "data" / "gold" / "dzhynsa_gold_v1.csv"
LABELS = {
    "ad": "ad",
    "yes": "ad",
    "так": "ad",
    "commercial": "ad",
    "pol": "pol",
    "political": "pol",
    "політ": "pol",
    "no": "no",
    "ні": "no",
    "не": "no",
    "unsure": "unsure",
    "?": "unsure",
}


def read_gold(path: Path) -> pd.DataFrame:
    """CSV saved by Excel: comma or semicolon, UTF-8 with or without BOM."""
    df = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig", dtype=str)
    df["label"] = df["label"].fillna("").str.strip().str.lower().map(LABELS)
    df["id"] = df["id"].astype(int)
    return df[df["label"].notna()].reset_index(drop=True)


def join_features(eng, gold: pd.DataFrame) -> pd.DataFrame:
    q = text("SELECT * FROM features WHERE feature_version = :v AND day BETWEEN :s AND :e")
    days = pd.to_datetime(gold["day"]).dt.date
    f = pd.read_sql(q, eng, params={"v": FEATURE_VERSION, "s": days.min(), "e": days.max()})
    f = f.drop(columns=[c for c in ("label",) if c in f.columns])
    return gold[["channel", "id", "label", "source"]].merge(f, on=["channel", "id"])


def type_metrics(label: pd.Series, flag: pd.Series, prob: pd.Series | None) -> dict:
    """Recall per type, false-flag rate on `no`, precision, PR-AUC (ad|pol vs no)."""
    from sklearn.metrics import average_precision_score

    m = {}
    for t in ("ad", "pol"):
        sel = label == t
        m[f"recall_{t}"] = float(flag[sel].mean()) if sel.any() else float("nan")
    m["false_flag_rate_no"] = float(flag[label == "no"].mean()) if (label == "no").any() else 0.0
    m["precision"] = float((label[flag] != "no").mean()) if flag.any() else 0.0
    y = (label != "no").astype(int)
    if prob is not None and y.nunique() == 2:
        m["pr_auc"] = float(average_precision_score(y, prob))
    return m


def tfidf_flags(df: pd.DataFrame):
    from mlflow import MlflowClient

    mv = MlflowClient().get_model_version_by_alias("dzhynsa-tfidf", "champion")
    model = mlflow.sklearn.load_model("models:/dzhynsa-tfidf@champion")
    prob = pd.Series(model.predict_proba(df)[:, 1], index=df.index)
    return prob >= float(mv.tags.get("threshold", 0.5)), prob


def source_table(gold: pd.DataFrame) -> pd.DataFrame:
    """Share of each label per candidate source (a post can come from several)."""
    rows = gold.assign(src=gold["source"].fillna("").str.split()).explode("src")
    t = pd.crosstab(rows["src"], rows["label"])
    t["n"] = t.sum(axis=1)
    t["paid_share"] = (t.get("ad", 0) + t.get("pol", 0)) / (t["n"] - t.get("unsure", 0))
    return t.sort_values("paid_share", ascending=False)


def main() -> None:
    from tse_dzhynsa_bot.warehouse import engine

    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    ap.add_argument("--config", type=Path, default=rag.DEFAULT_CONFIG)
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--prompt", help="classify prompt file (default: from the config)")
    ap.add_argument("--limit", type=int, help="first N labelled posts (smoke test)")
    args = ap.parse_args()

    gold = read_gold(args.gold)
    print(gold["label"].value_counts().to_string())
    print("\nlabel share per candidate source:")
    print(source_table(gold).round(2).to_string())

    df = join_features(engine(), gold[gold["label"] != "unsure"]).head(args.limit)
    if len(df) == 0:
        raise SystemExit("no labelled posts found in the features table")
    df["label_ad"] = (df["label"] != "no").astype(int)
    cfg = rag.load_config(args.config)
    results, params = (
        {},
        {
            "gold_path": args.gold.resolve().relative_to(ROOT).as_posix(),
            "gold_sha256": prompts.file_sha256(args.gold)[:12],
            "n_posts": len(df),
            **{f"n_{k}": int(v) for k, v in df["label"].value_counts().items()},
        },
    )

    mlflow.set_experiment(EXPERIMENT)
    name = Path(args.prompt).stem if args.prompt else "config_prompt"
    with mlflow.start_run(run_name=f"gold_eval_{'tfidf' if args.no_llm else name}") as run:
        mlflow.set_tags({"data_version": data_version(), "git_commit": git_commit()})
        try:
            flag, prob = tfidf_flags(df)
            results["tfidf"] = type_metrics(df["label"], flag, prob)
            df["tfidf_p"] = prob.round(3)
        except Exception as e:  # registry down: the LLM part still counts
            print(f"TF-IDF skipped: {e}")
        metrics = {f"tfidf_{k}": v for k, v in results.get("tfidf", {}).items()}

        if not args.no_llm:
            c = cfg["classify"]
            llm_cfg = cfg["llm"] | {"max_tokens": c.get("max_tokens", cfg["llm"]["max_tokens"])}
            prompt = prompts.load(args.prompt or cfg["prompts"]["classify"])
            preds, replies = classify(df, make_client(llm_cfg), prompt, None, 0)
            flag = preds["is_ad"].astype(bool)
            results["llm"] = type_metrics(df["label"], flag, preds["p"])
            df["llm_is_ad"], df["llm_type"], df["llm_reason"] = (
                preds["is_ad"],
                preds["type"],
                preds["reason"],
            )
            metrics |= {f"llm_{k}": v for k, v in results["llm"].items()}
            metrics |= latency_metrics(replies, "llm_")
            params |= llm_params(llm_cfg) | prompt.mlflow_params("classify")

        mlflow.log_params(params)
        mlflow.log_metrics({k: v for k, v in metrics.items() if not np.isnan(v)})
        out = ROOT / ".repro" / f"gold_eval_{name}.csv"
        out.parent.mkdir(exist_ok=True)
        cols = ["channel", "id", "label", "source", "tfidf_p", "llm_is_ad", "llm_type"]
        df.reindex(columns=[*cols, "llm_reason", "text_clean"]).to_csv(
            out, index=False, encoding="utf-8-sig"
        )
        mlflow.log_artifact(str(out))

    print(f"\nrun {run.info.run_id[:8]}, {len(df)} labelled posts")
    print("| model | recall ad | recall pol | false flags on no | precision | PR-AUC |")
    print("|---|---|---|---|---|---|")
    for name, m in results.items():
        cells = [
            m.get(k, float("nan"))
            for k in ("recall_ad", "recall_pol", "false_flag_rate_no", "precision", "pr_auc")
        ]
        print(f"| {name} | " + " | ".join(f"{v:.2f}" for v in cells) + " |")


if __name__ == "__main__":
    main()
