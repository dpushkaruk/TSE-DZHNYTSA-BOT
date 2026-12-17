"""Drift job for Lab 4: a Kubernetes CronJob that runs, pushes its numbers and exits.

    python -m tse_dzhynsa_bot.drift_job            # env below; --dry-run prints instead

Reference window: a sample of the champion's training rows with its own P(ad), logged by
train.py as the run artifact `reference/reference.parquet` (so the reference always
matches the model being served). Current window: the ML service's request log
(REQUEST_LOG, JSON lines) for the last WINDOW_MINUTES. Evidently's DataDriftPreset scores
every monitored column (input drift) and `p_ad` (prediction drift); the numbers go to the
Prometheus Pushgateway, the HTML report to REPORT_DIR.

Pushed (job="dzhynsa_drift"):
  dzhynsa_drift_score{feature,method}   distance per column (Evidently's choice of test)
  dzhynsa_drift_detected{feature}       1 if that column crossed Evidently's own threshold
  dzhynsa_drift_share                   share of drifted columns
  dzhynsa_window_rows                   requests in the current window
  dzhynsa_window_dzhynsa_share          share of `dzhynsa` verdicts among unmarked posts
  dzhynsa_reference_dzhynsa_share       the same share on the reference sample
  dzhynsa_last_request_timestamp        newest request in the log (freshness alert)
  dzhynsa_drift_job_last_run_timestamp  when the job ran
"""

import argparse
import json
import os
import re
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd

from tse_dzhynsa_bot.features import FEATURE_COLUMNS

REQUEST_LOG = Path(os.environ.get("REQUEST_LOG", "/data/requests/requests.jsonl"))
REPORT_DIR = Path(os.environ.get("REPORT_DIR", "/data/reports"))
WINDOW_MINUTES = float(os.environ.get("WINDOW_MINUTES", "30"))
MIN_ROWS = int(os.environ.get("MIN_ROWS", "50"))
PUSHGATEWAY = os.environ.get("PUSHGATEWAY_URL", "pushgateway:9091")
REFERENCE_ARTIFACT = "reference/reference.parquet"
MONITORED = [*FEATURE_COLUMNS, "p_ad"]
METRIC_RE = re.compile(r"ValueDrift\(column=(?P<col>[^,]+),method=(?P<method>[^,]+),")


def read_window(path: Path, minutes: float, now: datetime) -> tuple[pd.DataFrame, float]:
    """Rows of the last `minutes`, and the newest request time (0 when the log is empty)."""
    if not path.exists():
        return pd.DataFrame(columns=MONITORED), 0.0
    df = pd.read_json(path, lines=True)
    if df.empty:
        return pd.DataFrame(columns=MONITORED), 0.0
    df["ts"] = pd.to_datetime(df["ts"], utc=True, format="ISO8601")
    newest = df["ts"].max().timestamp()
    return df[df["ts"] >= now - timedelta(minutes=minutes)].reset_index(drop=True), newest


def load_reference() -> tuple[pd.DataFrame, str, float]:
    """The champion's reference sample and threshold, from the registry by alias."""
    import mlflow
    from mlflow import MlflowClient

    from tse_dzhynsa_bot.predict import ALIAS, NAME

    mv = MlflowClient().get_model_version_by_alias(NAME, ALIAS)
    local = mlflow.artifacts.download_artifacts(run_id=mv.run_id, artifact_path=REFERENCE_ARTIFACT)
    return pd.read_parquet(local), f"{NAME}/{mv.version}", float(mv.tags.get("threshold", 0.5))


def dzhynsa_share(df: pd.DataFrame, threshold: float) -> float:
    unmarked = df[df["marked"].astype(int) == 0] if "marked" in df else df
    return float((unmarked["p_ad"] >= threshold).mean()) if len(unmarked) else 0.0


def drift(reference: pd.DataFrame, current: pd.DataFrame, report_dir: Path | None) -> dict:
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    dd = DataDefinition(numerical_columns=MONITORED)
    ref = Dataset.from_pandas(reference[MONITORED].astype(float), data_definition=dd)
    cur = Dataset.from_pandas(current[MONITORED].astype(float), data_definition=dd)
    snap = Report([DataDriftPreset()]).run(cur, ref)
    if report_dir is not None:
        report_dir.mkdir(parents=True, exist_ok=True)
        snap.save_html(str(report_dir / f"drift_{datetime.now(UTC):%Y%m%dT%H%M%S}.html"))
    out: dict = {"scores": {}, "methods": {}, "detected": {}}
    for m in snap.dict()["metrics"]:
        name = m["metric_name"]
        if name.startswith("DriftedColumnsCount"):
            out["drift_share"] = float(m["value"]["share"])
            out["drifted_columns"] = float(m["value"]["count"])
        elif (hit := METRIC_RE.match(name)) is not None:
            col = hit["col"]
            thr = float(m["config"].get("threshold", 0.1))
            out["scores"][col] = float(m["value"])
            out["methods"][col] = hit["method"]
            out["detected"][col] = int(float(m["value"]) >= thr)
    return out


def push(values: dict, dry_run: bool) -> None:
    from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

    reg = CollectorRegistry()
    g = {
        "score": Gauge(
            "dzhynsa_drift_score", "Drift distance per column", ["feature", "method"], registry=reg
        ),
        "detected": Gauge(
            "dzhynsa_drift_detected",
            "Column drifted (Evidently threshold)",
            ["feature"],
            registry=reg,
        ),
    }
    for col, v in values.get("scores", {}).items():
        g["score"].labels(col, values["methods"][col]).set(v)
        g["detected"].labels(col).set(values["detected"][col])
    plain = {
        "dzhynsa_drift_share": "Share of drifted columns",
        "dzhynsa_window_rows": "Requests in the current window",
        "dzhynsa_window_dzhynsa_share": "Share of dzhynsa verdicts, current window",
        "dzhynsa_reference_dzhynsa_share": "Share of dzhynsa verdicts, reference",
        "dzhynsa_last_request_timestamp": "Newest request in the log, unix seconds",
        "dzhynsa_drift_job_last_run_timestamp": "Last drift job run, unix seconds",
    }
    for name, doc in plain.items():
        if name in values:
            Gauge(name, doc, registry=reg).set(values[name])
    if dry_run:
        print(json.dumps(values, indent=1, default=str))
        return
    push_to_gateway(PUSHGATEWAY, job="dzhynsa_drift", registry=reg)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="print the numbers, push nothing")
    args = ap.parse_args()
    now = datetime.now(UTC)
    current, newest = read_window(REQUEST_LOG, WINDOW_MINUTES, now)
    values: dict = {
        "dzhynsa_window_rows": float(len(current)),
        "dzhynsa_last_request_timestamp": newest,
        "dzhynsa_drift_job_last_run_timestamp": time.time(),
    }
    if len(current) >= MIN_ROWS:
        reference, model, thr = load_reference()
        values |= drift(reference, current, None if args.dry_run else REPORT_DIR)
        values["dzhynsa_drift_share"] = values.pop("drift_share")
        values["dzhynsa_window_dzhynsa_share"] = dzhynsa_share(current, thr)
        values["dzhynsa_reference_dzhynsa_share"] = dzhynsa_share(reference, thr)
        values["model"] = model
    else:
        print(
            f"{len(current)} requests in the last {WINDOW_MINUTES:.0f} min < {MIN_ROWS}: "
            "no drift test, freshness only"
        )
    push(values, args.dry_run)
    print(
        f"window {len(current)} rows; drift share {values.get('dzhynsa_drift_share')}; "
        f"scores {values.get('scores')}"
    )


if __name__ == "__main__":
    main()
