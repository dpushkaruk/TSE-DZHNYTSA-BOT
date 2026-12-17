"""ML service for Lab 4 (Minikube): the registered TF-IDF champion behind HTTP.

    uvicorn tse_dzhynsa_bot.ml_service:app --port 8000

GET  /health   readiness: 200 only once the model is loaded from the registry, else 503
GET  /livez    liveness: the process answers (no model check, so a missing model
               does not restart-loop the pod; it just never gets traffic)
POST /predict  one post -> verdict, P(ad), model version; every request is appended
               to REQUEST_LOG (JSON lines): the current window of the drift job
GET  /metrics  Prometheus: requests, latency, errors, verdicts, loaded model version

The model is `models:/$MODEL_NAME@$MODEL_ALIAS` (env), loaded in a background thread
that retries until the registry has it; the alias is re-checked every minute, so
moving @champion is a deploy (or `kubectl rollout restart` to switch at once).
"""

import json
import os
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

from tse_dzhynsa_bot.features import FEATURE_COLUMNS, clean, post_level_features
from tse_dzhynsa_bot.predict import ChampionLoader, score

REQUEST_LOG = Path(os.environ.get("REQUEST_LOG", "/data/requests/requests.jsonl"))
RETRY_S = float(os.environ.get("MODEL_RETRY_S", "10"))
GIT_SHA = os.environ.get("GIT_SHA", "unknown")

REQUESTS = Counter("dzhynsa_requests_total", "Requests served", ["endpoint", "status"])
LATENCY = Histogram(
    "dzhynsa_request_latency_seconds",
    "Request latency",
    ["endpoint"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5),
)
VERDICTS = Counter("dzhynsa_verdicts_total", "Verdicts returned", ["verdict"])
MODEL_INFO = Gauge("dzhynsa_model_loaded", "1 when a model is loaded", ["model", "version"])

app = FastAPI(title="TSE_DZHYNSA_BOT ML service")
loader = ChampionLoader()
state: dict = {"error": "loading"}
_log_lock = threading.Lock()


def _load_forever() -> None:
    while True:
        try:
            champ = loader.get()
            if state.get("version") != champ.version:
                MODEL_INFO.clear()
                MODEL_INFO.labels(champ.name, champ.version).set(1)
            state.update(version=champ.version, error=None)
            time.sleep(60)
        except Exception as e:  # registry down or alias missing: stay not ready
            state["error"] = f"{e.__class__.__name__}: {str(e)[:200]}"
            print(f"model not loaded: {state['error']}; retry in {RETRY_S:.0f} s", flush=True)
            time.sleep(RETRY_S)


@app.on_event("startup")
def start_loader() -> None:
    threading.Thread(target=_load_forever, daemon=True).start()


class Post(BaseModel):
    text: str = Field(description="post text as published, with the ad mark if there is one")
    channel: str = ""
    id: int = 0
    ts: datetime | None = None
    links: list[str] = []
    forward_from: int | None = None
    channel_ad_rate_30d: float = 0.0  # from the feature store when the caller has it


def features(post: Post) -> pd.DataFrame:
    raw = pd.DataFrame(
        [
            {
                "channel": post.channel,
                "id": post.id,
                "text": post.text,
                "links": post.links,
                "forward_from": post.forward_from,
                "date": (post.ts or datetime.now(UTC)).isoformat(),
            }
        ]
    )
    rows = clean(raw)
    if rows.empty:
        raise HTTPException(422, "empty text")
    feats = post_level_features(rows)
    feats["channel_ad_rate_30d"] = post.channel_ad_rate_30d
    return feats


def log_request(post: Post, feats: pd.DataFrame, out: dict) -> None:
    rec = {
        "ts": datetime.now(UTC).isoformat(),
        "channel": post.channel,
        "id": post.id,
        **{c: float(feats[c].iloc[0]) for c in FEATURE_COLUMNS},
        "p_ad": out["p_ad"],
        "verdict": out["verdict"],
        "marked": out["marked"],
        "model": out["model"],
    }
    REQUEST_LOG.parent.mkdir(parents=True, exist_ok=True)
    with _log_lock, REQUEST_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


@app.get("/livez")
def livez() -> dict:
    return {"status": "alive"}


@app.get("/health")
def health(response: Response) -> dict:
    if state.get("error") or loader._current is None:
        response.status_code = 503
        return {
            "status": "not_ready",
            "model": f"{loader.name}@{loader.alias}",
            "error": state.get("error"),
            "git_sha": GIT_SHA,
        }
    c = loader._current
    return {
        "status": "ok",
        "model": f"{c.name}/{c.version}",
        "alias": loader.alias,
        "threshold": c.threshold,
        "run_id": c.run_id,
        "git_sha": GIT_SHA,
    }


@app.post("/predict")
def predict(post: Post) -> dict:
    t0 = time.perf_counter()
    status = "200"
    try:
        if loader._current is None:
            status = "503"
            raise HTTPException(503, "model not loaded")
        champ = loader._current
        feats = features(post)
        row = score(champ, feats).iloc[0]
        out = {
            "verdict": row["verdict"],
            "p_ad": round(float(row["p_ad"]), 6),
            "marked": bool(row["label_ad"]),
            "threshold": champ.threshold,
            "model": row["model_version"],
        }
        log_request(post, feats, out)
        VERDICTS.labels(out["verdict"]).inc()
        return out
    except HTTPException as e:
        status = str(e.status_code)
        raise
    except Exception:
        status = "500"
        raise
    finally:
        REQUESTS.labels("/predict", status).inc()
        LATENCY.labels("/predict").observe(time.perf_counter() - t0)


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
