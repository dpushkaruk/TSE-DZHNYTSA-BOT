"""Lab 4: readiness contract of the ML service, drift job window and math."""

import json
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from tse_dzhynsa_bot import drift_job, ml_service
from tse_dzhynsa_bot.features import FEATURE_COLUMNS
from tse_dzhynsa_bot.predict import Champion


class ConstModel:
    def predict_proba(self, x):
        return np.tile([0.1, 0.9], (len(x), 1))


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(ml_service, "REQUEST_LOG", tmp_path / "requests.jsonl")
    ml_service.loader._current = None
    ml_service.state.clear()
    ml_service.state["error"] = "loading"
    yield TestClient(ml_service.app)  # no `with`: startup (the registry loader) does not run
    ml_service.loader._current = None


def test_not_ready_without_model(client):
    r = client.get("/health")
    assert r.status_code == 503 and r.json()["status"] == "not_ready"
    assert client.get("/livez").status_code == 200
    assert client.post("/predict", json={"text": "x"}).status_code == 503


def test_predict_logs_every_request(client):
    ml_service.loader._current = Champion(ConstModel(), "3", 0.5, "run", "dzhynsa-tfidf")
    ml_service.state["error"] = None
    assert client.get("/health").json()["model"] == "dzhynsa-tfidf/3"
    r = client.post("/predict", json={"text": "знижка за промокодом https://a.ua", "id": 7})
    assert r.status_code == 200 and r.json()["verdict"] == "dzhynsa"
    rec = json.loads(ml_service.REQUEST_LOG.read_text(encoding="utf-8").splitlines()[0])
    assert rec["id"] == 7 and rec["has_promo_code"] == 1 and rec["n_links"] == 1
    assert set(FEATURE_COLUMNS) <= set(rec)
    assert "dzhynsa_requests_total" in client.get("/metrics").text


def test_read_window_keeps_last_minutes(tmp_path):
    now = datetime.now(UTC)
    log = tmp_path / "r.jsonl"
    rows = [{"ts": (now - timedelta(minutes=m)).isoformat(), "p_ad": 0.1} for m in (1, 5, 40)]
    log.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    window, newest = drift_job.read_window(log, 15, now)
    assert len(window) == 2 and abs(newest - (now - timedelta(minutes=1)).timestamp()) < 1
    empty, zero = drift_job.read_window(tmp_path / "missing.jsonl", 15, now)
    assert empty.empty and zero == 0.0


def test_drift_flags_shifted_feature():
    rng = np.random.default_rng(0)

    def frame(n):
        df = pd.DataFrame({c: rng.random(n) for c in FEATURE_COLUMNS})
        df["n_links"] = rng.poisson(0.4, n)
        df["p_ad"] = rng.beta(1, 30, n)
        return df

    ref, cur = frame(2000), frame(300)
    clean = drift_job.drift(ref, cur, None)
    idx = cur.sample(frac=0.3, random_state=0).index
    cur.loc[idx, "n_links"] += 2
    shifted = drift_job.drift(ref, cur, None)
    assert shifted["scores"]["n_links"] > 0.3 > clean["scores"]["n_links"]
    assert shifted["detected"]["n_links"] == 1


def test_dzhynsa_share_ignores_marked():
    df = pd.DataFrame({"p_ad": [0.9, 0.9, 0.1, 0.1], "marked": [1, 0, 0, 0]})
    assert drift_job.dzhynsa_share(df, 0.5) == pytest.approx(1 / 3)
