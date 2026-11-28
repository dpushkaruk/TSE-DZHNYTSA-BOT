from datetime import date

import numpy as np
import pandas as pd

from tse_dzhynsa_bot import prompts, rag
from tse_dzhynsa_bot.llm import Reply, latency_metrics, parse_json
from tse_dzhynsa_bot.llm_classify import ExampleBank, classify, stratified_sample


def test_parse_json_finds_object_in_noise():
    assert parse_json('Ось: {"is_ad": true, "p": 0.9, "reason": "промокод"} кінець')["p"] == 0.9
    assert parse_json("no json here") is None
    assert parse_json("{broken") is None


def test_latency_metrics_first_call_is_cold():
    replies = [Reply("", 100, 10, t) for t in (9.0, 1.0, 1.0, 2.0)]
    m = latency_metrics(replies)
    assert m["latency_cold_s"] == 9.0
    assert m["latency_p50_s"] == 1.5
    assert m["tokens_in"] == 400 and m["tokens_out_per_call"] == 10


def frame(n_ads, n_neg):
    return pd.DataFrame(
        {
            "channel": "c",
            "id": range(n_ads + n_neg),
            "day": date(2026, 10, 1),
            "text_clean": [f"реклама {i}" for i in range(n_ads)]
            + [f"новина {i}" for i in range(n_neg)],
            "label_ad": [1] * n_ads + [0] * n_neg,
        }
    )


def test_stratified_sample_is_fixed_and_capped():
    df = frame(10, 100)
    a = stratified_sample(df, 30, 5, 0)
    b = stratified_sample(df, 30, 5, 0)
    assert len(a) == 30 and a["label_ad"].sum() == 5
    assert a["id"].tolist() == b["id"].tolist()


class FakeEmbedder:
    def _embed(self, texts):
        v = np.array([[t.count("реклама") + 0.1, t.count("новина") + 0.1] for t in texts])
        return v / np.linalg.norm(v, axis=1, keepdims=True)


class FakeClient:
    def __init__(self):
        self.prompts = []

    def chat(self, prompt):
        self.prompts.append(prompt)
        post = prompt.split('Пост:\n"""')[-1].split('"""')[0]
        is_ad = "реклама" in post
        return Reply(f'{{"is_ad": {str(is_ad).lower()}, "p": {0.9 if is_ad else 0.1}}}', 50, 5, 0.5)


def test_few_shot_examples_are_balanced_and_classify_runs():
    cfg = rag.load_config()
    bank = ExampleBank(frame(5, 50), cfg, FakeEmbedder())
    ex = bank.examples("реклама кави", 4)
    assert ex.count("(реклама)") == 2 and ex.count("(не реклама)") == 2
    client = FakeClient()
    prompt = prompts.load(cfg["prompts"]["classify"])
    preds, replies = classify(frame(2, 3), client, prompt, bank, 4)
    assert preds["is_ad"].tolist() == [1, 1, 0, 0, 0]
    assert preds["parsed"].all() and len(replies) == 5
    assert "Приклад 1" in client.prompts[0]


def test_price_and_metrics_cost():
    from tse_dzhynsa_bot.llm import price

    cfg = {"price_usd_per_mtok": {"input": 0.10, "output": 0.50}}
    assert abs(price(cfg, 1_000_000, 100_000) - 0.15) < 1e-12
    assert price({}, 10**6, 10**6) == 0.0  # local model
    m = latency_metrics([Reply("", 10, 1, 1.0, 0.002), Reply("", 10, 1, 1.0, 0.001)])
    assert abs(m["cost_usd"] - 0.003) < 1e-12


def test_make_client_picks_provider_and_params_are_logged():
    from tse_dzhynsa_bot.llm import ChatClient, llm_params, make_client

    local = {"provider": "openai", "base_url": "http://x/v1", "model": "q", "max_tokens": 9}
    assert isinstance(make_client(local), ChatClient)
    p = llm_params({"provider": "anthropic", "model": "claude-haiku-5-5", "max_tokens": 1024})
    assert p["llm_temperature"] == "model default" and p["llm_base_url"] == "default"
