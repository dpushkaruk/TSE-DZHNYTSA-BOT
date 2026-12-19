"""LLM clients for Lab 3: Claude via the Anthropic API, or any OpenAI-compatible server.

The provider, server address and model name come from configs/rag.yaml (`llm`), never
from code, so Lab 4 can point the same client at another server. Every call returns the
text, the token counts the server reports, the wall-clock latency and the cost in USD.

    provider: anthropic  -> Claude through LangChain ChatAnthropic (lc.py), ANTHROPIC_API_KEY.
                            Claude Haiku 5.5 takes no temperature; `effort` sets how much it thinks,
                            and thinking tokens are billed as output (in tokens_out and cost).
    provider: openai     -> OpenAI-compatible /chat/completions (Ollama, vLLM)
"""

import json
import re
import time
import urllib.request
from dataclasses import dataclass

import numpy as np

THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


@dataclass
class Reply:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    cost_usd: float = 0.0


def price(llm_cfg: dict, tokens_in: int, tokens_out: int) -> float:
    """USD from the per-million-token prices in the config (0 for a local model)."""
    p = llm_cfg.get("price_usd_per_mtok") or {}
    return (tokens_in * p.get("input", 0.0) + tokens_out * p.get("output", 0.0)) / 1e6


class ChatClient:
    """OpenAI-compatible endpoint (Ollama here; vLLM the same)."""

    def __init__(self, llm_cfg: dict, timeout_s: float = 600):
        self.cfg = llm_cfg
        self.base_url = llm_cfg["base_url"].rstrip("/")
        self.model = llm_cfg["model"]
        self.temperature = llm_cfg.get("temperature", 0.0)
        self.max_tokens = llm_cfg["max_tokens"]
        self.timeout_s = timeout_s

    def _post(self, url: str, body: dict) -> dict:
        req = urllib.request.Request(
            url, json.dumps(body).encode("utf-8"), {"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def chat(self, prompt: str) -> Reply:
        # "/no_think" switches off Qwen3's hidden reasoning; other models ignore it
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt + "\n/no_think"}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        t0 = time.perf_counter()
        data = self._post(f"{self.base_url}/chat/completions", body)
        latency = time.perf_counter() - t0
        usage = data.get("usage") or {}
        text = THINK.sub("", data["choices"][0]["message"]["content"] or "").strip()
        tin, tout = int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))
        return Reply(text, tin, tout, latency, price(self.cfg, tin, tout))

    def unload(self) -> None:
        """Ollama only: drop the model from memory so the next call is a cold start."""
        root = self.base_url.removesuffix("/v1")
        try:
            self._post(f"{root}/api/generate", {"model": self.model, "keep_alive": 0})
        except Exception:  # not Ollama, or already unloaded: fine
            pass


def make_client(llm_cfg: dict):
    """Claude goes through LangChain (`lc.LCChatClient`, ChatAnthropic); a local
    OpenAI-compatible server (Ollama, vLLM) keeps the plain HTTP client above."""
    if llm_cfg.get("provider", "openai") == "anthropic":
        from tse_dzhynsa_bot.lc import LCChatClient

        return LCChatClient(llm_cfg)
    return ChatClient(llm_cfg)


def llm_params(llm_cfg: dict, prefix: str = "llm_") -> dict:
    """What MLflow logs about the model behind a run."""
    return {
        f"{prefix}provider": llm_cfg.get("provider", "openai"),
        f"{prefix}model": llm_cfg["model"],
        f"{prefix}base_url": llm_cfg.get("base_url") or "default",
        f"{prefix}max_tokens": llm_cfg["max_tokens"],
        f"{prefix}temperature": llm_cfg.get("temperature", "model default"),
        f"{prefix}effort": llm_cfg.get("effort", "none"),
    }


def parse_json(text: str) -> dict | None:
    """First {...} object in the model output, or None."""
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def latency_metrics(replies: list[Reply], prefix: str = "") -> dict[str, float]:
    """p50/p95 latency, tokens in/out and cost for a list of calls (first = cold)."""
    if not replies:
        return {}
    lat = np.array([r.latency_s for r in replies])
    tin = sum(r.prompt_tokens for r in replies)
    tout = sum(r.completion_tokens for r in replies)
    cost = sum(r.cost_usd for r in replies)
    return {
        f"{prefix}latency_p50_s": float(np.percentile(lat, 50)),
        f"{prefix}latency_p95_s": float(np.percentile(lat, 95)),
        f"{prefix}latency_cold_s": float(lat[0]),
        f"{prefix}latency_total_s": float(lat.sum()),
        f"{prefix}n_calls": float(len(replies)),
        f"{prefix}tokens_in": float(tin),
        f"{prefix}tokens_out": float(tout),
        f"{prefix}tokens_in_per_call": tin / len(replies),
        f"{prefix}tokens_out_per_call": tout / len(replies),
        f"{prefix}cost_usd": float(cost),  # local model: 0, the cost is the CPU time above
        f"{prefix}cost_usd_per_call": float(cost) / len(replies),
    }
