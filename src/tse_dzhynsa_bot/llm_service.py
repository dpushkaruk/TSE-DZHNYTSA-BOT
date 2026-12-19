"""LLM service for Lab 4 (Minikube): a thin container around the Lab 3 code, on LangChain.

The model is not in the cluster: answers come from the API in configs/rag.yaml (`llm`,
Claude Haiku 5.5), retrieval from pgvector in the warehouse (WAREHOUSE_URL). The model,
prompt files and top_k are read from the same configs/rag.yaml as Lab 3 (a ConfigMap
in the cluster), so the evaluated setup is the served one. LangChain pieces (lc.py):
ChatAnthropic, PgVectorRetriever over rag_chunks, PromptTemplates from prompts/*.md,
and the LCEL chain retriever -> prompt -> model for /ask.

    uvicorn tse_dzhynsa_bot.llm_service:app --port 8001

GET  /health    readiness: 200 once the config, prompts, API key and embedder are loaded
GET  /livez     liveness
POST /retrieve  {query, k?}         -> top-k chunks (the Lab 5 agent's retrieve tool)
POST /ask       {question, top_k?}  -> answer with [chunk_id] citations, tokens, cost
POST /classify  {text}              -> LLM verdict on one post (second stage of the cascade)
GET  /metrics   Prometheus: requests, latency, errors, tokens, USD
"""

import os
import threading
import time

from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel
from sqlalchemy.exc import SQLAlchemyError

from tse_dzhynsa_bot import lc, prompts, rag
from tse_dzhynsa_bot.llm import parse_json

CONFIG = os.environ.get("RAG_CONFIG", str(rag.DEFAULT_CONFIG))
GIT_SHA = os.environ.get("GIT_SHA", "unknown")

REQUESTS = Counter("dzhynsa_llm_requests_total", "Requests served", ["endpoint", "status"])
LATENCY = Histogram(
    "dzhynsa_llm_request_latency_seconds",
    "Request latency",
    ["endpoint"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32),
)
TOKENS = Counter("dzhynsa_llm_tokens_total", "LLM tokens", ["direction"])
COST = Counter("dzhynsa_llm_cost_usd_total", "LLM cost, USD (list price from the config)")

app = FastAPI(title="TSE_DZHYNSA_BOT LLM service")
state: dict = {"error": "loading"}


def _load_once() -> None:
    try:
        cfg = rag.load_config(CONFIG)
        if cfg["llm"].get("provider") == "anthropic" and not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY is not set (Secret dzhynsa-secrets)")
        answer, classify = (
            prompts.load(cfg["prompts"]["answer"]),
            prompts.load(cfg["prompts"]["classify"]),
        )
        state.update(
            cfg=cfg,
            version=rag.index_version(cfg),
            answer=answer,
            classify=classify,
            answer_t=lc.template(answer),
            classify_t=lc.template(classify),
            model=lc.chat_model(cfg["llm"]),
        )
        state["embeddings"] = lc.E5Embeddings(cfg)  # slowest part: ONNX session
        state["error"] = None
        print(f"ready: index {state['version']}, model {cfg['llm']['model']}", flush=True)
    except Exception as e:
        state["error"] = f"{e.__class__.__name__}: {str(e)[:300]}"
        print(f"not ready: {state['error']}", flush=True)


def _load() -> None:
    while state.get("error"):  # a missing key or config never gets traffic; retry
        _load_once()
        if state.get("error"):
            time.sleep(float(os.environ.get("LOAD_RETRY_S", "15")))


@app.on_event("startup")
def start() -> None:
    threading.Thread(target=_load, daemon=True).start()


def _engine():
    if "engine" not in state:
        from tse_dzhynsa_bot.warehouse import engine

        state["engine"] = engine()
    return state["engine"]


def _ready() -> None:
    if state.get("error"):
        raise HTTPException(503, f"not ready: {state['error']}")


class Timer:
    def __init__(self, endpoint: str):
        self.endpoint = endpoint

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, et, ev, tb):
        status = "200" if et is None else str(getattr(ev, "status_code", 500))
        REQUESTS.labels(self.endpoint, status).inc()
        LATENCY.labels(self.endpoint).observe(time.perf_counter() - self.t0)
        return False


def _bill(reply) -> dict:
    TOKENS.labels("in").inc(reply.prompt_tokens)
    TOKENS.labels("out").inc(reply.completion_tokens)
    COST.inc(reply.cost_usd)
    return {
        "tokens_in": reply.prompt_tokens,
        "tokens_out": reply.completion_tokens,
        "cost_usd": round(reply.cost_usd, 6),
        "latency_s": round(reply.latency_s, 3),
    }


def _retriever(k: int) -> lc.PgVectorRetriever:
    return lc.PgVectorRetriever(
        engine=_engine(), embeddings=state["embeddings"], index_version=state["version"], k=k
    )


def _search(query: str, k: int) -> list[dict]:
    try:
        docs = _retriever(k).invoke(query)
    except SQLAlchemyError as e:  # warehouse outside the cluster is down
        raise HTTPException(503, f"retrieval unavailable: {e.__class__.__name__}") from e
    return [lc.doc_to_hit(d) for d in docs]


@app.get("/livez")
def livez() -> dict:
    return {"status": "alive"}


@app.get("/health")
def health(response: Response) -> dict:
    if state.get("error"):
        response.status_code = 503
        return {"status": "not_ready", "error": state["error"], "git_sha": GIT_SHA}
    cfg = state["cfg"]
    return {
        "status": "ok",
        "llm": f"{cfg['llm'].get('provider')}/{cfg['llm']['model']}",
        "index_version": state["version"],
        "top_k": cfg["retrieval"]["top_k"],
        "prompt_answer_sha256": state["answer"].sha256[:12],
        "prompt_classify_sha256": state["classify"].sha256[:12],
        "git_sha": GIT_SHA,
    }


class RetrieveRequest(BaseModel):
    query: str
    k: int | None = None


@app.post("/retrieve")
def retrieve(req: RetrieveRequest) -> dict:
    with Timer("/retrieve"):
        _ready()
        k = req.k or state["cfg"]["retrieval"]["top_k"]
        return {"index_version": state["version"], "hits": _search(req.query, k)}


class AskRequest(BaseModel):
    question: str
    top_k: int | None = None


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    with Timer("/ask"):
        _ready()
        k = req.top_k or state["cfg"]["retrieval"]["top_k"]
        chain = lc.rag_chain(_retriever(k), state["answer_t"], state["model"])
        t0 = time.perf_counter()
        try:
            out = chain.invoke(req.question)
        except SQLAlchemyError as e:
            raise HTTPException(503, f"retrieval unavailable: {e.__class__.__name__}") from e
        reply = lc.reply(out["answer"], state["cfg"]["llm"], time.perf_counter() - t0)
        return {
            "answer": reply.text,
            "sources": [
                {"chunk_id": d.metadata["chunk_id"], "score": d.metadata["score"]}
                for d in out["docs"]
            ],
            "prompt_sha256": state["answer"].sha256[:12],
            **_bill(reply),
        }


class ClassifyRequest(BaseModel):
    text: str


@app.post("/classify")
def classify(req: ClassifyRequest) -> dict:
    with Timer("/classify"):
        _ready()
        t0 = time.perf_counter()
        msg = (state["classify_t"] | state["model"]).invoke({"post": req.text, "examples": ""})
        reply = lc.reply(msg, state["cfg"]["llm"], time.perf_counter() - t0)
        out = parse_json(reply.text) or {}
        is_ad = bool(out.get("is_ad", False))
        return {
            "is_ad": is_ad,
            "type": str(out.get("type", "commercial" if is_ad else "none")),
            "p": out.get("p"),
            "reason": out.get("reason", reply.text[:200]),
            "prompt_sha256": state["classify"].sha256[:12],
            **_bill(reply),
        }


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
