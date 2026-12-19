"""LangChain layer over the Lab 3 pieces: chat model, embeddings, retriever, prompts, chains.

The index, the embedding model and the prompt files stay the same as in Lab 3, so every
metric stays comparable; LangChain becomes the interface the services and the agent use:

    chat_model(llm_cfg)         -> ChatAnthropic (Claude Haiku 5.5, effort, no temperature)
    E5Embeddings(cfg)           -> langchain Embeddings over the ONNX e5 model (rag.Embedder)
    PgVectorRetriever(...)      -> langchain BaseRetriever over our pgvector table rag_chunks
                                   (same SQL as rag.search, same index_version)
    template(prompt)            -> PromptTemplate from a prompts/*.md file ($name -> {name}),
                                   the file's sha256 kept in its metadata
    rag_chain(retriever, ...)   -> LCEL: retriever -> context -> answer prompt -> model
    reply(msg, llm_cfg, t)      -> llm.Reply (text, tokens, latency, USD) from an AIMessage

LangSmith tracing is off unless LANGSMITH_TRACING=true and LANGSMITH_API_KEY are set; the
project's own traces (MLflow runs, the agent's JSONL) do not depend on it.
"""

import re
import time

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from langchain_core.prompts import PromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
from pydantic import ConfigDict

from tse_dzhynsa_bot import rag
from tse_dzhynsa_bot.llm import Reply, price
from tse_dzhynsa_bot.prompts import Prompt

PLACEHOLDER = re.compile(r"\$(\w+)")


def chat_model(llm_cfg: dict, max_tokens: int | None = None, timeout_s: float = 120):
    """The configured LLM as a LangChain chat model (Anthropic only; Ollama stays on llm.py)."""
    if llm_cfg.get("provider") != "anthropic":
        raise ValueError("LangChain chat model is set up for provider: anthropic only")
    from langchain_anthropic import ChatAnthropic

    kwargs = {"output_config": {"effort": llm_cfg["effort"]}} if llm_cfg.get("effort") else {}
    return ChatAnthropic(
        model=llm_cfg["model"],
        max_tokens=max_tokens or llm_cfg["max_tokens"],
        base_url=llm_cfg.get("base_url") or None,
        default_request_timeout=timeout_s,
        max_retries=4,
        **kwargs,
    )


def text_of(msg: AIMessage) -> str:
    if isinstance(msg.content, str):
        return msg.content.strip()
    return "".join(b.get("text", "") for b in msg.content if b.get("type") == "text").strip()


def usage(msg: AIMessage) -> tuple[int, int]:
    u = msg.usage_metadata or {}
    return int(u.get("input_tokens", 0)), int(u.get("output_tokens", 0))


def reply(msg: AIMessage, llm_cfg: dict, latency_s: float) -> Reply:
    tin, tout = usage(msg)
    return Reply(text_of(msg), tin, tout, latency_s, price(llm_cfg, tin, tout))


class LCChatClient:
    """`llm.make_client` for provider anthropic: the Lab 3 `.chat(prompt) -> Reply` contract
    (classifier, gold eval) on top of the LangChain chat model."""

    def __init__(self, llm_cfg: dict):
        self.cfg = llm_cfg
        self.model = chat_model(llm_cfg)

    def chat(self, prompt: str) -> Reply:
        t0 = time.perf_counter()
        msg = self.model.invoke(prompt)
        return reply(msg, self.cfg, time.perf_counter() - t0)

    def unload(self) -> None:
        """Nothing to unload on an API."""


def template(prompt: Prompt) -> PromptTemplate:
    """prompts/*.md use string.Template ($name); LangChain f-strings need {name}."""
    body = prompt.text.replace("{", "{{").replace("}", "}}")
    body = PLACEHOLDER.sub(lambda m: "{" + m.group(1) + "}", body)
    return PromptTemplate.from_template(
        body, metadata={"path": prompt.path, "sha256": prompt.sha256[:12]}
    )


class E5Embeddings(Embeddings):
    """multilingual-e5-small (ONNX, no torch) with its "query: " / "passage: " prefixes."""

    def __init__(self, cfg: dict | None = None, embedder: rag.Embedder | None = None):
        self.embedder = embedder or rag.Embedder(cfg)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embedder.passages(texts).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embedder.query(text).tolist()


class PgVectorRetriever(BaseRetriever):
    """Top-k chunks of one index_version from rag_chunks (exact cosine distance)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    engine: object
    embeddings: E5Embeddings
    index_version: str
    k: int = 5

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        hits = rag.search(self.engine, self.embeddings.embedder, query, self.k, self.index_version)
        return [
            Document(
                page_content=h["text"],
                metadata={
                    "chunk_id": h["chunk_id"],
                    "channel": h["channel"],
                    "post_id": int(h["post_id"]),
                    "day": str(h["day"]),
                    "score": round(float(h["score"]), 4),
                },
            )
            for h in hits
        ]


def doc_to_hit(d: Document) -> dict:
    return {**d.metadata, "text": d.page_content}


def format_docs(docs: list[Document]) -> str:
    """Same context format as Lab 3 (rag_eval.format_context)."""
    return "\n\n".join(
        f"[{d.metadata['chunk_id']}] ({d.metadata['day']}) {d.page_content}" for d in docs
    )


def rag_chain(retriever: BaseRetriever, answer: PromptTemplate, model):
    """question -> {docs, question, answer: AIMessage}."""
    to_prompt = RunnableLambda(
        lambda x: {"context": format_docs(x["docs"]), "question": x["question"]}
    )
    return RunnableParallel(
        docs=retriever, question=RunnablePassthrough()
    ) | RunnablePassthrough.assign(answer=to_prompt | answer | model)
