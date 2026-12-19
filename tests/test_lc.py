"""LangChain layer: same prompts, same retrieval, same context as the Lab 3 code."""

from datetime import date
from pathlib import Path

import pytest

from tse_dzhynsa_bot import lc, prompts, rag, rag_eval

PROMPTS = sorted(p.as_posix() for p in Path("prompts").glob("*.md") if p.stem != "agent_v1")


@pytest.mark.parametrize("path", PROMPTS)
def test_prompt_template_renders_like_the_file(path):
    p = prompts.load(path)
    t = lc.template(p)
    values = {v: f"<{v} {{json}} $x>" for v in t.input_variables}
    assert t.format(**values) == p.render(**values)
    assert t.metadata["sha256"] == p.sha256[:12]


class FakeEmbedder:
    def query(self, q):
        return [0.0]


def test_retriever_returns_rag_search_hits(monkeypatch):
    hits = [
        {
            "chunk_id": "a:1:0",
            "channel": "a",
            "post_id": 1,
            "day": date(2026, 11, 3),
            "text": "текст",
            "score": 0.91234,
        },
    ]
    monkeypatch.setattr(rag, "search", lambda eng, emb, q, k, v: hits[:k])
    emb = lc.E5Embeddings(embedder=FakeEmbedder())
    r = lc.PgVectorRetriever(engine=None, embeddings=emb, index_version="v", k=3)
    docs = r.invoke("питання")
    assert lc.doc_to_hit(docs[0])["chunk_id"] == "a:1:0" and docs[0].metadata["score"] == 0.9123
    assert lc.format_docs(docs) == rag_eval.format_context(hits)
