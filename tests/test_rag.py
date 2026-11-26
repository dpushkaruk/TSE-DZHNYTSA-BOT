import copy
from datetime import date

import pandas as pd
import pytest

from tse_dzhynsa_bot import prompts, rag


def test_chunk_text_short_post_is_one_chunk():
    assert rag.chunk_text("  коротко  ", 800, 100) == ["коротко"]
    assert rag.chunk_text("   ", 800, 100) == []


def test_chunk_text_windows_overlap_and_cover_the_end():
    body = "".join(str(i % 10) for i in range(250))
    chunks = rag.chunk_text(body, 100, 20)
    assert [len(c) for c in chunks] == [100, 100, 90]
    assert chunks[0][-20:] == chunks[1][:20]
    assert chunks[-1].endswith(body[-10:])


def test_chunk_text_rejects_overlap_not_smaller_than_size():
    with pytest.raises(ValueError):
        rag.chunk_text("abc", 10, 10)


def test_chunk_posts_ids():
    posts = pd.DataFrame(
        {"channel": ["k_dvizh"], "id": [7], "day": [date(2026, 10, 1)], "text_clean": ["x" * 150]}
    )
    out = rag.chunk_posts(posts, 100, 20)
    assert out["chunk_id"].tolist() == ["k_dvizh:7:0", "k_dvizh:7:1"]
    assert set(out["post_id"]) == {7}


def test_index_version_ignores_top_k_and_llm_but_not_chunking():
    cfg = rag.load_config()
    v = rag.index_version(cfg)
    other = copy.deepcopy(cfg)
    other["retrieval"]["top_k"] = 50
    other["llm"]["model"] = "something-else"
    assert rag.index_version(other) == v
    other["chunking"]["chunk_size"] += 1
    assert rag.index_version(other) != v


def test_config_prompts_exist_and_render(tmp_path):
    cfg = rag.load_config()
    for role, path in cfg["prompts"].items():
        p = prompts.load(path)
        assert len(p.sha256) == 64
        assert p.mlflow_params(role)[f"prompt_{role}_path"] == path
    cls = prompts.load(cfg["prompts"]["classify"])
    out = cls.render(post="Купуй зараз", examples="")
    assert "Купуй зараз" in out and '"is_ad"' in out


def test_prompt_hash_same_for_crlf(tmp_path):
    (tmp_path / "a.md").write_bytes(b"line1\nline2\n")
    (tmp_path / "b.md").write_bytes(b"line1\r\nline2\r\n")
    assert prompts.load("a.md", tmp_path).sha256 == prompts.load("b.md", tmp_path).sha256


def test_to_pgvector():
    import numpy as np

    assert rag.to_pgvector(np.array([0.5, -1.0])) == "[0.500000,-1.000000]"
