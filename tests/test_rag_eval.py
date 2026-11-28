import re

from tse_dzhynsa_bot import rag_eval


def h(ch, pid, n=0):
    return {"channel": ch, "post_id": pid, "chunk_id": f"{ch}:{pid}:{n}"}


def test_rank_counts_distinct_posts():
    hits = [h("a", 1), h("a", 1, 1), h("b", 2), h("c", 3)]
    assert rag_eval.rank_of_first_relevant(hits, {"b:2"}) == 2
    assert rag_eval.rank_of_first_relevant(hits, {"z:9"}) is None


def test_hit_rate_and_mrr():
    m = rag_eval.retrieval_metrics([1, 2, None, 5], 3)
    assert m["hit_rate_at_3"] == 0.5
    assert m["mrr_at_3"] == (1 + 0.5) / 4


def test_citation_regex():
    assert rag_eval.CITE.findall("Так [k_dvizh:84836:0], і [u_now:1:2].") == [
        "k_dvizh:84836:0",
        "u_now:1:2",
    ]


def test_eval_set_is_valid():
    qs = rag_eval.load_questions(rag_eval.DEFAULT_EVAL)
    assert len(qs) >= 30
    assert len({q["id"] for q in qs}) == len(qs)
    for q in qs:
        assert q["question"] and q["reference"] and q["relevant"]
        assert all(re.fullmatch(r"\w+:\d+", r) for r in q["relevant"])
        # a question must not name the channel it points at (string overlap)
        assert not any(r.split(":")[0].lower() in q["question"].lower() for r in q["relevant"])
