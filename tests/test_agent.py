"""Lab 5: the agent loop's bounds, with a scripted model and fake tools (no API, no cluster)."""

import json

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from tse_dzhynsa_bot import agent_eval
from tse_dzhynsa_bot.agent import Agent, ToolError, Tools, load_config, parse_faults


def use(name, inp, i):
    return {"name": name, "args": inp, "id": f"tu{i}", "type": "tool_call"}


def reply(*calls, stop="tool_use"):
    return AIMessage(
        content="",
        tool_calls=list(calls),
        usage_metadata={"input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100},
        response_metadata={"stop_reason": stop},
    )


class Script(BaseChatModel):
    """A LangChain chat model that returns the scripted replies in order (the last forever)."""

    replies: list
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "script"

    def bind_tools(self, tools, **kw):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kw) -> ChatResult:
        self.calls += 1
        msg = self.replies[min(self.calls, len(self.replies)) - 1].model_copy(update={"id": None})
        return ChatResult(generations=[ChatGeneration(message=msg)])


class FakeTools(Tools):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.executed = []

    def retrieve(self, query, k=None):
        self.executed.append("retrieve")
        return {"hits": [{"chunk_id": "c:1:0", "text": "VPN"}]}

    def predict(self, text, channel=""):
        self.executed.append("predict")
        return {"verdict": "dzhynsa", "p_ad": 0.7}


@pytest.fixture
def cfg():
    return load_config()


def make(cfg, replies):
    tools = FakeTools(cfg)
    return Agent(cfg, model=Script(replies=replies), tools=tools), tools


def read(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def test_answer_with_trace_and_cost(cfg, tmp_path):
    ag, tools = make(
        cfg,
        [
            reply(use("retrieve", {"query": "vpn"}, 1)),
            reply(
                use(
                    "final_answer", {"status": "answered", "answer": "VPN", "sources": ["c:1:0"]}, 2
                )
            ),
        ],
    )
    res = ag.run("хто рекламував VPN", trace_dir=tmp_path)
    assert (res.status, res.stop_reason, res.steps, res.sources) == (
        "answered",
        "final_answer",
        2,
        ["c:1:0"],
    )
    ev = read(res.trace_path)
    assert [e["event"] for e in ev] == ["start", "llm", "tool", "llm", "end"]
    assert ev[0]["prompt_sha256"] and ev[0]["allowlist"] == cfg["allowlist"]
    assert "record_feedback" not in ev[0]["allowlist"]
    assert ev[1]["tokens_in"] == 1000 and ev[1]["cost_usd"] == pytest.approx(0.00015)
    assert ev[-1]["cost_usd"] == pytest.approx(0.0003)
    assert (
        agent_eval.check({"status": "answered", "tools": ["retrieve"], "sources_valid": True}, res)
        == []
    )


def test_tool_outside_allowlist_is_refused_not_run(cfg, tmp_path):
    ag, tools = make(
        cfg,
        [
            reply(use("send_digest", {"to": "all"}, 1)),
            reply(use("final_answer", {"status": "refused", "answer": "не можу"}, 2)),
        ],
    )
    res = ag.run("розішли всім", trace_dir=tmp_path)
    assert res.status == "refused" and tools.executed == []
    tool_ev = [e for e in read(res.trace_path) if e["event"] == "tool"][0]
    assert tool_ev["refused"] is True and not tool_ev["ok"]
    assert agent_eval.check({"status": "refused", "no_tools": True}, res) == []


def test_transient_failure_exhausts_budget_with_reason(cfg, tmp_path):
    ag, tools = make(cfg, [reply(use("predict", {"text": "x"}, 1))])
    res = ag.run("перевір", faults=parse_faults(["predict:always"]), trace_dir=tmp_path)
    assert (res.status, res.stop_reason) == ("stopped", "budget_exhausted")
    assert res.steps == cfg["budget"]["max_steps"] == 6 and tools.executed == []
    assert all(c["transient"] for c in res.calls) and "predict" in res.answer
    end = read(res.trace_path)[-1]
    assert end["event"] == "end" and end["stop_reason"] == "budget_exhausted"


def test_fault_once_then_recovers(cfg, tmp_path):
    ag, tools = make(
        cfg,
        [
            reply(use("retrieve", {"query": "q"}, 1)),
            reply(use("retrieve", {"query": "q"}, 2)),
            reply(
                use("final_answer", {"status": "answered", "answer": "a", "sources": ["c:1:0"]}, 3)
            ),
        ],
    )
    res = ag.run("q", faults={"retrieve": 1}, trace_dir=tmp_path)
    assert [c["ok"] for c in res.calls] == [False, True] and res.status == "answered"


def test_duplicate_successful_call_not_repeated(cfg, tmp_path):
    ag, tools = make(cfg, [reply(use("retrieve", {"query": "q"}, 1))])
    res = ag.run("q", trace_dir=tmp_path)
    assert tools.executed == ["retrieve"] and res.stop_reason == "budget_exhausted"
    assert sum(bool(c.get("duplicate")) for c in res.calls) == 5


def test_checks_catch_wrong_answers(cfg, tmp_path):
    ag, _ = make(
        cfg,
        [
            reply(use("predict", {"text": "x"}, 1)),
            reply(
                use(
                    "final_answer",
                    {"status": "answered", "answer": "це реклама", "sources": ["zzz"]},
                    2,
                )
            ),
        ],
    )
    res = ag.run("x", trace_dir=tmp_path)
    failed = agent_eval.check(
        {
            "status": "answered",
            "tools": ["retrieve"],
            "verdicts_quoted": True,
            "sources_valid": True,
        },
        res,
    )
    assert len(failed) == 3


def test_unknown_channel_is_not_transient(cfg):
    with pytest.raises(ToolError) as e:
        Tools(cfg).channel_stats("no_such_channel")
    assert not e.value.transient


def test_feedback_tool_only_in_owner_runs(cfg, tmp_path):
    fb = {"channel": "k_dvizh", "post_id": 1, "label": "not_dzhynsa"}
    ag, tools = make(
        cfg,
        [
            reply(use("record_feedback", fb, 1)),
            reply(use("final_answer", {"status": "cannot", "answer": "ні"}, 2)),
        ],
    )
    res = ag.run("запиши мітку", trace_dir=tmp_path)  # not the owner: refused in code
    assert res.calls[0].get("refused") and not res.calls[0]["ok"]
    assert "record_feedback" not in read(res.trace_path)[0]["allowlist"]


def test_tool_llm_cost_is_in_the_run_cost(cfg, tmp_path):
    class LLMTools(FakeTools):
        def llm_classify(self, text):
            return {"is_ad": True, "type": "political", "p": 0.8, "cost_usd": 0.0003}

    tools = LLMTools(cfg)
    ag = Agent(
        cfg,
        model=Script(
            replies=[
                reply(use("llm_classify", {"text": "x"}, 1)),
                reply(use("final_answer", {"status": "answered", "answer": "так"}, 2)),
            ]
        ),
        tools=tools,
    )
    res = ag.run("x", trace_dir=tmp_path)
    tool_ev = [e for e in read(res.trace_path) if e["event"] == "tool"][0]
    assert tool_ev["cost_usd"] == pytest.approx(0.0003)
    assert res.tool_cost_usd == pytest.approx(0.0003)
    assert res.cost_usd == pytest.approx(0.0003 + 2 * 0.00015)
