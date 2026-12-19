"""Lab 5 agent on LangChain + LangGraph: Claude Haiku 5.5 (ChatAnthropic) with tool calling.

    uv run --env-file .env python -m tse_dzhynsa_bot.agent "Чи це джинса: ..."
    ... --fault predict:always   # the tool fails on purpose (transient 503)

The loop is a LangGraph StateGraph with two nodes:
    agent  -- ChatAnthropic.bind_tools(...) decides: call tools, or final_answer
    tools  -- runs the requested LangChain tools (StructuredTool) behind the code-level guards
    START -> agent -> (tool calls?) -> tools -> (final_answer or budget spent?) -> END / agent
One step = one model call. The run stops when
  - the model calls final_answer (status answered | cannot | refused), or
  - the step budget (configs/agent.yaml budget.max_steps) is spent: status `stopped`,
    `stop_reason: budget_exhausted` and a stated reason (which tool kept failing), or
  - the model ends its turn without tools (its text becomes the answer).
LangGraph's recursion_limit (2 * budget + 2) is a second, framework-level backstop.

Bounds enforced in code, not only in the prompt (`tools_node`):
  - allowlist: a tool name outside configs/agent.yaml `allowlist` is refused, logged as
    `refused` in the trace and never executed;
  - the model is given no tool that writes anything: no send, publish, promote, threshold;
  - an identical call (same tool, same arguments) that already succeeded is not executed
    again; the model gets an error and the trace marks it `duplicate`;
  - every tool call has a timeout; timeouts, connection errors and 5xx are `transient`.

Tools are LangChain StructuredTools over the project's own services: `retrieve` -> llm
service /retrieve (Lab 3 pgvector index, served through the LangChain PgVectorRetriever),
`predict` -> ml service /predict (Lab 4 champion on Minikube), `channel_stats` -> warehouse
posts_clean, `day_suspects` -> warehouse predictions of the daily batch (the digest source).
`--fault tool:always|once|N` makes a tool fail with a transient error.

Every run writes traces/agent/<task_id>__<run_id>.jsonl through a LangChain callback handler
(`JsonlTrace`): start (task, model, prompt sha256, budget, allowlist, git sha), one `llm`
line per step (tokens, cost, latency, stop reason, tool calls), one `tool` line per call
(input, output, ok / error / transient / refused / duplicate, latency), and `end`.
LangSmith is optional: LANGSMITH_TRACING=true plus a key sends the same run there too.
"""

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal, TypedDict

import yaml
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from tse_dzhynsa_bot import lc, prompts
from tse_dzhynsa_bot.llm import price

ROOT = prompts.ROOT
DEFAULT_CONFIG = ROOT / "configs" / "agent.yaml"
CHANNELS = ROOT / "configs" / "channels.yaml"
FINAL = "final_answer"
LLM_VERDICTS_DDL = """CREATE TABLE IF NOT EXISTS llm_verdicts (
    channel TEXT NOT NULL, post_id BIGINT NOT NULL, created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    is_ad BOOLEAN NOT NULL, type TEXT, p DOUBLE PRECISION, reason TEXT, prompt_sha256 TEXT,
    cost_usd DOUBLE PRECISION)"""
FEEDBACK_DDL = """CREATE TABLE IF NOT EXISTS feedback (
    id BIGSERIAL PRIMARY KEY, created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    channel TEXT NOT NULL, post_id BIGINT NOT NULL,
    label TEXT NOT NULL CHECK (label IN ('dzhynsa', 'not_dzhynsa', 'ad')),
    note TEXT, source TEXT NOT NULL, run_id TEXT,
    p_ad DOUBLE PRECISION, model_verdict TEXT, model_version TEXT)"""
STATUSES = ("answered", "cannot", "refused")


class RetrieveArgs(BaseModel):
    query: str = Field(description="search query, Ukrainian or Russian")
    k: int | None = Field(None, ge=1, le=10, description="how many chunks, default 5")


class PredictArgs(BaseModel):
    text: str = Field(description="post text as published")
    channel: str = Field("", description="channel username, if known")


class StatsArgs(BaseModel):
    channel: str = Field(description="channel username, e.g. ssternenko")
    days: int | None = Field(None, ge=1, description="window in days, default 30")


class ClassifyArgs(BaseModel):
    text: str = Field(description="post text as published")


class SuspectsArgs(BaseModel):
    day: str | None = Field(None, description="YYYY-MM-DD; default: the last scored day")
    n: int | None = Field(None, ge=1, le=10, description="how many posts, default 5")


class FeedbackArgs(BaseModel):
    channel: str = Field(description="channel username of the post")
    post_id: int = Field(description="Telegram post id (the number in the t.me link)")
    label: Literal["dzhynsa", "not_dzhynsa", "ad"] = Field(
        description="the owner's verdict: dzhynsa (hidden ad), not_dzhynsa, ad (marked ad)"
    )
    note: str = Field("", description="the owner's reason, short")


class FinalArgs(BaseModel):
    status: Literal["answered", "cannot", "refused"]
    answer: str = Field(description="the answer to the user, Ukrainian")
    sources: list[str] = Field(
        default_factory=list, description="chunk_id values from retrieve the answer relies on"
    )


TOOL_SPECS = {
    "retrieve": (
        RetrieveArgs,
        "Search the posts of the project's Telegram channels (pgvector index, November 2026 "
        "and later). Returns the top-k chunks with chunk_id, channel, post_id, day, score, "
        "text and a t.me link.",
    ),
    "predict": (
        PredictArgs,
        "Verdict of the production model (TF-IDF champion) for one post text: "
        "verdict ad | dzhynsa | regular, p_ad, whether the text has an ad mark, model version.",
    ),
    "llm_classify": (
        ClassifyArgs,
        "Second opinion on one post from the LLM classifier (Claude Haiku, prompt classify_v3, "
        "llm service /classify): is_ad, type commercial | political | none, p, a written "
        "reason. Much better than predict on unmarked and political ads (gold set recall "
        "commercial 0.96 / political 0.36 vs 0.37 / 0.04), costs ≈ $0.0003 per call.",
    ),
    "day_suspects": (
        SuspectsArgs,
        "The day's suspects from the daily cascade: the unmarked posts with the highest P(ad) "
        "from the batch scoring (TF-IDF), each also judged by the LLM classifier (cached). Per "
        "post: channel, post id, t.me link, p_ad, verdict (TF-IDF), llm {is_ad, type, p, "
        "reason}, suspect (TF-IDF dzhynsa or LLM is_ad), text; plus the day's counts per "
        "verdict. The source for a daily digest.",
    ),
    "record_feedback": (
        FeedbackArgs,
        "Save the OWNER's verdict on one post (agrees or disagrees with the model) as a label "
        "for retraining. Only when the owner says it; one call per post. Owner runs only.",
    ),
    "channel_stats": (
        StatsArgs,
        "Posts and marked ads of one channel over the last `days` days of loaded data: "
        "n_posts, n_marked_ads, marked_share, window.",
    ),
}
FINAL_DESC = "End the task. Call exactly once, as the last call."


def load_config(path: Path | str = DEFAULT_CONFIG) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True
        )
        return out.stdout.strip() or os.environ.get("GIT_SHA", "unknown")
    except OSError:
        return os.environ.get("GIT_SHA", "unknown")


class ToolError(Exception):
    def __init__(self, message: str, transient: bool):
        super().__init__(message)
        self.transient = transient


def http_post(url: str, body: dict, timeout_s: float) -> dict:
    req = urllib.request.Request(
        url, json.dumps(body).encode("utf-8"), {"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:200]
        raise ToolError(f"HTTP {e.code}: {detail}", transient=e.code >= 500 or e.code == 429) from e
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        raise ToolError(f"unreachable: {e.__class__.__name__}: {e}", transient=True) from e


def parse_faults(specs: list[str] | dict | None) -> dict[str, int]:
    """`predict:always`, `retrieve:once`, `predict:2` -> number of calls that fail."""
    if not specs:
        return {}
    items = specs.items() if isinstance(specs, dict) else (s.split(":", 1) for s in specs)
    out = {}
    for name, mode in items:
        mode = str(mode)
        out[name] = 10**9 if mode == "always" else 1 if mode == "once" else int(mode)
    return out


class Tools:
    """The project's services behind the allowlisted tool names."""

    def __init__(self, cfg: dict, faults: dict[str, int] | None = None, engine=None):
        self.cfg = cfg["tools"]
        self.timeout = cfg["budget"]["tool_timeout_s"]
        self.faults = dict(faults or {})
        self._engine = engine
        self.source, self.run_id = "owner_telegram", ""  # written into feedback rows
        self.channels = yaml.safe_load(CHANNELS.read_text(encoding="utf-8"))["channels"]

    def call(self, name: str, args: dict) -> dict:
        if self.faults.get(name, 0) > 0:
            self.faults[name] -= 1
            raise ToolError(f"{name}: 503 Service Unavailable (injected fault)", transient=True)
        return getattr(self, name)(**args)

    def retrieve(self, query: str, k: int | None = None) -> dict:
        c = self.cfg["retrieve"]
        out = http_post(c["url"], {"query": query, "k": int(k or c["k"])}, self.timeout)
        hits = [
            {
                "chunk_id": h["chunk_id"],
                "channel": h["channel"],
                "post_id": h["post_id"],
                "day": h["day"],
                "score": h["score"],
                "link": f"https://t.me/{h['channel']}/{h['post_id']}",
                "text": h["text"][: c["text_chars"]],
            }
            for h in out["hits"]
        ]
        return {"index_version": out.get("index_version"), "hits": hits}

    def predict(self, text: str, channel: str = "") -> dict:
        if not text.strip():
            raise ToolError("empty text", transient=False)
        return http_post(
            self.cfg["predict"]["url"], {"text": text, "channel": channel}, self.timeout
        )

    def _db(self):
        if self._engine is None:
            from tse_dzhynsa_bot.warehouse import engine

            self._engine = engine()
        return self._engine

    def record_feedback(self, channel: str, post_id: int, label: str, note: str = "") -> dict:
        """The one write the agent may do: an owner's label, appended (never updated)."""
        from sqlalchemy import text as sql

        name = channel.strip().removeprefix("https://").removeprefix("t.me/").lstrip("@")
        match = [ch for ch in self.channels if ch.lower() == name.lower()]
        if not match:
            raise ToolError(f"unknown channel {channel!r}; known: {self.channels}", False)
        if label not in ("dzhynsa", "not_dzhynsa", "ad"):
            raise ToolError(f"label must be dzhynsa | not_dzhynsa | ad, got {label!r}", False)
        try:
            with self._db().begin() as con:
                con.execute(sql(FEEDBACK_DDL))
                pred = con.execute(
                    sql(
                        "SELECT p_ad, verdict, model_version FROM predictions "
                        "WHERE channel = :c AND id = :i ORDER BY scored_at DESC LIMIT 1"
                    ),
                    {"c": match[0], "i": int(post_id)},
                ).first()
                fid = con.execute(
                    sql(
                        "INSERT INTO feedback (channel, post_id, label, note, source, run_id, "
                        "p_ad, model_verdict, model_version) VALUES (:c, :i, :l, :n, :s, :r, "
                        ":p, :v, :m) RETURNING id"
                    ),
                    {
                        "c": match[0],
                        "i": int(post_id),
                        "l": label,
                        "n": note[:500],
                        "s": self.source,
                        "r": self.run_id,
                        "p": pred[0] if pred else None,
                        "v": pred[1] if pred else None,
                        "m": pred[2] if pred else None,
                    },
                ).scalar_one()
        except Exception as e:
            raise ToolError(
                f"warehouse: {e.__class__.__name__}", "Operational" in str(type(e))
            ) from e
        out = {
            "feedback_id": fid,
            "channel": match[0],
            "post_id": int(post_id),
            "label": label,
            "source": self.source,
        }
        if pred:
            out |= {
                "model_verdict": pred[1],
                "p_ad": round(float(pred[0]), 3),
                "agrees_with_model": (label == "not_dzhynsa") == (pred[1] == "regular"),
            }
        return out

    def llm_classify(self, text: str) -> dict:
        if not text.strip():
            raise ToolError("empty text", transient=False)
        out = http_post(self.cfg["llm_classify"]["url"], {"text": text}, self.timeout)
        return {
            "is_ad": bool(out["is_ad"]),
            "type": out.get("type", "none"),
            "p": out.get("p"),
            "reason": out.get("reason", ""),
            "prompt_sha256": out.get("prompt_sha256"),
            "tokens_in": out.get("tokens_in", 0),
            "tokens_out": out.get("tokens_out", 0),
            "cost_usd": out.get("cost_usd", 0.0),  # the trace adds it to the run's cost
        }

    def _cascade(self, con, posts: list[dict]) -> float:
        """LLM verdict for each candidate, cached in llm_verdicts (new ones in parallel)."""
        from concurrent.futures import ThreadPoolExecutor

        from sqlalchemy import text as sql

        con.execute(sql(LLM_VERDICTS_DDL))
        cached = {}
        for p in posts:
            row = con.execute(
                sql(
                    "SELECT is_ad, type, p, reason FROM llm_verdicts WHERE channel = :c AND "
                    "post_id = :i ORDER BY created_at DESC LIMIT 1"
                ),
                {"c": p["channel"], "i": p["post_id"]},
            ).first()
            if row is not None:
                cached[id(p)] = tuple(row)
        todo = [p for p in posts if id(p) not in cached]
        with ThreadPoolExecutor(5) as pool:
            fresh = list(pool.map(lambda p: self.llm_classify(p["_full"]), todo))
        spent = 0.0
        for p, v in zip(todo, fresh, strict=True):
            spent += v["cost_usd"]
            con.execute(
                sql(
                    "INSERT INTO llm_verdicts (channel, post_id, is_ad, type, p, reason, "
                    "prompt_sha256, cost_usd) VALUES (:c, :i, :a, :t, :p, :r, :s, :u)"
                ),
                {
                    "c": p["channel"],
                    "i": p["post_id"],
                    "a": v["is_ad"],
                    "t": v["type"],
                    "p": v["p"],
                    "r": v["reason"],
                    "s": v["prompt_sha256"],
                    "u": v["cost_usd"],
                },
            )
            cached[id(p)] = (v["is_ad"], v["type"], v["p"], v["reason"])
        for p in posts:
            p.pop("_full", None)
            row = cached[id(p)]
            p["llm"] = {"is_ad": bool(row[0]), "type": row[1], "p": row[2], "reason": row[3]}
            p["suspect"] = p["verdict"] == "dzhynsa" or bool(row[0])
        return spent

    def day_suspects(self, day: str | None = None, n: int | None = None) -> dict:
        from sqlalchemy import text as sql

        c = self.cfg["day_suspects"]
        n = min(int(n or c["default_n"]), 10)
        k = max(n, int(c.get("cascade_k", n)))
        try:
            with self._db().connect() as con:
                d = day or con.execute(sql("SELECT max(day) FROM predictions")).scalar_one()
                counts = dict(
                    con.execute(
                        sql("SELECT verdict, count(*) FROM predictions WHERE day = :d GROUP BY 1"),
                        {"d": d},
                    ).all()
                )
                rows = con.execute(
                    sql(
                        "SELECT p.channel, p.id, p.p_ad, p.verdict, p.threshold, c.text_clean "
                        "FROM predictions p JOIN posts_clean c USING (channel, id) "
                        "WHERE p.day = :d AND p.label_ad = 0 ORDER BY p.p_ad DESC LIMIT :n"
                    ),
                    {"d": d, "n": k},
                ).all()
            posts = [
                {
                    "channel": r[0],
                    "post_id": int(r[1]),
                    "link": f"https://t.me/{r[0]}/{r[1]}",
                    "p_ad": round(float(r[2]), 3),
                    "verdict": r[3],
                    "text": r[5][: c["text_chars"]],
                    "_full": r[5],
                }
                for r in rows
            ]
            with self._db().begin() as con:
                spent = self._cascade(con, posts)
        except ToolError:
            raise
        except Exception as e:  # warehouse down or a bad date
            transient = "OperationalError" in e.__class__.__name__
            raise ToolError(f"warehouse: {e.__class__.__name__}", transient) from e
        if not counts:
            raise ToolError(f"no scored posts for day {d}", transient=False)
        # suspects first (LLM-flagged by its p, then TF-IDF ones), then the rest; n returned
        posts.sort(key=lambda p: (not p["suspect"], -(p["llm"]["p"] or 0), -p["p_ad"]))
        return {
            "day": str(d),
            "counts": counts,
            "threshold": round(float(rows[0][4]), 3) if rows else None,
            "cascade": f"top {k} unmarked posts by TF-IDF P(ad) judged by the LLM",
            "n_suspects": sum(p["suspect"] for p in posts),
            "posts": posts[:n],
            "cost_usd": round(spent, 6),  # new LLM verdicts of this call (cached ones are free)
        }

    def channel_stats(self, channel: str, days: int | None = None) -> dict:
        c = self.cfg["channel_stats"]
        days = min(int(days or c["default_days"]), c["max_days"])
        name = channel.strip().removeprefix("https://").removeprefix("t.me/").lstrip("@")
        match = [ch for ch in self.channels if ch.lower() == name.lower()]
        if not match:
            raise ToolError(f"unknown channel {channel!r}; known: {self.channels}", False)
        from sqlalchemy import text as sql

        try:
            with self._db().connect() as con:
                last = con.execute(sql("SELECT max(day) FROM posts_clean")).scalar_one()
                row = con.execute(
                    sql(
                        "SELECT count(*), coalesce(sum(label_ad), 0) FROM posts_clean "
                        "WHERE channel = :c AND day > CAST(:d AS date) - :w AND day <= :d"
                    ),
                    {"c": match[0], "d": last, "w": days},
                ).one()
        except ToolError:
            raise
        except Exception as e:  # warehouse down
            raise ToolError(f"warehouse unavailable: {e.__class__.__name__}", True) from e
        n, ads = int(row[0]), int(row[1])
        return {
            "channel": match[0],
            "window": f"{days} days up to {last}",
            "n_posts": n,
            "n_marked_ads": ads,
            "marked_share": round(ads / n, 4) if n else 0.0,
        }


@dataclass
class Result:
    run_id: str
    task_id: str
    status: str  # answered | cannot | refused | stopped
    stop_reason: str  # final_answer | budget_exhausted | end_turn | model_refusal
    answer: str
    sources: list[str]
    steps: int
    calls: list[dict] = field(default_factory=list)  # every tool call, as in the trace
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    trace_path: str = ""
    tool_cost_usd: float = 0.0  # part of cost_usd spent by LLM calls inside tools


def lc_tools(tools: "Tools", names: tuple[str, ...]) -> list[StructuredTool]:
    """The allowlisted services as LangChain tools; `final_answer` only ends the run."""

    def bind(name):
        return lambda **kw: tools.call(name, {k: v for k, v in kw.items() if v is not None})

    out = [
        StructuredTool.from_function(
            func=bind(n), name=n, description=TOOL_SPECS[n][1], args_schema=TOOL_SPECS[n][0]
        )
        for n in names
    ]
    out.append(
        StructuredTool.from_function(
            func=lambda **kw: "ok", name=FINAL, description=FINAL_DESC, args_schema=FinalArgs
        )
    )
    return out


def _short(obj, n: int = 2000):
    s = json.dumps(obj, ensure_ascii=False, default=str)
    return obj if len(s) <= n else s[:n] + "…"


class JsonlTrace(BaseCallbackHandler):
    """LangChain callback: one JSON line per model step and per tool call, with cost."""

    def __init__(self, path: Path, llm_cfg: dict):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path, self.llm_cfg = path, llm_cfg
        self.f = path.open("w", encoding="utf-8")
        self.step = 0
        self.tokens_in = self.tokens_out = 0
        self.cost_usd = 0.0
        self.tool_cost_usd = 0.0  # LLM calls made inside tools (llm_classify, the cascade)
        self._runs: dict = {}

    def write(self, event: str, **fields) -> None:
        rec = {"event": event, "ts": datetime.now(UTC).isoformat(timespec="milliseconds"), **fields}
        self.f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        self.f.flush()

    def close(self) -> None:
        self.f.close()

    def on_chat_model_start(self, serialized, messages, *, run_id, **kw) -> None:
        self._runs[run_id] = time.perf_counter()

    def on_llm_end(self, response, *, run_id, **kw) -> None:
        msg = response.generations[0][0].message
        tin, tout = lc.usage(msg)
        cost = price(self.llm_cfg, tin, tout)
        self.tokens_in += tin
        self.tokens_out += tout
        self.cost_usd += cost
        self.write(
            "llm",
            step=self.step,
            stop_reason=msg.response_metadata.get("stop_reason"),
            tokens_in=tin,
            tokens_out=tout,
            cost_usd=round(cost, 7),
            latency_s=round(time.perf_counter() - self._runs.pop(run_id, time.perf_counter()), 3),
            text=lc.text_of(msg),
            tool_calls=[{"name": c["name"], "input": c["args"]} for c in msg.tool_calls],
        )

    def on_tool_start(self, serialized, input_str, *, run_id, inputs=None, **kw) -> None:
        self._runs[run_id] = (serialized.get("name"), inputs, time.perf_counter())

    def _tool_line(self, run_id, **fields) -> None:
        name, inputs, t0 = self._runs.pop(run_id)
        self.write(
            "tool",
            step=self.step,
            name=name,
            input=inputs,
            latency_s=round(time.perf_counter() - t0, 3),
            **fields,
        )

    def on_tool_end(self, output, *, run_id, **kw) -> None:
        # our own services cost nothing per call, except an LLM call inside a tool
        cost = float(output.get("cost_usd", 0.0)) if isinstance(output, dict) else 0.0
        self.tool_cost_usd += cost
        self._tool_line(run_id, ok=True, output=_short(output), cost_usd=round(cost, 7))

    def on_tool_error(self, error, *, run_id, **kw) -> None:
        self._tool_line(
            run_id,
            ok=False,
            cost_usd=0.0,
            error=str(error),
            transient=getattr(error, "transient", False),
        )


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    steps: int
    final: dict | None
    stop: str | None  # model_refusal | end_turn, set by the agent node


class Agent:
    def __init__(self, cfg: dict | None = None, model=None, tools: Tools | None = None):
        self.cfg = cfg or load_config()
        self.llm = self.cfg["llm"]
        self.prompt = prompts.load(self.cfg["prompt"])
        self.allowlist = tuple(self.cfg["allowlist"])  # read-only: every run
        self.owner_tools = tuple(self.cfg.get("owner_allowlist", []))  # + the owner's runs
        self.max_steps = int(self.cfg["budget"]["max_steps"])
        self._tools = tools
        base = model or lc.chat_model(self.llm)
        t = tools or Tools(self.cfg)
        self.models = {
            False: base.bind_tools(lc_tools(t, self.allowlist)),
            True: base.bind_tools(lc_tools(t, self.allowlist + self.owner_tools)),
        }

    def graph(self, tools: Tools, trace: JsonlTrace, calls: list[dict], owner: bool = False):
        allowed = self.allowlist + (self.owner_tools if owner else ())
        model = self.models[owner]
        by_name = {t.name: t for t in lc_tools(tools, allowed)}
        done: dict[str, int] = {}
        system = SystemMessage(self.prompt.text)

        def agent_node(state: AgentState, config: RunnableConfig) -> dict:
            trace.step = state["steps"] + 1
            msg = model.invoke([system, *state["messages"]], config)
            upd: dict = {"messages": [msg], "steps": trace.step}
            if msg.response_metadata.get("stop_reason") == "refusal":
                upd["stop"] = "model_refusal"
            elif not msg.tool_calls:
                upd["stop"] = "end_turn"
            return upd

        def tools_node(state: AgentState, config: RunnableConfig) -> dict:
            out, final, step = [], None, state["steps"]
            for tc in state["messages"][-1].tool_calls:
                name, args = tc["name"], tc["args"]
                if name == FINAL:
                    final = dict(args)
                    out.append(ToolMessage("ok", tool_call_id=tc["id"]))
                    continue
                rec = {"step": step, "name": name, "input": args, "ok": False}
                if name not in allowed:  # the allowlist boundary: never executed
                    rec.update(refused=True, error=f"tool {name!r} is not in the allowlist")
                    trace.write("tool", **rec, cost_usd=0.0)
                    content = f"refused: {rec['error']}; allowed: {list(allowed)}"
                else:
                    key = json.dumps([name, args], sort_keys=True, ensure_ascii=False)
                    if key in done:
                        rec.update(duplicate=True, error=f"same call succeeded at step {done[key]}")
                        trace.write("tool", **rec, cost_usd=0.0)
                        content = f"duplicate: {rec['error']}; use that result"
                    else:
                        try:
                            res = by_name[name].invoke(args, config)
                            rec.update(ok=True, output=res)
                            done[key] = step
                            content = json.dumps(res, ensure_ascii=False, default=str)
                        except ToolError as e:
                            rec.update(error=str(e), transient=e.transient)
                            content = json.dumps({"error": str(e), "transient": e.transient})
                        except Exception as e:  # bad arguments (traced by on_tool_error)
                            rec.update(error=f"bad arguments: {e}", transient=False)
                            content = json.dumps({"error": rec["error"], "transient": False})
                calls.append(rec)
                status = "success" if rec["ok"] else "error"
                out.append(ToolMessage(content, tool_call_id=tc["id"], status=status))
            return {"messages": out, "final": final}

        def after_agent(state: AgentState) -> str:
            return END if state.get("stop") else "tools"

        def after_tools(state: AgentState) -> str:
            if state.get("final") is not None or state["steps"] >= self.max_steps:
                return END
            return "agent"

        g = StateGraph(AgentState)
        g.add_node("agent", agent_node)
        g.add_node("tools", tools_node)
        g.add_edge(START, "agent")
        g.add_conditional_edges("agent", after_agent, ["tools", END])
        g.add_conditional_edges("tools", after_tools, ["agent", END])
        return g.compile()

    def run(
        self,
        task: str,
        task_id: str = "adhoc",
        faults: dict[str, int] | None = None,
        trace_dir: Path | str | None = None,
        history: list | None = None,
        owner: bool = False,
        source: str = "owner_telegram",
    ) -> Result:
        """`history`: earlier turns of the conversation as LangChain messages (the bot's chat
        memory); `owner`: the task comes from the owner, so the owner tools (record_feedback)
        are bound and allowed for this run only."""
        run_id = f"{datetime.now(UTC):%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:6]}"
        tdir = Path(trace_dir) if trace_dir else ROOT / self.cfg["traces"]
        trace = JsonlTrace(tdir / f"{task_id}__{run_id}.jsonl", self.llm)
        tools = self._tools or Tools(self.cfg)
        tools.faults = dict(faults or {})
        tools.source, tools.run_id = source, run_id
        history = list(history or [])
        trace.write(
            "start",
            run_id=run_id,
            task_id=task_id,
            task=task,
            framework="langgraph",
            model=self.llm["model"],
            effort=self.llm.get("effort"),
            max_steps=self.max_steps,
            allowlist=list(self.allowlist + (self.owner_tools if owner else ())),
            owner=owner,
            history_messages=len(history),
            prompt=self.prompt.path,
            prompt_sha256=self.prompt.sha256[:12],
            faults={k: ("always" if v >= 10**9 else v) for k, v in (faults or {}).items()},
            git_sha=git_sha(),
        )
        calls: list[dict] = []
        t0 = time.perf_counter()
        state = self.graph(tools, trace, calls, owner).invoke(
            {"messages": [*history, HumanMessage(task)], "steps": 0, "final": None, "stop": None},
            {
                "callbacks": [trace],
                "recursion_limit": 2 * self.max_steps + 2,
                "run_name": "dzhynsa-agent",
                "tags": [task_id],
                "metadata": {"run_id": run_id, "prompt_sha256": self.prompt.sha256[:12]},
            },
        )
        res = Result(run_id, task_id, "stopped", "budget_exhausted", "", [], state["steps"], calls)
        final, last = state.get("final"), state["messages"][-1]
        if final is not None:
            res.status = final.get("status") if final.get("status") in STATUSES else "answered"
            res.stop_reason, res.answer = "final_answer", str(final.get("answer", ""))
            res.sources = [str(s) for s in final.get("sources") or []]
        elif state.get("stop") == "model_refusal":
            res.status, res.stop_reason, res.answer = "refused", "model_refusal", lc.text_of(last)
        elif state.get("stop") == "end_turn":
            res.answer = lc.text_of(last)
            res.status, res.stop_reason = ("answered" if res.answer else "cannot"), "end_turn"
        else:  # budget spent without a final answer: stop and say why
            failed = [c for c in calls if not c["ok"]]
            why = failed[-1]["error"] if failed else "no final answer"
            names = sorted({c["name"] for c in failed}) or ["-"]
            res.answer = (
                f"Зупинено: вичерпано бюджет {self.max_steps} кроків без відповіді. "
                f"Інструмент {', '.join(names)} повертав помилку ({why}). Спробуйте пізніше."
            )
        res.tokens_in, res.tokens_out = trace.tokens_in, trace.tokens_out
        res.cost_usd = round(trace.cost_usd + trace.tool_cost_usd, 7)
        res.tool_cost_usd = round(trace.tool_cost_usd, 7)
        res.latency_s = round(time.perf_counter() - t0, 3)
        trace.write(
            "end",
            status=res.status,
            stop_reason=res.stop_reason,
            answer=res.answer,
            sources=res.sources,
            steps=res.steps,
            tool_calls=len(res.calls),
            tokens_in=res.tokens_in,
            tokens_out=res.tokens_out,
            cost_usd=res.cost_usd,
            tool_cost_usd=res.tool_cost_usd,
            latency_s=res.latency_s,
        )
        trace.close()
        res.trace_path = str(trace.path)
        return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the Lab 5 agent on one task")
    ap.add_argument("task")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--fault", action="append", help="tool:always|once|N (transient error)")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    res = Agent(load_config(args.config)).run(args.task, faults=parse_faults(args.fault))
    print(res.answer)
    print(
        f"\n[{res.status} / {res.stop_reason}] steps {res.steps}, tools "
        f"{[c['name'] for c in res.calls]}, tokens {res.tokens_in}/{res.tokens_out}, "
        f"${res.cost_usd:.5f}, {res.latency_s:.1f} s\ntrace: {res.trace_path}"
    )


if __name__ == "__main__":
    main()
