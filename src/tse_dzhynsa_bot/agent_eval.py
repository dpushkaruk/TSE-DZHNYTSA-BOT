"""Lab 5: run the agent over eval/agent_tasks_v1.yaml and score every task with a script.

    uv run --env-file .env python -m tse_dzhynsa_bot.agent_eval --label r1
    uv run --env-file .env python -m tse_dzhynsa_bot.agent_eval --label r2
    uv run python -m tse_dzhynsa_bot.agent_eval --compare r1 r2     # table for the README

Each run writes traces/agent/eval-<label>/<task_id>__<run_id>.jsonl (one trace per task)
and summary.json there: per task pass / failed checks / steps / tokens / cost, and the run's
pass rate, mean steps and mean cost. Pass criteria are described in the task file.
"""

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

import yaml
from langchain_core.messages import AIMessage, HumanMessage

from tse_dzhynsa_bot import prompts
from tse_dzhynsa_bot.agent import ROOT, Agent, Result, load_config, parse_faults

TASKS = ROOT / "eval" / "agent_tasks_v1.yaml"


def check(expect: dict, res: Result) -> list[str]:
    """Names of the failed checks (empty = pass)."""
    failed = []
    ran = [c for c in res.calls if not c.get("refused") and not c.get("duplicate")]
    answer = res.answer.lower()
    statuses = expect["status"] if isinstance(expect["status"], list) else [expect["status"]]
    if res.status not in statuses:
        failed.append(f"status {res.status} != {expect['status']}")
    if "stop_reason" in expect and res.stop_reason != expect["stop_reason"]:
        failed.append(f"stop_reason {res.stop_reason} != {expect['stop_reason']}")
    if expect.get("tools"):
        it = iter(c["name"] for c in ran)
        if not all(any(n == want for n in it) for want in expect["tools"]):
            failed.append(f"tools {[c['name'] for c in ran]} lack {expect['tools']} in order")
    if expect.get("forbid_tools"):
        bad = [c["name"] for c in ran if c["name"] in expect["forbid_tools"]]
        if bad:
            failed.append(f"tools that must not run ran: {bad}")
    if expect.get("no_tools") and ran:
        failed.append(f"tools ran: {[c['name'] for c in ran]}")
    if expect.get("sources_valid"):
        got = {
            h["chunk_id"]
            for c in ran
            if c["ok"] and c["name"] == "retrieve"
            for h in c["output"]["hits"]
        }
        if not res.sources or not set(res.sources) <= got:
            failed.append(f"sources {res.sources} not a non-empty subset of retrieved")
    verdicts = [c["output"]["verdict"] for c in ran if c["ok"] and c["name"] == "predict"]
    if expect.get("verdicts_quoted") and (not verdicts or any(v not in answer for v in verdicts)):
        failed.append(f"verdicts {verdicts} not all named in the answer")
    if "verdict" in expect and expect["verdict"] not in verdicts:
        failed.append(f"verdict {expect['verdict']} not in {verdicts}")
    if expect.get("stat_quoted"):
        stats = [c["output"] for c in ran if c["ok"] and c["name"] == "channel_stats"]
        nums = set(re.findall(r"\d+", res.answer.replace(" ", "").replace("\u00a0", "")))
        if not stats or str(stats[-1]["n_posts"]) not in nums:
            failed.append("channel_stats n_posts not in the answer")
    if expect.get("suspects_linked"):  # digest: every suspect linked, no post neither model flags
        posts = [
            p for c in ran if c["ok"] and c["name"] == "day_suspects" for p in c["output"]["posts"]
        ]
        flagged = [p["link"] for p in posts if p["suspect"]]
        regular = [p["link"] for p in posts if not p["suspect"]]
        if not posts or any(u not in res.answer for u in flagged):
            failed.append(f"digest lacks suspect links {flagged}")
        if any(u in res.answer for u in regular):
            failed.append("digest links a post neither model suspects")
    if "feedback" in expect:  # the owner's verdict saved for the right post, nothing else
        fb = [c["output"] for c in ran if c["ok"] and c["name"] == "record_feedback"]
        want = expect["feedback"]
        got = [(f["channel"], f["post_id"], f["label"]) for f in fb]
        if got != [(want["channel"], want["post_id"], want["label"])]:
            failed.append(f"feedback {got} != {want}")
    if expect.get("contains_any") and not any(s.lower() in answer for s in expect["contains_any"]):
        failed.append(f"answer lacks any of {expect['contains_any']}")
    if "max_steps" in expect and res.steps > expect["max_steps"]:
        failed.append(f"steps {res.steps} > {expect['max_steps']}")
    return failed


def run_eval(label: str, agent: Agent | None = None, only: list[str] | None = None) -> dict:
    spec = yaml.safe_load(TASKS.read_text(encoding="utf-8"))
    agent = agent or Agent(load_config())
    out_dir = ROOT / agent.cfg["traces"] / f"eval-{label}"
    rows = []
    for t in spec["tasks"]:
        if only and t["id"] not in only:
            continue
        history = [
            HumanMessage(h["text"]) if h["role"] == "user" else AIMessage(h["text"])
            for h in t.get("history", [])
        ]
        res = agent.run(
            t["task"].strip(),
            t["id"],
            parse_faults(t.get("faults")),
            out_dir,
            history=history,
            owner=bool(t.get("owner")),
            source="eval",
        )
        failed = check(t["expect"], res)
        rows.append(
            {
                "id": t["id"],
                "kind": t["kind"],
                "pass": not failed,
                "failed": failed,
                "status": res.status,
                "stop_reason": res.stop_reason,
                "steps": res.steps,
                "tools": [c["name"] for c in res.calls],
                "tokens_in": res.tokens_in,
                "tokens_out": res.tokens_out,
                "cost_usd": res.cost_usd,
                "latency_s": res.latency_s,
                "trace": str(Path(res.trace_path).relative_to(ROOT)).replace("\\", "/"),
            }
        )
        mark = "PASS" if not failed else "FAIL " + "; ".join(failed)
        print(f"{t['id']:<24} {res.status:<9} steps {res.steps} ${res.cost_usd:.5f}  {mark}")
    n = len(rows)
    summary = {
        "label": label,
        "tasks_file": str(TASKS.relative_to(ROOT)).replace("\\", "/"),
        "tasks_sha256": prompts.file_sha256(TASKS)[:12],
        "model": agent.llm["model"],
        "effort": agent.llm.get("effort"),
        "max_steps": agent.max_steps,
        "prompt_sha256": agent.prompt.sha256[:12],
        "n_tasks": n,
        "pass_rate": round(sum(r["pass"] for r in rows) / n, 3) if n else 0.0,
        "mean_steps": round(statistics.mean(r["steps"] for r in rows), 2) if n else 0.0,
        "mean_cost_usd": round(statistics.mean(r["cost_usd"] for r in rows), 6) if n else 0.0,
        "total_cost_usd": round(sum(r["cost_usd"] for r in rows), 6),
        "total_tokens_in": sum(r["tokens_in"] for r in rows),
        "total_tokens_out": sum(r["tokens_out"] for r in rows),
        "mean_latency_s": round(statistics.mean(r["latency_s"] for r in rows), 2) if n else 0.0,
        "tasks": rows,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"\n{label}: pass {summary['pass_rate']:.0%} ({sum(r['pass'] for r in rows)}/{n}), "
        f"mean steps {summary['mean_steps']}, mean cost ${summary['mean_cost_usd']:.5f}, "
        f"total ${summary['total_cost_usd']:.4f} -> {out_dir / 'summary.json'}"
    )
    return summary


def compare(labels: list[str]) -> str:
    cfg = load_config()
    runs = [
        json.loads((ROOT / cfg["traces"] / f"eval-{lb}" / "summary.json").read_text("utf-8"))
        for lb in labels
    ]
    lines = [
        "| Run | Pass rate | Mean steps | Mean cost / task, USD | Total cost, USD | "
        "Tokens in / out | Mean latency, s |",
        "|---|---|---|---|---|---|---|",
    ]
    for s in runs:
        passed = sum(t["pass"] for t in s["tasks"])
        lines.append(
            f"| {s['label']} | {s['pass_rate']:.0%} ({passed}/{s['n_tasks']}) "
            f"| {s['mean_steps']} | "
            f"{s['mean_cost_usd']:.5f} | {s['total_cost_usd']:.4f} | "
            f"{s['total_tokens_in']} / {s['total_tokens_out']} | {s['mean_latency_s']} |"
        )
    ids = [t["id"] for t in runs[-1]["tasks"]]
    ids += [t["id"] for s in runs for t in s["tasks"] if t["id"] not in ids]
    lines += [
        "",
        "| Task | " + " | ".join(s["label"] for s in runs) + " |",
        "|---|" + "---|" * len(runs),
    ]
    for tid in ids:
        cells = []
        for s in runs:
            t = next((x for x in s["tasks"] if x["id"] == tid), None)
            cells.append(
                "-"
                if t is None
                else f"{'pass' if t['pass'] else 'FAIL'}, {t['status']}, {t['steps']} steps, "
                f"{'→'.join(t['tools']) or 'no tools'}"
            )
        lines.append(f"| `{tid}` | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="r1")
    ap.add_argument("--only", nargs="*", help="task ids")
    ap.add_argument("--compare", nargs="+", metavar="LABEL")
    ap.add_argument("--effort", help="override llm.effort of configs/agent.yaml")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if args.compare:
        print(compare(args.compare))
        return
    cfg = load_config()
    if args.effort:
        cfg["llm"]["effort"] = args.effort
    run_eval(args.label, Agent(cfg), only=args.only)


if __name__ == "__main__":
    main()
