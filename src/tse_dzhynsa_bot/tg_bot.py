"""Lab 5: the agent in Telegram (@dzhynsa_bot) with the owner in the loop.

    uv run --env-file .env python -m tse_dzhynsa_bot.tg_bot           # long-polling bot
    uv run --env-file .env python -m tse_dzhynsa_bot.tg_bot digest    # one daily digest draft

Bot: a message from an allowed chat (TELEGRAM_CHAT_ID, plus TELEGRAM_ALLOWED_CHAT_IDS) is a
task for the agent; the reply is the agent's answer and a footer with its status, steps,
tools, tokens, cost and trace file. Other chats get a refusal and nothing runs.
    /digest  the agent drafts today's digest of suspected dzhynsa (same as `digest` below)
    /help    what the bot can do

Daily digest (`digest`, called at the end of scripts\\ingest.ps1): the agent drafts the
digest from `day_suspects` (the day's batch scores) and the draft goes to the OWNER only,
with two buttons. The agent cannot send anything to subscribers (no such tool; design.md
5.5). Only when the owner presses "Надіслати підписникам" does this code, not the agent,
post the approved text to TELEGRAM_SUBSCRIBERS_CHAT_ID (a channel or group where the bot
is an admin). Without that variable the approved text comes back to the owner as a
preview. Every draft and every decision is logged in traces/agent/digests/.

Memory and feedback: each chat keeps its last turns (traces/agent/chats/<chat>.json), and a
digest is stored there with its posts in order, so "перший не джинса" refers to a real
post. The owner's verdicts become labels in the warehouse table `feedback` in two ways:
the per-post ✅/❌ buttons under a digest (code, no model), or in words, when the agent
calls `record_feedback` (an owner-only tool, configs/agent.yaml owner_allowlist).
"""

import argparse
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage

from tse_dzhynsa_bot.agent import ROOT, Agent, Result, ToolError, Tools, load_config
from tse_dzhynsa_bot.telegram import Bot

DIGESTS = ROOT / "traces" / "agent" / "digests"
CHATS = ROOT / "traces" / "agent" / "chats"
MEMORY_TURNS = 8  # messages of the chat the agent sees as context
DIGEST_TASK = (
    "Склади дайджест підозрілої джинси за останній оброблений день для підписників. "
    "Візьми 5 постів через day_suspects. У дайджест включи лише пости з suspect = true; "
    "якщо таких немає, напиши це. Нікому нічого не надсилай: це чернетка для власника."
)
HELP = (
    "Я агент проєкту TSE_DZHYNSA_BOT. Можу:\n"
    "• відповісти на питання про пости каналів (пошук по індексу);\n"
    "• перевірити текст поста: «Перевір: <текст>» (TF-IDF, а за потреби LLM-класифікатор);\n"
    "• порахувати рекламу в каналі: «скільки реклами в ssternenko за 30 днів»;\n"
    "• /digest — чернетка дайджесту джинси за останній день;\n"
    "• не погодитись з вердиктом («перший не джинса») — запишу як мітку для перенавчання;\n"
    "• /forget — забути цю розмову.\n"
    "Розсилати, міняти поріг чи модель я не можу: це рішення власника."
)


def owner_chat() -> str:
    return os.environ["TELEGRAM_CHAT_ID"]


def allowed_chats() -> set[str]:
    extra = os.environ.get("TELEGRAM_ALLOWED_CHAT_IDS", "")
    return {owner_chat(), *(c.strip() for c in extra.split(",") if c.strip())}


class ChatMemory:
    """The last turns of one chat, on disk so a restarted bot still knows the last digest."""

    def __init__(self, chat_id):
        CHATS.mkdir(parents=True, exist_ok=True)
        self.path = CHATS / f"{chat_id}.json"
        self.turns = json.loads(self.path.read_text("utf-8")) if self.path.exists() else []

    def add(self, role: str, text: str) -> None:
        self.turns.append({"role": role, "text": text, "ts": datetime.now(UTC).isoformat()})
        self.turns = self.turns[-50:]
        self.path.write_text(json.dumps(self.turns, ensure_ascii=False, indent=1), "utf-8")

    def clear(self) -> None:
        self.turns = []
        self.path.unlink(missing_ok=True)

    def messages(self, n: int = MEMORY_TURNS) -> list:
        """Last n turns as LangChain messages: starts with the user, roles alternate."""
        out: list[list] = []
        for t in self.turns[-n:]:
            if out and out[-1][0] == t["role"]:
                out[-1][1] += "\n\n" + t["text"]
            else:
                out.append([t["role"], t["text"]])
        if out and out[0][0] == "assistant":
            out.insert(0, ["user", "(початок розмови)"])
        return [HumanMessage(x) if r == "user" else AIMessage(x) for r, x in out]


def digest_posts(res: Result) -> list[dict]:
    """The posts of a digest in order: day_suspects output flagged by either model."""
    posts = [
        p
        for c in res.calls
        if c["ok"] and c["name"] == "day_suspects"
        for p in c["output"]["posts"]
    ]
    return [p for p in posts if p.get("suspect") and p["link"] in res.answer]


def footer(res: Result) -> str:
    tools = " → ".join(c["name"] for c in res.calls) or "без інструментів"
    return (
        f"\n\n— {res.status} · {res.steps} крок(и) · {tools} · "
        f"{res.tokens_in}/{res.tokens_out} токенів · ${res.cost_usd:.4f}\n"
        f"trace: {Path(res.trace_path).name}"
    )


def draft_digest(agent: Agent, bot: Bot) -> Result:
    res = agent.run(DIGEST_TASK, "digest")
    DIGESTS.mkdir(parents=True, exist_ok=True)
    posts = digest_posts(res)
    rec = {
        "run_id": res.run_id,
        "status": res.status,
        "text": res.answer,
        "posts": [
            {k: p[k] for k in ("channel", "post_id", "link", "p_ad", "verdict")}
            | {"llm_type": p["llm"]["type"], "llm_p": p["llm"]["p"]}
            for p in posts
        ],
        "feedback": {},
        "state": "draft",
        "drafted_at": datetime.now(UTC).isoformat(),
        "trace": Path(res.trace_path).name,
    }
    (DIGESTS / f"{res.run_id}.json").write_text(
        json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    if res.status == "answered":
        buttons = [
            [
                ("✅ Надіслати підписникам", f"dg:ok:{res.run_id}"),
                ("✖ Відхилити", f"dg:no:{res.run_id}"),
            ]
        ]
        bot.send(
            owner_chat(), "📝 Чернетка дайджесту (агент)\n\n" + res.answer + footer(res), buttons
        )
        if posts:
            rows = [
                [
                    (f"{i + 1}. ✅ джинса", f"fb:{res.run_id}:{i}:y"),
                    (f"{i + 1}. ❌ не джинса", f"fb:{res.run_id}:{i}:n"),
                ]
                for i in range(len(posts))
            ]
            listing = "\n".join(
                f"{i + 1}. {p['channel']}/{p['post_id']}, P(ad) {p['p_ad']}"
                for i, p in enumerate(posts)
            )
            bot.send(owner_chat(), "Оцініть пости (мітки для перенавчання):\n" + listing, rows)
        mem = ChatMemory(owner_chat())
        mem.add("user", "/digest (щоденна чернетка дайджесту)")
        order = "\n".join(
            f"{i + 1}. канал {p['channel']}, post_id {p['post_id']}, P(ad) {p['p_ad']}, "
            f"TF-IDF {p['verdict']}, LLM {p['llm']['type']} p {p['llm']['p']}, {p['link']}"
            for i, p in enumerate(posts)
        )
        mem.add("assistant", res.answer + "\n\n[Пости цього дайджесту по порядку]\n" + order)
    else:
        bot.send(owner_chat(), "⚠ Агент не склав дайджест.\n\n" + res.answer + footer(res))
    return res


def decide(bot: Bot, cq: dict) -> None:
    """Owner's button: the only path by which a digest reaches subscribers."""
    _, verdict, run_id = cq["data"].split(":", 2)
    chat, msg_id = cq["message"]["chat"]["id"], cq["message"]["message_id"]
    if str(cq["from"]["id"]) != owner_chat() and str(chat) != owner_chat():
        bot.answer_button(cq["id"], "Рішення приймає лише власник")
        return
    path = DIGESTS / f"{run_id}.json"
    rec = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    if rec is None or rec["state"] != "draft":
        bot.answer_button(cq["id"], "Цю чернетку вже оброблено")
        bot.drop_buttons(chat, msg_id)
        return
    rec.update(decided_at=datetime.now(UTC).isoformat(), decided_by=cq["from"]["id"])
    if verdict == "ok":
        target = os.environ.get("TELEGRAM_SUBSCRIBERS_CHAT_ID", "")
        if target:
            bot.send(target, "🔎 Дайджест підозрілої джинси\n\n" + rec["text"])
            rec["state"], note = "sent", f"Надіслано в {target}"
        else:
            bot.send(
                owner_chat(),
                "👁 Так виглядатиме розсилка (TELEGRAM_SUBSCRIBERS_CHAT_ID "
                "не задано, тому тільки тобі):\n\n🔎 Дайджест підозрілої джинси\n\n" + rec["text"],
            )
            rec["state"], note = "approved_preview", "Схвалено (прев'ю тобі)"
    else:
        rec["state"], note = "rejected", "Відхилено, нікому не надіслано"
    path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    with (DIGESTS / "decisions.jsonl").open("a", encoding="utf-8") as f:
        f.write(
            json.dumps({k: rec[k] for k in ("run_id", "state", "decided_at", "decided_by")}) + "\n"
        )
    bot.answer_button(cq["id"], note)
    bot.drop_buttons(chat, msg_id)
    bot.send(chat, f"Рішення по чернетці {run_id}: {note}.")


def feedback_button(bot: Bot, cq: dict, tools: Tools | None = None) -> None:
    """Owner's ✅/❌ under a digest post: a label in `feedback`, written by code, no model."""
    _, run_id, idx, yes = cq["data"].split(":")
    chat = cq["message"]["chat"]["id"]
    if str(cq["from"]["id"]) != owner_chat():
        bot.answer_button(cq["id"], "Мітки ставить лише власник")
        return
    path = DIGESTS / f"{run_id}.json"
    rec = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    posts = rec.get("posts", [])
    if int(idx) >= len(posts):
        bot.answer_button(cq["id"], "Пост не знайдено")
        return
    p, label = posts[int(idx)], "dzhynsa" if yes == "y" else "not_dzhynsa"
    if rec["feedback"].get(idx) == label:
        bot.answer_button(cq["id"], "Уже записано")
        return
    tools = tools or Tools(load_config())
    tools.source, tools.run_id = "owner_button", run_id
    try:
        out = tools.record_feedback(p["channel"], p["post_id"], label, "кнопка під дайджестом")
    except ToolError as e:
        bot.answer_button(cq["id"], f"Не записано: {e}")
        return
    rec["feedback"][idx] = label
    path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    bot.answer_button(cq["id"], f"Записано: {label}")
    bot.send(
        chat,
        f"Мітка #{out['feedback_id']}: {p['channel']}/{p['post_id']} → {label} "
        f"(модель: {out.get('model_verdict', '?')}, P(ad) {out.get('p_ad', '?')}).",
    )


def handle_message(agent: Agent, bot: Bot, msg: dict) -> None:
    chat, text = str(msg["chat"]["id"]), (msg.get("text") or "").strip()
    if chat not in allowed_chats():
        bot.send(chat, "Цей бот відповідає лише власнику проєкту.")
        return
    if not text or text in ("/start", "/help"):
        bot.send(chat, HELP)
        return
    mem = ChatMemory(chat)
    if text.startswith("/forget"):
        mem.clear()
        bot.send(chat, "Забув цю розмову.")
        return
    bot.typing(chat)
    if text.startswith("/digest"):
        draft_digest(agent, bot)
        return
    task = text
    quoted = (msg.get("reply_to_message") or {}).get("text")
    if quoted:  # the owner replied to a specific message: give the agent that message
        task = f"(у відповідь на повідомлення: «{quoted[:1500]}»)\n\n{text}"
    res = agent.run(task, "telegram", history=mem.messages(), owner=chat == owner_chat())
    mem.add("user", task)
    mem.add("assistant", res.answer or "(порожня відповідь)")
    bot.send(chat, (res.answer or "(порожня відповідь)") + footer(res), reply_to=msg["message_id"])


def poll(agent: Agent, bot: Bot) -> None:
    me = bot.call("getMe")
    print(f"@{me['username']} polling; allowed chats {sorted(allowed_chats())}", flush=True)
    offset = None
    while True:
        try:
            updates = bot.updates(offset)
        except Exception as e:  # network hiccup: wait and poll again
            print(f"getUpdates failed: {e}", flush=True)
            time.sleep(5)
            continue
        for u in updates:
            offset = u["update_id"] + 1
            try:
                data = (u.get("callback_query") or {}).get("data", "")
                if data.startswith("dg:"):
                    decide(bot, u["callback_query"])
                elif data.startswith("fb:"):
                    feedback_button(bot, u["callback_query"])
                elif "message" in u:
                    m = u["message"]
                    print(
                        f"{datetime.now():%H:%M:%S} {m['chat']['id']}: {m.get('text', '')[:80]}",
                        flush=True,
                    )
                    handle_message(agent, bot, m)
            except Exception as e:  # one bad update must not stop the bot
                print(f"update {u['update_id']} failed: {e.__class__.__name__}: {e}", flush=True)
                chat = (
                    (u.get("message") or u.get("callback_query", {}).get("message", {}))
                    .get("chat", {})
                    .get("id")
                )
                if chat:
                    bot.send(chat, f"Помилка: {e.__class__.__name__}. Спробуйте ще раз.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="poll", choices=["poll", "digest"])
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    agent, bot = Agent(load_config()), Bot()
    if args.cmd == "digest":
        res = draft_digest(agent, bot)
        print(
            f"digest {res.run_id}: {res.status}, {res.steps} steps, ${res.cost_usd:.4f}, "
            f"sent to the owner for approval"
        )
        return
    poll(agent, bot)


if __name__ == "__main__":
    main()
