"""Lab 5 bot: the digest reaches subscribers only through the owner's button, never the agent."""

import json

import pytest

from tse_dzhynsa_bot import tg_bot

OWNER = "111"


class FakeBot:
    def __init__(self):
        self.sent, self.answers = [], []

    def send(self, chat, text, buttons=None, reply_to=None):
        self.sent.append((str(chat), text, buttons))

    def answer_button(self, cid, text=""):
        self.answers.append(text)

    def drop_buttons(self, chat, mid):
        pass

    def typing(self, chat):
        pass


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(tg_bot, "DIGESTS", tmp_path)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", OWNER)
    monkeypatch.delenv("TELEGRAM_SUBSCRIBERS_CHAT_ID", raising=False)
    monkeypatch.delenv("TELEGRAM_ALLOWED_CHAT_IDS", raising=False)
    (tmp_path / "r1.json").write_text(
        json.dumps({"run_id": "r1", "text": "дайджест", "state": "draft"}), encoding="utf-8"
    )
    return tmp_path


def press(data, user=OWNER, chat=OWNER):
    return {
        "id": "cb",
        "data": data,
        "from": {"id": int(user)},
        "message": {"chat": {"id": int(chat)}, "message_id": 5},
    }


def test_stranger_cannot_approve(env):
    bot = FakeBot()
    tg_bot.decide(bot, press("dg:ok:r1", user="999", chat="999"))
    assert bot.sent == [] and json.loads((env / "r1.json").read_text("utf-8"))["state"] == "draft"


def test_approve_goes_to_subscribers_once(env, monkeypatch):
    monkeypatch.setenv("TELEGRAM_SUBSCRIBERS_CHAT_ID", "-100")
    bot = FakeBot()
    tg_bot.decide(bot, press("dg:ok:r1"))
    tg_bot.decide(bot, press("dg:ok:r1"))  # second press: already decided, nothing sent
    to_subs = [s for s in bot.sent if s[0] == "-100"]
    assert len(to_subs) == 1 and "дайджест" in to_subs[0][1]
    assert json.loads((env / "r1.json").read_text("utf-8"))["state"] == "sent"
    assert "sent" in (env / "decisions.jsonl").read_text("utf-8")


def test_without_subscribers_chat_only_preview_to_owner(env):
    bot = FakeBot()
    tg_bot.decide(bot, press("dg:ok:r1"))
    assert {s[0] for s in bot.sent} == {OWNER}
    assert json.loads((env / "r1.json").read_text("utf-8"))["state"] == "approved_preview"


def test_reject_sends_nothing_out(env, monkeypatch):
    monkeypatch.setenv("TELEGRAM_SUBSCRIBERS_CHAT_ID", "-100")
    bot = FakeBot()
    tg_bot.decide(bot, press("dg:no:r1"))
    assert all(s[0] == OWNER for s in bot.sent)
    assert json.loads((env / "r1.json").read_text("utf-8"))["state"] == "rejected"


def test_messages_from_other_chats_do_not_run_the_agent(env):
    class NoAgent:
        def run(self, *a, **k):
            raise AssertionError("agent must not run")

    bot = FakeBot()
    tg_bot.handle_message(NoAgent(), bot, {"chat": {"id": 999}, "text": "привіт", "message_id": 1})
    assert bot.sent and "лише власнику" in bot.sent[0][1]


def test_memory_keeps_digest_order_and_alternates(env, monkeypatch, tmp_path):
    monkeypatch.setattr(tg_bot, "CHATS", tmp_path / "chats")
    mem = tg_bot.ChatMemory(OWNER)
    mem.add("assistant", "дайджест\n1. канал a, post_id 1")
    mem.add("user", "перший не джинса")
    msgs = tg_bot.ChatMemory(OWNER).messages()  # reloaded from disk, as after a restart
    assert [m.type for m in msgs] == ["human", "ai", "human"] and "post_id 1" in msgs[1].content


class FakeTools:
    def __init__(self):
        self.calls = []

    def record_feedback(self, channel, post_id, label, note=""):
        self.calls.append((channel, post_id, label, self.source))
        return {"feedback_id": 7, "model_verdict": "dzhynsa", "p_ad": 0.68}


def test_feedback_button_writes_one_label(env):
    rec = json.loads((env / "r1.json").read_text("utf-8"))
    rec |= {"posts": [{"channel": "a", "post_id": 1}], "feedback": {}}
    (env / "r1.json").write_text(json.dumps(rec), encoding="utf-8")
    bot, tools = FakeBot(), FakeTools()
    tg_bot.feedback_button(bot, press("fb:r1:0:n"), tools)
    tg_bot.feedback_button(bot, press("fb:r1:0:n"), tools)  # same press again: no second row
    tg_bot.feedback_button(bot, press("fb:r1:0:y", user="999", chat="999"), tools)  # stranger
    assert tools.calls == [("a", 1, "not_dzhynsa", "owner_button")]
