"""Minimal Telegram Bot API client (urllib, no extra dependency) for @dzhynsa_bot.

The token is TELEGRAM_BOT_TOKEN from .env, the same bot Alertmanager posts alerts with.
Only what the Lab 5 bot needs: send, edit, answer a button, long-poll for updates.
"""

import json
import os
import urllib.error
import urllib.request

LIMIT = 4000  # Telegram allows 4096 characters per message


class Bot:
    def __init__(self, token: str | None = None):
        self.token = token or os.environ["TELEGRAM_BOT_TOKEN"]

    def call(self, method: str, http_timeout: float = 30, **params) -> dict | list | bool:
        url = f"https://api.telegram.org/bot{self.token}/{method}"
        body = json.dumps({k: v for k, v in params.items() if v is not None}).encode("utf-8")
        req = urllib.request.Request(url, body, {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=http_timeout) as resp:
                out = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            out = json.loads(e.read().decode("utf-8", "replace") or "{}")
        if not out.get("ok"):
            raise RuntimeError(f"telegram {method}: {out.get('description', out)}")
        return out["result"]

    @staticmethod
    def keyboard(rows: list[list[tuple[str, str]]]) -> dict:
        """[[(label, callback_data), ...], ...] -> inline keyboard."""
        return {"inline_keyboard": [[{"text": t, "callback_data": d} for t, d in r] for r in rows]}

    def send(self, chat_id, text: str, buttons: list | None = None, reply_to: int | None = None):
        text = text if len(text) <= LIMIT else text[: LIMIT - 1] + "…"
        return self.call(
            "sendMessage",
            chat_id=chat_id,
            text=text,
            reply_markup=self.keyboard(buttons) if buttons else None,
            reply_parameters={"message_id": reply_to} if reply_to else None,
            link_preview_options={"is_disabled": True},
        )

    def typing(self, chat_id) -> None:
        self.call("sendChatAction", chat_id=chat_id, action="typing")

    def drop_buttons(self, chat_id, message_id: int) -> None:
        self.call("editMessageReplyMarkup", chat_id=chat_id, message_id=message_id)

    def answer_button(self, callback_id: str, text: str = "") -> None:
        self.call("answerCallbackQuery", callback_query_id=callback_id, text=text)

    def updates(self, offset: int | None, wait_s: int = 25) -> list[dict]:
        return self.call(
            "getUpdates",
            http_timeout=wait_s + 10,
            offset=offset,
            timeout=wait_s,
            allowed_updates=["message", "callback_query"],
        )
