"""Optional Telegram notification. Does nothing unless both env vars are set."""
import logging
import os

import requests

log = logging.getLogger(__name__)


def send_telegram(text: str) -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_ids = [c.strip() for c in os.getenv("TELEGRAM_CHAT_IDS", "").split(",") if c.strip()]
    if not token or not chat_ids:
        return
    for chat_id in chat_ids:
        try:
            requests.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                json={"chat_id": chat_id, "text": text},
                timeout=5,
            )
        except requests.RequestException as exc:  # never break the web request
            log.warning("Telegram notification failed: %s", exc)
