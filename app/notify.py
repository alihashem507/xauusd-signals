"""Delivery to his phone.

Channels
  telegram  Telegram Bot API. Token and chat id come from environment
            variables only (TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID).
  webhook   Any HTTPS endpoint that accepts a JSON POST with a "text" field,
            for a WhatsApp relay or an automation service.
  log       Print only. This is the dry-run mode.

Nothing here raises: a delivery failure is returned and logged, and the run
still writes its state, because a lost message must not corrupt the record.
"""
from __future__ import annotations

import json
import os
import urllib.request

TIMEOUT = 20


def _post_json(url: str, payload: dict) -> tuple:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, method="POST",
                                 headers={"Content-Type": "application/json",
                                          "User-Agent": "xauusd-signals/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            text = resp.read().decode("utf-8", "replace")
            return True, "HTTP %s %s" % (resp.status, text[:300])
    except Exception as exc:
        return False, str(exc)


def telegram_configured() -> bool:
    return bool(os.environ.get("TELEGRAM_BOT_TOKEN") and os.environ.get("TELEGRAM_CHAT_ID"))


def fetch_high_impact_times(currencies, impacts, timeout: int = 15):
    """This week's high-impact releases from Forex Factory's free calendar.

    Only the current week is published for free, so this filter protects future
    alerts and cannot be backtested on older bars.
    """
    url = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
    req = urllib.request.Request(url, headers={"User-Agent": "xauusd-signals/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            events = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        print("[WARN] news calendar unavailable: %s" % exc)
        return []
    from .filters import calendar_times
    return calendar_times(events, currencies, impacts)


def format_signal(sig, size: dict, cfg: dict, price_note: str = "",
                  score: float = None, reasons=None) -> str:
    lang = (cfg.get("language") or "en").lower()
    sym = cfg.get("display_symbol") or "XAUUSD"
    side_ar = "شراء" if sig.side == "buy" else "بيع"
    side_en = "BUY" if sig.side == "buy" else "SELL"
    risk_money = size.get("risk_money", 0.0)
    lots = size.get("lots", 0.0)
    score_line = ""
    if score is not None:
        bits = "; ".join("%s (+%.0f)" % (r["component"], r["points"]) for r in (reasons or [])[:3])
        score_line = "\nالجودة: %.0f/100%s" % (score, (" — " + bits) if bits else "") \
            if lang == "ar" else "\nQuality: %.0f/100%s" % (score, (" — " + bits) if bits else "")
    if lang == "ar":
        return (
            "%s %s\n"
            "دخول: %.2f\n"
            "ستوب: %.2f\n"
            "هدف: %.2f\n"
            "R:R = %.1f\n"
            "الحجم المقترح: %.2f لوت (مخاطرة ~$%.2f)\n"
            "السبب: %s%s\n"
            "%s"
        ) % (sym, side_ar, sig.entry, sig.stop, sig.target, sig.rr, lots, risk_money,
             sig.reason, score_line, price_note)
    return (
        "%s %s\n"
        "Entry: %.2f\n"
        "Stop: %.2f\n"
        "Target: %.2f\n"
        "R:R = %.1f\n"
        "Suggested size: %.2f lots (risk ~$%.2f)\n"
        "Reason: %s%s\n"
        "%s"
    ) % (sym, side_en, sig.entry, sig.stop, sig.target, sig.rr, lots, risk_money,
         sig.reason, score_line, price_note)


def format_settlement(rec: dict, cfg: dict) -> str:
    """Short follow-up when a sent signal reaches its stop or target."""
    lang = (cfg.get("language") or "en").lower()
    sym = cfg.get("display_symbol") or "XAUUSD"
    won = rec.get("result") == "win"
    if lang == "ar":
        return ("%s: %s عند %.2f (%+.2fR)\nالاستراتيجية: %s"
                % (sym, "الهدف انضرب" if won else "الستوب انضرب",
                   rec.get("exit_price", 0.0), rec.get("r", 0.0),
                   rec.get("strategy", "")))
    return ("%s: signal hit %s at %.2f (%+.2fR)\nstrategy: %s"
            % (sym, "target" if won else "stop", rec.get("exit_price", 0.0),
               rec.get("r", 0.0), rec.get("strategy", "")))


def send_text(text: str, delivery: dict) -> tuple:
    """Send one message. Returns (ok, detail)."""
    channel = (delivery.get("channel") or "log").lower()
    if delivery.get("dry_run") or channel == "log":
        print("[DRY-RUN] message not sent. Content:\n%s" % text)
        return True, "dry-run: printed to log only"
    if channel == "telegram":
        token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
        chat_id = os.environ.get("TELEGRAM_CHAT_ID", "")
        if not token or not chat_id:
            print("[WARN] telegram selected but TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID "
                  "are missing. Message not sent:\n%s" % text)
            return False, "telegram credentials missing"
        url = "https://api.telegram.org/bot%s/sendMessage" % token
        return _post_json(url, {"chat_id": chat_id, "text": text,
                                "disable_web_page_preview": True})
    if channel == "webhook":
        url = os.environ.get("WEBHOOK_URL", "") or delivery.get("webhook_url", "")
        if not url:
            print("[WARN] webhook selected but WEBHOOK_URL is missing. Message not sent:\n%s"
                  % text)
            return False, "webhook url missing"
        return _post_json(url, {"text": text})
    return False, "unknown channel: %s" % channel
