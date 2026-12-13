"""State that survives between GitHub Actions runs.

Runners are ephemeral, so the workflow commits state/state.json back to the
repo. This module only reads and writes that file and settles old signals; it
never calls the network.
"""
from __future__ import annotations

import datetime as dt
import json
import os
from typing import List, Optional

from .indicators import Bar

STATE_PATH = os.path.join("state", "state.json")
MAX_KEPT_CLOSED = 200


def today_utc(now: Optional[dt.datetime] = None) -> str:
    now = now or dt.datetime.now(dt.timezone.utc)
    return now.strftime("%Y-%m-%d")


def empty() -> dict:
    return {"date": today_utc(), "signals_today": [], "open_signals": [],
            "closed_signals": [], "consecutive_losses": 0, "day_r": 0.0,
            "last_signal_at": {}, "last_bar_time": {}, "paused_for_day": False,
            "paused_reason": "", "last_run": None, "runs_today": 0}


def load(path: str = STATE_PATH) -> dict:
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        data = empty()
    base = empty()
    base.update(data if isinstance(data, dict) else {})
    return base


def save(state: dict, path: str = STATE_PATH) -> bool:
    """Write state. Returns True when the meaningful content changed."""
    old = {}
    try:
        with open(path, encoding="utf-8") as fh:
            old = json.load(fh)
    except (OSError, ValueError):
        old = {}
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(state, fh, indent=2, sort_keys=True)
        fh.write("\n")
    # Volatile bookkeeping must not trigger a commit on every run.
    volatile = ("last_run", "runs_today", "last_bar_time")
    a = {k: v for k, v in state.items() if k not in volatile}
    b = {k: v for k, v in old.items() if k not in volatile} if isinstance(old, dict) else {}
    return a != b


def roll_day(state: dict, now: Optional[dt.datetime] = None) -> bool:
    """Reset daily counters when the UTC date changes. Returns True if reset."""
    d = today_utc(now)
    if state.get("date") != d:
        state["date"] = d
        state["signals_today"] = []
        state["consecutive_losses"] = 0
        state["day_r"] = 0.0
        state["paused_for_day"] = False
        state["paused_reason"] = ""
        state["runs_today"] = 0
        return True
    return False


def settle(bars: List[Bar], state: dict) -> List[dict]:
    """Check open signals against the bars that came after them.

    A signal is closed when price touches its stop or its target. If one bar
    covers both, the stop is assumed first: the conservative reading.
    """
    if not bars:
        return []
    closed = []
    still_open = []
    for sig in state.get("open_signals", []):
        entry_time = int(sig["bar_time"])
        result = None
        exit_price = None
        exit_time = None
        for b in bars:
            if b.time <= entry_time:
                continue
            if sig["side"] == "buy":
                hit_stop = b.low <= sig["stop"]
                hit_target = b.high >= sig["target"]
            else:
                hit_stop = b.high >= sig["stop"]
                hit_target = b.low <= sig["target"]
            if hit_stop:
                result, exit_price, exit_time = "loss", sig["stop"], b.time
                break
            if hit_target:
                result, exit_price, exit_time = "win", sig["target"], b.time
                break
        if result is None:
            still_open.append(sig)
            continue
        r = sig.get("rr", 0.0) if result == "win" else -1.0
        rec = dict(sig)
        rec.update({"result": result, "exit_price": round(exit_price, 2),
                    "exit_time": exit_time, "r": r})
        closed.append(rec)
        state.setdefault("closed_signals", []).append(rec)
        state["day_r"] = round(float(state.get("day_r", 0.0)) + r, 2)
        if result == "win":
            state["consecutive_losses"] = 0
        else:
            state["consecutive_losses"] = int(state.get("consecutive_losses", 0)) + 1
    state["open_signals"] = still_open
    state["closed_signals"] = state.get("closed_signals", [])[-MAX_KEPT_CLOSED:]
    return closed


def record_signal(sig, state: dict, now_ts: int) -> None:
    rec = sig.as_dict()
    rec["sent_at"] = int(now_ts)
    state.setdefault("signals_today", []).append(rec)
    state.setdefault("open_signals", []).append(rec)
    state.setdefault("last_signal_at", {})[sig.strategy] = int(now_ts)
