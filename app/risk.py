"""Risk rules. Not optional, not advisory: every signal passes through here.

Because he executes the trades himself in the MT5 mobile app, this layer cannot
see his fills. It tracks the outcomes of the *signals* it sent (checked against
later price bars) and pauses when those go badly. That is honest about what it
knows, and it still stops a bad day from turning into a bad week.
"""
from __future__ import annotations

from typing import Optional, Tuple

from .strategies import Signal

DEFAULTS = {
    "account_equity": 1000.0,       # his number, used only for position sizing
    "risk_per_trade_pct": 0.5,
    "max_signals_per_day": 3,
    "max_open_signals": 2,
    "max_consecutive_losses": 3,
    "daily_loss_limit_r": 2.0,      # stop after this much R lost on sent signals
    "cooldown_minutes": 60,
    "min_rr": 1.2,
    "ounces_per_lot": 100.0,
    "min_lots": 0.01,
    "max_lots": 5.0,
    "lot_step": 0.01,
}


class RiskConfig:
    def __init__(self, raw: Optional[dict] = None):
        self.raw = dict(DEFAULTS)
        self.raw.update(raw or {})

    def __getitem__(self, k):
        return self.raw[k]

    def get(self, k, default=None):
        return self.raw.get(k, default)


def position_size(equity: float, risk_pct: float, stop_distance: float,
                  cfg: RiskConfig) -> dict:
    """Size a trade so that a stop-out costs risk_pct of equity.

    XAUUSD: 1.00 lot is 100 ounces, so a $1 price move is $100 per lot.
    """
    risk_money = max(0.0, equity) * (risk_pct / 100.0)
    value_per_lot_per_dollar = cfg["ounces_per_lot"]
    if stop_distance <= 0 or value_per_lot_per_dollar <= 0:
        return {"risk_money": round(risk_money, 2), "lots": 0.0, "ounces": 0.0,
                "valid": False, "note": "stop distance is zero"}
    lots = risk_money / (stop_distance * value_per_lot_per_dollar)
    step = cfg["lot_step"]
    lots = max(cfg["min_lots"], min(cfg["max_lots"], round(lots / step) * step))
    lots = round(lots, 2)
    return {"risk_money": round(risk_money, 2), "lots": lots,
            "ounces": round(lots * cfg["ounces_per_lot"], 2), "valid": True,
            "note": ""}


def check(signal: Signal, state: dict, cfg: RiskConfig, now_ts: int,
          kill_switch: bool = False) -> Tuple[bool, str]:
    """Return (allowed, reason). Every rejection is logged with its reason."""
    if kill_switch:
        return False, "kill switch is on"
    if state.get("paused_for_day"):
        return False, "trading paused for today: %s" % state.get("paused_reason", "risk limit hit")
    if signal.rr < cfg["min_rr"]:
        return False, "reward/risk %.2f below the %.2f minimum" % (signal.rr, cfg["min_rr"])

    sent_today = state.get("signals_today", [])
    if len(sent_today) >= cfg["max_signals_per_day"]:
        return False, "already sent %d signals today (cap %d)" % (
            len(sent_today), cfg["max_signals_per_day"])

    open_sigs = state.get("open_signals", [])
    if len(open_sigs) >= cfg["max_open_signals"]:
        return False, "%d signals still open (cap %d)" % (len(open_sigs), cfg["max_open_signals"])
    for s in open_sigs:
        if s["side"] != signal.side:
            return False, "an opposite %s signal is still open (%s)" % (s["side"], s["strategy"])

    last = (state.get("last_signal_at") or {}).get(signal.strategy)
    if last:
        mins = (now_ts - int(last)) / 60.0
        if mins < cfg["cooldown_minutes"]:
            return False, "cooldown: %s fired %.0f min ago (min %d)" % (
                signal.strategy, mins, cfg["cooldown_minutes"])

    if state.get("consecutive_losses", 0) >= cfg["max_consecutive_losses"]:
        return False, "%d consecutive losing signals today, stopped for the day" % (
            state.get("consecutive_losses", 0))

    day_r = float(state.get("day_r", 0.0))
    if day_r <= -abs(cfg["daily_loss_limit_r"]):
        return False, "daily loss limit hit (%.2fR)" % day_r

    return True, "allowed"


def pause_if_needed(state: dict, cfg: RiskConfig) -> None:
    """Set the day pause flag when a limit is hit. Called after settling signals."""
    reasons = []
    if state.get("consecutive_losses", 0) >= cfg["max_consecutive_losses"]:
        reasons.append("%d consecutive losing signals" % state["consecutive_losses"])
    if float(state.get("day_r", 0.0)) <= -abs(cfg["daily_loss_limit_r"]):
        reasons.append("daily loss limit %.2fR" % state["day_r"])
    if reasons and not state.get("paused_for_day"):
        state["paused_for_day"] = True
        state["paused_reason"] = " and ".join(reasons)
