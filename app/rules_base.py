"""Shared primitives for the rule modules: Signal, defaults, small guards."""
from __future__ import annotations

from typing import Optional, Tuple

from .features import DEFAULTS as FEATURE_DEFAULTS

DEFAULTS = dict(FEATURE_DEFAULTS)
DEFAULTS.update({
    "rsi_pullback_long": 40.0,
    "rsi_pullback_short": 60.0,
    "trend_target_r": 1.35,
    "sweep_target_r": 1.5,
    "bias_target_r": 1.5,
    "stop_buffer_atr": 0.30,
    "sweep_buffer_atr": 0.25,
    "min_stop_atr": 0.20,
    "max_stop_atr": 2.50,
    "asian_start_h": 0.0,
    "asian_end_h": 7.0,
    "sweep_window": [[7.0, 16.0]],
    "trend_windows": [[7.0, 10.0], [12.5, 15.5]],
    "no_trade_after_h": 16.0,
    "m1_break_lookback": 3,
    # the six later rulesets
    "reversion_target_r": 1.0,
    "breakout_target_r": 1.5,
    "reversal_target_r": 1.2,
    "continuation_target_r": 1.8,
    "divergence_target_r": 1.5,
    "reversion_vwap_atr": 1.2,
    "reversion_max_vwap_atr": 2.5,
    "reversion_max_trend_atr": 0.9,
    "reversion_rsi_long": 32.0,
    "reversion_rsi_short": 68.0,
    "london_window": [[7.0, 9.5]],
    "london_impulse_atr": 0.5,
    "breakout_window": [[7.0, 16.0]],
    "divergence_swing_bars": 5,
})


class Signal:
    def __init__(self, strategy, side, entry, stop, target, reason, bar_time,
                 symbol="XAUUSD"):
        self.strategy = strategy
        self.side = side            # "buy" or "sell"
        self.entry = float(entry)
        self.stop = float(stop)
        self.target = float(target)
        self.reason = reason
        self.bar_time = int(bar_time)
        self.symbol = symbol

    @property
    def risk_distance(self) -> float:
        return abs(self.entry - self.stop)

    @property
    def reward_distance(self) -> float:
        return abs(self.target - self.entry)

    @property
    def rr(self) -> float:
        r = self.risk_distance
        return round(self.reward_distance / r, 2) if r > 0 else 0.0

    def as_dict(self) -> dict:
        return {"strategy": self.strategy, "side": self.side, "symbol": self.symbol,
                "entry": round(self.entry, 2), "stop": round(self.stop, 2),
                "target": round(self.target, 2), "rr": self.rr,
                "reason": self.reason, "bar_time": self.bar_time}

    def __repr__(self):  # pragma: no cover
        return "Signal(%s %s entry=%.2f stop=%.2f target=%.2f rr=%.2f)" % (
            self.strategy, self.side, self.entry, self.stop, self.target, self.rr)


def params_for(raw: Optional[dict] = None) -> dict:
    p = dict(DEFAULTS)
    p.update(raw or {})
    return p


def in_windows(hour: float, windows) -> bool:
    return any(float(a) <= hour < float(b) for a, b in windows)


def stop_ok(risk: float, atr_val: float, p: dict) -> Tuple[bool, str]:
    if atr_val <= 0:
        return False, "ATR is zero"
    if risk < p["min_stop_atr"] * atr_val:
        return False, "stop too tight (%.2f < %.2f ATR)" % (risk, p["min_stop_atr"])
    if risk > p["max_stop_atr"] * atr_val:
        return False, "stop too wide (%.2f > %.2f ATR)" % (risk, p["max_stop_atr"])
    return True, ""
