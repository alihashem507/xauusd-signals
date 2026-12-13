"""The four XAUUSD scalping rulesets. ONE implementation, used by both halves.

    app/run.py            the 5-minute scan that sends the alert
    research/run.py       the backtester, which evaluates the same functions at
                          every bar index and checks them with the look-ahead test

Rules are pure functions of (features, index). Nothing reads a bar after the
index it is asked about, so a backtest cannot see the future and the live scan
cannot act on a bar that has not closed.

  1. trend_pullback  EMA50 on M5 sets direction, RSI14 dips to 40 (60 short) and
                     turns, stop beyond the swing, target 1.35R.
  2. asian_sweep     Asian session high/low swept and reclaimed inside the
                     07:00-16:00 UTC window, stop beyond the sweep, target 1.5R.
  3. m5_bias_m1      M5 bias from session VWAP + EMA20, entry on an M1 momentum
                     break, ATR14 stop, target 1.5R.
  4. session_trend   Rule 1 restricted to 07:00-10:00 and 12:30-15:30 UTC.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from .features import Features, M1Features
from .rules_base import (DEFAULTS, Signal, in_windows, params_for,
                         stop_ok as _stop_ok)

def trend_pullback(f: Features, i: int, p: dict, key="trend_pullback",
                   windows=None) -> Tuple[Optional[Signal], str]:
    if not f.ready(i):
        return None, "not enough closed M5 bars for the indicators"
    if windows is not None:
        if not in_windows(f.hour[i], windows):
            return None, "outside the allowed session window"
    elif f.hour[i] >= p["no_trade_after_h"]:
        return None, "after %.0f:00 UTC, no new trades" % p["no_trade_after_h"]
    if i < 4 or f.ema_trend[i - 4] is None or f.rsi[i - 1] is None:
        return None, "EMA history not ready"

    entry = f.close[i]
    atr_val = f.atr_at(i)
    rising = f.ema_trend[i] > f.ema_trend[i - 4]
    falling = f.ema_trend[i] < f.ema_trend[i - 4]
    r_now, r_prev = f.rsi[i], f.rsi[i - 1]

    if entry > f.ema_trend[i] and rising and r_prev <= p["rsi_pullback_long"] < r_now:
        low = f.swing_lo[i]
        stop = low - p["stop_buffer_atr"] * atr_val
        risk = entry - stop
        ok, why = _stop_ok(risk, atr_val, p)
        if not ok:
            return None, why
        return Signal(key, "buy", entry, stop, entry + p["trend_target_r"] * risk,
                      "M5 close %.2f above rising EMA%d (%.2f); RSI%d pulled to %.1f "
                      "and turned up to %.1f; stop under the %d-bar swing low %.2f"
                      % (entry, p["ema_trend"], f.ema_trend[i], p["rsi_period"], r_prev,
                         r_now, p["swing_lookback"], low), f.bars[i].time), "buy setup"

    if entry < f.ema_trend[i] and falling and r_prev >= p["rsi_pullback_short"] > r_now:
        high = f.swing_hi[i]
        stop = high + p["stop_buffer_atr"] * atr_val
        risk = stop - entry
        ok, why = _stop_ok(risk, atr_val, p)
        if not ok:
            return None, why
        return Signal(key, "sell", entry, stop, entry - p["trend_target_r"] * risk,
                      "M5 close %.2f below falling EMA%d (%.2f); RSI%d pulled to %.1f "
                      "and turned down to %.1f; stop above the %d-bar swing high %.2f"
                      % (entry, p["ema_trend"], f.ema_trend[i], p["rsi_period"], r_prev,
                         r_now, p["swing_lookback"], high), f.bars[i].time), "sell setup"

    return None, "no trend-pullback setup on this closed bar"


def asian_sweep(f: Features, i: int, p: dict) -> Tuple[Optional[Signal], str]:
    if not f.ready(i) or i < 1:
        return None, "not enough closed M5 bars"
    if not in_windows(f.hour[i], p["sweep_window"]):
        return None, "outside the 07:00-16:00 UTC sweep window"
    rng = f.asian_range(i, p["asian_start_h"], p["asian_end_h"])
    if rng[0] is None or rng[1] is None:
        return None, "no Asian range for today yet (needs 00:00-07:00 UTC bars)"
    hi, lo = rng
    atr_val = f.atr_at(i)
    bar = f.bars[i]
    prev = f.bars[i - 1]
    entry = bar.close

    if bar.low < lo and entry > lo and prev.close >= lo:
        stop = min(bar.low, prev.low) - p["sweep_buffer_atr"] * atr_val
        risk = entry - stop
        ok, why = _stop_ok(risk, atr_val, p)
        if not ok:
            return None, why
        return Signal("asian_sweep", "buy", entry, stop, entry + p["sweep_target_r"] * risk,
                      "price swept below the Asian low %.2f (low %.2f) and closed back "
                      "above it at %.2f" % (lo, bar.low, entry), bar.time), "buy setup"

    if bar.high > hi and entry < hi and prev.close <= hi:
        stop = max(bar.high, prev.high) + p["sweep_buffer_atr"] * atr_val
        risk = stop - entry
        ok, why = _stop_ok(risk, atr_val, p)
        if not ok:
            return None, why
        return Signal("asian_sweep", "sell", entry, stop, entry - p["sweep_target_r"] * risk,
                      "price swept above the Asian high %.2f (high %.2f) and closed back "
                      "below it at %.2f" % (hi, bar.high, entry), bar.time), "sell setup"

    return None, "Asian range %.2f-%.2f not swept and reclaimed" % (lo, hi)


def m5_bias_m1(f: Features, i: int, p: dict,
               m1: Optional[M1Features] = None) -> Tuple[Optional[Signal], str]:
    if not f.ready(i):
        return None, "not enough closed M5 bars"
    if f.hour[i] >= p["no_trade_after_h"]:
        return None, "after %.0f:00 UTC, no new trades" % p["no_trade_after_h"]
    if m1 is None or not m1.bars:
        return None, "no M1 data available for the entry trigger"

    price = f.close[i]
    if price > f.ema_bias[i] and price > f.vwap[i]:
        bias = "long"
    elif price < f.ema_bias[i] and price < f.vwap[i]:
        bias = "short"
    else:
        bias = "flat"
    if bias == "flat":
        return None, "M5 bias flat (price between EMA%d and session VWAP)" % p["ema_bias"]

    j = m1.last_index_at(f.close_time(i))
    look = p["m1_break_lookback"]
    if j < look + 1 or not m1.ready(j):
        return None, "not enough closed M1 bars before this M5 bar"
    recent_high = max(b.high for b in m1.bars[j - look:j])
    recent_low = min(b.low for b in m1.bars[j - look:j])
    entry = price
    atr_val = f.atr_at(i)
    fast, slow = m1.fast[j], m1.slow[j]

    if bias == "long" and fast > slow and m1.close[j] > recent_high:
        stop = entry - 1.0 * atr_val
        risk = entry - stop
        ok, why = _stop_ok(risk, atr_val, p)
        if not ok:
            return None, why
        return Signal("m5_bias_m1", "buy", entry, stop, entry + p["bias_target_r"] * risk,
                      "M5 above EMA%d (%.2f) and session VWAP (%.2f); M1 EMA%d above EMA%d "
                      "and the last closed M1 bar broke the previous %d highs (%.2f)"
                      % (p["ema_bias"], f.ema_bias[i], f.vwap[i], p["m1_ema_fast"],
                         p["m1_ema_slow"], look, recent_high), f.bars[i].time), "buy setup"

    if bias == "short" and fast < slow and m1.close[j] < recent_low:
        stop = entry + 1.0 * atr_val
        risk = stop - entry
        ok, why = _stop_ok(risk, atr_val, p)
        if not ok:
            return None, why
        return Signal("m5_bias_m1", "sell", entry, stop, entry - p["bias_target_r"] * risk,
                      "M5 below EMA%d (%.2f) and session VWAP (%.2f); M1 EMA%d below EMA%d "
                      "and the last closed M1 bar broke the previous %d lows (%.2f)"
                      % (p["ema_bias"], f.ema_bias[i], f.vwap[i], p["m1_ema_fast"],
                         p["m1_ema_slow"], look, recent_low), f.bars[i].time), "sell setup"

    return None, "M5 bias %s but no M1 trigger on this closed bar" % bias


def session_trend(f: Features, i: int, p: dict) -> Tuple[Optional[Signal], str]:
    return trend_pullback(f, i, p, key="session_trend", windows=p["trend_windows"])


REGISTRY = {
    "trend_pullback": ("Trend + pullback (M5 EMA50, RSI14 dip)", trend_pullback),
    "asian_sweep": ("Asian range liquidity sweep", asian_sweep),
    "m5_bias_m1": ("M5 bias (VWAP + EMA20) with M1 trigger", m5_bias_m1),
    "session_trend": ("Trend + pullback, London / overlap hours only", session_trend),
}

CORE_RULES = tuple(REGISTRY)

# The six later rulesets live in rules_extra.py; registering them here keeps one
# dispatch table for both the live scan and the backtester.
from . import rules_extra  # noqa: E402

REGISTRY.update(rules_extra.REGISTRY)


def evaluate_bar(f: Features, i: int, m1: Optional[M1Features] = None,
                 params: Optional[dict] = None,
                 enabled: Optional[Sequence[str]] = None):
    """Run the enabled rules at one closed bar index. Returns (signals, notes)."""
    p = params_for(params)
    keys = list(enabled) if enabled else list(REGISTRY)
    signals: List[Signal] = []
    notes: List[Dict[str, str]] = []
    for key in keys:
        if key not in REGISTRY:
            notes.append({"strategy": key, "note": "unknown strategy, skipped"})
            continue
        try:
            if key == "m5_bias_m1":
                sig, note = m5_bias_m1(f, i, p, m1)
            else:
                sig, note = REGISTRY[key][1](f, i, p)
        except Exception as exc:  # a broken rule must not kill the scan
            notes.append({"strategy": key, "note": "error: %s" % exc})
            continue
        if sig:
            signals.append(sig)
        notes.append({"strategy": key, "note": note})
    return signals, notes


def dedupe_signals(signals: List[Signal], tolerance_pct: float = 0.1) -> List[Signal]:
    """Drop a signal that repeats another on the same bar at a near-identical price.

    Rules 1 and 4 overlap by design, so without this he would get two copies of
    one trade. The first rule in registry order wins.
    """
    kept: List[Signal] = []
    for sig in signals:
        tol = abs(sig.entry) * (tolerance_pct / 100.0)
        if any(k.side == sig.side and abs(k.entry - sig.entry) <= tol for k in kept):
            continue
        kept.append(sig)
    return kept
