"""Six more rulesets, same shape and same cost model as the first four.

Each returns (Signal, note) for a closed bar index, reads only causal features,
and goes through the same risk and scoring layers as everything else.

  pd_sweep_reclaim   sweep of the prior day's high/low, close back inside
  vwap_reversion     fade a stretched move back to VWAP, only in range conditions
  asian_break_retest Asian range breakout, entry on the retest of the edge
  london_reversal    the first London impulse fails and reverses through the open
  trend_continuation higher lows, pullback to EMA20, continuation entry
  divergence_reversal RSI divergence at a prior swing, with a confirmation close
"""
from __future__ import annotations

import datetime as dt
from typing import List, Optional, Tuple

from .features import Features
from .indicators import Bar
from .rules_base import DEFAULTS as BASE_DEFAULTS, Signal, in_windows
from .rules_base import stop_ok as _stop_ok
from .scoring import rsi_divergence

# These live in rules_base.DEFAULTS so every module sees one parameter set.
EXTRA_DEFAULTS = {}


def params(p: Optional[dict] = None) -> dict:
    out = dict(BASE_DEFAULTS)
    out.update(EXTRA_DEFAULTS)
    out.update(p or {})
    return out


def prior_day_range(f: Features, i: int) -> Optional[Tuple[float, float]]:
    """High and low of the previous UTC day, from bars strictly before today."""
    today = f.day[i]
    hi = lo = None
    for j in range(i, -1, -1):
        if f.day[j] == today:
            continue
        d = f.day[j]
        if hi is None:
            ref = d
        if d != ref:
            break
        hi = f.bars[j].high if hi is None else max(hi, f.bars[j].high)
        lo = f.bars[j].low if lo is None else min(lo, f.bars[j].low)
    if hi is None:
        return None
    return hi, lo


def pd_sweep_reclaim(f: Features, i: int, p: dict) -> Tuple[Optional[Signal], str]:
    if not f.ready(i) or i < 1:
        return None, "not enough closed bars"
    if not in_windows(f.hour[i], p["sweep_window"]):
        return None, "outside the 07:00-16:00 UTC window"
    rng = prior_day_range(f, i)
    if rng is None:
        return None, "no prior day range yet"
    pdh, pdl = rng
    atr_val = f.atr_at(i)
    bar, prev = f.bars[i], f.bars[i - 1]
    entry = bar.close
    if bar.low < pdl and entry > pdl and prev.close >= pdl:
        stop = min(bar.low, prev.low) - p["sweep_buffer_atr"] * atr_val
        ok, why = _stop_ok(entry - stop, atr_val, p)
        if not ok:
            return None, why
        return Signal("pd_sweep_reclaim", "buy", entry, stop,
                      entry + p["sweep_target_r"] * (entry - stop),
                      "swept the prior day low %.2f (low %.2f) and closed back above it"
                      % (pdl, bar.low), bar.time), "buy setup"
    if bar.high > pdh and entry < pdh and prev.close <= pdh:
        stop = max(bar.high, prev.high) + p["sweep_buffer_atr"] * atr_val
        ok, why = _stop_ok(stop - entry, atr_val, p)
        if not ok:
            return None, why
        return Signal("pd_sweep_reclaim", "sell", entry, stop,
                      entry - p["sweep_target_r"] * (stop - entry),
                      "swept the prior day high %.2f (high %.2f) and closed back below it"
                      % (pdh, bar.high), bar.time), "sell setup"
    return None, "no sweep of the prior day range"


def vwap_reversion(f: Features, i: int, p: dict) -> Tuple[Optional[Signal], str]:
    if not f.ready(i) or i < 30 or f.ema_trend[i] is None or f.ema_trend[i - 10] is None:
        return None, "not enough closed bars"
    atr_val = f.atr_at(i)
    if atr_val <= 0:
        return None, "ATR not ready"
    # Range condition: the trend EMA is flat and price has not run away from VWAP.
    slope = abs(f.ema_trend[i] - f.ema_trend[i - 10]) / atr_val
    if slope > p["reversion_max_trend_atr"]:
        return None, "trending session (EMA slope %.2f ATR), do not fade it" % slope
    vwap, price = f.vwap[i], f.close[i]
    if vwap is None:
        return None, "no VWAP"
    dist = (price - vwap) / atr_val
    bar = f.bars[i]
    rsi_now, rsi_prev = f.rsi[i], f.rsi[i - 1]
    if rsi_now is None or rsi_prev is None:
        return None, "RSI not ready"
    if not (-p["reversion_max_vwap_atr"] <= dist <= -p["reversion_vwap_atr"]):
        pass
    if (dist <= -p["reversion_vwap_atr"] and dist >= -p["reversion_max_vwap_atr"]
            and rsi_now <= p["reversion_rsi_long"] and rsi_now > rsi_prev
            and bar.close > bar.open):
        stop = bar.low - p["stop_buffer_atr"] * atr_val
        ok, why = _stop_ok(price - stop, atr_val, p)
        if not ok:
            return None, why
        return Signal("vwap_reversion", "buy", price, stop,
                      min(vwap, price + p["reversion_target_r"] * (price - stop)),
                      "price %.1f ATR under VWAP in a flat session and closed up" % abs(dist),
                      bar.time), "buy setup"
    if (p["reversion_vwap_atr"] <= dist <= p["reversion_max_vwap_atr"]
            and rsi_now >= p["reversion_rsi_short"] and rsi_now < rsi_prev
            and bar.close < bar.open):
        stop = bar.high + p["stop_buffer_atr"] * atr_val
        ok, why = _stop_ok(stop - price, atr_val, p)
        if not ok:
            return None, why
        return Signal("vwap_reversion", "sell", price, stop,
                      max(vwap, price - p["reversion_target_r"] * (stop - price)),
                      "price %.1f ATR over VWAP in a flat session and closed down" % dist,
                      bar.time), "sell setup"
    return None, "price is not stretched from VWAP"


def asian_break_retest(f: Features, i: int, p: dict) -> Tuple[Optional[Signal], str]:
    if not f.ready(i):
        return None, "not enough closed bars"
    if not in_windows(f.hour[i], p["breakout_window"]):
        return None, "outside the 07:00-16:00 UTC window"
    rng = f.asian_range(i, p["asian_start_h"], p["asian_end_h"])
    if rng[0] is None:
        return None, "no Asian range yet"
    hi, lo = rng
    atr_val = f.atr_at(i)
    bar = f.bars[i]
    # Find the first break of the range today, then require a retest of the edge.
    broke_up = broke_down = False
    for j in range(i - 1, -1, -1):
        if f.day[j] != f.day[i]:
            break
        if f.hour[j] < p["asian_end_h"]:
            break
        if not broke_up and f.close[j] > hi:
            broke_up = True
            break_index = j
            break
        if not broke_down and f.close[j] < lo:
            broke_down = True
            break
    if broke_up and bar.low <= hi and bar.close > hi:
        stop = min(bar.low, f.bars[i - 1].low) - p["stop_buffer_atr"] * atr_val
        ok, why = _stop_ok(bar.close - stop, atr_val, p)
        if not ok:
            return None, why
        return Signal("asian_break_retest", "buy", bar.close, stop,
                      bar.close + p["breakout_target_r"] * (bar.close - stop),
                      "broke the Asian high %.2f, retested it and held" % hi, bar.time), "buy setup"
    if broke_down and bar.high >= lo and bar.close < lo:
        stop = max(bar.high, f.bars[i - 1].high) + p["stop_buffer_atr"] * atr_val
        ok, why = _stop_ok(stop - bar.close, atr_val, p)
        if not ok:
            return None, why
        return Signal("asian_break_retest", "sell", bar.close, stop,
                      bar.close - p["breakout_target_r"] * (stop - bar.close),
                      "broke the Asian low %.2f, retested it and failed" % lo, bar.time), "sell setup"
    return None, "no Asian breakout with a retest"


def london_reversal(f: Features, i: int, p: dict) -> Tuple[Optional[Signal], str]:
    if not f.ready(i):
        return None, "not enough closed bars"
    if not in_windows(f.hour[i], p["london_window"]):
        return None, "outside the 07:00-09:30 UTC London window"
    atr_val = f.atr_at(i)
    # The 07:00 UTC bar's open is the London reference price for the day.
    open_px = None
    for j in range(i, -1, -1):
        if f.day[j] != f.day[i]:
            break
        if abs(f.hour[j] - 7.0) < 1e-9:
            open_px = f.bars[j].open
            break
    if open_px is None:
        return None, "no 07:00 UTC bar for today yet"
    bar = f.bars[i]
    impulse = p["london_impulse_atr"] * atr_val
    if bar.high > open_px + impulse and bar.close < open_px:
        stop = bar.high + p["stop_buffer_atr"] * atr_val
        ok, why = _stop_ok(stop - bar.close, atr_val, p)
        if not ok:
            return None, why
        return Signal("london_reversal", "sell", bar.close, stop,
                      bar.close - p["reversal_target_r"] * (stop - bar.close),
                      "London pushed %.2f above the 07:00 open and closed back under it"
                      % (bar.high - open_px), bar.time), "sell setup"
    if bar.low < open_px - impulse and bar.close > open_px:
        stop = bar.low - p["stop_buffer_atr"] * atr_val
        ok, why = _stop_ok(bar.close - stop, atr_val, p)
        if not ok:
            return None, why
        return Signal("london_reversal", "buy", bar.close, stop,
                      bar.close + p["reversal_target_r"] * (bar.close - stop),
                      "London pushed %.2f below the 07:00 open and closed back over it"
                      % (open_px - bar.low), bar.time), "buy setup"
    return None, "no failed London impulse"


def trend_continuation(f: Features, i: int, p: dict) -> Tuple[Optional[Signal], str]:
    if not f.ready(i) or i < 20 or f.ema_bias[i] is None or f.ema_trend[i - 10] is None:
        return None, "not enough closed bars"
    atr_val = f.atr_at(i)
    bar = f.bars[i]
    rising = f.ema_trend[i] > f.ema_trend[i - 10]
    falling = f.ema_trend[i] < f.ema_trend[i - 10]
    lows = [min(b.low for b in f.bars[k - 5:k]) for k in range(i - 14, i - 4, 3)]
    highs = [max(b.high for b in f.bars[k - 5:k]) for k in range(i - 14, i - 4, 3)]
    higher_lows = len(lows) >= 3 and lows[-1] > lows[-2] > lows[-3]
    lower_highs = len(highs) >= 3 and highs[-1] < highs[-2] < highs[-3]
    near_ema = abs(bar.close - f.ema_bias[i]) <= 0.4 * atr_val

    if rising and higher_lows and near_ema and bar.close > bar.open and bar.close > f.ema_bias[i]:
        stop = min(bar.low, f.bars[i - 1].low) - p["stop_buffer_atr"] * atr_val
        ok, why = _stop_ok(bar.close - stop, atr_val, p)
        if not ok:
            return None, why
        return Signal("trend_continuation", "buy", bar.close, stop,
                      bar.close + p["continuation_target_r"] * (bar.close - stop),
                      "higher lows with EMA%d rising, pullback held the EMA20 and closed up"
                      % p["ema_trend"], bar.time), "buy setup"
    if falling and lower_highs and near_ema and bar.close < bar.open and bar.close < f.ema_bias[i]:
        stop = max(bar.high, f.bars[i - 1].high) + p["stop_buffer_atr"] * atr_val
        ok, why = _stop_ok(stop - bar.close, atr_val, p)
        if not ok:
            return None, why
        return Signal("trend_continuation", "sell", bar.close, stop,
                      bar.close - p["continuation_target_r"] * (stop - bar.close),
                      "lower highs with EMA%d falling, pullback held the EMA20 and closed down"
                      % p["ema_trend"], bar.time), "sell setup"
    return None, "no structure pullback in a trend"


def _swing_is_recent(f: Features, i: int, side: str, within: int) -> bool:
    """The extreme of the last 10 bars must itself be a recent bar.

    That keeps the divergence anchored to the swing price is actually reacting to,
    instead of any old pivot in the window.
    """
    span = list(range(max(1, i - 9), i + 1))
    if len(span) < 5:
        return False
    if side == "buy":
        low_idx = min(span, key=lambda k: f.bars[k].low)
        return low_idx >= i - within
    high_idx = max(span, key=lambda k: f.bars[k].high)
    return high_idx >= i - within


def divergence_reversal(f: Features, i: int, p: dict) -> Tuple[Optional[Signal], str]:
    if not f.ready(i) or i < 60:
        return None, "not enough closed bars"
    atr_val = f.atr_at(i)
    bar, prev = f.bars[i], f.bars[i - 1]
    for side in ("buy", "sell"):
        found, note = rsi_divergence(f, i, side)
        if not found:
            continue
        recent = _swing_is_recent(f, i, side, int(p["divergence_swing_bars"]))
        if not recent:
            continue
        rsi_now, rsi_prev = f.rsi[i], f.rsi[i - 1]
        turning = rsi_now is not None and rsi_prev is not None and (
            (side == "buy" and rsi_now > rsi_prev) or (side == "sell" and rsi_now < rsi_prev))
        if not turning:
            continue
        # Divergence only means something from an extreme, not mid-range.
        if side == "buy" and (rsi_now is None or rsi_now > 45.0):
            continue
        if side == "sell" and (rsi_now is None or rsi_now < 55.0):
            continue
        if side == "buy" and bar.close > prev.high:
            stop = min(b.low for b in f.bars[i - 8:i + 1]) - p["stop_buffer_atr"] * atr_val
            ok, why = _stop_ok(bar.close - stop, atr_val, p)
            if not ok:
                return None, why
            return Signal("divergence_reversal", "buy", bar.close, stop,
                          bar.close + p["divergence_target_r"] * (bar.close - stop),
                          note + ", confirmed by a close above the prior bar", bar.time), "buy setup"
        if side == "sell" and bar.close < prev.low:
            stop = max(b.high for b in f.bars[i - 8:i + 1]) + p["stop_buffer_atr"] * atr_val
            ok, why = _stop_ok(stop - bar.close, atr_val, p)
            if not ok:
                return None, why
            return Signal("divergence_reversal", "sell", bar.close, stop,
                          bar.close - p["divergence_target_r"] * (stop - bar.close),
                          note + ", confirmed by a close below the prior bar", bar.time), "sell setup"
    return None, "no divergence with a confirmation close"


REGISTRY = {
    "pd_sweep_reclaim": ("Prior-day sweep and reclaim", pd_sweep_reclaim),
    "vwap_reversion": ("VWAP mean reversion in range conditions", vwap_reversion),
    "asian_break_retest": ("Asian range breakout with retest", asian_break_retest),
    "london_reversal": ("London open failed impulse reversal", london_reversal),
    "trend_continuation": ("Trend continuation on a structure pullback", trend_continuation),
    "divergence_reversal": ("RSI divergence at a prior swing", divergence_reversal),
}
