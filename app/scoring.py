"""Confluence score: 0-100 for a candidate setup, and the reasons behind it.

The score does not decide direction and does not create signals. It grades a
setup the rules already produced, using things that are independently meaningful:

  htf_trend   20  the 30-minute trend agrees with the trade
  location    15  price sits a sane distance from VWAP / the session level
  volatility  10  ATR is inside the band where these rules historically work
  session     10  the clock is in a liquid window
  structure   15  no opposing swing level is sitting in the way
  agreement   20  two or more other rules fired the same way on this bar
  divergence  10  RSI divergence at the last swing backs the direction

The weights are a judgement call, the threshold is not: it is read off the data
by bucketing outcomes by score. If the buckets do not separate winners from
losers, the score is decoration and must be reported as such.
"""
from __future__ import annotations

import statistics
from typing import Dict, List, Optional, Sequence, Tuple

from .features import Features
from .indicators import Bar, ema, rsi

WEIGHTS = {
    "htf_trend": 20.0,
    "location": 15.0,
    "volatility": 10.0,
    "session": 10.0,
    "structure": 15.0,
    "agreement": 20.0,
    "divergence": 10.0,
}

LABELS = {
    "htf_trend": "30m trend",
    "location": "distance from VWAP",
    "volatility": "volatility band",
    "session": "session",
    "structure": "clear structure",
    "agreement": "rule agreement",
    "divergence": "RSI divergence",
}

DEFAULTS = {
    "min_score": 55.0,
    "vol_median_lookback": 200,
    "structure_lookback": 24,
}


def htf_bars(f: Features, factor: int = 6) -> List[Bar]:
    """Aggregate M5 bars into a higher timeframe (6 bars = 30 minutes)."""
    out: List[Bar] = []
    group: List[Bar] = []
    for b in f.bars:
        group.append(b)
        if len(group) == factor:
            out.append(Bar(group[-1].time, group[0].open,
                           max(x.high for x in group), min(x.low for x in group),
                           group[-1].close, sum(x.volume for x in group)))
            group = []
    return out


def _htf_score(f: Features, i: int, side: str, cache: dict) -> Tuple[float, str]:
    key = "htf"
    if key not in cache:
        hb = htf_bars(f)
        closes = [b.close for b in hb]
        cache[key] = (hb, ema(closes, 20) if len(closes) >= 20 else [])
    hb, e = cache[key]
    if not hb or len(e) < 2 or e[-1] is None or e[-5] is None:
        return 0.5, "30m trend not available yet"
    last = hb[-1]
    rising = e[-1] > e[-5]
    falling = e[-1] < e[-5]
    if side == "buy":
        if last.close > e[-1] and rising:
            return 1.0, "30m above a rising EMA20"
        if last.close > e[-1]:
            return 0.5, "30m above EMA20 but flat"
        return 0.0, "30m trend is down"
    if last.close < e[-1] and falling:
        return 1.0, "30m below a falling EMA20"
    if last.close < e[-1]:
        return 0.5, "30m below EMA20 but flat"
    return 0.0, "30m trend is up"


def _location_score(f: Features, i: int, side: str) -> Tuple[float, str]:
    vwap, price, atr = f.vwap[i], f.close[i], f.atr_at(i)
    if vwap is None or atr <= 0:
        return 0.5, "no VWAP yet"
    dist = (price - vwap) / atr
    if side == "buy":
        if 0.0 < dist <= 1.5:
            return 1.0, "%.1f ATR above VWAP" % dist
        if 1.5 < dist <= 2.5:
            return 0.5, "%.1f ATR above VWAP, stretched" % dist
        if dist <= 0:
            return 0.2, "below VWAP"
        return 0.0, "%.1f ATR above VWAP, chasing" % dist
    if -1.5 <= dist < 0.0:
        return 1.0, "%.1f ATR below VWAP" % dist
    if -2.5 <= dist < -1.5:
        return 0.5, "%.1f ATR below VWAP, stretched" % dist
    if dist >= 0:
        return 0.2, "above VWAP"
    return 0.0, "%.1f ATR below VWAP, chasing" % dist


def _vol_score(f: Features, i: int, lookback: int) -> Tuple[float, str]:
    hist = [f.atr[j] for j in range(max(0, i - lookback), i) if f.atr[j]]
    atr = f.atr_at(i)
    if not hist or atr <= 0:
        return 0.5, "no ATR history"
    med = statistics.median(hist)
    ratio = atr / med if med else 0
    if 0.8 <= ratio <= 1.5:
        return 1.0, "ATR %.2fx its median" % ratio
    if 0.5 <= ratio <= 2.0:
        return 0.5, "ATR %.2fx its median" % ratio
    return 0.0, "ATR %.2fx its median, outside the band" % ratio


def _session_score(hour: float) -> Tuple[float, str]:
    for start, end in ((7.0, 10.0), (12.5, 15.5)):
        if start <= hour < end:
            return 1.0, "London / New York overlap window"
    for start, end in ((10.0, 12.5), (15.5, 16.0)):
        if start <= hour < end:
            return 0.5, "thin part of the session"
    return 0.0, "outside the liquid windows"


def _structure_score(f: Features, i: int, side: str, lookback: int) -> Tuple[float, str]:
    atr = f.atr_at(i)
    if atr <= 0:
        return 0.5, "no ATR"
    start = max(0, i - lookback)
    window = f.bars[start:i]
    if len(window) < 5:
        return 0.5, "not enough bars for structure"
    if side == "buy":
        level = max(b.high for b in window)
        gap = (level - f.close[i]) / atr
    else:
        level = min(b.low for b in window)
        gap = (f.close[i] - level) / atr
    if gap > 2.0:
        return 1.0, "next opposing level %.1f ATR away" % gap
    if gap > 1.0:
        return 0.5, "opposing level %.1f ATR away" % gap
    if gap > 0:
        return 0.2, "opposing level only %.1f ATR away" % gap
    return 1.0, "price already beyond the %d-bar range" % lookback


def _agreement_score(others_same_direction: int) -> Tuple[float, str]:
    if others_same_direction >= 2:
        return 1.0, "%d other rules fired the same way" % others_same_direction
    if others_same_direction == 1:
        return 0.5, "1 other rule fired the same way"
    return 0.0, "no other rule agrees"


def rsi_divergence(f: Features, i: int, side: str, span: int = 40) -> Tuple[bool, str]:
    """Classic divergence: the second half of the window makes a lower low while RSI
    makes a higher low (mirror for highs). Compared between the two halves only, so
    a random pivot pair inside one half cannot fake it.
    """
    if i < span + 2:
        return False, ""
    lo = i - span
    mid = lo + span // 2
    first = range(lo, mid)
    second = range(mid, i + 1)
    if side == "buy":
        k1 = min(first, key=lambda k: f.bars[k].low)
        k2 = min(second, key=lambda k: f.bars[k].low)
        r1, r2 = f.rsi[k1], f.rsi[k2]
        if r1 is None or r2 is None:
            return False, ""
        if f.bars[k2].low < f.bars[k1].low and r2 > r1 + 2.0:
            return True, ("price made a lower low (%.2f then %.2f) while RSI made a "
                          "higher low (%.1f then %.1f)" % (f.bars[k1].low, f.bars[k2].low, r1, r2))
        return False, ""
    k1 = max(first, key=lambda k: f.bars[k].high)
    k2 = max(second, key=lambda k: f.bars[k].high)
    r1, r2 = f.rsi[k1], f.rsi[k2]
    if r1 is None or r2 is None:
        return False, ""
    if f.bars[k2].high > f.bars[k1].high and r2 < r1 - 2.0:
        return True, ("price made a higher high (%.2f then %.2f) while RSI made a "
                      "lower high (%.1f then %.1f)" % (f.bars[k1].high, f.bars[k2].high, r1, r2))
    return False, ""


def score_setup(f: Features, i: int, side: str, params: Optional[dict] = None,
                agreement: int = 0, cache: Optional[dict] = None) -> Dict:
    """Return {score, components, reasons} for one candidate setup."""
    p = dict(DEFAULTS)
    p.update(params or {})
    cache = {} if cache is None else cache
    parts: Dict[str, Tuple[float, str]] = {}
    parts["htf_trend"] = _htf_score(f, i, side, cache)
    parts["location"] = _location_score(f, i, side)
    parts["volatility"] = _vol_score(f, i, int(p["vol_median_lookback"]))
    parts["session"] = _session_score(f.hour[i])
    parts["structure"] = _structure_score(f, i, side, int(p["structure_lookback"]))
    parts["agreement"] = _agreement_score(agreement)
    div, div_note = rsi_divergence(f, i, side)
    parts["divergence"] = (1.0, div_note) if div else (0.0, "no divergence at the last swing")

    score = 0.0
    for key, (frac, _) in parts.items():
        score += WEIGHTS[key] * frac
    ranked = sorted(parts.items(), key=lambda kv: WEIGHTS[kv[0]] * kv[1][0], reverse=True)
    reasons = []
    for key, (frac, note) in ranked:
        if frac <= 0:
            continue
        reasons.append({"component": LABELS[key], "points": round(WEIGHTS[key] * frac, 1),
                        "note": note})
    return {"score": round(score, 1), "components": {k: round(WEIGHTS[k] * v[0], 1)
                                                     for k, v in parts.items()},
            "reasons": reasons[:3], "all_components": parts}
