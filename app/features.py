"""Causal indicator arrays over a whole bar series, computed once.

Every array here at index i depends only on bars 0..i. That lets one rule
implementation serve both jobs: the live scan reads the last index, the
backtester reads every index in turn, and neither recomputes indicators.

The look-ahead test in research/ deletes future bars and checks that no earlier
signal changes, which is the check that keeps this honest.
"""
from __future__ import annotations

import bisect
from typing import List, Optional, Sequence

from .indicators import Bar, atr, ema, rsi, session_vwap, utc_date, utc_hour

DEFAULTS = {
    "ema_trend": 50,
    "ema_bias": 20,
    "rsi_period": 14,
    "atr_period": 14,
    "swing_lookback": 6,
    "m1_ema_fast": 9,
    "m1_ema_slow": 21,
}


class Features:
    def __init__(self, bars: Sequence[Bar], params: Optional[dict] = None):
        self.bars = list(bars)
        p = dict(DEFAULTS)
        p.update(params or {})
        self.p = p
        closes = [b.close for b in self.bars]
        self.close = closes
        self.ema_trend = ema(closes, p["ema_trend"])
        self.ema_bias = ema(closes, p["ema_bias"])
        self.rsi = rsi(closes, p["rsi_period"])
        self.atr = atr(self.bars, p["atr_period"])
        self.vwap = session_vwap(self.bars)
        self.swing_hi = _rolling_max(self.bars, p["swing_lookback"])
        self.swing_lo = _rolling_min(self.bars, p["swing_lookback"])
        self.hour = [utc_hour(b.time) for b in self.bars]
        self.day = [utc_date(b.time) for b in self.bars]
        self._asian: dict = {}
        self.step = _median_step(self.bars)

    def close_time(self, i: int) -> int:
        """Epoch time at which bar i finished forming."""
        return self.bars[i].time + self.step

    def n(self) -> int:
        return len(self.bars)

    def ready(self, i: int) -> bool:
        return (0 <= i < len(self.bars)
                and self.ema_trend[i] is not None and self.rsi[i] is not None
                and self.atr[i] is not None and self.vwap[i] is not None
                and self.swing_hi[i] is not None and self.swing_lo[i] is not None)

    def atr_at(self, i: int) -> float:
        return float(self.atr[i] or 0.0)

    def asian_range(self, i: int, start_h: float, end_h: float):
        """Asian session high/low for the UTC day of bar i, from bars before i only.

        Cached per day. Bars after the window closes are never consulted, so a
        range can never contain a high the trader could not have seen.
        """
        day = self.day[i]
        key = (day, start_h, end_h)
        if key in self._asian:
            return self._asian[key]
        hi = lo = None
        for j in range(i, -1, -1):
            if self.day[j] != day:
                break
            if start_h <= self.hour[j] < end_h:
                hi = self.bars[j].high if hi is None else max(hi, self.bars[j].high)
                lo = self.bars[j].low if lo is None else min(lo, self.bars[j].low)
        self._asian[key] = (hi, lo)
        return hi, lo


class M1Features:
    """M1 bars with their own EMAs, plus a lookup for 'the last M1 bar at or before time t'."""

    def __init__(self, bars: Sequence[Bar], params: Optional[dict] = None):
        self.bars = list(bars)
        p = dict(DEFAULTS)
        p.update(params or {})
        self.p = p
        closes = [b.close for b in self.bars]
        self.close = closes
        self.fast = ema(closes, p["m1_ema_fast"])
        self.slow = ema(closes, p["m1_ema_slow"])
        self.times = [b.time for b in self.bars]

    def last_index_at(self, t: int) -> int:
        """Index of the newest M1 bar that has closed by epoch time t."""
        j = bisect.bisect_right(self.times, int(t)) - 1
        return j

    def ready(self, j: int) -> bool:
        return 0 <= j < len(self.bars) and self.fast[j] is not None and self.slow[j] is not None


def _median_step(bars: Sequence[Bar]) -> int:
    if len(bars) < 2:
        return 300
    diffs = sorted(bars[i + 1].time - bars[i].time for i in range(len(bars) - 1))
    step = diffs[len(diffs) // 2]
    return int(step) if step > 0 else 300


def _rolling_max(bars: Sequence[Bar], k: int) -> List[Optional[float]]:
    out: List[Optional[float]] = [None] * len(bars)
    for i in range(len(bars)):
        start = max(0, i - k + 1)
        if i - start + 1 < k:
            continue
        out[i] = max(b.high for b in bars[start:i + 1])
    return out


def _rolling_min(bars: Sequence[Bar], k: int) -> List[Optional[float]]:
    out: List[Optional[float]] = [None] * len(bars)
    for i in range(len(bars)):
        start = max(0, i - k + 1)
        if i - start + 1 < k:
            continue
        out[i] = min(b.low for b in bars[start:i + 1])
    return out
