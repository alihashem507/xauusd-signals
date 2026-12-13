"""Indicator maths for the XAUUSD signal engine.

Standard library only. Nothing here looks ahead: index i uses values at <= i.
Every function returns a list as long as its input, padded with None until the
indicator has enough history.
"""
from __future__ import annotations

import datetime as dt
from typing import List, Optional, Sequence


class Bar:
    """One OHLC bar. time is the bar open time, epoch seconds, UTC."""

    __slots__ = ("time", "open", "high", "low", "close", "volume")

    def __init__(self, time, open, high, low, close, volume=0.0):
        self.time = int(time)
        self.open = float(open)
        self.high = float(high)
        self.low = float(low)
        self.close = float(close)
        self.volume = float(volume or 0.0)

    def as_dict(self):
        return {"time": self.time, "open": self.open, "high": self.high,
                "low": self.low, "close": self.close, "volume": self.volume}

    def __repr__(self):  # pragma: no cover
        return "Bar(%s O%.2f H%.2f L%.2f C%.2f)" % (
            dt.datetime.utcfromtimestamp(self.time).strftime("%Y-%m-%d %H:%M"),
            self.open, self.high, self.low, self.close)


def utc_dt(ts: int) -> dt.datetime:
    return dt.datetime.utcfromtimestamp(int(ts))


def utc_date(ts: int) -> dt.date:
    return utc_dt(ts).date()


def utc_hour(ts: int) -> float:
    """Hour of day as a float in UTC, e.g. 12.5 = 12:30."""
    d = utc_dt(ts)
    return d.hour + d.minute / 60.0


def ema(values: Sequence[float], period: int) -> List[Optional[float]]:
    out: List[Optional[float]] = [None] * len(values)
    if period <= 0 or len(values) < period:
        return out
    k = 2.0 / (period + 1.0)
    prev = sum(values[:period]) / period
    out[period - 1] = prev
    for i in range(period, len(values)):
        prev = values[i] * k + prev * (1.0 - k)
        out[i] = prev
    return out


def rsi(values: Sequence[float], period: int = 14) -> List[Optional[float]]:
    """Wilder's RSI."""
    out: List[Optional[float]] = [None] * len(values)
    if len(values) <= period:
        return out
    gain = loss = 0.0
    for i in range(1, period + 1):
        d = values[i] - values[i - 1]
        if d >= 0:
            gain += d
        else:
            loss -= d
    avg_gain, avg_loss = gain / period, loss / period
    out[period] = 100.0 if avg_loss == 0 else 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
    for i in range(period + 1, len(values)):
        d = values[i] - values[i - 1]
        g = d if d > 0 else 0.0
        l = -d if d < 0 else 0.0
        avg_gain = (avg_gain * (period - 1) + g) / period
        avg_loss = (avg_loss * (period - 1) + l) / period
        out[i] = 100.0 if avg_loss == 0 else 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
    return out


def true_range(bars: Sequence[Bar]) -> List[Optional[float]]:
    out: List[Optional[float]] = [None] * len(bars)
    for i, b in enumerate(bars):
        if i == 0:
            out[i] = b.high - b.low
        else:
            pc = bars[i - 1].close
            out[i] = max(b.high - b.low, abs(b.high - pc), abs(b.low - pc))
    return out


def atr(bars: Sequence[Bar], period: int = 14) -> List[Optional[float]]:
    """Wilder's ATR."""
    tr = true_range(bars)
    out: List[Optional[float]] = [None] * len(bars)
    if len(bars) < period:
        return out
    first = sum(x for x in tr[:period] if x is not None) / period
    out[period - 1] = first
    prev = first
    for i in range(period, len(bars)):
        prev = (prev * (period - 1) + (tr[i] or 0.0)) / period
        out[i] = prev
    return out


def session_vwap(bars: Sequence[Bar]) -> List[Optional[float]]:
    """Volume weighted average price, reset at 00:00 UTC each day."""
    out: List[Optional[float]] = [None] * len(bars)
    day = None
    pv = 0.0
    vol = 0.0
    for i, b in enumerate(bars):
        d = utc_date(b.time)
        if d != day:
            day, pv, vol = d, 0.0, 0.0
        typical = (b.high + b.low + b.close) / 3.0
        v = b.volume if b.volume > 0 else 1.0
        pv += typical * v
        vol += v
        out[i] = pv / vol if vol else None
    return out


def swing_low(bars: Sequence[Bar], end: int, lookback: int) -> Optional[float]:
    start = max(0, end - lookback + 1)
    chunk = [b.low for b in bars[start:end + 1]]
    return min(chunk) if chunk else None


def swing_high(bars: Sequence[Bar], end: int, lookback: int) -> Optional[float]:
    start = max(0, end - lookback + 1)
    chunk = [b.high for b in bars[start:end + 1]]
    return max(chunk) if chunk else None


def session_range(bars: Sequence[Bar], day: dt.date, start_h: float, end_h: float):
    """High/low of a session window on one UTC day. Returns (high, low) or None."""
    hi = lo = None
    for b in bars:
        if utc_date(b.time) != day:
            continue
        h = utc_hour(b.time)
        if start_h <= h < end_h:
            hi = b.high if hi is None else max(hi, b.high)
            lo = b.low if lo is None else min(lo, b.low)
    if hi is None or lo is None:
        return None
    return hi, lo
