"""Causal indicator helpers.

Every function here uses only information available at the bar it reports on.
No centred windows, no future data. If that ever stops being true the backtest
is worthless, so keep it that way.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def ema(values, length: int) -> np.ndarray:
    s = pd.Series(np.asarray(values, dtype="float64"))
    return s.ewm(span=length, adjust=False, min_periods=length).mean().to_numpy()


def rsi(values, length: int = 14) -> np.ndarray:
    """Wilder's RSI. First `length` values are NaN."""
    s = pd.Series(np.asarray(values, dtype="float64"))
    delta = s.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    alpha = 1.0 / float(length)
    avg_gain = gain.ewm(alpha=alpha, adjust=False, min_periods=length).mean()
    avg_loss = loss.ewm(alpha=alpha, adjust=False, min_periods=length).mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = avg_gain / avg_loss
    out = 100.0 - (100.0 / (1.0 + rs))
    # If there were no losses in the window, RSI is 100 by definition.
    out = out.where(~(avg_loss == 0) | avg_loss.isna(), 100.0)
    return out.to_numpy()


def atr(high, low, close, length: int = 14) -> np.ndarray:
    """Wilder's ATR in price units."""
    h = pd.Series(np.asarray(high, dtype="float64"))
    l = pd.Series(np.asarray(low, dtype="float64"))
    c = pd.Series(np.asarray(close, dtype="float64"))
    prev_c = c.shift(1)
    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / float(length), adjust=False, min_periods=length).mean().to_numpy()


def rolling_max(values, window: int) -> np.ndarray:
    s = pd.Series(np.asarray(values, dtype="float64"))
    return s.rolling(window, min_periods=window).max().to_numpy()


def rolling_min(values, window: int) -> np.ndarray:
    s = pd.Series(np.asarray(values, dtype="float64"))
    return s.rolling(window, min_periods=window).min().to_numpy()


def session_id(index: pd.DatetimeIndex, cutoff_utc_hour: int = 0) -> pd.Series:
    """Group bars into trading days in UTC, optionally shifted so the day starts
    at `cutoff_utc_hour` (a session that straddles midnight UTC)."""
    shifted = index - pd.Timedelta(hours=cutoff_utc_hour)
    return pd.Series(shifted.normalize(), index=index)


def session_vwap(df: pd.DataFrame, session: pd.Series) -> np.ndarray:
    """Volume weighted average price, reset each session.

    Uses tick volume when the file has it. Falls back to an equal-weight running
    mean when tick volume is missing or all zeros, so the column is never a lie
    about being volume weighted.
    """
    typical = (df["high"] + df["low"] + df["close"]) / 3.0
    vol = df["tickvol"].to_numpy(dtype="float64") if "tickvol" in df.columns else np.zeros(len(df))
    if not np.isfinite(vol).any() or float(np.nansum(vol)) <= 0:
        vol = np.ones(len(df), dtype="float64")
    vol = np.where(np.isfinite(vol) & (vol > 0), vol, 0.0)
    t = pd.Series(typical.to_numpy(), index=df.index)
    v = pd.Series(vol, index=df.index)
    pv = (t * v).groupby(session).cumsum()
    vv = v.groupby(session).cumsum()
    with np.errstate(divide="ignore", invalid="ignore"):
        out = pv / vv
    return out.to_numpy()


def cross_above(a, b) -> np.ndarray:
    a = np.asarray(a, dtype="float64")
    b = np.asarray(b, dtype="float64")
    prev = np.concatenate([[np.nan], a[:-1]])
    prevb = np.concatenate([[np.nan], b[:-1]])
    return (prev <= prevb) & (a > b)


def cross_below(a, b) -> np.ndarray:
    a = np.asarray(a, dtype="float64")
    b = np.asarray(b, dtype="float64")
    prev = np.concatenate([[np.nan], a[:-1]])
    prevb = np.concatenate([[np.nan], b[:-1]])
    return (prev >= prevb) & (a < b)
