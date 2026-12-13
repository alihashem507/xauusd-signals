"""Strategy 1: trend + pullback, and its session-restricted twin (strategy 4).

Rules (as specified):
  * EMA 50 on M5 sets direction: only long above it, only short below it.
  * RSI 14 must dip to 40 or lower and turn up for a long (60 or higher and turn
    down for a short).
  * Stop beyond the recent swing, target 1.2 to 1.5 R.

Strategy 4 is the same rule set with entries allowed only inside the London
morning and the London-New York overlap, and the position closed by 16:00 UTC.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..engine import Signal
from ..indicators import atr, ema, rsi, rolling_max, rolling_min
from .base import Strategy, within_windows


class TrendPullback(Strategy):
    def __init__(self, session_windows=None, flat_after: str = None, key: str = "trend_pullback",
                 name: str = "Trend + pullback", description: str = ""):
        super().__init__(
            key=key,
            name=name,
            description=description,
            default_params={
                "ema_len": 50,
                "rsi_len": 14,
                "rsi_pull": 40,
                "rr": 1.3,
                "swing": 10,
                "buffer_atr": 0.20,
                "cooldown": 4,
            },
            grid={
                "rsi_pull": [35, 40, 45],
                "rr": [1.2, 1.5],
                "swing": [5, 12],
            },
            warmup=80,
        )
        self.session_windows = session_windows
        self.flat_after = flat_after

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.default_params
        df = df.copy()
        df["ema"] = ema(df["close"], p["ema_len"])
        df["rsi"] = rsi(df["close"], p["rsi_len"])
        df["atr"] = atr(df["high"], df["low"], df["close"], 14)
        df["swing_hi"] = rolling_max(df["high"], p["swing"])
        df["swing_lo"] = rolling_min(df["low"], p["swing"])
        return df

    def signals(self, df: pd.DataFrame, params: dict) -> list:
        p = dict(self.default_params)
        p.update(params)
        swing = int(p["swing"])
        # Recompute swings if the caller tuned a different lookback.
        if swing != self.default_params["swing"]:
            swing_hi = rolling_max(df["high"], swing)
            swing_lo = rolling_min(df["low"], swing)
        else:
            swing_hi = df["swing_hi"].to_numpy()
            swing_lo = df["swing_lo"].to_numpy()

        ema_v = df["ema"].to_numpy()
        rsi_v = df["rsi"].to_numpy()
        atr_v = df["atr"].to_numpy()
        close = df["close"].to_numpy()
        high = df["high"].to_numpy()
        low = df["low"].to_numpy()

        if self.session_windows:
            allowed = within_windows(df.index, self.session_windows)
        else:
            allowed = np.ones(len(df), dtype=bool)

        pull = float(p["rsi_pull"])
        rr = float(p["rr"])
        buf = float(p["buffer_atr"])
        cooldown = int(p["cooldown"])

        out = []
        last_bar = -10_000
        start = max(self.warmup, swing + 1)
        for i in range(start, len(df) - 1):
            if not allowed[i]:
                continue
            if i - last_bar < cooldown:
                continue
            if not np.isfinite(ema_v[i]) or not np.isfinite(rsi_v[i]) or not np.isfinite(atr_v[i]):
                continue
            if not np.isfinite(swing_hi[i]) or not np.isfinite(swing_lo[i]):
                continue

            turned_up = rsi_v[i - 1] <= pull and rsi_v[i] > rsi_v[i - 1]
            turned_dn = rsi_v[i - 1] >= (100.0 - pull) and rsi_v[i] < rsi_v[i - 1]

            if close[i] > ema_v[i] and turned_up:
                stop = swing_lo[i] - buf * atr_v[i]
                risk = close[i] - stop
                if 0.25 * atr_v[i] <= risk <= 4.0 * atr_v[i]:
                    out.append(Signal(i, "long", stop, close[i] + rr * risk, "trend_long"))
                    last_bar = i
                    continue

            if close[i] < ema_v[i] and turned_dn:
                stop = swing_hi[i] + buf * atr_v[i]
                risk = stop - close[i]
                if 0.25 * atr_v[i] <= risk <= 4.0 * atr_v[i]:
                    out.append(Signal(i, "short", stop, close[i] - rr * risk, "trend_short"))
                    last_bar = i
        return out


class TrendPullbackSessions(TrendPullback):
    """Strategy 4: the same rules, only inside the two liquid windows."""

    def __init__(self):
        super().__init__(
            session_windows=[("07:00", "10:00"), ("12:30", "15:30")],
            flat_after="16:00",
            key="trend_pullback_sessions",
            name="Trend pullback, sessions",
            description=(
                "Strategy 1 restricted to 07:00-10:00 and 12:30-15:30 UTC, "
                "flat by 16:00 UTC."
            ),
        )
