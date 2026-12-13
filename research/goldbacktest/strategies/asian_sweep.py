"""Strategy 2: Asian range liquidity sweep.

Rules (as specified):
  * Mark the Asian session high and low.
  * Wait for price to sweep that range, then come back inside.
  * Enter on the reclaim: short after a sweep of the high that closes back below
    it, long after a sweep of the low that closes back above it.

The range is only ever built from completed Asian-session bars, and a day's range
is only used after the session it describes has ended. That ordering is what
keeps the strategy from trading on a high it could not have known yet.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..engine import Signal
from ..indicators import atr
from .base import Strategy, hhmm, minutes_of_day


class AsianSweep(Strategy):
    def __init__(self):
        super().__init__(
            key="asian_sweep",
            name="Asian range sweep",
            description=(
                "Sweep of the Asian session high/low, entry on the reclaim back inside."
            ),
            default_params={
                "asian_start": "00:00",
                "asian_end": "07:00",
                "trade_end": "16:00",
                "rr": 1.5,
                "buffer_atr": 0.15,
                "min_range_atr": 1.0,
                "max_per_day": 2,
            },
            grid={
                "rr": [1.2, 1.5, 2.0],
                "buffer_atr": [0.05, 0.30],
                "min_range_atr": [0.5, 1.0],
            },
            warmup=80,
        )

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["atr"] = atr(df["high"], df["low"], df["close"], 14)
        return df

    def signals(self, df: pd.DataFrame, params: dict) -> list:
        p = dict(self.default_params)
        p.update(params)
        a_start = hhmm(p["asian_start"])
        a_end = hhmm(p["asian_end"])
        t_end = hhmm(p["trade_end"])
        rr = float(p["rr"])
        buf = float(p["buffer_atr"])
        min_range = float(p["min_range_atr"])
        max_day = int(p["max_per_day"])

        tod = minutes_of_day(df.index)
        atr_v = df["atr"].to_numpy()
        high = df["high"].to_numpy()
        low = df["low"].to_numpy()
        close = df["close"].to_numpy()
        dates = df.index.normalize().to_numpy()

        # One pass: daily Asian high/low from that day's completed Asian bars.
        asian_hi: dict = {}
        asian_lo: dict = {}
        for i in range(len(df)):
            if a_start <= tod[i] < a_end:
                d = dates[i]
                hi = asian_hi.get(d)
                lo = asian_lo.get(d)
                asian_hi[d] = high[i] if hi is None else max(hi, high[i])
                asian_lo[d] = low[i] if lo is None else min(lo, low[i])

        out = []
        current_day = None
        state = None

        def new_state(ah, al):
            return {
                "ah": ah,
                "al": al,
                "swept_hi": False,
                "swept_lo": False,
                "fired_hi": False,
                "fired_lo": False,
                "ext_hi": ah,
                "ext_lo": al,
                "count": 0,
            }

        for i in range(self.warmup, len(df) - 1):
            d = dates[i]
            if d != current_day:
                current_day = d
                ah = asian_hi.get(d)
                al = asian_lo.get(d)
                state = new_state(ah, al) if (ah is not None and al is not None) else None

            if state is None:
                continue
            if tod[i] < a_end or tod[i] >= t_end:
                continue
            if state["count"] >= max_day:
                continue
            if not np.isfinite(atr_v[i]):
                continue

            ah, al = state["ah"], state["al"]
            # A range narrower than one ATR is noise, not liquidity.
            if (ah - al) < min_range * atr_v[i]:
                continue

            if high[i] > ah:
                state["swept_hi"] = True
                state["ext_hi"] = max(state["ext_hi"], high[i])
            if low[i] < al:
                state["swept_lo"] = True
                state["ext_lo"] = min(state["ext_lo"], low[i])

            # Reclaim of the high: swept above, now closed back below -> short.
            if state["swept_hi"] and not state["fired_hi"] and close[i] < ah:
                stop = state["ext_hi"] + buf * atr_v[i]
                risk = stop - close[i]
                if risk > 0:
                    out.append(
                        Signal(i, "short", stop, close[i] - rr * risk, "sweep_high")
                    )
                    state["fired_hi"] = True
                    state["count"] += 1
                    continue

            # Reclaim of the low -> long.
            if state["swept_lo"] and not state["fired_lo"] and close[i] > al:
                stop = state["ext_lo"] - buf * atr_v[i]
                risk = close[i] - stop
                if risk > 0:
                    out.append(
                        Signal(i, "long", stop, close[i] + rr * risk, "sweep_low")
                    )
                    state["fired_lo"] = True
                    state["count"] += 1
        return out
