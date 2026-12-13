"""Strategy 3: M5 bias with an M1 trigger.

Rules (as specified):
  * Session VWAP and 20 EMA on M5 set the bias.
  * The M1 chart provides the entry trigger.
  * ATR 14 sizes the stop.

If only M5 data is supplied, the trigger is evaluated on M5 instead. That is an
approximation of the rule as written, not the rule itself, and the report says so
on every run that does it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..engine import Signal
from ..indicators import atr, cross_above, cross_below, ema, session_id, session_vwap
from .base import Strategy


class VwapBias(Strategy):
    def __init__(self):
        super().__init__(
            key="vwap_bias",
            name="VWAP bias, fast trigger",
            description=(
                "Bias from session VWAP and EMA 20, trigger from a fast EMA cross, "
                "ATR 14 stop."
            ),
            default_params={
                "ema_bias": 20,
                "ema_trigger": 9,
                "atr_len": 14,
                "atr_mult": 1.0,
                "rr": 1.5,
                "max_atr_from_vwap": 3.0,
            },
            grid={
                "atr_mult": [0.8, 1.2],
                "rr": [1.2, 1.5],
                "ema_trigger": [5, 9],
            },
            warmup=80,
        )

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.default_params
        df = df.copy()
        sess = session_id(df.index, 0)
        df["vwap"] = session_vwap(df, sess)
        df["ema_bias"] = ema(df["close"], p["ema_bias"])
        df["ema_trigger"] = ema(df["close"], p["ema_trigger"])
        df["atr"] = atr(df["high"], df["low"], df["close"], p["atr_len"])
        return df

    def signals(self, df: pd.DataFrame, params: dict) -> list:
        p = dict(self.default_params)
        p.update(params)

        # Bias source: columns prepared on the bias timeframe when the caller
        # supplied one, otherwise the same grid as execution.
        if "bias_ema" in df.columns:
            bias_ema = df["bias_ema"].to_numpy()
            bias_vwap = df["bias_vwap"].to_numpy()
        else:
            bias_ema = df["ema_bias"].to_numpy()
            bias_vwap = df["vwap"].to_numpy()

        trig_len = int(p["ema_trigger"])
        if trig_len != self.default_params["ema_trigger"]:
            trig = ema(df["close"], trig_len)
        else:
            trig = df["ema_trigger"].to_numpy()

        # Stop sizing comes from the bias timeframe when one was supplied, so an
        # M1 trigger is not handed a stop sized off one-minute noise.
        if "bias_atr" in df.columns:
            atr_v = df["bias_atr"].to_numpy()
        else:
            atr_v = df["atr"].to_numpy()
        close = df["close"].to_numpy()
        up = cross_above(close, trig)
        dn = cross_below(close, trig)

        mult = float(p["atr_mult"])
        rr = float(p["rr"])
        max_far = float(p["max_atr_from_vwap"])

        out = []
        last = -10_000
        for i in range(self.warmup, len(df) - 1):
            if i - last < 4:
                continue
            if not (np.isfinite(atr_v[i]) and np.isfinite(bias_ema[i]) and np.isfinite(bias_vwap[i])):
                continue
            if atr_v[i] <= 0:
                continue
            if abs(close[i] - bias_vwap[i]) > max_far * atr_v[i]:
                continue  # too stretched from VWAP, chasing

            long_bias = close[i] > bias_vwap[i] and close[i] > bias_ema[i]
            short_bias = close[i] < bias_vwap[i] and close[i] < bias_ema[i]

            if long_bias and up[i]:
                stop = close[i] - mult * atr_v[i]
                risk = close[i] - stop
                out.append(Signal(i, "long", stop, close[i] + rr * risk, "vwap_long"))
                last = i
            elif short_bias and dn[i]:
                stop = close[i] + mult * atr_v[i]
                risk = stop - close[i]
                out.append(Signal(i, "short", stop, close[i] - rr * risk, "vwap_short"))
                last = i
        return out
