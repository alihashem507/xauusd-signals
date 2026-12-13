"""Adapter: the live signal rules, wearing this engine's Strategy interface.

The rules live in app/strategies.py and nowhere else. This file converts their
output into the engine's Signal(index, side, stop, target), so a backtest
measures exactly the code that sends the alert, and a rule change can never
drift between research and the phone.
"""
from __future__ import annotations

import os
import sys

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from app import strategies as shared                      # noqa: E402
from app.features import Features, M1Features             # noqa: E402
from app.indicators import Bar                            # noqa: E402
from ..engine import Signal                               # noqa: E402
from .base import Strategy                                # noqa: E402

ORDER = ("trend_pullback", "asian_sweep", "m5_bias_m1", "session_trend")


def bars_from_frame(df: pd.DataFrame):
    out = []
    for ts, row in zip(df.index, df[["open", "high", "low", "close"]].to_numpy()):
        vol = 0.0
        if "tickvol" in df.columns:
            vol = 0.0
        out.append(Bar(int(ts.timestamp()), row[0], row[1], row[2], row[3], vol))
    return out


class SharedRule(Strategy):
    """One live rule, evaluated at every bar of the frame."""

    def __init__(self, key: str, m1_df: pd.DataFrame = None):
        name = shared.REGISTRY[key][0]
        super().__init__(
            key=key,
            name=name,
            description="The live scan's own rule (app/strategies.py), unchanged. "
                        "No parameter search: these are the settings that run every 5 minutes.",
            default_params=dict(shared.DEFAULTS),
            grid={},
            warmup=60,
        )
        self.m1_df = m1_df

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        return df

    def signals(self, df: pd.DataFrame, params: dict) -> list:
        p = dict(self.default_params)
        p.update(params or {})
        f = Features(bars_from_frame(df), p)
        m1 = None
        if self.m1_df is not None and len(self.m1_df):
            m1 = M1Features(bars_from_frame(self.m1_df), p)
        # Call the rule directly: this loop runs hundreds of thousands of times in
        # the machine-learning study, and rebuilding the params dict per bar was
        # most of the cost.
        fn = shared.REGISTRY[self.key][1]
        out = []
        if self.key == "m5_bias_m1":
            for i in range(self.warmup, len(df) - 1):
                sig, _ = shared.m5_bias_m1(f, i, p, m1)
                if sig:
                    out.append(Signal(i, "long" if sig.side == "buy" else "short",
                                      sig.stop, sig.target, sig.strategy))
            return out
        for i in range(self.warmup, len(df) - 1):
            sig, _ = fn(f, i, p)
            if sig:
                out.append(Signal(i, "long" if sig.side == "buy" else "short",
                                  sig.stop, sig.target, sig.strategy))
        return out


def shared_strategies(m1_df: pd.DataFrame = None) -> list:
    return [SharedRule(key, m1_df) for key in ORDER]
