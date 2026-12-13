"""Strategy registry."""

from __future__ import annotations

from .asian_sweep import AsianSweep
from .base import Strategy
from .trend_pullback import TrendPullback, TrendPullbackSessions
from .vwap_bias import VwapBias


def all_strategies() -> list:
    """The four rulesets, in the order they were specified."""
    return [
        TrendPullback(
            description=(
                "EMA 50 direction, RSI 14 pullback to 40 (60 for shorts) and turn, "
                "stop beyond the swing, target 1.2-1.5R."
            )
        ),
        AsianSweep(),
        VwapBias(),
        TrendPullbackSessions(),
    ]


def by_key(key: str) -> Strategy:
    for s in all_strategies():
        if s.key == key:
            return s
    raise KeyError(f"unknown strategy {key!r}")


__all__ = [
    "Strategy",
    "TrendPullback",
    "TrendPullbackSessions",
    "AsianSweep",
    "VwapBias",
    "all_strategies",
    "by_key",
]
