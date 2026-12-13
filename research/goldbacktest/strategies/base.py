"""Strategy base class and shared helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from ..engine import Signal


def minutes_of_day(index: pd.DatetimeIndex) -> np.ndarray:
    return (index.hour * 60 + index.minute).to_numpy()


def hhmm(spec: str) -> int:
    hh, mm = spec.split(":")
    return int(hh) * 60 + int(mm)


def within_windows(index: pd.DatetimeIndex, windows) -> np.ndarray:
    """Boolean mask for [start, end) minute-of-day windows, UTC."""
    tod = minutes_of_day(index)
    mask = np.zeros(len(index), dtype=bool)
    for start, end in windows:
        mask |= (tod >= hhmm(start)) & (tod < hhmm(end))
    return mask


@dataclass
class Strategy:
    key: str
    name: str
    description: str
    default_params: dict = field(default_factory=dict)
    grid: dict = field(default_factory=dict)
    warmup: int = 80

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add indicator columns. Must stay causal."""
        return df

    def signals(self, df: pd.DataFrame, params: dict) -> list:
        raise NotImplementedError

    # -- reporting helpers ------------------------------------------------- #
    def param_grid_size(self) -> int:
        size = 1
        for values in self.grid.values():
            size *= max(1, len(values))
        return size

    def iter_grid(self):
        """Yield parameter dicts, default first."""
        keys = list(self.grid.keys())
        if not keys:
            yield dict(self.default_params)
            return
        yield dict(self.default_params)
        seen = {tuple(sorted(self.default_params.items()))}
        import itertools

        for combo in itertools.product(*[self.grid[k] for k in keys]):
            cand = dict(self.default_params)
            cand.update(dict(zip(keys, combo)))
            sig = tuple(sorted(cand.items()))
            if sig in seen:
                continue
            seen.add(sig)
            yield cand

    @staticmethod
    def fmt_params(params: dict) -> str:
        return " ".join(f"{k}={v}" for k, v in sorted(params.items()))
