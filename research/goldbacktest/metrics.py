"""Performance statistics.

Reported in R (risk multiples) as well as dollars, because R is what a strategy
actually controls and dollars depend on account size and position sizing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

# A sample smaller than this cannot support a profit factor worth quoting.
MIN_TRADES_FOR_VERDICT = 30


@dataclass
class Metrics:
    trades: int = 0
    wins: int = 0
    losses: int = 0
    win_rate: float = float("nan")
    gross_profit: float = 0.0
    gross_loss: float = 0.0
    profit_factor: Optional[float] = None
    avg_r: float = float("nan")
    expectancy_usd: float = float("nan")
    net_usd: float = 0.0
    net_r: float = 0.0
    avg_win_r: float = float("nan")
    avg_loss_r: float = float("nan")
    max_dd_usd: float = 0.0
    max_dd_pct: float = 0.0
    max_dd_r: float = 0.0
    longest_loss_streak: int = 0
    avg_bars_held: float = float("nan")
    exit_reasons: dict = field(default_factory=dict)
    start_balance: float = 0.0
    end_balance: float = 0.0
    sample_ok: bool = False
    note: str = ""

    @property
    def reliable(self) -> bool:
        return self.trades >= MIN_TRADES_FOR_VERDICT


def compute(trades: Sequence, start_balance: float = 1000.0) -> Metrics:
    m = Metrics(start_balance=start_balance, end_balance=start_balance)
    if not trades:
        m.note = "no trades"
        return m

    pnl = np.array([t.pnl_usd for t in trades], dtype="float64")
    r = np.array([t.r for t in trades], dtype="float64")
    bars = np.array([t.bars_held for t in trades], dtype="float64")

    m.trades = int(len(pnl))
    m.wins = int((pnl > 0).sum())
    m.losses = int((pnl < 0).sum())
    m.win_rate = 100.0 * m.wins / m.trades if m.trades else float("nan")
    m.gross_profit = float(pnl[pnl > 0].sum())
    m.gross_loss = float(-pnl[pnl < 0].sum())
    if m.gross_loss > 0:
        m.profit_factor = m.gross_profit / m.gross_loss
    elif m.gross_profit > 0:
        m.profit_factor = None  # no losing trades: PF is undefined, not infinite
        m.note = "no losing trades in sample; profit factor undefined"
    m.avg_r = float(r.mean())
    m.net_r = float(r.sum())
    m.expectancy_usd = float(pnl.mean())
    m.net_usd = float(pnl.sum())
    m.end_balance = start_balance + m.net_usd

    wins_r = r[r > 0]
    losses_r = r[r <= 0]
    if len(wins_r):
        m.avg_win_r = float(wins_r.mean())
    if len(losses_r):
        m.avg_loss_r = float(losses_r.mean())
    m.avg_bars_held = float(bars.mean())

    # Equity drawdown (compounding as the account actually moves).
    curve = np.concatenate([[start_balance], start_balance + np.cumsum(pnl)])
    peak = np.maximum.accumulate(curve)
    dd = peak - curve
    m.max_dd_usd = float(dd.max())
    denom = peak[dd.argmax()] if len(peak) else start_balance
    m.max_dd_pct = float(100.0 * m.max_dd_usd / denom) if denom else 0.0

    # Drawdown in R, which is comparable across account sizes.
    rcurve = np.concatenate([[0.0], np.cumsum(r)])
    rpeak = np.maximum.accumulate(rcurve)
    m.max_dd_r = float((rpeak - rcurve).max())

    streak = 0
    best = 0
    for v in pnl:
        if v < 0:
            streak += 1
            best = max(best, streak)
        else:
            streak = 0
    m.longest_loss_streak = int(best)

    reasons: dict = {}
    for t in trades:
        reasons[t.exit_reason] = reasons.get(t.exit_reason, 0) + 1
    m.exit_reasons = reasons

    m.sample_ok = m.reliable
    return m
