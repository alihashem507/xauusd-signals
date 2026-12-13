"""The bar-by-bar simulation engine.

Design choices that decide whether the output can be trusted:

* A signal is generated on the CLOSE of a bar and filled at the OPEN of the next
  bar. No signal ever trades on the bar that produced it.
* When a bar's range contains both the stop and the target, the stop is assumed
  to have been hit first (pessimistic). M5 OHLC cannot tell us the true order and
  the flattering assumption is how scalping backtests turn into fiction.
* Gaps are filled at the gap price, which is worse than the stop for the trader.
* One position at a time, per strategy.
* Spread and slippage are paid where a real order pays them (see costs.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import pandas as pd


@dataclass
class Signal:
    """A trade idea created at the close of bar `index`."""

    index: int
    side: str  # "long" | "short"
    stop: float
    target: float
    tag: str = ""


@dataclass
class Trade:
    strategy: str
    side: str
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_bar: int
    exit_bar: int
    entry_price: float
    exit_price: float
    stop: float
    target: float
    risk_price: float
    size_oz: float
    lots: float
    pnl_price: float
    pnl_usd: float
    r: float
    exit_reason: str
    bars_held: int
    mfe_r: float
    mae_r: float
    equity_after: float


@dataclass
class SimConfig:
    balance: float = 1000.0
    risk_pct: float = 0.5
    max_lots: float = 5.0
    lot_step: float = 0.0
    contract_size: float = 100.0
    intrabar: str = "pessimistic"  # pessimistic | optimistic
    max_bars: int = 288
    flat_at_utc: Optional[str] = None


@dataclass
class SimResult:
    trades: list = field(default_factory=list)
    equity_curve: list = field(default_factory=list)  # (exit_bar, equity)
    skipped: int = 0
    skip_reasons: dict = field(default_factory=dict)


def _cutoff_minutes(spec: Optional[str]) -> Optional[int]:
    if not spec:
        return None
    try:
        hh, mm = spec.split(":")
        return int(hh) * 60 + int(mm)
    except (ValueError, AttributeError) as exc:
        raise ValueError(f"flat_at_utc must look like '16:00', got {spec!r}") from exc


def simulate(
    df: pd.DataFrame,
    signals: Sequence[Signal],
    strategy_name: str,
    cost,
    cfg: SimConfig,
) -> SimResult:
    n = len(df)
    res = SimResult()
    if n == 0:
        return res

    o = df["open"].to_numpy(dtype="float64")
    h = df["high"].to_numpy(dtype="float64")
    l = df["low"].to_numpy(dtype="float64")
    c = df["close"].to_numpy(dtype="float64")
    if "spread_price" in df.columns:
        bar_spread = df["spread_price"].to_numpy(dtype="float64")
    else:
        bar_spread = np.full(n, np.nan)
    tod = (df.index.hour * 60 + df.index.minute).to_numpy()

    cutoff = _cutoff_minutes(cfg.flat_at_utc)
    after_cutoff = (tod >= cutoff) if cutoff is not None else np.zeros(n, dtype=bool)

    sig_at: dict = {}
    for s in sorted(signals, key=lambda x: x.index):
        if 0 <= s.index < n - 1 and s.index not in sig_at:
            sig_at[s.index] = s

    equity = float(cfg.balance)
    res.equity_curve.append((-1, equity))
    comm = cost.commission_price
    slip = cost.slippage

    def skip(reason: str) -> None:
        res.skipped += 1
        res.skip_reasons[reason] = res.skip_reasons.get(reason, 0) + 1

    i = 0
    while i < n - 1:
        sig = sig_at.get(i)
        if sig is None:
            i += 1
            continue

        entry_bar = i + 1
        spread = cost.spread_at(bar_spread[entry_bar])

        if sig.side == "long":
            entry_px = o[entry_bar] + spread + slip
            stop_trig = float(sig.stop)
            target_trig = float(sig.target)
            risk_price = entry_px - stop_trig
        else:
            entry_px = o[entry_bar] - slip
            stop_trig = float(sig.stop) - spread
            target_trig = float(sig.target) - spread
            risk_price = stop_trig - entry_px

        if not np.isfinite(entry_px) or not np.isfinite(risk_price) or risk_price <= 0:
            skip("invalid_risk")
            i = entry_bar
            continue

        risk_usd = equity * cfg.risk_pct / 100.0
        lots = (risk_usd / risk_price) / cfg.contract_size
        lots = min(lots, cfg.max_lots)
        if cfg.lot_step and cfg.lot_step > 0:
            lots = np.floor(lots / cfg.lot_step) * cfg.lot_step
        size_oz = lots * cfg.contract_size
        if not np.isfinite(size_oz) or size_oz <= 0:
            skip("size_too_small")
            i = entry_bar
            continue

        mfe = 0.0
        mae = 0.0
        exit_bar = None
        exit_px = None
        reason = None

        for j in range(entry_bar, min(n, entry_bar + cfg.max_bars)):
            if sig.side == "long":
                mfe = max(mfe, (h[j] - entry_px) / risk_price)
                mae = min(mae, (l[j] - entry_px) / risk_price)
            else:
                mfe = max(mfe, (entry_px - l[j]) / risk_price)
                mae = min(mae, (entry_px - h[j]) / risk_price)

            if j > entry_bar:
                # Opening gap straight through a resting order.
                if sig.side == "long":
                    if o[j] <= stop_trig:
                        exit_bar, exit_px, reason = j, o[j], "stop_gap"
                        break
                    if o[j] >= target_trig:
                        exit_bar, exit_px, reason = j, o[j], "target_gap"
                        break
                else:
                    if o[j] >= stop_trig:
                        exit_bar, exit_px, reason = j, o[j], "stop_gap"
                        break
                    if o[j] <= target_trig:
                        exit_bar, exit_px, reason = j, o[j], "target_gap"
                        break

            if after_cutoff[j] and j > entry_bar:
                exit_bar, exit_px, reason = j, o[j], "session_flat"
                break

            if sig.side == "long":
                stop_hit = l[j] <= stop_trig
                tgt_hit = h[j] >= target_trig
            else:
                stop_hit = h[j] >= stop_trig
                tgt_hit = l[j] <= target_trig

            if stop_hit and tgt_hit:
                if cfg.intrabar == "optimistic":
                    exit_bar, exit_px = j, target_trig
                    reason = "target_same_bar"
                else:
                    exit_bar, exit_px = j, stop_trig
                    reason = "stop_same_bar"
                break
            if stop_hit:
                exit_bar, exit_px, reason = j, stop_trig, "stop"
                break
            if tgt_hit:
                exit_bar, exit_px, reason = j, target_trig, "target"
                break

            if j - entry_bar + 1 >= cfg.max_bars:
                exit_bar, exit_px, reason = j, c[j], "max_bars"
                break
            if j == n - 1:
                exit_bar, exit_px, reason = j, c[j], "end_of_data"
                break

        if exit_bar is None:  # ran off the end without a verdict
            exit_bar = min(n - 1, entry_bar + cfg.max_bars - 1)
            exit_px, reason = c[exit_bar], "end_of_data"

        if sig.side == "long":
            pnl_price = exit_px - entry_px - comm
        else:
            pnl_price = entry_px - (exit_px + spread) - comm

        pnl_usd = pnl_price * size_oz
        equity += pnl_usd

        res.trades.append(
            Trade(
                strategy=strategy_name,
                side=sig.side,
                entry_time=df.index[entry_bar],
                exit_time=df.index[exit_bar],
                entry_bar=entry_bar,
                exit_bar=exit_bar,
                entry_price=entry_px,
                exit_price=exit_px,
                stop=float(sig.stop),
                target=float(sig.target),
                risk_price=risk_price,
                size_oz=size_oz,
                lots=lots,
                pnl_price=pnl_price,
                pnl_usd=pnl_usd,
                r=pnl_price / risk_price,
                exit_reason=reason,
                bars_held=exit_bar - entry_bar + 1,
                mfe_r=mfe,
                mae_r=mae,
                equity_after=equity,
            )
        )
        res.equity_curve.append((exit_bar, equity))
        i = max(exit_bar, entry_bar)

    return res
