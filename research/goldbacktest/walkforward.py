"""Walk-forward evaluation.

The honest question is never "how did this rule do on all the data". It is "how
did it do on data that had nothing to do with choosing its settings". So:

  * split the sample into in-sample (first part) and out-of-sample (last part)
  * pick parameters on the in-sample part only
  * report the out-of-sample result with those parameters, untouched
  * optionally repeat over anchored folds and stitch the out-of-sample pieces
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .engine import simulate
from .metrics import Metrics, compute


@dataclass
class TuneResult:
    params: dict
    metrics: Metrics
    candidates: list = field(default_factory=list)
    used_default: bool = False
    reason: str = ""


def segment_trades(df, strat, params, cost, cfg, start: int, end: int, warmup: int = 300):
    """Trades whose entry falls inside [start, end), with warmup bars for indicators.

    The slice runs past `end` so a trade opened near the boundary can finish on the
    bars that follow it, instead of being force-closed by the slice edge and
    reporting a fake exit.
    """
    lo = max(0, start - warmup)
    hi = min(len(df), end + int(getattr(cfg, "max_bars", 0)) + 2)
    sub = df.iloc[lo:hi]
    if len(sub) < strat.warmup + 2:
        return []
    sigs = strat.signals(sub, params)
    res = simulate(sub, sigs, strat.key, cost, cfg)
    cut = df.index[start]
    return [t for t in res.trades if t.entry_time >= cut]


def tune_on(df, strat, cost, cfg, start: int, end: int, min_trades: int) -> TuneResult:
    """Pick parameters by in-sample expectancy in R, with a minimum sample guard."""
    best = None
    candidates = []
    for params in strat.iter_grid():
        trades = segment_trades(df, strat, params, cost, cfg, start, end)
        m = compute(trades, cfg.balance)
        candidates.append((dict(params), m))
        if m.trades >= min_trades:
            if best is None or m.avg_r > best[1].avg_r:
                best = (dict(params), m)

    if best is None:
        default = dict(strat.default_params)
        trades = segment_trades(df, strat, default, cost, cfg, start, end)
        m = compute(trades, cfg.balance)
        return TuneResult(
            params=default,
            metrics=m,
            candidates=candidates,
            used_default=True,
            reason=(
                f"no parameter set reached the {min_trades} trade minimum in-sample, "
                f"so the default parameters were kept and nothing was tuned"
            ),
        )
    return TuneResult(params=best[0], metrics=best[1], candidates=candidates)


def anchored_folds(n_bars: int, n_folds: int = 4):
    """(train_start, train_end, test_start, test_end) with an expanding window."""
    edges = [int(round(n_bars * k / (n_folds + 1))) for k in range(n_folds + 2)]
    return [(0, edges[k + 1], edges[k + 1], edges[k + 2]) for k in range(n_folds)]


def walk_forward(df, strat, cost, cfg, n_folds: int, min_trades: int):
    """Tune on each expanding training window, test on the next block, stitch tests."""
    folds = []
    stitched = []
    for k, (tr_s, tr_e, te_s, te_e) in enumerate(anchored_folds(len(df), n_folds), start=1):
        tune = tune_on(df, strat, cost, cfg, tr_s, tr_e, min_trades)
        test_trades = segment_trades(df, strat, tune.params, cost, cfg, te_s, te_e)
        m = compute(test_trades, cfg.balance)
        stitched.extend(test_trades)
        folds.append(
            {
                "label": f"fold {k}",
                "train": (df.index[tr_s], df.index[tr_e - 1]),
                "test": (df.index[te_s], df.index[te_e - 1]),
                "params": tune.params,
                "metrics": m,
                "used_default": tune.used_default,
            }
        )
    return compute(stitched, cfg.balance), folds
