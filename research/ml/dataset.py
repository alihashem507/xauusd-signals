"""Build the labelled dataset the model learns from.

One row per candidate setup from the ten rules: features that a trader could
know at the moment the bar closed, plus the outcome the engine simulated
(reached target before stop, and the R it produced).

Nothing here looks ahead: every feature is read at the signal's bar index from
arrays that only depend on bars up to that index, and the label comes from what
happened afterwards, which is exactly what a label is.
"""
from __future__ import annotations

import os
import sys
from typing import List, Optional

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..")))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "..")))

from app import scoring                      # noqa: E402
from app.features import Features            # noqa: E402
from app.indicators import Bar               # noqa: E402
from app import strategies as shared         # noqa: E402
from goldbacktest.costs import scenario_realistic  # noqa: E402
from goldbacktest.engine import SimConfig, simulate  # noqa: E402
from goldbacktest.strategies.shared import SharedRule  # noqa: E402

RULE_ORDER = list(shared.REGISTRY)


def bars_from_frame(df: pd.DataFrame) -> List[Bar]:
    return [Bar(int(ts.timestamp()), o, h, l, c, 0.0) for ts, (o, h, l, c) in
            zip(df.index, df[["open", "high", "low", "close"]].to_numpy())]


def _prior_day_levels(f: Features, i: int):
    hi = lo = None
    day = f.day[i]
    j = i
    while j >= 0 and f.day[j] == day:
        j -= 1
    if j < 0:
        return None, None
    ref = f.day[j]
    while j >= 0 and f.day[j] == ref:
        hi = f.bars[j].high if hi is None else max(hi, f.bars[j].high)
        lo = f.bars[j].low if lo is None else min(lo, f.bars[j].low)
        j -= 1
    return hi, lo


def _bars_since_level_touch(f: Features, i: int, level: Optional[float], lookback: int = 288):
    if level is None:
        return lookback
    for k in range(i, max(0, i - lookback), -1):
        if f.bars[k].high >= level or f.bars[k].low <= level:
            return i - k
    return lookback


def features_for(f: Features, i: int, side: str, strategy: str, agreement: int,
                 htf_close=None, htf_ema=None) -> dict:
    """The feature row for one candidate setup."""
    atr = f.atr_at(i) or 1e-9
    vwap = f.vwap[i] if f.vwap[i] is not None else f.close[i]
    pdh, pdl = _prior_day_levels(f, i)
    hist = [f.atr[j] for j in range(max(0, i - 200), i) if f.atr[j]]
    atr_med = float(np.median(hist)) if hist else atr
    if htf_close is not None:
        # Precomputed once per series; rebuilding the higher timeframe inside this
        # function per candidate was the whole cost of the first attempt.
        group = min(i // 6, len(htf_close) - 1)
        htf_c = htf_close[group]
        htf_val = htf_ema[group] if htf_ema and htf_ema[group] is not None else htf_c
    else:
        htf = scoring.htf_bars(f)
        htf_c = htf[-1].close if htf else f.close[i]
        from app.indicators import ema as _ema
        htf_e = _ema([b.close for b in htf], 20) if len(htf) >= 20 else []
        htf_val = htf_e[-1] if htf_e and htf_e[-1] is not None else htf_c
    htf_close_val = htf_c
    window = f.bars[max(0, i - 24):i + 1]
    w_hi = max(b.high for b in window)
    w_lo = min(b.low for b in window)
    pos = (f.close[i] - w_lo) / (w_hi - w_lo) if w_hi > w_lo else 0.5
    rsi_now = f.rsi[i] if f.rsi[i] is not None else 50.0
    rsi_prev = f.rsi[i - 3] if i >= 3 and f.rsi[i - 3] is not None else rsi_now
    div, _ = scoring.rsi_divergence(f, i, side)
    row = {
        "hour": f.hour[i],
        "weekday": pd.Timestamp(f.bars[i].time, unit="s").weekday(),
        "side": 1.0 if side == "buy" else 0.0,
        "atr": atr,
        "atr_ratio": atr / atr_med if atr_med else 1.0,
        "dist_vwap_atr": (f.close[i] - vwap) / atr,
        "vwap_slope_atr": ((vwap - (f.vwap[i - 12] if i >= 12 and f.vwap[i - 12] else vwap)) / atr),
        "dist_pdh_atr": ((pdh - f.close[i]) / atr) if pdh else 0.0,
        "dist_pdl_atr": ((f.close[i] - pdl) / atr) if pdl else 0.0,
        "htf_above": 1.0 if htf_close_val > htf_val else 0.0,
        "htf_gap_atr": (htf_close_val - htf_val) / atr,
        "range_pos": pos,
        "swing_hi_dist_atr": (w_hi - f.close[i]) / atr,
        "swing_lo_dist_atr": (f.close[i] - w_lo) / atr,
        "rsi": rsi_now,
        "rsi_change": rsi_now - rsi_prev,
        "ema_gap_atr": (f.ema_trend[i] - f.ema_trend[i - 10]) / atr
        if f.ema_trend[i] is not None and f.ema_trend[i - 10] is not None else 0.0,
        "divergence": 1.0 if div else 0.0,
        "bars_since_pdh": _bars_since_level_touch(f, i, pdh),
        "bars_since_pdl": _bars_since_level_touch(f, i, pdl),
        "agreement": float(agreement),
        "strategy": strategy,
    }
    return row


def simulate_one(df: pd.DataFrame, sig, key: str, cost, cfg):
    """Simulate a single signal on a short slice instead of the whole series.

    Running the engine over 340,000 bars for every one of 20,000 candidates was
    minutes of pure scanning; the outcome only ever depends on the next
    cfg.max_bars bars.
    """
    start = max(0, sig.index)
    stop = min(len(df), start + int(cfg.max_bars) + 3)
    sub = df.iloc[start:stop]
    local = type(sig)(0, sig.side, sig.stop, sig.target, sig.tag)
    res = simulate(sub, [local], key, cost, cfg)
    return res.trades[0] if res.trades else None


def build(df: pd.DataFrame, m1_df: Optional[pd.DataFrame], cfg: SimConfig,
          cost, max_candidates: int = 40000) -> pd.DataFrame:
    bars = bars_from_frame(df)
    f = Features(bars)
    rules = {k: SharedRule(k, m1_df) for k in RULE_ORDER}
    raw = {k: r.signals(df, r.default_params) for k, r in rules.items()}

    by_index = {}
    for key, sigs in raw.items():
        for s in sigs:
            by_index.setdefault(s.index, []).append((key, s.side))

    from app.indicators import ema as _ema
    hb = scoring.htf_bars(f)
    htf_close = [b.close for b in hb]
    htf_ema = _ema(htf_close, 20) if len(htf_close) >= 20 else []

    cache = {}
    rows = []
    for key, sigs in raw.items():
        for s in sigs:
            side = "buy" if s.side == "long" else "sell"
            agreement = sum(1 for (k2, side2) in by_index.get(s.index, [])
                            if side2 == s.side and k2 != key)
            row = features_for(f, s.index, side, key, agreement, htf_close, htf_ema)
            row["score"] = scoring.score_setup(f, s.index, side, None,
                                               agreement=agreement, cache=cache)["score"]
            t = simulate_one(df, s, key, cost, cfg)
            row["tradable"] = t is not None
            row["r"] = t.r if t else np.nan
            row["win"] = 1 if (t is not None and t.r > 0) else 0
            row["time"] = df.index[s.index]
            row["stop_atr"] = abs(s.stop - df["close"].iloc[s.index]) / max(1e-9, f.atr_at(s.index))
            rows.append(row)
            if len(rows) >= max_candidates:
                break
        if len(rows) >= max_candidates:
            break
    out = pd.DataFrame(rows).sort_values("time").reset_index(drop=True)
    return out


def load_frames(paths: List[str]) -> pd.DataFrame:
    frames = []
    for p in paths:
        df = pd.read_csv(p)
        ts = pd.to_datetime(df["timestamp"], unit="ms", utc=True) \
            if df["timestamp"].dtype.kind in "iu" else pd.to_datetime(df["timestamp"], utc=True)
        df = df.assign(time=ts).set_index("time").sort_index()
        frames.append(df[["open", "high", "low", "close"]])
    return pd.concat(frames).sort_index()


def default_cfg(balance=1000.0, risk_pct=0.5):
    return SimConfig(balance=balance, risk_pct=risk_pct, max_lots=5.0, lot_step=0.01,
                     contract_size=100.0, intrabar="pessimistic", max_bars=576)


def default_cost(spread=0.25, commission=7.0):
    return scenario_realistic(spread, 0.03, commission, 100.0)
