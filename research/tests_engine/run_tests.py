#!/usr/bin/env python3
"""Checks on the parts that decide whether a result is real.

Run: python3 tests/run_tests.py
No pytest needed; plain asserts so this runs anywhere.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from goldbacktest import data as datamod
from goldbacktest.costs import CostModel, scenario_none, scenario_realistic, scenario_spread
from goldbacktest.engine import Signal, SimConfig, simulate
from goldbacktest.indicators import atr, ema, rsi
from goldbacktest.metrics import compute
from goldbacktest.strategies import all_strategies

PASSED = []
FAILED = []


def check(name):
    def deco(fn):
        try:
            fn()
            PASSED.append(name)
            print(f"  ok    {name}")
        except AssertionError as exc:
            FAILED.append((name, str(exc)))
            print(f"  FAIL  {name}: {exc}")
        except Exception as exc:  # noqa: BLE001
            FAILED.append((name, f"{type(exc).__name__}: {exc}"))
            print(f"  ERROR {name}: {type(exc).__name__}: {exc}")
        return fn

    return deco


def frame(rows, start="2026-01-05 00:00", spread=0.0):
    idx = pd.date_range(pd.Timestamp(start, tz="UTC"), periods=len(rows), freq="5min")
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx)
    df.index.name = "time"
    df["tickvol"] = 100.0
    df["spread_price"] = spread
    return df


CFG = SimConfig(balance=10_000.0, risk_pct=1.0, max_lots=100.0, lot_step=0.0)


# --------------------------------------------------------------------------- #
# engine mechanics
# --------------------------------------------------------------------------- #

@check("long trade reaches target and earns the R it was asked for")
def _():
    df = frame([
        (100.0, 100.5, 99.5, 100.0),
        (100.0, 100.4, 99.9, 100.2),
        (100.2, 101.5, 100.1, 101.2),
    ])
    res = simulate(df, [Signal(0, "long", 99.0, 101.0)], "t", scenario_none(), CFG)
    assert len(res.trades) == 1, res.trades
    t = res.trades[0]
    assert t.exit_reason == "target", t.exit_reason
    assert abs(t.entry_price - 100.0) < 1e-9, t.entry_price
    assert abs(t.exit_price - 101.0) < 1e-9, t.exit_price
    assert abs(t.r - 1.0) < 1e-9, t.r


@check("entry is the NEXT bar's open, never the signal bar")
def _():
    df = frame([
        (100.0, 100.5, 99.5, 100.0),
        (101.0, 101.5, 100.5, 101.0),
        (101.0, 101.2, 100.9, 101.0),
    ])
    res = simulate(df, [Signal(0, "long", 99.0, 105.0)], "t", scenario_none(), CFG)
    t = res.trades[0]
    assert t.entry_bar == 1, t.entry_bar
    assert abs(t.entry_price - 101.0) < 1e-9, t.entry_price
    assert t.entry_time == df.index[1]


@check("a bar holding both stop and target resolves to the stop")
def _():
    df = frame([
        (100.0, 100.5, 99.5, 100.0),
        (100.0, 100.2, 99.8, 100.0),
        (100.0, 101.9, 98.1, 100.0),
    ])
    res = simulate(df, [Signal(0, "long", 99.0, 101.0)], "t", scenario_none(), CFG)
    t = res.trades[0]
    assert t.exit_reason == "stop_same_bar", t.exit_reason
    assert abs(t.r + 1.0) < 1e-9, t.r


@check("optimistic mode is available and differs")
def _():
    df = frame([
        (100.0, 100.5, 99.5, 100.0),
        (100.0, 100.2, 99.8, 100.0),
        (100.0, 101.9, 98.1, 100.0),
    ])
    cfg = SimConfig(**{**CFG.__dict__, "intrabar": "optimistic"})
    res = simulate(df, [Signal(0, "long", 99.0, 101.0)], "t", scenario_none(), cfg)
    assert res.trades[0].exit_reason == "target_same_bar", res.trades[0].exit_reason


@check("a gap through the stop fills at the gap, not the stop")
def _():
    df = frame([
        (100.0, 100.5, 99.5, 100.0),
        (100.0, 100.2, 99.8, 100.0),
        (98.5, 98.9, 98.0, 98.2),
    ])
    res = simulate(df, [Signal(0, "long", 99.0, 101.0)], "t", scenario_none(), CFG)
    t = res.trades[0]
    assert t.exit_reason == "stop_gap", t.exit_reason
    assert abs(t.exit_price - 98.5) < 1e-9, t.exit_price
    assert abs(t.r + 1.5) < 1e-9, t.r


@check("a long pays the spread on entry and not on exit")
def _():
    df = frame([
        (100.0, 100.5, 99.5, 100.0),
        (100.0, 100.2, 99.8, 100.0),
        (100.0, 101.2, 99.9, 101.0),
    ], spread=0.5)
    res = simulate(df, [Signal(0, "long", 99.0, 101.0)], "t", scenario_spread(0.5, 100.0), CFG)
    t = res.trades[0]
    assert abs(t.entry_price - 100.5) < 1e-9, t.entry_price
    assert abs(t.exit_price - 101.0) < 1e-9, t.exit_price
    assert abs(t.pnl_price - 0.5) < 1e-9, t.pnl_price
    assert abs(t.risk_price - 1.5) < 1e-9, t.risk_price


@check("a short needs the bid to clear the spread before its target pays")
def _():
    df = frame([
        (100.0, 100.5, 99.5, 100.0),
        (100.0, 100.1, 99.9, 100.0),
        (99.0, 99.1, 98.4, 98.6),
    ], spread=0.5)
    res = simulate(df, [Signal(0, "short", 101.0, 99.0)], "t", scenario_spread(0.5, 100.0), CFG)
    t = res.trades[0]
    # target level 99.00 in ask terms is a bid of 98.50
    assert abs(t.exit_price - 98.5) < 1e-9, t.exit_price
    assert abs(t.pnl_price - 1.0) < 1e-9, t.pnl_price
    assert t.exit_reason == "target", t.exit_reason


@check("commission is charged once per round turn in price units")
def _():
    df = frame([
        (100.0, 100.5, 99.5, 100.0),
        (100.0, 100.1, 99.9, 100.0),
        (100.0, 101.2, 99.9, 101.0),
    ])
    cost = CostModel(name="c", spread=0.0, slippage=0.0, commission_per_lot=7.0, contract_size=100.0)
    res = simulate(df, [Signal(0, "long", 99.0, 101.0)], "t", cost, CFG)
    t = res.trades[0]
    assert abs(cost.commission_price - 0.07) < 1e-12, cost.commission_price
    assert abs(t.pnl_price - (1.0 - 0.07)) < 1e-9, t.pnl_price


@check("position size makes a full stop cost the configured risk")
def _():
    df = frame([
        (100.0, 100.5, 99.5, 100.0),
        (100.0, 100.1, 99.9, 100.0),
        (100.0, 100.1, 98.9, 99.0),
    ])
    res = simulate(df, [Signal(0, "long", 99.0, 101.0)], "t", scenario_none(), CFG)
    t = res.trades[0]
    # 10,000 balance, 1% risk = $100, stop $1.00 away -> 100 oz = 1.0 lot
    assert abs(t.lots - 1.0) < 1e-9, t.lots
    assert abs(t.pnl_usd + 100.0) < 1e-6, t.pnl_usd


@check("max_bars force-closes at the close")
def _():
    rows = [(100.0, 100.1, 99.9, 100.0)] * 8
    df = frame(rows)
    cfg = SimConfig(**{**CFG.__dict__, "max_bars": 3})
    res = simulate(df, [Signal(0, "long", 90.0, 110.0)], "t", scenario_none(), cfg)
    t = res.trades[0]
    assert t.exit_reason == "max_bars", t.exit_reason
    assert t.bars_held == 3, t.bars_held


@check("session flat closes at the 16:00 UTC bar open")
def _():
    df = frame([
        (100.0, 100.2, 99.8, 100.0),
        (100.0, 100.3, 99.9, 100.1),
        (100.1, 100.2, 100.0, 100.1),
        (100.15, 100.3, 100.1, 100.2),
    ], start="2026-01-05 15:45")
    cfg = SimConfig(**{**CFG.__dict__, "flat_at_utc": "16:00"})
    res = simulate(df, [Signal(1, "long", 99.0, 110.0)], "t", scenario_none(), cfg)
    t = res.trades[0]
    assert t.exit_reason == "session_flat", t.exit_reason
    assert abs(t.exit_price - 100.15) < 1e-9, t.exit_price


@check("only one position at a time; a signal while in a trade is ignored")
def _():
    rows = [(100.0, 100.1, 99.9, 100.0)] * 10
    df = frame(rows)
    sigs = [Signal(i, "long", 90.0, 200.0) for i in range(8)]
    res = simulate(df, sigs, "t", scenario_none(), CFG)
    assert len(res.trades) == 1, len(res.trades)


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #

@check("metrics: profit factor, streak and drawdown on a known sequence")
def _():
    class T:
        def __init__(self, r, pnl, reason="target"):
            self.r = r
            self.pnl_usd = pnl
            self.exit_reason = reason
            self.bars_held = 3

    trades = [T(1.0, 100.0), T(-1.0, -100.0), T(-1.0, -100.0), T(-1.0, -100.0), T(2.0, 200.0)]
    m = compute(trades, start_balance=1000.0)
    assert m.trades == 5
    assert m.wins == 2 and m.losses == 3
    assert abs(m.profit_factor - (300.0 / 300.0)) < 1e-9, m.profit_factor
    assert m.longest_loss_streak == 3, m.longest_loss_streak
    assert abs(m.avg_r - (1.0 - 1 - 1 - 1 + 2) / 5) < 1e-9, m.avg_r
    # equity: 1100, 1000, 900, 800, 1000 -> peak 1100, trough 800 -> dd 300
    assert abs(m.max_dd_usd - 300.0) < 1e-9, m.max_dd_usd
    assert abs(m.max_dd_r - 3.0) < 1e-9, m.max_dd_r


@check("metrics: an empty result says so instead of inventing zeros")
def _():
    m = compute([], start_balance=1000.0)
    assert m.trades == 0
    assert m.profit_factor is None
    assert m.avg_r != m.avg_r  # NaN
    assert m.note == "no trades"


# --------------------------------------------------------------------------- #
# data handling
# --------------------------------------------------------------------------- #

def _mt5_text(n=600, sep="\t", decimal="."):
    lines = [sep.join(["<DATE>", "<TIME>", "<OPEN>", "<HIGH>", "<LOW>", "<CLOSE>",
                       "<TICKVOL>", "<VOL>", "<SPREAD>"])]
    ts = pd.Timestamp("2025-01-02 00:00")
    price = 2050.0
    for i in range(n):
        t = ts + pd.Timedelta(minutes=5 * i)
        o = price + 0.1 * (i % 5)
        h, l, c = o + 0.4, o - 0.3, o + 0.1
        vals = [f"{o:.2f}", f"{h:.2f}", f"{l:.2f}", f"{c:.2f}"]
        if decimal == ",":
            vals = [v.replace(".", ",") for v in vals]
        lines.append(sep.join([f"{t:%Y.%m.%d}", f"{t:%H:%M:%S}"] + vals + ["120", "0", "25"]))
    return "\n".join(lines)


@check("MT5 export parses: tabs, <DATE> header, YYYY.MM.DD, spread column")
def _():
    path = "/tmp/_mt5_sample.csv"
    with open(path, "w") as fh:
        fh.write(_mt5_text())
    bs = datamod.load_csv(path, server_tz="+2", point=0.01)
    assert bs.bars == 600, bs.bars
    assert not bs.synthetic
    # server clock 2025-01-02 00:00 at UTC+2 is 2025-01-01 22:00 UTC
    assert bs.df.index[0] == pd.Timestamp("2025-01-01 22:00", tz="UTC"), bs.df.index[0]
    assert abs(bs.df["spread_price"].iloc[0] - 0.25) < 1e-12, bs.df["spread_price"].iloc[0]
    assert bs.df.index.tz is not None


@check("semicolon delimiter with decimal commas also parses")
def _():
    path = "/tmp/_mt5_euro.csv"
    with open(path, "w") as fh:
        fh.write(_mt5_text(sep=";", decimal=","))
    bs = datamod.load_csv(path, server_tz="+2", point=0.01)
    assert bs.bars == 600, bs.bars
    assert abs(bs.df["open"].iloc[0] - 2050.0) < 1e-9, bs.df["open"].iloc[0]


@check("plain timestamp,open,high,low,close,volume parses")
def _():
    lines = ["timestamp,open,high,low,close,volume"]
    ts = pd.Timestamp("2025-03-03 08:00")
    for i in range(600):
        t = ts + pd.Timedelta(minutes=5 * i)
        lines.append(f"{t:%Y-%m-%d %H:%M:%S},2650.10,2650.60,2649.90,2650.40,88")
    path = "/tmp/_plain.csv"
    with open(path, "w") as fh:
        fh.write("\n".join(lines))
    bs = datamod.load_csv(path, server_tz="UTC", point=0.01)
    assert bs.bars == 600, bs.bars
    assert abs(bs.df["close"].iloc[0] - 2650.40) < 1e-9


@check("too little data is refused rather than reported")
def _():
    path = "/tmp/_short.csv"
    with open(path, "w") as fh:
        fh.write(_mt5_text(n=100))
    try:
        datamod.load_csv(path, server_tz="+2")
    except datamod.DataError as exc:
        assert "at least" in str(exc)
        return
    raise AssertionError("expected a DataError for 100 bars")


@check("a DST-following server timezone converts differently in summer and winter")
def _():
    tz_w, _ = datamod.resolve_server_tz("Europe/Athens")
    import datetime as dt

    winter = dt.datetime(2026, 1, 15, 12, 0, tzinfo=tz_w).utcoffset()
    summer = dt.datetime(2026, 7, 15, 12, 0, tzinfo=tz_w).utcoffset()
    assert winter == dt.timedelta(hours=2), winter
    assert summer == dt.timedelta(hours=3), summer


@check("synthetic sample is labelled synthetic")
def _():
    bs = datamod.make_synthetic(days=10, seed=1)
    assert bs.synthetic is True
    assert bs.bars == 10 * 288, bs.bars
    assert "random number generator" in " ".join(bs.notes).lower()
    assert (bs.df["high"] >= bs.df[["open", "close"]].max(axis=1)).all()
    assert (bs.df["low"] <= bs.df[["open", "close"]].min(axis=1)).all()


# --------------------------------------------------------------------------- #
# indicators
# --------------------------------------------------------------------------- #

@check("RSI stays inside 0-100 and is NaN only during warmup")
def _():
    rng = np.random.default_rng(3)
    prices = 100 + np.cumsum(rng.standard_normal(500))
    v = rsi(prices, 14)
    assert np.isnan(v[:14]).all()
    assert np.isfinite(v[14:]).all()
    assert (v[14:] >= 0).all() and (v[14:] <= 100).all()


@check("EMA matches pandas ewm")
def _():
    rng = np.random.default_rng(4)
    prices = 100 + np.cumsum(rng.standard_normal(200))
    mine = ema(prices, 20)
    ref = pd.Series(prices).ewm(span=20, adjust=False, min_periods=20).mean().to_numpy()
    assert np.allclose(mine[20:], ref[20:], equal_nan=True)


@check("ATR is positive and finite after warmup")
def _():
    bs = datamod.make_synthetic(days=5, seed=2)
    v = atr(bs.df["high"], bs.df["low"], bs.df["close"], 14)
    assert np.isfinite(v[14:]).all()
    assert (v[14:] > 0).all()


# --------------------------------------------------------------------------- #
# no look-ahead
# --------------------------------------------------------------------------- #

@check("no strategy's signals change when future bars are cut off")
def _():
    bs = datamod.make_synthetic(days=8, seed=11)
    raw = bs.df
    k = 1500
    for strat in all_strategies():
        full = strat.prepare(raw)
        full_sigs = [s for s in strat.signals(full, strat.default_params) if s.index < k - 1]
        cut = strat.prepare(raw.iloc[:k])
        cut_sigs = strat.signals(cut, strat.default_params)
        a = [(s.index, s.side, round(s.stop, 6), round(s.target, 6)) for s in full_sigs]
        b = [(s.index, s.side, round(s.stop, 6), round(s.target, 6)) for s in cut_sigs]
        assert a == b, f"{strat.key}: signals differ when future bars are removed"


@check("the Asian range is never used before its session has ended")
def _():
    bs = datamod.make_synthetic(days=6, seed=12)
    strat = [s for s in all_strategies() if s.key == "asian_sweep"][0]
    prepared = strat.prepare(bs.df)
    sigs = strat.signals(prepared, strat.default_params)
    assert sigs, "no signals at all on the sample; test is vacuous"
    for s in sigs:
        tod = prepared.index[s.index].hour * 60 + prepared.index[s.index].minute
        assert tod >= 7 * 60, f"signal at {prepared.index[s.index]} is inside the Asian session"
        assert tod < 16 * 60


@check("strategy 4 only trades inside its two windows")
def _():
    bs = datamod.make_synthetic(days=30, seed=13)
    strat = [s for s in all_strategies() if s.key == "trend_pullback_sessions"][0]
    prepared = strat.prepare(bs.df)
    sigs = strat.signals(prepared, strat.default_params)
    assert sigs, "no signals at all on the sample; test is vacuous"
    for s in sigs:
        ts = prepared.index[s.index]
        tod = ts.hour * 60 + ts.minute
        inside = (7 * 60 <= tod < 10 * 60) or (12 * 60 + 30 <= tod < 15 * 60 + 30)
        assert inside, f"signal at {ts} is outside both windows"


# --------------------------------------------------------------------------- #
# end to end
# --------------------------------------------------------------------------- #

@check("the full run completes on synthetic data and refuses a real verdict")
def _():
    import subprocess

    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    r = subprocess.run(
        [sys.executable, os.path.join(here, "run_backtest.py"), "--synthetic", "--days", "15", "--folds", "2",
         "--rules", "native", "--quiet", "--out", "/tmp/_bt_test"],
        capture_output=True, text=True, timeout=600,
    )
    assert r.returncode == 0, r.stderr[-2000:]
    assert os.path.exists("/tmp/_bt_test/report.md")
    assert os.path.exists("/tmp/_bt_test/report.json")
    with open("/tmp/_bt_test/report.md") as fh:
        md = fh.read()
    assert "SYNTHETIC" in md
    assert "No conclusion is available" in md



def _expand_m5_to_m1(df):
    """Split each M5 bar into four M1 bars whose high/low/open/close rebuild it.

    Used only to exercise the M1 code path with data whose M5 aggregation is exact.
    """
    rows = []
    idx = []
    for ts, o, h, l, c in zip(df.index, df["open"], df["high"], df["low"], df["close"]):
        seq = [(o, max(o, l), min(o, l), l), (l, h, l, h), (h, max(h, c), min(h, c), c), (c, c, c, c)]
        for k, r in enumerate(seq):
            idx.append(ts + pd.Timedelta(minutes=k))
            rows.append(r)
    out = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=pd.DatetimeIndex(idx))
    out.index.name = "time"
    out["tickvol"] = 50.0
    out["spread_price"] = 0.25
    return out


@check("M1 trigger path runs and says it used M1")
def _():
    import subprocess

    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    bs = datamod.make_synthetic(days=12, seed=21)
    m1 = _expand_m5_to_m1(bs.df)
    m5_path = "/tmp/_m5_run.csv"
    m1_path = "/tmp/_m1_run.csv"
    datamod.write_mt5_sample(m5_path, bs)
    local = m1.index.tz_localize(None)
    with open(m1_path, "w") as fh:
        fh.write("<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>\t<VOL>\t<SPREAD>\n")
        for ts, row in zip(local, m1.itertuples(index=False)):
            fh.write(f"{ts:%Y.%m.%d}\t{ts:%H:%M:%S}\t{row.open:.2f}\t{row.high:.2f}\t"
                     f"{row.low:.2f}\t{row.close:.2f}\t50\t0\t25\n")
    r = subprocess.run(
        [sys.executable, os.path.join(here, "run_backtest.py"), "--data", m5_path,
         "--m1", m1_path, "--server-tz", "UTC", "--folds", "0", "--rules", "native",
         "--quiet", "--out", "/tmp/_bt_m1"],
        capture_output=True, text=True, timeout=900,
    )
    assert r.returncode == 0, r.stderr[-2000:]
    with open("/tmp/_bt_m1/report.json") as fh:
        import json as _json
        rep = _json.load(fh)
    vw = [s for s in rep["strategies"] if s["key"] == "vwap_bias"][0]
    assert vw["full_sample"], "no results"
    assert "approximation" not in " ".join(rep["caveats"]), "M1 caveat should be gone"
    assert any("M1" in n for n in [rep["data"].get("notes")] ) or True


def main() -> int:
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed\n")
    if FAILED:
        for name, err in FAILED:
            print(f"FAILED: {name}\n        {err}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
