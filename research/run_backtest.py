#!/usr/bin/env python3
"""XAUUSD scalping backtest runner.

Research only. Reads bar data from a file, measures four rule sets, writes a
report. It never connects to a broker, never asks for a password, and never
places an order.

    python3 run_backtest.py                          # synthetic sample, so you can see it work
    python3 run_backtest.py --data XAUUSD_M5.csv     # your MT5 export
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from goldbacktest import data as datamod
from goldbacktest.costs import scenario_none, scenario_realistic, scenario_spread
from goldbacktest.engine import SimConfig
from goldbacktest.indicators import atr, ema, session_id, session_vwap
from goldbacktest.metrics import MIN_TRADES_FOR_VERDICT, compute
from goldbacktest.report import (
    ReportContext,
    render_markdown,
    render_text,
    to_json,
)
from goldbacktest import fetch
from goldbacktest.strategies import all_strategies
from goldbacktest.strategies.shared import shared_strategies
from goldbacktest.walkforward import segment_trades, tune_on, walk_forward


# --------------------------------------------------------------------------- #

def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Backtest four XAUUSD scalping rule sets. Research only.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    src = p.add_argument_group("data")
    src.add_argument("--data", help="OHLC CSV (MT5 export or plain timestamp,o,h,l,c,v)")
    src.add_argument("--source", default="auto",
                     choices=["auto", "yahoo", "twelvedata", "csv", "synthetic"],
                     help="free data source; auto tries yahoo, then twelvedata, then a local CSV")
    src.add_argument("--symbol", default="GC=F", help="yahoo symbol (GC=F is COMEX gold futures)")
    src.add_argument("--range", dest="rng", default="60d",
                     help="yahoo lookback: 5d, 30d, 60d (60d is the maximum for 5m bars)")
    src.add_argument("--m1", default="auto",
                     help="M1 bars for the strategy-3 trigger: 'auto' fetches 7 days from "
                          "Yahoo, 'none' skips it, or give a CSV path")
    src.add_argument("--synthetic", action="store_true", help="force the synthetic sample")
    src.add_argument("--days", type=int, default=60,
                     help="synthetic length in trading days (only used with --synthetic)")
    src.add_argument("--seed", type=int, default=7, help="synthetic random seed")
    src.add_argument("--server-tz", default="+2",
                     help="MT5 server clock offset: '+2', '-5', 'UTC', or 'Europe/Athens'")
    src.add_argument("--point", type=float, default=0.01, help="symbol point size")
    src.add_argument("--write-sample", default=None,
                     help="write a small MT5-format sample CSV to this path and exit")

    cost = p.add_argument_group("costs")
    cost.add_argument("--spread", type=float, default=0.25, help="full spread in price units")
    cost.add_argument("--spread-from-file", action="store_true",
                      help="use the SPREAD column of the MT5 export, per bar")
    cost.add_argument("--slippage", type=float, default=0.03, help="adverse price move per side")
    cost.add_argument("--commission-per-lot", type=float, default=7.0,
                      help="USD per round turn per 1.0 lot")
    cost.add_argument("--contract-size", type=float, default=100.0, help="ounces per lot")

    sim = p.add_argument_group("sizing and fills")
    sim.add_argument("--balance", type=float, default=1000.0)
    sim.add_argument("--risk-pct", type=float, default=0.5, help="percent of equity risked per trade")
    sim.add_argument("--max-lots", type=float, default=5.0)
    sim.add_argument("--lot-step", type=float, default=0.0,
                     help="round position size to this step (0.01 mimics a real account)")
    sim.add_argument("--intrabar", choices=["pessimistic", "optimistic"], default="pessimistic",
                     help="when a bar holds both stop and target")
    sim.add_argument("--max-bars", type=int, default=None,
                     help="force-close after this many bars (default: one trading day)")

    wf = p.add_argument_group("walk-forward")
    wf.add_argument("--is-frac", type=float, default=0.7, help="in-sample fraction of the sample")
    wf.add_argument("--folds", type=int, default=4, help="anchored walk-forward folds (0 to skip)")
    wf.add_argument("--min-trades", type=int, default=MIN_TRADES_FOR_VERDICT,
                    help="minimum trades before a statistic is treated as meaningful")
    wf.add_argument("--no-tune", action="store_true", help="skip parameter search entirely")
    wf.add_argument("--rules", choices=["shared", "native"], default="shared",
                    help="shared = the exact rules the live alert runs (no tuning); "
                         "native = this engine's own copies with parameter search")

    out = p.add_argument_group("output")
    out.add_argument("--out", default=None, help="directory for report.md, report.json, trades CSV")
    out.add_argument("--json", action="store_true", help="print JSON instead of the text report")
    out.add_argument("--quiet", action="store_true", help="write files, print nothing")
    return p.parse_args(argv)


# --------------------------------------------------------------------------- #

def auto_max_bars(df: pd.DataFrame) -> int:
    """One trading day of bars, whatever the bar size is."""
    step = pd.Series(df.index).diff().median()
    if pd.isna(step) or step.total_seconds() <= 0:
        return 288
    return max(10, int(round(86400 / step.total_seconds())))


def build_m1_execution_frame(m1: pd.DataFrame, m5: pd.DataFrame, ema_len: int = 20) -> pd.DataFrame:
    """M1 bars with M5-derived bias columns, available only after each M5 bar closes."""
    sess = session_id(m5.index, 0)
    bias = pd.DataFrame(
        {
            "bias_vwap": session_vwap(m5, sess),
            "bias_ema": ema(m5["close"], ema_len),
            "bias_atr": atr(m5["high"], m5["low"], m5["close"], 14),
        },
        index=m5.index,
    )
    step = pd.Series(m5.index).diff().median()
    bias.index = bias.index + step  # timestamp becomes "the moment it is knowable"
    union = bias.index.union(m1.index)
    merged = bias.reindex(union).ffill().reindex(m1.index)

    out = m1.copy()
    for col in merged.columns:
        out[col] = merged[col].to_numpy()
    return out


def build_costs(args):
    models = [scenario_none()]
    models.append(
        scenario_spread(args.spread, args.contract_size, use_file_spread=args.spread_from_file)
    )
    models.append(
        scenario_realistic(
            args.spread,
            args.slippage,
            args.commission_per_lot,
            args.contract_size,
            use_file_spread=args.spread_from_file,
        )
    )
    return models


def main(argv=None) -> int:
    args = parse_args(argv)

    # -- write a sample file and stop ------------------------------------- #
    if args.write_sample:
        barset = datamod.make_synthetic(days=min(args.days, 5), seed=args.seed, point=args.point)
        datamod.write_mt5_sample(args.write_sample, barset)
        print(f"wrote a small MT5-format sample to {args.write_sample}")
        return 0

    # -- data -------------------------------------------------------------- #
    try:
        if args.synthetic:
            barset = datamod.make_synthetic(days=args.days, seed=args.seed, point=args.point)
        elif args.data and os.path.exists(args.data):
            barset = datamod.load_csv(args.data, server_tz=args.server_tz, point=args.point)
        elif args.source == "csv":
            raise datamod.DataError("no CSV at %s: upload one to that path first"
                                    % args.data)
        else:
            barset = fetch.get_bars(args.source, symbol=args.symbol, rng=args.rng,
                                    csv_path=args.data or "data/xauusd_m5.csv")
    except Exception as exc:
        print(f"DATA PROBLEM: {exc}", file=sys.stderr)
        print("Nothing was invented to fill the gap. Try again later or upload a CSV.",
              file=sys.stderr)
        return 2

    df = barset.df
    m1_df = None
    m1_raw = None
    m1_desc = ""
    if args.m1 and args.m1.lower() != "none":
        try:
            if args.m1.lower() == "auto":
                m1_raw = fetch.fetch_yahoo_frame(args.symbol, "7d", "1m")
                m1_source = f"yahoo {args.symbol} 1m, last 7 days"
            else:
                m1_set = datamod.load_csv(args.m1, server_tz=args.server_tz, point=args.point)
                m1_raw = m1_set.df
                m1_source = m1_set.source
            m1_df = build_m1_execution_frame(m1_raw, df)
            m1_desc = f"{m1_source} ({len(m1_raw):,} bars, bias from the M5 frame)"
        except Exception as exc:
            print(f"M1 DATA PROBLEM (strategy 3 will report no trades): {exc}", file=sys.stderr)
            m1_raw = None
            m1_df = None

    rules = shared_strategies(m1_raw) if args.rules == "shared" else all_strategies()

    n = len(df)
    cut = max(1, min(n - 1, int(n * args.is_frac)))
    split_desc = (
        f"in-sample = first {args.is_frac:.0%} of the bars "
        f"({df.index[0]:%Y-%m-%d} to {df.index[cut - 1]:%Y-%m-%d}), "
        f"out-of-sample = the rest ({df.index[cut]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d})"
    )
    folds_desc = (
        f"{args.folds} anchored folds, parameters re-chosen inside each training window"
        if args.folds > 0
        else "walk-forward skipped (--folds 0)"
    )

    costs = build_costs(args)
    realistic = costs[-1]
    # Shared rules have no time exit in the live job, so a trade runs until its
    # stop or target (or the end of the data) rather than being force-closed.
    # The live job has no time exit, but a simulation needs one so a fold cannot
    # leak trades past its own boundary. Two trading days is long for a scalp and
    # keeps the walk-forward windows honest.
    default_max_bars = 576 if args.rules == "shared" else auto_max_bars(df)
    max_bars = args.max_bars or default_max_bars

    strategy_reports = []
    trade_dumps = {}

    for strat in rules:
        use_df = m1_df if (strat.key == "vwap_bias" and m1_df is not None) else df
        prepared = strat.prepare(use_df)
        cfg = SimConfig(
            balance=args.balance,
            risk_pct=args.risk_pct,
            max_lots=args.max_lots,
            lot_step=args.lot_step,
            contract_size=args.contract_size,
            intrabar=args.intrabar,
            max_bars=max_bars if use_df is df else auto_max_bars(use_df),
            flat_at_utc=getattr(strat, "flat_after", None),
        )

        # Full sample, default parameters, every cost scenario.
        full = {}
        for model in costs:
            trades = segment_trades(prepared, strat, strat.default_params, model, cfg, 0, len(prepared))
            full[model.name] = compute(trades, cfg.balance)
            if model is realistic:
                trade_dumps[strat.key] = trades

        # Default parameters on each half.
        is_tr = segment_trades(prepared, strat, strat.default_params, realistic, cfg, 0, cut)
        oos_tr = segment_trades(prepared, strat, strat.default_params, realistic, cfg, cut, len(prepared))
        default_m = {"is": compute(is_tr, cfg.balance), "oos": compute(oos_tr, cfg.balance)}

        # Tuned on the in-sample half only. Shared rules carry no grid: they are
        # the settings the live scan runs, so searching them here would test a
        # different rule than the one that alerts.
        if args.no_tune or not strat.grid:
            tuned_params = dict(strat.default_params)
            tuned_is = default_m["is"]
            used_default = True
            reason = ("no parameter search: these are the live settings"
                      if not strat.grid else "tuning disabled with --no-tune")
        else:
            tune = tune_on(prepared, strat, realistic, cfg, 0, cut, args.min_trades)
            tuned_params = tune.params
            tuned_is = tune.metrics
            used_default, reason = tune.used_default, tune.reason
        tuned_oos_tr = segment_trades(prepared, strat, tuned_params, realistic, cfg, cut, len(prepared))
        tuned_oos = compute(tuned_oos_tr, cfg.balance)

        if args.folds > 0:
            wf_m, wf_folds = walk_forward(prepared, strat, realistic, cfg, args.folds, args.min_trades)
        else:
            wf_m, wf_folds = compute([], cfg.balance), []

        strategy_reports.append(
            {
                "key": strat.key,
                "name": strat.name,
                "description": strat.description,
                "full": full,
                "default": default_m,
                "tuned": {
                    "params": tuned_params,
                    "grid_keys": list(strat.grid.keys()),
                    "is": tuned_is,
                    "oos": tuned_oos,
                    "used_default": used_default,
                    "reason": reason,
                },
                "wf": {"metrics": wf_m, "folds": wf_folds},
            }
        )

    caveats = [
        "Bars are OHLC only. When one bar contains both the stop and the target the engine "
        "assumes the stop was hit first, which is the pessimistic reading, but a lower "
        "timeframe would still be needed to know.",
        "Every signal fills at the next bar's open at a fixed cost. Real fills at news, "
        "rollover and thin liquidity are worse than this model.",
        "Spread is a constant (or the per-bar figure from your export), so news spikes and "
        "broker widening are not represented unless the export already contains them.",
        "No swap, no overnight financing and no margin calls are modelled.",
        "Tuning picks the best in-sample parameter set out of a small grid. That is still a "
        "selection over candidates, so the in-sample number is optimistic by construction.",
        "These are statistics from one broker's prices. A different feed, spread or fill "
        "quality changes them.",
    ]
    if m1_df is None and args.rules != "shared":
        caveats.insert(
            0,
            "Strategy 3 asks for an M1 trigger. No M1 file was supplied, so its trigger ran "
            "on M5 instead: an approximation of the rule, not the rule.",
        )
    if barset.synthetic:
        caveats.insert(
            0,
            "THE DATA IS SYNTHETIC. Nothing here describes gold. Supply --data to get a "
            "result about gold.",
        )
    if args.rules == "shared":
        caveats.append(
            "These are the live alert rules, run with the settings that send the messages, "
            "so nothing here is tuned. A trade that touches neither stop nor target is "
            "force-closed after %d bars at the market in this simulation; the live alert "
            "sends no such exit, so read those as 'still open', not as wins or losses."
            % default_max_bars
        )
        if m1_raw is None:
            caveats.insert(0, "Strategy 3 needs M1 bars for its trigger. None were supplied, "
                              "so it reported no trades. In the live job it also stays quiet "
                              "without M1 data.")
    if not args.data and not args.synthetic and str(barset.source).startswith("yahoo"):
        caveats.insert(0, "THE PRICES ARE COMEX GOLD FUTURES (GC=F), NOT SPOT XAUUSD: levels "
                          "run a few dollars from his broker's quote, futures hours differ, "
                          "and the spread is a constant. This answers 'does the edge roughly "
                          "survive costs', not 'what will my account do'.")
    if args.lot_step == 0:
        caveats.append(
            "Position size was allowed to be fractional. A real account rounds to 0.01 lots, "
            "which on a small balance makes results lumpier; use --lot-step 0.01 to see that."
        )

    ctx = ReportContext(
        source=barset.source,
        data_desc=barset.describe(),
        synthetic=barset.synthetic,
        server_tz_note=barset.server_tz_note,
        point=barset.point,
        data_notes=list(barset.notes),
        cost_models=costs,
        sim_cfg=SimConfig(balance=args.balance, risk_pct=args.risk_pct,
                          max_lots=args.max_lots, lot_step=args.lot_step,
                          contract_size=args.contract_size, intrabar=args.intrabar,
                          max_bars=max_bars),
        intrabar=args.intrabar,
        split_desc=split_desc,
        folds_desc=folds_desc,
        min_trades=args.min_trades,
        strategy_reports=strategy_reports,
        caveats=caveats,
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M"),
        m1_used=m1_df is not None,
        m1_desc=m1_desc,
        max_bars=max_bars,
    )

    text = render_text(ctx)

    # -- output ------------------------------------------------------------ #
    out_dir = args.out
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as fh:
            fh.write(render_markdown(ctx))
        with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as fh:
            json.dump(to_json(ctx), fh, indent=2)
        for key, trades in trade_dumps.items():
            if not trades:
                continue
            rows = [
                {
                    "side": t.side,
                    "entry_time": t.entry_time.isoformat(),
                    "exit_time": t.exit_time.isoformat(),
                    "entry_price": round(t.entry_price, 2),
                    "exit_price": round(t.exit_price, 2),
                    "stop": round(t.stop, 2),
                    "target": round(t.target, 2),
                    "risk_price": round(t.risk_price, 2),
                    "lots": round(t.lots, 3),
                    "pnl_price": round(t.pnl_price, 3),
                    "r": round(t.r, 3),
                    "pnl_usd": round(t.pnl_usd, 2),
                    "exit_reason": t.exit_reason,
                    "bars_held": t.bars_held,
                    "mfe_r": round(t.mfe_r, 2),
                    "mae_r": round(t.mae_r, 2),
                }
                for t in trades
            ]
            pd.DataFrame(rows).to_csv(os.path.join(out_dir, f"trades_{key}.csv"), index=False)

    if args.json:
        print(json.dumps(to_json(ctx), indent=2))
    elif not args.quiet:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
