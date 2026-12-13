#!/usr/bin/env python3
"""Measure each entry filter on its own, then together.

Same data, same rules, same costs, one variable at a time. The question is not
"does this filter feel safer" but "does it change expectancy in R, and does it
keep enough trades to mean anything".

    python3 research/compare_filters.py --data data/gc_f_5m_60d.csv --m1 data/gc_f_1m_7d.csv

Writes report_filters.md next to the console table.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

from app import filters as F
from app.features import Features
from app.indicators import Bar
from goldbacktest import data as datamod
from goldbacktest.costs import scenario_realistic
from goldbacktest.engine import SimConfig, simulate
from goldbacktest.metrics import MIN_TRADES_FOR_VERDICT, compute
from goldbacktest.strategies.shared import ORDER, SharedRule

VARIANTS = [
    ("baseline", {}, "current live settings, no entry filters"),
    ("spread_cap", {"spread_cap": True}, "skip bars whose spread is above its rolling median"),
    ("session_ln_ny", {"session": True}, "entries only 07:00-11:00 and 12:30-16:00 UTC"),
    ("vol_band", {"vol_band": True}, "skip when ATR is far from its 200-bar median"),
    ("one_per_day", {"one_per_day": True}, "at most one entry per UTC day"),
    ("stop_after_loss", {"stop_after_loss": True}, "no new entry after a loss that day"),
    ("news_block", {"news_block": True}, "no entry within 30 min of a high-impact USD release"),
    ("all_together", {"spread_cap": True, "session": True, "vol_band": True,
                      "one_per_day": True, "stop_after_loss": True,
                      "news_block": True}, "every filter on"),
]


def bars_from_frame(df):
    return [Bar(int(ts.timestamp()), o, h, l, c, 0.0) for ts, (o, h, l, c) in
            zip(df.index, df[["open", "high", "low", "close"]].to_numpy())]


def load_news(path: str, cfg: F.FilterConfig):
    """Release times from a saved Forex Factory calendar, or an empty list."""
    if not path or not os.path.exists(path):
        return [], "no calendar file"
    with open(path, encoding="utf-8") as fh:
        events = json.load(fh)
    times = F.calendar_times(events, cfg["news_currencies"], cfg["news_impact"])
    if not times:
        return [], "calendar had no matching releases"
    first = dt.datetime.utcfromtimestamp(min(times)).date()
    last = dt.datetime.utcfromtimestamp(max(times)).date()
    return times, "calendar covers %s to %s" % (first, last)


def run_variant(name, fcfg_raw, strategies, df, f, cfg, cost, news_times):
    """One variant across all four rules. Returns per-strategy and pooled metrics."""
    fcfg = F.FilterConfig(fcfg_raw)
    spread_series = df["spread_price"].to_numpy() if "spread_price" in df.columns else None
    cut = int(len(df) * 0.7)
    cut_time = df.index[cut]
    per_strategy = {}
    pooled = []
    for strat in strategies:
        sigs = strat.signals(df, strat.default_params)
        kept, drops = F.static_drop(f, sigs, fcfg, spread_series, news_times)
        if fcfg.enabled("stop_after_loss"):
            first = simulate(df, kept, strat.key, cost, cfg)
            kept2, drops2 = F.stop_after_loss(kept, first.trades,
                                              lambda i: df.index[i])
            kept, drops = kept2, drops + drops2
        res = simulate(df, kept, strat.key, cost, cfg)
        trades = res.trades
        per_strategy[strat.key] = {
            "full": compute(trades, cfg.balance),
            "is": compute([t for t in trades if t.entry_time < cut_time], cfg.balance),
            "oos": compute([t for t in trades if t.entry_time >= cut_time], cfg.balance),
            "dropped": len(drops),
            "drop_reasons": _reasons(drops),
            "trades": trades,
        }
        pooled.extend(trades)
    pooled.sort(key=lambda t: t.entry_time)
    days = max(1.0, (df.index[-1] - df.index[0]).total_seconds() / 86400.0)
    return {
        "name": name,
        "filter": fcfg.describe(),
        "per_strategy": per_strategy,
        "pooled": compute(pooled, cfg.balance),
        "trades_per_month": round(len(pooled) * 30.4 / days, 1),
        "pooled_trades": pooled,
    }


def _reasons(drops):
    out = {}
    for _, why in drops:
        key = why.split("(")[0].split(":")[0].strip()
        out[key] = out.get(key, 0) + 1
    return out


def fmt(m, digits=3):
    if not m.trades:
        return "0", "-", "-", "-", "-"
    pf = "n/a" if m.profit_factor is None else "%.2f" % m.profit_factor
    return (str(m.trades), "%.1f" % m.win_rate, "%+.*f" % (digits, m.avg_r), pf,
            "%.1f" % m.max_dd_r)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/gc_f_5m_60d.csv")
    ap.add_argument("--m1", default="data/gc_f_1m_7d.csv")
    ap.add_argument("--news", default="data/ff_calendar.json")
    ap.add_argument("--spread", type=float, default=0.25)
    ap.add_argument("--commission", type=float, default=7.0)
    ap.add_argument("--balance", type=float, default=1000.0)
    ap.add_argument("--risk-pct", type=float, default=0.5)
    ap.add_argument("--out", default="report_filters.md")
    args = ap.parse_args(argv)

    bs = datamod.load_csv(args.data, server_tz="UTC", point=0.01)
    df = bs.df
    m1_df = None
    if args.m1 and os.path.exists(args.m1):
        m1_df = datamod.load_csv(args.m1, server_tz="UTC", point=0.01).df
    strategies = [SharedRule(k, m1_df) for k in ORDER]
    f = Features(bars_from_frame(df))
    cfg = SimConfig(balance=args.balance, risk_pct=args.risk_pct, max_lots=5.0,
                    lot_step=0.01, contract_size=100.0, intrabar="pessimistic",
                    max_bars=576)
    cost = scenario_realistic(args.spread, 0.03, args.commission, 100.0)
    news_cfg = F.FilterConfig({})
    news_times, news_note = load_news(args.news, news_cfg)

    results = []
    for name, raw, why in VARIANTS:
        if name == "news_block" and not news_times:
            results.append({"name": name, "filter": "news_block",
                            "skipped": "no calendar covering the sample: " + news_note})
            continue
        results.append(run_variant(name, raw, strategies, df, f, cfg, cost, news_times))

    lines = ["# Entry filters, measured one at a time", "",
             "Data: %s (%s)." % (bs.source, bs.describe()),
             "Costs: spread %.2f, slippage 0.03/side, $%.2f per lot round turn. "
             "Risk %.1f%% of $%.0f, 0.01 lot step." % (
                 args.spread, args.commission, args.risk_pct, args.balance),
             "Rules: the live shared rules, no tuning. Walk-forward split at 70%% of the bars.",
             "News calendar: %s." % news_note, "",
             "| variant | filter | trades | /month | win % | avg R | PF | maxDD R | IS avg R (n) | OOS avg R (n) | dropped |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    print("\n%-16s %-9s %-9s %-7s %-6s %-8s %-10s %s" % (
        "variant", "trades", "/month", "win%", "avgR", "PF", "OOS avgR(n)", "note"))
    for r in results:
        if r.get("skipped"):
            lines.append("| %s | - | - | - | - | - | - | - | - | - | %s |" % (
                r["name"], r["skipped"]))
            print("%-16s skipped: %s" % (r["name"], r["skipped"]))
            continue
        m, ism, oosm = r["pooled"], r["pooled"], r["pooled"]
        t, w, a, pf, dd = fmt(m)
        iso = r["per_strategy"]
        is_trades = sum(v["is"].trades for v in iso.values())
        oos_trades = sum(v["oos"].trades for v in iso.values())
        is_r = _weighted(iso, "is")
        oos_r = _weighted(iso, "oos")
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s (%d) | %s (%d) | %d |" % (
            r["name"], r["filter"] or "none", m.trades, r["trades_per_month"], w, a, pf,
            dd, is_r, is_trades, oos_r, oos_trades, sum(v["dropped"] for v in iso.values())))
        print("%-16s %-9s %-9s %-7s %-6s %-8s %-10s %s" % (
            r["name"], m.trades, r["trades_per_month"], w, a, pf,
            "%s (%d)" % (oos_r, oos_trades), r["filter"]))

    lines += ["", _verdict(results)]
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\nwritten: %s" % args.out)
    print(_verdict(results))
    return 0


def _weighted(per_strategy, seg):
    n = sum(v[seg].trades for v in per_strategy.values())
    if not n:
        return "n/a"
    total = sum((v[seg].avg_r if v[seg].trades else 0.0) * v[seg].trades
                for v in per_strategy.values())
    return "%+.3f" % (total / n)


def _verdict(results):
    base = next((r for r in results if r["name"] == "baseline" and not r.get("skipped")), None)
    if not base:
        return "No baseline: nothing to compare against."
    b = base["pooled"].avg_r
    helped, shrank, hurt = [], [], []
    for r in results:
        if r["name"] == "baseline" or r.get("skipped"):
            continue
        m = r["pooled"]
        if not m.trades:
            shrank.append("%s removed every trade" % r["name"])
            continue
        delta = m.avg_r - b
        if delta > 0.02 and m.trades >= MIN_TRADES_FOR_VERDICT:
            helped.append("%s (%+.3fR vs baseline, %d trades)" % (r["name"], delta, m.trades))
        elif delta > 0.02:
            shrank.append("%s improved R but left only %d trades" % (r["name"], m.trades))
        elif delta < -0.02:
            hurt.append("%s (%+.3fR)" % (r["name"], delta))
        else:
            shrank.append("%s changed little (%+.3fR)" % (r["name"], delta))
    out = []
    out.append("Baseline expectancy: %+.3fR per trade on %d trades." % (b, base["pooled"].trades))
    out.append("Helped: " + ("; ".join(helped) if helped else "none survived the sample test."))
    out.append("Improved but too few trades: " + ("; ".join(shrank) if shrank else "none."))
    out.append("Hurt: " + ("; ".join(hurt) if hurt else "none."))
    return "\n".join(out)


if __name__ == "__main__":
    raise SystemExit(main())
