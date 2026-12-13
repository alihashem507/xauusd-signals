#!/usr/bin/env python3
"""Turn M5 CSVs into the labelled dataset the model trains on.

    python3 research/ml/build_dataset.py --csv data/xauusd_m5_*.csv --out data/ml_data.csv

Labels come from the same engine and the same costs as every other study, so a
row's outcome is the outcome the live rules would have had.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..")))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "..")))

from ml import dataset  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", default=["data/xauusd_m5_*.csv"])
    ap.add_argument("--m1", default=None)
    ap.add_argument("--out", default="data/ml_data.csv")
    ap.add_argument("--balance", type=float, default=1000.0)
    ap.add_argument("--risk-pct", type=float, default=0.5)
    ap.add_argument("--spread", type=float, default=0.25)
    ap.add_argument("--commission", type=float, default=7.0)
    ap.add_argument("--max-candidates", type=int, default=60000)
    args = ap.parse_args(argv)

    paths = []
    for pattern in args.csv:
        paths.extend(sorted(glob.glob(pattern)))
    if not paths:
        print("no CSVs matched: %s" % args.csv)
        return 2

    df = dataset.load_frames(paths)
    print("bars %d from %s to %s" % (len(df), df.index[0], df.index[-1]))
    data = dataset.build(df, None, dataset.default_cfg(args.balance, args.risk_pct),
                         dataset.default_cost(args.spread, args.commission),
                         max_candidates=args.max_candidates)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    data.to_csv(args.out, index=False)
    print("rows %d, tradeable %d -> %s" % (len(data), int(data["tradable"].sum()), args.out))
    print(data.groupby("strategy").agg(n=("win", "size"), wins=("win", "sum"),
                                       avg_r=("r", "mean")).round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
