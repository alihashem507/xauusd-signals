#!/usr/bin/env python3
"""Shadow mode: score today's candidates with the model, send nothing, log it.

The alert path stays on the confluence score. This job writes what the model
would have taken so the two can be compared on live data before either is
trusted with a message.

    python3 research/ml/shadow.py --csv data/xauusd_m5_recent.csv --model models/setup_model.joblib
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import datetime as dt

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..")))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "..")))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ml import dataset  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", default=["data/*.csv"])
    ap.add_argument("--model", default="models/setup_model.joblib")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--out", default="shadow")
    ap.add_argument("--balance", type=float, default=1000.0)
    ap.add_argument("--risk-pct", type=float, default=0.5)
    args = ap.parse_args(argv)

    if not os.path.exists(args.model):
        print("no model at %s: run the model workflow first, shadow mode stays quiet"
              % args.model)
        return 0
    bundle = joblib.load(args.model)
    model, columns = bundle["model"], bundle["columns"]

    paths = []
    for pattern in args.csv:
        paths.extend(sorted(glob.glob(pattern)))
    if not paths:
        print("no bars to score")
        return 0
    df = dataset.load_frames(paths)
    data = dataset.build(df, None, dataset.default_cfg(args.balance, args.risk_pct),
                         dataset.default_cost(), max_candidates=5000)
    data = data[data["tradable"]]
    if data.empty:
        print("no tradeable candidates in this window")
        return 0

    X = pd.get_dummies(data["strategy"], prefix="rule")
    X = pd.concat([data[dataset.NUMERIC], X], axis=1).reindex(columns=columns, fill_value=0.0)
    proba = model.predict_proba(X.astype(float))[:, 1]

    os.makedirs(args.out, exist_ok=True)
    day = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    path = os.path.join(args.out, "picks-%s.jsonl" % day)
    rows = []
    for (_, row), p in zip(data.iterrows(), proba):
        rows.append({
            "logged_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "time": str(row["time"]), "strategy": row["strategy"],
            "side": "buy" if row["side"] > 0.5 else "sell",
            "score": row["score"], "model_proba": round(float(p), 4),
            "model_would_take": bool(p >= args.threshold),
            "score_would_take": bool(row["score"] >= 50),
            "sent": False,
        })
    with open(path, "a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    took = sum(1 for r in rows if r["model_would_take"])
    score_took = sum(1 for r in rows if r["score_would_take"])
    print("shadow: %d candidates, model would take %d, score would take %d -> %s"
          % (len(rows), took, score_took, path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
