#!/usr/bin/env python3
"""Download the sample data the studies run on, so a workflow can do it too.

    python3 research/fetch_data.py --out-dir data

Writes gc_f_5m_60d.csv, gc_f_1m_7d.csv and, when it is reachable, this week's
high-impact calendar. Yahoo keeps 5-minute bars for 60 days and 1-minute bars for
7 days; that is the whole of the free history, and the README says so.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from goldbacktest import fetch


def save(df, path):
    out = df.reset_index().rename(columns={"time": "timestamp"})
    out.to_csv(path, index=False)
    print("wrote %s (%d rows)" % (path, len(out)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--symbol", default="GC=F")
    args = ap.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)

    save(fetch.fetch_yahoo_frame(args.symbol, "60d", "5m"),
         os.path.join(args.out_dir, "gc_f_5m_60d.csv"))
    try:
        save(fetch.fetch_yahoo_frame(args.symbol, "7d", "1m"),
             os.path.join(args.out_dir, "gc_f_1m_7d.csv"))
    except Exception as exc:
        print("M1 unavailable: %s" % exc)

    url = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "xauusd-signals/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            events = json.loads(resp.read().decode("utf-8"))
        with open(os.path.join(args.out_dir, "ff_calendar.json"), "w", encoding="utf-8") as fh:
            json.dump(events, fh)
        print("wrote calendar (%d events, current week only)" % len(events))
    except Exception as exc:
        print("calendar unavailable: %s" % exc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
