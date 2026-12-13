"""Free price history for the research half, fetched inside the workflow.

Order of attempts, so a rate-limited or empty response never kills the run:

  1. Yahoo Finance chart API, GC=F (COMEX gold futures), 5-minute bars, up to
     60 days back. No key, no account. This is the default because Ali has no
     laptop and nothing to install.
  2. Twelve Data, true spot XAU/USD, only if TWELVEDATA_API_KEY is set.
  3. A CSV he uploaded to data/ (any MT5-style or plain OHLC export).
  4. Synthetic bars. Labeled synthetic; the report refuses to draw conclusions.

What the default data is not: GC=F is the COMEX futures contract, not the spot
XAUUSD quote his broker shows. Levels run a few dollars apart, the session has
futures hours and rolls, and the spread is not his broker's. It answers "does
the edge roughly survive costs", not "what will my account do".
"""
from __future__ import annotations

import datetime as dt
import json
import os
import urllib.parse
import urllib.request

import pandas as pd

from .data import BarSet, DataError, make_synthetic, validate

UA = "Mozilla/5.0 (X11; Linux x86_64) xauusd-signals/1.0"
MIN_BARS = 300


def _get_json(url: str, timeout: int = 30):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _frame(rows) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["time", "open", "high", "low", "close", "tickvol", "spread"])
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df


def fetch_yahoo_frame(symbol: str = "GC=F", rng: str = "60d",
                      interval: str = "5m") -> pd.DataFrame:
    url = ("https://query1.finance.yahoo.com/v8/finance/chart/%s?interval=%s&range=%s"
           % (urllib.parse.quote(symbol), interval, rng))
    data = _get_json(url)
    chart = data.get("chart") or {}
    if chart.get("error"):
        raise DataError("yahoo: %s" % chart["error"])
    results = chart.get("result") or []
    if not results:
        raise DataError("yahoo returned no result for %s" % symbol)
    r = results[0]
    stamps = r.get("timestamp") or []
    q = (r.get("indicators", {}).get("quote") or [{}])[0]
    rows = []
    for i, ts in enumerate(stamps):
        try:
            o, h, l, c = q["open"][i], q["high"][i], q["low"][i], q["close"][i]
        except (KeyError, IndexError, TypeError):
            continue
        if None in (o, h, l, c):
            continue
        rows.append([dt.datetime.utcfromtimestamp(ts), o, h, l, c, 0.0, float("nan")])
    if not rows:
        raise DataError("yahoo returned no usable bars for %s" % symbol)
    df = _frame(rows)
    # The last bar is still forming; a signal must never be tested on it.
    span = 300 if interval == "5m" else 60
    if len(df) > 1 and (dt.datetime.utcnow() - df["time"].iloc[-1].to_pydatetime().replace(
            tzinfo=None)).total_seconds() < span:
        df = df.iloc[:-1]
    clean, notes = validate(df, point=0.01)
    clean = clean.set_index("time")
    clean["spread_price"] = float("nan")
    clean.attrs["notes"] = notes
    return clean


def fetch_yahoo(symbol: str = "GC=F", rng: str = "60d", interval: str = "5m") -> BarSet:
    clean = fetch_yahoo_frame(symbol, rng, interval)
    notes = list(clean.attrs.get("notes", []))
    notes.insert(0, "Source: Yahoo Finance %s %s bars (COMEX gold futures, not spot XAUUSD)."
                 % (symbol, interval))
    notes.append("Yahoo carries no per-bar spread for this symbol, so the spread is a "
                 "constant from the cost settings.")
    return BarSet(df=clean, source="yahoo:%s" % symbol, synthetic=False, server_tz="UTC",
                  server_tz_note="UTC (Yahoo timestamps converted to UTC)", point=0.01,
                  notes=notes)


def fetch_twelvedata(symbol: str = "XAU/USD", interval: str = "5min",
                     outputsize: int = 5000) -> BarSet:
    key = os.environ.get("TWELVEDATA_API_KEY", "")
    if not key:
        raise DataError("TWELVEDATA_API_KEY is not set")
    url = ("https://api.twelvedata.com/time_series?symbol=%s&interval=%s&outputsize=%d"
           "&timezone=UTC&apikey=%s" % (urllib.parse.quote(symbol), interval,
                                        min(outputsize, 5000), urllib.parse.quote(key)))
    data = _get_json(url)
    if data.get("status") == "error" or "values" not in data:
        raise DataError("twelvedata: %s" % data.get("message", "no values"))
    rows = []
    for v in data["values"]:
        rows.append([dt.datetime.strptime(v["datetime"], "%Y-%m-%d %H:%M:%S"),
                     float(v["open"]), float(v["high"]), float(v["low"]),
                     float(v["close"]), 0.0, float("nan")])
    df = _frame(rows)
    clean, notes = validate(df, point=0.01)
    clean = clean.set_index("time")
    clean["spread_price"] = float("nan")
    notes.insert(0, "Source: Twelve Data %s %s (spot)." % (symbol, interval))
    return BarSet(df=clean, source="twelvedata:%s" % symbol, synthetic=False,
                  server_tz="UTC", server_tz_note="UTC", point=0.01, notes=notes)


def load_local_csv(path: str) -> BarSet:
    from .data import load_csv
    return load_csv(path, server_tz="UTC", point=0.01)


def get_bars(source: str = "auto", symbol: str = "GC=F", rng: str = "60d",
             csv_path: str = "") -> BarSet:
    """Fetch with fallbacks. `source` is auto | yahoo | twelvedata | csv | synthetic."""
    attempts = []
    if source == "csv":
        return load_local_csv(csv_path or "data/xauusd_m5.csv")
    if source == "synthetic":
        return make_synthetic(days=60, seed=7)
    order = ["yahoo", "twelvedata", "csv"] if source == "auto" else [source]
    for name in order:
        try:
            if name == "yahoo":
                return fetch_yahoo(symbol, rng)
            if name == "twelvedata":
                return fetch_twelvedata()
            if name == "csv":
                path = csv_path or "data/xauusd_m5.csv"
                if os.path.exists(path):
                    return load_local_csv(path)
                raise DataError("no CSV at %s" % path)
        except Exception as exc:
            attempts.append("%s: %s" % (name, exc))
            continue
    raise DataError("every free source failed: " + " | ".join(attempts))
