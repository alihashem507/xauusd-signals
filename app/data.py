"""Price data providers.

Providers
  yahoo      Yahoo Finance chart API, no key. Default symbol GC=F (COMEX gold
             futures front month) because Yahoo has no spot XAUUSD series.
             Good enough for signals, but it is futures, not spot: expect a
             small basis difference and futures trading hours.
  twelvedata Twelve Data free tier, true spot XAU/USD. Needs a free API key in
             the TWELVEDATA_API_KEY environment variable.
  csv        A local CSV (timestamp,open,high,low,close,volume). Used by the
             backtest, not by the scheduled job.
  synthetic  Deterministic random walk for tests and dry runs. Never a basis
             for a trading decision.

All providers return a list of Bar sorted oldest first, with the still-forming
bar removed, because a signal must be evaluated on closed bars only.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import math
import os
import random
import urllib.parse
import urllib.request
from typing import List, Optional

from .indicators import Bar

INTERVAL_SECONDS = {"1m": 60, "5m": 300}
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) xauusd-signals/1.0"


class DataError(RuntimeError):
    pass


def _http_json(url: str, timeout: int = 20):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT,
                                               "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as exc:  # network, HTTP error, bad JSON
        raise DataError("request failed for %s: %s" % (url.split("?")[0], exc))


def drop_incomplete(bars: List[Bar], interval: str, now: Optional[int] = None) -> List[Bar]:
    """Remove bars that have not closed yet."""
    if not bars:
        return bars
    now = int(now if now is not None else dt.datetime.now(dt.timezone.utc).timestamp())
    span = INTERVAL_SECONDS.get(interval, 300)
    return [b for b in bars if b.time + span <= now]


def dedupe(bars: List[Bar]) -> List[Bar]:
    seen = {}
    for b in bars:
        seen[b.time] = b
    return [seen[t] for t in sorted(seen)]


def fetch_yahoo(symbol: str, interval: str, count: int, timeout: int = 20) -> List[Bar]:
    rng = "5d" if interval == "5m" else "2d"
    url = ("https://query1.finance.yahoo.com/v8/finance/chart/%s?interval=%s&range=%s"
           % (urllib.parse.quote(symbol), interval, rng))
    data = _http_json(url, timeout=timeout)
    chart = data.get("chart") or {}
    if chart.get("error"):
        raise DataError("yahoo error: %s" % chart["error"])
    results = chart.get("result") or []
    if not results:
        raise DataError("yahoo returned no result for %s" % symbol)
    r = results[0]
    stamps = r.get("timestamp") or []
    quote = (r.get("indicators", {}).get("quote") or [{}])[0]
    o, h, l, c, v = (quote.get(k) or [] for k in ("open", "high", "low", "close", "volume"))
    bars: List[Bar] = []
    for i, ts in enumerate(stamps):
        try:
            vals = [o[i], h[i], l[i], c[i]]
        except IndexError:
            continue
        if any(x is None for x in vals):
            continue
        vol = v[i] if i < len(v) and v[i] is not None else 0
        bars.append(Bar(ts, vals[0], vals[1], vals[2], vals[3], vol))
    bars = dedupe(drop_incomplete(bars, interval))
    if not bars:
        raise DataError("yahoo returned no closed %s bars for %s" % (interval, symbol))
    return bars[-count:]


def fetch_twelvedata(symbol: str, interval: str, count: int, api_key: str,
                     timeout: int = 20) -> List[Bar]:
    if not api_key:
        raise DataError("TWELVEDATA_API_KEY is not set")
    td_interval = {"5m": "5min", "1m": "1min"}[interval]
    url = ("https://api.twelvedata.com/time_series?symbol=%s&interval=%s&outputsize=%d"
           "&timezone=UTC&apikey=%s"
           % (urllib.parse.quote(symbol), td_interval, min(count, 5000),
              urllib.parse.quote(api_key)))
    data = _http_json(url, timeout=timeout)
    if data.get("status") == "error" or "values" not in data:
        raise DataError("twelvedata error: %s" % data.get("message", "no values"))
    bars: List[Bar] = []
    for row in data["values"]:
        t = dt.datetime.strptime(row["datetime"], "%Y-%m-%d %H:%M:%S").replace(
            tzinfo=dt.timezone.utc)
        bars.append(Bar(int(t.timestamp()), row["open"], row["high"], row["low"],
                        row["close"], row.get("volume") or 0))
    bars = dedupe(drop_incomplete(bars, interval))
    if not bars:
        raise DataError("twelvedata returned no closed bars")
    return bars[-count:]


def load_csv(path: str, interval: str = "5m") -> List[Bar]:
    bars: List[Bar] = []
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise DataError("empty csv: %s" % path)
        names = {n.strip().lower(): n for n in reader.fieldnames}
        for row in reader:
            try:
                raw = row[names.get("timestamp") or names.get("time") or names.get("date")]
                ts = _parse_ts(raw)
                bars.append(Bar(ts, row[names["open"]], row[names["high"]],
                                row[names["low"]], row[names["close"]],
                                row.get(names.get("volume", ""), 0) or 0))
            except (KeyError, TypeError, ValueError):
                continue
    bars = dedupe(bars)
    if not bars:
        raise DataError("no usable rows in %s" % path)
    return bars


def _parse_ts(raw: str) -> int:
    raw = str(raw).strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M",
                "%Y.%m.%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return int(dt.datetime.strptime(raw, fmt).replace(
                tzinfo=dt.timezone.utc).timestamp())
        except ValueError:
            continue
    return int(float(raw))


def session_end_ts(hour: float = 15.0, now: Optional[dt.datetime] = None) -> int:
    """A weekday timestamp at the given UTC hour, for synthetic runs that need to
    land inside a trading session."""
    now = now or dt.datetime.now(dt.timezone.utc)
    d = now
    while d.weekday() >= 5:
        d -= dt.timedelta(days=1)
    return int(d.replace(hour=int(hour), minute=int((hour % 1) * 60), second=0,
                         microsecond=0).timestamp())


def synthetic_bars(count: int = 800, interval: str = "5m", seed: int = 7,
                   start: Optional[int] = None, end_hour_utc: Optional[float] = None) -> List[Bar]:
    """Deterministic random walk. Labeled synthetic everywhere it is reported."""
    rnd = random.Random(seed)
    span = INTERVAL_SECONDS.get(interval, 300)
    end = int(start if start is not None else (
        session_end_ts(end_hour_utc) if end_hour_utc is not None
        else dt.datetime.now(dt.timezone.utc).timestamp()))
    end -= end % span
    price = 2400.0
    bars: List[Bar] = []
    for i in range(count):
        drift = math.sin(i / 40.0) * 0.35
        o = price
        c = o + drift + rnd.uniform(-1.6, 1.6)
        h = max(o, c) + abs(rnd.gauss(0, 0.6))
        l = min(o, c) - abs(rnd.gauss(0, 0.6))
        bars.append(Bar(end - (count - i) * span, o, h, l, c, rnd.randint(50, 400)))
        price = c
    return bars


def get_bars(cfg: dict, interval: str = "5m", count: int = 500) -> List[Bar]:
    provider = (cfg.get("provider") or "yahoo").lower()
    if provider == "yahoo":
        return fetch_yahoo(cfg.get("symbol") or "GC=F", interval, count)
    if provider == "twelvedata":
        return fetch_twelvedata(cfg.get("symbol") or "XAU/USD", interval, count,
                                os.environ.get("TWELVEDATA_API_KEY", ""))
    if provider == "csv":
        return load_csv(cfg["csv_path"], interval)
    if provider == "synthetic":
        return synthetic_bars(count, interval,
                              end_hour_utc=15.0 if interval == "5m" else None)
    raise DataError("unknown provider: %s" % provider)


def is_market_open(now: Optional[dt.datetime] = None) -> bool:
    """Approximate gold market hours: Sunday 22:00 UTC to Friday 21:00 UTC,
    with a daily maintenance break around 21:00-22:00 UTC."""
    now = now or dt.datetime.now(dt.timezone.utc)
    wd = now.weekday()  # Mon=0 .. Sun=6
    hour = now.hour + now.minute / 60.0
    if wd == 5:  # Saturday
        return False
    if wd == 6:  # Sunday
        return hour >= 22.0
    if wd == 4 and hour >= 21.0:  # Friday close
        return False
    if 21.0 <= hour < 22.0:
        return False
    return True
