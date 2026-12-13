"""Loading bar data: MT5 exports, plain CSVs, and a synthetic sample.

Two input shapes are supported:

1. MT5 "Export Bars" output (Symbols -> Bars -> Request -> Export):
       <DATE>  <TIME>  <OPEN>  <HIGH>  <LOW>  <CLOSE>  <TICKVOL>  <VOL>  <SPREAD>
       2025.01.02  00:00:00  2050.11  2051.40  2049.80  2051.02  120  0  25
   Tab separated on most builds, but the delimiter and decimal separator follow
   the Windows locale, so both tab/comma/semicolon and a decimal comma are handled.

2. A plain CSV: timestamp,open,high,low,close,volume

Timestamps in an MT5 export are the broker's server time, not UTC. The engine
needs UTC to place the London and New York session windows correctly, so the
server offset is an explicit input and is reported back on every run.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone as _dt_timezone
from typing import Optional

import numpy as np
import pandas as pd

try:
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover - Python < 3.9
    ZoneInfo = None  # type: ignore[assignment]


class DataError(Exception):
    """The data cannot be used honestly. Message says what to fix."""


MIN_BARS = 500

_HEADER_HINTS = ("date", "time", "open", "high", "low", "close", "tickvol", "spread")

_ALIASES = {
    "date": ("date",),
    "time": ("time",),
    "datetime": ("datetime", "date_time", "timestamp", "date time"),
    "open": ("open", "o"),
    "high": ("high", "h"),
    "low": ("low", "l"),
    "close": ("close", "c", "last"),
    "tickvol": ("tickvol", "tick_volume", "volume", "vol", "tickvol."),
    "spread": ("spread",),
}


@dataclass
class BarSet:
    """Validated bars on a UTC index, plus the provenance needed to be honest."""

    df: pd.DataFrame
    source: str
    synthetic: bool
    server_tz: str
    server_tz_note: str
    point: float
    notes: list = field(default_factory=list)

    @property
    def bars(self) -> int:
        return len(self.df)

    def describe(self) -> str:
        first = self.df.index[0]
        last = self.df.index[-1]
        span_days = (last - first).total_seconds() / 86400.0
        return (
            f"{self.bars:,} bars, {first:%Y-%m-%d %H:%M} to {last:%Y-%m-%d %H:%M} UTC "
            f"({span_days:.1f} days)"
        )


# --------------------------------------------------------------------------- #
# timezone handling
# --------------------------------------------------------------------------- #

def resolve_server_tz(spec: str) -> tuple:
    """Turn a user string into (tzinfo, human note).

    Accepts a fixed offset ('+2', '-5', '+05:30'), 'UTC', or an IANA name such
    as 'Europe/Athens' for brokers whose server clock follows EU summer time.
    """
    spec = (spec or "").strip()
    if not spec:
        spec = "+2"

    if spec.upper() in ("UTC", "GMT", "Z", "+0", "0"):
        return _dt_timezone.utc, "UTC"

    m = re.fullmatch(r"([+-])(\d{1,2})(?::?(\d{2}))?", spec)
    if m:
        sign = 1 if m.group(1) == "+" else -1
        hours = int(m.group(2))
        minutes = int(m.group(3) or 0)
        if hours > 14 or minutes > 59:
            raise DataError(f"server offset {spec!r} is not a real timezone offset")
        delta = sign * timedelta(hours=hours, minutes=minutes)
        return _dt_timezone(delta), f"UTC{spec} fixed (no DST)"

    if ZoneInfo is not None:
        try:
            return ZoneInfo(spec), f"{spec} (follows its own DST rules)"
        except Exception:
            pass

    raise DataError(
        f"could not read server timezone {spec!r}. Use a fixed offset like '+2' or "
        f"'-5', 'UTC', or an IANA name like 'Europe/Athens'."
    )


# --------------------------------------------------------------------------- #
# parsing
# --------------------------------------------------------------------------- #

def _sniff_delimiter(line: str) -> str:
    counts = {d: line.count(d) for d in ("\t", ";", ",")}
    best = max(counts, key=counts.get)
    if counts[best] >= 3:
        return best
    return "," if "," in line else "\t"


def _looks_like_header(line: str) -> bool:
    low = line.lower()
    if any(h in low for h in _HEADER_HINTS):
        return True
    # A data row starts with a digit (a date). A header row does not.
    return re.match(r"^\s*[\d]", line) is None


def _norm_name(name: str) -> str:
    n = name.strip().strip("<>").strip().lower().replace(" ", "_")
    return n


def _map_columns(header_cells: list) -> dict:
    mapping = {}
    for pos, raw in enumerate(header_cells):
        n = _norm_name(raw)
        for canon, aliases in _ALIASES.items():
            if canon in mapping:
                continue
            if n in aliases or n.replace("_", "") in [a.replace("_", "") for a in aliases]:
                mapping[canon] = pos
                break
    return mapping


def _to_float(series: pd.Series, label: str) -> pd.Series:
    s = series.astype(str).str.strip()
    # Decimal comma locales: only swap when there is no dot in the column at all.
    if not s.str.contains(r"\.", regex=True, na=False).any() and s.str.contains(",", na=False).any():
        s = s.str.replace(",", ".", regex=False)
    out = pd.to_numeric(s, errors="coerce")
    if out.isna().all():
        raise DataError(f"column {label!r} has no readable numbers in it")
    return out


def _normalise_dates(values: pd.Series) -> pd.Series:
    s = values.astype(str).str.strip()
    # 2025.01.02 -> 2025-01-02 (only the date part, so fractional seconds survive)
    s = s.str.replace(r"^(\d{4})\.(\d{1,2})\.(\d{1,2})", r"\1-\2-\3", regex=True)
    s = s.str.replace(r"^(\d{1,2})\.(\d{1,2})\.(\d{4})", r"\3-\2-\1", regex=True)
    return s


def parse_text(text: str, point: float = 0.01) -> tuple:
    """Parse CSV text into a naive-time frame. Returns (df, notes)."""
    notes = []
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise DataError("the file is empty")

    delim = _sniff_delimiter(lines[0])
    has_header = _looks_like_header(lines[0])

    if has_header:
        header = [c for c in lines[0].split(delim)]
        body = lines[1:]
        colmap = _map_columns(header)
    else:
        header = None
        body = lines
        colmap = {}

    rows = [ln.split(delim) for ln in body]
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]

    if not colmap:
        # Positional fallback. MT5 layout is date,time,o,h,l,c,tickvol,vol,spread.
        sample = rows[0]
        first_is_datetime = _looks_like_full_datetime(sample[0])
        if first_is_datetime:
            if width >= 6:
                colmap = {"datetime": 0, "open": 1, "high": 2, "low": 3, "close": 4}
                if width >= 7:
                    colmap["tickvol"] = 5
            else:
                raise DataError("no column names and fewer than 6 columns; cannot guess the layout")
        else:
            if width < 8:
                raise DataError(
                    "no header row and too few columns for the MT5 layout "
                    "(expected DATE, TIME, OPEN, HIGH, LOW, CLOSE, TICKVOL, VOL, SPREAD)"
                )
            colmap = {
                "date": 0, "time": 1, "open": 2, "high": 3, "low": 4, "close": 5,
                "tickvol": 6, "spread": 8 if width >= 9 else None,
            }
        notes.append("no header row; column layout was inferred from position")

    missing = [c for c in ("open", "high", "low", "close") if colmap.get(c) is None]
    if missing:
        raise DataError(
            f"could not find these price columns: {', '.join(missing)}. "
            f"Header seen: {header}"
        )
    if colmap.get("datetime") is None and colmap.get("date") is None:
        raise DataError("could not find a date or datetime column")

    def col(name):
        pos = colmap.get(name)
        if pos is None or pos >= width:
            return None
        return pd.Series([r[pos] for r in rows])

    if colmap.get("datetime") is not None:
        dt_raw = _normalise_dates(col("datetime"))
        if colmap.get("time") is not None and not _looks_like_full_datetime(rows[0][colmap["datetime"]]):
            dt_raw = dt_raw + " " + col("time").astype(str).str.strip()
    else:
        dt_raw = _normalise_dates(col("date"))
        if colmap.get("time") is not None:
            dt_raw = dt_raw + " " + col("time").astype(str).str.strip()

    parsed = pd.to_datetime(dt_raw, errors="coerce")
    bad_time = int(parsed.isna().sum())
    if bad_time:
        notes.append(f"dropped {bad_time} rows with an unreadable timestamp")

    out = pd.DataFrame(
        {
            "time": parsed,
            "open": _to_float(col("open"), "open"),
            "high": _to_float(col("high"), "high"),
            "low": _to_float(col("low"), "low"),
            "close": _to_float(col("close"), "close"),
        }
    )
    tv = col("tickvol")
    out["tickvol"] = _to_float(tv, "tickvol") if tv is not None else np.nan
    sp = col("spread")
    if sp is not None:
        out["spread_points"] = _to_float(sp, "spread")
    else:
        out["spread_points"] = np.nan

    out = out.dropna(subset=["time", "open", "high", "low", "close"]).reset_index(drop=True)
    if out.empty:
        raise DataError("no usable rows after parsing")
    return out, notes


def _looks_like_full_datetime(cell: str) -> bool:
    cell = str(cell).strip()
    if re.match(r"^\d{4}[-.]\d{1,2}[-.]\d{1,2}[ T]\d{1,2}:\d{2}", cell):
        return True
    if re.match(r"^\d{10,13}$", cell):  # epoch
        return True
    return False


def validate(df: pd.DataFrame, point: float) -> tuple:
    """Sort, de-duplicate, sanity check. Returns (clean_df, notes)."""
    notes = []
    df = df.copy()

    before = len(df)
    df = df.drop_duplicates(subset=["time"], keep="last")
    if len(df) != before:
        notes.append(f"dropped {before - len(df)} duplicate timestamps")

    df = df.sort_values("time").reset_index(drop=True)
    if not df["time"].is_monotonic_increasing:
        raise DataError("timestamps are not increasing after sorting; file may be corrupt")

    # OHLC sanity. A bad bar is repaired rather than silently trusted.
    bad_high = df["high"] < df[["open", "close", "low"]].max(axis=1)
    bad_low = df["low"] > df[["open", "close", "high"]].min(axis=1)
    nonpos = (df[["open", "high", "low", "close"]] <= 0).any(axis=1)
    n_bad = int((bad_high | bad_low).sum())
    if n_bad:
        df.loc[bad_high, "high"] = df.loc[bad_high, ["open", "close", "low"]].max(axis=1)
        df.loc[bad_low, "low"] = df.loc[bad_low, ["open", "close", "high"]].min(axis=1)
        notes.append(f"repaired {n_bad} bars where high/low did not contain open/close")
    if int(nonpos.sum()):
        df = df[~nonpos].reset_index(drop=True)
        notes.append(f"dropped {int(nonpos.sum())} bars with non-positive prices")

    if len(df) < MIN_BARS:
        raise DataError(
            f"only {len(df)} bars after cleaning; need at least {MIN_BARS} for a result "
            f"worth reading. Export a longer history from MT5."
        )

    # Gap report: a missing stretch of bars changes what "next bar" means.
    gaps = df["time"].diff()
    typical = gaps.median()
    big = int((gaps > typical * 20).sum()) if pd.notna(typical) and typical.total_seconds() > 0 else 0
    if big:
        notes.append(
            f"{big} gap(s) longer than 20x the normal bar spacing "
            f"(weekends and holidays usually explain these)"
        )

    step = typical.total_seconds() / 60.0 if pd.notna(typical) else 0.0
    if step and abs(step - 5.0) > 0.01:
        notes.append(f"bar spacing is {step:.0f} minutes, not 5; strategy timings assume M5")
    return df, notes


def load_csv(path: str, server_tz: str = "+2", point: float = 0.01) -> BarSet:
    try:
        with open(path, "r", encoding="utf-8-sig", errors="replace") as fh:
            text = fh.read()
    except OSError as exc:
        raise DataError(f"cannot read {path}: {exc}") from exc

    raw, notes = parse_text(text, point=point)
    tzinfo, tz_note = resolve_server_tz(server_tz)

    # Server wall-clock -> UTC.
    local = raw["time"]
    if getattr(local.dt, "tz", None) is not None:
        utc = local.dt.tz_convert("UTC")
    else:
        utc = local.dt.tz_localize(
            tzinfo, ambiguous=True, nonexistent="shift_forward"
        ).dt.tz_convert("UTC")

    raw = raw.assign(time=utc)
    df, more = validate(raw, point)
    notes.extend(more)

    df = df.set_index("time")
    df.index.name = "time"
    if df["spread_points"].notna().any():
        df["spread_price"] = df["spread_points"] * point
    else:
        df["spread_price"] = np.nan

    return BarSet(
        df=df,
        source=path,
        synthetic=False,
        server_tz=server_tz,
        server_tz_note=tz_note,
        point=point,
        notes=notes,
    )


# --------------------------------------------------------------------------- #
# synthetic sample
# --------------------------------------------------------------------------- #

def make_synthetic(
    days: int = 60,
    seed: int = 7,
    start: str = "2026-01-05",
    point: float = 0.01,
    start_price: float = 4000.0,
) -> BarSet:
    """A fake but plausibly shaped XAUUSD M5 series.

    Purpose: let the code be exercised before real data exists. It is a random
    walk with drifting regimes and an intraday volatility curve. Any statistic
    measured on it is a property of the random number generator, not of gold.
    """
    rng = np.random.default_rng(seed)
    start_dt = pd.Timestamp(start, tz="UTC")
    stamps = []
    day = start_dt
    while len(stamps) < days * 288:
        if day.dayofweek < 5:  # Mon-Fri
            stamps.append(pd.date_range(day, periods=288, freq="5min", tz="UTC"))
        day = day + pd.Timedelta(days=1)
    idx = pd.DatetimeIndex(np.concatenate([s.values for s in stamps]))[: days * 288]
    n = len(idx)

    hour = idx.hour + idx.minute / 60.0
    # Quiet Asia, active London, heaviest in the London-New York overlap.
    season = np.interp(
        hour,
        [0, 6, 7, 10, 12.5, 15.5, 17, 21, 24],
        [0.55, 0.55, 1.15, 1.05, 1.45, 1.30, 0.95, 0.70, 0.60],
    )
    base_sigma = start_price * 0.00055  # ~2.2 USD per 5m bar at 4000
    sigma = base_sigma * season

    # Drifting regimes so trend-following rules have something to find.
    drift = np.zeros(n)
    i = 0
    while i < n:
        length = int(rng.integers(200, 900))
        mag = rng.normal(0, 0.35) * base_sigma
        drift[i : i + length] = mag
        i += length

    steps = rng.standard_normal(n) * sigma + drift
    close = start_price + np.cumsum(steps)

    # Intrabar path: 8 sub-steps per bar gives believable wicks.
    sub = rng.standard_normal((n, 8)) * (sigma / np.sqrt(8.0))[:, None]
    sub_cum = np.cumsum(sub, axis=1)
    open_ = close - steps + 0.0  # bar opens where the previous bar closed
    open_[1:] = close[:-1]
    highs = np.maximum(open_, close) + np.abs(np.max(sub_cum, axis=1)) * 0.6
    lows = np.minimum(open_, close) - np.abs(np.min(sub_cum, axis=1)) * 0.6

    # Spread in points, widening at the daily rollover.
    spread_pts = 22.0 + 8.0 * rng.random(n)
    rollover = (idx.hour == 23) | (idx.hour == 0)
    spread_pts[rollover] += 25.0 + 20.0 * rng.random(int(rollover.sum()))
    spike = rng.random(n) < 0.004
    spread_pts[spike] += 40.0

    round_ = lambda a: np.round(a / point) * point
    df = pd.DataFrame(
        {
            "open": round_(open_),
            "high": round_(highs),
            "low": round_(lows),
            "close": round_(close),
            "tickvol": rng.integers(40, 400, n).astype(float),
            "spread_points": spread_pts,
        },
        index=idx,
    )
    df.index.name = "time"
    df["high"] = df[["high", "open", "close"]].max(axis=1)
    df["low"] = df[["low", "open", "close"]].min(axis=1)
    df["spread_price"] = df["spread_points"] * point

    return BarSet(
        df=df,
        source="SYNTHETIC (generated, seed=%d)" % seed,
        synthetic=True,
        server_tz="UTC",
        server_tz_note="generated in UTC",
        point=point,
        notes=[
            "This series was generated by a random number generator. It is not gold. "
            "Numbers measured on it say nothing about any strategy's real edge.",
        ],
    )


def write_mt5_sample(path: str, barset: BarSet) -> None:
    """Write a frame in the exact MT5 export layout, so the file format is visible."""
    df = barset.df
    idx = df.index
    if getattr(idx, "tz", None) is not None:
        local = idx.tz_convert("UTC").tz_localize(None)
    else:
        local = idx
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>\t<VOL>\t<SPREAD>\n")
        for ts, row in zip(local, df.itertuples(index=False)):
            sp = getattr(row, "spread_points", float("nan"))
            sp_txt = f"{sp:.0f}" if sp == sp else "0"
            fh.write(
                f"{ts:%Y.%m.%d}\t{ts:%H:%M:%S}\t{row.open:.2f}\t{row.high:.2f}\t"
                f"{row.low:.2f}\t{row.close:.2f}\t{int(row.tickvol) if row.tickvol == row.tickvol else 0}\t0\t{sp_txt}\n"
            )
