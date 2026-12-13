"""Entry filters: the "trade less, lose less" layer.

These are gates that run AFTER a rule produces a signal and BEFORE the risk
layer sizes it. Each one is a separate switch so its effect can be measured on
its own, which is the only way to know whether a filter earns its keep or just
shrinks the sample.

Both halves use this module: the live scan calls `pre_entry`, the research
harness calls `static_drop` and `stop_after_loss`. One implementation again.
"""
from __future__ import annotations

import datetime as dt
import statistics
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .features import Features

DEFAULTS = {
    # spread cap: skip when the spread on this bar is above its own rolling median
    "spread_cap": False,
    "spread_lookback": 200,
    "spread_mult": 1.0,
    # session windows: only take entries inside these UTC hours
    "session": False,
    "session_windows": [[7.0, 11.0], [12.5, 16.0]],   # London, then New York
    # volatility band: skip when ATR is far from its recent norm
    "vol_band": False,
    "vol_lookback": 200,
    "vol_low_mult": 0.5,
    "vol_high_mult": 2.0,
    # how many entries per UTC day, and whether a loss ends the day
    "one_per_day": False,
    "stop_after_loss": False,
    # scheduled high-impact releases
    "news_block": False,
    "news_minutes": 30,
    "news_currencies": ["USD"],
    "news_impact": ["High"],
}

LABELS = {
    "spread_cap": "spread above its rolling median",
    "session": "outside the London / New York windows",
    "vol_band": "volatility outside the sane band",
    "one_per_day": "one trade per day already taken",
    "stop_after_loss": "a loss was already taken today",
    "news_block": "a high-impact release is close",
}


class FilterConfig:
    def __init__(self, raw: Optional[dict] = None):
        self.raw = dict(DEFAULTS)
        self.raw.update(raw or {})

    def __getitem__(self, key):
        return self.raw[key]

    def get(self, key, default=None):
        return self.raw.get(key, default)

    def enabled(self, key: str) -> bool:
        return bool(self.raw.get(key))

    def describe(self) -> str:
        on = [k for k in LABELS if self.enabled(k)]
        return ", ".join(on) if on else "none"


def _median(values: Sequence[float]) -> Optional[float]:
    clean = [v for v in values if v is not None and v == v]
    return statistics.median(clean) if clean else None


def spread_ok(spread_now: Optional[float], history: Sequence[float], cfg: FilterConfig) -> Tuple[bool, str]:
    """Is this bar's spread acceptable, judged against its own recent median?"""
    if not cfg.enabled("spread_cap"):
        return True, ""
    if spread_now is None or spread_now != spread_now:  # missing or NaN
        return True, "no spread data on this bar, filter cannot judge it"
    med = _median(history)
    if med is None or med <= 0:
        return True, "no spread history yet"
    if spread_now > cfg["spread_mult"] * med:
        return False, "spread %.2f above %.2fx its %.2f median" % (
            spread_now, cfg["spread_mult"], med)
    return True, ""


def session_ok(hour: float, cfg: FilterConfig) -> Tuple[bool, str]:
    if not cfg.enabled("session"):
        return True, ""
    for start, end in cfg["session_windows"]:
        if float(start) <= hour < float(end):
            return True, ""
    return False, "outside the London / New York windows"


def volatility_ok(f: Features, i: int, cfg: FilterConfig) -> Tuple[bool, str]:
    if not cfg.enabled("vol_band"):
        return True, ""
    look = int(cfg["vol_lookback"])
    start = max(0, i - look)
    hist = [f.atr[j] for j in range(start, i)]
    med = _median(hist)
    atr_now = f.atr_at(i)
    if med is None or med <= 0 or atr_now <= 0:
        return True, "no ATR history yet"
    if atr_now < cfg["vol_low_mult"] * med:
        return False, "ATR %.2f is under %.1fx its %.2f median: too quiet" % (
            atr_now, cfg["vol_low_mult"], med)
    if atr_now > cfg["vol_high_mult"] * med:
        return False, "ATR %.2f is over %.1fx its %.2f median: too wild" % (
            atr_now, cfg["vol_high_mult"], med)
    return True, ""


def in_news_window(ts: int, news_times: Iterable[int], minutes: int) -> Optional[int]:
    """Return the release time if ts falls within +/- minutes of one."""
    for t in news_times:
        if abs(int(ts) - int(t)) <= minutes * 60:
            return int(t)
    return None


def news_ok(ts: int, news_times: Iterable[int], cfg: FilterConfig) -> Tuple[bool, str]:
    if not cfg.enabled("news_block"):
        return True, ""
    hit = in_news_window(ts, news_times or [], int(cfg["news_minutes"]))
    if hit is None:
        return True, ""
    when = dt.datetime.utcfromtimestamp(hit).strftime("%H:%M UTC")
    return False, "a high-impact release is scheduled at %s" % when


def day_ok(trades_today: int, lost_today: bool, cfg: FilterConfig) -> Tuple[bool, str]:
    if cfg.enabled("one_per_day") and trades_today >= 1:
        return False, LABELS["one_per_day"]
    if cfg.enabled("stop_after_loss") and lost_today:
        return False, LABELS["stop_after_loss"]
    return True, ""


def pre_entry(f: Features, i: int, cfg: FilterConfig, trades_today: int = 0,
              lost_today: bool = False, spread_now: Optional[float] = None,
              spread_history: Optional[Sequence[float]] = None,
              news_times: Optional[Sequence[int]] = None) -> Tuple[bool, str]:
    """The live gate. Returns (allowed, reason)."""
    checks = [
        session_ok(f.hour[i], cfg),
        volatility_ok(f, i, cfg),
        spread_ok(spread_now, spread_history or [], cfg),
        day_ok(trades_today, lost_today, cfg),
        news_ok(f.close_time(i), news_times or [], cfg),
    ]
    for ok, why in checks:
        if not ok:
            return False, why
    return True, ""


def static_drop(f: Features, signals, cfg: FilterConfig,
                spread_series: Optional[Sequence[float]] = None,
                news_times: Optional[Sequence[int]] = None):
    """Research gate for the filters that do not need trade outcomes.

    Returns (kept, drops) where drops is a list of (signal, reason).
    """
    kept, drops = [], []
    seen_days: Dict[str, int] = {}
    for sig in signals:
        i = getattr(sig, "index", None)
        if i is None:
            kept.append(sig)
            continue
        spread_now = spread_series[i] if spread_series is not None and i < len(spread_series) else None
        hist = []
        if spread_series is not None and cfg.enabled("spread_cap"):
            look = int(cfg["spread_lookback"])
            hist = [spread_series[j] for j in range(max(0, i - look), i)]
        ok, why = pre_entry(f, i, cfg, trades_today=seen_days.get(str(f.day[i]), 0),
                            spread_now=spread_now, spread_history=hist,
                            news_times=news_times)
        if not ok:
            drops.append((sig, why))
            continue
        kept.append(sig)
        seen_days[str(f.day[i])] = seen_days.get(str(f.day[i]), 0) + 1
    return kept, drops


def stop_after_loss(signals, trades, bars_index_of_time) -> Tuple[list, list]:
    """Drop signals that come after a losing trade on the same UTC day.

    Dropping later signals cannot change earlier trades, so one pass is exact.
    """
    loss_times = []
    for t in trades:
        if t.r <= 0:
            loss_times.append((t.entry_time, t.exit_time))
    kept, drops = [], []
    for sig in signals:
        sig_time = bars_index_of_time(sig.index)
        hit = None
        for entry_t, exit_t in loss_times:
            if entry_t.date() == sig_time.date() and exit_t < sig_time:
                hit = exit_t
                break
        if hit is not None:
            drops.append((sig, LABELS["stop_after_loss"]))
        else:
            kept.append(sig)
    return kept, drops


def calendar_times(events: Sequence[dict], currencies: Sequence[str],
                   impacts: Sequence[str]) -> List[int]:
    """Epoch seconds of the matching releases in a Forex Factory style calendar."""
    out = []
    for ev in events:
        try:
            if currencies and ev.get("country") not in currencies:
                continue
            if impacts and ev.get("impact") not in impacts:
                continue
            when = dt.datetime.fromisoformat(ev["date"])
            if when.tzinfo is None:
                when = when.replace(tzinfo=dt.timezone.utc)
            out.append(int(when.timestamp()))
        except (KeyError, ValueError, TypeError):
            continue
    return sorted(out)
