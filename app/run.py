"""One scan. This is what GitHub Actions runs every five minutes.

Flow: load config and state, settle any open signals against new bars, check
that the market is open and a new bar exists, evaluate the four strategies on
the last closed bar, pass each signal through the risk layer, send what
survives, log everything, save state.

Run it by hand with:
    python -m app.run --dry-run            # prints instead of sending
    python -m app.run --synthetic          # fake bars, no network
    python -m app.run --test-message       # send one test message
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import traceback

from . import data, filters as filter_mod, notify, risk, scoring, state as state_mod, strategies
from .features import Features, M1Features

CONFIG_PATH = "config.json"


def load_config(path: str = CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def log_event(record: dict) -> None:
    """Append one JSON line to logs/YYYY-MM-DD.jsonl (UTC)."""
    os.makedirs("logs", exist_ok=True)
    day = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    with open(os.path.join("logs", "%s.jsonl" % day), "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_github_output(changed: bool, sent: int) -> None:
    path = os.environ.get("GITHUB_OUTPUT")
    if not path:
        return
    with open(path, "a", encoding="utf-8") as fh:
        fh.write("state_changed=%s\n" % ("1" if changed else "0"))
        fh.write("signals_sent=%d\n" % sent)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Scan XAUUSD for the four setups once.")
    ap.add_argument("--config", default=CONFIG_PATH)
    ap.add_argument("--dry-run", action="store_true", help="print messages, send nothing")
    ap.add_argument("--synthetic", action="store_true", help="use generated bars, no network")
    ap.add_argument("--force", action="store_true", help="evaluate even without a new bar")
    ap.add_argument("--test-message", action="store_true", help="send one test message and exit")
    args = ap.parse_args(argv)

    try:
        cfg = load_config(args.config)
    except Exception as exc:
        print("FATAL: cannot read %s: %s" % (args.config, exc))
        return 2

    delivery = dict(cfg.get("delivery") or {})
    if args.dry_run:
        delivery["dry_run"] = True

    if args.test_message:
        text = ("Test message from your XAUUSD signal bot. "
                "If you can read this on your phone, delivery works.")
        # An explicit test sends for real unless --dry-run was asked for.
        probe = dict(delivery)
        probe["dry_run"] = bool(args.dry_run)
        ok, detail = notify.send_text(text, probe)
        print("test message: ok=%s %s" % (ok, detail))
        return 0 if ok else 1

    rcfg = risk.RiskConfig(cfg.get("risk"))
    fcfg = filter_mod.FilterConfig(cfg.get("filters"))
    scfg = dict(scoring.DEFAULTS)
    scfg.update(cfg.get("scoring") or {})
    min_score = float(scfg.get("min_score") or 0.0)
    news_times = []
    now = dt.datetime.now(dt.timezone.utc)
    now_ts = int(now.timestamp())
    st = state_mod.load()
    st["runs_today"] = int(st.get("runs_today", 0)) + 1
    st["last_run"] = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    rolled = state_mod.roll_day(st, now)

    if fcfg.enabled("news_block"):
        # The free calendar rate-limits, so it is cached for an hour in the state
        # file instead of being fetched on every five-minute run.
        cached_at = int(st.get("news_fetched_at") or 0)
        if now_ts - cached_at > 3600:
            fetched = notify.fetch_high_impact_times(fcfg["news_currencies"],
                                                     fcfg["news_impact"])
            if fetched:
                st["news_times"] = fetched
                st["news_fetched_at"] = now_ts
                news_times = fetched
        news_times = news_times or [int(t) for t in st.get("news_times", [])]

    run = {"at": st["last_run"], "synthetic": bool(args.synthetic), "signals": [],
           "notes": [], "settled": [], "errors": [], "delivery": [], "skipped": None}

    try:
        if args.synthetic:
            cfg = dict(cfg)
            cfg["provider"] = "synthetic"
        bars = data.get_bars(cfg, "5m", 500)
        try:
            m1 = data.get_bars(cfg, "1m", 300)
        except Exception as exc:
            m1 = []
            run["errors"].append("M1 data unavailable: %s" % exc)
    except Exception as exc:
        run["errors"].append("data fetch failed: %s" % exc)
        log_event({"type": "run", **run})
        state_mod.save(st)
        print("ERROR: %s" % exc)
        return 1

    settled = state_mod.settle(bars, st)
    run["settled"] = [{k: s.get(k) for k in ("strategy", "side", "result", "r")}
                      for s in settled]
    if settled and delivery.get("send_settlements", True):
        for rec in settled:
            ok, detail = notify.send_text(notify.format_settlement(rec, delivery), delivery)
            run["delivery"].append({"ok": ok, "detail": detail, "kind": "settlement"})
    risk.pause_if_needed(st, rcfg)

    last_seen = st.get("last_bar_time", {}).get("5m")
    new_bar = args.force or last_seen != bars[-1].time
    if not new_bar:
        run["skipped"] = "no new closed M5 bar since the last run"
    elif (cfg.get("provider") or "").lower() in ("yahoo", "twelvedata") \
            and not data.is_market_open(now):
        run["skipped"] = "gold market is closed"
    else:
        st.setdefault("last_bar_time", {})["5m"] = bars[-1].time
        params = cfg.get("strategy_params")
        feats = Features(bars, params)
        m1_feats = M1Features(m1, params) if m1 else None
        signals, notes = strategies.evaluate_bar(feats, len(bars) - 1, m1_feats, params,
                                                cfg.get("strategies"))
        run["notes"] = notes
        before = len(signals)
        signals = strategies.dedupe_signals(signals, cfg.get("dedupe_tolerance_pct", 0.1))
        if len(signals) < before:
            run["notes"].append({"strategy": "dedupe",
                                 "note": "%d overlapping signal(s) dropped on the same bar"
                                         % (before - len(signals))})
        price_note = "Price: last closed M5 bar, %s UTC. Check it on your own chart before entering." % (
            dt.datetime.utcfromtimestamp(bars[-1].time).strftime("%Y-%m-%d %H:%M"))
        if (cfg.get("provider") or "").lower() == "yahoo":
            price_note += ("\nNote: these are COMEX gold futures prices (GC=F), not spot "
                           "XAUUSD. Your broker may show a few dollars lower.")
        for sig in signals:
            agreement = sum(1 for o in signals if o.side == sig.side and o is not sig)
            sc = scoring.score_setup(feats, len(bars) - 1, sig.side, scfg, agreement=agreement)
            entry = {"signal": sig.as_dict(), "score": sc["score"], "reasons": sc["reasons"]}
            f_ok, f_why = filter_mod.pre_entry(
                feats, len(bars) - 1, fcfg,
                trades_today=len(st.get("signals_today", [])),
                lost_today=int(st.get("consecutive_losses", 0)) > 0,
                news_times=news_times)
            if not f_ok:
                entry.update({"allowed": False, "reason": "filter: " + f_why})
                run["signals"].append(entry)
                continue
            if sc["score"] < min_score:
                entry.update({"allowed": False,
                              "reason": "score %.0f below the %.0f minimum" % (sc["score"], min_score)})
                run["signals"].append(entry)
                continue
            allowed, why = risk.check(sig, st, rcfg, now_ts, kill_switch=cfg.get("kill_switch"))
            entry.update({"allowed": allowed, "reason": why})
            if allowed:
                size = risk.position_size(rcfg["account_equity"], rcfg["risk_per_trade_pct"],
                                          sig.risk_distance, rcfg)
                if not size["valid"]:
                    entry["allowed"] = False
                    entry["reason"] = size["note"]
                else:
                    text = notify.format_signal(sig, size, delivery, price_note,
                                                score=sc["score"], reasons=sc["reasons"])
                    ok, detail = notify.send_text(text, delivery)
                    entry.update({"size": size, "delivery": {"ok": ok, "detail": detail},
                                  "message": text})
                    run["delivery"].append({"ok": ok, "detail": detail})
                    if ok:
                        state_mod.record_signal(sig, st, now_ts)
            run["signals"].append(entry)

    changed = state_mod.save(st)
    log_event({"type": "run", **run})
    write_github_output(changed or rolled, len(run["delivery"]))

    print("run at %s | synthetic=%s | signals=%d | sent=%d | settled=%d"
          % (run["at"], args.synthetic, len(run["signals"]), len(run["delivery"]),
             len(run["settled"])))
    if run["skipped"]:
        print("skipped: %s" % run["skipped"])
    for n in run["notes"]:
        print("  %-16s %s" % (n["strategy"], n["note"]))
    for s in run["signals"]:
        print("  SIGNAL %s %s score=%s allowed=%s (%s)" % (
            s["signal"]["strategy"], s["signal"]["side"], s.get("score"), s["allowed"],
            s["reason"]))
    for e in run["errors"]:
        print("  error: %s" % e)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
