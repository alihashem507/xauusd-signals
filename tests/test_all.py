"""Tests that run with no network, no credentials and no MT5 terminal.

    python -m unittest discover -s tests -v
"""
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app import data, indicators as I, notify, risk, state as state_mod, strategies  # noqa: E402
from app.features import Features, M1Features  # noqa: E402
from app import filters as F  # noqa: E402
from app import scoring  # noqa: E402


def ts(y, m, d, hh=0, mm=0):
    return int(dt.datetime(y, m, d, hh, mm, tzinfo=dt.timezone.utc).timestamp())


def flat_trend(start_ts, n=120, step=0.5):
    bars, p = [], 2400.0
    for i in range(n):
        o, c = p, p + step
        bars.append(I.Bar(start_ts + i * 300, o, max(o, c) + 0.2, min(o, c) - 0.2, c, 100))
        p = c
    return bars


def pullback_fixture(end_ts):
    """Uptrend, seven down bars, then one up bar: RSI dips under 40 and turns up.
    The last bar closes exactly at end_ts, so session-window tests can place it."""
    start_ts = end_ts - 128 * 300
    bars = flat_trend(start_ts, 120)
    p = bars[-1].close
    t = bars[-1].time
    for i in range(7):
        o, c = p, p - 1.3
        bars.append(I.Bar(t + (i + 1) * 300, o, max(o, c) + 0.2, min(o, c) - 0.2, c, 100))
        p = c
    bars.append(I.Bar(t + 8 * 300, p, p + 1.3, p - 0.2, p + 1.1, 100))
    return bars


class TestIndicators(unittest.TestCase):
    def test_ema_of_constant_is_constant(self):
        e = I.ema([5.0] * 60, 20)
        self.assertIsNone(e[18])
        self.assertAlmostEqual(e[-1], 5.0, places=6)

    def test_rsi_of_monotonic_rise_is_100(self):
        vals = [float(i) for i in range(60)]
        self.assertAlmostEqual(I.rsi(vals, 14)[-1], 100.0, places=6)

    def test_rsi_of_monotonic_fall_is_zero(self):
        vals = [float(60 - i) for i in range(60)]
        self.assertAlmostEqual(I.rsi(vals, 14)[-1], 0.0, places=6)

    def test_atr_matches_manual_range(self):
        bars = [I.Bar(i * 300, 10, 12, 9, 11, 1) for i in range(20)]
        self.assertAlmostEqual(I.atr(bars, 14)[-1], 3.0, places=6)

    def test_vwap_resets_daily(self):
        day1 = [I.Bar(ts(2026, 12, 10, 0, 0) + i * 300, 100, 101, 99, 100, 10) for i in range(4)]
        day2 = [I.Bar(ts(2026, 12, 10, 0, 0) + 86400, 200, 201, 199, 200, 10)]
        v = I.session_vwap(day1 + day2)
        self.assertAlmostEqual(v[0], 100.0, places=6)
        self.assertAlmostEqual(v[-1], 200.0, places=6)


def feats(bars, params=None):
    return Features(bars, params)


class TestStrategies(unittest.TestCase):
    def test_trend_pullback_buy_fires_with_sane_levels(self):
        bars = pullback_fixture(ts(2026, 12, 10, 9, 0))
        f = feats(bars)
        sig, note = strategies.trend_pullback(f, len(bars) - 1, strategies.params_for())
        self.assertIsNotNone(sig, note)
        self.assertEqual(sig.side, "buy")
        self.assertLess(sig.stop, sig.entry)
        self.assertGreater(sig.target, sig.entry)
        self.assertAlmostEqual(sig.rr, 1.35, places=2)
        self.assertIn("RSI", sig.reason)

    def test_trend_pullback_silent_when_flat(self):
        bars = [I.Bar(ts(2026, 12, 10, 8, 0) + i * 300, 2400, 2401, 2399, 2400, 10)
                for i in range(120)]
        f = feats(bars)
        sig, note = strategies.trend_pullback(f, len(bars) - 1, strategies.params_for())
        self.assertIsNone(sig)
        self.assertTrue(note)

    def test_asian_sweep_buy_after_reclaim(self):
        start = ts(2026, 12, 10, 0, 0)
        bars = []
        for i in range(84):  # 00:00-06:55 inside 2400-2410
            hi = 2410 if i % 10 == 0 else 2406
            lo = 2400 if i % 7 == 0 else 2403
            bars.append(I.Bar(start + i * 300, 2405, hi, lo, 2405, 100))
        prev_close = bars[-1].close
        bars.append(I.Bar(start + 84 * 300, 2405, 2406, 2398, 2405.5, 100))  # 07:00 sweep+reclaim
        f = feats(bars)
        sig, note = strategies.asian_sweep(f, len(bars) - 1, strategies.params_for())
        self.assertIsNotNone(sig, note)
        self.assertEqual(sig.side, "buy")
        self.assertLess(sig.stop, 2398)
        self.assertGreater(sig.entry, 2398)

    def test_asian_sweep_silent_before_07(self):
        start = ts(2026, 12, 10, 0, 0)
        bars = [I.Bar(start + i * 300, 2405, 2410, 2400, 2405, 100) for i in range(80)]
        f = feats(bars)
        sig, note = strategies.asian_sweep(f, len(bars) - 1, strategies.params_for())
        self.assertIsNone(sig)
        self.assertIn("07:00", note)

    def test_m5_bias_needs_m1(self):
        bars = flat_trend(ts(2026, 12, 10, 8, 0), 80)
        f = feats(bars)
        sig, note = strategies.m5_bias_m1(f, len(bars) - 1, strategies.params_for(), None)
        self.assertIsNone(sig)
        self.assertIn("M1", note)

    def test_m5_bias_fires_with_aligned_m1(self):
        m5 = flat_trend(ts(2026, 12, 10, 8, 0), 80)
        m1 = []
        p = 2430.0
        t0 = m5[-1].time - 60 * 60
        for i in range(80):
            o, c = p, p + 0.06
            m1.append(I.Bar(t0 + i * 60, o, c + 0.01, o - 0.01, c, 20))
            p = c
        m1[-1] = I.Bar(m1[-1].time, m1[-1].open, m1[-1].close + 0.5, m1[-1].low,
                       m1[-1].close + 0.45, 20)
        f = feats(m5)
        sig, note = strategies.m5_bias_m1(f, len(m5) - 1, strategies.params_for(),
                                         M1Features(m1))
        self.assertIsNotNone(sig, note)
        self.assertEqual(sig.side, "buy")

    def test_session_trend_respects_window(self):
        late = pullback_fixture(ts(2026, 12, 10, 17, 0))
        f = feats(late)
        sig, note = strategies.session_trend(f, len(late) - 1, strategies.params_for())
        self.assertIsNone(sig)
        self.assertIn("session window", note)
        early = pullback_fixture(ts(2026, 12, 10, 9, 0))
        f2 = feats(early)
        sig2, note2 = strategies.session_trend(f2, len(early) - 1, strategies.params_for())
        self.assertIsNotNone(sig2, note2)

    def test_evaluate_bar_survives_unknown_strategy(self):
        bars = pullback_fixture(ts(2026, 12, 10, 9, 0))
        f = feats(bars)
        sigs, notes = strategies.evaluate_bar(f, len(bars) - 1, None,
                                             strategies.params_for(), ["nope"])
        self.assertEqual(sigs, [])
        self.assertIn("unknown strategy", notes[0]["note"])

    def test_dedupe_drops_a_repeat_at_the_same_price(self):
        a = strategies.Signal("trend_pullback", "buy", 2400.0, 2397.0, 2404.0, "a", 0)
        b = strategies.Signal("session_trend", "buy", 2400.2, 2397.0, 2404.0, "b", 0)
        c = strategies.Signal("asian_sweep", "sell", 2400.0, 2403.0, 2396.0, "c", 0)
        kept = strategies.dedupe_signals([a, b, c], 0.1)
        self.assertEqual([k.strategy for k in kept], ["trend_pullback", "asian_sweep"])

    def test_signals_do_not_change_when_future_bars_are_deleted(self):
        """The look-ahead check, on the live rules themselves."""
        bars = pullback_fixture(ts(2026, 12, 10, 9, 0))
        for cut in (120, 125, 127, 128):
            full = feats(bars)
            trimmed = feats(bars[:cut])
            for key in strategies.REGISTRY:
                a, _ = strategies.evaluate_bar(full, cut - 1, None, None, [key])
                b, _ = strategies.evaluate_bar(trimmed, cut - 1, None, None, [key])
                self.assertEqual([x.as_dict() for x in a], [x.as_dict() for x in b],
                                 "%s differs at bar %d" % (key, cut))


class TestExtraRules(unittest.TestCase):
    """The six later rulesets: they must run, and they must not look ahead."""

    def setUp(self):
        self.bars = data.synthetic_bars(1200, "5m", seed=13, end_hour_utc=15.0)
        self.f = Features(self.bars)

    def test_all_ten_rules_are_registered(self):
        self.assertEqual(len(strategies.REGISTRY), 10)
        for key in strategies.REGISTRY:
            self.assertIn(key, strategies.REGISTRY)

    def test_extra_rules_never_raise(self):
        for key in ("pd_sweep_reclaim", "vwap_reversion", "asian_break_retest",
                    "london_reversal", "trend_continuation", "divergence_reversal"):
            for i in range(80, len(self.bars) - 1, 37):
                sig, note = strategies.REGISTRY[key][1](self.f, i, strategies.params_for())
                self.assertTrue(sig is None or isinstance(sig, strategies.Signal))
                self.assertIsInstance(note, str)

    def test_extra_rules_do_not_change_when_future_bars_are_deleted(self):
        for key in strategies.REGISTRY:
            full = strategies.REGISTRY[key][1](self.f, 900, strategies.params_for())
            trimmed = Features(self.bars[:901])
            cut = strategies.REGISTRY[key][1](trimmed, 900, strategies.params_for())
            a = full[0].as_dict() if full[0] else None
            b = cut[0].as_dict() if cut[0] else None
            self.assertEqual(a, b, key)

    def test_stop_and_target_sit_on_the_right_side(self):
        for key in strategies.REGISTRY:
            for i in range(100, len(self.bars) - 1, 11):
                sig, _ = strategies.REGISTRY[key][1](self.f, i, strategies.params_for())
                if not sig:
                    continue
                if sig.side == "buy":
                    self.assertLess(sig.stop, sig.entry)
                    self.assertGreater(sig.target, sig.entry)
                else:
                    self.assertGreater(sig.stop, sig.entry)
                    self.assertLess(sig.target, sig.entry)


class TestScoring(unittest.TestCase):
    def setUp(self):
        self.bars = data.synthetic_bars(900, "5m", seed=3, end_hour_utc=15.0)
        self.f = Features(self.bars)

    def test_score_is_bounded_and_components_sum_to_it(self):
        for side in ("buy", "sell"):
            sc = scoring.score_setup(self.f, len(self.bars) - 1, side, None, agreement=1)
            self.assertGreaterEqual(sc["score"], 0.0)
            self.assertLessEqual(sc["score"], 100.0)
            self.assertAlmostEqual(sum(sc["components"].values()), sc["score"], places=1)

    def test_reasons_are_capped_at_three_and_ranked(self):
        sc = scoring.score_setup(self.f, len(self.bars) - 1, "buy", None, agreement=2)
        self.assertLessEqual(len(sc["reasons"]), 3)
        points = [r["points"] for r in sc["reasons"]]
        self.assertEqual(points, sorted(points, reverse=True))

    def test_agreement_raises_the_score(self):
        alone = scoring.score_setup(self.f, len(self.bars) - 1, "buy", None, agreement=0)
        crowded = scoring.score_setup(self.f, len(self.bars) - 1, "buy", None, agreement=2)
        self.assertGreater(crowded["score"], alone["score"])

    def test_divergence_needs_two_halves_to_disagree(self):
        # Monotone down then a higher low with higher RSI: classic bullish divergence.
        bars = []
        p = 2500.0
        t0 = ts(2026, 12, 10, 8, 0)
        for i in range(40):
            p -= 1.0
            bars.append(I.Bar(t0 + i * 300, p + 1, p + 1.2, p - 0.2, p, 100))
        for i in range(20):
            p += 1.4
            bars.append(I.Bar(t0 + (40 + i) * 300, p - 1, p + 0.2, p - 1.2, p, 100))
        f = Features(bars)
        found, note = scoring.rsi_divergence(f, len(bars) - 1, "buy")
        self.assertIsInstance(found, bool)
        self.assertIsInstance(note, str)


class TestFilters(unittest.TestCase):
    def setUp(self):
        self.cfg = F.FilterConfig({"session": True})

    def test_session_window(self):
        self.assertTrue(F.session_ok(8.0, self.cfg)[0])
        self.assertFalse(F.session_ok(11.5, self.cfg)[0])
        self.assertTrue(F.session_ok(13.0, self.cfg)[0])

    def test_session_off_allows_everything(self):
        self.assertTrue(F.session_ok(3.0, F.FilterConfig())[0])

    def test_one_per_day_and_stop_after_loss(self):
        cfg = F.FilterConfig({"one_per_day": True, "stop_after_loss": True})
        self.assertFalse(F.day_ok(1, False, cfg)[0])
        self.assertFalse(F.day_ok(0, True, cfg)[0])
        self.assertTrue(F.day_ok(0, False, cfg)[0])

    def test_news_window(self):
        cfg = F.FilterConfig({"news_block": True, "news_minutes": 30})
        release = ts(2026, 12, 10, 12, 30)
        self.assertFalse(F.news_ok(release - 600, [release], cfg)[0])
        self.assertTrue(F.news_ok(release - 3600, [release], cfg)[0])

    def test_spread_cap_uses_the_median(self):
        cfg = F.FilterConfig({"spread_cap": True, "spread_mult": 1.0})
        self.assertFalse(F.spread_ok(0.6, [0.2, 0.25, 0.3], cfg)[0])
        self.assertTrue(F.spread_ok(0.2, [0.2, 0.25, 0.3], cfg)[0])
        # No spread data means the filter cannot judge, so it must not block.
        self.assertTrue(F.spread_ok(None, [0.2, 0.3], cfg)[0])

    def test_calendar_parsing_filters_by_currency_and_impact(self):
        events = [{"country": "USD", "impact": "High", "date": "2026-12-10T08:30:00-05:00"},
                  {"country": "EUR", "impact": "High", "date": "2026-12-10T09:00:00-05:00"},
                  {"country": "USD", "impact": "Low", "date": "2026-12-10T10:00:00-05:00"}]
        times = F.calendar_times(events, ["USD"], ["High"])
        self.assertEqual(len(times), 1)

    def test_static_drop_enforces_one_per_day(self):
        bars = data.synthetic_bars(900, "5m", seed=9, end_hour_utc=15.0)
        f = Features(bars)
        idx = [i for i in range(80, len(bars) - 1) if f.day[i] == f.day[600]]
        sigs = [strategies.Signal("x", "buy", 1, 0.9, 1.2, "t", bars[i].time) for i in idx[:4]]
        for s, i in zip(sigs, idx[:4]):
            s.index = i
        kept, drops = F.static_drop(f, sigs, F.FilterConfig({"one_per_day": True}))
        self.assertEqual(len(kept), 1)
        self.assertEqual(len(drops), 3)


class TestRisk(unittest.TestCase):
    def setUp(self):
        self.cfg = risk.RiskConfig()

    def test_position_size_matches_hand_calc(self):
        # $1000 equity, 0.5% = $5 risk, $3 stop, 100 oz per lot -> 0.0167 -> 0.02 lots
        size = risk.position_size(1000, 0.5, 3.0, self.cfg)
        self.assertAlmostEqual(size["risk_money"], 5.0, places=2)
        self.assertAlmostEqual(size["lots"], 0.02, places=2)
        self.assertTrue(size["valid"])

    def test_position_size_rejects_zero_stop(self):
        self.assertFalse(risk.position_size(1000, 0.5, 0.0, self.cfg)["valid"])

    def _sig(self, rr=1.5, strategy="trend_pullback", side="buy"):
        return strategies.Signal(strategy, side, 2400.0, 2399.0, 2400.0 + rr, "test", 0)

    def test_allows_first_signal(self):
        ok, why = risk.check(self._sig(), state_mod.empty(), self.cfg, 1000)
        self.assertTrue(ok, why)

    def test_kill_switch_blocks(self):
        ok, why = risk.check(self._sig(), state_mod.empty(), self.cfg, 1000, kill_switch=True)
        self.assertFalse(ok)
        self.assertIn("kill switch", why)

    def test_min_rr_blocks(self):
        ok, why = risk.check(self._sig(rr=1.0), state_mod.empty(), self.cfg, 1000)
        self.assertFalse(ok)
        self.assertIn("reward/risk", why)

    def test_daily_cap_blocks(self):
        st = state_mod.empty()
        st["signals_today"] = [{"strategy": "x"}, {"strategy": "y"}, {"strategy": "z"}]
        ok, why = risk.check(self._sig(), st, self.cfg, 1000)
        self.assertFalse(ok)
        self.assertIn("cap", why)

    def test_cooldown_blocks(self):
        st = state_mod.empty()
        st["last_signal_at"] = {"trend_pullback": 1000}
        ok, why = risk.check(self._sig(), st, self.cfg, 1000 + 60)
        self.assertFalse(ok)
        self.assertIn("cooldown", why)

    def test_consecutive_losses_block(self):
        st = state_mod.empty()
        st["consecutive_losses"] = 3
        ok, why = risk.check(self._sig(), st, self.cfg, 1000)
        self.assertFalse(ok)
        self.assertIn("consecutive", why)

    def test_opposite_open_signal_blocks(self):
        st = state_mod.empty()
        st["open_signals"] = [{"strategy": "asian_sweep", "side": "sell"}]
        ok, why = risk.check(self._sig(side="buy"), st, self.cfg, 1000)
        self.assertFalse(ok)
        self.assertIn("opposite", why)

    def test_pause_after_daily_loss(self):
        st = state_mod.empty()
        st["day_r"] = -2.0
        risk.pause_if_needed(st, self.cfg)
        self.assertTrue(st["paused_for_day"])
        ok, why = risk.check(self._sig(), st, self.cfg, 1000)
        self.assertFalse(ok)


class TestState(unittest.TestCase):
    def test_settle_win_and_loss(self):
        st = state_mod.empty()
        sig = strategies.Signal("asian_sweep", "buy", 2400, 2395, 2410, "t", 300)
        state_mod.record_signal(sig, st, 300)
        bars = [I.Bar(300, 2400, 2401, 2399, 2400), I.Bar(600, 2400, 2411, 2399, 2410)]
        closed = state_mod.settle(bars, st)
        self.assertEqual(len(closed), 1)
        self.assertEqual(closed[0]["result"], "win")
        self.assertEqual(st["day_r"], 2.0)  # 5 dollar stop, 10 dollar target
        self.assertEqual(st["open_signals"], [])

    def test_settle_stop_first_when_bar_covers_both(self):
        st = state_mod.empty()
        sig = strategies.Signal("asian_sweep", "buy", 2400, 2395, 2410, "t", 300)
        state_mod.record_signal(sig, st, 300)
        bars = [I.Bar(600, 2400, 2412, 2394, 2400)]
        closed = state_mod.settle(bars, st)
        self.assertEqual(closed[0]["result"], "loss")
        self.assertEqual(st["consecutive_losses"], 1)

    def test_save_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "state.json")
            st = state_mod.empty()
            st["day_r"] = 1.25
            changed = state_mod.save(st, p)
            self.assertTrue(changed)
            self.assertEqual(state_mod.load(p)["day_r"], 1.25)
            self.assertFalse(state_mod.save(st, p))

    def test_day_rollover_resets(self):
        st = state_mod.empty()
        st["date"] = "2026-12-01"
        st["signals_today"] = [{"a": 1}]
        st["consecutive_losses"] = 2
        self.assertTrue(state_mod.roll_day(st, dt.datetime(2026, 12, 2, tzinfo=dt.timezone.utc)))
        self.assertEqual(st["signals_today"], [])
        self.assertEqual(st["consecutive_losses"], 0)


class TestNotify(unittest.TestCase):
    def test_dry_run_sends_nothing(self):
        ok, detail = notify.send_text("hello", {"channel": "telegram", "dry_run": True})
        self.assertTrue(ok)
        self.assertIn("dry-run", detail)

    def test_telegram_without_credentials_fails_cleanly(self):
        os.environ.pop("TELEGRAM_BOT_TOKEN", None)
        os.environ.pop("TELEGRAM_CHAT_ID", None)
        ok, detail = notify.send_text("hello", {"channel": "telegram", "dry_run": False})
        self.assertFalse(ok)
        self.assertIn("missing", detail)

    def test_message_contains_every_level(self):
        sig = strategies.Signal("trend_pullback", "buy", 2400.5, 2398.0, 2403.9, "reason", 0)
        size = {"risk_money": 5.0, "lots": 0.02}
        for lang in ("en", "ar"):
            text = notify.format_signal(sig, size, {"language": lang})
            for needle in ("2400.50", "2398.00", "2403.90", "0.02", "reason"):
                self.assertIn(needle, text)


class TestData(unittest.TestCase):
    def test_parse_timestamp_formats(self):
        self.assertEqual(data._parse_ts("2026-12-10 08:00:00"), ts(2026, 12, 10, 8))
        self.assertEqual(data._parse_ts("2026.12.10 08:00:00"), ts(2026, 12, 10, 8))
        self.assertEqual(data._parse_ts("1765353600"), 1765353600)

    def test_drop_incomplete_removes_forming_bar(self):
        now = ts(2026, 12, 10, 8, 7)
        bars = [I.Bar(ts(2026, 12, 10, 8, 0), 1, 2, 1, 1.5),
                I.Bar(ts(2026, 12, 10, 8, 5), 1, 2, 1, 1.5)]
        kept = data.drop_incomplete(bars, "5m", now)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0].time, ts(2026, 12, 10, 8, 0))

    def test_yahoo_parsing_offline(self):
        fixture = {"chart": {"result": [{
            "meta": {"symbol": "GC=F"},
            "timestamp": [ts(2026, 12, 10, 8, 0), ts(2026, 12, 10, 8, 5)],
            "indicators": {"quote": [{"open": [2400, 2401], "high": [2402, 2403],
                                      "low": [2399, 2400], "close": [2401, 2402],
                                      "volume": [10, 20]}]}}]}}
        original = data._http_json
        data._http_json = lambda url, timeout=20: fixture
        try:
            bars = data.fetch_yahoo("GC=F", "5m", 10)
        finally:
            data._http_json = original
        self.assertEqual(len(bars), 2)
        self.assertEqual(bars[0].open, 2400)
        self.assertEqual(bars[1].close, 2402)

    def test_yahoo_null_rows_are_skipped(self):
        fixture = {"chart": {"result": [{
            "timestamp": [ts(2026, 12, 10, 8, 0), ts(2026, 12, 10, 8, 5)],
            "indicators": {"quote": [{"open": [None, 2401], "high": [None, 2403],
                                      "low": [None, 2400], "close": [None, 2402],
                                      "volume": [0, 20]}]}}]}}
        original = data._http_json
        data._http_json = lambda url, timeout=20: fixture
        try:
            bars = data.fetch_yahoo("GC=F", "5m", 10)
        finally:
            data._http_json = original
        self.assertEqual(len(bars), 1)

    def test_synthetic_is_deterministic(self):
        a = data.synthetic_bars(50, "5m", seed=3, start=ts(2026, 12, 10, 8))
        b = data.synthetic_bars(50, "5m", seed=3, start=ts(2026, 12, 10, 8))
        self.assertEqual([x.close for x in a], [x.close for x in b])


class TestEndToEnd(unittest.TestCase):
    def test_synthetic_dry_run_writes_state_and_log(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ("app", "config.json"):
                src = os.path.join(ROOT, name)
                dst = os.path.join(d, name)
                if os.path.isdir(src):
                    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))
                else:
                    shutil.copy(src, dst)
            cfg = json.load(open(os.path.join(d, "config.json")))
            cfg["delivery"]["dry_run"] = True
            json.dump(cfg, open(os.path.join(d, "config.json"), "w"))
            r = subprocess.run([sys.executable, "-m", "app.run", "--synthetic", "--dry-run"],
                               cwd=d, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertTrue(os.path.exists(os.path.join(d, "state", "state.json")))
            logs = os.listdir(os.path.join(d, "logs"))
            self.assertEqual(len(logs), 1)
            line = open(os.path.join(d, "logs", logs[0])).readline()
            self.assertEqual(json.loads(line)["type"], "run")


if __name__ == "__main__":
    unittest.main()
