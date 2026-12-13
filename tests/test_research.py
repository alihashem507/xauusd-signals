"""Research-half tests: the adapter must fire exactly where the live rules fire.

Needs pandas (installed by the research workflow). No network, no credentials.
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "research"))

import pandas as pd  # noqa: E402

from app import data as appdata, strategies as S  # noqa: E402
from app.features import Features  # noqa: E402
from goldbacktest.strategies.shared import ORDER, SharedRule, bars_from_frame  # noqa: E402
from goldbacktest import fetch  # noqa: E402


def frame_from_bars(bars):
    idx = pd.to_datetime([b.time for b in bars], unit="s", utc=True)
    df = pd.DataFrame({"open": [b.open for b in bars], "high": [b.high for b in bars],
                       "low": [b.low for b in bars], "close": [b.close for b in bars],
                       "tickvol": [b.volume for b in bars]}, index=idx)
    df.index.name = "time"
    return df


class TestSharedAdapter(unittest.TestCase):
    def setUp(self):
        # A deterministic walk long enough for every rule to warm up.
        self.bars = appdata.synthetic_bars(1200, "5m", seed=5,
                                          end_hour_utc=15.0)
        self.df = frame_from_bars(self.bars)

    def test_adapter_matches_the_live_rules_bar_for_bar(self):
        f = Features(self.bars)
        for key in ORDER:
            rule = SharedRule(key)
            from_adapter = [(s.index, s.side, round(s.stop, 4), round(s.target, 4))
                            for s in rule.signals(self.df, {})]
            from_live = []
            for i in range(rule.warmup, len(self.bars) - 1):
                sigs, _ = S.evaluate_bar(f, i, None, S.params_for(), [key])
                for s in sigs:
                    from_live.append((i, "long" if s.side == "buy" else "short",
                                      round(s.stop, 4), round(s.target, 4)))
            self.assertEqual(from_adapter, from_live, "%s drifted between halves" % key)

    def test_adapter_does_not_look_ahead(self):
        rule = SharedRule("trend_pullback")
        full = [(s.index, s.side) for s in rule.signals(self.df, {})]
        cut = 800
        short = [(s.index, s.side) for s in rule.signals(self.df.iloc[:cut], {})]
        self.assertEqual([x for x in full if x[0] < cut - 1], short)

    def test_bars_from_frame_keeps_utc_seconds(self):
        bars = bars_from_frame(self.df)
        self.assertEqual(bars[0].time, self.bars[0].time)
        self.assertEqual(len(bars), len(self.bars))


class TestFetch(unittest.TestCase):
    def test_synthetic_source_works_offline(self):
        bs = fetch.get_bars("synthetic")
        self.assertTrue(bs.synthetic)
        self.assertGreater(bs.bars, 1000)

    def test_failed_sources_raise_instead_of_inventing_data(self):
        original = fetch._get_json

        def boom(url, timeout=30):
            raise RuntimeError("network down")

        fetch._get_json = boom
        try:
            with self.assertRaises(Exception) as ctx:
                fetch.get_bars("auto")
        finally:
            fetch._get_json = original
        self.assertIn("failed", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
