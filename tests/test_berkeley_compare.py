"""Comparison of our thresholds with Berkeley's (fictitious numbers)."""
import unittest

import numpy as np
import pandas as pd

from pns_glm.berkeley_compare import (bootstrap_mean_line, compare_with_berkeley, percentile_points, percentile_summary,
                                      values_at)


def _lines(rows):
    return pd.DataFrame(rows, columns=["subject", "axis", "intercept_mTm", "slope_mTm_per_us", "tau_min_us", "tau_max_us"])


def _ses(subject, axis, pts, status="ok"):
    return [dict(subject=subject, axis=axis, tau_us=t, status=status, G50=g, g_max=200.0) for t, g in pts]


BERK = _lines([(f"B{i}", "X", 40.0 + 2 * i, 0.2, 100.0, 500.0) for i in range(10)]
              + [("B10", "X", 10.0, 0.2, 300.0, 500.0)])


class TestCompare(unittest.TestCase):
    def test_values_only_where_measured(self):
        self.assertEqual(len(values_at(BERK, 200.0)), 10)       # B10 measured from 300 us
        self.assertEqual(len(values_at(BERK, 400.0)), 11)

    def test_percentiles(self):
        thr = pd.DataFrame(dict(subject="s1", axis="X", tau_us=[200.0, 200.0, 200.0], G50=[30.0, 89.0, 200.0]))
        p = percentile_points(thr, BERK)
        # Berkeley at 200 us: 80, 82, ..., 98
        self.assertEqual(list(p["position"]), ["below 25 %", "inside 25-75 %", "above 75 %"])
        self.assertAlmostEqual(p["percentile"].iloc[0], 0.0)
        self.assertAlmostEqual(p["percentile"].iloc[1], 50.0)
        self.assertAlmostEqual(p["berkeley_median_mTm"].iloc[0], 89.0)
        s = percentile_summary(p).set_index("axis")
        self.assertEqual(s.loc["all", "n_inside_25_75"], 1)
        self.assertEqual(s.loc["all", "expected_outside"], 1.5)

    def test_too_few_lines(self):
        thr = pd.DataFrame(dict(subject="s1", axis="X", tau_us=[200.0], G50=[80.0]))
        p = percentile_points(thr, BERK.iloc[:3])
        self.assertEqual(p["position"].iloc[0], "too few Berkeley lines")
        self.assertEqual(percentile_summary(p)["n_points"].tolist(), [])

    def test_bootstrap(self):
        b = bootstrap_mean_line(BERK.iloc[:10], n_boot=500, seed=1, taus=[200.0])
        self.assertAlmostEqual(b["R"], 49.0)                     # mean of 40, 42, ..., 58
        self.assertAlmostEqual(b["c"], 49.0 / 0.2)
        self.assertTrue(b["R_lo"] < 49.0 < b["R_hi"])
        self.assertAlmostEqual(b["values"]["mean"].iloc[0], 89.0)
        b2 = bootstrap_mean_line(BERK.iloc[:10], n_boot=500, seed=1, taus=[200.0])
        self.assertEqual(b["R_lo"], b2["R_lo"])                  # same seed, same interval
        self.assertTrue(np.isnan(bootstrap_mean_line(BERK.iloc[:1])["R"]))

    def test_whole_comparison(self):
        berk = pd.DataFrame(sum([_ses(f"B{i}", "X", [(100.0, 60.0 + i), (220.0, 90.0 + i), (300.0, 110.0 + i)])
                                 for i in range(8)], []))
        ours = pd.DataFrame(_ses("s1", "X", [(120.0, 66.0), (250.0, 97.0), (370.0, 140.0)])
                            + _ses("s2", "X", [(120.0, 64.0), (250.0, 95.0)]))
        c = compare_with_berkeley(ours, berk, ["X", "Y"], n_boot=200)
        self.assertEqual(set(c["lines"]["source"]), {"ours", "Berkeley"})
        self.assertEqual(list(c["values"]["tau_us"]), [120.0, 250.0])   # 370 us: outside the Berkeley rise times
        self.assertEqual(len(c["points"]), 5)
        self.assertEqual(c["points"].loc[c["points"]["tau_us"] == 370.0, "position"].iloc[0], "too few Berkeley lines")


if __name__ == "__main__":
    unittest.main()
