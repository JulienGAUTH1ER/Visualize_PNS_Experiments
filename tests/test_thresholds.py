"""Shared helpers: axes, straight lines, session thresholds, measurement bootstrap, pairs, prediction error."""
import unittest

import numpy as np
import pandas as pd

from pns_glm.axes import axis_vector, components, extend_line, line_values, straight_line, target_axes
from pns_glm.thresholds import metrics, perturb_thresholds, reference_pairs, session_thresholds, unusable_sessions


def sessions():
    return pd.DataFrame([
        ("S1", "X", 120.0, "ok", 60.0, np.nan, np.nan),
        ("S1", "X", 250.0, "separated", 85.0, 91.0, 93.0),          # Firth G50 below the bracket
        ("S1", "X", 370.0, "no_stimulation", np.nan, np.nan, np.nan),
        ("S1", "Y", 120.0, "ok", 80.0, np.nan, np.nan),
        ("S1", "Y", 250.0, "ok", 120.0, np.nan, np.nan),
        ("S1", "X+Y", 120.0, "ok", 64.0, np.nan, np.nan),
        ("S1", "X+Y", 250.0, "separated", 95.0, 96.0, 98.0),
    ], columns=["subject", "axis", "tau_us", "status", "G50", "bracket_lo", "bracket_hi"])


class TestAxes(unittest.TestCase):
    def test_vector_components_targets(self):
        self.assertTrue(np.allclose(axis_vector("X-Y"), np.array([1, -1, 0]) / np.sqrt(2)))
        self.assertEqual(components("X+Y+Z"), ["X", "Y", "Z"])
        self.assertEqual(target_axes(["X", "Y+Z", "X+Y", "Z"]), ["X+Y", "Y+Z"])
        with self.assertRaises(ValueError):
            axis_vector("W")

    def test_straight_line_never_extrapolates(self):
        out = line_values([120, 370], [60, 110], [120, 250, 500, 100])          # 2 points: the line goes through them
        self.assertAlmostEqual(out[0], 60.0)
        self.assertAlmostEqual(out[1], 60 + 50 * 130 / 250)
        self.assertTrue(np.isnan(out[2]) and np.isnan(out[3]))
        a, b, lo, hi = straight_line([100, 200, 300], [50, 80, 90])            # 3 points: least squares, not joined
        self.assertAlmostEqual(b, 0.2); self.assertAlmostEqual(a, 100 / 3)
        self.assertAlmostEqual(line_values([100, 200, 300], [50, 80, 90], [200])[0], 220 / 3)   # 73.3, not the measured 80
        one = line_values([120], [60], [120, 250])                              # one point: only exact matches
        self.assertAlmostEqual(one[0], 60.0)
        self.assertTrue(np.isnan(one[1]))
        self.assertTrue(np.isnan(line_values([], [], [120])[0]))
        self.assertIsNone(straight_line([120, 120], [60, 70]))

    def test_extended_line_is_the_same_line(self):
        e = extend_line(dict(tau_us=[120, 370], mTm=[60, 110]), 600)             # slope 0.2, G(0) = 36
        self.assertEqual(e['tau_us'].tolist(), [0.0, 600.0])
        self.assertAlmostEqual(e['mTm'][0], 36.0); self.assertAlmostEqual(e['mTm'][1], 156.0)


class TestErrors(unittest.TestCase):
    def test_metrics(self):
        self.assertEqual(metrics([100.0, 100.0], [100.0, 100.0])["log_rmse"], 0.0)
        m = metrics([110.0], [100.0])
        self.assertAlmostEqual(m["rel_err_pct"], 10.0, places=6)
        self.assertAlmostEqual(m["mae_mTm"], 10.0)
        self.assertTrue(np.isnan(metrics([], [])["log_rmse"]))


class TestThresholds(unittest.TestCase):
    def test_midpoint_and_censoring(self):
        s = session_thresholds(sessions())
        x250 = s[(s.axis == "X") & (s.tau_us == 250)].iloc[0]
        self.assertAlmostEqual(x250["G50"], 92.0)
        self.assertEqual(x250["threshold_source"], "bracket_midpoint")
        self.assertFalse((s["status"] == "no_stimulation").any())
        g = session_thresholds(sessions(), separated_value="g50")
        self.assertAlmostEqual(g[(g.axis == "X") & (g.tau_us == 250)]["G50"].iloc[0], 85.0)
        self.assertEqual(set(session_thresholds(sessions(), statuses=("ok",))["status"]), {"ok"})
        with self.assertRaises(ValueError):
            session_thresholds(sessions(), separated_value="other")

    def test_unusable_sessions(self):
        u = unusable_sessions(sessions(), ["X", "Y"], ("ok", "separated"))
        self.assertEqual(u[["axis", "status", "taus_us"]].values.tolist(), [["X", "no_stimulation", "370"]])
        self.assertTrue(unusable_sessions(pd.DataFrame(), ["X"], ("ok",)).empty)

    def test_perturb_thresholds(self):
        s = pd.DataFrame([("S1", "X", 120.0, "ok", 100.0, 90.0, 110.0, 5.0, np.nan, np.nan),
                          ("S1", "Y", 120.0, "separated", 50.0, np.nan, np.nan, np.nan, 60.0, 62.0)],
                         columns=["subject", "axis", "tau_us", "status", "G50", "G50_lo", "G50_hi", "G50_se",
                                  "bracket_lo", "bracket_hi"])
        thr = session_thresholds(s)
        before = thr["G50"].copy()
        rng = np.random.default_rng(0)
        draws = np.array([perturb_thresholds(thr, rng)["G50"].to_numpy() for _ in range(2000)])
        self.assertTrue(np.all((draws[:, 1] >= 60) & (draws[:, 1] <= 62)))        # uniform in the bracket
        lo, hi = np.quantile(draws[:, 0], [0.025, 0.975])
        self.assertAlmostEqual(lo, 90, delta=2.0)
        self.assertAlmostEqual(hi, 110, delta=2.5)
        self.assertTrue(thr["G50"].equals(before))                                 # the input is never modified


class TestPairs(unittest.TestCase):
    def test_reference_pairs(self):
        self.assertEqual(reference_pairs(["b", "a"]), [("a", "b"), ("b", "a")])
        self.assertEqual(reference_pairs(["a", "b", "c"], "b"), [("b", "a"), ("b", "c")])
        self.assertEqual(reference_pairs(["a", "b"], "zz"), [])                  # reference not in the data
        self.assertEqual(reference_pairs(["a"]), [])                             # one subject: no pair


if __name__ == "__main__":
    unittest.main()
