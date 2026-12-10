"""Mean threshold line of several subjects (pns_glm.mean_lines). All numbers are fictitious."""
import unittest

import numpy as np
import pandas as pd

from pns_glm.line_combination import subject_lines
from pns_glm.mean_lines import (MEAN_COLUMNS, complete_axes, mean_line_values, mean_lines, mean_threshold_analysis,
                                threshold_tables)


def _sessions(rows):
    """rows: (subject, axis, tau_us, status, G50, g_max)."""
    out = []
    for s, a, t, st, g, gmax in rows:
        out.append(dict(subject=s, axis=a, tau_us=float(t), status=st, G50=g, bracket_lo=np.nan, bracket_hi=np.nan,
                        g_min=10.0, g_max=gmax))
    return pd.DataFrame(out)


def _line_rows(subject, axis, a, b, taus=(100.0, 200.0, 300.0)):
    return [(subject, axis, t, "ok", a + b * t, 200.0) for t in taus]


class TestMeanLines(unittest.TestCase):
    def test_mean_of_intercepts_and_slopes(self):
        s = _sessions(_line_rows("S1", "X", 40.0, 0.2) + _line_rows("S2", "X", 60.0, 0.4))
        m = mean_threshold_analysis(s)["mean"].iloc[0]
        self.assertEqual(m["status"], "ok")
        self.assertEqual(m["n_subjects"], 2)
        self.assertAlmostEqual(m["intercept_mTm"], 50.0)
        self.assertAlmostEqual(m["slope_mTm_per_us"], 0.3)
        self.assertAlmostEqual(m["rheobase_mTm"], 50.0)
        self.assertAlmostEqual(m["chronaxie_us"], 50.0 / 0.3)

    def test_mean_line_is_mean_of_line_values(self):
        s = _sessions(_line_rows("S1", "X", 40.0, 0.2) + _line_rows("S2", "X", 60.0, 0.4))
        m = mean_threshold_analysis(s)["mean"].iloc[0]
        tau = np.array([0.0, 150.0, 700.0])
        expected = 0.5 * ((40.0 + 0.2 * tau) + (60.0 + 0.4 * tau))
        np.testing.assert_allclose(mean_line_values(m, tau), expected)

    def test_chronaxie_is_not_mean_of_chronaxies(self):
        s = _sessions(_line_rows("S1", "X", 40.0, 0.2) + _line_rows("S2", "X", 60.0, 0.4))
        m = mean_threshold_analysis(s)["mean"].iloc[0]
        self.assertNotAlmostEqual(m["chronaxie_us"], 0.5 * (40.0 / 0.2 + 60.0 / 0.4))

    def test_solid_range_is_overlap(self):
        s = _sessions(_line_rows("S1", "X", 40.0, 0.2, (100.0, 200.0, 300.0)) +
                      _line_rows("S2", "X", 60.0, 0.4, (200.0, 400.0)))
        m = mean_threshold_analysis(s)["mean"].iloc[0]
        self.assertEqual((m["tau_min_us"], m["tau_max_us"]), (200.0, 300.0))

    def test_no_overlap_gives_nan_range(self):
        s = _sessions(_line_rows("S1", "X", 40.0, 0.2, (100.0, 200.0)) +
                      _line_rows("S2", "X", 60.0, 0.4, (300.0, 400.0)))
        m = mean_threshold_analysis(s)["mean"].iloc[0]
        self.assertTrue(np.isnan(m["tau_min_us"]) and np.isnan(m["tau_max_us"]))
        self.assertAlmostEqual(m["intercept_mTm"], 50.0)

    def test_subject_without_line(self):
        rows = (_line_rows("S1", "X", 40.0, 0.2) + _line_rows("S2", "X", 60.0, 0.4)
                + [("S3", "X", 200.0, "ok", 90.0, 200.0)])                       # a single rise time: no line
        m = mean_threshold_analysis(_sessions(rows))["mean"].iloc[0]
        self.assertEqual(m["status"], "partial")
        self.assertEqual(m["subjects_without_line"], "S3")
        self.assertAlmostEqual(m["intercept_mTm"], 50.0)

    def test_one_line_is_not_a_mean(self):
        rows = _line_rows("S1", "X", 40.0, 0.2) + [("S2", "X", 200.0, "ok", 90.0, 200.0)]
        m = mean_threshold_analysis(_sessions(rows))["mean"].iloc[0]
        self.assertEqual(m["status"], "too_few_lines")
        self.assertTrue(np.isnan(m["intercept_mTm"]))

    def test_censored_sessions_are_shown_not_fitted(self):
        rows = (_line_rows("S1", "X", 40.0, 0.2) + _line_rows("S2", "X", 60.0, 0.4)
                + [("S2", "X", 500.0, "no_stimulation", np.nan, 180.0)])
        r = mean_threshold_analysis(_sessions(rows))
        self.assertEqual(len(r["censored"]), 1)
        self.assertEqual(r["censored"].iloc[0]["g_max"], 180.0)
        self.assertAlmostEqual(r["mean"].iloc[0]["slope_mTm_per_us"], 0.3)

    def test_subject_and_axis_filters(self):
        rows = (_line_rows("S1", "X", 40.0, 0.2) + _line_rows("S2", "X", 60.0, 0.4) + _line_rows("S3", "X", 80.0, 0.6)
                + _line_rows("S1", "Y", 40.0, 0.2))
        r = mean_threshold_analysis(_sessions(rows), axes=["X"], subjects=["S1", "S3"])
        self.assertEqual(list(r["mean"]["axis"]), ["X"])
        self.assertAlmostEqual(r["mean"].iloc[0]["intercept_mTm"], 60.0)

    def test_negative_mean_slope_has_no_chronaxie(self):
        rows = _line_rows("S1", "X", 40.0, 0.2) + _line_rows("S2", "X", 60.0, -0.6)
        m = mean_threshold_analysis(_sessions(rows))["mean"].iloc[0]
        self.assertTrue(np.isnan(m["chronaxie_us"]))
        self.assertAlmostEqual(m["slope_mTm_per_us"], -0.2)

    def test_complete_axes(self):
        rows = (_line_rows("S1", "X", 40.0, 0.2) + _line_rows("S2", "X", 60.0, 0.4)
                + _line_rows("S1", "Y", 40.0, 0.2) + _line_rows("S2", "Y", 60.0, 0.4, (100.0,))
                + [("S1", "Z", t, "no_stimulation", np.nan, 200.0) for t in (100.0, 200.0, 300.0)])
        self.assertEqual(complete_axes(_sessions(rows)), ["X"])
        self.assertEqual(complete_axes(_sessions([])), [])

    def test_figures_are_written(self):
        import tempfile
        from pathlib import Path
        from pns_glm.plots import plot_mean_lines_all_axes, plot_thresholds_all_axes
        rows = (_line_rows("S1", "X", 40.0, 0.2) + _line_rows("S2", "X", 60.0, 0.4)
                + [("S2", "X", 500.0, "no_stimulation", np.nan, 180.0), ("S1", "Y", 200.0, "ok", 90.0, 200.0)])
        r = mean_threshold_analysis(_sessions(rows))
        with tempfile.TemporaryDirectory() as td:
            a, b = Path(td) / "s.png", Path(td) / "m.png"
            plot_thresholds_all_axes(r["thresholds"], r["censored"], r["lines"], a, ["X", "Y"], title="t")
            plot_mean_lines_all_axes(r["mean"], b, ["X", "Y"])
            self.assertGreater(a.stat().st_size, 1000)
            self.assertGreater(b.stat().st_size, 1000)
            from pns_glm.plots import plot_threshold_grid
            pulses = pd.DataFrame(dict(subject=["S1", "S2", "S2"], axis=["X", "X", "Y"], tau_us=[100.0, 200.0, 200.0],
                                       gradient_mTm=[60.0, 90.0, 80.0], stimulated=[1, 0, 1]))
            c, d = Path(td) / "g1.png", Path(td) / "g2.png"
            plot_threshold_grid(pulses[pulses["subject"] == "S1"], r["thresholds"][r["thresholds"]["subject"] == "S1"],
                                r["censored"][r["censored"]["subject"] == "S1"], r["lines"][r["lines"]["subject"] == "S1"],
                                c, ["X", "Y"])
            plot_threshold_grid(pulses, r["thresholds"], r["censored"], r["lines"], d, ["X", "Y"], mean=r["mean"])
            self.assertGreater(c.stat().st_size, 1000)
            self.assertGreater(d.stat().st_size, 1000)

    def test_empty_and_columns(self):
        self.assertEqual(list(mean_lines(subject_lines(pd.DataFrame(columns=["subject", "axis", "tau_us", "G50"]), []))
                              .columns), MEAN_COLUMNS)
        thr, cen = threshold_tables(_sessions([]))
        self.assertEqual(len(thr) + len(cen), 0)


if __name__ == "__main__":
    unittest.main()
