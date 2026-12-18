"""Single scale factor simulation -> measurement (fictitious numbers)."""
import unittest

import numpy as np
import pandas as pd

from pns_glm.scale_factor import MEAN_REFERENCE, measured_points, reference_curve, scale_factor, scaled_curve


def _sim(model, axis, g50, g400):
    return pd.DataFrame(dict(model=model, axis=axis, source_file="f", line=1, name="A", nerve="A", cluster=np.nan,
                             point=[1, 2], tau_us=[50.0, 400.0], G_mTm=[g50, g400], G_channel_mTm=[g50, g400]))


SIM = pd.concat([_sim("M", "X", 100.0, 200.0), _sim("M", "Y", 120.0, 240.0), _sim("M", "X+Y", 80.0, 160.0),
                 _sim("F", "X", 140.0, 280.0), _sim("F", "Y", 120.0, 240.0)], ignore_index=True)


def _thr(rows):
    return pd.DataFrame(rows, columns=["subject", "axis", "tau_us", "G50"])


class TestScaleFactor(unittest.TestCase):
    def test_exact_factor(self):
        # measured = 0.7 * simulated everywhere -> alpha = 0.7, no error
        sim_x = lambda t: 100.0 + (t - 50.0) * 100.0 / 350.0
        thr = _thr([("s1", "X", t, 0.7 * sim_x(t)) for t in (120.0, 250.0)]
                   + [("s1", "Y", 250.0, 0.7 * 1.2 * sim_x(250.0))])
        r = scale_factor(thr, SIM, "M", ["X", "Y"])
        self.assertAlmostEqual(r["alpha"], 0.7)
        self.assertEqual(r["n_points"], 3)
        self.assertTrue(np.allclose(r["per_axis"]["error_pct"], 0.0))
        self.assertAlmostEqual(r["tau_trend_pct_per_100us"], 0.0, places=6)

    def test_geometric_mean_and_errors(self):
        # X ratios 0.5, Y ratio 0.8 -> alpha = (0.5 * 0.5 * 0.8)^(1/3)
        thr = _thr([("s1", "X", 50.0, 50.0), ("s1", "X", 400.0, 100.0), ("s1", "Y", 50.0, 96.0)])
        r = scale_factor(thr, SIM, "M", ["X", "Y"])
        self.assertAlmostEqual(r["alpha"], (0.5 * 0.5 * 0.8) ** (1 / 3))
        pa = r["per_axis"].set_index("axis")
        self.assertAlmostEqual(pa.loc["Y", "alpha_without_axis"], 0.5)       # leave Y out -> only X
        self.assertAlmostEqual(pa.loc["Y", "error_without_axis_pct"], 60.0)  # 0.8 / 0.5 = 1.6
        self.assertAlmostEqual(pa.loc["X", "error_pct"], 100 * (r["alpha"] / 0.5 - 1))

    def test_axis_not_used_is_predicted(self):
        thr = _thr([("s1", "X", 50.0, 70.0), ("s1", "X+Y", 50.0, 80.0)])
        r = scale_factor(thr, SIM, "M", ["X"])
        pa = r["per_axis"].set_index("axis")
        self.assertFalse(pa.loc["X+Y", "used_for_alpha"])
        self.assertAlmostEqual(pa.loc["X+Y", "alpha_axis"], 1.0)
        self.assertAlmostEqual(pa.loc["X+Y", "error_pct"], 100 * (1.0 / 0.7 - 1))
        self.assertTrue(np.isnan(pa.loc["X+Y", "error_without_axis_pct"]))

    def test_outside_simulated_range_and_missing_simulation(self):
        thr = _thr([("s1", "X", 500.0, 90.0), ("s1", "X+Z", 100.0, 90.0), ("s1", "X", 100.0, 80.0)])
        r = scale_factor(thr, SIM, "M", ["X", "X+Z"])
        self.assertEqual(r["n_points"], 1)                                   # 500 us and X+Z not simulated
        self.assertEqual(list(r["per_axis"]["axis"]), ["X"])

    def test_mean_reference(self):
        c = reference_curve(SIM, MEAN_REFERENCE, "X")
        self.assertAlmostEqual(c["G_sim_mTm"].iloc[0], 120.0)
        self.assertTrue(reference_curve(SIM, MEAN_REFERENCE, "X+Y").empty)  # F has no X+Y
        s = scaled_curve(SIM, "M", "X", 0.5)
        self.assertAlmostEqual(s["G_pred_mTm"].iloc[-1], 100.0)

    def test_mean_pool_needs_every_subject(self):
        thr = _thr([("s1", "X", 120.0, 60.0), ("s2", "X", 120.0, 80.0), ("s1", "X", 250.0, 90.0)])
        p = measured_points(thr, ["X"], ["s1", "s2"], pool="mean")
        self.assertEqual(len(p), 1)
        self.assertAlmostEqual(p["G_meas_mTm"].iloc[0], 70.0)
        self.assertEqual(len(measured_points(thr, ["X"], ["s1", "s2"], pool="subjects")), 3)

    def test_no_points(self):
        r = scale_factor(_thr([]), SIM, "M", ["X"])
        self.assertEqual(r["status"], "no_points")
        self.assertTrue(np.isnan(r["alpha"]))


def _sited(rows):
    return pd.DataFrame(rows, columns=["subject", "axis", "tau_us", "G50", "site", "sex"])


class TestSourcesAndBootstrap(unittest.TestCase):
    # simulated M on X at 50 us = 100 mT/m, F = 140 mT/m
    def test_sources_and_difference(self):
        rows = [(f"o{i}", "X", 50.0, 70.0 * (1 + 0.01 * i), "ours", "M") for i in range(4)] \
            + [(f"b{i}", "X", 50.0, 60.0 * (1 + 0.01 * i), "Berkeley", "M") for i in range(6)]
        r = scale_factor(_sited(rows), SIM, "M", ["X"], n_boot=300, seed=2)
        bs = r["by_source"].set_index("site")
        self.assertEqual(list(r["by_source"]["site"]), ["ours", "Berkeley"])
        self.assertEqual(bs.loc["ours", "n_subjects"], 4)
        self.assertTrue(bs.loc["ours", "alpha_lo"] <= bs.loc["ours", "alpha"] <= bs.loc["ours", "alpha_hi"])
        d = r["difference"].iloc[0]
        self.assertEqual(d["site"], "Berkeley")
        self.assertAlmostEqual(d["ratio_ours_to_site"], bs.loc["ours", "alpha"] / bs.loc["Berkeley", "alpha"])
        self.assertLess(d["p_bootstrap"], 0.05)          # 0.7 vs 0.6 with a 1 % spread: clearly different
        r2 = scale_factor(_sited(rows), SIM, "M", ["X"], n_boot=300, seed=2)
        self.assertEqual(r2["difference"].iloc[0]["ratio_lo"], d["ratio_lo"])     # same seed, same interval
        self.assertIn("ratio_Berkeley", r["per_axis"].columns)

    def test_same_sex_and_censored(self):
        rows = [("m1", "X", 50.0, 70.0, "ours", "M"), ("f1", "X", 50.0, 98.0, "ours", "F"),
                ("u1", "X", 50.0, 10.0, "ours", None)]
        cen = _sited([("m1", "X", 120.0, np.nan, "ours", "M"), ("m1", "X", 1000.0, np.nan, "ours", "M")]).assign(
            status="no_stimulation", g_max=200.0)
        r = scale_factor(_sited(rows), SIM, "same_sex", ["X"], same_sex_models={"M": "M", "F": "F"}, censored=cen)
        self.assertAlmostEqual(r["alpha"], 0.7)          # 70 / 100 (M) and 98 / 140 (F); u1 has no model
        self.assertEqual(set(r["points"]["model"]), {"M", "F"})
        # censored session inside the simulated rise times counted, the one at 1000 us not
        self.assertEqual(r["by_source"].iloc[0]["n_censored"], 1)
        with self.assertRaises(ValueError):
            scale_factor(_sited(rows), SIM, "same_sex", ["X"], pool="mean", same_sex_models={"M": "M"})

    def test_mean_pool_per_source(self):
        rows = [("o1", "X", 50.0, 60.0, "ours", "M"), ("o2", "X", 50.0, 80.0, "ours", "M"),
                ("b1", "X", 50.0, 50.0, "Berkeley", "M")]
        p = measured_points(_sited(rows), ["X"], None, "mean")
        self.assertEqual(sorted(p["G_meas_mTm"]), [50.0, 70.0])


class TestCensored(unittest.TestCase):
    def test_tobit_without_censoring_is_the_mean(self):
        from pns_glm.scale_factor import _tobit
        y = np.log([0.6, 0.7, 0.8])
        self.assertAlmostEqual(_tobit(y)[0], y.mean())

    def test_tobit_recovers_mean_under_censoring(self):
        # fictitious: log ratios ~ N(log 0.7, 0.2^2); values above log 0.8 only known to be above it
        from pns_glm.scale_factor import _tobit
        rng = np.random.default_rng(4)
        y = rng.normal(np.log(0.7), 0.2, 4000)
        c = np.log(0.8)
        mu, sd = _tobit(y[y <= c], lo=np.full((y > c).sum(), c))
        self.assertAlmostEqual(mu, np.log(0.7), delta=0.02)
        self.assertAlmostEqual(sd, 0.2, delta=0.02)
        self.assertLess(y[y <= c].mean(), mu - 0.05)           # leaving them out biases low

    def test_censored_method_raises_alpha(self):
        rows = [(f"s{i}", "X", 50.0, g, "ours", "M") for i, g in enumerate((60.0, 65.0, 70.0, 75.0))]
        cen = _sited([("s9", "X", 50.0, np.nan, "ours", "M")]).assign(status="no_stimulation", g_max=90.0)
        g = scale_factor(_sited(rows), SIM, "M", ["X"], censored=cen)
        c = scale_factor(_sited(rows), SIM, "M", ["X"], censored=cen, method="censored", n_boot=50)
        self.assertGreater(c["alpha"], g["alpha"])
        self.assertEqual(c["n_censored"], 1)
        self.assertEqual(c["by_source"].iloc[0]["n_censored"], 1)
        self.assertTrue(c["by_source"].iloc[0]["alpha_lo"] <= c["by_source"].iloc[0]["alpha_hi"])
        below = _sited([("s8", "X", 50.0, np.nan, "ours", "M")]).assign(status="all_stimulation", g_min=20.0, g_max=200.0)
        lo = scale_factor(_sited(rows), SIM, "M", ["X"], censored=below, method="censored")
        self.assertLess(lo["alpha"], g["alpha"])                # stimulated from 20 mT/m: pulls alpha down
        with self.assertRaises(ValueError):
            scale_factor(_sited(rows), SIM, "M", ["X"], pool="mean", method="censored")
        # a subject with only censored sessions is a subject of the bootstrap too
        self.assertEqual(c["by_source"].iloc[0]["n_subjects"], 5)


if __name__ == "__main__":
    unittest.main()
