import unittest
import warnings

import numpy as np
import pandas as pd

from pns_glm.lines import axis_lines, bootstrap_axis, design_cov_values, g50_curve_se, subject_lines
from pns_glm.models import ModelSpec, fit_axis
from pns_glm.models.threshold import threshold_params
from pns_glm.subject_curves import fit_all_sessions, fit_session, psychometric
from pns_glm.synthetic import Truth, simulate

warnings.simplefilter("ignore")


class TestLines(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = simulate(25, taus_us=(120, 250, 370, 500), seed=1)
        cls.f = fit_axis(cls.d, ModelSpec(), "X")

    def test_curve_matches_dGmin_SRmin(self):
        p = threshold_params(self.f.names, self.f.beta, self.f.cov)
        c = g50_curve_se(self.f, [0.0, 0.3])
        self.assertAlmostEqual(c.g50[0], p["dG_min"], places=6)
        self.assertAlmostEqual(c.g50[1], p["dG_min"] + 0.3 * p["SR_min"], places=6)
        self.assertTrue((c.lo < c.g50).all() and (c.hi > c.g50).all())

    def test_delta_se_agrees_with_dGmin_se_at_tau0(self):
        p = threshold_params(self.f.names, self.f.beta, self.f.cov)
        self.assertAlmostEqual(g50_curve_se(self.f, [0.0]).se[0], p["dG_min_se"], places=6)

    def test_single_tau_does_not_report_a_line(self):
        d = self.d[self.d.tau_us == 250]
        f = fit_axis(d, ModelSpec(), "X")
        p = threshold_params(f.names, f.beta, f.cov)
        self.assertTrue(np.isnan(p["dG_min"]) and np.isnan(p["SR_min"]))
        self.assertFalse(p["line_identifiable"])
        self.assertAlmostEqual(p["G50_const"], 30 + 250 * 0.25, delta=8)
        r = axis_lines(d, f, n_boot=10)
        self.assertTrue(np.isnan(r["params"]["dG_min_mTm"]))
        self.assertIn("not identifiable", r["params"]["flags"])

    def test_bootstrap_resamples_subjects_and_is_reproducible(self):
        tau = np.array([0.12, 0.5])
        a = bootstrap_axis(self.d, ModelSpec(), tau, n_boot=60, seed=3)
        b = bootstrap_axis(self.d, ModelSpec(), tau, n_boot=60, seed=3)
        self.assertTrue(a["ok"])
        np.testing.assert_allclose(a["dG_min"], b["dG_min"])
        lo, hi = a["params"]["SR_min"]
        self.assertLess(lo, 250 + 40); self.assertGreater(hi, 250 - 40)

    def test_bootstrap_only_adds_intervals(self):
        """The bootstrap adds interval columns; the line and its parameters stay exactly the same."""
        a = axis_lines(self.d, self.f, n_boot=0)
        b = axis_lines(self.d, self.f, n_boot=40, seed=2)
        self.assertTrue(b["boot"]["ok"])
        pd.testing.assert_frame_equal(b["curve"][a["curve"].columns], a["curve"])
        for k in ("dG_min_mTm", "SR_min_Tms", "chronaxie_us", "dG_min_se", "SR_min_se"):
            self.assertEqual(a["params"][k], b["params"][k], k)
        self.assertTrue(np.isfinite(b["params"]["dG_min_boot_lo"]) and np.isnan(a["params"]["dG_min_boot_lo"]))

    def test_bootstrap_skipped_with_few_subjects(self):
        r = bootstrap_axis(self.d[self.d.subject.isin(["S000", "S001"])], ModelSpec(), [0.2], n_boot=20)
        self.assertFalse(r["ok"]); self.assertIn("skipped", r["message"])

    def test_covariate_values_conversion(self):
        d = simulate(30, taus_us=(120, 500), seed=2, truth=Truth(a={"age": -0.2}, s={"age": -1.0}))
        f = fit_axis(d, ModelSpec(covariates=("age",)), "X")
        ref = f.design.reference["age"]
        self.assertEqual(design_cov_values(f, age=ref + 10)["age"], 10.0)
        c_old = g50_curve_se(f, [0.3], design_cov_values(f, age=ref + 20)).g50[0]
        c_young = g50_curve_se(f, [0.3], design_cov_values(f, age=ref - 20)).g50[0]
        self.assertLess(c_old, c_young)                    # truth: G50 decreases with age
        self.assertEqual(design_cov_values(f, sex="M"), {})  # sex not in the model -> ignored

    def test_subject_lines_mixed_and_separate(self):
        d = simulate(20, taus_us=(120, 250, 370, 500), truth=Truth(sigma_u=0.8), seed=4)
        f = fit_axis(d, ModelSpec(random_intercept=True), "X")
        cur, par = subject_lines(d, f)
        self.assertEqual(set(par.method), {"mixed", "separate"})
        self.assertEqual(par[par.method == "mixed"].subject.nunique(), 20)
        self.assertEqual(set(cur.method), {"mixed", "separate"})

    def test_subject_line_with_single_tau_flagged_not_crashing(self):
        d = self.d[(self.d.tau_us == 250) & (self.d.subject == "S000")]
        f = fit_axis(d, ModelSpec(), "X")
        cur, par = subject_lines(d, f)
        self.assertTrue(par.dG_min_mTm.isna().all())
        self.assertIn("one rise time", par["flags"].iloc[0])


class TestSessionCurve(unittest.TestCase):
    def test_overlapping_data(self):
        g = [20, 40, 60, 80, 70, 75, 72.5, 70, 72, 70, 68, 66, 64, 62]
        y = [0, 0, 0, 1, 0, 1, 1, 0, 1, 1, 1, 1, 1, 0]
        r = fit_session(g, y)
        self.assertEqual(r["status"], "ok")
        self.assertTrue(55 < r["G50"] < 75)
        p = psychometric(r, np.linspace(20, 120, 11))
        self.assertTrue(p.p.is_monotonic_increasing)
        self.assertAlmostEqual(float(psychometric(r, [r["G50"]]).p[0]), 0.5, places=6)

    def test_all_no(self):
        r = fit_session([20, 40, 60], [0, 0, 0])
        self.assertEqual(r["status"], "no_stimulation"); self.assertEqual(r["bracket_lo"], 60)
        self.assertTrue(np.isnan(r["G50"]))

    def test_all_yes(self):
        r = fit_session([20, 40, 60], [1, 1, 1])
        self.assertEqual(r["status"], "all_stimulation"); self.assertEqual(r["bracket_hi"], 20)

    def test_complete_separation_is_flagged_with_bracket(self):
        r = fit_session([20, 40, 60, 80, 100], [0, 0, 0, 1, 1])
        self.assertEqual(r["status"], "separated")
        self.assertEqual((r["bracket_lo"], r["bracket_hi"]), (60, 80))
        self.assertTrue(np.isfinite(r["G50"]))

    def test_degenerate_inputs_never_raise(self):
        self.assertEqual(fit_session([], [])["status"], "too_few_pulses")
        self.assertEqual(fit_session([50, 50, 50], [0, 1, 0])["status"], "single_level")
        self.assertEqual(fit_session([np.nan, 50], [np.nan, 1])["status"], "all_stimulation")
        self.assertEqual(fit_session([20, 40, 60, 80], [1, 1, 0, 0])["status"] in ("slope_not_positive", "separated"), True)

    def test_table_has_one_row_per_session(self):
        d = simulate(3, axes=("X", "Y"), taus_us=(120, 250), seed=0)
        t = fit_all_sessions(d)
        self.assertEqual(len(t), 3 * 2 * 2)
        self.assertTrue({"G50", "G50_lo", "G50_hi", "status", "algo_threshold_mTm"} <= set(t.columns))


if __name__ == "__main__":
    unittest.main()


class TestPlots(unittest.TestCase):
    def test_figures_are_written(self):
        import tempfile
        from pathlib import Path
        from pns_glm.plots import plot_axis_line, plot_subject_curves, plot_subject_lines
        d = simulate(4, taus_us=(120, 250, 500), seed=7)
        f = fit_axis(d, ModelSpec(), "X")
        r = axis_lines(d, f)
        sess = fit_all_sessions(d)
        cur, _ = subject_lines(d, f)
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            plot_axis_line(d, r["curve"], r["params"], sess, t / "a.png")
            plot_subject_curves(d[d.subject == "S000"], sess[sess.subject == "S000"], t / "b.png")
            plot_subject_lines(d, cur, t / "c.png", "X")
            self.assertTrue(all((t / n).stat().st_size > 5000 for n in ("a.png", "b.png", "c.png")))


class TestHardwareAndSigmoid(unittest.TestCase):
    def test_max_gradient_matches_experiment_gui(self):
        from pns_glm.hardware import max_gradient_for_tau
        self.assertAlmostEqual(max_gradient_for_tau(120), 108.0)      # 900 T/m/s * 0.12 ms
        self.assertEqual(max_gradient_for_tau(500), 200.0)            # capped by 200 mT/m

    def test_sigmoid_and_chronaxie(self):
        from pns_glm.hardware import rheobase_chronaxie, sigmoid
        self.assertEqual(float(sigmoid(45, 45, 5)), 0.5)
        rg, c = rheobase_chronaxie(32.9, 290.8)                       # G = 32.9 (1 + tau/113 us)
        self.assertAlmostEqual(rg, 32.9); self.assertAlmostEqual(c, 113.1, places=1)
        self.assertTrue(np.isnan(rheobase_chronaxie(np.nan, 1.0)[0]))
