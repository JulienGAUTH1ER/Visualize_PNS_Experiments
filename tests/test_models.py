import unittest
import warnings

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import minimize
from scipy.special import expit

from pns_glm.models import ModelSpec, fit_axis
from pns_glm.models.design import build_design
from pns_glm.models.glm import fit_logit, has_separation
from pns_glm.models.mixed import _neg_marginal_ll
from pns_glm.models.threshold import g50_curve, threshold_params
from pns_glm.synthetic import Truth, simulate

warnings.simplefilter("ignore")


class TestGLM(unittest.TestCase):
    def test_matches_scipy_mle(self):
        rng = np.random.default_rng(0)
        X = np.column_stack([np.ones(300), rng.uniform(10, 200, 300), rng.choice([.12, .5], 300)])
        y = (rng.random(300) < expit(X @ [-4.0, 0.12, -20.0])).astype(float)
        mine = fit_logit(X, y, firth=False)["beta"]
        Xs = X / np.abs(X).max(0)
        nll = lambda b: -np.sum(y * (Xs @ b) - np.logaddexp(0, Xs @ b))
        ref = minimize(nll, np.zeros(3), method="BFGS", options=dict(gtol=1e-10)).x / np.abs(X).max(0)
        np.testing.assert_allclose(mine, ref, rtol=1e-3)

    def test_consistency_large_n(self):
        rng = np.random.default_rng(3)
        n = 60000
        X = np.column_stack([np.ones(n), rng.uniform(10, 200, n), rng.choice([.12, .25, .37, .5], n)])
        true = np.array([-4.5, 0.15, -37.5])
        y = (rng.random(n) < expit(X @ true)).astype(float)
        np.testing.assert_allclose(fit_logit(X, y, firth=True)["beta"], true, rtol=0.05)

    def test_separation_detection_and_firth_is_finite(self):
        X = np.column_stack([np.ones(10), np.arange(10.)])
        y = (np.arange(10) >= 5).astype(float)
        self.assertTrue(has_separation(X, y))
        b = fit_logit(X, y, firth=True)["beta"]
        self.assertTrue(np.all(np.isfinite(b)) and abs(b[1]) < 5)
        self.assertGreater(abs(fit_logit(X, y, firth=False)["beta"][1]), 20)    # diverges without penalty
        y2 = y.copy(); y2[2] = 1; y2[7] = 0
        self.assertFalse(has_separation(X, y2))


class TestDesign(unittest.TestCase):
    def setUp(self):
        self.df = simulate(12, seed=2)

    def test_reference_is_subject_mean_not_pulse_mean(self):
        d, _, _ = build_design(self.df, ModelSpec(covariates=("age",)))
        self.assertAlmostEqual(d.reference["age"], self.df.drop_duplicates("subject")["age_years"].mean())

    def test_constant_sex_drops_main_and_interaction_with_reason(self):
        d, _, _ = build_design(self.df[self.df["sex"] == "F"], ModelSpec(covariates=("sex",)))
        self.assertEqual(d.terms, ["const", "G", "tau"])
        self.assertEqual({t for t, _ in d.dropped}, {"sex", "sex:tau"})
        self.assertTrue(all("constant" in why for _, why in d.dropped))

    def test_single_tau_drops_tau_and_interactions(self):
        d, _, _ = build_design(self.df[self.df["tau_us"] == 250], ModelSpec(covariates=("age",)))
        self.assertEqual(d.terms, ["const", "G", "age"])

    def test_missing_covariate_rows_excluded_and_reported(self):
        df = self.df.assign(bmi=lambda x: x["bmi"].where(x["subject"] != "S000"))
        d, used, X = build_design(df, ModelSpec(covariates=("bmi",)))
        self.assertNotIn("S000", set(used["subject"]))
        self.assertTrue(any("excluded" in n for n in d.notes))
        self.assertEqual(X.shape[0], len(used))

    def test_design_applies_to_new_data(self):
        d, _, _ = build_design(self.df, ModelSpec(covariates=("age", "sex")))
        X = d.matrix(self.df.iloc[:5])
        self.assertEqual(X.shape, (5, len(d.terms)))


class TestThreshold(unittest.TestCase):
    def test_exact_recovery_from_true_betas(self):
        tr = Truth(a=dict(age=-0.2, sex=4.0), s=dict(age=-1.0, sex=25.0))
        spec = ModelSpec(covariates=("age", "sex"))
        names = ["const", "G", "tau", "age", "age:tau", "sex", "sex:tau"]
        beta = tr.betas(spec, names)
        p0 = threshold_params(names, beta, None)
        self.assertAlmostEqual(p0["dG_min"], 30.0); self.assertAlmostEqual(p0["SR_min"], 250.0)
        p1 = threshold_params(names, beta, None, {"age": 10.0, "sex": 1.0})
        self.assertAlmostEqual(p1["dG_min"], 30 - 2.0 + 4.0)
        self.assertAlmostEqual(p1["SR_min"], 250 - 10.0 + 25.0)
        np.testing.assert_allclose(g50_curve(names, beta, [0.12, 0.5]), [60.0, 155.0])

    def test_undefined_when_gradient_coefficient_not_positive(self):
        p = threshold_params(["const", "G", "tau"], [-1.0, -0.1, -2.0], None)
        self.assertFalse(p["defined"]); self.assertTrue(np.isnan(p["dG_min"]))

    def test_delta_method_se_matches_simulation(self):
        names, beta = ["const", "G", "tau"], np.array([-4.5, 0.15, -37.5])
        cov = np.diag([0.1, 1e-4, 1.0])
        se = threshold_params(names, beta, cov)["dG_min_se"]
        draws = np.random.default_rng(1).multivariate_normal(beta, cov, 200000)
        emp = np.std(-draws[:, 0] / draws[:, 1])
        self.assertAlmostEqual(se / emp, 1.0, delta=0.05)


class TestFitAxis(unittest.TestCase):
    def test_statuses_never_crash(self):
        df = simulate(8, seed=4)
        self.assertEqual(fit_axis(df.iloc[0:0], ModelSpec()).status, "no_data")
        self.assertEqual(fit_axis(df.assign(stimulated=0), ModelSpec()).status, "no_stimulation")
        self.assertEqual(fit_axis(df.assign(stimulated=1), ModelSpec()).status, "all_stimulation")
        f = fit_axis(df, ModelSpec(covariates=("age", "sex", "bmi"), random_intercept=True))
        self.assertTrue(f.ok)

    def test_population_fit_recovers_truth(self):
        f = fit_axis(simulate(60, seed=5), ModelSpec())
        t = f.thresholds()
        self.assertAlmostEqual(t["dG_min"], 30, delta=4 * t["dG_min_se"])
        self.assertAlmostEqual(t["SR_min"], 250, delta=4 * t["SR_min_se"])

    def test_predict_is_monotone_in_gradient(self):
        df = simulate(20, seed=6)
        f = fit_axis(df, ModelSpec())
        grid = df.iloc[:1].loc[df.index[:1].repeat(5)].assign(gradient_mTm=[10, 40, 80, 120, 160])
        p = f.predict_proba(grid)
        self.assertTrue(np.all(np.diff(p) > 0))

    def test_never_stimulated_subject_is_flagged_not_dropped(self):
        df = simulate(10, seed=7)
        df = pd.concat([df, df[df.subject == "S000"].assign(subject="S_none", stimulated=0)])
        f = fit_axis(df, ModelSpec())
        self.assertTrue(any("never stimulated" in x for x in f.flags))
        self.assertEqual(f.n_subjects, 11)


class TestMixed(unittest.TestCase):
    def test_marginal_likelihood_matches_numerical_integration(self):
        rng = np.random.default_rng(0)
        S, n_per = 4, 6
        sid = np.repeat(np.arange(S), n_per)
        X = np.column_stack([np.ones(S * n_per), rng.uniform(-1, 1, S * n_per)])
        y = (rng.random(S * n_per) < 0.5).astype(float)
        beta, sigma = np.array([0.3, 1.1]), 0.9
        z, w = np.polynomial.hermite.hermgauss(25)
        mine = -_neg_marginal_ll(np.append(beta, np.log(sigma)), X, y, sid, S, z, w, 1e12, np.array([1]))
        exact = 0.0
        for s in range(S):
            m = sid == s
            f = lambda u: np.exp(np.sum(y[m] * (X[m] @ beta + u) - np.logaddexp(0, X[m] @ beta + u))) \
                * np.exp(-0.5 * (u / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
            exact += np.log(quad(f, -12, 12)[0])
        self.assertAlmostEqual(mine, exact, places=6)

    def test_recovers_sigma_and_fixed_effects(self):
        tr = Truth(sigma_u=0.8)
        f = fit_axis(simulate(60, truth=tr, seed=11), ModelSpec(random_intercept=True))
        self.assertTrue(f.ok)
        self.assertAlmostEqual(f.sigma, 0.8, delta=0.3)
        t = f.thresholds()
        self.assertAlmostEqual(t["dG_min"], 30, delta=5 * t["dG_min_se"])
        self.assertGreater(f.lrt_sigma, 3.84)                       # random effect detected
        self.assertEqual(set(f.u), set(f"S{i:03d}" for i in range(60)))

    def test_no_random_effect_gives_small_sigma(self):
        f = fit_axis(simulate(40, truth=Truth(sigma_u=0.0), seed=12), ModelSpec(random_intercept=True))
        self.assertLess(f.sigma, 0.45)

    def test_subject_lines_follow_random_intercepts(self):
        tr = Truth(sigma_u=1.0)
        df = simulate(60, truth=tr, seed=13)
        f = fit_axis(df, ModelSpec(random_intercept=True))
        true_u = df.drop_duplicates("subject").set_index("subject")["true_u"]
        est_u = pd.Series(f.u)
        self.assertGreater(np.corrcoef(true_u.loc[est_u.index], est_u)[0, 1], 0.7)


class TestSynthetic(unittest.TestCase):
    def test_adaptive_levels_depend_on_answers(self):
        df = simulate(5, seed=1)
        s = df[(df.subject == "S000") & (df.tau_us == 120)]
        g, y = s["gradient_mTm"].to_numpy(), s["stimulated"].to_numpy()
        moves = np.sign(np.diff(g))
        self.assertTrue(np.all(moves[y[:-1] == 1] <= 0) and np.all(moves[y[:-1] == 0] >= 0))

    def test_truth_betas_give_true_probabilities(self):
        tr = Truth()
        b = tr.betas(ModelSpec(), ["const", "G", "tau"])
        self.assertAlmostEqual(expit(b @ [1, 60.0, 0.12]), 0.5)      # G50(120us) = 30 + 250*0.12 = 60


if __name__ == "__main__":
    unittest.main()
