"""Axis scaling between subjects: data helpers kept from the previous version (the method itself is tested in step 2)."""
import unittest

import numpy as np
import pandas as pd
from scipy import optimize

from pns_glm.axes import axis_vector, components, line_values, straight_line, target_axes
from pns_glm.scaling import (log_factor, metrics, perturb_thresholds, scaling_options, session_thresholds,
                             unusable_sessions)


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
        from pns_glm.scaling import extend_line
        e = extend_line(dict(tau_us=[120, 370], mTm=[60, 110]), 600)             # slope 0.2, G(0) = 36
        self.assertEqual(e['tau_us'].tolist(), [0.0, 600.0])
        self.assertAlmostEqual(e['mTm'][0], 36.0); self.assertAlmostEqual(e['mTm'][1], 156.0)


class TestErrors(unittest.TestCase):
    def test_log_factor_is_least_squares_on_logs(self):
        rng = np.random.default_rng(3)
        B = rng.uniform(50, 200, 7)
        G = 1.3 * B * np.exp(rng.normal(0, 0.05, 7))
        lf = log_factor(G, B)
        num = optimize.minimize_scalar(lambda x: np.sum((np.log(G) - x - np.log(B)) ** 2)).x
        self.assertAlmostEqual(lf, num, places=6)
        self.assertAlmostEqual(np.exp(lf), np.exp(np.mean(np.log(G / B))))     # geometric mean of the ratios
        self.assertAlmostEqual(np.exp(log_factor([100, np.nan, 50, -1], [50, 10, 25, 10])), 2.0)
        self.assertTrue(np.isnan(log_factor([], [])))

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

    def test_options(self):
        self.assertEqual(scaling_options(None)["reference"], "each")
        o = scaling_options({"scaling": {"reference": "subj_001", "interpolate": False, "targets": ["X+Y"]}})
        self.assertEqual((o["reference"], o["interpolate"], o["targets"]), ("subj_001", False, ("X+Y",)))
        with self.assertRaises(ValueError):
            scaling_options({"scaling": {"separated_value": "other"}})


# ---------------------------------------------------------------------------------- method (step 2)
TAUS = (120.0, 250.0, 370.0)
REF_LINES = {"X": (60, 0.10), "Y": (70, 0.10), "Z": (50, 0.12), "X+Y": (85, 0.10), "X+Z": (75, 0.11), "Y+Z": (80, 0.09)}


def make_sessions(target_factor, taus=TAUS, noise=0.0, seed=0, drop=()):
    """Reference R with known curves; target T = R x factor of each axis. `target_factor` {axis: factor};
    `drop` = {(subject, axis, tau)} sessions not measured."""
    rng = np.random.default_rng(seed)
    rows = []
    for a, (g0, slope) in REF_LINES.items():
        for t in taus:
            g = g0 * (1 + slope * t / 100)
            for s, k in (("R", 1.0), ("T", target_factor[a])):
                if (s, a, t) not in drop:
                    rows.append((s, a, t, "ok", g * k * np.exp(rng.normal(0, noise)), np.nan, np.nan))
    return pd.DataFrame(rows, columns=["subject", "axis", "tau_us", "status", "G50", "bracket_lo", "bracket_hi"])


def truth(kx, ky, kz, xy, xz, yz):
    """Single-axis factors and the combined factors actually applied to the target."""
    return {"X": kx, "Y": ky, "Z": kz, "X+Y": xy, "X+Z": xz, "Y+Z": yz}


class TestPairs(unittest.TestCase):
    def test_reference_pairs(self):
        from pns_glm.scaling import reference_pairs
        self.assertEqual(reference_pairs(["b", "a"]), [("a", "b"), ("b", "a")])
        self.assertEqual(reference_pairs(["a", "b", "c"], "b"), [("b", "a"), ("b", "c")])
        self.assertEqual(reference_pairs(["a", "b"], "zz"), [])                  # reference not in the data
        self.assertEqual(reference_pairs(["a"]), [])                             # one subject: no pair

    def test_matched_points_interpolates_the_reference_only_inside_its_range(self):
        from pns_glm.scaling import matched_points
        s = make_sessions(truth(1.2, 1, 1, 1, 1, 1), drop={("R", "X", 250.0)})
        thr = session_thresholds(s)
        m = matched_points(thr, "R", "T", "X")
        self.assertEqual(m["tau_us"].tolist(), [120.0, 250.0, 370.0])
        self.assertEqual(m["reference_interpolated"].tolist(), [False, True, False])
        self.assertEqual(len(matched_points(thr, "R", "T", "X", interpolate=False)), 2)
        s2 = make_sessions(truth(1.2, 1, 1, 1, 1, 1), drop={("R", "X", 370.0)})
        self.assertEqual(matched_points(session_thresholds(s2), "R", "T", "X")["tau_us"].tolist(), [120.0, 250.0])
        self.assertTrue(matched_points(thr, "R", "T", "W").empty)


class TestFactorsAndRules(unittest.TestCase):
    def test_single_axis_factors_recovered_and_inverse_for_the_reverse_pair(self):
        from pns_glm.scaling import single_axis_factors
        thr = session_thresholds(make_sessions(truth(1.2, 1.1, 0.9, 1, 1, 1)))
        f = single_axis_factors(thr, [("R", "T"), ("T", "R")])
        rt = f[f.reference == "R"].set_index("axis")["scale_factor"]
        tr = f[f.reference == "T"].set_index("axis")["scale_factor"]
        for a, k in (("X", 1.2), ("Y", 1.1), ("Z", 0.9)):
            self.assertAlmostEqual(rt[a], k)
            self.assertAlmostEqual(tr[a], 1 / k)
        self.assertTrue((f["n_rise_times"] == 3).all() and (f["status"] == "ok").all())

    def test_noisy_factor_close_to_truth(self):
        from pns_glm.scaling import single_axis_factors
        thr = session_thresholds(make_sessions(truth(1.3, 1, 1, 1, 1, 1), taus=tuple(range(100, 600, 25)),
                                               noise=0.03, seed=4))
        k = single_axis_factors(thr, [("R", "T")], axes=("X",))["scale_factor"].iloc[0]
        self.assertAlmostEqual(k, 1.3, delta=0.03)

    def test_combined_factor_rules(self):
        from pns_glm.scaling import combined_factor, rules_for
        f = {"X": 1.2, "Y": 1.1}
        self.assertAlmostEqual(combined_factor("geometric_mean", f, ["X", "Y"]), np.sqrt(1.32))
        self.assertAlmostEqual(combined_factor("arithmetic_mean", f, ["X", "Y"]), 1.15)
        self.assertEqual(combined_factor("smallest", f, ["X", "Y"]), 1.1)
        self.assertEqual(combined_factor("largest", f, ["X", "Y"]), 1.2)
        self.assertEqual(combined_factor("factor_Y", f, ["X", "Y"]), 1.1)
        self.assertEqual(combined_factor("no_scaling", {}, ["X", "Y"]), 1.0)
        self.assertTrue(np.isnan(combined_factor("geometric_mean", {"X": 1.2}, ["X", "Y"])))
        self.assertNotIn("factor_Z", rules_for("X+Y"))
        self.assertIn("factor_Z", rules_for("X+Y+Z"))
        with self.assertRaises(ValueError):
            combined_factor("other", f, ["X", "Y"])

    def test_worked_example_of_step_0(self):
        """Made-up example used to explain the method: X 60/80 -> 72/96, Y 70/90 -> 77/99, X+Y 85/110 -> 100/125."""
        from pns_glm.scaling import rule_errors
        rows = [("R", "X", 120, 60), ("R", "X", 250, 80), ("R", "Y", 120, 70), ("R", "Y", 250, 90),
                ("R", "X+Y", 120, 85), ("R", "X+Y", 250, 110), ("T", "X", 120, 72), ("T", "X", 250, 96),
                ("T", "Y", 120, 77), ("T", "Y", 250, 99), ("T", "X+Y", 120, 100), ("T", "X+Y", 250, 125)]
        s = pd.DataFrame([(a, b, float(c), "ok", float(d)) for a, b, c, d in rows],
                         columns=["subject", "axis", "tau_us", "status", "G50"])
        err, pred = rule_errors(session_thresholds(s), [("R", "T")], targets=("X+Y",))
        p = pred[pred.rule == "geometric_mean"].set_index("tau_us")
        self.assertAlmostEqual(p.loc[120, "predicted_mTm"], np.sqrt(1.32) * 85)
        self.assertAlmostEqual(p.loc[120, "error_pct"], 100 * (np.sqrt(1.32) * 85 / 100 - 1))   # -2.3%
        e = err.set_index("rule")
        self.assertAlmostEqual(e.loc["no_scaling", "combined_factor"], 1.0)
        self.assertLess(e.loc["geometric_mean", "prediction_error_pct"], e.loc["factor_Y", "prediction_error_pct"])
        self.assertLess(e.loc["geometric_mean", "prediction_error_pct"], e.loc["no_scaling", "prediction_error_pct"])
        self.assertAlmostEqual(e.loc["geometric_mean", "observed_factor"], np.sqrt(100 / 85 * 125 / 110))
        self.assertEqual(e.loc["best_axis", "status"], "not_learnable")          # no other combined axis here


class TestRuleErrors(unittest.TestCase):
    def test_true_rule_has_zero_error_and_wins(self):
        from pns_glm.scaling import scaling_analysis
        kx, ky, kz = 1.2, 1.1, 0.9
        geo = lambda a, b: np.sqrt(a * b)
        s = make_sessions(truth(kx, ky, kz, geo(kx, ky), geo(kx, kz), geo(ky, kz)))
        r = scaling_analysis(s, {"reference": "R"})
        e = r["errors"]
        self.assertTrue(np.allclose(e[e.rule == "geometric_mean"]["prediction_error_pct"], 0.0, atol=1e-9))
        other = e[(e.rule != "geometric_mean") & (e.status == "ok")]["prediction_error_pct"]
        self.assertTrue((other > 1e-6).all())          # arithmetic mean is close (1.15 vs 1.149) but not exact
        top = r["summary"][(r["summary"].combined_axis == "all") & (r["summary"]["rank"] == 1)]
        self.assertEqual(top["rule"].tolist(), ["geometric_mean"])
        self.assertEqual(int(top["n_wins"].iloc[0]), 3)
        self.assertEqual(r["pairs"], [("R", "T")])

    def test_factor_of_one_axis_and_best_axis_rule(self):
        from pns_glm.scaling import scaling_analysis
        kx, ky, kz = 1.3, 1.0, 0.8
        s = make_sessions(truth(kx, ky, kz, ky, kz, ky))           # X+Y = factor Y, X+Z = factor Z, Y+Z = factor Y
        e = scaling_analysis(s, {"reference": "R"})["errors"].set_index(["combined_axis", "rule"])
        self.assertAlmostEqual(e.loc[("X+Y", "factor_Y"), "prediction_error_pct"], 0.0, places=9)
        # X+Y: X is scored on X+Z (truth = Z: error), Y on Y+Z (truth = Y: exact) -> Y is chosen
        self.assertEqual(e.loc[("X+Y", "best_axis"), "chosen_axis"], "Y")
        self.assertAlmostEqual(e.loc[("X+Y", "best_axis"), "prediction_error_pct"], 0.0, places=9)
        self.assertAlmostEqual(e.loc[("X+Y", "best_axis"), "observed_factor"], ky)

    def test_readable_tables(self):
        from pns_glm.scaling import readable_tables, scaling_analysis
        r = scaling_analysis(make_sessions(truth(1.2, 1.1, 0.9, 1.15, 1.0, 1.0)))
        t = readable_tables(r)
        self.assertEqual(t["factors"]["Reference -> target"].tolist(), ["R -> T", "T -> R"])
        self.assertEqual(t["factors"].loc[0, "X"], "1.20 (3)")
        xy = t["errors"]["X+Y"]
        self.assertTrue(xy.loc[0, "Rule"].startswith("Observed factor on X+Y"))
        self.assertIn("Factor of Y", xy["Rule"].tolist())
        self.assertNotIn("Factor of Z", xy["Rule"].tolist())
        self.assertEqual(readable_tables(scaling_analysis(pd.DataFrame(columns=["subject", "axis", "tau_us", "status",
                                                                                "G50"])))["errors"], {})

    def test_each_reference_in_turn(self):
        from pns_glm.scaling import scaling_analysis
        r = scaling_analysis(make_sessions(truth(1.2, 1.1, 0.9, 1.15, 1.0, 1.0)))
        self.assertEqual(r["pairs"], [("R", "T"), ("T", "R")])
        self.assertEqual(set(r["errors"]["reference"]), {"R", "T"})

    def test_edge_cases_do_not_crash(self):
        from pns_glm.scaling import scaling_analysis
        # target never measured on Y: factor missing -> rules that need Y are flagged, others still run
        s = make_sessions(truth(1.2, 1.1, 0.9, 1.1, 1.0, 1.0), drop={("T", "Y", t) for t in TAUS})
        r = scaling_analysis(s, {"reference": "R"})
        f = r["factors"].set_index("axis")
        self.assertEqual(f.loc["Y", "status"], "no_data_target")
        e = r["errors"].set_index(["combined_axis", "rule"])
        self.assertEqual(e.loc[("X+Y", "geometric_mean"), "status"], "missing_factor")
        self.assertEqual(e.loc[("X+Y", "factor_X"), "status"], "ok")
        # one rise time only
        one = scaling_analysis(make_sessions(truth(1.2, 1.1, 0.9, 1, 1, 1), taus=(250.0,)), {"reference": "R"})
        self.assertTrue((one["factors"]["n_rise_times"] == 1).all())
        self.assertTrue((one["errors"][one["errors"].status == "ok"]["n_points"] == 1).all())
        # combined axis missing in the reference
        s3 = make_sessions(truth(1, 1, 1, 1, 1, 1), drop={("R", "X+Z", t) for t in TAUS})
        e3 = scaling_analysis(s3, {"reference": "R"})["errors"]
        self.assertTrue((e3[e3.combined_axis == "X+Z"]["status"] == "no_matched_point").all())
        # one subject, unknown reference, no session at all, censored sessions
        self.assertTrue(scaling_analysis(make_sessions(truth(1, 1, 1, 1, 1, 1)).query("subject == 'R'"))["errors"].empty)
        self.assertEqual(scaling_analysis(make_sessions(truth(1, 1, 1, 1, 1, 1)), {"reference": "nobody"})["pairs"], [])
        empty = scaling_analysis(pd.DataFrame(columns=["subject", "axis", "tau_us", "status", "G50"]))
        self.assertTrue(empty["errors"].empty and empty["summary"].empty and empty["factors"].empty)
        s4 = make_sessions(truth(1.2, 1, 1, 1, 1, 1))
        s4.loc[(s4.subject == "T") & (s4.axis == "X") & (s4.tau_us == 370.0), ["status", "G50"]] = ["no_stimulation", np.nan]
        r4 = scaling_analysis(s4, {"reference": "R"})
        self.assertEqual(r4["factors"].set_index("axis").loc["X", "n_rise_times"], 2)
        self.assertEqual(r4["unusable"]["status"].tolist(), ["no_stimulation"])


# ---------------------------------------------------------------------------------- uncertainty (step 4)
class TestUncertainty(unittest.TestCase):
    @staticmethod
    def with_ci(s, rel=0.05):
        """Give every ok session a profile-likelihood-like interval of +-rel on the log scale."""
        s = s.copy()
        s["G50_lo"], s["G50_hi"] = s["G50"] * np.exp(-rel), s["G50"] * np.exp(rel)
        return s

    def test_main_values_identical_before_and_after_bootstrap(self):
        from pns_glm.scaling import scaling_analysis, scaling_uncertainty, with_intervals
        s = self.with_ci(make_sessions(truth(1.2, 1.1, 0.9, 1.3, 1.0, 0.95), noise=0.02, seed=1))
        r = scaling_analysis(s)
        snap = {k: r[k].copy() for k in ("factors", "errors", "summary", "predictions")}
        b = with_intervals(r, scaling_uncertainty(r, n_boot=40, seed=2))
        for k in ("factors", "errors", "summary"):
            self.assertTrue(b[k][snap[k].columns].equals(snap[k].reset_index(drop=True)), k)   # same values, same order
            self.assertTrue(r[k].equals(snap[k]), k)                                           # input untouched
        self.assertTrue(b["predictions"].equals(snap["predictions"]))
        self.assertIn("factor_lo", b["factors"].columns)
        self.assertIn("error_hi", b["errors"].columns)
        self.assertIn("mean_error_lo", b["summary"].columns)
        self.assertEqual(b["bootstrap"]["n_boot"], 40)

    def test_intervals_cover_the_value_and_vanish_without_uncertainty(self):
        from pns_glm.scaling import scaling_analysis, scaling_uncertainty, with_intervals
        s = self.with_ci(make_sessions(truth(1.2, 1.1, 0.9, 1.3, 1.0, 0.95)))
        b = with_intervals(r := scaling_analysis(s, {"reference": "R"}), scaling_uncertainty(r, n_boot=200, seed=0))
        f = b["factors"]
        self.assertTrue(((f["factor_lo"] < f["scale_factor"]) & (f["scale_factor"] < f["factor_hi"])).all())
        self.assertTrue((f["n_boot_ok"] == 200).all())
        # each factor is a ratio of 3 pairs of thresholds with log sd 0.05/1.96: 95% interval width ~ 2*1.96*0.05*sqrt(2/3)
        w = np.log(f["factor_hi"] / f["factor_lo"])
        self.assertTrue(np.allclose(w, 2 * 0.05 * np.sqrt(2 / 3), rtol=0.3))
        fixed = scaling_analysis(make_sessions(truth(1.2, 1.1, 0.9, 1.3, 1.0, 0.95)), {"reference": "R"})
        u = scaling_uncertainty(fixed, n_boot=20)                     # no interval and no bracket: nothing varies
        self.assertTrue(np.allclose(u["factors"]["factor_lo"], u["factors"]["factor_hi"]))

    def test_separated_sessions_vary_inside_their_bracket(self):
        from pns_glm.scaling import scaling_analysis, scaling_uncertainty
        s = make_sessions(truth(1.2, 1.1, 0.9, 1.3, 1.0, 0.95))
        sel = (s.subject == "T") & (s.axis == "X")
        s.loc[sel, "status"] = "separated"
        s.loc[sel, "bracket_lo"], s.loc[sel, "bracket_hi"] = s.loc[sel, "G50"] * 0.95, s.loc[sel, "G50"] * 1.05
        u = scaling_uncertainty(scaling_analysis(s, {"reference": "R"}), n_boot=100, seed=1)
        fx = u["factors"].set_index("axis").loc["X"]
        self.assertTrue(1.2 * 0.95 <= fx["factor_lo"] < fx["factor_hi"] <= 1.2 * 1.05)
        fy = u["factors"].set_index("axis").loc["Y"]
        self.assertAlmostEqual(fy["factor_lo"], fy["factor_hi"])

    def test_no_pair_and_no_interval(self):
        from pns_glm.scaling import readable_tables, scaling_analysis, scaling_uncertainty, with_intervals
        r = scaling_analysis(make_sessions(truth(1, 1, 1, 1, 1, 1)), {"reference": "nobody"})
        u = scaling_uncertainty(r, n_boot=10)
        self.assertTrue(u["factors"].empty and u["errors"].empty and u["summary"].empty)
        self.assertIs(with_intervals(r, None)["factors"], r["factors"])
        r2 = scaling_analysis(self.with_ci(make_sessions(truth(1.2, 1, 1, 1, 1, 1))), {"reference": "R"})
        t = readable_tables(with_intervals(r2, scaling_uncertainty(r2, n_boot=30)))
        self.assertRegex(t["factors"].loc[0, "X"], r"^1\.20 \[\d\.\d\d-\d\.\d\d\] \(3\)$")


if __name__ == "__main__":
    unittest.main()
