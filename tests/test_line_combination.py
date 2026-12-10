"""Line combination between subjects (rheobase / chronaxie): known ratios recovered, the true rule wins, edge cases."""
import unittest

import numpy as np
import pandas as pd

from pns_glm.line_combination import (RULES, combine, line_combination_analysis, line_parameters, line_value)

TAUS = (120.0, 250.0, 370.0, 500.0)
# reference subject: (rheobase mT/m, chronaxie us) per axis
REF = {"X": (30.0, 120.0), "Y": (50.0, 300.0), "Z": (60.0, 250.0),
       "X+Y": (35.0, 150.0), "X+Z": (40.0, 180.0), "Y+Z": (45.0, 200.0)}


def gm(a, b):
    return float(np.sqrt(a * b))


def make_sessions(ratios, taus=TAUS, drop=(), ref_taus=None):
    """Reference R with the lines of REF; target T with rheobase x rR and chronaxie x rc per axis.
    ratios {axis: (rR, rc)}; drop {(subject, axis, tau)}; ref_taus {axis: taus} overrides the reference's rise times."""
    rows = []
    for a, (R, c) in REF.items():
        for s, (rR, rc) in (("R", (1.0, 1.0)), ("T", ratios[a])):
            ts = (ref_taus or {}).get(a, taus) if s == "R" else taus
            for t in ts:
                if (s, a, t) not in drop:
                    rows.append((s, a, t, "ok", float(line_value(R * rR, c * rc, t)), np.nan, np.nan))
    return pd.DataFrame(rows, columns=["subject", "axis", "tau_us", "status", "G50", "bracket_lo", "bracket_hi"])


def singles(rX=(1.3, 0.8), rY=(0.9, 1.5), rZ=(1.1, 1.2)):
    return {"X": rX, "Y": rY, "Z": rZ}


def with_combined(single, rule):
    """Apply `rule` to the single-axis ratios to build the TRUE combined-axis ratios of the target."""
    out = dict(single)
    for t, (a1, a2) in (("X+Y", ("X", "Y")), ("X+Z", ("X", "Z")), ("Y+Z", ("Y", "Z"))):
        out[t] = combine(rule, [single[a1][0], single[a2][0]], [single[a1][1], single[a2][1]])
    return out


class TestLines(unittest.TestCase):
    def test_rheobase_and_chronaxie_recovered(self):
        p = line_parameters(TAUS, [line_value(30, 120, t) for t in TAUS])
        self.assertEqual(p["status"], "ok")
        self.assertAlmostEqual(p["rheobase_mTm"], 30.0)
        self.assertAlmostEqual(p["chronaxie_us"], 120.0)
        self.assertAlmostEqual(p["slope_mTm_per_us"], 30 / 120)          # b = R / c
        self.assertEqual((p["tau_min_us"], p["tau_max_us"]), (120.0, 500.0))

    def test_line_edge_cases(self):
        self.assertEqual(line_parameters([120], [60])["status"], "too_few_rise_times")
        self.assertEqual(line_parameters([], [])["status"], "too_few_rise_times")
        neg = line_parameters([120, 250], [10, 80])                        # intercept < 0
        self.assertEqual(neg["status"], "not_physiological")
        self.assertTrue(np.isnan(neg["chronaxie_us"]))
        self.assertEqual(line_parameters([120, 250], [80, 60])["status"], "not_physiological")   # slope < 0

    def test_equation_written_in_the_gui(self):
        # G50(tau) = R (1 + tau / c) = a + b tau with a = R, b = R / c
        R, c, t = 40.0, 200.0, 250.0
        self.assertAlmostEqual(float(line_value(R, c, t)), 40 + (40 / 200) * 250)


class TestRules(unittest.TestCase):
    def test_combine(self):
        R, C = [1.2, 0.8], [2.0, 0.5]
        self.assertEqual(combine("no_change", R, C), (1.0, 1.0))
        self.assertEqual(combine("axis_1", R, C), (1.2, 2.0))
        self.assertEqual(combine("axis_2", R, C), (0.8, 0.5))
        self.assertAlmostEqual(combine("geometric_mean", R, C)[0], gm(1.2, 0.8))
        self.assertAlmostEqual(combine("geometric_mean", R, C)[1], 1.0)
        self.assertAlmostEqual(combine("arithmetic_mean", R, C)[1], 1.25)
        self.assertEqual(combine("smallest", R, C), (0.8, 0.5))
        self.assertEqual(combine("largest", R, C), (1.2, 2.0))
        self.assertEqual(combine("rheobase_only", R, C)[1], 1.0)
        self.assertEqual(combine("chronaxie_only", R, C)[0], 1.0)
        with self.assertRaises(ValueError):
            combine("nope", R, C)


class TestAnalysis(unittest.TestCase):
    def test_ratios_recovered_and_inverse_for_the_reverse_pair(self):
        res = line_combination_analysis(make_sessions(with_combined(singles(), "geometric_mean")))
        r = res["ratios"].set_index(["reference", "axis"])
        self.assertAlmostEqual(r.loc[("R", "X"), "ratio_rheobase"], 1.3)
        self.assertAlmostEqual(r.loc[("R", "Y"), "ratio_chronaxie"], 1.5)
        self.assertAlmostEqual(r.loc[("T", "X"), "ratio_rheobase"], 1 / 1.3)
        self.assertTrue((res["ratios"]["status"] == "ok").all())

    def test_largest_one_way_is_smallest_the_other_way(self):
        e = line_combination_analysis(make_sessions(with_combined(singles(), "largest")))["errors"]
        e = e[e["status"] == "ok"].set_index(["reference", "rule"])["prediction_error_pct"]
        self.assertTrue((e[("R", "largest")] < 1e-6).all())       # T = R x largest ratios
        self.assertTrue((e[("T", "smallest")] < 1e-6).all())      # so R = T x smallest of the inverse ratios
        self.assertTrue((e[("T", "largest")] > 1).all())

    def test_the_true_rule_wins(self):
        for rule in ("geometric_mean", "axis_1", "rheobase_only", "chronaxie_only"):
            res = line_combination_analysis(make_sessions(with_combined(singles(), rule)))
            e = res["errors"]
            ok = e[e["status"] == "ok"]
            mine = ok[ok["rule"] == rule]
            self.assertTrue((mine["prediction_error_pct"] < 1e-6).all(), rule)        # exact on noise-free data
            best = res["summary"].query("combined_axis == 'all'").iloc[0]
            self.assertAlmostEqual(best["mean_error_pct"], 0.0, places=6)
            self.assertEqual(len(mine), 6)                                             # 2 pairs x 3 combined axes
            # predicted rheobase / chronaxie equal the target's observed ones
            np.testing.assert_allclose(mine["predicted_rheobase_mTm"], mine["observed_rheobase_mTm"])
            np.testing.assert_allclose(mine["predicted_chronaxie_us"], mine["observed_chronaxie_us"])

    def test_every_rule_reported(self):
        e = line_combination_analysis(make_sessions(with_combined(singles(), "geometric_mean")))["errors"]
        self.assertEqual(set(e["rule"]), set(RULES))
        self.assertEqual(set(e.query("rule == 'axis_1' and combined_axis == 'Y+Z'")["axes_used"]), {"Y"})


class TestEdgeCases(unittest.TestCase):
    def test_missing_single_axis(self):
        s = make_sessions(with_combined(singles(), "geometric_mean"))
        s = s[~((s["subject"] == "T") & (s["axis"] == "Y"))]
        res = line_combination_analysis(s)
        e = res["errors"].set_index(["reference", "combined_axis", "rule"])["status"]
        self.assertEqual(e[("R", "X+Y", "geometric_mean")], "missing_ratio")
        self.assertEqual(e[("R", "X+Y", "no_change")], "ok")                  # needs no ratio
        self.assertEqual(e[("R", "X+Z", "geometric_mean")], "ok")              # Y not involved
        st = res["ratios"].set_index(["reference", "axis"])["status"]
        self.assertEqual(st[("R", "Y")], "no_line_target")
        self.assertEqual(st[("T", "Y")], "no_line_reference")

    def test_single_rise_time_and_non_physiological_line(self):
        s = make_sessions(with_combined(singles(), "geometric_mean"), ref_taus={"X+Y": (250.0,)})
        res = line_combination_analysis(s)
        e = res["errors"].set_index(["reference", "combined_axis", "rule"])["status"]
        self.assertEqual(e[("R", "X+Y", "geometric_mean")], "no_reference_line")
        lines = res["lines"].set_index(["subject", "axis"])["status"]
        self.assertEqual(lines[("R", "X+Y")], "too_few_rise_times")
        bad = s.copy()                                                         # target X: negative intercept
        m = (bad["subject"] == "T") & (bad["axis"] == "X")
        bad.loc[m, "G50"] = 0.5 * bad.loc[m, "tau_us"] - 20
        r2 = line_combination_analysis(bad)
        self.assertEqual(r2["lines"].set_index(["subject", "axis"])["status"][("T", "X")], "not_physiological")
        self.assertEqual(r2["ratios"].set_index(["reference", "axis"])["status"][("R", "X")], "no_line_target")

    def test_reference_line_never_extrapolated(self):
        s = make_sessions(with_combined(singles(), "geometric_mean"), ref_taus={"X+Z": (370.0, 500.0)})
        p = line_combination_analysis(s)["predictions"].query("reference == 'R' and combined_axis == 'X+Z'")
        self.assertEqual(sorted(set(p["tau_us"])), [370.0, 500.0])             # 120 and 250 are outside its range
        s2 = make_sessions(with_combined(singles(), "geometric_mean"), ref_taus={"X+Z": (600.0, 700.0)})
        e = line_combination_analysis(s2)["errors"].set_index(["reference", "combined_axis", "rule"])["status"]
        self.assertEqual(e[("R", "X+Z", "no_change")], "no_matched_point")

    def test_no_pair_and_empty(self):
        one = make_sessions(with_combined(singles(), "geometric_mean"))
        res = line_combination_analysis(one, subjects=["R"])
        self.assertEqual(res["pairs"], [])
        self.assertTrue(res["errors"].empty and res["summary"].empty)
        empty = line_combination_analysis(pd.DataFrame())
        self.assertTrue(empty["lines"].empty and empty["errors"].empty)

    def test_separated_sessions_use_the_bracket_midpoint(self):
        s = make_sessions(with_combined(singles(), "geometric_mean"))
        i = s.index[(s["subject"] == "R") & (s["axis"] == "X") & (s["tau_us"] == 250.0)][0]
        g = s.at[i, "G50"]
        s.loc[i, ["status", "G50", "bracket_lo", "bracket_hi"]] = ["separated", 999.0, g - 2, g + 2]
        lines = line_combination_analysis(s)["lines"].set_index(["subject", "axis"])
        self.assertAlmostEqual(lines.loc[("R", "X"), "rheobase_mTm"], 30.0)    # midpoint = g, not the 999 G50


class TestOutputs(unittest.TestCase):
    def test_options(self):
        from pns_glm.line_combination import line_combination_options
        o = line_combination_options({"line_combination": {"reference": "R", "targets": ["X+Y"]}})
        self.assertEqual((o["reference"], o["targets"]), ("R", ("X+Y",)))
        self.assertEqual(line_combination_options(None)["reference"], "each")
        with self.assertRaises(ValueError):
            line_combination_options({"line_combination": {"rules_shown": ["best_axis"]}})
        with self.assertRaises(ValueError):
            line_combination_options({"line_combination": {"separated_value": "max"}})

    def test_readable_tables(self):
        from pns_glm.line_combination import readable_tables
        s = make_sessions(with_combined(singles(), "geometric_mean"))
        res = line_combination_analysis(s)
        t = readable_tables(res)
        self.assertEqual(t["lines"].loc[t["lines"]["Subject"] == "R", "X"].iloc[0], "R 30.0, c 120 (4)")
        self.assertEqual(t["ratios"].loc[t["ratios"]["Reference -> target"] == "R -> T", "Y"].iloc[0], "0.90 / 1.50")
        xy = t["errors"]["X+Y"]
        obs = combine("geometric_mean", [1.3, 0.9], [0.8, 1.5])
        self.assertEqual(xy.iloc[0]["R -> T"], f"{obs[0]:.2f} / {obs[1]:.2f}")        # observed ratios row
        self.assertIn("Ratios of the first component axis (X for X+Y)", list(xy["Rule"]))
        self.assertIn("Ratios of the first component axis (Y for Y+Z)", list(t["errors"]["Y+Z"]["Rule"]))
        self.assertEqual(xy.loc[xy["Rule"] == RULES["geometric_mean"], "R -> T"].iloc[0], "0.0")

    def test_equations_match_the_code(self):
        from pns_glm.line_combination import EQUATIONS
        names = [n for n, _ in EQUATIONS]
        self.assertEqual(len(names), 5)
        # the predicted-line equation, computed by hand, equals the code on a fictitious example
        R_ref, c_ref, rR, rc, tau = 40.0, 200.0, 1.15, 0.95, 250.0
        by_hand = (rR * R_ref) * (1 + tau / (rc * c_ref))
        self.assertAlmostEqual(float(line_value(rR * R_ref, rc * c_ref, tau)), by_hand)
        from pns_glm.thresholds import metrics
        G, P = np.array([100.0, 120.0]), np.array([110.0, 108.0])
        self.assertAlmostEqual(metrics(G, P)["rel_err_pct"], 100 * (np.exp(np.sqrt(np.mean(np.log(P / G) ** 2))) - 1))


if __name__ == "__main__":
    unittest.main()
