"""GUI back-end tests (no Dash / Plotly needed)."""
import json
import unittest
import zipfile
import io

from pns_glm.gui.state import Dataset, make_selection
from pns_glm.synthetic import Truth, simulate

BASE = dict(axis="X", subjects=[], sexes=["F", "M"], age_range=(0, 100), covariates=["age"], interactions=True,
            model="glm", penalty="firth", age=35, sex="F", bmi=24)


class TestGuiState(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = Dataset(pulses=simulate(n_subjects=10, axes=("X", "Y"), truth=Truth(sigma_u=0.4), seed=5))

    def sel(self, **kw):
        return make_selection(self.ds, dict(BASE, **kw))

    def test_filters(self):
        self.assertEqual(len(self.sel().subjects), 10)
        self.assertEqual(len(self.sel(subjects=["S000", "S001"]).subjects), 2)
        n_f = self.ds.pulses.drop_duplicates("subject").query("sex == 'F'").shape[0]
        self.assertEqual(len(self.sel(sexes=["F"]).subjects), n_f)
        self.assertEqual(len(self.sel(sexes=[]).subjects), 0)          # nothing selected: empty, no crash

    def test_slider_change_does_not_refit(self):
        a, b = self.sel(age=25), self.sel(age=50)
        self.ds.line(a)
        n = len(self.ds._fits)
        r1, r2 = self.ds.line(a), self.ds.line(b)
        self.assertEqual(len(self.ds._fits), n)                          # same cached fit
        self.assertNotEqual(r1["params"]["dG_min_mTm"], r2["params"]["dG_min_mTm"])

    def test_covariate_value_ignored_when_not_in_model(self):
        self.assertEqual(self.sel(covariates=[], age=20).cov_key, self.sel(covariates=[], age=60).cov_key)

    def test_bootstrap_on_demand_and_staleness(self):
        s = self.sel(age=30)
        self.assertFalse(self.ds.line(s)["bootstrap"])
        self.ds.run_bootstrap(s, 25)
        r = self.ds.line(s)
        self.assertTrue(r["bootstrap"])
        self.assertIn("boot_lo", r["curve"].columns)
        moved = self.ds.line(self.sel(age=45))
        self.assertFalse(moved["bootstrap"])
        self.assertTrue(moved["boot_stale"])

    def test_mixed_and_export(self):
        s = self.sel(model="mixed", covariates=[])
        sc, sp = self.ds.subject_lines(s)
        self.assertIn("mixed", set(sc["method"]))
        z = zipfile.ZipFile(io.BytesIO(self.ds.export_bundle(s)))
        self.assertIn("model_parameters_betas.csv", z.namelist())
        self.assertEqual(json.loads(z.read("selection.json"))["mixed_model"], True)

    def test_axis_without_stimulation_does_not_crash(self):
        p = self.ds.pulses.copy()
        p.loc[p["axis"] == "Y", "stimulated"] = 0
        d = Dataset(pulses=p)
        s = make_selection(d, dict(BASE, axis="Y"))
        self.assertEqual(d.line(s)["fit"].status, "no_stimulation")


class TestGuiScaling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pns_glm.synthetic import simulate_geometry
        p = simulate_geometry(n_subjects=3, axes=("X", "Y", "Z", "X+Y", "Y+Z"), taus_us=(120, 250, 370), seed=3)
        p["sex"], p["age_years"], p["bmi"] = "F", 30.0, 24.0
        cls.ds = Dataset(pulses=p)
        cls.view = dict(subjects=[], sexes=["F", "M"], age_range=None, tab="scaling", scale_ref="each", scale_pair=None,
                        scale_targets=None, scale_rules=["no_scaling", "geometric_mean", "best_axis"],
                        scale_opts=["separated", "interpolate"], subj_view=None)

    def ss(self, **kw):
        from pns_glm.gui.state import ScaleSel
        base = dict(subjects=self.ds.select_subjects_any(), targets=self.ds.scaling_targets())
        return ScaleSel(**{**base, **kw})

    def test_result_and_cache_ignore_display_choices(self):
        self.assertEqual(self.ds.scaling_targets(), ("X+Y", "Y+Z"))
        a = self.ds.scaling(self.ss(rules=("no_scaling",), pair=("S000", "S001")))
        b = self.ds.scaling(self.ss(rules=("factor_X",), pair=("S001", "S000")))
        self.assertIs(a, b)                                            # changing what is drawn never recomputes
        self.assertEqual(len(a["pairs"]), 6)                           # 3 subjects, each reference in turn
        self.assertEqual(len(self.ds.scaling(self.ss(reference="S000"))["pairs"]), 2)

    def test_bootstrap_adds_intervals_only(self):
        s = self.ss(reference="S000")
        before, boot = self.ds.scaling_result(s)
        self.assertFalse(boot)
        self.ds.run_scaling_bootstrap(s, 20)
        after, boot = self.ds.scaling_result(s)
        self.assertTrue(boot)
        for k in ("factors", "errors", "summary"):
            self.assertTrue(after[k][before[k].columns].equals(before[k].reset_index(drop=True)), k)
        self.assertIn("factor_lo", after["factors"].columns)
        z = zipfile.ZipFile(io.BytesIO(self.ds.export_bundle(None, after)))
        for f in ("scaling_single_axis_factors.csv", "scaling_rule_errors.csv", "scaling_predictions.csv",
                  "scaling_rule_summary.csv", "scaling_unusable_sessions.csv", "selection.json"):
            self.assertIn(f, z.namelist())
        sel = make_selection(self.ds, dict(BASE, axis="X"))
        z2 = zipfile.ZipFile(io.BytesIO(self.ds.export_bundle(sel, after)))
        self.assertIn("model_parameters_betas.csv", z2.namelist())
        self.assertIn("scaling_rule_errors.csv", z2.namelist())

    def test_static_figures(self):
        import tempfile
        from pathlib import Path
        from pns_glm import plots
        r, _ = self.ds.scaling_result(self.ss())
        with tempfile.TemporaryDirectory() as td:
            plots.plot_scaling_pair(r, r["pairs"][0], ("no_scaling", "geometric_mean", "best_axis"), Path(td) / "a.png")
            plots.plot_scaling_errors(r, Path(td) / "b.png")
            plots.plot_scaling_factors(r, Path(td) / "c.png")
            self.assertTrue(all((Path(td) / f).stat().st_size > 1000 for f in ("a.png", "b.png", "c.png")))

    def test_plotly_figures(self):
        try:
            from pns_glm.gui.figures import scaling_error_figure, scaling_factor_figure, scaling_pair_figure
        except ImportError:
            self.skipTest("plotly not installed in this environment")
        r, _ = self.ds.scaling_result(self.ss())
        f = scaling_pair_figure(r, r["pairs"][0], ("no_scaling", "geometric_mean"), self.ds.hw)
        names = [t.name or "" for t in f.data]
        self.assertTrue(all("lines" not in (t.mode or "") or len(t.x) == 2 for t in f.data if t.name != "reachable (hardware limit)"))
        self.assertTrue(any(n == "reference S000: straight line" for n in names))   # points are never joined
        self.assertTrue(any(n.startswith("X+Y: Geometric mean of the factors") for n in names))
        self.assertTrue(any("reference S000 measured" == n for n in names))
        self.assertGreater(len(scaling_error_figure(r).data), 0)
        self.assertGreater(len(scaling_factor_figure(r).data), 0)
        self.assertEqual(len(scaling_pair_figure(r, (), (), self.ds.hw).data), 0)    # message figure, no crash

    def test_tab_view_sidebar_and_exports(self):
        try:
            from pns_glm.gui import app as A
        except ImportError:
            self.skipTest("dash not installed in this environment")
        kids = A._scaling_children(self.ds, self.view)
        self.assertGreaterEqual(len(kids), 8)
        one = A._scaling_children(self.ds, dict(self.view, subjects=["S000"]))
        self.assertIn("At least two subjects", one[0].children)
        none = A._scaling_children(self.ds, dict(self.view, scale_targets=[]))
        self.assertIn("at least one combined axis", none[0].children)
        bad = A._scaling_children(self.ds, dict(self.view, scale_ref="nobody"))
        self.assertIn("not among the selected subjects", bad[0].children)
        ss = A._scale_selection(self.ds, dict(self.view, scale_pair="S001||S002"))
        self.assertEqual(ss.pair, ("S001", "S002"))
        data, name = A._mpl_export(self.ds, None, dict(self.view, scale_pair="S001||S002"), "png")
        self.assertEqual(name, "scaling_S001_to_S002.png")
        self.assertGreater(len(data), 1000)

    def test_sidebar_groups_follow_the_tab(self):
        try:
            from pns_glm.gui import app as A
        except ImportError:
            self.skipTest("dash not installed in this environment")
        hide = {"display": "none"}
        for tab in ("line", "subjects", "model"):       # line controls + line bootstrap shown, scaling hidden
            self.assertEqual(A.sidebar_styles(tab), ({}, hide, {}, hide))
        self.assertEqual(A.sidebar_styles("scaling"), (hide, {}, hide, {}))


if __name__ == "__main__":
    unittest.main()
