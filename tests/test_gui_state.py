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

    def test_mean_threshold_line(self):
        s = self.sel(subjects=["S000", "S001", "S002"])
        m = self.ds.mean_threshold(s)
        self.assertEqual(list(m["mean"]["axis"]), ["X"])
        self.assertLessEqual(set(m["lines"]["subject"]), {"S000", "S001", "S002"})
        ok = m["lines"][m["lines"]["status"] != "too_few_rise_times"]
        if len(ok) >= 2:                                            # mean = mean of the intercepts of the lines used
            self.assertAlmostEqual(m["mean"].iloc[0]["intercept_mTm"], ok["intercept_mTm"].mean())
        try:
            import plotly.graph_objects as go
        except ImportError:
            return
        from pns_glm.gui.figures import add_mean_threshold_lines
        fig = add_mean_threshold_lines(go.Figure(), m, 1000.0)
        self.assertGreater(len(fig.data), 0)

    def test_axes_compared(self):
        subs = self.ds.select_subjects_any()
        an = self.ds.mean_threshold_axes(["X", "Y", "nope"], subs)
        self.assertEqual(sorted(an["mean"]["axis"]), ["X", "Y"])               # unknown axis ignored
        self.assertIs(self.ds.mean_threshold_axes(["X", "Y", "nope"], subs), an)   # cached
        try:
            import plotly.graph_objects as go  # noqa: F401
            from pns_glm.gui import app as A
        except ImportError:
            return
        v = dict(BASE, tab="line", show=[], methods=[], subj_view=None, sim_models=[], sim_mean=[], scale_ref=None,
                 scale_axes=[], scale_pool="subjects", scale_source="ours", scale_method="geometric", berk_show=[],
                 cmp_axes=["X", "Y"], cmp_show=["thresholds", "means", "subject_lines", "alpha"])
        kids = A._axes_children(self.ds, v)
        fig = A._axes_view(self.ds, v)[0]
        self.assertEqual([t.name for t in fig.data if t.showlegend is not False and t.name and "<b>" in t.name],
                         ["<b>X</b>", "<b>Y</b>"])                              # one legend entry per axis
        self.assertEqual(type(kids[-1]).__name__, "DataTable")
        # axis menu: one axis -> single-axis views; several -> overlay
        one, several = A._split_axes(self.ds, dict(v, axis=["X"]))
        self.assertEqual((one["axis"], one["cmp_axes"], several), ("X", ["X"], False))
        self.assertEqual(A._split_axes(self.ds, dict(v, axis="X"))[0]["axis"], "X")      # plain string still works
        two, several = A._split_axes(self.ds, dict(v, axis=["X", "nope", "Y"]))
        self.assertEqual((two["axis"], two["cmp_axes"], several), (None, ["X", "Y"], True))
        self.assertEqual(A._split_axes(self.ds, dict(v, axis=[]))[0]["axis"], None)
        import tempfile, os
        from pns_glm.plots import plot_axes_overlay
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "a.png")
            plot_axes_overlay(an, ["X", "Y"], out, show=["thresholds", "means", "subject_lines"])
            self.assertGreater(os.path.getsize(out), 1000)

    def test_simulations(self):
        from pns_glm.simulations import SIM_COLUMNS
        import pandas as pd
        rows = [dict(model="M1", axis="X", source_file="f", line=1, name="A (cluster 1)", nerve="A", cluster=1, point=j,
                     tau_us=t, G_mTm=g) for j, (t, g) in enumerate([(50.0, 100.0), (400.0, 300.0)], start=1)]
        d = Dataset(pulses=self.ds.pulses, simulations=pd.DataFrame(rows, columns=SIM_COLUMNS))
        self.assertEqual(d.simulation_models(), ["M1"])
        m = d.simulation_min("X", ["M1"])["M1"]
        self.assertAlmostEqual(m["G_min_mTm"].iloc[-1], 300.0)
        self.assertTrue(d.simulation_min("Y", ["M1"])["M1"].empty)
        self.assertAlmostEqual(d.simulation_mean("X")["G_mean_mTm"].iloc[-1], 300.0)   # one model: mean = itself
        self.assertEqual(self.ds.simulation_models(), [])            # no config, nothing injected: no simulation
        self.assertEqual(d.simulation_axes(), ["X"])
        r = d.scale_factor("M1", ["X"], d.select_subjects_any())
        self.assertEqual(r["status"], "ok")
        self.assertTrue(0 < r["alpha"] < 10)
        self.assertEqual(r["n_points"], len(r["points"]))
        self.assertEqual(d.scale_factor("M1", [], d.select_subjects_any())["status"], "no_points")
        # a variant axis ("X shift_20mm") never enters alpha, even if asked for and simulated under that name
        p = self.ds.pulses.copy()
        sh = p[p["axis"] == "X"].copy()
        sh["axis"] = "X shift_20mm"
        sh["gradient_mTm"] *= 3
        sim2 = pd.concat([pd.DataFrame(rows, columns=SIM_COLUMNS),
                          pd.DataFrame(rows, columns=SIM_COLUMNS).assign(axis="X shift_20mm")], ignore_index=True)
        d2 = Dataset(pulses=pd.concat([p, sh], ignore_index=True), simulations=sim2)
        self.assertEqual(d2.simulation_axes(), ["X"])
        r2 = d2.scale_factor("M1", ["X", "X shift_20mm"], d2.select_subjects_any(), n_boot=0)
        self.assertNotIn("X shift_20mm", set(r2["points"]["axis"]))
        self.assertAlmostEqual(r2["alpha"], r["alpha"])

    def test_berkeley(self):
        import pandas as pd
        rows = []
        for i, (sex, age, a, b) in enumerate([("F", 30, 50.0, 0.2), ("M", 70, 40.0, 0.25), ("M", 50, 60.0, 0.15),
                                              ("F", 40, 55.0, 0.3)], start=1):
            for t in (100.0, 220.0, 300.0):
                rows.append(dict(subject=f"BK{i:02d}", axis="X", tau_us=t, tau_ms=t / 1000, status="ok", G50=a + b * t,
                                 g_max=200.0, sex=sex, age_years=age, location="", site="Berkeley"))
        rows.append(dict(subject="BK01", axis="X", tau_us=500.0, tau_ms=0.5, status="no_stimulation", G50=float("nan"),
                         g_max=200.0, sex="F", age_years=30, location="", site="Berkeley"))
        d = Dataset(pulses=self.ds.pulses, berkeley=pd.DataFrame(rows))
        self.assertEqual(d.berkeley_axes(), ["X"])
        self.assertIsNone(d.berkeley_analysis("Y"))
        an = d.berkeley_analysis("X")
        self.assertEqual(len(an["subjects"]), 4)
        self.assertAlmostEqual(an["mean"].iloc[0]["intercept_mTm"], (50 + 40 + 60 + 55) / 4)
        self.assertEqual(len(an["censored"]), 1)
        band = an["band"]
        self.assertTrue(band.loc[band["tau_us"] <= 300, "lo_mTm"].notna().all())    # lines measured 100-300 us
        self.assertTrue(band.loc[band["tau_us"] > 300, "lo_mTm"].isna().all())      # 500 us: only a No_PNS
        self.assertEqual(len(d.berkeley_analysis("X", sexes=["F"])["subjects"]), 2)
        import plotly.graph_objects as go
        from pns_glm.gui.figures import add_berkeley
        names = lambda show: [t.name or "" for t in add_berkeley(go.Figure(), an, show, 600).data]
        self.assertFalse(any("25-75" in n for n in names({"mean"})))         # mean line alone: no band
        self.assertTrue(any("mean line" in n for n in names({"mean"})))
        self.assertTrue(any("25-75" in n for n in names({"band"})))
        self.assertGreaterEqual(d.ranges()["age"][1], 70)                # age slider covers Berkeley ages
        self.assertEqual(len(d.berkeley_analysis("X", age_range=(35, 75))["subjects"]), 3)
        # scale factor from Berkeley / both sources
        from pns_glm.simulations import SIM_COLUMNS
        sim = pd.DataFrame([dict(model="M1", axis="X", source_file="f", line=1, name="A", nerve="A", cluster=1, point=j,
                                 tau_us=t, G_mTm=g) for j, (t, g) in enumerate([(50.0, 100.0), (400.0, 300.0)], 1)],
                           columns=SIM_COLUMNS)
        d2 = Dataset(pulses=self.ds.pulses, simulations=sim, berkeley=pd.DataFrame(rows))
        rb = d2.scale_factor("M1", ["X"], d2.select_subjects_any(), source="Berkeley", n_boot=50)
        self.assertEqual(list(rb["by_source"]["site"]), ["Berkeley"])
        self.assertEqual(rb["n_points"], 12)                           # 4 subjects x 3 rise times (500 us: No_PNS)
        rboth = d2.scale_factor("M1", ["X"], d2.select_subjects_any(), source="both", n_boot=50)
        self.assertEqual(set(rboth["by_source"]["site"]), {"ours", "Berkeley"})
        self.assertEqual(len(rboth["difference"]), 1)                  # one common axis: one row
        with self.assertRaises(ValueError):
            d2.scale_factor("M1", ["X"], (), source="nowhere")
        # a second external site: own analysis, own source for alpha, one difference row per site
        er = [dict(r, subject=r["subject"].replace("BK", "ER"), site="Erlangen", G50=r["G50"] * 1.2) for r in rows]
        d3 = Dataset(pulses=self.ds.pulses, simulations=sim, berkeley=pd.DataFrame(rows + er))
        self.assertEqual(d3.external_sites(), ["Berkeley", "Erlangen"])
        self.assertIn("Erlangen", d3.SCALE_SOURCES)
        ae = d3.berkeley_analysis("X", site="Erlangen")
        self.assertEqual(ae["site"], "Erlangen")
        self.assertTrue(all(s.startswith("ER") for s in ae["subjects"]))
        self.assertAlmostEqual(ae["mean"].iloc[0]["intercept_mTm"], 1.2 * (50 + 40 + 60 + 55) / 4)
        self.assertEqual(set(d3.external_analyses("X", ["Berkeley", "Erlangen"])), {"Berkeley", "Erlangen"})
        re_ = d3.scale_factor("M1", ["X"], d3.select_subjects_any(), source="Erlangen", n_boot=50)
        self.assertEqual(list(re_["by_source"]["site"]), ["Erlangen"])
        self.assertAlmostEqual(re_["alpha"], 1.2 * rb["alpha"])
        r3 = d3.scale_factor("M1", ["X"], d3.select_subjects_any(), source="both", n_boot=50)
        self.assertEqual(set(r3["by_source"]["site"]), {"ours", "Berkeley", "Erlangen"})
        self.assertEqual(sorted(r3["difference"]["site"]), ["Berkeley", "Erlangen"])

    def test_axis_without_stimulation_does_not_crash(self):
        p = self.ds.pulses.copy()
        p.loc[p["axis"] == "Y", "stimulated"] = 0
        d = Dataset(pulses=p)
        s = make_selection(d, dict(BASE, axis="Y"))
        self.assertEqual(d.line(s)["fit"].status, "no_stimulation")


if __name__ == "__main__":
    unittest.main()
