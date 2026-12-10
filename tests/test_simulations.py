"""Simulated thresholds (pns_glm.simulations, pns_glm.matlab_fig). Numbers in the synthetic tables are fictitious.
The test on real .fig files runs only when simulations.sources (config.local.yaml) points to existing folders."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from pns_glm.simulations import (MIN_COLUMNS, SIM_COLUMNS, import_simulations, load_simulations, parse_file_name,
                                 norm_factor, parse_line_name, simulation_mean, simulation_min, simulation_options,
                                 simulation_summary)


def _sim(lines, model="M", axis="X"):
    """lines: list of (name, [(tau_us, G), ...])."""
    rows = []
    for i, (name, pts) in enumerate(lines, start=1):
        nerve, cl = parse_line_name(name)
        for j, (t, g) in enumerate(pts, start=1):
            rows.append(dict(model=model, axis=axis, source_file="f.fig", line=i, name=name, nerve=nerve, cluster=cl,
                             point=j, tau_us=t, G_mTm=g, G_channel_mTm=g))
    return pd.DataFrame(rows, columns=SIM_COLUMNS)


class TestNames(unittest.TestCase):
    def test_file_name(self):
        self.assertEqual(parse_file_name("MZygote_x_axis"), ("MZygote", "X"))
        self.assertEqual(parse_file_name("FZygote_xyz_axis"), ("FZygote", "X+Y+Z"))
        self.assertEqual(parse_file_name("Some_Model_yz_axis"), ("Some_Model", "Y+Z"))
        self.assertIsNone(parse_file_name("notes"))

    def test_line_name(self):
        self.assertEqual(parse_line_name("R_Facial_Nerve (G492) (cluster 2)"), ("R_Facial_Nerve", 2))
        n, c = parse_line_name("Olfactory_Nerve_Branches")
        self.assertEqual(n, "Olfactory_Nerve_Branches")
        self.assertTrue(np.isnan(c))


class TestMinimum(unittest.TestCase):
    def test_lower_envelope_of_crossing_lines(self):
        s = _sim([("A (cluster 1)", [(50.0, 100.0), (400.0, 200.0)]),      # lower at the start
                  ("B (cluster 2)", [(50.0, 150.0), (400.0, 150.0)])])     # lower at the end
        m = simulation_min(s, "M", "X", n_grid=8)
        self.assertEqual(list(m.columns), MIN_COLUMNS)
        expected = np.minimum(100.0 + (m["tau_us"] - 50.0) * 100.0 / 350.0, 150.0)
        np.testing.assert_allclose(m["G_min_mTm"], expected)
        self.assertEqual(m.iloc[0]["lowest_name"], "A (cluster 1)")
        self.assertEqual(m.iloc[-1]["lowest_name"], "B (cluster 2)")

    def test_common_range_never_extrapolated(self):
        s = _sim([("A", [(50.0, 100.0), (400.0, 200.0)]), ("B", [(100.0, 90.0), (300.0, 120.0)])])
        m = simulation_min(s, "M", "X")
        self.assertEqual((m["tau_us"].min(), m["tau_us"].max()), (100.0, 300.0))

    def test_missing_model_or_axis(self):
        s = _sim([("A", [(50.0, 100.0), (400.0, 200.0)])])
        self.assertTrue(simulation_min(s, "M", "Y").empty)
        self.assertTrue(simulation_min(s, "F", "X").empty)

    def test_mean_of_models(self):
        s = pd.concat([_sim([("A", [(50.0, 100.0), (400.0, 200.0)]), ("B", [(50.0, 150.0), (400.0, 150.0)])], model="M"),
                       _sim([("C", [(50.0, 60.0), (400.0, 130.0)])], model="F")])
        m = simulation_mean(s, "X", n_grid=8)
        expected = 0.5 * (simulation_min(s, "M", "X", n_grid=8)["G_min_mTm"].to_numpy()
                          + simulation_min(s, "F", "X", n_grid=8)["G_min_mTm"].to_numpy())
        np.testing.assert_allclose(m["G_mean_mTm"], expected)
        self.assertEqual(m["models"].iloc[0], "F M")
        self.assertAlmostEqual(m["G_mean_mTm"].iloc[-1], 0.5 * (150.0 + 130.0))

    def test_mean_needs_every_model(self):
        s = pd.concat([_sim([("A", [(50.0, 100.0), (400.0, 200.0)])], model="M", axis="X"),
                       _sim([("C", [(50.0, 60.0), (400.0, 130.0)])], model="F", axis="Y")])
        self.assertTrue(simulation_mean(s, "X").empty)
        self.assertEqual(len(simulation_mean(s, "X", models=["M"])), 141)

    def test_summary(self):
        s = pd.concat([_sim([("A", [(50.0, 100.0), (400.0, 200.0)])], axis="X"),
                       _sim([("A", [(50.0, 80.0), (400.0, 160.0)]), ("B", [(50.0, 90.0), (400.0, 150.0)])], axis="Y")])
        t = simulation_summary(s)
        self.assertEqual(list(t["axis"]), ["X", "Y"])
        self.assertEqual(list(t["n_lines"]), [1, 2])
        self.assertAlmostEqual(t.iloc[1]["G_min_at_tau_max"], 150.0)


class TestOptionsAndFiles(unittest.TestCase):
    def test_options(self):
        o = simulation_options({"simulations": {"file": "sim/x.csv", "tau_unit": "us"}}, Path("/proj"))
        self.assertEqual(o["file"], Path("/proj") / "sim/x.csv")
        self.assertEqual(o["tau_unit"], "us")
        self.assertEqual(simulation_options(None)["tau_unit"], "ms")
        with self.assertRaises(ValueError):
            simulation_options({"simulations": {"tau_unit": "minutes"}})
        self.assertEqual(simulation_options(None)["amplitude"], "per_channel")
        with self.assertRaises(ValueError):
            simulation_options({"simulations": {"amplitude": "rms"}})

    def test_norm_factor(self):
        self.assertEqual(norm_factor("X"), 1.0)
        self.assertAlmostEqual(norm_factor("X+Z"), np.sqrt(2))
        self.assertAlmostEqual(norm_factor("X+Y+Z"), np.sqrt(3))
        self.assertEqual(norm_factor("X+Y+Z", "norm"), 1.0)

    def test_missing_csv_is_empty(self):
        self.assertEqual(list(load_simulations("does/not/exist.csv").columns), SIM_COLUMNS)

    def test_csv_round_trip(self):
        s = _sim([("A (G1) (cluster 3)", [(50.0, 100.0), (400.0, 200.0)])])
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "s.csv"
            s.to_csv(p, index=False)
            back = load_simulations(p)
        pd.testing.assert_frame_equal(back, s, check_dtype=False)

    def test_empty_source_folder(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertTrue(import_simulations([td]).empty)


def _real_sources():
    try:
        from pns_glm.config import load_config
        src = simulation_options(load_config().raw)["sources"]
    except Exception:
        return []
    return [s for s in src if Path(s).is_dir() and any(Path(s).glob("*_axis.fig"))]


@unittest.skipUnless(_real_sources(), "no simulation folder configured on this machine")
class TestRealFigures(unittest.TestCase):
    def test_every_figure_reads(self):
        src = _real_sources()
        sim = import_simulations(src)
        n_files = sum(1 for s in src for f in Path(s).glob("*.fig") if parse_file_name(f.stem))
        self.assertEqual(sim.groupby(["model", "axis"]).ngroups, n_files)
        per_line = sim.groupby(["model", "axis", "line"]).size()
        self.assertTrue((per_line >= 2).all())
        self.assertTrue(np.isfinite(sim["G_mTm"]).all() and (sim["G_mTm"] > 0).all())
        self.assertTrue(sim["name"].str.len().gt(0).all())
        k = sim["axis"].str.count(r"\+").add(1).pow(0.5)            # per-channel figures -> gradient norm
        np.testing.assert_allclose(sim["G_mTm"], k * sim["G_channel_mTm"])
        raw = import_simulations(src, amplitude="norm")
        np.testing.assert_allclose(raw["G_mTm"], sim["G_channel_mTm"])


if __name__ == "__main__":
    unittest.main()
