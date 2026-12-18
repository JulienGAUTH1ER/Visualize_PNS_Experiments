"""Simulated thresholds (pns_glm.simulations, pns_glm.matlab_fig). Numbers in the synthetic tables are fictitious.
The test on real .fig files runs only when simulations.sources (config.local.yaml) points to existing folders."""
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from pns_glm.simulations import (MIN_COLUMNS, SIM_COLUMNS, find_simulation_files, import_simulations,
                                 load_simulations, parse_file_name, parse_folder_name, norm_factor, parse_line_name,
                                 simulation_mean, simulation_min, simulation_options, simulation_summary)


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
        self.assertAlmostEqual(norm_factor("X-Z"), np.sqrt(2))                # sign does not change the norm
        self.assertAlmostEqual(norm_factor("X-Y+Z"), np.sqrt(3))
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


def _write_sensor(folder, stem, tau_s, thr_Tm, weights, label, fig=True, mat=True):
    from scipy.io import savemat
    folder.mkdir(parents=True, exist_ok=True)
    if fig:
        (folder / f"{stem}.fig").write_bytes(b"not read when the .mat exists")
    if mat:
        savemat(folder / f"{stem}.mat", {"data": {"t_rise": np.asarray(tau_s, float), "t_plateau": 5e-4,
                                                  "AP_thresh": np.asarray(thr_Tm, float), "exp_name": "x",
                                                  "label": label, "model": "M",
                                                  "axes_weights": np.asarray(weights, np.uint8 if min(weights) >= 0
                                                                             else float),
                                                  "sensor_rank": 1}})


class TestSensorFolders(unittest.TestCase):
    """Thresholds_<AXIS>_axis_<model> folders written by influence_of_one_parameter.m (one file per segment)."""

    def test_folder_name(self):
        self.assertEqual(parse_folder_name("Thresholds_XZ_axis_MZygote")[:2], ("MZygote", "X+Z"))
        self.assertEqual(parse_folder_name("Thresholds_X-Z_axis_FZygote")[:2], ("FZygote", "X-Z"))
        self.assertEqual(parse_folder_name("Thresholds_X_axis_MZygote")[:2], ("MZygote", "X"))
        self.assertEqual(parse_folder_name("Thresholds_-X_axis_MZygote")[:2], ("MZygote", "-X"))
        self.assertEqual(parse_folder_name("Thresholds_X-Y-Z_axis_Some_Model")[:2], ("Some_Model", "X-Y-Z"))
        np.testing.assert_array_equal(parse_folder_name("Thresholds_X-Z_axis_M")[2], [1, 0, -1])
        self.assertIsNone(parse_folder_name("PNS_thresholds_MZygote_500_um"))
        self.assertIsNone(parse_folder_name("Thresholds_XX_axis_M"))
        self.assertIsNone(parse_folder_name("Thresholds_W_axis_M"))

    def test_mat_files_read_in_SI_units(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "Thresholds_X-Z_axis_M"
            _write_sensor(d, "M_x-z_axis_A (G1)", [1e-4, 4e-4], [0.100, 0.200], [1, 0, -1], "A (G1)")
            _write_sensor(d, "M_x-z_axis_B (G2)", [1e-4, 4e-4], [0.150, 0.180], [1, 0, -1], "B (G2)")
            sim = import_simulations([td])                                    # parent folder as source
        self.assertEqual(set(sim["axis"]), {"X-Z"})
        self.assertEqual(sim["line"].nunique(), 2)
        np.testing.assert_allclose(sorted(sim["tau_us"].unique()), [100, 400])
        a = sim[sim["name"] == "A (G1)"].sort_values("tau_us")
        np.testing.assert_allclose(a["G_channel_mTm"], [100, 200])
        np.testing.assert_allclose(a["G_mTm"], np.sqrt(2) * np.array([100, 200]))
        self.assertEqual(a["nerve"].iloc[0], "A")
        mn = simulation_min(sim, "M", "X-Z")
        self.assertAlmostEqual(mn["G_min_mTm"].iloc[0], np.sqrt(2) * 100)     # A lowest at 100 us
        self.assertAlmostEqual(mn["G_min_mTm"].iloc[-1], np.sqrt(2) * 180)    # B lowest at 400 us

    def test_fig_used_without_mat(self):
        lines = {"lines": [{"name": "(Rank 1 A (G1))", "x": [0.05, 0.4], "y": [120.0, 240.0]}]}
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "Thresholds_XY_axis_M"
            _write_sensor(d, "M_xy_axis_A (G1)", [], [], [1, 1, 0], "", mat=False)
            with mock.patch("pns_glm.matlab_fig.read_fig_lines", return_value=lines):
                sim = import_simulations([d])                                 # the folder itself as source
        self.assertEqual(sim["name"].iloc[0], "A (G1)")                       # label from the file name
        self.assertEqual(sim["axis"].iloc[0], "X+Y")
        np.testing.assert_allclose(sim["tau_us"], [50, 400])
        np.testing.assert_allclose(sim["G_mTm"], np.sqrt(2) * np.array([120, 240]))

    def test_weights_must_match_folder(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "Thresholds_X-Z_axis_M"
            _write_sensor(d, "M_x-z_axis_A (G1)", [1e-4], [0.1], [1, 0, 1], "A (G1)")
            with self.assertRaises(ValueError):
                import_simulations([td])

    def test_same_model_axis_read_once(self):
        lines = {"lines": [{"name": "old (G1) (cluster 1)", "x": [0.05, 0.4], "y": [1.0, 2.0]}]}
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "M_x_axis.fig").write_bytes(b"")
            _write_sensor(Path(td) / "Thresholds_X_axis_M", "M_x_axis_A (G1)", [1e-4, 4e-4], [0.1, 0.2],
                          [1, 0, 0], "A (G1)")
            self.assertEqual([k for k, _ in find_simulation_files([td])], ["figure", "folder"])
            with mock.patch("pns_glm.matlab_fig.read_fig_lines", return_value=lines), \
                    warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                sim = import_simulations([td])
        self.assertEqual(list(sim["name"].unique()), ["old (G1) (cluster 1)"])
        self.assertTrue(any("found twice" in str(x.message) for x in w))


def _real_sources():
    try:
        from pns_glm.config import load_config
        src = simulation_options(load_config().raw)["sources"]
    except Exception:
        return []
    return [s for s in src if find_simulation_files([s])]


@unittest.skipUnless(_real_sources(), "no simulation folder configured on this machine")
class TestRealFigures(unittest.TestCase):
    def test_every_figure_reads(self):
        src = _real_sources()
        sim = import_simulations(src)
        keys = {(parse_folder_name(p.name)[:2] if k == "folder" else parse_file_name(p.stem))
                for k, p in find_simulation_files(src)}
        self.assertEqual(sim.groupby(["model", "axis"]).ngroups, len(keys))
        per_line = sim.groupby(["model", "axis", "line"]).size()
        self.assertTrue((per_line >= 2).all())
        self.assertTrue(np.isfinite(sim["G_mTm"]).all() and (sim["G_mTm"] > 0).all())
        self.assertTrue(sim["name"].str.len().gt(0).all())
        k = sim["axis"].map(norm_factor)                              # per-channel figures -> gradient norm
        np.testing.assert_allclose(sim["G_mTm"], k * sim["G_channel_mTm"])
        raw = import_simulations(src, amplitude="norm")
        np.testing.assert_allclose(raw["G_mTm"], sim["G_channel_mTm"])


if __name__ == "__main__":
    unittest.main()
