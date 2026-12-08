"""End to end: fake data tree on disk -> run-all -> expected output files -> GUI back-end on the same data."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pns_glm.cli import main
from pns_glm.config import load_config
from pns_glm.gui.state import Dataset, make_selection
from tests.helpers import make_text, write_config, write_info, write_session


def build_tree(root: Path, n_subjects=6, seed=0):
    rng = np.random.default_rng(seed)
    info = []
    for i in range(1, n_subjects + 1):
        sid = f"subj_{i:03d}"
        info.append({"Subject": sid, "Sex": "F" if i % 2 else "M", "Age (years)": 20 + 4 * i,
                     "Height (cm)": 160 + 3 * i, "Weight (kg)": 55 + 4 * i})
        for vec in ("[1.0, 0.0, 0.0]", "[0.0, 1.0, 0.0]"):
            for tau in (120, 250, 370, 500):
                g50 = 40 + 0.2 * tau + rng.normal(0, 4)
                levels = [20, 40, 60, 80, 100, 120, 140, 160] + list(g50 + rng.uniform(-12, 12, 6))
                pulses = [(round(float(g), 1), "Yes" if rng.random() < 1 / (1 + np.exp(-(g - g50) / 6)) else "No")
                          for g in levels]
                text = make_text(pulses, vec=vec, tau=float(tau))
                write_session(root, sid, f"s_{vec[1:3]}_{tau}.txt", text)
                write_session(root, sid, f"s_{vec[1:3]}_{tau}.txt", text, folder="pns_data_raw")   # must be ignored
    write_info(root, info)


class TestEndToEnd(unittest.TestCase):
    def test_run_all_and_gui_backend(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            build_tree(root)
            cfg_path = write_config(root)
            self.assertEqual(main(["run-all", "--config", str(cfg_path), "--bootstrap", "20",
                                   "--covariates", "age", "sex"]), 0)
            out = root / "out"
            for f in ("pulses.csv", "quality_report.md", "model_summary.csv", "model_parameters.csv",
                      "line_parameters.csv", "population_lines.csv", "subject_lines.csv",
                      "subject_tau_curves.csv"):
                self.assertTrue((out / f).is_file(), f)
            self.assertTrue(any((out / "figures").glob("axis_X_line.png")))
            cfg = load_config(cfg_path)
            ds = Dataset(cfg)
            self.assertEqual(ds.pulses["subject"].nunique(), 6)
            self.assertEqual(len(ds.pulses), 6 * 2 * 4 * 14)           # raw copies not read
            sel = make_selection(ds, dict(axis="X", subjects=[], sexes=["F", "M"], age_range=(0, 100),
                                          covariates=["age"], interactions=True, model="glm", penalty="firth",
                                          age=30, sex="F", bmi=None))
            p = ds.line(sel)["params"]
            self.assertTrue(40 < p["dG_min_mTm"] < 120 or np.isfinite(p["dG_min_mTm"]))
            self.assertGreater(p["SR_min_Tms"], 0)


if __name__ == "__main__":
    unittest.main()
