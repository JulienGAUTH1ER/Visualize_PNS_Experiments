"""Self-contained GUI folder (pns_glm.bundle), built from a fictitious project in a temporary folder."""
import tempfile
import unittest
from pathlib import Path

import yaml

from pns_glm.bundle import make_bundle
from pns_glm.config import PROJECT_DIR, load_config


class TestBundle(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        root = Path(self.td.name)
        data = root / "rawdata"
        sess = data / "Impulse_meas" / "S01" / "pns_data"
        sess.mkdir(parents=True)
        (sess / "session_a.txt").write_text("fictitious session\n")
        (sess / "notes.csv").write_text("not read by the parser\n")
        (data / "Impulse_meas" / "S01" / "dicoms").mkdir()
        (data / "Impulse_meas" / "S01" / "dicoms" / "big.dcm").write_bytes(b"0" * 100)
        (data / "subjects_info.xlsx").write_bytes(b"x")
        sim = root / "proj_sim.csv"
        sim.write_text("model,axis,source_file,line,name,nerve,cluster,point,tau_us,G_mTm\n"
                       "M1,X,f.fig,1,A,A,1,1,50,100\nM1,X,f.fig,1,A,A,1,2,400,200\n")
        raw = yaml.safe_load((PROJECT_DIR / "config.yaml").read_text(encoding="utf-8"))
        raw["paths"]["data_root"] = str(data)
        raw["simulations"] = {"file": str(sim), "sources": [], "tau_unit": "ms"}
        berk = root / "berk"
        berk.mkdir()
        (berk / "Berkeley data X axis.csv").write_text("fictitious\n")
        (berk / "other.csv").write_text("not a Berkeley file\n")
        raw.setdefault("berkeley", {})["dir"] = str(berk)
        cfg_path = root / "cfg" / "config.yaml"
        cfg_path.parent.mkdir()
        cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
        self.cfg = load_config(cfg_path)
        self.dest = root / "PNS_GUI"

    def tearDown(self):
        self.td.cleanup()

    def test_contents(self):
        r = make_bundle(self.cfg, PROJECT_DIR, self.dest)
        d = self.dest
        for f in ("pns_glm/cli.py", "config.yaml", "run_gui.bat", "setup_env.bat", "README_GUI.txt", "environment.yml",
                  "data/subjects_info.xlsx", "data/Impulse_meas/S01/pns_data/session_a.txt",
                  "simulations/simulation_lines.csv"):
            self.assertTrue((d / f).is_file(), f)
        self.assertFalse((d / "data/Impulse_meas/S01/pns_data/notes.csv").exists())
        self.assertFalse((d / "data/Impulse_meas/S01/dicoms").exists())
        self.assertFalse(list(d.rglob("__pycache__")))
        self.assertEqual((r["n_files"], r["subjects"], r["n_sim_rows"]), (1, ["S01"], 2))
        self.assertEqual(r["berkeley_files"], ["Berkeley data X axis.csv"])
        self.assertTrue((d / "external/berkeley/Berkeley data X axis.csv").is_file())
        self.assertFalse((d / "external/berkeley/other.csv").exists())
        self.assertIn("Berkeley", (d / "README_GUI.txt").read_text(encoding="utf-8"))
        self.assertIn(b"\r\n", (d / "run_gui.bat").read_bytes())

    def test_config_is_relative_and_loads(self):
        make_bundle(self.cfg, PROJECT_DIR, self.dest)
        c = load_config(self.dest / "config.yaml")
        self.assertEqual(c.data_root, (self.dest / "data").resolve())
        self.assertEqual(c.raw["simulations"]["file"], "simulations/simulation_lines.csv")
        self.assertEqual(c.raw["berkeley"]["dir"], "external/berkeley")

    def test_refuses_existing_and_inside_project(self):
        make_bundle(self.cfg, PROJECT_DIR, self.dest)
        with self.assertRaises(FileExistsError):
            make_bundle(self.cfg, PROJECT_DIR, self.dest)
        make_bundle(self.cfg, PROJECT_DIR, self.dest, overwrite=True)
        with self.assertRaises(ValueError):
            make_bundle(self.cfg, PROJECT_DIR, PROJECT_DIR / "bundle_inside")


if __name__ == "__main__":
    unittest.main()
