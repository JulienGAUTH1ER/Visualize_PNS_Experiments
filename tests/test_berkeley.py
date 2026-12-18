"""Berkeley reader (fictitious files written in a temporary folder)."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pns_glm.berkeley import (berkeley_line_analysis, berkeley_options, berkeley_sessions, berkeley_summary,
                               load_berkeley, quality_checks, read_berkeley, select_berkeley_subjects)
from pns_glm.line_combination import subject_lines
from pns_glm.thresholds import session_thresholds

HEAD = "Subject,Sex,Age (years),Height (cm),Weight (kg),G{a}_Location,G{a}_100,G{a}_220,G{a}_300,G{a}_500\n"


def _write(folder, axis, rows):
    a = axis.lower()
    text = HEAD.format(a=a) + "".join(",".join(map(str, r)) + "\n" for r in rows)
    (Path(folder) / f"Berkeley data {axis} axis.csv").write_text(text, encoding="utf-8")


class TestBerkeley(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        d = self.td.name
        _write(d, "X", [(1, "M", 30, 180, 81, "Nose", 60, 90, 110, 150),
                        (2, "F", 40, 160, 64, "", "No_PNS", 100, "NoPNS", 160),
                        (3, "M", 50, 170, 70, "N/A", 70, 95, 105, 140),
                        (4, "F", 35, 165, 60, "Nose", 65, 92, 108, 145),
                        (5, "M", 45, 175, 80, "Nose", 62, 88, 112, 155),
                        (6, "F", 55, 168, 66, "Nose", 300, 91, 109, "")])
        _write(d, "Y", [(1, "M", 31, 180, 81, "Arms", 80, 120, 100, "No_PNS")])
        self.raw_cfg = {"berkeley": {"dir": d}, "hardware": {"max_gradient_mTm": 200.0, "max_slew_Tm_s": 900.0}}

    def tearDown(self):
        self.td.cleanup()

    def test_read_and_kinds(self):
        raw = read_berkeley(berkeley_options(self.raw_cfg))
        self.assertEqual(set(raw["axis"]), {"X", "Y"})                  # Z file missing: skipped
        x2 = raw[(raw["subject"] == "BK02") & (raw["axis"] == "X")].set_index("tau_us")
        self.assertEqual(x2.loc[100.0, "kind"], "censored")
        self.assertEqual(x2.loc[300.0, "kind"], "censored")              # NoPNS spelling
        self.assertEqual(raw[(raw["subject"] == "BK06") & (raw["tau_us"] == 500.0)]["kind"].iloc[0], "missing")
        self.assertAlmostEqual(raw[raw["subject"] == "BK01"]["bmi"].iloc[0], 81 / 1.8 ** 2)

    def test_sessions_use_our_format(self):
        opt = berkeley_options(self.raw_cfg)
        ses = berkeley_sessions(read_berkeley(opt), opt)
        c = ses[(ses["subject"] == "BK02") & (ses["tau_us"] == 100.0)].iloc[0]
        self.assertEqual(c["status"], "no_stimulation")
        self.assertAlmostEqual(c["g_max"], 90.0)                         # min(900 T/m/s * 100 us, 200)
        thr = session_thresholds(ses)
        self.assertFalse((thr["status"] != "ok").any())
        lines = subject_lines(thr, ["X"]).set_index("subject")
        self.assertEqual(lines.loc["BK02", "n_rise_times"], 2)           # censored values never in a line
        self.assertEqual(lines.loc["BK01", "status"], "ok")

    def test_exclude(self):
        cfg = dict(self.raw_cfg)
        cfg["berkeley"] = dict(cfg["berkeley"], exclude=[{"subject": 6, "axis": "X", "tau_us": 100},
                                                        {"subject": 1, "axis": "Y"}])
        opt = berkeley_options(cfg)
        ses = berkeley_sessions(read_berkeley(opt), opt)
        self.assertFalse(((ses["subject"] == "BK06") & (ses["tau_us"] == 100.0)).any())
        self.assertFalse((ses["axis"] == "Y").any())

    def test_quality_checks(self):
        raw = read_berkeley(berkeley_options(self.raw_cfg))
        iss = quality_checks(raw)
        codes = set(zip(iss["code"], iss["subject"]))
        self.assertIn(("outlier", "BK06"), codes)                        # 300 at 100 us among ~65
        self.assertIn(("not_increasing", "BK01"), codes)                 # Y: 100 at 300 us < 120 at 220 us
        s = berkeley_summary(raw).set_index(["axis", "tau_us"])
        self.assertEqual(s.loc[("X", 100.0), "n_no_pns"], 1)
        self.assertEqual(s.loc[("X", 500.0), "n_missing"], 1)

    def test_lines_same_method_as_ours(self):
        opt = berkeley_options(self.raw_cfg)
        ses = berkeley_sessions(read_berkeley(opt), opt)
        r = berkeley_line_analysis(ses, ["X"])
        l1 = r["lines"].set_index("subject").loc["BK01"]
        a, b = np.polyfit([100, 220, 300, 500], [60, 90, 110, 150], 1)[::-1]
        self.assertAlmostEqual(l1["intercept_mTm"], a)
        self.assertAlmostEqual(l1["chronaxie_us"], a / b)
        m = r["mean"].iloc[0]
        self.assertEqual(m["n_subjects"], 6)
        self.assertAlmostEqual(m["intercept_mTm"], r["lines"]["intercept_mTm"].mean())
        self.assertEqual(len(r["censored"]), 2)                          # BK02 at 100 and 300 us

    def test_subject_filters(self):
        opt = berkeley_options(self.raw_cfg)
        ses = berkeley_sessions(read_berkeley(opt), opt)
        self.assertEqual(select_berkeley_subjects(ses, ["F"]), ("BK02", "BK04", "BK06"))
        self.assertEqual(select_berkeley_subjects(ses, ["F", "M"], (44, 60)), ("BK03", "BK05", "BK06"))

    def test_line_band(self):
        import pandas as pd
        from pns_glm.berkeley import line_band
        lines = pd.DataFrame(dict(intercept_mTm=[10.0, 20.0, 30.0, 40.0], slope_mTm_per_us=[0.0, 0.0, 0.0, 0.1],
                                  tau_min_us=[100.0, 100.0, 100.0, 300.0], tau_max_us=[500.0, 500.0, 500.0, 500.0]))
        b = line_band(lines, [200.0, 400.0])
        self.assertEqual(list(b["n_lines"]), [3, 4])                     # the 4th line is measured from 300 us
        self.assertAlmostEqual(b["lo_mTm"].iloc[0], np.percentile([10, 20, 30], 25))
        self.assertAlmostEqual(b["hi_mTm"].iloc[1], np.percentile([10, 20, 30, 80], 75))
        self.assertTrue(line_band(lines.iloc[:2], [200.0])["lo_mTm"].isna().all())   # < 3 lines

    def test_missing_folder_is_empty(self):
        b = load_berkeley({"berkeley": {"dir": str(Path(self.td.name) / "nothing")}})
        self.assertTrue(b["sessions"].empty and b["raw"].empty and b["issues"].empty)

    def test_bad_unit(self):
        with self.assertRaises(ValueError):
            berkeley_options({"berkeley": {"tau_unit": "minutes"}})


if __name__ == "__main__":
    unittest.main()


class TestExternalSites(unittest.TestCase):
    """Several sites (external_sites) and sub-folders with axis variants (sources)."""

    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        root = Path(self.td.name)
        b0, b2 = root / "Berkeley" / "Zshift_0cm", root / "Berkeley" / "Zshift_2cm"
        er = root / "Erlangen"
        for f in (b0, b2, er):
            f.mkdir(parents=True)
        _write(b0, "X", [(1, "M", 30, 180, 81, "Nose", 60, 90, 110, 150)])
        _write(b0, "Z", [(1, "M", 30, 180, 81, "Nose", 50, 80, 100, 130)])
        # shifted files: other names (BOM, underscore typo), found by "<A> axis" in the name
        text = HEAD.format(a="x") + "1,M,30,180,81,Nose,70,100,120,160\n"
        (b2 / "Berkeley data X axis Zshift 2cm.csv").write_text("\ufeff" + text, encoding="utf-8")
        text = HEAD.format(a="z") + "1,M,30,180,81,Nose,55,85,No_PNS,140\n"
        (b2 / "Berkeley_data Z axis Zshift 2cm.csv").write_text(text, encoding="utf-8")
        head = "Subject,Sex,Age (years),Height (cm),Weight (kg),Gy_Location,Gy_100,Gy_200\n"
        (er / "Erlangen data Y axis.csv").write_text(head + "1,F,25,165,60,N/A,75,No_PNS\n2,M,33,178,77,Forehead,68,99\n",
                                                    encoding="utf-8")
        self.cfg = {"berkeley": {"dir": str(root / "Berkeley"),
                                 "sources": [{"dir": "Zshift_0cm"}, {"dir": "Zshift_2cm", "variant": "shift_20mm"}]},
                    "external_sites": {"Erlangen": {"dir": str(er), "subject_prefix": "ER", "max_gradient_mTm": 80.0}},
                    "hardware": {"max_gradient_mTm": 200.0, "max_slew_Tm_s": 900.0}}

    def tearDown(self):
        self.td.cleanup()

    def test_sites_and_variants(self):
        b = load_berkeley(self.cfg)
        self.assertEqual(sorted(b["sites"]), ["Berkeley", "Erlangen"])
        s = b["sessions"]
        bk = s[s["site"] == "Berkeley"]
        self.assertEqual(set(bk["axis"]), {"X", "Z", "X shift_20mm", "Z shift_20mm"})
        self.assertEqual(set(bk["subject"]), {"BK01"})                 # same person in every sub-folder
        g = bk[(bk["axis"] == "X shift_20mm") & (bk["tau_us"] == 100)]["G50"].iloc[0]
        self.assertAlmostEqual(g, 70.0)                                # BOM file read (first column = Subject)
        self.assertEqual(((bk["axis"] == "Z shift_20mm") & (bk["status"] == "no_stimulation")).sum(), 1)
        er = s[s["site"] == "Erlangen"]
        self.assertEqual(set(er["subject"]), {"ER01", "ER02"})
        self.assertEqual(set(er["axis"]), {"Y"})
        cen = er[er["status"] == "no_stimulation"].iloc[0]
        self.assertAlmostEqual(cen["g_max"], 80.0)                      # the site's own gradient limit
        self.assertEqual(set(b["raw"]["site"]), {"Berkeley", "Erlangen"})
        self.assertEqual(set(b["raw"].loc[b["raw"]["site"] == "Berkeley", "variant"]), {"", "shift_20mm"})

    def test_erlangen_inherits_berkeley_defaults(self):
        from pns_glm.berkeley import external_site_options
        opts = {o["name"]: o for o in external_site_options(self.cfg)}
        self.assertEqual(opts["Erlangen"]["max_slew_Tm_s"], 900.0)
        self.assertEqual(opts["Erlangen"]["sources"], [(Path(self.cfg["external_sites"]["Erlangen"]["dir"]), "")])
        self.assertEqual(len(opts["Berkeley"]["sources"]), 2)

    def test_two_files_for_one_axis_is_an_error(self):
        b2 = Path(self.cfg["berkeley"]["dir"]) / "Zshift_2cm"
        (b2 / "copy X axis.csv").write_text(HEAD.format(a="x"), encoding="utf-8")
        with self.assertRaises(ValueError):
            load_berkeley(self.cfg)

