import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from pns_glm.axes import axis_name, axis_label, pipeline_axis
from pns_glm.config import load_config
from pns_glm.demographics import load_demographics, normalize_sex
from pns_glm.parsing import discover_files, load_dataset, parse_session_file
from pns_glm.quality import full_issues, summary_table
from tests.helpers import make_text, write_config, write_info, write_session

FIVE_NO = [(20.0, "No"), (40.0, "No"), (60.0, "No"), (80.0, "No"), (100.0, "No")]
INFO_OK = [dict(Subject="subj_001", Sex="F", **{"Age (years)": 40, "Height (cm)": 165, "Weight (kg)": 60})]   # invented values


def codes(df, code):
    return df[df["code"] == code]


class TestAxes(unittest.TestCase):
    def test_names_follow_pns_to_excel(self):
        self.assertEqual(axis_name([1, 0, 0]), "X")
        self.assertEqual(axis_name([0, 1, 0]), "Y")
        self.assertEqual(axis_name([1, -1, 0]), "X-Y")
        self.assertEqual(axis_name([1, 0, -1]), "X-Z")
        self.assertEqual(axis_name([0, 1, 1]), "Y+Z")
        self.assertEqual(axis_name([1, -1, -1]), "X-Y-Z")
        self.assertEqual(axis_name([1, 1, 1]), "X+Y+Z")
        self.assertEqual(axis_name([-1, 0, 0]), "-X")
        self.assertEqual(axis_label([1, -1, 0]), "+X-Y")
        self.assertEqual(pipeline_axis("+X-Y"), "X-Y")


class TestDemographics(unittest.TestCase):
    def test_bmi_sex_and_missing(self):
        with tempfile.TemporaryDirectory() as d:
            write_info(d, [
                dict(Subject="a", Sex="Homme", **{"Age (years)": 30, "Height (cm)": 180, "Weight (kg)": 81}),
                dict(Subject="b", Sex="F", **{"Age (years)": "25,5", "Height (cm)": None, "Weight (kg)": 60}),
                dict(Subject="c", Sex="?", **{"Age (years)": 40, "Height (cm)": 170, "Weight (kg)": 70}),
            ])
            demo, issues = load_demographics(Path(d) / "subjects_info.xlsx")
        self.assertAlmostEqual(demo.loc["a", "bmi"], 81 / 1.8 ** 2)
        self.assertEqual(demo.loc["a", "sex"], "M")
        self.assertAlmostEqual(demo.loc["b", "age_years"], 25.5)   # decimal comma
        self.assertTrue(math.isnan(demo.loc["b", "bmi"]))           # no height -> no BMI
        self.assertTrue(pd.isna(demo.loc["c", "sex"]))              # unknown sex code
        self.assertEqual(normalize_sex("femme"), "F")

    def test_missing_file_does_not_crash(self):
        demo, issues = load_demographics("/nonexistent/subjects_info.xlsx")
        self.assertTrue(demo.empty)
        self.assertEqual(issues[0]["code"], "INFO_FILE_MISSING")


class TestSessionParsing(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_example_file(self):
        f = write_session(self.root, "subj_001", "s.txt", make_text(FIVE_NO))
        s = parse_session_file(f)
        m = s.meta
        self.assertEqual((m["subject"], m["axis"], m["tau_us"]), ("subj_001", "Y", 120.0))
        self.assertEqual(m["n_pulses"], 5)
        self.assertEqual(m["n_stim"], 0)
        self.assertEqual([p["gradient_mTm"] for p in s.pulses], [20, 40, 60, 80, 100])
        self.assertTrue(all(p["stimulated"] == 0 for p in s.pulses))
        self.assertIsNone(s.pulses[0]["est_threshold_sd"])          # 'n/a' kept as missing diagnostic
        self.assertEqual(m["session_date"], pd.Timestamp("2026-12-02 18:44:59"))
        self.assertEqual(codes(pd.DataFrame(s.issues), "NO_STIMULATION").shape[0], 1)

    def test_axis_variant_from_file_name(self):
        from pns_glm.axes import axis_sort_key, axis_variant, base_axis, components
        from pns_glm.parsing import file_variant
        x = make_text(FIVE_NO, vec="[1.0, 0.0, 0.0]")
        plain = write_session(self.root, "subj_001", "subject_risetime_120.0_axis_[1.0, 0.0, 0.0]_20261209.txt", x)
        shift = write_session(self.root, "subj_001", "subject_risetime_120.0_axis_[1.0, 0.0, 0.0]_shift_20mm_2026.txt",
                              make_text(FIVE_NO, vec="[1.0, 0.0, 0.0]", date="2026-12-02 19:00:00"))
        self.assertEqual(parse_session_file(plain, axis_variants=["shift_20mm"]).meta["axis"], "X")
        self.assertEqual(parse_session_file(shift, axis_variants=["shift_20mm"]).meta["axis"], "X shift_20mm")
        self.assertEqual(parse_session_file(shift).meta["axis"], "X")                 # no variant configured
        self.assertIsNone(file_variant("a_noshift_20mm_b.txt", ["shift_20mm"]))       # whole tag only
        self.assertEqual(file_variant("a_SHIFT_20MM.txt", ["shift_20mm"]), "shift_20mm")
        for n in ("a_shift 20mm_2026.txt", "a_shift-20mm_2026.txt", "a_shift20mm_2026.txt", "a shift_20mm.txt"):
            self.assertEqual(file_variant(n, ["shift_20mm"]), "shift_20mm", n)        # same tag, other separator
        self.assertIsNone(file_variant("a_shift_200mm_b.txt", ["shift_20mm"]))
        self.assertEqual((base_axis("X shift_20mm"), axis_variant("X shift_20mm"), axis_variant("X")),
                         ("X", "shift_20mm", ""))
        self.assertEqual(components("X+Y shift_20mm"), ["X", "Y"])
        self.assertEqual(sorted(["Y", "X+Y", "X shift_20mm", "X"], key=axis_sort_key), ["X", "X shift_20mm", "Y", "X+Y"])

    def test_axis_variant_in_dataset(self):
        x = lambda d: make_text(FIVE_NO, vec="[1.0, 0.0, 0.0]", date=d)
        write_session(self.root, "subj_001", "a_axis_X_2026.txt", x("2026-12-02 18:00:00"))
        write_session(self.root, "subj_001", "a_axis_X_shift_20mm_2026.txt", x("2026-12-02 19:00:00"))
        write_info(self.root, INFO_OK)
        res = load_dataset(load_config(write_config(self.root, variants=["shift_20mm"])))
        self.assertEqual(sorted(res.pulses["axis"].unique()), ["X", "X shift_20mm"])
        self.assertEqual(res.pulses.groupby("axis").size().tolist(), [5, 5])

    def test_subject_is_folder_name_not_field(self):
        f = write_session(self.root, "subj_007", "s.txt", make_text(FIVE_NO, field="test"))
        s = parse_session_file(f)
        self.assertEqual(s.meta["subject"], "subj_007")
        self.assertTrue(s.meta["subject_from_folder"])

    def test_file_outside_pns_data_falls_back_to_field(self):
        f = write_session(self.root, "subj_001", "s.txt", make_text(FIVE_NO), folder="elsewhere")
        s = parse_session_file(f)
        self.assertEqual(s.meta["subject"], "test")
        self.assertIn("SUBJECT_FROM_FIELD", [i["code"] for i in s.issues])

    def test_raw_folder_is_ignored(self):
        write_session(self.root, "subj_001", "a.txt", make_text(FIVE_NO))
        write_session(self.root, "subj_001", "a.txt", make_text(FIVE_NO), folder="pns_data_raw")
        files = discover_files(self.root / "Impulse_meas")
        self.assertEqual(len(files), 1)
        self.assertEqual(files[0].parent.name, "pns_data")

    def test_na_values_are_dropped_and_flagged(self):
        txt = make_text([(20.0, "No"), "  2               n/a          120            No           30.00            n/a",
                         (60.0, "Yes"), "  4              80.0          120           n/a           50.00            n/a"])
        f = write_session(self.root, "s1", "s.txt", txt)
        s = parse_session_file(f)
        self.assertEqual(len(s.pulses), 2)
        self.assertEqual(s.meta["n_invalid"], 2)
        self.assertEqual([i["code"] for i in s.issues].count("INVALID_PULSE_VALUE"), 2)

    def test_non_pns_file_returns_none(self):
        f = write_session(self.root, "s1", "notes.txt", "just some notes")
        self.assertIsNone(parse_session_file(f))

    def test_empty_session_no_crash(self):
        f = write_session(self.root, "s1", "s.txt", make_text([]))
        s = parse_session_file(f)
        self.assertEqual(s.pulses, [])
        self.assertIn("NO_VALID_PULSES", [i["code"] for i in s.issues])

    def test_cp1252_file(self):
        f = write_session(self.root, "s1", "s.txt", make_text(FIVE_NO, field="tést µ"), encoding="cp1252")
        self.assertEqual(len(parse_session_file(f).pulses), 5)

    def test_tau_mismatch_flagged_pulse_value_used(self):
        f = write_session(self.root, "s1", "s.txt", make_text([(20.0, "No", 250.0), (40.0, "Yes")], tau=120.0))
        s = parse_session_file(f)
        self.assertIn("TAU_MISMATCH", [i["code"] for i in s.issues])
        self.assertEqual(s.pulses[0]["tau_us"], 250.0)


class TestDataset(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _two_sessions(self):
        write_session(self.root, "subj_001", "morning.txt",
                      make_text([(20.0, "No"), (60.0, "Yes")], date="2026-12-02 09:00:00"))
        write_session(self.root, "subj_001", "afternoon.txt",
                      make_text([(30.0, "No"), (50.0, "No"), (70.0, "Yes")], date="2026-12-02 15:00:00"))
        write_info(self.root, INFO_OK)

    def test_pooling_all_keeps_every_pulse(self):
        self._two_sessions()
        res = load_dataset(load_config(write_config(self.root, "all")))
        self.assertEqual(len(res.pulses), 5)
        self.assertIn("MULTIPLE_SESSIONS", full_issues(res, load_config(write_config(self.root, "all")))["code"].tolist())

    def test_pooling_latest_keeps_most_recent_session(self):
        self._two_sessions()
        res = load_dataset(load_config(write_config(self.root, "latest")))
        self.assertEqual(len(res.pulses), 3)
        self.assertEqual(set(res.pulses["file"]), {"afternoon.txt"})

    def test_exact_duplicate_file_is_not_counted_twice(self):
        txt = make_text(FIVE_NO)
        write_session(self.root, "subj_001", "a.txt", txt)
        write_session(self.root, "subj_001", "a_1.txt", txt)          # same content saved twice
        write_info(self.root, INFO_OK)
        cfg = load_config(write_config(self.root, "all", dedup=True))
        res = load_dataset(cfg)
        self.assertEqual(len(res.pulses), 5)
        self.assertEqual(full_issues(res, cfg)["code"].tolist().count("DUPLICATE_SESSION"), 1)
        self.assertNotIn("MULTIPLE_SESSIONS", full_issues(res, cfg)["code"].tolist())
        cfg2 = load_config(write_config(self.root, "all", dedup=False))
        self.assertEqual(len(load_dataset(cfg2).pulses), 10)

    def test_same_date_but_different_pulses_is_not_a_duplicate(self):
        write_session(self.root, "subj_001", "a.txt", make_text(FIVE_NO))
        write_session(self.root, "subj_001", "b.txt", make_text([(10.0, "No"), (30.0, "Yes")]))
        write_info(self.root, INFO_OK)
        self.assertEqual(len(load_dataset(load_config(write_config(self.root))).pulses), 7)

    def test_invalid_pooling_rejected(self):
        with self.assertRaises(ValueError):
            load_config(write_config(self.root, "weird"))

    def test_tidy_table_and_demographics(self):
        write_session(self.root, "subj_001", "a.txt", make_text([(20.0, "No"), (60.0, "Yes")]))
        write_info(self.root, INFO_OK)
        res = load_dataset(load_config(write_config(self.root)))
        p = res.pulses
        self.assertEqual(list(p["stimulated"]), [0, 1])
        self.assertEqual(p["axis"].unique().tolist(), ["Y"])
        self.assertAlmostEqual(p["tau_ms"].iloc[0], 0.12)
        self.assertAlmostEqual(p["bmi"].iloc[0], 60 / 1.65 ** 2)
        self.assertTrue(p["demographics_complete"].all())

    def test_new_axis_tau_subject_need_no_code_change(self):
        for subj, vec, tau in [("s1", "[1.0, -1.0, 0.0]", 370.0), ("s2", "[1.0, 1.0, 1.0]", 500.0)]:
            write_session(self.root, subj, "a.txt", make_text([(20.0, "No"), (60.0, "Yes")], vec=vec, tau=tau))
        write_info(self.root, [])
        res = load_dataset(load_config(write_config(self.root)))
        self.assertEqual(sorted(res.pulses["axis"].unique()), ["X+Y+Z", "X-Y"])
        self.assertEqual(sorted(res.pulses["tau_us"].unique()), [370.0, 500.0])

    def test_quality_flags(self):
        write_session(self.root, "subj_001", "a.txt", make_text(FIVE_NO))                 # all No
        write_session(self.root, "ghost", "a.txt", make_text([(20.0, "No"), (60.0, "Yes")]))  # not in info
        write_info(self.root, INFO_OK + [dict(Subject="old", Sex="F", **{"Age (years)": 5, "Height (cm)": 150,
                                                                         "Weight (kg)": 50})])
        cfg = load_config(write_config(self.root))
        iss = full_issues(load_dataset(cfg), cfg)
        self.assertEqual(codes(iss, "SUBJECT_NOT_IN_INFO")["subject"].tolist(), ["ghost"])
        self.assertEqual(codes(iss, "NO_STIMULATION_ANY_TAU")["subject"].tolist(), ["subj_001"])
        self.assertEqual(codes(iss, "INFO_WITHOUT_DATA")["subject"].tolist(), ["old"])
        self.assertIn("IMPLAUSIBLE_VALUE", iss["code"].tolist())            # age 5 for 'old'
        self.assertGreaterEqual(codes(iss, "FEW_SUBJECTS").shape[0], 1)
        self.assertGreaterEqual(codes(iss, "CONSTANT_COVARIATE").shape[0], 1)

    def test_summary_table(self):
        write_session(self.root, "s1", "a.txt", make_text([(20.0, "No"), (60.0, "Yes")]))
        write_session(self.root, "s2", "a.txt", make_text([(20.0, "No"), (60.0, "No")]))
        write_info(self.root, [])
        res = load_dataset(load_config(write_config(self.root)))
        t = summary_table(res)
        self.assertEqual((t["n_subjects"].iloc[0], t["n_pulses"].iloc[0], t["n_stim"].iloc[0]), (2, 4, 1))

    def test_empty_folder_no_crash(self):
        (self.root / "Impulse_meas").mkdir()
        write_info(self.root, INFO_OK)
        cfg = load_config(write_config(self.root))
        res = load_dataset(cfg)
        self.assertTrue(res.pulses.empty)
        self.assertIn("NO_DATA_FILES", full_issues(res, cfg)["code"].tolist())


if __name__ == "__main__":
    unittest.main()
