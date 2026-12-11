"""Guard against participant data in commits (fictitious names only)."""
import unittest

from pns_glm.privacy import path_problem, text_problems


class TestPrivacy(unittest.TestCase):
    def test_paths(self):
        for p in ("outputs/sessions.csv", "simulations/sim.csv", "external/berkeley/a.xlsx", "config.local.yaml",
                  "RESULTS_local.md", "slides.local.yaml", "data/subjects_info.xlsx", "deck.pptx", "fig.png",
                  "x/pns_data/run1.txt", "Impulse_meas/s1/a.txt"):
            self.assertIsNotNone(path_problem(p), p)
        for p in ("pns_glm/cli.py", "README.md", "config.yaml", "tests/test_x.py", ".githooks/pre-commit"):
            self.assertIsNone(path_problem(p), p)

    def test_text(self):
        ids = {"subj_007"}
        self.assertTrue(text_problems("results of subj_007 on X", ids))
        self.assertFalse(text_problems("results of subj_0071 on X", ids))
        self.assertTrue(text_problems("data in C:" + "\\Users\\someone\\data", ids))   # built here: the guard
                                                                                       # must not block this file
        self.assertFalse(text_problems(r"set it as C:\Users\<name>\data", ids))
        self.assertTrue(text_problems("contact: a.person" + "@" + "hospital.org", ids))
        self.assertFalse(text_problems("Co-Authored-By: X <noreply@anthropic.com>", ids))


if __name__ == "__main__":
    unittest.main()
