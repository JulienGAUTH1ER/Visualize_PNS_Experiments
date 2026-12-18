"""Subject threshold lines fitted on the 0/1 pulses, with profile-likelihood intervals on R and c."""
import unittest

import numpy as np
import pandas as pd

from pns_glm.line_combination import LINE_COLUMNS
from pns_glm.mean_lines import mean_threshold_analysis
from pns_glm.pulse_lines import fit_pulse_line, pulse_subject_lines

R_TRUE, C_TRUE = 40.0, 200.0            # mT/m, us
TAUS = (120.0, 250.0, 370.0, 500.0)


def _pulses(n_per_tau, seed=0, steep=0.25, subject="S1", axis="X", taus=TAUS, r=R_TRUE, c=C_TRUE):
    rng = np.random.default_rng(seed)
    rows = []
    for t in taus:
        g50 = r * (1 + t / c)
        g = np.linspace(0.6 * g50, 1.4 * g50, n_per_tau)
        y = rng.uniform(size=n_per_tau) < 1 / (1 + np.exp(-steep * (g - g50)))
        rows += [dict(subject=subject, axis=axis, tau_us=t, gradient_mTm=gi, stimulated=int(yi)) for gi, yi in zip(g, y)]
    return pd.DataFrame(rows)


class TestPulseLines(unittest.TestCase):
    def test_estimate_and_interval_cover_truth(self):
        d = _pulses(200)
        r = fit_pulse_line(d["gradient_mTm"], d["tau_us"], d["stimulated"])
        self.assertEqual(r["status"], "ok")
        self.assertAlmostEqual(r["rheobase_mTm"], R_TRUE, delta=4)
        self.assertAlmostEqual(r["chronaxie_us"], C_TRUE, delta=30)
        self.assertLess(r["rheobase_lo"], R_TRUE); self.assertGreater(r["rheobase_hi"], R_TRUE)
        self.assertLess(r["chronaxie_lo"], C_TRUE); self.assertGreater(r["chronaxie_hi"], C_TRUE)
        self.assertLess(r["rheobase_lo"], r["rheobase_mTm"]); self.assertLess(r["rheobase_mTm"], r["rheobase_hi"])

    def test_fewer_pulses_wider_interval(self):
        big, small = _pulses(200, seed=1), _pulses(15, seed=1)
        rb = fit_pulse_line(big["gradient_mTm"], big["tau_us"], big["stimulated"])
        rs = fit_pulse_line(small["gradient_mTm"], small["tau_us"], small["stimulated"])
        width = lambda r, k: (r[f"{k}_hi"] if np.isfinite(r[f"{k}_hi"]) else np.inf) - r[f"{k}_lo"]
        self.assertGreater(width(rs, "chronaxie"), width(rb, "chronaxie"))
        self.assertGreater(width(rs, "rheobase"), width(rb, "rheobase"))

    def test_separated_rise_time_and_no_stimulation_session_are_used(self):
        d = _pulses(30, seed=2)
        sep = d["tau_us"] == 250.0                                      # deterministic session: complete separation
        g50 = R_TRUE * (1 + 250.0 / C_TRUE)
        d.loc[sep, "stimulated"] = (d.loc[sep, "gradient_mTm"] > g50).astype(int)
        nostim = pd.DataFrame(dict(subject="S1", axis="X", tau_us=60.0, gradient_mTm=np.linspace(20, 45, 10), stimulated=0))
        r = fit_pulse_line(*(pd.concat([d, nostim])[k] for k in ("gradient_mTm", "tau_us", "stimulated")))
        self.assertEqual(r["status"], "ok")
        self.assertEqual(r["n_rise_times"], 5)                         # the no-stimulation rise time counts
        self.assertTrue(np.isfinite(r["chronaxie_us"]))

    def test_statuses(self):
        one = _pulses(20, taus=(120.0,))
        self.assertEqual(fit_pulse_line(one["gradient_mTm"], one["tau_us"], one["stimulated"])["status"],
                         "too_few_rise_times")
        d = _pulses(20)
        self.assertEqual(fit_pulse_line(d["gradient_mTm"], d["tau_us"], 0 * d["stimulated"])["status"], "no_stimulation")
        self.assertEqual(fit_pulse_line([], [], [])["status"], "too_few_rise_times")

    def test_table_and_mean_analysis(self):
        p = pd.concat([_pulses(40, seed=3, subject="S1"), _pulses(40, seed=4, subject="S2", r=50, c=150)])
        lines = pulse_subject_lines(p, with_ci=False)
        self.assertEqual(list(lines.columns), LINE_COLUMNS)
        self.assertEqual(set(lines["method"]), {"pulses_firth"})
        sessions = pd.DataFrame(columns=["subject", "axis", "tau_us", "status", "G50", "bracket_lo", "bracket_hi"])
        r = mean_threshold_analysis(sessions, axes=["X"], lines=lines)
        self.assertEqual(r["mean"].iloc[0]["n_subjects"], 2)
        self.assertAlmostEqual(r["mean"].iloc[0]["intercept_mTm"], lines["intercept_mTm"].mean())
        r1 = mean_threshold_analysis(sessions, axes=["X"], subjects=["S2"], lines=lines)
        self.assertEqual(list(r1["lines"]["subject"]), ["S2"])


if __name__ == "__main__":
    unittest.main()
