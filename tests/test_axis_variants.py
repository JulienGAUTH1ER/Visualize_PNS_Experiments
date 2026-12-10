"""Variant axis (e.g. "X shift_20mm") vs its base axis (fictitious pulses)."""
import unittest

import numpy as np
import pandas as pd

from pns_glm.axis_variants import compare_variant, fit_variant_model, threshold_table, variant_pairs


def _pulses(shift_mTm=20.0, seed=0, subjects=("s1", "s2"), n_rep=6):
    """Pulses on X and 'X shift' with true threshold 40 + 0.3 tau (+ subject offset), + shift_mTm on the variant."""
    rng = np.random.default_rng(seed)
    rows = []
    for k, s in enumerate(subjects):
        for axis, d in (("X", 0.0), ("X shift", shift_mTm)):
            for tau in (120.0, 250.0, 370.0):
                g50 = 40.0 + 0.3 * tau + 10.0 * k + d
                for G in np.repeat(np.arange(20.0, 201.0, 10.0), n_rep):
                    p = 1 / (1 + np.exp(-(G - g50) / 4.0))
                    rows.append(dict(subject=s, axis=axis, tau_us=tau, gradient_mTm=G, stimulated=int(rng.random() < p)))
    return pd.DataFrame(rows)


class TestVariants(unittest.TestCase):
    def test_pairs(self):
        self.assertEqual(variant_pairs(["Y", "X shift_20mm", "X", "Z shift_5mm"]), [("X", "X shift_20mm")])

    def test_effect_recovered(self):
        m = fit_variant_model(_pulses(20.0), "X", "X shift")
        self.assertEqual(m["status"], "ok")
        self.assertEqual(m["subjects"], ["s1", "s2"])
        self.assertEqual(m["df"], 2)
        e = m["effect"].set_index("tau_us")["shift_effect_mTm"]
        self.assertTrue(np.allclose(e, 20.0, atol=4.0), e)
        self.assertLess(m["p_value"], 1e-3)
        ln = m["lines"].set_index(["subject", "axis"])
        self.assertAlmostEqual(ln.loc[("s1", "X"), "SR_min_Tms"], 300.0, delta=30)   # 0.3 mT/m per us

    def test_no_effect(self):
        m = fit_variant_model(_pulses(0.0, seed=3), "X", "X shift")
        e = m["effect"]
        self.assertTrue(((e["effect_lo"] < 0) & (e["effect_hi"] > 0)).all())

    def test_single_rise_time_and_missing(self):
        p = _pulses(20.0)
        p = p[(p["axis"] == "X") | (p["tau_us"] == 250.0)]
        self.assertEqual(fit_variant_model(p, "X", "X shift")["df"], 1)
        self.assertEqual(fit_variant_model(p[p["axis"] == "X"], "X", "X shift")["status"], "no_subject_on_both_axes")

    def test_threshold_table(self):
        ses = pd.DataFrame([
            dict(subject="s1", axis="X", tau_us=120.0, status="ok", G50=70.0, g_max=200.0, g_min=20.0),
            dict(subject="s1", axis="X shift", tau_us=120.0, status="separated", G50=99.0, bracket_lo=90.0,
                 bracket_hi=110.0, g_max=200.0, g_min=20.0),
            dict(subject="s1", axis="X shift", tau_us=250.0, status="no_stimulation", G50=np.nan, g_max=200.0,
                 g_min=20.0)])
        t = threshold_table(ses, "X", "X shift").set_index("tau_us")
        self.assertAlmostEqual(t.loc[120.0, "variant_G_mTm"], 100.0)               # bracket midpoint
        self.assertAlmostEqual(t.loc[120.0, "ratio_variant_to_base"], 100.0 / 70.0)
        self.assertEqual(t.loc[250.0, "variant_status"], "no stimulation up to 200")
        self.assertEqual(t.loc[250.0, "base_status"], "not measured")

    def test_compare(self):
        p = _pulses(20.0)
        ses = pd.DataFrame([dict(subject="s1", axis="X", tau_us=120.0, status="ok", G50=70.0, g_max=200.0, g_min=20.0)])
        c = compare_variant(p, ses, "X", "X shift")
        self.assertEqual(len(c["thresholds"]), 1)
        self.assertEqual(c["model"]["status"], "ok")


if __name__ == "__main__":
    unittest.main()
