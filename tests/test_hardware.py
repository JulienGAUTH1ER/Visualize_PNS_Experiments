"""Hardware limits and figure range come from config.yaml (no value written in the code)."""
import unittest

from pns_glm import hardware as H


class TestHardwareConfig(unittest.TestCase):
    def tearDown(self):
        H.DISPLAY.update(x_min_us=600.0, x_margin_us=150.0)

    def test_limits(self):
        self.assertEqual(H.limits({"hardware": {"max_gradient_mTm": 80, "max_slew_Tm_s": 200}}),
                         {"g_max": 80.0, "slew_max": 200.0})
        self.assertEqual(H.limits({}), {"g_max": H.MAX_GRADIENT_MT_PER_M, "slew_max": H.MAX_SLEW_T_PER_M_PER_S})

    def test_display(self):
        H.configure({"display": {"x_min_us": 300, "x_margin_us": 50}})
        self.assertEqual(H.x_axis_max([100, 400]), 450.0)
        self.assertEqual(H.x_axis_max([100]), 300.0)
        self.assertEqual(H.x_axis_max([]), 300.0)

    def test_combined_axis_limit(self):
        """Limits apply per channel; the gradient shown is the norm of [Gx Gy Gz] -> x sqrt(n) on n equal channels."""
        for axis, f in (("X", 1.0), ("X+Y", 2 ** 0.5), ("Y-Z", 2 ** 0.5), ("X+Y+Z", 3 ** 0.5), ("X shift_20mm", 1.0),
                        (None, 1.0), ((1, 1, 0), 2 ** 0.5), ("unknown", 1.0)):
            self.assertAlmostEqual(H.axis_factor(axis), f, msg=str(axis))
        self.assertAlmostEqual(H.max_gradient_for_tau(1000, 200, 900, "X+Y"), 200 * 2 ** 0.5)   # plateau
        self.assertAlmostEqual(H.max_gradient_for_tau(100, 200, 900, "X+Y+Z"), 90 * 3 ** 0.5)   # slew
        self.assertAlmostEqual(H.max_gradient_all_axes(200, ["X", "X+Y+Z"]), 200 * 3 ** 0.5)


if __name__ == "__main__":
    unittest.main()
