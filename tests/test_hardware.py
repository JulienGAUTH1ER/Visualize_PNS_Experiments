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


if __name__ == "__main__":
    unittest.main()
