"""Hardware limits of the gradient system, as in the experiment GUI (tk_pns_project, core/hardware.py).

The largest gradient that can be played at rise time tau is min(slew_max * tau, G_max): above it
the subject could not be tested, which is shown as a grey 'unreachable' zone in the figures.
Limits are set in config.yaml (section `hardware`)."""
from __future__ import annotations

MAX_GRADIENT_MT_PER_M = 200.0
MAX_SLEW_T_PER_M_PER_S = 900.0          # numerically equal to mT/m per ms


def max_gradient_for_tau(tau_us: float, g_max=MAX_GRADIENT_MT_PER_M, slew_max=MAX_SLEW_T_PER_M_PER_S) -> float:
    """Maximum achievable gradient (mT/m) for a rise time tau_us (us)."""
    return min(slew_max * tau_us / 1000.0, g_max)


def sigmoid(x, threshold, slope):
    """P(stimulation) as drawn by the experiment GUI: 1 / (1 + exp(-(x - threshold) / slope)).
    `slope` is a scale in mT/m (= 1 / steepness of the logit model); threshold = G50."""
    import numpy as np
    z = -(np.asarray(x, float) - threshold) / slope
    return 1.0 / (1.0 + np.exp(np.clip(z, -700, 700)))


def rheobase_chronaxie(dG_min, SR_min):
    """Weiss / Lapicque form of the line G50 = dG_min + SR_min * tau  (as in the experiment GUI):
    G50 = G_rheo * (1 + tau / c) with G_rheo = dG_min (mT/m) and c = dG_min / SR_min (us).
    Returns (nan, nan) if the line is not defined; c is negative for a non-physiological line."""
    import numpy as np
    if not (np.isfinite(dG_min) and np.isfinite(SR_min)) or dG_min == 0 or SR_min == 0:
        return float("nan"), float("nan")
    return float(dG_min), float(dG_min / SR_min * 1000.0)
