"""Hardware limits of the gradient system, as in the experiment GUI (tk_pns_project, core/hardware.py).

The largest gradient that can be played at rise time tau is min(slew_max * tau, G_max) per channel; on a combined
axis the gradient shown is the norm of [Gx Gy Gz], whose limit is larger (see `axis_factor`). Above it
the subject could not be tested, which is shown as a grey 'unreachable' zone in the figures.
Limits are set in config.yaml (section `hardware`)."""
from __future__ import annotations

MAX_GRADIENT_MT_PER_M = 200.0           # fallbacks only: the values used come from config.yaml (`hardware`)
MAX_SLEW_T_PER_M_PER_S = 900.0          # numerically equal to mT/m per ms

# rise-time axis of the figures (config.yaml `display`, applied by config.load_config through `configure`)
DISPLAY = {"x_min_us": 600.0, "x_margin_us": 150.0}


def limits(raw_cfg: dict | None) -> dict:
    """g_max / slew_max of config.yaml `hardware` (keyword arguments of the figure functions)."""
    hw = (raw_cfg or {}).get("hardware", {}) or {}
    return dict(g_max=float(hw.get("max_gradient_mTm", MAX_GRADIENT_MT_PER_M)),
                slew_max=float(hw.get("max_slew_Tm_s", MAX_SLEW_T_PER_M_PER_S)))


def configure(raw_cfg: dict | None) -> None:
    """Apply config.yaml `display` (right end of the rise-time axis of every figure)."""
    d = (raw_cfg or {}).get("display", {}) or {}
    for k in DISPLAY:
        if d.get(k) is not None:
            DISPLAY[k] = float(d[k])


def x_axis_max(taus=()) -> float:
    """Right end of the rise-time axis: at least display.x_min_us, and the longest rise time + display.x_margin_us."""
    t = [float(x) for x in taus if x == x]
    return max([DISPLAY["x_min_us"]] + [x + DISPLAY["x_margin_us"] for x in t])


def axis_factor(axis=None) -> float:
    """Ratio between the largest gradient NORM that can be played on `axis` and the per-channel limit.

    g_max / slew_max apply to EACH physical channel (X, Y, Z), while the gradient used everywhere is the norm of
    [Gx Gy Gz]: on a unit direction a, channel c plays G * |a_c|, so the norm can reach limit / max_c |a_c|
    (1 on X, sqrt 2 on X+Y, sqrt 3 on X+Y+Z), as in the experiment GUI. `axis` = an axis name ('X+Y',
    'X shift_20mm' ...) or a vector; None or an unreadable name -> 1 (single-channel limit)."""
    if axis is None:
        return 1.0
    import numpy as np
    if isinstance(axis, str):
        from .axes import axis_vector
        try:
            v = axis_vector(axis)
        except ValueError:
            return 1.0
    else:
        v = np.asarray(axis, float)
        n = np.linalg.norm(v)
        if not np.isfinite(n) or n == 0:
            return 1.0
        v = v / n
    w = float(np.max(np.abs(v)))
    return 1.0 / w if w > 0 else 1.0


def max_gradient_for_tau(tau_us: float, g_max=MAX_GRADIENT_MT_PER_M, slew_max=MAX_SLEW_T_PER_M_PER_S,
                         axis=None) -> float:
    """Maximum achievable gradient norm (mT/m) for a rise time tau_us (us) on `axis` (see `axis_factor`):
    min(slew_max * tau, g_max) per channel, times axis_factor(axis)."""
    return min(slew_max * tau_us / 1000.0, g_max) * axis_factor(axis)


def max_gradient_all_axes(g_max=MAX_GRADIENT_MT_PER_M, axes=()) -> float:
    """Largest plateau limit among `axes` (for the y range of figures with several axes)."""
    return g_max * max([axis_factor(a) for a in axes] or [1.0])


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
