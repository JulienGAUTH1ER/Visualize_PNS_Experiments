"""PNS threshold line from fitted betas:  G50(tau) = dG_min + SR_min * tau.

P = 0.5  <=>  b0 + bG*G + bTau*tau + sum_k (c_k x_k + d_k x_k tau) = 0, hence
    dG_min = -(b0 + sum_k c_k x_k) / bG          [mT/m]
    SR_min = -(bTau + sum_k d_k x_k) / bG        [mT/m per ms = T/m/s]
(x_k are centred/coded as in the design). Standard errors by the delta method; the
subject-level bootstrap intervals are added in step 4.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _weights(names, ref_values, u=0.0):
    """Vectors a, b such that intercept_eff = a.beta + u and slope_eff = b.beta."""
    a = np.zeros(len(names)); b = np.zeros(len(names))
    for j, t in enumerate(names):
        base, _, inter = t.partition(":")
        if t == "const":
            a[j] = 1.0
        elif t == "tau":
            b[j] = 1.0
        elif t != "G":
            x = ref_values.get(base, 0.0)
            (b if inter else a)[j] = x
    return a, b


def threshold_params(names, beta, cov, cov_values: dict | None = None, u: float = 0.0):
    """dG_min and SR_min (+ delta-method SE) at given covariate values.

    cov_values: centred/coded values, e.g. {"age": 0.0, "sex": 1.0, "bmi": 0.0}; missing -> 0
    (= the reference subject). Returns dict with estimates, SEs and `defined` (bG > 0)."""
    cov_values = cov_values or {}
    beta = np.asarray(beta, float)
    iG = names.index("G")
    a, b = _weights(names, cov_values)
    bG = beta[iG]
    out = dict(dG_min=np.nan, SR_min=np.nan, dG_min_se=np.nan, SR_min_se=np.nan, defined=False,
               line_identifiable="tau" in names, G50_const=np.nan)
    if not np.isfinite(bG) or bG <= 0:
        return out
    inter, slope = a @ beta + u, b @ beta
    if "tau" not in names:
        # A single rise time: only G50 at that rise time exists. The intercept of the line
        # (dG_min) and SR_min are NOT identifiable and must not be reported as numbers.
        out["G50_const"], out["defined"] = -inter / bG, True
        return out
    out["dG_min"], out["SR_min"] = -inter / bG, -slope / bG
    out["defined"] = True
    if cov is not None and np.all(np.isfinite(cov)):
        g1 = -a / bG; g1[iG] += inter / bG ** 2
        g2 = -b / bG; g2[iG] += slope / bG ** 2
        out["dG_min_se"] = float(np.sqrt(max(g1 @ cov @ g1, 0.0)))
        out["SR_min_se"] = float(np.sqrt(max(g2 @ cov @ g2, 0.0)))
    return out


def g50_curve(names, beta, tau_ms, cov_values=None, u=0.0):
    """G50 (mT/m) on a grid of rise times (ms); NaN where bG <= 0."""
    p = threshold_params(names, beta, None, cov_values, u)
    return p["dG_min"] + p["SR_min"] * np.asarray(tau_ms, float)
