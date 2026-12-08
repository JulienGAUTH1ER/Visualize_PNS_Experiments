"""Synthetic PNS data with KNOWN true parameters, to validate the models.

True model (per axis):
    logit P = steepness * (G - G50_i(tau)) + u_i
    G50_i(tau) = dG_min + SR_min*tau + sum_k (a_k + s_k*tau) * x_k      (x_k centred / coded)
u_i ~ N(0, sigma_u^2) is a random subject intercept (logit scale).
Sessions can follow an ADAPTIVE staircase (next level depends on previous answers), like the
real experiment, or random levels.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .models.design import ModelSpec


@dataclass
class Truth:
    dG_min: float = 30.0                  # mT/m
    SR_min: float = 250.0                 # mT/m per ms (= T/m/s)
    steepness: float = 0.15               # logit units per mT/m
    sigma_u: float = 0.0                  # random-intercept SD (logit scale)
    a: dict = field(default_factory=dict)   # covariate shift of dG_min  {"age": mT/m per year, ...}
    s: dict = field(default_factory=dict)   # covariate shift of SR_min  {"age": ..., ...}
    reference: dict = field(default_factory=lambda: {"age": 35.0, "bmi": 24.0})

    def betas(self, spec: ModelSpec, names: list) -> np.ndarray:
        """True coefficients in the order of `names` (design terms)."""
        out = []
        for t in names:
            base, _, inter = t.partition(":")
            if t == "const":
                out.append(-self.steepness * self.dG_min)
            elif t == "G":
                out.append(self.steepness)
            elif t == "tau":
                out.append(-self.steepness * self.SR_min)
            else:
                out.append(-self.steepness * (self.s if inter else self.a).get(base, 0.0))
        return np.array(out)


def _staircase(rng, level_fn, g0=20.0, step0=20.0, n_pulses=14, gmax=200.0, gmin=2.0, min_step=2.0):
    """Adaptive up/down staircase with step halving at each reversal."""
    g, step, last, rows = g0, step0, None, []
    for _ in range(n_pulses):
        yes = rng.random() < level_fn(g)
        rows.append((g, int(yes)))
        if last is not None and yes != last:
            step = max(step / 2.0, min_step)
        last = yes
        g = float(np.clip(g - step if yes else g + step, gmin, gmax))
    return rows


def simulate(n_subjects=30, axes=("X",), taus_us=(120, 250, 370, 500), truth: Truth | None = None,
             seed=0, design="adaptive", n_pulses=14, p_female=0.5) -> pd.DataFrame:
    """Tidy pulse table (same columns as the real parser output) with a `true_u` column."""
    rng = np.random.default_rng(seed)
    tr = truth or Truth()
    rows = []
    for i in range(n_subjects):
        age = rng.uniform(20, 60)
        bmi = rng.normal(24, 3.5)
        sex = "F" if rng.random() < p_female else "M"
        x = {"age": age - tr.reference["age"], "bmi": bmi - tr.reference["bmi"], "sex": 1.0 if sex == "M" else 0.0}
        u = rng.normal(0, tr.sigma_u) if tr.sigma_u > 0 else 0.0
        for axis in axes:
            for tau_us in taus_us:
                tau = tau_us / 1000.0
                g50 = tr.dG_min + tr.SR_min * tau + sum((tr.a.get(k, 0.0) + tr.s.get(k, 0.0) * tau) * v
                                                        for k, v in x.items())
                pfun = lambda g: 1.0 / (1.0 + np.exp(-(tr.steepness * (g - g50) + u)))
                if design == "adaptive":
                    seq = _staircase(rng, pfun, n_pulses=n_pulses)
                else:                                           # random levels
                    gs = rng.uniform(5, 200, n_pulses)
                    seq = [(g, int(rng.random() < pfun(g))) for g in gs]
                for k, (g, yes) in enumerate(seq, 1):
                    rows.append(dict(subject=f"S{i:03d}", axis=axis, tau_us=float(tau_us), tau_ms=tau, pulse=k,
                                     gradient_mTm=g, stimulated=yes, sex=sex, age_years=age, bmi=bmi,
                                     demographics_complete=True, true_u=u))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------
# Several axes with a KNOWN geometry linking single-axis and combined-axis thresholds
# ----------------------------------------------------------------------------------------------
SINGLE_LINES = {"X": (40.0, 200.0), "Y": (30.0, 150.0), "Z": (50.0, 250.0)}     # (dG_min mT/m, SR_min T/m/s)


def true_g50_geometry(subject_lines: dict, axis: str, geometry: dict) -> float:
    """Threshold of `axis` for one subject at one tau, from the single-axis thresholds `subject_lines` {'X': g, ...}.
    geometry = {'model': 'quadrature' | 'elliptic', 'rho': correlation of the tilted ellipsoid (elliptic only)}:
    1/G^2 = sum (u_i/g_i)^2 + 2 rho sum_{i<j} u_i u_j /(g_i g_j)  (rho = 0: quadrature)."""
    from .axes import axis_vector, components
    if axis in subject_lines:
        return subject_lines[axis]
    comps = components(axis)
    u = axis_vector(axis)[["XYZ".index(a) for a in comps]]
    g = np.array([subject_lines[a] for a in comps], float)
    rho = geometry.get("rho", 0.0) if geometry.get("model", "quadrature") == "elliptic" else 0.0
    s = float(np.sum((u / g) ** 2))
    for i in range(len(comps)):
        for j in range(i + 1, len(comps)):
            s += 2 * rho * u[i] * u[j] / (g[i] * g[j])
    return max(s, 1e-12) ** -0.5


def simulate_geometry(n_subjects=15, axes=("X", "Y", "Z", "X+Y", "X-Y", "Y+Z", "X+Y+Z"), taus_us=(120, 250, 370, 500),
                      geometry: dict | None = None, steepness=0.15, subject_sd=0.12, axis_sd=0.15, seed=0,
                      n_pulses=14, missing: dict | None = None) -> pd.DataFrame:
    """Adaptive pulse data for single AND combined axes. The single-axis lines are those of SINGLE_LINES times a
    subject factor (common, SD `subject_sd`) and an independent per-axis factor (SD `axis_sd`); the combined
    axes follow `geometry` = {'model': 'quadrature'|'elliptic', 'rho':}.
    `missing` = {(axis, tau_us): fraction of subjects without that session} simulates measurements not done."""
    rng = np.random.default_rng(seed)
    geometry = geometry or {"model": "quadrature"}
    missing = missing or {}
    rows = []
    for i in range(n_subjects):
        f0 = np.exp(rng.normal(0, subject_sd))
        fa = {a: f0 * np.exp(rng.normal(0, axis_sd)) for a in "XYZ"}
        for tau_us in taus_us:
            tau = tau_us / 1000.0
            sl = {a: fa[a] * (d + s * tau) for a, (d, s) in SINGLE_LINES.items()}
            for axis in axes:
                if rng.random() < missing.get((axis, tau_us), 0.0):
                    continue
                g50 = true_g50_geometry(sl, axis, geometry)
                pfun = lambda g, g50=g50: 1.0 / (1.0 + np.exp(-steepness * (g - g50)))
                for k, (g, yes) in enumerate(_staircase(rng, pfun, n_pulses=n_pulses), 1):
                    rows.append(dict(subject=f"S{i:03d}", axis=axis, tau_us=float(tau_us), tau_ms=tau, pulse=k,
                                     gradient_mTm=g, stimulated=yes, true_G50=g50, demographics_complete=True))
    return pd.DataFrame(rows)
