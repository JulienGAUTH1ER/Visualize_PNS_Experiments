"""Threshold line of ONE subject on ONE axis, fitted directly on his/her 0/1 pulses (all rise times together).

Model (logistic, Firth-penalised):

    logit P(stim) = b0 + bG * G + bT * tau          (G in mT/m, tau in ms)
                  = bG * (G - G50(tau)),   G50(tau) = a + b * tau = R * (1 + tau / c)

    R = a = -b0 / bG (rheobase, mT/m),   b = -bT / bG (mT/m per ms),   c = a / b = b0 / bT (chronaxie)

Why on the pulses and not on the session thresholds:
  * no session threshold is needed, so a completely separated session (every No below every Yes) does not need a
    made-up value (the middle of its bracket): its pulses enter the likelihood like any other;
  * sessions with no stimulation up to the largest gradient played still bring information (their No);
  * the uncertainty of R and c comes from the same likelihood.
Assumption: one steepness bG per subject x axis, shared by its rise times.

Intervals on R and c: profile of the penalised likelihood (Heinze & Schemper 2002), more reliable than Wald intervals
with ~15 pulses per rise time and separation. For a fixed R the model is bG*(G - R) + bT*tau, for a fixed c (ms)
it is bT*(c + tau) + bG*G: the other two coefficients are re-estimated at each value. A bound that is not reached
inside the search range is NaN (interval open on that side: the data do not bound the parameter).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.special import expit
from scipy.stats import chi2

from .axes import axis_sort_key, subject_sort_key
from .models.glm import fit_logit

METHOD = "pulses_firth"

PULSE_LINE_EQUATIONS = [
    ("Line of one subject on one axis (fitted on the 0/1 pulses)",
     "logit P = bG*(G - R*(1 + tau/c)),  R = -b0/bG (rheobase),  c = b0/bT (chronaxie)  [Firth-penalised likelihood]"),
    ("95 % interval of R and c", "profile penalised likelihood: 2*(l_max - l_profile) <= chi2(1, 0.95) = 3.84"),
]


def _pen_ll(X, y, beta):
    """Firth-penalised log-likelihood (same objective as models.glm.fit_logit(firth=True))."""
    eta = X @ beta
    p = expit(eta)
    info = X.T @ (X * (p * (1 - p))[:, None])
    sign, logdet = np.linalg.slogdet(info)
    ll = float(np.sum(y * eta - np.logaddexp(0.0, eta)))
    return ll + 0.5 * logdet if sign > 0 else -1e12


class _Profile:
    """Profile penalised log-likelihood of R (mT/m) or c (ms) for one subject x axis."""

    def __init__(self, X, y, beta):
        self.X, self.y, self.beta = X, y, np.asarray(beta, float)
        self.l_max = _pen_ll(X, y, self.beta)
        self.start = np.array([self.beta[1], self.beta[2]])          # (bG, bT) of the full fit
        self.scale = np.maximum(np.abs(self.start), 1e-6)

    def _beta(self, which, value, free):
        g, t = free
        return np.array([-g * value, g, t]) if which == "R" else np.array([value * t, g, t])

    def __call__(self, which, value):
        f = lambda z: -_pen_ll(self.X, self.y, self._beta(which, value, z * self.scale))
        r = minimize(f, self.start / self.scale, method="Nelder-Mead",
                     options=dict(xatol=1e-6, fatol=1e-8, maxiter=2000))
        self.start = r.x * self.scale                                  # warm start for the next value
        return -r.fun

    def interval(self, which, est, crit, hi_cap):
        """(lo, hi): values where l_max - profile = crit, searched outward from `est` (geometric steps) inside
        (0, hi_cap]; NaN on a side where it is not reached."""
        drop = lambda v: self.l_max - self(which, v) - crit
        out = []
        for direction in (-1, 1):
            self.start = np.array([self.beta[1], self.beta[2]])
            prev, step = est, 0.05
            bound = np.nan
            for _ in range(40):
                cur = est * (1 + step) if direction > 0 else est / (1 + step)
                if direction > 0 and cur > hi_cap:
                    break
                if drop(cur) > 0:
                    try:
                        bound = brentq(drop, *sorted((prev, cur)), xtol=1e-3 * est)
                    except ValueError:
                        bound = cur
                    break
                prev, step = cur, step * 1.6
            out.append(float(bound))
        return tuple(out)


EMPTY = dict(n_rise_times=0, rise_times_us="", tau_min_us=np.nan, tau_max_us=np.nan, intercept_mTm=np.nan,
             slope_mTm_per_us=np.nan, rheobase_mTm=np.nan, chronaxie_us=np.nan, status="too_few_rise_times",
             method=METHOD, n_pulses=0, rheobase_lo=np.nan, rheobase_hi=np.nan, chronaxie_lo=np.nan,
             chronaxie_hi=np.nan, note="")


def fit_pulse_line(g_mTm, tau_us, stimulated, level=0.95, with_ci=True) -> dict:
    """Line of one subject x axis from its pulses (see module docstring). Never raises.
    status: ok | too_few_rise_times (< 2 rise times) | no_stimulation | all_stimulation | slope_not_positive
    (bG <= 0) | not_physiological (R <= 0 or b <= 0: chronaxie undefined)."""
    g, tau, y = (np.asarray(v, float) for v in (g_mTm, tau_us, stimulated))
    m = np.isfinite(g) & np.isfinite(tau) & np.isfinite(y)
    g, tau, y = g[m], tau[m], y[m]
    u = np.unique(tau)
    out = dict(EMPTY, n_rise_times=int(len(u)), rise_times_us=" ".join(f"{v:g}" for v in u),
               tau_min_us=float(u.min()) if len(u) else np.nan, tau_max_us=float(u.max()) if len(u) else np.nan,
               n_pulses=int(len(y)))
    if len(u) < 2:
        return out
    if y.sum() == 0:
        out.update(status="no_stimulation", note="no stimulation at any rise time")
        return out
    if y.sum() == len(y):
        out.update(status="all_stimulation", note="stimulation at every pulse")
        return out
    X = np.column_stack([np.ones(len(g)), g, tau / 1000.0])
    fit = fit_logit(X, y, firth=True)
    b0, bG, bT = fit["beta"]
    if not fit["converged"]:
        out["note"] = "optimiser did not converge; "
    if not np.isfinite(bG) or bG <= 0:
        out.update(status="slope_not_positive", note=out["note"] + "fitted steepness <= 0: no threshold")
        return out
    a, b_ms = -b0 / bG, -bT / bG
    out.update(intercept_mTm=float(a), slope_mTm_per_us=float(b_ms / 1000.0))
    if a <= 0 or b_ms <= 0:
        out.update(status="not_physiological", note=out["note"] + "intercept or slope <= 0: chronaxie undefined")
        return out
    c_ms = a / b_ms
    out.update(rheobase_mTm=float(a), chronaxie_us=float(c_ms * 1000.0), status="ok")
    if with_ci:
        crit = 0.5 * chi2.ppf(level, 1)
        prof = _Profile(X, y, fit["beta"])
        out["rheobase_lo"], out["rheobase_hi"] = prof.interval("R", a, crit, hi_cap=max(10 * a, g.max() * 3))
        lo, hi = prof.interval("c", c_ms, crit, hi_cap=50 * c_ms)
        out["chronaxie_lo"], out["chronaxie_hi"] = lo * 1000.0, hi * 1000.0
        if not (np.isfinite(out["rheobase_lo"]) and np.isfinite(out["rheobase_hi"])
                and np.isfinite(out["chronaxie_lo"]) and np.isfinite(out["chronaxie_hi"])):
            out["note"] += "interval open on one side (the data do not bound R or c); "
    return out


def pulse_subject_lines(pulses: pd.DataFrame, axes=None, subjects=None, level=0.95, with_ci=True) -> pd.DataFrame:
    """One line per subject x axis fitted on the pulses (columns: line_combination.LINE_COLUMNS)."""
    from .line_combination import LINE_COLUMNS
    d = pulses
    if axes is not None and len(d):
        d = d[d["axis"].isin(list(axes))]
    if subjects is not None and len(d):
        d = d[d["subject"].isin(list(subjects))]
    rows = []
    for (s, a), p in (d.groupby(["subject", "axis"]) if len(d) else []):
        rows.append(dict(subject=s, axis=a, **fit_pulse_line(p["gradient_mTm"], p["tau_us"], p["stimulated"],
                                                             level, with_ci)))
    out = pd.DataFrame(rows, columns=LINE_COLUMNS)
    if len(out):
        out = out.iloc[sorted(range(len(out)), key=lambda i: (subject_sort_key(out["subject"].iloc[i]),
                                                              axis_sort_key(out["axis"].iloc[i])))]
    return out.reset_index(drop=True)
