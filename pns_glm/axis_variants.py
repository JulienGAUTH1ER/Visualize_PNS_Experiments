"""Comparison of a variant axis (e.g. "X shift_20mm", see parsing.axis_variants) with its base axis ("X").

1. Session thresholds side by side, per subject and rise time (ok -> G50, separated -> middle of [highest No, lowest
   Yes]; no_stimulation -> threshold above the highest gradient played, all_stimulation -> below the lowest), and the
   ratio variant / base where both are known.
2. One logistic model on the pulses of BOTH axes of the subjects measured on both (Firth penalty):

       logit P(stim) = a_j + bG * G + bT * tau + s * (c0 + c1 * tau)        s = 1 on the variant axis, 0 on the base

   a_j = one intercept per subject, tau in ms. Same steepness bG on both axes (assumption). Then
       G50_base(j, tau)    = -(a_j + bT tau) / bG
       G50_variant(j, tau) = -(a_j + bT tau + c0 + c1 tau) / bG
       shift effect        = G50_variant - G50_base = -(c0 + c1 tau) / bG   (the same for every subject)
   Wald test of "no effect" (c0 = c1 = 0, chi-square with 2 degrees of freedom), 95 % intervals by the delta method.
   With a single rise time on the variant axis, c1 is not identifiable: the model keeps c0 only (1 degree of freedom).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

from .axes import axis_sort_key, axis_variant, base_axis

THRESHOLD_COLUMNS = ["subject", "tau_us", "base_status", "base_G_mTm", "variant_status", "variant_G_mTm",
                     "ratio_variant_to_base"]
EFFECT_COLUMNS = ["tau_us", "shift_effect_mTm", "effect_lo", "effect_hi"]
LINE_COLUMNS = ["subject", "axis", "rheobase_mTm", "chronaxie_us", "SR_min_Tms"]
EQUATIONS = [
    ("model", "logit P = a_subject + bG G + bT tau + s (c0 + c1 tau);  s = 1 on the variant axis"),
    ("threshold", "G50 = -(a_subject + bT tau + s (c0 + c1 tau)) / bG"),
    ("effect of the variant", "G50_variant - G50_base = -(c0 + c1 tau) / bG  (same for every subject)"),
    ("test of no effect", "Wald chi-square on (c0, c1), 2 degrees of freedom (1 if the variant has one rise time)"),
]


def variant_pairs(axes) -> list:
    """(base, variant) for every variant axis whose base axis is present: [('X', 'X shift_20mm'), ...]."""
    s = set(axes)
    return [(base_axis(a), a) for a in sorted(axes, key=axis_sort_key) if axis_variant(a) and base_axis(a) in s]


def _thr_value(r) -> tuple:
    st = r["status"]
    if st == "ok":
        return st, float(r["G50"])
    if st == "separated":
        lo, hi = r.get("bracket_lo", np.nan), r.get("bracket_hi", np.nan)
        return st, float(0.5 * (lo + hi)) if np.isfinite(lo) and np.isfinite(hi) else float(r["G50"])
    return st, np.nan


def threshold_table(sessions: pd.DataFrame, base: str, variant: str, subjects=None) -> pd.DataFrame:
    """Session thresholds of the two axes side by side (one row per subject x rise time measured on either)."""
    s = sessions[sessions["axis"].isin([base, variant])]
    if subjects is not None:
        s = s[s["subject"].isin(list(subjects))]
    rows = []
    for (sub, tau), g in s.groupby(["subject", "tau_us"]):
        row = dict(subject=sub, tau_us=tau, base_status="not measured", base_G_mTm=np.nan,
                   variant_status="not measured", variant_G_mTm=np.nan, ratio_variant_to_base=np.nan)
        for which, ax in (("base", base), ("variant", variant)):
            h = g[g["axis"] == ax]
            if len(h):
                st, v = _thr_value(h.iloc[0])
                if st == "no_stimulation":
                    st = f"no stimulation up to {h.iloc[0]['g_max']:.0f}"
                elif st == "all_stimulation":
                    st = f"stimulated from {h.iloc[0]['g_min']:.0f}"
                row[f"{which}_status"], row[f"{which}_G_mTm"] = st, v
        if np.isfinite(row["base_G_mTm"]) and np.isfinite(row["variant_G_mTm"]):
            row["ratio_variant_to_base"] = row["variant_G_mTm"] / row["base_G_mTm"]
        rows.append(row)
    return pd.DataFrame(rows, columns=THRESHOLD_COLUMNS)


def fit_variant_model(pulses: pd.DataFrame, base: str, variant: str, subjects=None, taus_us=None) -> dict:
    """Joint model of the module docstring on the subjects measured on both axes.
    dict(status, subjects, n_pulses, names, beta, cov, wald_chi2, df, p_value, effect (DataFrame), lines (DataFrame),
    curves (DataFrame: subject, axis, tau_us, G50_mTm))."""
    from .models.glm import fit_logit
    p = pulses[pulses["axis"].isin([base, variant])]
    if subjects is not None:
        p = p[p["subject"].isin(list(subjects))]
    both = sorted(set(p.loc[p["axis"] == base, "subject"]) & set(p.loc[p["axis"] == variant, "subject"]))
    out = dict(status="no_subject_on_both_axes", subjects=both, base=base, variant=variant, n_pulses=0,
               wald_chi2=np.nan, df=0, p_value=np.nan, effect=pd.DataFrame(columns=EFFECT_COLUMNS),
               lines=pd.DataFrame(columns=LINE_COLUMNS), curves=pd.DataFrame())
    if not both:
        return out
    p = p[p["subject"].isin(both)]
    s = (p["axis"] == variant).to_numpy(float)
    tau = p["tau_us"].to_numpy(float) / 1000.0
    G = p["gradient_mTm"].to_numpy(float)
    y = p["stimulated"].to_numpy(float)
    one_tau = p.loc[p["axis"] == variant, "tau_us"].nunique() < 2
    cols = [(p["subject"] == j).to_numpy(float) for j in both] + [G, tau, s] + ([] if one_tau else [s * tau])
    names = [f"a[{j}]" for j in both] + ["bG", "bT", "c0"] + ([] if one_tau else ["c1"])
    X = np.column_stack(cols)
    if y.min() == y.max():
        out.update(status="no_variation", n_pulses=len(y))
        return out
    f = fit_logit(X, y, firth=True)
    beta, cov = f["beta"], f["cov"]
    k = len(both)
    iG, iT, ic = k, k + 1, list(range(k + 2, len(names)))
    c = beta[ic]
    C = cov[np.ix_(ic, ic)]
    try:
        w = float(c @ np.linalg.solve(C, c))
    except np.linalg.LinAlgError:
        w = np.nan
    df = len(ic)
    out.update(status="ok" if beta[iG] > 0 else "slope_not_positive", n_pulses=len(y), names=names, beta=beta,
               cov=cov, wald_chi2=w, df=df, p_value=float(chi2.sf(w, df)) if np.isfinite(w) else np.nan,
               converged=f.get("converged", True))
    if taus_us is None:
        taus_us = np.sort(p["tau_us"].unique())
    taus = np.asarray(taus_us, float)

    def effect(b, t_ms):
        cc = b[k + 2] + (b[k + 3] * t_ms if not one_tau else 0.0)
        return -cc / b[iG]

    z = norm.ppf(0.975)
    eff = []
    for t in taus:
        e = effect(beta, t / 1000)
        gr = _grad(lambda b: effect(b, t / 1000), beta)
        se = float(np.sqrt(max(gr @ cov @ gr, 0.0)))
        eff.append(dict(tau_us=t, shift_effect_mTm=e, effect_lo=e - z * se, effect_hi=e + z * se))
    out["effect"] = pd.DataFrame(eff, columns=EFFECT_COLUMNS)
    lines, curves = [], []
    grid = np.linspace(0.0, max(600.0, float(taus.max()) + 150.0), 61)
    for i, j in enumerate(both):
        for ax, sv in ((base, 0.0), (variant, 1.0)):
            a = beta[i] + sv * beta[k + 2]
            bt = beta[iT] + (sv * beta[k + 3] if not one_tau else 0.0)
            R = -a / beta[iG]                       # G50 at tau = 0 (mT/m)
            SR = -bt / beta[iG]                     # slope in mT/m per ms = T/m/s
            lines.append(dict(subject=j, axis=ax, rheobase_mTm=R, SR_min_Tms=SR,
                              chronaxie_us=1000 * R / SR if SR > 0 and R > 0 else np.nan))
            curves.append(pd.DataFrame(dict(subject=j, axis=ax, tau_us=grid, G50_mTm=R + SR * grid / 1000)))
    out["lines"] = pd.DataFrame(lines, columns=LINE_COLUMNS)
    out["curves"] = pd.concat(curves, ignore_index=True)
    return out


def _grad(f, x, h=1e-6):
    g = np.zeros_like(x)
    for i in range(len(x)):
        d = np.zeros_like(x)
        d[i] = h * max(1.0, abs(x[i]))
        g[i] = (f(x + d) - f(x - d)) / (2 * d[i])
    return g


def compare_variant(pulses: pd.DataFrame, sessions: pd.DataFrame, base: str, variant: str, subjects=None) -> dict:
    """dict(thresholds, model) for one (base, variant) pair."""
    m = fit_variant_model(pulses, base, variant, subjects)
    sub = m["subjects"] or subjects
    return dict(base=base, variant=variant, thresholds=threshold_table(sessions, base, variant, sub), model=m)
