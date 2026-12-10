"""Single scale factor between simulated and measured PNS thresholds.

    alpha = exp( mean over points p of log(G_meas,p / G_sim(axis_p, tau_p)) )      (geometric mean of the ratios)

* G_sim: lowest simulated threshold of a reference (one body model, the mean of the models, or SAME_SEX: each subject
  compared with the model of its sex, `same_sex_models`, e.g. M -> MZygote, F -> FZygote), gradient norm
  (`simulations.py`). Points outside the simulated rise times are left out (never extrapolated).
* G_meas: session thresholds of one or several sources (column `site`: "ours", "Berkeley"; "ours" if absent):
  status ok -> G50, separated -> middle of [highest No, lowest Yes]. no_stimulation / No_PNS are censored and left
  out: their number is reported (leaving them out biases alpha downwards: the least sensitive subjects count less).
  Two ways to pool the subjects:
    - "subjects": every threshold of every subject is one point;
    - "mean":     per source, at each (axis, tau), the arithmetic mean of the subjects' thresholds, kept only where
                  EVERY selected subject of that source has a threshold (not with SAME_SEX).
* Prediction of an axis: G_pred(axis, tau) = alpha * G_sim(axis, tau).
  Error on an axis = typical relative error 100 * (exp(sqrt(mean(log(G_meas / G_pred)^2))) - 1) %.
  Leave-one-axis-out (axes used for alpha only): alpha re-estimated without that axis, then the same error.
* Uncertainty (pool "subjects", n_boot > 0): bootstrap over the subjects, resampled with replacement WITHIN each source;
  95 % percentile intervals of alpha per source, of the per-axis ratios, and of alpha_ours / alpha_Berkeley (on the
  axes both sources have), with a two-sided bootstrap p-value 2 * min(P(d <= 0), P(d >= 0)), d = log of that ratio.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .axes import axis_sort_key
from .simulations import simulation_mean, simulation_min

MEAN_REFERENCE = "mean"
SAME_SEX = "same_sex"
POOLS = ("subjects", "mean")
OURS = "ours"
POINT_COLUMNS = ["site", "axis", "tau_us", "source", "n_subjects", "model", "G_meas_mTm", "G_sim_mTm", "ratio"]
AXIS_COLUMNS = ["axis", "used_for_alpha", "n_points", "alpha_axis", "error_pct", "alpha_without_axis",
                "error_without_axis_pct"]
SOURCE_COLUMNS = ["site", "n_subjects", "n_points", "n_censored_left_out", "alpha", "alpha_lo", "alpha_hi"]
DIFF_COLUMNS = ["axes", "alpha_ours", "alpha_berkeley", "ratio_ours_to_berkeley", "ratio_lo", "ratio_hi", "p_bootstrap"]
EQUATIONS = [
    ("scale factor", "alpha = exp( mean over points of log(G_meas / G_sim) )"),
    ("scaled simulation", "G_pred(axis, tau) = alpha * G_sim(axis, tau)"),
    ("error on an axis", "100 * (exp( sqrt( mean of log(G_meas / G_pred)^2 ) ) - 1)  %"),
    ("leave-one-axis-out", "alpha estimated without the axis, then the same error on that axis"),
    ("95 % interval", "bootstrap over the subjects within each source, 2.5 and 97.5 percentiles"),
    ("difference of sources", "alpha_ours / alpha_Berkeley on the axes both have; p = 2 min(P(d <= 0), P(d >= 0)), "
                              "d = log ratio over the bootstrap replicates"),
]


def reference_curve(sim: pd.DataFrame, reference: str, axis: str) -> pd.DataFrame:
    """Lowest simulated threshold of `reference` (a model, or MEAN_REFERENCE = mean of every model) on `axis`:
    columns tau_us, G_sim_mTm (empty if not simulated)."""
    if reference == MEAN_REFERENCE:
        d = simulation_mean(sim, axis)
        return pd.DataFrame(dict(tau_us=d["tau_us"], G_sim_mTm=d["G_mean_mTm"]))
    d = simulation_min(sim, reference, axis)
    return pd.DataFrame(dict(tau_us=d["tau_us"], G_sim_mTm=d["G_min_mTm"]))


def _sim_at(curve: pd.DataFrame, tau) -> np.ndarray:
    tau = np.asarray(tau, float)
    if curve.empty:
        return np.full(tau.shape, np.nan)
    x, y = curve["tau_us"].to_numpy(float), curve["G_sim_mTm"].to_numpy(float)
    v = np.interp(tau, x, y)
    v[(tau < x.min() - 1e-9) | (tau > x.max() + 1e-9)] = np.nan
    return v


def _prepare(thr: pd.DataFrame) -> pd.DataFrame:
    t = thr.copy()
    if "site" not in t:
        t["site"] = OURS
    t["site"] = t["site"].fillna(OURS)
    if "sex" not in t:
        t["sex"] = None
    return t


def _models_for(t: pd.DataFrame, reference: str, same_sex_models) -> pd.Series:
    if reference != SAME_SEX:
        return pd.Series(reference, index=t.index)
    m = dict(same_sex_models or {})
    return t["sex"].map(lambda s: m.get(str(s).upper()) if isinstance(s, str) else None)


def _with_sim(t: pd.DataFrame, sim: pd.DataFrame, reference: str, same_sex_models) -> pd.DataFrame:
    """Rows + model + G_sim at their rise time (NaN outside the simulated range / no model)."""
    t = t.copy()
    t["model"] = _models_for(t, reference, same_sex_models)
    curves, g = {}, np.full(len(t), np.nan)
    for i, (m, a, tau) in enumerate(zip(t["model"], t["axis"], t["tau_us"])):
        if m is None or (isinstance(m, float) and np.isnan(m)):
            continue
        if (m, a) not in curves:
            curves[(m, a)] = reference_curve(sim, m, a)
        g[i] = _sim_at(curves[(m, a)], [tau])[0]
    t["G_sim_mTm"] = g
    return t


def measured_points(thresholds: pd.DataFrame, axes, subjects=None, pool: str = "subjects") -> pd.DataFrame:
    """Measured points (site, axis, tau_us, source, n_subjects, G_meas_mTm) from session thresholds (columns subject,
    axis, tau_us, G50; optional site). With pool "mean", `subjects` = the subjects that must all have a threshold
    (per site; default: every subject of the table)."""
    if pool not in POOLS:
        raise ValueError(f"pool must be one of {POOLS}")
    t = _prepare(thresholds)
    t = t[t["axis"].isin(list(axes))]
    if subjects is not None:
        t = t[t["subject"].isin(list(subjects))]
    t = t[t["G50"] > 0]
    cols = ["site", "axis", "tau_us", "source", "n_subjects", "G_meas_mTm"]
    if t.empty:
        return pd.DataFrame(columns=cols)
    if pool == "subjects":
        return pd.DataFrame(dict(site=t["site"], axis=t["axis"], tau_us=t["tau_us"], source=t["subject"], n_subjects=1,
                                 G_meas_mTm=t["G50"]), columns=cols).reset_index(drop=True)
    every = _prepare(thresholds)
    rows = []
    for site, g in t.groupby("site"):
        want = (set(subjects) & set(every.loc[every["site"] == site, "subject"])) if subjects is not None else \
            set(every.loc[every["site"] == site, "subject"])
        for (a, tau), h in g.groupby(["axis", "tau_us"]):
            if set(h["subject"]) >= want:
                rows.append(dict(site=site, axis=a, tau_us=tau, source="mean", n_subjects=h["subject"].nunique(),
                                 G_meas_mTm=h["G50"].mean()))
    return pd.DataFrame(rows, columns=cols)


def _gm(r) -> float:
    r = np.asarray(r, float)
    return float(np.exp(np.mean(np.log(r)))) if len(r) else np.nan


def _err(r, alpha) -> float:
    r = np.asarray(r, float)
    if not len(r) or not np.isfinite(alpha):
        return np.nan
    return float(100 * (np.exp(np.sqrt(np.mean(np.log(r / alpha) ** 2))) - 1))


def _pct(x) -> tuple:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))) if len(x) else (np.nan, np.nan)


def scale_factor(thresholds: pd.DataFrame, sim: pd.DataFrame, reference: str, axes, subjects=None,
                 pool: str = "subjects", eval_axes=None, n_boot: int = 0, seed: int = 0, same_sex_models=None,
                 censored: pd.DataFrame | None = None) -> dict:
    """alpha estimated on `axes` from every source of `thresholds`; errors on `eval_axes` (default: every axis with
    measured thresholds). `censored`: sessions without a threshold (no_stimulation / No_PNS), only counted.
    Returns dict(alpha, n_points, n_axes, sd_log, tau_trend_pct_per_100us, points, per_axis, by_source, difference,
    status, ...)."""
    if reference == SAME_SEX and pool != "subjects":
        raise ValueError("the same-sex reference needs every subject's thresholds (pool 'subjects')")
    axes = list(axes)
    t = _prepare(thresholds)
    all_axes = sorted(set(axes) | set(eval_axes if eval_axes is not None else t["axis"].unique()), key=axis_sort_key)
    sel = t[t["axis"].isin(all_axes)]
    if subjects is not None:
        sel = sel[sel["subject"].isin(list(subjects))]
    sel = _with_sim(sel[sel["G50"] > 0], sim, reference, same_sex_models)
    if pool == "subjects":
        pts = pd.DataFrame(dict(site=sel["site"], axis=sel["axis"], tau_us=sel["tau_us"], source=sel["subject"],
                                n_subjects=1, model=sel["model"], G_meas_mTm=sel["G50"], G_sim_mTm=sel["G_sim_mTm"]))
    else:
        pts = measured_points(t[t["axis"].isin(all_axes)], all_axes, subjects, "mean")
        pts["model"] = reference
        pts["G_sim_mTm"] = [float(_sim_at(reference_curve(sim, reference, a), [tau])[0])
                            for a, tau in zip(pts["axis"], pts["tau_us"])] if len(pts) else []
    pts = pts[np.isfinite(pts["G_sim_mTm"].astype(float))].copy() if len(pts) else pts
    pts["ratio"] = pts["G_meas_mTm"] / pts["G_sim_mTm"] if len(pts) else []
    pts = pts.reindex(columns=POINT_COLUMNS).reset_index(drop=True)
    fit = pts[pts["axis"].isin(axes)]
    alpha = _gm(fit["ratio"])
    lr = np.log(fit["ratio"].to_numpy(float)) if len(fit) else np.array([])
    trend = np.nan
    if fit["tau_us"].nunique() > 1:
        trend = float(100 * (np.exp(np.polyfit(fit["tau_us"].to_numpy(float), lr, 1)[0] * 100) - 1))
    sites = sorted(pts["site"].unique(), key=lambda s: (s != OURS, s)) if len(pts) else []
    rows = []
    for a in all_axes:
        g = pts[pts["axis"] == a]
        if g.empty:
            continue
        used = a in axes
        rest = fit[fit["axis"] != a]
        a_wo = _gm(rest["ratio"]) if used and len(rest) else np.nan
        row = dict(axis=a, used_for_alpha=used, n_points=len(g), alpha_axis=_gm(g["ratio"]),
                   error_pct=_err(g["ratio"], alpha), alpha_without_axis=a_wo,
                   error_without_axis_pct=_err(g["ratio"], a_wo) if used else np.nan)
        for s in sites:
            row[f"ratio_{s}"] = _gm(g.loc[g["site"] == s, "ratio"])
        rows.append(row)
    per_axis = pd.DataFrame(rows, columns=AXIS_COLUMNS + [f"ratio_{s}" for s in sites])

    # censored sessions inside the simulated range of the fit axes, per source (counted, never used)
    n_cen = {}
    if censored is not None and len(censored):
        c = _prepare(censored)
        c = c[c["axis"].isin(axes)]
        if subjects is not None:
            c = c[c["subject"].isin(list(subjects))]
        if len(c):
            c = _with_sim(c, sim, reference if reference != SAME_SEX else SAME_SEX, same_sex_models)
            n_cen = c[np.isfinite(c["G_sim_mTm"])].groupby("site").size().to_dict()

    by_source, difference, boot_axis = _bootstrap(fit, pts, sites, axes, pool, n_boot, seed)
    if len(by_source):
        by_source["n_censored_left_out"] = by_source["site"].map(lambda s: int(n_cen.get(s, 0)))
        by_source = by_source.reindex(columns=SOURCE_COLUMNS)
    if len(per_axis) and boot_axis:
        for s in sites:
            per_axis[f"ratio_{s}_lo"] = per_axis["axis"].map(lambda a: boot_axis.get((s, a), (np.nan, np.nan))[0])
            per_axis[f"ratio_{s}_hi"] = per_axis["axis"].map(lambda a: boot_axis.get((s, a), (np.nan, np.nan))[1])
    return dict(alpha=alpha, n_points=len(fit), n_axes=int(fit["axis"].nunique()),
                sd_log=float(lr.std()) if len(lr) else np.nan, tau_trend_pct_per_100us=trend,
                points=pts, per_axis=per_axis, by_source=by_source, difference=difference, reference=reference,
                pool=pool, axes=axes, sites=sites, n_boot=n_boot if pool == "subjects" else 0,
                status="ok" if len(fit) else "no_points")


def _bootstrap(fit, pts, sites, axes, pool, n_boot, seed):
    """alpha per source (+ 95 % interval), per-axis ratios per source, and ours / Berkeley difference."""
    src = []
    for s in sites:
        f = fit[fit["site"] == s]
        src.append(dict(site=s, n_subjects=int(f["source"].nunique()) if pool == "subjects" else
                        int(f["n_subjects"].max()) if len(f) else 0,
                        n_points=len(f), alpha=_gm(f["ratio"]), alpha_lo=np.nan, alpha_hi=np.nan))
    by_source = pd.DataFrame(src)
    difference = pd.DataFrame(columns=DIFF_COLUMNS)
    boot_axis = {}
    if pool != "subjects" or n_boot <= 0 or not len(pts):
        return by_source, difference, boot_axis
    rng = np.random.default_rng(seed)
    all_ax = sorted(pts["axis"].unique(), key=axis_sort_key)
    j = {a: i for i, a in enumerate(all_ax)}
    fit_mask = np.array([a in axes for a in all_ax])
    draws = {}
    for s in sites:
        p = pts[pts["site"] == s]
        subs = sorted(p["source"].unique())
        k = {x: i for i, x in enumerate(subs)}
        S = np.zeros((len(subs), len(all_ax)))
        N = np.zeros((len(subs), len(all_ax)))
        for x, a, r in zip(p["source"], p["axis"], p["ratio"]):
            S[k[x], j[a]] += np.log(r)
            N[k[x], j[a]] += 1
        idx = rng.integers(0, len(subs), size=(n_boot, len(subs)))
        draws[s] = (S[idx].sum(1), N[idx].sum(1))                     # (n_boot, n_axes) each
        Sb, Nb = draws[s]
        with np.errstate(invalid="ignore", divide="ignore"):
            ab = np.exp(Sb[:, fit_mask].sum(1) / Nb[:, fit_mask].sum(1))
            lo, hi = _pct(ab)
            by_source.loc[by_source["site"] == s, ["alpha_lo", "alpha_hi"]] = [lo, hi]
            for a in all_ax:
                boot_axis[(s, a)] = _pct(np.exp(Sb[:, j[a]] / Nb[:, j[a]]))
    if OURS in draws and "Berkeley" in draws:
        (So, No), (Sb, Nb) = draws[OURS], draws["Berkeley"]
        common = [a for a in all_ax if a in axes and (pts[(pts["axis"] == a) & (pts["site"] == OURS)].shape[0] > 0)
                  and (pts[(pts["axis"] == a) & (pts["site"] == "Berkeley")].shape[0] > 0)]
        rows = []
        for label, cols in [(" ".join(common), common)] + ([(a, [a]) for a in common] if len(common) > 1 else []):
            if not cols:
                continue
            m = np.array([a in cols for a in all_ax])
            fo, fb = fit[fit["axis"].isin(cols) & (fit["site"] == OURS)], fit[fit["axis"].isin(cols) & (fit["site"] == "Berkeley")]
            with np.errstate(invalid="ignore", divide="ignore"):
                d = So[:, m].sum(1) / No[:, m].sum(1) - Sb[:, m].sum(1) / Nb[:, m].sum(1)
            d = d[np.isfinite(d)]
            lo, hi = _pct(np.exp(d))
            p = min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0))) if len(d) else np.nan
            ao, ab_ = _gm(fo["ratio"]), _gm(fb["ratio"])
            rows.append(dict(axes=label, alpha_ours=ao, alpha_berkeley=ab_, ratio_ours_to_berkeley=ao / ab_,
                             ratio_lo=lo, ratio_hi=hi, p_bootstrap=p))
        difference = pd.DataFrame(rows, columns=DIFF_COLUMNS)
    return by_source, difference, boot_axis


def scaled_curve(sim: pd.DataFrame, reference: str, axis: str, alpha: float) -> pd.DataFrame:
    """alpha * G_sim(axis, tau) over the simulated rise times: columns tau_us, G_pred_mTm (empty if not simulated)."""
    c = reference_curve(sim, reference, axis)
    return pd.DataFrame(dict(tau_us=c["tau_us"], G_pred_mTm=alpha * c["G_sim_mTm"]))
