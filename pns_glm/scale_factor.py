"""Single scale factor between simulated and measured PNS thresholds.

    alpha = exp( mean over points p of log(G_meas,p / G_sim(axis_p, tau_p)) )      (geometric mean of the ratios)

* G_sim: lowest simulated threshold of a reference (one body model, the mean of the models, or SAME_SEX: each subject
  compared with the model of its sex, `same_sex_models`, e.g. M -> MZygote, F -> FZygote), gradient norm
  (`simulations.py`). Points outside the simulated rise times are left out (never extrapolated).
* G_meas: session thresholds of one or several sources (column `site`: "ours", "Berkeley", "Erlangen", ...; "ours"
  if absent):
  status ok -> G50, separated -> middle of [highest No, lowest Yes]. no_stimulation / No_PNS are censored and left
  out: their number is reported (leaving them out biases alpha downwards: the least sensitive subjects count less).
  Two ways to pool the subjects:
    - "subjects": every threshold of every subject is one point;
    - "mean":     per source, at each (axis, tau), the arithmetic mean of the subjects' thresholds, kept only where
                  EVERY selected subject of that source has a threshold (not with SAME_SEX).
* Prediction of an axis: G_pred(axis, tau) = alpha * G_sim(axis, tau).
  Error on an axis = typical relative error 100 * (exp(sqrt(mean(log(G_meas / G_pred)^2))) - 1) %.
  Leave-one-axis-out (axes used for alpha only): alpha re-estimated without that axis, then the same error.
* Method "censored" (Tobit, pool "subjects" only): the sessions without a threshold are USED instead of left out.
      log(G_meas / G_sim) = log(alpha) + e,   e ~ Normal(0, sigma^2)
  maximum likelihood over (log alpha, sigma) with the thresholds (density) and the censored sessions (probability):
  no_stimulation / No_PNS up to g_max -> P(threshold > g_max); all_stimulation from g_min -> P(threshold < g_min).
  Without censored sessions it gives the same alpha as the geometric mean. sd_log is then sigma.
  Per-axis "ratio on the axis" and leave-one-axis-out use the same estimator; errors use the thresholds only.
* Uncertainty (pool "subjects", n_boot > 0): bootstrap over the subjects, resampled with replacement WITHIN each source;
  95 % percentile intervals of alpha per source, of the per-axis ratios, and of alpha_ours / alpha_site for each
  external site (on the axes both sources have), with a two-sided bootstrap p-value 2 * min(P(d <= 0), P(d >= 0)), d = log of that ratio.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from scipy.special import log_ndtr

from .axes import axis_sort_key
from .simulations import simulation_mean, simulation_min

MEAN_REFERENCE = "mean"
SAME_SEX = "same_sex"
POOLS = ("subjects", "mean")
METHODS = ("geometric", "censored")
OURS = "ours"
POINT_COLUMNS = ["site", "axis", "tau_us", "source", "n_subjects", "model", "G_meas_mTm", "G_sim_mTm", "ratio"]
AXIS_COLUMNS = ["axis", "used_for_alpha", "n_points", "alpha_axis", "error_pct", "alpha_without_axis",
                "error_without_axis_pct"]
SOURCE_COLUMNS = ["site", "n_subjects", "n_points", "n_censored", "alpha", "alpha_lo", "alpha_hi"]
CENSORED_COLUMNS = ["site", "axis", "tau_us", "source", "model", "direction", "bound_mTm", "G_sim_mTm"]
DIFF_COLUMNS = ["site", "axes", "alpha_ours", "alpha_site", "ratio_ours_to_site", "ratio_lo", "ratio_hi", "p_bootstrap"]
EQUATIONS = [
    ("scale factor", "alpha = exp( mean over points of log(G_meas / G_sim) )"),
    ("scaled simulation", "G_pred(axis, tau) = alpha * G_sim(axis, tau)"),
    ("error on an axis", "100 * (exp( sqrt( mean of log(G_meas / G_pred)^2 ) ) - 1)  %"),
    ("leave-one-axis-out", "alpha estimated without the axis, then the same error on that axis"),
    ("censored method", "log(G_meas / G_sim) = log(alpha) + e, e ~ N(0, sigma^2); likelihood: thresholds -> density, "
                        "no stimulation up to g_max -> P(G > g_max), stimulation from g_min -> P(G < g_min)"),
    ("95 % interval", "bootstrap over the subjects within each source, 2.5 and 97.5 percentiles"),
    ("difference of sources", "alpha_ours / alpha_site (each external site) on the axes both have; p = 2 min(P(d <= 0), P(d >= 0)), "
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


def _tobit(y, lo=(), hi=(), max_iter: int = 60) -> tuple:
    """Maximum likelihood (mu, sigma) of y ~ N(mu, sigma^2) with exact values `y`, values known to be ABOVE `lo` and
    values known to be BELOW `hi` (all on the log scale). Newton steps on (mu, log sigma), analytic gradient,
    finite-difference Hessian. (nan, nan) with fewer than 2 exact values."""
    y, lo, hi = (np.asarray(v, float) for v in (y, lo, hi))
    if len(y) < 2:
        return np.nan, np.nan
    if not len(lo) and not len(hi):
        return float(y.mean()), float(max(y.std(), 1e-6))

    def ll_grad(th):
        mu, s = th
        sg = np.exp(s)
        z = (y - mu) / sg
        ll = np.sum(-s - 0.5 * z * z)
        g = np.array([np.sum(z) / sg, np.sum(-1 + z * z)])
        if len(lo):
            a = (mu - lo) / sg
            la = log_ndtr(a)
            lam = np.exp(-0.5 * a * a - 0.5 * np.log(2 * np.pi) - la)
            ll += la.sum()
            g += [np.sum(lam) / sg, np.sum(-lam * a)]
        if len(hi):
            b = (hi - mu) / sg
            lb = log_ndtr(b)
            lam = np.exp(-0.5 * b * b - 0.5 * np.log(2 * np.pi) - lb)
            ll += lb.sum()
            g += [-np.sum(lam) / sg, np.sum(-lam * b)]
        return float(ll), g

    th = np.array([y.mean(), np.log(max(y.std(), 0.05))])
    cur, g = ll_grad(th)
    for _ in range(max_iter):
        h = 1e-5
        H = np.column_stack([(ll_grad(th + d)[1] - ll_grad(th - d)[1]) / (2 * h) for d in np.eye(2) * h])
        try:
            step = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = g * 0.1
        if not np.all(np.isfinite(step)) or g @ step <= 0:          # not an ascent direction: gradient step
            step = g * 0.1
        step = np.clip(step, -1.0, 1.0)
        t = 1.0
        while t > 1e-8:
            new, ng = ll_grad(th + t * step)
            if np.isfinite(new) and new >= cur - 1e-12:
                break
            t /= 2
        th, cur, g = th + t * step, new, ng
        if np.abs(t * step).max() < 1e-9:
            break
    return float(th[0]), float(np.exp(th[1]))


def _est(ratios, cen=None, method: str = "geometric") -> float:
    """alpha from the ratios G_meas / G_sim (+ censored rows: columns direction, L = log(bound / G_sim))."""
    r = np.asarray(ratios, float)
    if method != "censored" or cen is None or not len(cen):
        return _gm(r)
    mu, _ = _tobit(np.log(r), cen.loc[cen["direction"] == "above", "L"], cen.loc[cen["direction"] == "below", "L"])
    return float(np.exp(mu)) if np.isfinite(mu) else np.nan


def _pct(x) -> tuple:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))) if len(x) else (np.nan, np.nan)


def scale_factor(thresholds: pd.DataFrame, sim: pd.DataFrame, reference: str, axes, subjects=None,
                 pool: str = "subjects", eval_axes=None, n_boot: int = 0, seed: int = 0, same_sex_models=None,
                 censored: pd.DataFrame | None = None, method: str = "geometric") -> dict:
    """alpha estimated on `axes` from every source of `thresholds`; errors on `eval_axes` (default: every axis with
    measured thresholds). `censored`: sessions without a threshold (columns subject, axis, tau_us, site, sex, status
    no_stimulation | all_stimulation, g_max, g_min): counted with method "geometric", used with method "censored".
    Returns dict(alpha, n_points, n_axes, sd_log, tau_trend_pct_per_100us, points, per_axis, by_source, difference,
    status, ...)."""
    if reference == SAME_SEX and pool != "subjects":
        raise ValueError("the same-sex reference needs every subject's thresholds (pool 'subjects')")
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if method == "censored" and pool != "subjects":
        raise ValueError("the censored method needs every subject's thresholds (pool 'subjects')")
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
    cen = _censored_rows(censored, sim, reference, same_sex_models, all_axes, subjects)
    cfit = cen[cen["axis"].isin(axes)]
    alpha = _est(fit["ratio"], cfit, method)
    lr = np.log(fit["ratio"].to_numpy(float)) if len(fit) else np.array([])
    sd = float(lr.std()) if len(lr) else np.nan
    if method == "censored" and len(cfit):
        sd = _tobit(lr, cfit.loc[cfit["direction"] == "above", "L"], cfit.loc[cfit["direction"] == "below", "L"])[1]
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
        a_wo = _est(rest["ratio"], cfit[cfit["axis"] != a], method) if used and len(rest) else np.nan
        row = dict(axis=a, used_for_alpha=used, n_points=len(g), alpha_axis=_est(g["ratio"], cen[cen["axis"] == a], method),
                   error_pct=_err(g["ratio"], alpha), alpha_without_axis=a_wo,
                   error_without_axis_pct=_err(g["ratio"], a_wo) if used else np.nan)
        for s in sites:
            row[f"ratio_{s}"] = _est(g.loc[g["site"] == s, "ratio"], cen[(cen["axis"] == a) & (cen["site"] == s)], method)
        rows.append(row)
    per_axis = pd.DataFrame(rows, columns=AXIS_COLUMNS + [f"ratio_{s}" for s in sites])

    # censored sessions inside the simulated range of the fit axes, per source (counted; used by method "censored")
    n_cen = cfit.groupby("site").size().to_dict() if len(cfit) else {}

    if method == "censored":
        by_source, difference, boot_axis = _bootstrap_censored(fit, cfit, sites, axes, n_boot, seed)
    else:
        by_source, difference, boot_axis = _bootstrap(fit, pts, sites, axes, pool, n_boot, seed)
    if len(by_source):
        by_source["n_censored"] = by_source["site"].map(lambda s: int(n_cen.get(s, 0)))
        by_source = by_source.reindex(columns=SOURCE_COLUMNS)
    if len(per_axis) and boot_axis:
        for s in sites:
            per_axis[f"ratio_{s}_lo"] = per_axis["axis"].map(lambda a: boot_axis.get((s, a), (np.nan, np.nan))[0])
            per_axis[f"ratio_{s}_hi"] = per_axis["axis"].map(lambda a: boot_axis.get((s, a), (np.nan, np.nan))[1])
    return dict(alpha=alpha, n_points=len(fit), n_axes=int(fit["axis"].nunique()),
                sd_log=sd, tau_trend_pct_per_100us=trend, method=method, n_censored=len(cfit),
                points=pts, censored=cen.reindex(columns=CENSORED_COLUMNS), per_axis=per_axis, by_source=by_source,
                difference=difference, reference=reference,
                pool=pool, axes=axes, sites=sites, n_boot=n_boot if pool == "subjects" else 0,
                status="ok" if len(fit) and np.isfinite(alpha) else "no_points")


def _censored_rows(censored, sim, reference, same_sex_models, axes, subjects) -> pd.DataFrame:
    """Censored sessions with their bound: no_stimulation -> above g_max, all_stimulation -> below g_min; only
    inside the simulated rise times. Adds L = log(bound / G_sim)."""
    cols = CENSORED_COLUMNS + ["L"]
    if censored is None or not len(censored):
        return pd.DataFrame(columns=cols)
    c = _prepare(censored)
    c = c[c["axis"].isin(list(axes))]
    if subjects is not None:
        c = c[c["subject"].isin(list(subjects))]
    if "status" not in c:
        c["status"] = "no_stimulation"
    c = c[c["status"].isin(["no_stimulation", "all_stimulation"])]
    if not len(c):
        return pd.DataFrame(columns=cols)
    c = _with_sim(c, sim, reference, same_sex_models)
    above = c["status"] == "no_stimulation"
    bound = np.where(above, c["g_max"] if "g_max" in c else np.nan, c["g_min"] if "g_min" in c else np.nan)
    out = pd.DataFrame(dict(site=c["site"], axis=c["axis"], tau_us=c["tau_us"], source=c["subject"], model=c["model"],
                            direction=np.where(above, "above", "below"), bound_mTm=bound.astype(float),
                            G_sim_mTm=c["G_sim_mTm"].astype(float)))
    out = out[np.isfinite(out["G_sim_mTm"]) & (out["bound_mTm"] > 0)].copy()
    out["L"] = np.log(out["bound_mTm"] / out["G_sim_mTm"])
    return out.reindex(columns=cols).reset_index(drop=True)


def _bootstrap_censored(fit, cfit, sites, axes, n_boot, seed):
    """As `_bootstrap`, for the censored method: subjects resampled within each source, the censored estimator refitted
    on each replicate (alpha per source and ours / site difference; per-axis ratio intervals are not computed)."""
    src = [dict(site=s, n_subjects=len(set(fit.loc[fit["site"] == s, "source"]) | set(cfit.loc[cfit["site"] == s, "source"])),
                n_points=int((fit["site"] == s).sum()),
                alpha=_est(fit.loc[fit["site"] == s, "ratio"], cfit[cfit["site"] == s], "censored"),
                alpha_lo=np.nan, alpha_hi=np.nan) for s in sites]
    by_source = pd.DataFrame(src)
    difference = pd.DataFrame(columns=DIFF_COLUMNS)
    if n_boot <= 0 or not len(fit):
        return by_source, difference, {}
    rng = np.random.default_rng(seed)
    others = [s for s in sites if s != OURS]
    common_of = {o: [a for a in axes if all(((fit["axis"] == a) & (fit["site"] == s)).any() for s in (OURS, o))]
                 for o in others}
    sets_of = {o: [(" ".join(c), c)] + ([(a, [a]) for a in c] if len(c) > 1 else []) for o, c in common_of.items()}
    reps = {}
    for s in sites:
        f, c = fit[fit["site"] == s], cfit[cfit["site"] == s]
        subs = sorted(set(f["source"]) | set(c["source"]))        # subjects with only censored sessions included
        fi = {x: np.flatnonzero(f["source"].to_numpy() == x) for x in subs}
        ci = {x: np.flatnonzero(c["source"].to_numpy() == x) for x in subs}
        fr, fa = np.log(f["ratio"].to_numpy(float)), f["axis"].to_numpy()
        cl, cd, ca = c["L"].to_numpy(float), c["direction"].to_numpy(), c["axis"].to_numpy()
        sets = ([x for o in others for x in sets_of[o]] if s == OURS else sets_of.get(s, []))
        keys = [("all", None)] + [((lab, c), list(c)) for lab, c in
                                  dict.fromkeys((lab, tuple(cols)) for lab, cols in sets if cols)]
        out = {k: np.full(n_boot, np.nan) for k, _ in keys}
        for b in range(n_boot):
            pick = rng.integers(0, len(subs), len(subs))
            ii = np.concatenate([fi[subs[k]] for k in pick])
            jj = np.concatenate([ci[subs[k]] for k in pick]) if len(c) else np.array([], int)
            for k, cols in keys:
                m1 = np.ones(len(ii), bool) if cols is None else np.isin(fa[ii], cols)
                m2 = np.ones(len(jj), bool) if cols is None else np.isin(ca[jj], cols)
                y, L, D = fr[ii][m1], cl[jj][m2], cd[jj][m2]
                out[k][b] = _tobit(y, L[D == "above"], L[D == "below"])[0]
        reps[s] = out
        lo, hi = _pct(np.exp(out["all"]))
        by_source.loc[by_source["site"] == s, ["alpha_lo", "alpha_hi"]] = [lo, hi]
    rows = []
    for o in others:
        if OURS not in reps or not common_of[o]:
            continue
        for lab, cols in sets_of[o]:
            d = reps[OURS][(lab, tuple(cols))] - reps[o][(lab, tuple(cols))]
            d = d[np.isfinite(d)]
            fo, fb = fit[fit["axis"].isin(cols) & (fit["site"] == OURS)], fit[fit["axis"].isin(cols) & (fit["site"] == o)]
            co, cb = cfit[cfit["axis"].isin(cols) & (cfit["site"] == OURS)], cfit[cfit["axis"].isin(cols) & (cfit["site"] == o)]
            ao, ab_ = _est(fo["ratio"], co, "censored"), _est(fb["ratio"], cb, "censored")
            lo, hi = _pct(np.exp(d))
            rows.append(dict(site=o, axes=lab, alpha_ours=ao, alpha_site=ab_, ratio_ours_to_site=ao / ab_,
                             ratio_lo=lo, ratio_hi=hi,
                             p_bootstrap=min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0))) if len(d) else np.nan))
    if rows:
        difference = pd.DataFrame(rows, columns=DIFF_COLUMNS)
    return by_source, difference, {}


def _bootstrap(fit, pts, sites, axes, pool, n_boot, seed):
    """alpha per source (+ 95 % interval), per-axis ratios per source, and ours / site difference (each external
    site)."""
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
    rows = []
    for o in [s for s in sites if s != OURS]:
        if OURS not in draws or o not in draws:
            continue
        (So, No), (Sb, Nb) = draws[OURS], draws[o]
        common = [a for a in all_ax if a in axes and (pts[(pts["axis"] == a) & (pts["site"] == OURS)].shape[0] > 0)
                  and (pts[(pts["axis"] == a) & (pts["site"] == o)].shape[0] > 0)]
        for label, cols in [(" ".join(common), common)] + ([(a, [a]) for a in common] if len(common) > 1 else []):
            if not cols:
                continue
            m = np.array([a in cols for a in all_ax])
            fo, fb = fit[fit["axis"].isin(cols) & (fit["site"] == OURS)], fit[fit["axis"].isin(cols) & (fit["site"] == o)]
            with np.errstate(invalid="ignore", divide="ignore"):
                d = So[:, m].sum(1) / No[:, m].sum(1) - Sb[:, m].sum(1) / Nb[:, m].sum(1)
            d = d[np.isfinite(d)]
            lo, hi = _pct(np.exp(d))
            p = min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0))) if len(d) else np.nan
            ao, ab_ = _gm(fo["ratio"]), _gm(fb["ratio"])
            rows.append(dict(site=o, axes=label, alpha_ours=ao, alpha_site=ab_, ratio_ours_to_site=ao / ab_,
                             ratio_lo=lo, ratio_hi=hi, p_bootstrap=p))
    if rows:
        difference = pd.DataFrame(rows, columns=DIFF_COLUMNS)
    return by_source, difference, boot_axis


def scaled_curve(sim: pd.DataFrame, reference: str, axis: str, alpha: float) -> pd.DataFrame:
    """alpha * G_sim(axis, tau) over the simulated rise times: columns tau_us, G_pred_mTm (empty if not simulated)."""
    c = reference_curve(sim, reference, axis)
    return pd.DataFrame(dict(tau_us=c["tau_us"], G_pred_mTm=alpha * c["G_sim_mTm"]))
