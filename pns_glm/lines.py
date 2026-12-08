"""PNS threshold lines  G50(tau) = dG_min + SR_min * tau  from a fitted FitResult.

* population line (at given covariate values) with a delta-method band;
* subject-level bootstrap (resample SUBJECTS, refit, percentile intervals);
* per-subject lines: random-intercept shift (mixed model) or a separate GLM per subject.

Units: G in mT/m, tau in ms, SR_min in mT/m per ms (= T/m/s).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .models.api import FitResult, fit_axis
from .models.design import ModelSpec
from .hardware import rheobase_chronaxie
from .models.threshold import _weights, threshold_params


# --------------------------------------------------------------------------------------
# covariates: raw values (years, kg/m2, "M"/"F") -> design coding (centred / 0-1)
# --------------------------------------------------------------------------------------
def design_cov_values(fit: FitResult, age=None, sex=None, bmi=None) -> dict:
    """Raw covariate values -> centred/coded values used by the fitted design. Covariates that
    are not in the model are ignored; a covariate in the model but not given stays at its
    reference (age/BMI = mean of the fitted subjects, sex = F)."""
    out, ref = {}, (fit.design.reference if fit.design else {})
    used = set(fit.spec.covariates)
    if "age" in used and age is not None:
        out["age"] = float(age) - ref.get("age", 0.0)
    if "bmi" in used and bmi is not None:
        out["bmi"] = float(bmi) - ref.get("bmi", 0.0)
    if "sex" in used and sex is not None:
        out["sex"] = 1.0 if str(sex).upper().startswith("M") else 0.0
    return out


# --------------------------------------------------------------------------------------
# G50(tau) with delta-method band
# --------------------------------------------------------------------------------------
def g50_curve_se(fit: FitResult, tau_ms, cov_values=None, subject=None, level=0.95) -> pd.DataFrame:
    """Columns tau_ms, g50, se, lo, hi (Wald band on G50, delta method). NaN if the line is not defined."""
    tau = np.atleast_1d(np.asarray(tau_ms, float))
    nan = np.full(len(tau), np.nan)
    out = pd.DataFrame(dict(tau_ms=tau, g50=nan, se=nan, lo=nan, hi=nan))
    if not fit.ok:
        return out
    names, beta = fit.names, np.asarray(fit.beta, float)
    iG = names.index("G")
    bG = beta[iG]
    if not np.isfinite(bG) or bG <= 0:
        return out
    u = fit.u.get(subject, 0.0) if subject is not None else 0.0
    a, b = _weights(names, cov_values or {})
    z = stats.norm.ppf(0.5 + level / 2)
    g50, se = np.empty(len(tau)), np.full(len(tau), np.nan)
    have_cov = fit.cov is not None and np.all(np.isfinite(fit.cov))
    for i, t in enumerate(tau):
        num = a @ beta + u + t * (b @ beta)
        g50[i] = -num / bG
        if have_cov:
            g = -(a + t * b) / bG
            g[iG] += num / bG ** 2
            se[i] = float(np.sqrt(max(g @ fit.cov @ g, 0.0)))
    out["g50"], out["se"] = g50, se
    out["lo"], out["hi"] = g50 - z * se, g50 + z * se
    return out


def tau_grid(df_axis: pd.DataFrame, n=60, extend_to_zero=True) -> np.ndarray:
    """Rise-time grid (ms) from 0 (intercept dG_min) or the smallest observed tau to the largest."""
    t = df_axis["tau_ms"].dropna()
    if t.empty:
        return np.array([])
    lo = 0.0 if extend_to_zero else float(t.min())
    return np.linspace(lo, float(t.max()), n)


# --------------------------------------------------------------------------------------
# subject-level bootstrap
# --------------------------------------------------------------------------------------
def bootstrap_axis(df_axis: pd.DataFrame, spec: ModelSpec, tau_ms, raw_cov: dict | None = None,
                   n_boot=200, seed=0, level=0.95, min_subjects=3) -> dict:
    """Resample SUBJECTS with replacement (all pulses of a drawn subject travel together; a subject
    drawn twice is a distinct cluster), refit, and collect dG_min, SR_min and G50(tau).

    raw_cov = {"age":.., "sex":.., "bmi":..} in raw units, converted with each replicate's own centring.
    Returns dict(ok, message, n_ok, n_failed, dG_min, SR_min (arrays), g50 (n_ok x len(tau)),
    ci: DataFrame (tau_ms, boot_lo, boot_hi, boot_median), params: {name: (lo, hi)})."""
    tau = np.asarray(tau_ms, float)
    subjects = df_axis["subject"].unique()
    res = dict(ok=False, message="", n_ok=0, n_failed=0, dG_min=np.array([]), SR_min=np.array([]),
               g50=np.empty((0, len(tau))), ci=None, params={})
    if len(subjects) < min_subjects:
        res["message"] = (f"bootstrap skipped: {len(subjects)} subject(s) (< {min_subjects}); "
                          "only model-based (delta-method) intervals are available")
        return res
    rng = np.random.default_rng(seed)
    groups = {s: g for s, g in df_axis.groupby("subject")}
    dg, sr, curves, failed = [], [], [], 0
    for b in range(n_boot):
        draw = rng.choice(subjects, size=len(subjects), replace=True)
        parts = [groups[s].assign(subject=f"{s}__b{k}") for k, s in enumerate(draw)]
        try:
            f = fit_axis(pd.concat(parts, ignore_index=True), spec, axis="boot")
            if not f.ok or "tau" not in f.names:
                failed += 1
                continue
            cv = design_cov_values(f, **(raw_cov or {}))
            p = threshold_params(f.names, f.beta, None, cv)
            c = g50_curve_se(f, tau, cv)["g50"].to_numpy()
            if not p["defined"] or not np.all(np.isfinite(c)):
                failed += 1
                continue
            dg.append(p["dG_min"]); sr.append(p["SR_min"]); curves.append(c)
        except Exception:                                   # a bad replicate must not stop the run
            failed += 1
    res["n_failed"], res["n_ok"] = failed, len(dg)
    if len(dg) < max(20, n_boot // 5):
        res["message"] = f"bootstrap unreliable: only {len(dg)}/{n_boot} replicates usable"
        return res
    lo_q, hi_q = 100 * (1 - level) / 2, 100 * (1 + level) / 2
    G = np.vstack(curves)
    res.update(ok=True, dG_min=np.array(dg), SR_min=np.array(sr), g50=G,
               ci=pd.DataFrame(dict(tau_ms=tau, boot_lo=np.percentile(G, lo_q, axis=0),
                                    boot_hi=np.percentile(G, hi_q, axis=0),
                                    boot_median=np.percentile(G, 50, axis=0))),
               params={"dG_min": tuple(np.percentile(dg, [lo_q, hi_q])),
                       "SR_min": tuple(np.percentile(sr, [lo_q, hi_q])),
                       "chronaxie_us": tuple(np.percentile(np.array(dg) / np.array(sr) * 1000.0, [lo_q, hi_q]))})
    if failed:
        res["message"] = f"{failed}/{n_boot} bootstrap replicates failed and were discarded"
    return res


# --------------------------------------------------------------------------------------
# one axis -> tables
# --------------------------------------------------------------------------------------
def axis_lines(df_axis: pd.DataFrame, fit: FitResult, raw_cov: dict | None = None, n_boot=0, seed=0,
               level=0.95, n_grid=60) -> dict:
    """Population-level line of one axis. Returns dict(curve DataFrame, params dict, boot)."""
    cv = design_cov_values(fit, **(raw_cov or {}))
    tau = tau_grid(df_axis, n_grid)
    curve = g50_curve_se(fit, tau, cv, level=level)
    t_obs = df_axis["tau_ms"]
    curve["extrapolated"] = (curve["tau_ms"] < t_obs.min() - 1e-9) | (curve["tau_ms"] > t_obs.max() + 1e-9)
    curve.insert(0, "axis", fit.axis)
    p = threshold_params(fit.names, fit.beta, fit.cov, cv) if fit.ok else threshold_params(
        ["const", "G"], np.array([0.0, 0.0]), None)
    row = dict(axis=fit.axis, model=fit.kind, status=fit.status, n_subjects=fit.n_subjects,
               n_pulses=fit.n_obs, n_taus=int(df_axis["tau_us"].nunique()) if "tau_us" in df_axis else np.nan,
               dG_min_mTm=p["dG_min"], dG_min_se=p["dG_min_se"], SR_min_Tms=p["SR_min"], SR_min_se=p["SR_min_se"],
               rheobase_mTm=rheobase_chronaxie(p["dG_min"], p["SR_min"])[0],
               chronaxie_us=rheobase_chronaxie(p["dG_min"], p["SR_min"])[1],
               G50_single_tau_mTm=p.get("G50_const", np.nan), sigma_u=fit.sigma,
               boot_n_ok=0, chronaxie_boot_lo=np.nan, chronaxie_boot_hi=np.nan, dG_min_boot_lo=np.nan, dG_min_boot_hi=np.nan,
               SR_min_boot_lo=np.nan, SR_min_boot_hi=np.nan, flags=" | ".join(fit.flags))
    boot = None
    if n_boot and fit.ok and p["line_identifiable"]:
        boot = bootstrap_axis(df_axis, fit.spec, tau, raw_cov, n_boot=n_boot, seed=seed, level=level)
        row["boot_n_ok"] = boot["n_ok"]
        if boot["ok"]:
            curve = curve.merge(boot["ci"], on="tau_ms", how="left")
            (row["dG_min_boot_lo"], row["dG_min_boot_hi"]) = boot["params"]["dG_min"]
            (row["SR_min_boot_lo"], row["SR_min_boot_hi"]) = boot["params"]["SR_min"]
            (row["chronaxie_boot_lo"], row["chronaxie_boot_hi"]) = boot["params"]["chronaxie_us"]
        if boot["message"]:
            row["flags"] = (row["flags"] + " | " if row["flags"] else "") + boot["message"]
    elif n_boot and fit.ok and not p["line_identifiable"]:
        row["flags"] = (row["flags"] + " | " if row["flags"] else "") + \
            "single rise time: line (dG_min, SR_min) not identifiable, only G50 at that rise time"
    return dict(curve=curve, params=row, boot=boot)


def subject_lines(df_axis: pd.DataFrame, fit: FitResult, tau_ms=None, level=0.95) -> tuple:
    """Per-subject lines of one axis.

    method 'mixed'    : population line + the subject's random intercept (needs a mixed fit);
    method 'separate' : GLM fitted on that subject's pulses alone (no covariates). It needs >= 2
                        rise times with both outcomes overall; otherwise flagged, never raises.
    Returns (curves DataFrame, params DataFrame)."""
    tau = np.asarray(tau_ms if tau_ms is not None else tau_grid(df_axis), float)
    spec_sep = ModelSpec(covariates=(), penalty="firth", random_intercept=False)
    curves, params = [], []
    for subj, d in df_axis.groupby("subject"):
        demo = d.iloc[0]
        t_obs = d["tau_ms"]
        # --- separate fit
        f = fit_axis(d, spec_sep, axis=fit.axis)
        p = threshold_params(f.names, f.beta, f.cov) if f.ok else None
        c = g50_curve_se(f, tau, level=level) if f.ok else None
        if c is not None and p is not None and p["line_identifiable"]:
            c["subject"], c["axis"], c["method"] = subj, fit.axis, "separate"
            c["extrapolated"] = (c["tau_ms"] < t_obs.min() - 1e-9) | (c["tau_ms"] > t_obs.max() + 1e-9)
            curves.append(c)
        sep_flags = list(f.flags)
        if p is not None and not p["line_identifiable"]:
            sep_flags.append("one rise time only: line not identifiable")
        params.append(dict(subject=subj, axis=fit.axis, method="separate", status=f.status,
                           n_pulses=f.n_obs, n_taus=int(d["tau_us"].nunique()),
                           dG_min_mTm=p["dG_min"] if p else np.nan, dG_min_se=p["dG_min_se"] if p else np.nan,
                           SR_min_Tms=p["SR_min"] if p else np.nan, SR_min_se=p["SR_min_se"] if p else np.nan,
                           flags=" | ".join(sep_flags)))
        # --- mixed (random intercept)
        if fit.ok and fit.kind == "mixed" and subj in fit.u:
            cv = design_cov_values(fit, age=demo.get("age_years"), sex=demo.get("sex"), bmi=demo.get("bmi"))
            pm = threshold_params(fit.names, fit.beta, fit.cov, cv, fit.u[subj])
            cm = g50_curve_se(fit, tau, cv, subject=subj, level=level)
            cm["subject"], cm["axis"], cm["method"] = subj, fit.axis, "mixed"
            cm["extrapolated"] = (cm["tau_ms"] < t_obs.min() - 1e-9) | (cm["tau_ms"] > t_obs.max() + 1e-9)
            curves.append(cm)
            params.append(dict(subject=subj, axis=fit.axis, method="mixed", status=fit.status,
                               n_pulses=len(d), n_taus=int(d["tau_us"].nunique()),
                               dG_min_mTm=pm["dG_min"], dG_min_se=pm["dG_min_se"],
                               SR_min_Tms=pm["SR_min"], SR_min_se=pm["SR_min_se"],
                               flags="band = uncertainty of the population coefficients only (u_i treated as known)"))
    cur = pd.concat(curves, ignore_index=True) if curves else pd.DataFrame(
        columns=["subject", "axis", "method", "tau_ms", "g50", "se", "lo", "hi", "extrapolated"])
    return cur, pd.DataFrame(params)
