"""Axis scaling BETWEEN SUBJECTS: predict a combined axis (X+Y, ...) of a target subject from a reference subject.

For a single axis (X, Y, Z) the scale factor of the target relative to the reference is the typical ratio of their
thresholds at the same rise time (geometric mean of the ratios = least squares on log values). A combined axis of
the target is predicted as (combined scale factor) x (reference threshold on that combined axis); the combined scale
factor is built from the single-axis factors only. Errors are log errors, shown as a relative error in %.

Vocabulary used everywhere (code, tables, GUI): reference, target, scale factor, rule, prediction error (%).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .axes import components, line_values, straight_line, subject_sort_key

DEFAULT_OPTIONS = dict(statuses=("ok", "separated"), separated_value="midpoint", interpolate=True,
                       targets=("X+Y", "X+Z", "Y+Z"), reference="each",
                       rules_shown=("no_scaling", "geometric_mean", "best_axis"))


def scaling_options(raw: dict | None) -> dict:
    """Options of the `scaling:` section of config.yaml, with defaults (missing section -> defaults)."""
    sc = dict((raw or {}).get("scaling", {}) or {})
    opt = dict(DEFAULT_OPTIONS)
    if sc.get("statuses"):
        opt["statuses"] = tuple(sc["statuses"])
    if sc.get("separated_value"):
        opt["separated_value"] = str(sc["separated_value"]).lower()
    if "interpolate" in sc:
        opt["interpolate"] = bool(sc["interpolate"])
    if sc.get("targets"):
        opt["targets"] = tuple(sc["targets"])
    if sc.get("reference") not in (None, ""):
        opt["reference"] = str(sc["reference"])
    if sc.get("rules_shown"):
        opt["rules_shown"] = tuple(sc["rules_shown"])
        bad = [r for r in opt["rules_shown"] if r not in RULES]
        if bad:
            raise ValueError(f"scaling.rules_shown: unknown rule(s) {bad}; choose among {list(RULES)}")
    if opt["separated_value"] not in ("midpoint", "g50"):
        raise ValueError("scaling.separated_value must be 'midpoint' or 'g50'")
    return opt


# ------------------------------------------------------------------ errors
def _valid(G, P):
    G, P = np.asarray(G, float), np.asarray(P, float)
    return np.isfinite(G) & np.isfinite(P) & (G > 0) & (P > 0)


def log_factor(G, B) -> float:
    """Least-squares log factor of G = factor * B on log values = mean log ratio (NaN without a valid point)."""
    ok = _valid(G, B)
    if not ok.any():
        return np.nan
    return float(np.mean(np.log(np.asarray(G, float)[ok]) - np.log(np.asarray(B, float)[ok])))


def metrics(G, pred) -> dict:
    """Prediction error of `pred` against the measured `G`:
    log_rmse (main criterion), rel_err_pct = 100*(exp(log_rmse)-1) (shown to the user: '10%' = on average 10% off),
    mape_pct, and mae_mTm (information only)."""
    G, pred = np.asarray(G, float), np.asarray(pred, float)
    ok = _valid(G, pred)
    n = int(ok.sum())
    out = dict(n_obs=n, log_rmse=np.nan, rel_err_pct=np.nan, mape_pct=np.nan, mae_mTm=np.nan)
    if n == 0:
        return out
    r = np.log(G[ok]) - np.log(pred[ok])
    rmse = float(np.sqrt(np.mean(r ** 2)))
    out.update(log_rmse=rmse, rel_err_pct=float(100 * (np.exp(rmse) - 1)),
               mape_pct=float(100 * np.mean(np.abs(G[ok] - pred[ok]) / G[ok])),
               mae_mTm=float(np.mean(np.abs(G[ok] - pred[ok]))))
    return out


# ------------------------------------------------------------------ session thresholds
def session_thresholds(sessions: pd.DataFrame, statuses=("ok", "separated"), separated_value="midpoint") -> pd.DataFrame:
    """Threshold used for each individual session (subject x axis x tau).
    status ok        -> G50 of `subject_curves` (profile likelihood).
    status separated -> every No lies below every Yes, so the threshold lies in [bracket_lo, bracket_hi]
                        (highest No, lowest Yes). separated_value='midpoint' uses the middle of that bracket (the
                        Firth G50 can fall outside it); 'g50' keeps the Firth G50.
    Other statuses (no_stimulation, all_stimulation, ...) are censored: dropped. Column `threshold_source` says which."""
    if separated_value not in ("midpoint", "g50"):
        raise ValueError("separated_value must be 'midpoint' or 'g50'")
    s = sessions[sessions["status"].isin(statuses)].copy()
    s["threshold_source"] = "G50"
    if separated_value == "midpoint" and {"bracket_lo", "bracket_hi"} <= set(s.columns):
        sep = (s["status"] == "separated") & s["bracket_lo"].notna() & s["bracket_hi"].notna()
        s.loc[sep, "G50"] = 0.5 * (s.loc[sep, "bracket_lo"] + s.loc[sep, "bracket_hi"])
        s.loc[sep, "threshold_source"] = "bracket_midpoint"
    return s[s["G50"].notna()]


def unusable_sessions(sessions: pd.DataFrame, axes, statuses) -> pd.DataFrame:
    """Sessions of these axes that cannot be used (censored: no_stimulation, all_stimulation, ...), per subject x axis x status."""
    cols = ["subject", "axis", "status", "n_sessions", "taus_us"]
    if sessions.empty or not {"status", "G50"} <= set(sessions.columns):
        return pd.DataFrame(columns=cols)
    s = sessions[sessions["axis"].isin(list(axes)) & ~(sessions["status"].isin(statuses) & sessions["G50"].notna())]
    if s.empty:
        return pd.DataFrame(columns=cols)
    return (s.groupby(["subject", "axis", "status"])["tau_us"]
            .agg(n_sessions="size", taus_us=lambda t: " ".join(f"{v:g}" for v in sorted(t))).reset_index())


# ------------------------------------------------------------------ measurement bootstrap (uncertainty only)
def perturb_thresholds(thr: pd.DataFrame, rng, level: float = 0.95) -> pd.DataFrame:
    """One bootstrap draw of the session thresholds (measurement uncertainty of each session):
    ok        -> log G50 ~ Normal(log G50, sd), sd from the profile-likelihood CI ((log hi - log lo) / (2 z)),
                 or G50_se / G50 when the CI is missing;
    separated -> uniform in [highest No, lowest Yes] (the only information the data give).
    Used ONLY to compute intervals: the main values are always computed on the undrawn thresholds."""
    from scipy.stats import norm
    z = norm.ppf(0.5 + level / 2)
    d = thr.copy()
    g = d["G50"].to_numpy(float).copy()
    nan = np.full(len(d), np.nan)
    lo = d["G50_lo"].to_numpy(float) if "G50_lo" in d else nan
    hi = d["G50_hi"].to_numpy(float) if "G50_hi" in d else nan
    se = d["G50_se"].to_numpy(float) if "G50_se" in d else nan
    with np.errstate(all="ignore"):
        sd = np.where(np.isfinite(lo) & np.isfinite(hi) & (lo > 0), (np.log(hi) - np.log(lo)) / (2 * z), se / g)
    sd = np.where(np.isfinite(sd), sd, 0.0)
    sep = (d["threshold_source"] == "bracket_midpoint").to_numpy()
    ok = ~sep
    g[ok] = g[ok] * np.exp(rng.normal(0, 1, ok.sum()) * sd[ok])
    if sep.any():
        a, b = d.loc[sep, "bracket_lo"].to_numpy(float), d.loc[sep, "bracket_hi"].to_numpy(float)
        lo_, hi_ = np.minimum(a, b), np.maximum(a, b)
        g[sep] = lo_ + rng.uniform(0, 1, sep.sum()) * (hi_ - lo_)
    d["G50"] = g
    return d


# ------------------------------------------------------------------ pairs and matched points
def reference_pairs(subjects, reference="each") -> list:
    """(reference, target) pairs. reference='each': every subject is the reference in turn (all ordered pairs);
    otherwise the named subject against every other one (no pair if it is not among `subjects`)."""
    subs = sorted(dict.fromkeys(subjects), key=subject_sort_key)
    if reference in (None, "", "each"):
        return [(r, t) for r in subs for t in subs if r != t]
    return [(reference, t) for t in subs if t != reference] if reference in subs else []


def matched_points(thr: pd.DataFrame, ref: str, target: str, axis: str, interpolate=True) -> pd.DataFrame:
    """Rise times where the TARGET was measured on `axis` and the reference has a value at the same rise time.
    interpolate=True (default): the reference value is read on the reference's least-squares straight line
    G = a + b*tau (its own points on that axis, never extrapolated outside its measured rise times).
    interpolate=False: only rise times measured on both, with the measured values.
    The target values are always the measured ones.
    thr: output of `session_thresholds`. Columns: tau_us, target_mTm, reference_mTm, reference_interpolated (rise time
    not measured on the reference), bracket_midpoint (one of the two values is the midpoint of a separated session)."""
    cols = ["tau_us", "target_mTm", "reference_mTm", "reference_interpolated", "bracket_midpoint"]
    t = thr[(thr["subject"] == target) & (thr["axis"] == axis)].sort_values("tau_us").drop_duplicates("tau_us")
    r = thr[(thr["subject"] == ref) & (thr["axis"] == axis)].sort_values("tau_us").drop_duplicates("tau_us")
    if t.empty or r.empty:
        return pd.DataFrame(columns=cols)
    taus = t["tau_us"].to_numpy(float)
    rmap = dict(zip(r["tau_us"].astype(float), r["G50"].astype(float)))
    rsrc = dict(zip(r["tau_us"].astype(float), r["threshold_source"]))
    exact = np.array([v in rmap for v in taus])
    if interpolate:
        gref = line_values(r["tau_us"], r["G50"], taus)
    else:
        gref = np.array([rmap.get(v, np.nan) for v in taus])
    out = pd.DataFrame({"tau_us": taus, "target_mTm": t["G50"].to_numpy(float), "reference_mTm": gref,
                        "reference_interpolated": ~exact,
                        "bracket_midpoint": (t["threshold_source"].to_numpy() == "bracket_midpoint")
                        | np.array([rsrc.get(v) == "bracket_midpoint" for v in taus], dtype=bool)})
    return out[np.isfinite(out["reference_mTm"])].reset_index(drop=True)


# ------------------------------------------------------------------ single-axis scale factors
def single_axis_factors(thr: pd.DataFrame, pairs, axes=("X", "Y", "Z"), interpolate=True) -> pd.DataFrame:
    """One scale factor per single axis and per (reference, target) pair = geometric mean, over the matched rise times,
    of target threshold / reference threshold (least squares on log values). 1.20 = the target needs a 20% stronger
    gradient than the reference. status: ok | no_data_reference | no_data_target | no_common_rise_time."""
    rows = []
    for ref, tgt in pairs:
        for a in axes:
            m = matched_points(thr, ref, tgt, a, interpolate)
            has_r = bool(((thr["subject"] == ref) & (thr["axis"] == a)).any())
            has_t = bool(((thr["subject"] == tgt) & (thr["axis"] == a)).any())
            status = ("no_data_reference" if not has_r else "no_data_target" if not has_t
                      else "no_common_rise_time" if m.empty else "ok")
            lf = log_factor(m["target_mTm"], m["reference_mTm"]) if len(m) else np.nan
            rows.append(dict(reference=ref, target=tgt, axis=a,
                             scale_factor=float(np.exp(lf)) if np.isfinite(lf) else np.nan,
                             n_rise_times=len(m), rise_times_us=" ".join(f"{v:g}" for v in m["tau_us"]),
                             n_reference_interpolated=int(m["reference_interpolated"].sum()) if len(m) else 0,
                             n_bracket_midpoint=int(m["bracket_midpoint"].sum()) if len(m) else 0, status=status))
    return pd.DataFrame(rows, columns=["reference", "target", "axis", "scale_factor", "n_rise_times", "rise_times_us",
                                       "n_reference_interpolated", "n_bracket_midpoint", "status"])


# ------------------------------------------------------------------ rules: combined scale factor from the single-axis ones
BEST_AXIS = "best_axis"
RULES = {                                   # rule id -> label shown to the user
    "no_scaling": "No scaling (target = reference)",
    "factor_X": "Factor of X",
    "factor_Y": "Factor of Y",
    "factor_Z": "Factor of Z",
    "geometric_mean": "Geometric mean of the factors",
    "arithmetic_mean": "Arithmetic mean of the factors",
    "smallest": "Smallest factor",
    "largest": "Largest factor",
    BEST_AXIS: "Best single axis (learned on the other combined axes)",
}


def rules_for(axis: str) -> list:
    """Rules that apply to a combined axis (the factor of an axis that is not one of its components is left out)."""
    comps = components(axis)
    return [r for r in RULES if not (r.startswith("factor_") and r[-1] not in comps)]


def combined_factor(rule: str, factors: dict, comps) -> float:
    """Combined scale factor of a rule from the single-axis factors {axis: factor} of the components.
    NaN when a needed factor is missing. `best_axis` is resolved in `rule_errors` (it needs the other combined axes)."""
    if rule == "no_scaling":
        return 1.0
    if rule.startswith("factor_"):
        return float(factors.get(rule[-1], np.nan))
    if rule not in ("geometric_mean", "arithmetic_mean", "smallest", "largest"):
        raise ValueError(f"unknown rule {rule!r}")
    f = np.array([factors.get(a, np.nan) for a in comps], float)
    if len(f) == 0 or not np.all(np.isfinite(f) & (f > 0)):
        return np.nan
    return float({"geometric_mean": np.exp(np.mean(np.log(f))), "arithmetic_mean": np.mean(f),
                  "smallest": f.min(), "largest": f.max()}[rule])


# ------------------------------------------------------------------ predictions and errors
def rule_errors(thr: pd.DataFrame, pairs, targets=DEFAULT_OPTIONS["targets"], interpolate=True,
                factors: pd.DataFrame | None = None) -> tuple:
    """Predict every combined axis of every target subject with every rule.
    Prediction at a rise time = combined scale factor x reference threshold on that combined axis at the same rise time
    (reference read on its own straight line). Nothing measured on the target's combined axis is used.
    Returns (errors, predictions):
      errors: one row per reference x target x combined axis x rule: combined_factor, chosen_axis (best_axis rule),
              n_points, prediction_error_pct (= 100*(exp(log_rmse)-1)), log_rmse, mean_abs_error_pct,
              observed_factor (information only: factor measured directly on the combined axis, the best any rule could
              reach), status (ok | no_matched_point | missing_factor | not_learnable);
      predictions: one row per point and rule (measured, reference, predicted, error_pct = 100*(predicted/measured - 1))."""
    if factors is None:
        factors = single_axis_factors(thr, pairs, interpolate=interpolate)
    fmap = {(r.reference, r.target, r.axis): r.scale_factor for r in factors.itertuples()}
    erows, prows = [], []
    for ref, tgt in pairs:
        pts = {t: matched_points(thr, ref, tgt, t, interpolate) for t in targets}
        for t in targets:
            comps = components(t)
            f = {a: fmap.get((ref, tgt, a), np.nan) for a in comps}
            m = pts[t]
            lf_obs = log_factor(m["target_mTm"], m["reference_mTm"]) if len(m) else np.nan
            for rule in rules_for(t):
                chosen = ""
                if rule == BEST_AXIS:
                    chosen = _best_axis(ref, tgt, t, targets, pts, fmap)
                    k = f.get(chosen, np.nan) if chosen else np.nan
                else:
                    k = combined_factor(rule, f, comps)
                status = ("no_matched_point" if m.empty else
                          "not_learnable" if rule == BEST_AXIS and not chosen else
                          "missing_factor" if not np.isfinite(k) else "ok")
                pred = k * m["reference_mTm"].to_numpy(float) if status == "ok" else np.array([])
                met = metrics(m["target_mTm"], pred) if status == "ok" else metrics([], [])
                erows.append(dict(reference=ref, target=tgt, combined_axis=t, rule=rule, rule_label=RULES[rule],
                                  combined_factor=k, chosen_axis=chosen, n_points=met["n_obs"],
                                  prediction_error_pct=met["rel_err_pct"], log_rmse=met["log_rmse"],
                                  mean_abs_error_pct=met["mape_pct"],
                                  observed_factor=float(np.exp(lf_obs)) if np.isfinite(lf_obs) else np.nan,
                                  status=status))
                for (_, p), g in zip(m.iterrows(), pred):
                    prows.append(dict(reference=ref, target=tgt, combined_axis=t, rule=rule, tau_us=p["tau_us"],
                                      measured_mTm=p["target_mTm"], reference_mTm=p["reference_mTm"],
                                      predicted_mTm=g, error_pct=100 * (g / p["target_mTm"] - 1),
                                      reference_interpolated=bool(p["reference_interpolated"]),
                                      bracket_midpoint=bool(p["bracket_midpoint"])))
    ecols = ["reference", "target", "combined_axis", "rule", "rule_label", "combined_factor", "chosen_axis", "n_points",
             "prediction_error_pct", "log_rmse", "mean_abs_error_pct", "observed_factor", "status"]
    pcols = ["reference", "target", "combined_axis", "rule", "tau_us", "measured_mTm", "reference_mTm", "predicted_mTm",
             "error_pct", "reference_interpolated", "bracket_midpoint"]
    return pd.DataFrame(erows, columns=ecols), pd.DataFrame(prows, columns=pcols)


def _best_axis(ref, tgt, target, targets, pts, fmap) -> str:
    """Component of `target` whose own factor best predicted (lowest log RMSE, all points pooled) the OTHER combined axes
    of the same pair that contain it. '' when no other combined axis can score any component."""
    score = {}
    for a in components(target):
        k = fmap.get((ref, tgt, a), np.nan)
        if not np.isfinite(k):
            continue
        res = []
        for other in targets:
            if other == target or a not in components(other) or pts[other].empty:
                continue
            m = pts[other]
            res.extend(np.log(m["target_mTm"].to_numpy(float)) - np.log(k * m["reference_mTm"].to_numpy(float)))
        if res:
            score[a] = float(np.sqrt(np.mean(np.square(res))))
    return min(score, key=score.get) if score else ""


def rule_summary(errors: pd.DataFrame) -> pd.DataFrame:
    """Per combined axis (and 'all' combined axes together): for each rule, the number of (reference, target) pairs,
    the mean and largest prediction error (%), and the number of pairs it wins (smallest error; ties all win).
    Sorted by mean error (rank 1 = best)."""
    cols = ["combined_axis", "rule", "rule_label", "n_pairs", "mean_error_pct", "max_error_pct", "n_wins", "rank"]
    ok = errors[errors["status"] == "ok"].copy() if len(errors) else errors
    if ok.empty:
        return pd.DataFrame(columns=cols)
    best = ok.groupby(["reference", "target", "combined_axis"])["log_rmse"].transform("min")
    ok["win"] = np.isclose(ok["log_rmse"], best, rtol=0, atol=1e-9)
    parts = []
    for name, d in list(ok.groupby("combined_axis")) + [("all", ok)]:
        g = d.groupby(["rule", "rule_label"]).agg(n_pairs=("log_rmse", "size"),
                                                  mean_error_pct=("prediction_error_pct", "mean"),
                                                  max_error_pct=("prediction_error_pct", "max"),
                                                  n_wins=("win", "sum")).reset_index()
        g.insert(0, "combined_axis", name)
        g = g.sort_values(["mean_error_pct", "rule"]).reset_index(drop=True)
        g["rank"] = np.arange(1, len(g) + 1)
        parts.append(g)
    return pd.concat(parts, ignore_index=True)[cols]


# ------------------------------------------------------------------ uncertainty (bootstrap: intervals ONLY)
def scaling_uncertainty(result: dict, n_boot=200, seed=0, level=0.95) -> dict:
    """Measurement bootstrap of the method. Each draw replaces every session threshold by a value drawn from its own
    uncertainty (`perturb_thresholds`: profile-likelihood CI for ok sessions, uniform in the bracket for separated ones),
    then recomputes the single-axis factors, the combined factors and the prediction errors for the SAME pairs.
    Returns percentile intervals only (never a replacement value, never a choice of rule):
      factors: reference, target, axis, factor_lo, factor_hi, n_boot_ok
      errors:  reference, target, combined_axis, rule, combined_factor_lo/hi, error_lo/hi (prediction error %), n_boot_ok
      summary: combined_axis, rule, mean_error_lo/hi (mean prediction error % over the pairs, per draw), n_boot_ok.
    The thresholds need G50_lo / G50_hi (sessions fitted with intervals) for ok sessions; without them only separated
    sessions vary."""
    thr, pairs = result["thresholds"], result["pairs"]
    targets = tuple(result.get("targets") or sorted(result["errors"]["combined_axis"].unique()))
    interpolate = result.get("interpolate", True)
    rng = np.random.default_rng(seed)
    fk, ek = ["reference", "target", "axis"], ["reference", "target", "combined_axis", "rule"]
    fdraws, edraws, sdraws = [], [], []
    for b in range(int(n_boot) if pairs and len(thr) else 0):
        tb = perturb_thresholds(thr, rng, level)
        f = single_axis_factors(tb, pairs, interpolate=interpolate)
        e, _ = rule_errors(tb, pairs, targets, interpolate, f)
        fdraws.append(f[fk + ["scale_factor"]].assign(draw=b))
        edraws.append(e[ek + ["combined_factor", "prediction_error_pct"]].assign(draw=b))
        s = rule_summary(e)
        sdraws.append(s[["combined_axis", "rule", "mean_error_pct"]].assign(draw=b))
    lo_q, hi_q = 50 * (1 - level), 50 * (1 + level)

    def pct(draws, keys, cols, names):
        """Percentile interval of each column per key; n_boot_ok = draws where the last column is finite."""
        empty = pd.DataFrame(columns=keys + [f"{n}_{s}" for n in names for s in ("lo", "hi")] + ["n_boot_ok"])
        if not draws:
            return empty
        d = pd.concat(draws, ignore_index=True)
        out = d[keys].drop_duplicates().reset_index(drop=True)
        for c, n in zip(cols, names):
            ok = d[np.isfinite(d[c].astype(float))]
            q = ok.groupby(keys, sort=False)[c].agg(lo=lambda x: np.percentile(x, lo_q),
                                                    hi=lambda x: np.percentile(x, hi_q)).reset_index()
            out = out.merge(q.rename(columns={"lo": f"{n}_lo", "hi": f"{n}_hi"}), on=keys, how="left")
        last = d[np.isfinite(d[cols[-1]].astype(float))].groupby(keys, sort=False).size().rename("n_boot_ok").reset_index()
        out = out.merge(last, on=keys, how="left")
        out["n_boot_ok"] = out["n_boot_ok"].fillna(0).astype(int)
        return out[empty.columns]

    return dict(n_boot=int(n_boot), level=level,
                factors=pct(fdraws, fk, ["scale_factor"], ["factor"]),
                errors=pct(edraws, ek, ["combined_factor", "prediction_error_pct"], ["combined_factor", "error"]),
                summary=pct(sdraws, ["combined_axis", "rule"], ["mean_error_pct"], ["mean_error"]))


def with_intervals(result: dict, unc: dict | None) -> dict:
    """Copy of `result` whose factors / errors / summary tables get the interval columns of `unc` appended.
    The main values (factors, errors, ranks, chosen axes) are never changed."""
    out = dict(result)
    if not unc:
        return out
    for name, keys in (("factors", ["reference", "target", "axis"]),
                       ("errors", ["reference", "target", "combined_axis", "rule"]),
                       ("summary", ["combined_axis", "rule"])):
        base, extra = result[name], unc[name]
        if len(base):
            merged = base.reset_index(drop=True).merge(extra, on=keys, how="left")
            if not merged[base.columns].equals(base.reset_index(drop=True)):
                raise RuntimeError("the intervals must not change the main values")
            out[name] = merged
    out["bootstrap"] = dict(n_boot=unc["n_boot"], level=unc["level"])
    return out


RULE_COLORS = {"no_scaling": "#6b7280", "factor_X": "#2e7d32", "factor_Y": "#8d6e63", "factor_Z": "#546e7a",
               "geometric_mean": "#e65100", "arithmetic_mean": "#f9a825", "smallest": "#00838f", "largest": "#ad1457",
               BEST_AXIS: "#6a1b9a"}


def pair_plot_data(result: dict, pair, rules) -> list:
    """What a figure of one (reference, target) pair draws, one dict per combined axis:
    axis, reference (tau_us, mTm, bracket_midpoint: every measured value of the reference on that axis; line: its
    least-squares straight line over its measured rise times, None with fewer than 2), target (same for the target),
    rules: list of dict(rule, label, color, factor, error_pct, chosen_axis, tau_us, mTm: predicted points,
    line: factor x the reference straight line). Measured points are never joined to each other."""
    ref, tgt = pair
    thr, e, p = result["thresholds"], result["errors"], result["predictions"]
    out = []
    for t in result.get("targets", ()):
        def curve(s):
            d = thr[(thr["subject"] == s) & (thr["axis"] == t)].sort_values("tau_us")
            fit = straight_line(d["tau_us"], d["G50"])
            line = None if fit is None else dict(tau_us=np.array([fit[2], fit[3]]),
                                                 mTm=np.array([fit[0] + fit[1] * fit[2], fit[0] + fit[1] * fit[3]]))
            return dict(tau_us=d["tau_us"].to_numpy(float), mTm=d["G50"].to_numpy(float),
                        bracket_midpoint=(d["threshold_source"] == "bracket_midpoint").to_numpy(), line=line)
        rc = curve(ref)
        rr = []
        for rule in rules:
            row = e[(e["reference"] == ref) & (e["target"] == tgt) & (e["combined_axis"] == t) & (e["rule"] == rule)]
            if row.empty or row["status"].iloc[0] != "ok":
                continue
            q = p[(p["reference"] == ref) & (p["target"] == tgt) & (p["combined_axis"] == t) & (p["rule"] == rule)]
            q = q.sort_values("tau_us")
            rr.append(dict(rule=rule, label=RULES[rule], color=RULE_COLORS[rule],
                           factor=float(row["combined_factor"].iloc[0]), error_pct=float(row["prediction_error_pct"].iloc[0]),
                           chosen_axis=row["chosen_axis"].iloc[0], tau_us=q["tau_us"].to_numpy(float),
                           mTm=q["predicted_mTm"].to_numpy(float),
                           line=None if rc["line"] is None else dict(tau_us=rc["line"]["tau_us"],
                                                                     mTm=float(row["combined_factor"].iloc[0]) * rc["line"]["mTm"])))
        out.append(dict(axis=t, reference=rc, target=curve(tgt), rules=rr))
    return out


def extend_line(line: dict, x_max: float) -> dict:
    """The same straight line drawn over the whole figure, from rise time 0 to `x_max` (display only: no value is ever
    read on the extended part)."""
    t, g = np.asarray(line["tau_us"], float), np.asarray(line["mTm"], float)
    b = (g[1] - g[0]) / (t[1] - t[0])
    x = np.array([0.0, float(x_max)])
    return dict(tau_us=x, mTm=g[0] + b * (x - t[0]))


def rule_legend(r: dict) -> str:
    """'Geometric mean of the factors (x1.15): 42.3% error'."""
    extra = f", axis {r['chosen_axis']}" if r.get("chosen_axis") else ""
    return f"{r['label']} (x{r['factor']:.2f}{extra}): {r['error_pct']:.1f}% error"


GLOSSARY = [
    ("Reference", "the subject whose measured curves are used to make the prediction."),
    ("Target", "the subject whose combined axis (X+Y, X+Z, Y+Z) is predicted; its combined-axis measurements are only used to "
               "check the prediction."),
    ("Scale factor", "target threshold / reference threshold on a single axis (X, Y or Z), one value per axis: the typical "
                     "ratio over the rise times measured on both. 1.20 = the target needs a 20% stronger gradient."),
    ("Rule", "how the scale factors of the single axes are combined into one factor for a combined axis. "
             "Prediction = that factor x the reference threshold on the combined axis, at the same rise time."),
    ("Straight line", "least-squares line G = a + b x rise time through the measured points of one subject on one axis "
                      "(the shape of a PNS threshold line). The reference value at a rise time is read on this line, "
                      "never outside the measured rise times. Measured points are never joined to each other."),
    ("Prediction error", "typical distance between prediction and measurement, in % (10% = on average 10% off)."),
    ("Bootstrap interval", "range compatible with the measurement uncertainty of each threshold (95%). It never changes "
                           "the values themselves."),
]


def pair_label(ref, tgt) -> str:
    return f"{ref} -> {tgt}"


def readable_tables(result: dict) -> dict:
    """Short tables for the screen (the CSV files keep every column).
    factors: one row per pair, one column per single axis: 'scale factor (n rise times)'.
    errors[<combined axis>]: one row per rule, one column per pair with the prediction error (%), plus the mean;
    a first row gives the factor observed directly on the combined axis (information only).
    When `with_intervals` was applied, each value is followed by its bootstrap interval in brackets."""
    f, e = result["factors"], result["errors"]
    out = {"factors": pd.DataFrame(), "errors": {}}

    def iv(row, name, nd):
        lo, hi = row.get(f"{name}_lo", np.nan), row.get(f"{name}_hi", np.nan)
        return f" [{lo:.{nd}f}-{hi:.{nd}f}]" if np.isfinite(lo) and np.isfinite(hi) else ""
    if len(f):
        f = f.assign(pair=[pair_label(r, t) for r, t in zip(f["reference"], f["target"])])
        cell = [f"{r['scale_factor']:.2f}{iv(r, 'factor', 2)} ({r['n_rise_times']})" if np.isfinite(r["scale_factor"])
                else r["status"].replace("_", " ") for _, r in f.iterrows()]
        out["factors"] = (f.assign(cell=cell).pivot(index="pair", columns="axis", values="cell")
                          .reindex([pair_label(*p) for p in result["pairs"]]).reset_index()
                          .rename(columns={"pair": "Reference -> target"}))
        out["factors"].columns.name = None
    for t, d in e.groupby("combined_axis", sort=False) if len(e) else []:
        d = d.assign(pair=[pair_label(r, x) for r, x in zip(d["reference"], d["target"])])
        val = [f"{r['prediction_error_pct']:.1f}{iv(r, 'error', 1)}" if r["status"] == "ok"
               else r["status"].replace("_", " ") for _, r in d.iterrows()]
        w = d.assign(val=val).pivot(index="rule", columns="pair", values="val")
        pairs = [pair_label(*p) for p in result["pairs"]]
        w = w.reindex(index=[r for r in RULES if r in w.index], columns=[p for p in pairs if p in w.columns])
        sm = result["summary"]
        sm = sm[sm["combined_axis"] == t].set_index("rule") if len(sm) else sm
        w["mean"] = [f"{sm.loc[r, 'mean_error_pct']:.1f}{iv(sm.loc[r], 'mean_error', 1)}" if r in sm.index else ""
                     for r in w.index]
        chosen = d[d["rule"] == BEST_AXIS].set_index("pair")["chosen_axis"]
        lab = [RULES[r] + (f" [{', '.join(f'{p}: {c}' for p, c in chosen.items() if c)}]"
                           if r == BEST_AXIS and (chosen != "").any() else "") for r in w.index]
        obs = d.drop_duplicates("pair").set_index("pair")["observed_factor"]
        top = pd.DataFrame([["Observed factor on " + t + " (information)"] +
                            [f"{obs.get(p, np.nan):.2f}" if np.isfinite(obs.get(p, np.nan)) else "" for p in w.columns[:-1]]
                            + [""]], columns=["Rule"] + list(w.columns))
        body = pd.DataFrame({"Rule": lab, **{c: w[c].to_numpy() for c in w.columns}})
        out["errors"][t] = pd.concat([top, body], ignore_index=True)
    return out


def scaling_analysis(sessions: pd.DataFrame, opt: dict | None = None, subjects=None) -> dict:
    """Whole method on the individual sessions (output of `subject_curves.fit_all_sessions`), WITHOUT bootstrap.
    `subjects`: restrict to these subjects (GUI filters). Returns dict(thresholds, pairs, factors, errors, predictions,
    summary, unusable)."""
    opt = dict(DEFAULT_OPTIONS, **(opt or {}))
    targets = tuple(opt["targets"])
    axes = ("X", "Y", "Z") + targets
    if len(sessions):
        thr = session_thresholds(sessions, opt["statuses"], opt["separated_value"])
        unusable = unusable_sessions(sessions, axes, opt["statuses"])
    else:
        thr = pd.DataFrame(columns=["subject", "axis", "tau_us", "G50", "threshold_source"])
        unusable = unusable_sessions(pd.DataFrame(), axes, opt["statuses"])
    if subjects is not None:
        thr = thr[thr["subject"].isin(list(subjects))]
        unusable = unusable[unusable["subject"].isin(list(subjects))]
    pairs = reference_pairs(subjects if subjects is not None else thr["subject"].unique(), opt["reference"])
    factors = single_axis_factors(thr, pairs, interpolate=opt["interpolate"])
    errors, preds = rule_errors(thr, pairs, targets, opt["interpolate"], factors)
    return dict(thresholds=thr, pairs=pairs, factors=factors, errors=errors, predictions=preds,
                summary=rule_summary(errors), unusable=unusable, targets=targets, interpolate=opt["interpolate"])
