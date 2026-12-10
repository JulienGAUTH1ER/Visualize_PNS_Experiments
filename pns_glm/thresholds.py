"""Shared building blocks for the between-subject analyses of individual session thresholds:
threshold of each session (ok -> G50, separated -> midpoint of the bracket), unusable sessions, measurement bootstrap
of the thresholds (uncertainty only), (reference, target) pairs, prediction error (%) and the ranking of rules."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .axes import subject_sort_key


# ------------------------------------------------------------------ errors
def _valid(G, P):
    G, P = np.asarray(G, float), np.asarray(P, float)
    return np.isfinite(G) & np.isfinite(P) & (G > 0) & (P > 0)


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


# ------------------------------------------------------------------ pairs
def reference_pairs(subjects, reference="each") -> list:
    """(reference, target) pairs. reference='each': every subject is the reference in turn (all ordered pairs);
    otherwise the named subject against every other one (no pair if it is not among `subjects`)."""
    subs = sorted(dict.fromkeys(subjects), key=subject_sort_key)
    if reference in (None, "", "each"):
        return [(r, t) for r in subs for t in subs if r != t]
    return [(reference, t) for t in subs if t != reference] if reference in subs else []


# ------------------------------------------------------------------ ranking of rules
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
