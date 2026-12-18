"""Are our thresholds consistent with Berkeley's? (axes X, Y, Z; same threshold-line method on both sides)

1. Each of our thresholds against the Berkeley subjects at the SAME rise time. The Berkeley lines are evaluated at our
   rise time tau, using only the lines measured at tau (tau inside [first, last] rise time of the line, no
   extrapolation):
       percentile = 100 * share of Berkeley values below ours (+ half of the ties)
   If our subjects come from the same population, a threshold falls outside the Berkeley 25-75 % interval half of the
   time: the number outside is compared with n/2 (two-sided binomial test, points treated as independent although
   several come from the same subject).
2. Our mean line against Berkeley's (mean of the subjects' intercepts and slopes, `mean_lines`), with a 95 % percentile
   interval for Berkeley from a bootstrap over the Berkeley subjects (subjects resampled with replacement, mean line
   recomputed): rheobase R = a, chronaxie c = a / b, and the mean-line value at each of our rise times inside the
   Berkeley rise times. Our side has too few subjects for a bootstrap: point values only.
Berkeley gives thresholds only, so BOTH sides use the least-squares line through the session thresholds here (ours:
ok -> G50, separated -> bracket midpoint), not the pulse-level lines used elsewhere for our data (`pulse_lines`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

POINT_COLUMNS = ["subject", "axis", "tau_us", "G_ours_mTm", "n_berkeley_lines", "berkeley_q25_mTm",
                 "berkeley_median_mTm", "berkeley_q75_mTm", "percentile", "position"]
SUMMARY_COLUMNS = ["axis", "n_points", "n_below_25", "n_inside_25_75", "n_above_75", "expected_outside",
                   "p_binomial_outside", "median_percentile"]
LINE_COLUMNS = ["axis", "source", "n_lines", "rheobase_mTm", "rheobase_lo", "rheobase_hi", "chronaxie_us",
                "chronaxie_lo", "chronaxie_hi", "ours_inside_berkeley_95"]
VALUE_COLUMNS = ["axis", "tau_us", "ours_mean_line_mTm", "berkeley_mean_line_mTm", "berkeley_lo_mTm", "berkeley_hi_mTm",
                 "ratio_ours_to_berkeley", "ours_inside_berkeley_95"]
EQUATIONS = [
    ("percentile of our threshold", "100 * share of Berkeley lines a_s + b_s tau below G_ours (lines measured at tau)"),
    ("expected under the same population", "half of our thresholds outside the Berkeley 25-75 % interval"),
    ("mean line", "a_mean + b_mean tau;  R = a_mean,  c = a_mean / b_mean"),
    ("Berkeley 95 % interval", "2.5 and 97.5 percentiles over bootstrap replicates (Berkeley subjects resampled)"),
]


def _usable(lines: pd.DataFrame) -> pd.DataFrame:
    if not len(lines):
        return lines
    return lines[np.isfinite(lines["intercept_mTm"].astype(float)) & np.isfinite(lines["slope_mTm_per_us"].astype(float))]


def values_at(lines: pd.DataFrame, tau: float) -> np.ndarray:
    """a_s + b_s * tau of the lines measured at tau."""
    u = _usable(lines)
    if not len(u):
        return np.array([])
    u = u[(u["tau_min_us"] <= tau + 1e-9) & (u["tau_max_us"] >= tau - 1e-9)]
    return u["intercept_mTm"].to_numpy(float) + u["slope_mTm_per_us"].to_numpy(float) * tau


def percentile_points(our_thr: pd.DataFrame, berk_lines: pd.DataFrame, min_lines: int = 5) -> pd.DataFrame:
    """One row per our threshold (columns subject, axis, tau_us, G50), on the axes of `berk_lines`."""
    rows = []
    for _, r in our_thr.iterrows():
        v = values_at(berk_lines[berk_lines["axis"] == r["axis"]], r["tau_us"]) if len(berk_lines) else np.array([])
        g = float(r["G50"])
        row = dict(subject=r["subject"], axis=r["axis"], tau_us=r["tau_us"], G_ours_mTm=g, n_berkeley_lines=len(v),
                   berkeley_q25_mTm=np.nan, berkeley_median_mTm=np.nan, berkeley_q75_mTm=np.nan, percentile=np.nan,
                   position="too few Berkeley lines")
        if len(v) >= min_lines:
            q25, q50, q75 = np.percentile(v, [25, 50, 75])
            pct = 100 * (np.mean(v < g) + 0.5 * np.mean(v == g))
            row.update(berkeley_q25_mTm=q25, berkeley_median_mTm=q50, berkeley_q75_mTm=q75, percentile=pct,
                       position="below 25 %" if g < q25 else "above 75 %" if g > q75 else "inside 25-75 %")
        rows.append(row)
    return pd.DataFrame(rows, columns=POINT_COLUMNS)


def percentile_summary(points: pd.DataFrame) -> pd.DataFrame:
    """Per axis and over all axes ('all'): counts below / inside / above, binomial test of the number outside."""
    from scipy.stats import binomtest
    rows = []
    p = points[points["position"] != "too few Berkeley lines"] if len(points) else points
    groups = [(a, g) for a, g in p.groupby("axis")] + ([("all", p)] if len(p) else [])
    for a, g in groups:
        out = int((g["position"] != "inside 25-75 %").sum())
        n = len(g)
        rows.append(dict(axis=a, n_points=n, n_below_25=int((g["position"] == "below 25 %").sum()),
                         n_inside_25_75=n - out, n_above_75=int((g["position"] == "above 75 %").sum()),
                         expected_outside=n / 2, p_binomial_outside=binomtest(out, n, 0.5).pvalue if n else np.nan,
                         median_percentile=float(g["percentile"].median())))
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def _rc(a, b):
    return (a, a / b) if (a > 0 and b > 0) else (a, np.nan)


def bootstrap_mean_line(lines: pd.DataFrame, n_boot: int = 2000, seed: int = 0, taus=()) -> dict:
    """Mean line of `lines` (one axis) and 95 % percentile intervals from a bootstrap over the subjects.
    dict(n_lines, R, c, R_lo, R_hi, c_lo, c_hi, values=DataFrame(tau_us, mean, lo, hi))."""
    u = _usable(lines)
    a, b = u["intercept_mTm"].to_numpy(float), u["slope_mTm_per_us"].to_numpy(float)
    taus = np.asarray(list(taus), float)
    out = dict(n_lines=len(u), R=np.nan, c=np.nan, R_lo=np.nan, R_hi=np.nan, c_lo=np.nan, c_hi=np.nan,
               values=pd.DataFrame(dict(tau_us=taus, mean=np.nan, lo=np.nan, hi=np.nan)))
    if len(u) < 2:
        return out
    R, c = _rc(a.mean(), b.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(u), size=(n_boot, len(u)))
    ma, mb = a[idx].mean(1), b[idx].mean(1)
    cs = np.where((ma > 0) & (mb > 0), ma / np.where(mb > 0, mb, 1.0), np.nan)
    vals = ma[:, None] + mb[:, None] * taus[None, :]
    out.update(R=R, c=c, R_lo=np.percentile(ma, 2.5), R_hi=np.percentile(ma, 97.5),
               c_lo=np.nanpercentile(cs, 2.5) if np.isfinite(cs).any() else np.nan,
               c_hi=np.nanpercentile(cs, 97.5) if np.isfinite(cs).any() else np.nan,
               values=pd.DataFrame(dict(tau_us=taus, mean=a.mean() + b.mean() * taus,
                                        lo=np.percentile(vals, 2.5, axis=0) if len(taus) else [],
                                        hi=np.percentile(vals, 97.5, axis=0) if len(taus) else [])))
    return out


def compare_lines(our: dict, berk: dict, axis: str, n_boot: int = 2000, seed: int = 0) -> tuple:
    """(lines table, values table) for one axis. `our`, `berk` = mean_lines.mean_threshold_analysis of that axis."""
    ol, bl = our["lines"], berk["lines"]
    om = our["mean"].iloc[0] if len(our["mean"]) else None
    btau = berk["thresholds"]["tau_us"] if len(berk["thresholds"]) else pd.Series(dtype=float)
    otau = np.sort(our["thresholds"]["tau_us"].unique()) if len(our["thresholds"]) else np.array([])
    taus = otau[(otau >= btau.min()) & (otau <= btau.max())] if len(btau) else np.array([])
    bs = bootstrap_mean_line(bl, n_boot, seed, taus)
    oR = float(om["rheobase_mTm"]) if om is not None else np.nan
    oc = float(om["chronaxie_us"]) if om is not None else np.nan
    lines = pd.DataFrame([
        dict(axis=axis, source="ours", n_lines=int(om["n_subjects"]) if om is not None else 0, rheobase_mTm=oR,
             rheobase_lo=np.nan, rheobase_hi=np.nan, chronaxie_us=oc, chronaxie_lo=np.nan, chronaxie_hi=np.nan,
             ours_inside_berkeley_95=("R " + ("yes" if bs["R_lo"] <= oR <= bs["R_hi"] else "no") + ", c " +
                                      ("yes" if bs["c_lo"] <= oc <= bs["c_hi"] else "no"))
             if np.isfinite(oR) and np.isfinite(bs["R_lo"]) else ""),
        dict(axis=axis, source="Berkeley", n_lines=bs["n_lines"], rheobase_mTm=bs["R"], rheobase_lo=bs["R_lo"],
             rheobase_hi=bs["R_hi"], chronaxie_us=bs["c"], chronaxie_lo=bs["c_lo"], chronaxie_hi=bs["c_hi"],
             ours_inside_berkeley_95="")], columns=LINE_COLUMNS)
    rows = []
    for _, v in bs["values"].iterrows():
        o = float(om["intercept_mTm"] + om["slope_mTm_per_us"] * v["tau_us"]) if om is not None and \
            np.isfinite(om["intercept_mTm"]) else np.nan
        rows.append(dict(axis=axis, tau_us=v["tau_us"], ours_mean_line_mTm=o, berkeley_mean_line_mTm=v["mean"],
                         berkeley_lo_mTm=v["lo"], berkeley_hi_mTm=v["hi"],
                         ratio_ours_to_berkeley=o / v["mean"] if np.isfinite(o) and v["mean"] > 0 else np.nan,
                         ours_inside_berkeley_95=("yes" if v["lo"] <= o <= v["hi"] else "no") if np.isfinite(o) else ""))
    return lines, pd.DataFrame(rows, columns=VALUE_COLUMNS)


def compare_with_berkeley(our_sessions: pd.DataFrame, berk_sessions: pd.DataFrame, axes=("X", "Y", "Z"),
                          our_subjects=None, berk_subjects=None, n_boot: int = 2000, seed: int = 0) -> dict:
    """Whole comparison. Our thresholds: status ok (G50) and separated (bracket midpoint); Berkeley: its values.
    Returns dict(points, summary, lines, values)."""
    from .mean_lines import mean_threshold_analysis
    pts, lines, values = [], [], []
    for a in axes:
        o = mean_threshold_analysis(our_sessions, axes=[a], subjects=our_subjects)
        b = mean_threshold_analysis(berk_sessions, axes=[a], subjects=berk_subjects)
        if not len(b["lines"]):
            continue
        pts.append(percentile_points(o["thresholds"], b["lines"]))
        l, v = compare_lines(o, b, a, n_boot, seed)
        lines.append(l)
        values.append(v)
    cat = lambda x, cols: pd.concat(x, ignore_index=True) if x else pd.DataFrame(columns=cols)
    points = cat(pts, POINT_COLUMNS)
    return dict(points=points, summary=percentile_summary(points), lines=cat(lines, LINE_COLUMNS),
                values=cat(values, VALUE_COLUMNS))
