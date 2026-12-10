"""Mean threshold line of several subjects on one axis.

Each subject x axis has a least-squares straight line through its session thresholds (`line_combination.subject_lines`):

    G50_s(tau) = a_s + b_s * tau = R_s * (1 + tau / c_s)

The mean line is the ARITHMETIC mean of the subjects' lines, i.e. the mean of their intercepts and of their slopes
(equivalently, at every rise time, the arithmetic mean of the subjects' line values):

    G50_mean(tau) = a_mean + b_mean * tau,   a_mean = mean_s(a_s),   b_mean = mean_s(b_s)
    R_mean = a_mean,   c_mean = a_mean / b_mean

It is NOT the mean of R_s and of c_s (the chronaxie of the mean line is a_mean / b_mean). A subject needs a line (at least
two rise times with a threshold) to enter the mean; subjects with thresholds on the axis but no line are listed in
`subjects_without_line`. The mean is drawn with a solid line where EVERY line used was measured (overlap of their rise
times), dashed elsewhere (display only).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .axes import axis_sort_key, components, subject_sort_key
from .line_combination import subject_lines
from .thresholds import session_thresholds

MEAN_EQUATIONS = [
    ("Line of one subject on one axis", "G50_s(tau) = a_s + b_s*tau = R_s*(1 + tau/c_s)   (least squares through its thresholds)"),
    ("Mean line of the subjects", "G50_mean(tau) = a_mean + b_mean*tau,   a_mean = mean(a_s),   b_mean = mean(b_s)"),
    ("Rheobase and chronaxie of the mean line", "R_mean = a_mean,   c_mean = a_mean / b_mean"),
]

MEAN_COLUMNS = ["axis", "n_subjects", "subjects", "subjects_without_line", "intercept_mTm", "slope_mTm_per_us",
                "rheobase_mTm", "chronaxie_us", "tau_min_us", "tau_max_us", "status"]


def complete_axes(sessions: pd.DataFrame) -> list:
    """Axes on which EVERY subject has a session at EVERY rise time of the data set (whatever its status)."""
    if not len(sessions):
        return []
    taus, subs = set(sessions["tau_us"].unique()), set(sessions["subject"].unique())
    out = []
    for a, g in sessions.groupby("axis"):
        per = g.groupby("subject")["tau_us"].apply(set)
        if set(per.index) == subs and all(v >= taus for v in per):
            out.append(a)
    return sorted(out, key=lambda a: (len(components(a)), axis_sort_key(a)))     # X, Y, Z, X+Y, ..., X+Y+Z


def threshold_tables(sessions: pd.DataFrame, statuses=("ok", "separated"), separated_value="midpoint") -> tuple:
    """(thresholds used, censored sessions). Censored = no_stimulation (threshold above the highest gradient tested,
    `g_max`) or all_stimulation (below the lowest, `g_min`): shown, never fitted."""
    thr = session_thresholds(sessions, statuses, separated_value) if len(sessions) else sessions
    cen = sessions[sessions["status"].isin(["no_stimulation", "all_stimulation"])] if len(sessions) else sessions
    return thr, cen


def mean_lines(lines: pd.DataFrame, axes=None, subjects=None) -> pd.DataFrame:
    """One mean line per axis from the subjects' lines (`subject_lines` output). `subjects` = the subjects to average
    (default: every subject of `lines`); `axes` default: every axis of `lines`.
    status: ok | partial (some subject of the axis has thresholds but no line) | too_few_lines (< 2 lines: no mean)."""
    rows = []
    if subjects is not None:
        lines = lines[lines["subject"].isin(list(subjects))]
    axes = sorted(lines["axis"].unique(), key=axis_sort_key) if axes is None else list(axes)
    for a in axes:
        la = lines[lines["axis"] == a]
        use = la[np.isfinite(la["intercept_mTm"].astype(float)) & np.isfinite(la["slope_mTm_per_us"].astype(float))]
        without = sorted(set(la["subject"]) - set(use["subject"]), key=subject_sort_key)
        row = dict(axis=a, n_subjects=int(len(use)), subjects=" ".join(sorted(use["subject"], key=subject_sort_key)),
                   subjects_without_line=" ".join(without), intercept_mTm=np.nan, slope_mTm_per_us=np.nan,
                   rheobase_mTm=np.nan, chronaxie_us=np.nan, tau_min_us=np.nan, tau_max_us=np.nan,
                   status="too_few_lines")
        if len(use) >= 2:
            ia, sb = float(use["intercept_mTm"].mean()), float(use["slope_mTm_per_us"].mean())
            lo, hi = float(use["tau_min_us"].max()), float(use["tau_max_us"].min())     # overlap of the measured ranges
            if hi < lo:
                lo = hi = np.nan
            row.update(intercept_mTm=ia, slope_mTm_per_us=sb, rheobase_mTm=ia,
                       chronaxie_us=ia / sb if (ia > 0 and sb > 0) else np.nan,
                       tau_min_us=lo, tau_max_us=hi, status="partial" if without else "ok")
        rows.append(row)
    return pd.DataFrame(rows, columns=MEAN_COLUMNS)


def mean_line_values(row, tau_us) -> np.ndarray:
    """a_mean + b_mean * tau (NaN when the axis has no mean line)."""
    return float(row["intercept_mTm"]) + float(row["slope_mTm_per_us"]) * np.asarray(tau_us, float)


def mean_threshold_analysis(sessions: pd.DataFrame, axes=None, subjects=None, statuses=("ok", "separated"),
                            separated_value="midpoint") -> dict:
    """thresholds, censored sessions, subject lines and mean lines of `subjects` on `axes` (defaults: all)."""
    s = sessions
    if subjects is not None and len(s):
        s = s[s["subject"].isin(list(subjects))]
    if axes is not None and len(s):
        s = s[s["axis"].isin(list(axes))]
    thr, cen = threshold_tables(s, statuses, separated_value)
    ax = sorted(s["axis"].unique(), key=axis_sort_key) if axes is None else list(axes)
    lines = subject_lines(thr, ax)
    return dict(thresholds=thr, censored=cen, lines=lines, mean=mean_lines(lines, ax))
