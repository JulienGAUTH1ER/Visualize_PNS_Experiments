"""Line combination BETWEEN SUBJECTS: predict the threshold line of a combined axis (X+Y, ...) of a target subject from
the reference subject's line on that combined axis, using how the two subjects differ on the single axes X, Y, Z.

Each subject x axis has a straight threshold line, fitted on the subject's 0/1 pulses of every rise time when the
pulses are given (`pulse_lines`, profile intervals on R and c), otherwise the least-squares line through its session
thresholds, written in the Weiss / Lapicque form used everywhere in the project (`hardware.rheobase_chronaxie`):

    G50(tau) = a + b * tau = R * (1 + tau / c),   R = a  (rheobase, mT/m),   c = a / b  (chronaxie, us)

On each single axis the target differs from the reference by two ratios, r_R = R_target / R_reference and
r_c = c_target / c_reference. A rule combines the ratios of the two component axes into one r_R and one r_c for the
combined axis (the same rule for both), and the predicted line of the target is

    G50_pred(tau) = (r_R * R_ref) * (1 + tau / (r_c * c_ref))      (R_ref, c_ref: reference line on the combined axis).

The error is the log RMSE between the predicted line and the MEASURED thresholds of the target on the combined axis,
at its measured rise times inside the reference's measured rise times (never extrapolated), shown as
100 * (exp(rmse) - 1) %. The rule `no_change` (reference line unchanged) is the baseline every rule must beat.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .axes import components, straight_line
from .thresholds import metrics, reference_pairs, rule_summary, session_thresholds, unusable_sessions

SINGLE_AXES = ("X", "Y", "Z")
DEFAULT_OPTIONS = dict(statuses=("ok", "separated"), separated_value="midpoint", targets=("X+Y", "X+Z", "Y+Z"),
                       reference="each", rules_shown=("no_change", "geometric_mean", "rheobase_only"))

RULES = {                                   # rule id -> label shown to the user
    "no_change": "Reference line unchanged (target line = reference line)",
    "axis_1": "Ratios of the first component axis (e.g. X for X+Y)",
    "axis_2": "Ratios of the second component axis (e.g. Y for X+Y)",
    "geometric_mean": "Geometric mean of the ratios",
    "arithmetic_mean": "Arithmetic mean of the ratios",
    "smallest": "Smallest ratios",
    "largest": "Largest ratios",
    "rheobase_only": "Rheobase only (geometric mean, chronaxie kept)",
    "chronaxie_only": "Chronaxie only (geometric mean, rheobase kept)",
}

EQUATIONS = [                               # written in the GUI and the command output; tested against the code
    ("Line of one subject on one axis", "G50(tau) = a + b*tau = R*(1 + tau/c)   with  R = a (rheobase, mT/m),  "
                                        "c = a/b (chronaxie, us)"),
    ("Ratios on a single axis", "r_R = R_target / R_reference,   r_c = c_target / c_reference"),
    ("Rule (e.g. geometric mean, X+Y)", "r_R = sqrt(r_R,X * r_R,Y),   r_c = sqrt(r_c,X * r_c,Y)"),
    ("Predicted line of the target", "G50_pred(tau) = (r_R * R_ref) * (1 + tau / (r_c * c_ref))   "
                                     "(R_ref, c_ref: reference line on the combined axis)"),
    ("Prediction error", "100 * (exp(sqrt(mean[ln(G_pred / G_measured)^2])) - 1)  %"),
]


def line_combination_options(raw: dict | None) -> dict:
    """Options of the `line_combination:` section of config.yaml, with defaults (missing section -> defaults)."""
    sc = dict((raw or {}).get("line_combination", {}) or {})
    opt = dict(DEFAULT_OPTIONS)
    for k in ("statuses", "targets", "rules_shown"):
        if sc.get(k):
            opt[k] = tuple(sc[k])
    if sc.get("separated_value"):
        opt["separated_value"] = str(sc["separated_value"]).lower()
    if sc.get("reference") not in (None, ""):
        opt["reference"] = str(sc["reference"])
    bad = [r for r in opt["rules_shown"] if r not in RULES]
    if bad:
        raise ValueError(f"line_combination.rules_shown: unknown rule(s) {bad}; choose among {list(RULES)}")
    if opt["separated_value"] not in ("midpoint", "g50"):
        raise ValueError("line_combination.separated_value must be 'midpoint' or 'g50'")
    return opt


LINE_COLUMNS = ["subject", "axis", "n_rise_times", "rise_times_us", "tau_min_us", "tau_max_us", "intercept_mTm", "slope_mTm_per_us",
                "rheobase_mTm", "chronaxie_us", "status", "method", "n_pulses", "rheobase_lo", "rheobase_hi",
                "chronaxie_lo", "chronaxie_hi", "note"]


# ------------------------------------------------------------------ lines
def line_parameters(tau_us, g_mTm) -> dict:
    """Straight line through one subject's thresholds on one axis, as (a, b) and (rheobase R, chronaxie c).
    status: ok | too_few_rise_times (< 2 distinct) | not_physiological (R <= 0 or slope <= 0: c undefined)."""
    tau = np.asarray(tau_us, float)
    g = np.asarray(g_mTm, float)
    ok = np.isfinite(tau) & np.isfinite(g)
    tau, g = tau[ok], g[ok]
    u = np.unique(tau)
    out = dict(n_rise_times=int(len(u)), rise_times_us=" ".join(f"{v:g}" for v in u),
               tau_min_us=float(u.min()) if len(u) else np.nan, tau_max_us=float(u.max()) if len(u) else np.nan,
               intercept_mTm=np.nan, slope_mTm_per_us=np.nan, rheobase_mTm=np.nan, chronaxie_us=np.nan,
               status="too_few_rise_times", method="thresholds_ols", n_pulses=np.nan, rheobase_lo=np.nan,
               rheobase_hi=np.nan, chronaxie_lo=np.nan, chronaxie_hi=np.nan, note="")
    fit = straight_line(tau, g)
    if fit is None:
        return out
    a, b = fit[0], fit[1]
    out.update(intercept_mTm=a, slope_mTm_per_us=b)
    if a <= 0 or b <= 0:
        out["status"] = "not_physiological"
        return out
    out.update(rheobase_mTm=a, chronaxie_us=a / b, status="ok")
    return out


def subject_lines(thr: pd.DataFrame, axes) -> pd.DataFrame:
    """One line per subject x axis (axes without any threshold are absent). Columns: LINE_COLUMNS."""
    rows = []
    d = thr[thr["axis"].isin(list(axes))] if len(thr) else thr
    for (s, a), g in (d.groupby(["subject", "axis"]) if len(d) else []):
        rows.append(dict(subject=s, axis=a, **line_parameters(g["tau_us"], g["G50"])))
    return pd.DataFrame(rows, columns=LINE_COLUMNS)


def line_value(rheobase, chronaxie, tau_us):
    """G50(tau) = R * (1 + tau / c)."""
    return rheobase * (1.0 + np.asarray(tau_us, float) / chronaxie)


def _line(lines: pd.DataFrame, subject, axis):
    r = lines[(lines["subject"] == subject) & (lines["axis"] == axis)]
    return None if r.empty else r.iloc[0]


# ------------------------------------------------------------------ ratios between subjects
def line_ratios(lines: pd.DataFrame, pairs, axes=SINGLE_AXES) -> pd.DataFrame:
    """r_R = R_target / R_reference and r_c = c_target / c_reference, per (reference, target) pair and axis.
    status: ok | no_line_reference | no_line_target (missing, too few rise times or not physiological)."""
    rows = []
    for ref, tgt in pairs:
        for a in axes:
            lr, lt = _line(lines, ref, a), _line(lines, tgt, a)
            status = ("no_line_reference" if lr is None or lr["status"] != "ok"
                      else "no_line_target" if lt is None or lt["status"] != "ok" else "ok")
            rR = rc = np.nan
            if status == "ok":
                rR = lt["rheobase_mTm"] / lr["rheobase_mTm"]
                rc = lt["chronaxie_us"] / lr["chronaxie_us"]
            rows.append(dict(reference=ref, target=tgt, axis=a, ratio_rheobase=rR, ratio_chronaxie=rc, status=status))
    return pd.DataFrame(rows, columns=["reference", "target", "axis", "ratio_rheobase", "ratio_chronaxie", "status"])


# ------------------------------------------------------------------ rules
def combine(rule: str, r_rheobase, r_chronaxie) -> tuple:
    """(r_R, r_c) of the combined axis from the ratios of its two component axes (lists of 2, in axis order).
    The same rule is applied to the rheobase ratios and to the chronaxie ratios."""
    R, C = np.asarray(r_rheobase, float), np.asarray(r_chronaxie, float)
    gm = lambda v: float(np.exp(np.mean(np.log(v))))
    if rule == "no_change":
        return 1.0, 1.0
    if rule == "axis_1":
        return float(R[0]), float(C[0])
    if rule == "axis_2":
        return float(R[1]), float(C[1])
    if rule == "geometric_mean":
        return gm(R), gm(C)
    if rule == "arithmetic_mean":
        return float(np.mean(R)), float(np.mean(C))
    if rule == "smallest":
        return float(np.min(R)), float(np.min(C))
    if rule == "largest":
        return float(np.max(R)), float(np.max(C))
    if rule == "rheobase_only":
        return gm(R), 1.0
    if rule == "chronaxie_only":
        return 1.0, gm(C)
    raise ValueError(f"unknown rule {rule!r}; choose among {list(RULES)}")


def _axes_used(rule, comps) -> str:
    """Single axes whose ratios the rule uses ('' for no_change)."""
    if rule == "no_change":
        return ""
    if rule in ("axis_1", "axis_2"):
        return comps[0 if rule == "axis_1" else 1]
    return " & ".join(comps)


# ------------------------------------------------------------------ errors
ERROR_COLUMNS = ["reference", "target", "combined_axis", "rule", "rule_label", "axes_used", "ratio_rheobase",
                 "ratio_chronaxie", "predicted_rheobase_mTm", "predicted_chronaxie_us", "observed_rheobase_mTm",
                 "observed_chronaxie_us", "n_points", "prediction_error_pct", "log_rmse", "mean_abs_error_pct", "status"]
PRED_COLUMNS = ["reference", "target", "combined_axis", "rule", "tau_us", "measured_mTm", "predicted_mTm", "error_pct",
                "bracket_midpoint"]


def rule_errors(thr: pd.DataFrame, lines: pd.DataFrame, ratios: pd.DataFrame, pairs,
                targets=DEFAULT_OPTIONS["targets"]) -> tuple:
    """Error of every rule, per (reference, target) pair and combined axis, against the target's measured thresholds.
    status: ok | no_reference_line (reference line on the combined axis missing / not physiological) |
    missing_ratio (a component axis has no ratio) | no_matched_point (no measured target point inside the reference's
    measured rise times). Nothing measured on the target's combined axis is used to build the prediction."""
    rows, preds = [], []
    for ref, tgt in pairs:
        for t in targets:
            comps = components(t)
            lr, lt = _line(lines, ref, t), _line(lines, tgt, t)
            ref_ok = lr is not None and lr["status"] == "ok"
            obs_R = lt["rheobase_mTm"] if lt is not None else np.nan
            obs_c = lt["chronaxie_us"] if lt is not None else np.nan
            rr = ratios[(ratios["reference"] == ref) & (ratios["target"] == tgt) & (ratios["axis"].isin(comps))]
            rr = rr.set_index("axis").reindex(comps)
            ratio_ok = len(comps) == 2 and (rr["status"] == "ok").all()
            pts = thr[(thr["subject"] == tgt) & (thr["axis"] == t)].sort_values("tau_us").drop_duplicates("tau_us")
            if ref_ok:                                           # never extrapolate the reference line
                pts = pts[(pts["tau_us"] >= lr["tau_min_us"]) & (pts["tau_us"] <= lr["tau_max_us"])]
            for rule, label in RULES.items():
                base = dict(reference=ref, target=tgt, combined_axis=t, rule=rule, rule_label=label,
                            axes_used=_axes_used(rule, comps), observed_rheobase_mTm=obs_R, observed_chronaxie_us=obs_c,
                            ratio_rheobase=np.nan, ratio_chronaxie=np.nan, predicted_rheobase_mTm=np.nan,
                            predicted_chronaxie_us=np.nan, n_points=0, prediction_error_pct=np.nan, log_rmse=np.nan,
                            mean_abs_error_pct=np.nan)
                if not ref_ok:
                    rows.append(dict(base, status="no_reference_line"))
                    continue
                if rule != "no_change" and not ratio_ok:
                    rows.append(dict(base, status="missing_ratio"))
                    continue
                rR, rc = (1.0, 1.0) if rule == "no_change" else combine(
                    rule, rr["ratio_rheobase"].to_numpy(float), rr["ratio_chronaxie"].to_numpy(float))
                R, c = rR * lr["rheobase_mTm"], rc * lr["chronaxie_us"]
                base.update(ratio_rheobase=rR, ratio_chronaxie=rc, predicted_rheobase_mTm=R, predicted_chronaxie_us=c)
                if pts.empty:
                    rows.append(dict(base, status="no_matched_point"))
                    continue
                meas = pts["G50"].to_numpy(float)
                pred = line_value(R, c, pts["tau_us"].to_numpy(float))
                m = metrics(meas, pred)
                err = 100 * (pred / meas - 1)
                rows.append(dict(base, n_points=m["n_obs"], prediction_error_pct=m["rel_err_pct"], log_rmse=m["log_rmse"],
                                 mean_abs_error_pct=float(np.mean(np.abs(err))), status="ok"))
                for k in range(len(pts)):
                    preds.append(dict(reference=ref, target=tgt, combined_axis=t, rule=rule,
                                      tau_us=float(pts["tau_us"].iloc[k]), measured_mTm=float(meas[k]),
                                      predicted_mTm=float(pred[k]), error_pct=float(err[k]),
                                      bracket_midpoint=pts["threshold_source"].iloc[k] == "bracket_midpoint"))
    return pd.DataFrame(rows, columns=ERROR_COLUMNS), pd.DataFrame(preds, columns=PRED_COLUMNS)


# ------------------------------------------------------------------ entry point
def line_combination_analysis(sessions: pd.DataFrame, opt: dict | None = None, subjects=None, pulses=None,
                              lines=None) -> dict:
    """Whole method on the individual sessions (output of `subject_curves.fit_all_sessions`), WITHOUT bootstrap.
    Subject lines: `lines` (precomputed `pulse_lines.pulse_subject_lines`), else fitted on `pulses` (0/1 pulses,
    profile intervals on R and c), else least squares through the session thresholds. The prediction error is always
    measured against the session thresholds of the target.
    Returns dict(thresholds, pairs, lines, ratios, errors, predictions, summary, unusable, targets)."""
    opt = dict(DEFAULT_OPTIONS, **(opt or {}))
    targets = tuple(opt["targets"])
    axes = SINGLE_AXES + targets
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
    if lines is None and pulses is not None:
        from .pulse_lines import pulse_subject_lines
        lines = pulse_subject_lines(pulses, axes, subjects)
    if lines is None:
        lines = subject_lines(thr, axes)
    else:
        lines = lines[lines["axis"].isin(axes)]
        if subjects is not None:
            lines = lines[lines["subject"].isin(list(subjects))]
        lines = lines.reset_index(drop=True)
    ratios = line_ratios(lines, pairs)
    errors, preds = rule_errors(thr, lines, ratios, pairs, targets)
    return dict(thresholds=thr, pairs=pairs, lines=lines, ratios=ratios, errors=errors, predictions=preds,
                summary=rule_summary(errors), unusable=unusable, targets=targets)


# ------------------------------------------------------------------ readable tables
def _ci(lo, hi, digits) -> str:
    f = lambda v: f"{v:.{digits}f}" if np.isfinite(v) else "open"
    return f" [{f(lo)}, {f(hi)}]" if np.isfinite(lo) or np.isfinite(hi) else ""


def line_cell(r) -> str:
    """'R 29.8 [27.0, 32.6], c 118 [103, 134] (4)': rheobase (mT/m), chronaxie (us), 95 % interval when known
    ('open' = not bounded by the data on that side), number of rise times."""
    get = lambda k: float(r[k]) if k in r and r[k] is not None and r[k] == r[k] else np.nan
    return (f"R {r['rheobase_mTm']:.1f}{_ci(get('rheobase_lo'), get('rheobase_hi'), 1)}, "
            f"c {r['chronaxie_us']:.0f}{_ci(get('chronaxie_lo'), get('chronaxie_hi'), 0)} ({r['n_rise_times']})")


def _pair_label(ref, tgt) -> str:
    return f"{ref} -> {tgt}"


def readable_tables(result: dict) -> dict:
    """Short tables for the screen (the CSV files keep every column).
    lines: one row per subject, one column per axis: 'R mT/m, c us (n rise times)' or the status.
    ratios: one row per pair, one column per single axis: 'r_R / r_c'.
    errors[<combined axis>]: one row per rule, one column per pair with the prediction error (%), plus the mean; a first
    row gives the ratios observed directly on the combined axis (information only)."""
    out = {"lines": pd.DataFrame(), "ratios": pd.DataFrame(), "errors": {}}
    ln, ra, e = result["lines"], result["ratios"], result["errors"]
    axes = [a for a in SINGLE_AXES + tuple(result.get("targets", ())) if len(ln) and a in set(ln["axis"])]
    if len(ln):
        cell = [line_cell(r) if r["status"] == "ok" else r["status"].replace("_", " ") for _, r in ln.iterrows()]
        t = ln.assign(cell=cell).pivot(index="subject", columns="axis", values="cell").reindex(columns=axes)
        out["lines"] = t.reset_index().rename(columns={"subject": "Subject"})
        out["lines"].columns.name = None
    pairs = [_pair_label(*p) for p in result["pairs"]]
    if len(ra):
        cell = [f"{r['ratio_rheobase']:.2f} / {r['ratio_chronaxie']:.2f}" if r["status"] == "ok"
                else r["status"].replace("_", " ") for _, r in ra.iterrows()]
        t = (ra.assign(pair=[_pair_label(a, b) for a, b in zip(ra["reference"], ra["target"])], cell=cell)
             .pivot(index="pair", columns="axis", values="cell").reindex(index=pairs, columns=list(SINGLE_AXES)))
        out["ratios"] = t.reset_index().rename(columns={"pair": "Reference -> target"})
        out["ratios"].columns.name = None
    sm = result["summary"]
    for t, d in e.groupby("combined_axis", sort=False) if len(e) else []:
        d = d.assign(pair=[_pair_label(a, b) for a, b in zip(d["reference"], d["target"])])
        val = [f"{r['prediction_error_pct']:.1f}" if r["status"] == "ok" else r["status"].replace("_", " ")
               for _, r in d.iterrows()]
        w = d.assign(val=val).pivot(index="rule", columns="pair", values="val")
        w = w.reindex(index=[r for r in RULES if r in w.index], columns=[p for p in pairs if p in w.columns])
        s = sm[sm["combined_axis"] == t].set_index("rule") if len(sm) else sm
        w["mean"] = [f"{s.loc[r, 'mean_error_pct']:.1f}" if r in s.index else "" for r in w.index]
        lab = [RULES[r].replace("e.g. X for X+Y", f"{components(t)[0]} for {t}").replace("e.g. Y for X+Y", f"{components(t)[1]} for {t}")
               for r in w.index]
        obs = {}
        for p, g in d.drop_duplicates("pair").set_index("pair").iterrows():
            ref_line = result["lines"][(result["lines"]["subject"] == g["reference"]) & (result["lines"]["axis"] == t)]
            ok = len(ref_line) and ref_line["status"].iloc[0] == "ok" and np.isfinite(g["observed_rheobase_mTm"])
            obs[p] = (f"{g['observed_rheobase_mTm'] / ref_line['rheobase_mTm'].iloc[0]:.2f} / "
                      f"{g['observed_chronaxie_us'] / ref_line['chronaxie_us'].iloc[0]:.2f}") if ok else ""
        top = pd.DataFrame([[f"Observed ratios r_R / r_c on {t} (information)"] + [obs.get(p, "") for p in w.columns[:-1]]
                            + [""]], columns=["Rule"] + list(w.columns))
        body = pd.DataFrame({"Rule": lab, **{c: w[c].to_numpy() for c in w.columns}})
        out["errors"][t] = pd.concat([top, body], ignore_index=True)
    return out
