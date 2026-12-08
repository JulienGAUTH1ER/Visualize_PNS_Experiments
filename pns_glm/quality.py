"""Data-quality report: parsing issues + dataset-level checks (demographics, sessions, covariates)."""
from __future__ import annotations

import pandas as pd

from .axes import axis_sort_key, subject_sort_key
from .config import Config
from .parsing import ISSUE_COLS, ParseResult, _issue

LEVEL_ORDER = {"ERROR": 0, "WARNING": 1, "INFO": 2}


def dataset_checks(res: ParseResult, cfg: Config) -> list[dict]:
    """Checks that need the whole dataset (all sessions, all subjects, demographics)."""
    out: list[dict] = []
    sess, pulses, demo = res.sessions, res.pulses, res.demographics
    if sess.empty:
        return out

    # --- multiple sessions for the same subject x axis x tau
    for (subj, axis, tau), g in sess.groupby(["subject", "axis", "tau_us"]):
        if len(g) > 1:
            detail = "; ".join(f"{r.file} ({r.session_date:%Y-%m-%d %H:%M}, {r.n_pulses} pulses"
                               f"{'' if r.kept else ', DROPPED by pooling'})"
                               for r in g.sort_values("session_date").itertuples())
            out.append(_issue("WARNING", "MULTIPLE_SESSIONS",
                              f"{len(g)} sessions for the same subject/axis/tau (pooling={cfg.pooling}): {detail}",
                              subject=subj, axis=axis, tau_us=tau))

    # --- subject x axis with no stimulation at any rise time
    kept = sess[sess["kept"]]
    for (subj, axis), g in kept.groupby(["subject", "axis"]):
        if g["n_stim"].sum() == 0 and g["n_pulses"].sum() > 0:
            out.append(_issue("WARNING", "NO_STIMULATION_ANY_TAU",
                              f"No stimulation at any rise time ({int(g['n_pulses'].sum())} pulses, all 'No'): "
                              "complete separation for this subject; the model must handle it explicitly.",
                              subject=subj, axis=axis))

    # --- demographics vs data
    data_subjects = set(sess["subject"])
    for subj in sorted(data_subjects, key=subject_sort_key):
        if subj not in demo.index:
            out.append(_issue("ERROR", "SUBJECT_NOT_IN_INFO",
                              "Subject has data but no row in the demographics file: covariate models "
                              "cannot use this subject.", subject=subj))
            continue
        row = demo.loc[subj]
        for field in ("sex", "age_years", "height_cm", "weight_kg"):
            if pd.isna(row[field]):
                out.append(_issue("WARNING", "MISSING_DEMOGRAPHIC",
                                  f"'{field}' is missing.", subject=subj))
        if pd.isna(row["bmi"]) and not pd.isna(row["weight_kg"]) and pd.isna(row["height_cm"]):
            out.append(_issue("WARNING", "BMI_NOT_COMPUTABLE", "Height missing: BMI cannot be computed.",
                              subject=subj))
    for subj in sorted(demo.index, key=subject_sort_key):          # plausibility: every listed subject
        for field, rng in cfg.plausible.items():
            v = demo.at[subj, field] if field in demo.columns else None
            if v is not None and not pd.isna(v) and not (rng[0] <= v <= rng[1]):
                out.append(_issue("WARNING", "IMPLAUSIBLE_VALUE",
                                  f"{field} = {v:g} is outside the plausible range {rng}.", subject=subj))
    for subj in sorted(set(demo.index) - data_subjects, key=subject_sort_key):
        out.append(_issue("INFO", "INFO_WITHOUT_DATA",
                          "Subject is in the demographics file but has no PNS data.", subject=subj))

    # --- per-axis: sample size and constant covariates (these would break a naive fit)
    if not pulses.empty:
        for axis, g in pulses.groupby("axis"):
            subj = g.drop_duplicates("subject")
            n = len(subj)
            if n < cfg.min_subjects_per_axis:
                out.append(_issue("WARNING", "FEW_SUBJECTS",
                                  f"Only {n} subject(s) on this axis (< {cfg.min_subjects_per_axis}): "
                                  "population-level estimates and covariate effects will be unreliable.",
                                  axis=axis))
            comp = subj[subj["demographics_complete"]]
            for cov in ("sex", "age_years", "bmi"):
                if len(comp) and comp[cov].nunique(dropna=True) < 2:
                    out.append(_issue("WARNING", "CONSTANT_COVARIATE",
                                      f"Covariate '{cov}' takes a single value among the {len(comp)} subject(s) "
                                      "with complete demographics: it cannot be estimated and will be "
                                      "dropped/flagged by the model (no division by a zero SD).", axis=axis))
            if len(comp) < n:
                out.append(_issue("INFO", "SUBJECTS_WITHOUT_COVARIATES",
                                  f"{n - len(comp)} of {n} subject(s) lack complete demographics "
                                  "(excluded from covariate models only).", axis=axis))
    return out


def full_issues(res: ParseResult, cfg: Config) -> pd.DataFrame:
    extra = pd.DataFrame(dataset_checks(res, cfg), columns=ISSUE_COLS)
    df = pd.concat([res.issues, extra], ignore_index=True)
    df["_o"] = df["level"].map(LEVEL_ORDER)
    df = df.sort_values(["_o", "code", "subject", "axis"], kind="stable").drop(columns="_o")
    return df.reset_index(drop=True)


def summary_table(res: ParseResult) -> pd.DataFrame:
    """Per axis x tau: subjects, sessions, pulses, stimulated pulses, gradient range."""
    p = res.pulses
    if p.empty:
        return pd.DataFrame()
    g = p.groupby(["axis", "tau_us"])
    t = g.agg(n_subjects=("subject", "nunique"), n_sessions=("file", "nunique"), n_pulses=("stimulated", "size"),
              n_stim=("stimulated", "sum"), g_min=("gradient_mTm", "min"), g_max=("gradient_mTm", "max")).reset_index()
    t["stim_rate"] = (t["n_stim"] / t["n_pulses"]).round(3)
    t["_k"] = t["axis"].map(axis_sort_key)
    return t.sort_values(["_k", "tau_us"]).drop(columns="_k").reset_index(drop=True)


def _md_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_(empty)_\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for r in df.itertuples(index=False):
        lines.append("| " + " | ".join("" if pd.isna(v) else (f"{v:g}" if isinstance(v, float) else str(v))
                                       for v in r) + " |")
    return "\n".join(lines) + "\n"


def to_markdown(res: ParseResult, issues: pd.DataFrame, cfg: Config, max_examples: int = 5) -> str:
    s = res.sessions
    lines = ["# PNS data-quality report", ""]
    lines += [f"- Data folder: `{cfg.impulse_dir}`",
              f"- Pooling rule: `{cfg.pooling}`",
              f"- Session files read: {len(s)} ({len(res.skipped_files)} skipped)",
              f"- Subjects with data: {s['subject'].nunique() if not s.empty else 0}",
              f"- Pulses in the model table: {len(res.pulses)}", ""]
    counts = issues.groupby("level").size().reindex(["ERROR", "WARNING", "INFO"], fill_value=0)
    lines += ["## Issue counts", "", _md_table(counts.rename("count").reset_index()), "## Data summary (axis x rise time)", ""]
    lines += [_md_table(summary_table(res)), "## Issues", ""]
    for (level, code), g in issues.groupby(["level", "code"], sort=False):
        lines.append(f"### {level} - {code} ({len(g)})")
        for r in g.head(max_examples).itertuples():
            where = ", ".join(x for x in (r.subject, r.axis, f"tau={r.tau_us:g}" if pd.notna(r.tau_us) else "",
                                          r.file) if x)
            lines.append(f"- [{where}] {r.message}")
        if len(g) > max_examples:
            lines.append(f"- ... and {len(g) - max_examples} more (see quality_report.csv)")
        lines.append("")
    return "\n".join(lines)
