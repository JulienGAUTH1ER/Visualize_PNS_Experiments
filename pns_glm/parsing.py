"""Parser for PNS experiment summary files.

Only .txt files located directly inside a folder named `pns_data` are read; the subject ID is
the name of the folder that contains `pns_data` (the "Subject:" field inside the file is
unreliable). One file = one session = one subject x axis x rise time. The parser produces one
tidy row per pulse (the observations of the logistic model).
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .axes import axis_name, subject_sort_key
from .config import Config
from .demographics import load_demographics

NUM = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"
ISSUE_COLS = ["level", "code", "subject", "axis", "tau_us", "file", "message"]


# --------------------------------------------------------------------------- low-level helpers
def read_text(path: Path) -> str:
    """Decode a text file: UTF-8 first, then cp1252, then latin-1 (never fails)."""
    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1")


def _find(pattern: str, text: str, cast=str, default=None):
    m = re.search(pattern, text, flags=re.MULTILINE)
    if not m:
        return default
    try:
        return cast(m.group(1).strip())
    except ValueError:
        return default


def _num(token: str):
    """Float from a token; None for 'n/a' or anything unparsable."""
    try:
        v = float(token)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _issue(level, code, message, **ctx):
    d = dict(level=level, code=code, subject="", axis="", tau_us=None, file="", message=message)
    d.update(ctx)
    return d


# --------------------------------------------------------------------------- one file
@dataclass
class Session:
    meta: dict
    pulses: list = field(default_factory=list)
    issues: list = field(default_factory=list)


def file_variant(name: str, variants=()) -> str | None:
    """First tag of `variants` found in the file name, delimited by '_', '-', a space, '.' or the ends (case
    ignored). Inside the tag, '_', '-', a space or nothing are the same separator: 'shift_20mm', 'shift 20mm',
    'shift-20mm' and 'shift20mm' all match the tag 'shift_20mm'."""
    for t in variants or ():
        parts = [re.escape(p) for p in re.split(r"[_\s\-]+", t) if p]
        body = r"[_\s\-]*".join(parts)
        if re.search(rf"(^|[_\s\-]){body}([_\s\-.]|$)", name, re.IGNORECASE):
            return t
    return None


def parse_session_file(path: Path, data_dir_name: str = "pns_data", axis_variants=()) -> Session | None:
    """Parse one summary file. Returns None if it is not a PNS summary at all. A file whose name holds one of
    `axis_variants` (see `file_variant`) belongs to the separate axis '<axis> <tag>', e.g. 'X shift_20mm'."""
    path = Path(path)
    text = read_text(path)
    if "PNS Experiment Summary" not in text:
        return None

    issues: list[dict] = []

    # ---- header
    vec_txt = _find(r"Gradient axis:\s*\[([^\]]*)\]", text)
    vec = None
    if vec_txt:
        try:
            vec = [float(v) for v in vec_txt.split(",")]
            if len(vec) != 3:
                vec = None
        except ValueError:
            vec = None
    axis = axis_name(vec) if vec else None
    tag = file_variant(path.name, axis_variants)
    if axis is not None and tag is not None:
        axis = f"{axis} {tag}"
    tau_header = _find(rf"^Tau \(rise time\):\s*({NUM})", text, float)

    subj_field = _find(r"^Subject:\s*(.+)$", text)
    in_data_dir = path.parent.name.lower() == data_dir_name.lower()
    subject = path.parent.parent.name if in_data_dir else subj_field

    meta = dict(
        subject=subject, subject_field=subj_field, subject_from_folder=in_data_dir,
        axis=axis, gx=vec[0] if vec else np.nan, gy=vec[1] if vec else np.nan,
        gz=vec[2] if vec else np.nan,
        tau_us=tau_header,
        session_date=pd.to_datetime(_find(r"^Date:\s*(.+)$", text), errors="coerce"),
        pulses_declared=_find(r"Pulses completed:\s*(\d+)", text, int),
        max_pulses=_find(r"Max pulses:\s*(\d+)", text, int),
        final_threshold=_find(rf"Final estimated threshold:\s*({NUM})", text, float),
        final_threshold_sd=_find(rf"Threshold estimate SD \(bootstrap\):\s*({NUM})", text, float),
        final_slope=_find(rf"Final estimated slope:\s*({NUM})", text, float),
        converged=_find(r"Convergence reached:\s*(\w+)", text),
        file=path.name,
    )
    ctx = dict(subject=subject or "", axis=axis or "", tau_us=tau_header, file=path.name)

    # ---- pulse table
    pulses, n_invalid, seen = [], 0, set()
    start = text.find("Pulse-by-pulse detail")
    body = text[start:].splitlines()[1:] if start >= 0 else []
    for line in body:
        tok = line.split()
        if not tok or not tok[0].isdigit():
            continue                                   # column header or blank line
        if len(tok) < 4:
            n_invalid += 1
            issues.append(_issue("WARNING", "MALFORMED_PULSE_LINE",
                                 f"Pulse line skipped (fewer than 4 columns): {line.strip()!r}", **ctx))
            continue
        num = int(tok[0])
        grad, tau = _num(tok[1]), _num(tok[2])
        stim = {"yes": 1, "no": 0}.get(tok[3].lower())
        if num in seen:
            issues.append(_issue("WARNING", "DUPLICATE_PULSE_NUMBER",
                                 f"Pulse number {num} appears more than once in the file.", **ctx))
        seen.add(num)
        if grad is None or tau is None or stim is None:
            n_invalid += 1
            issues.append(_issue("WARNING", "INVALID_PULSE_VALUE",
                                 f"Pulse #{num} dropped (gradient={tok[1]}, tau={tok[2]}, "
                                 f"stimulation={tok[3]}): n/a or unreadable observation.", **ctx))
            continue
        if tau_header is not None and abs(tau - tau_header) > 1e-6:
            issues.append(_issue("WARNING", "TAU_MISMATCH",
                                 f"Pulse #{num}: tau {tau:g} differs from header tau {tau_header:g}; "
                                 "pulse value used.", **ctx))
        pulses.append(dict(pulse=num, gradient_mTm=grad, tau_us=tau, stimulated=stim,
                           est_threshold=_num(tok[4]) if len(tok) > 4 else None,
                           est_threshold_sd=_num(tok[5]) if len(tok) > 5 else None))

    sig = repr((meta["session_date"], axis, tau_header,
                [(p["pulse"], p["gradient_mTm"], p["tau_us"], p["stimulated"]) for p in pulses]))
    meta["signature"] = hashlib.md5(sig.encode("utf-8")).hexdigest()
    n_yes = sum(p["stimulated"] for p in pulses)
    meta.update(n_pulses=len(pulses), n_stim=n_yes, n_nostim=len(pulses) - n_yes,
                n_invalid=n_invalid)

    # ---- file-level checks
    if axis is None:
        issues.append(_issue("ERROR", "MISSING_AXIS", "Gradient axis not readable: file skipped.", **ctx))
    if tau_header is None:
        issues.append(_issue("ERROR", "MISSING_TAU", "Tau (rise time) not readable: file skipped.", **ctx))
    if subject is None:
        issues.append(_issue("ERROR", "MISSING_SUBJECT", "No subject ID found: file skipped.", **ctx))
    if not pulses and axis and tau_header is not None:
        issues.append(_issue("WARNING", "NO_VALID_PULSES", "Session contains no valid pulse.", **ctx))
    if meta["pulses_declared"] is not None and meta["pulses_declared"] != len(pulses) + n_invalid:
        issues.append(_issue("WARNING", "PULSE_COUNT_MISMATCH",
                             f"Header says {meta['pulses_declared']} pulses, table has "
                             f"{len(pulses) + n_invalid}.", **ctx))
    if not in_data_dir:
        issues.append(_issue("WARNING", "SUBJECT_FROM_FIELD",
                             f"File is not inside a '{data_dir_name}' folder: subject taken from the "
                             f"'Subject:' field ({subj_field!r}), which is unreliable.", **ctx))
    elif subj_field and subj_field != subject:
        issues.append(_issue("INFO", "SUBJECT_FIELD_DIFFERS",
                             f"'Subject:' field is {subj_field!r}; folder name {subject!r} used.", **ctx))
    if pulses and n_yes == 0:
        issues.append(_issue("INFO", "NO_STIMULATION",
                             f"All {len(pulses)} pulses are 'No' (informative, but no subject-level "
                             "threshold can be estimated from this session alone).", **ctx))
    if pulses and n_yes == len(pulses):
        issues.append(_issue("INFO", "ALL_STIMULATION",
                             f"All {len(pulses)} pulses are 'Yes'.", **ctx))

    return Session(meta=meta, pulses=pulses, issues=issues)


# --------------------------------------------------------------------------- whole dataset
@dataclass
class ParseResult:
    pulses: pd.DataFrame       # tidy: one row per pulse, demographics merged
    sessions: pd.DataFrame     # one row per file, with `kept` flag (pooling)
    issues: pd.DataFrame       # data-quality issues found while parsing
    demographics: pd.DataFrame
    skipped_files: list


def discover_files(impulse_dir: Path, data_dir_name: str = "pns_data") -> list[Path]:
    """All *.txt files placed DIRECTLY inside a folder named `pns_data` (raw copies ignored)."""
    impulse_dir = Path(impulse_dir)
    if impulse_dir.name.lower() == data_dir_name.lower():
        return sorted(impulse_dir.glob("*.txt"))
    return sorted(f for f in impulse_dir.rglob("*.txt") if f.parent.name.lower() == data_dir_name.lower())


def apply_pooling(sessions: pd.DataFrame, pooling: str) -> pd.DataFrame:
    """Add boolean column `kept`. 'all' keeps every session, 'latest' the most recent one
    per (subject, axis, tau) - ties and missing dates fall back to the file name."""
    sessions = sessions.copy()
    if sessions.empty or pooling == "all":
        sessions["kept"] = True
        return sessions
    order = sessions.sort_values(["session_date", "file"], na_position="first")
    last = order.groupby(["subject", "axis", "tau_us"], sort=False).tail(1).index
    sessions["kept"] = sessions.index.isin(last)
    return sessions


def load_dataset(cfg: Config) -> ParseResult:
    """Read every session file, merge demographics, apply the pooling rule."""
    files = discover_files(cfg.impulse_dir, cfg.data_dir_name)
    demo, issues = load_demographics(cfg.subjects_info)
    if not Path(cfg.impulse_dir).is_dir():
        issues.append(_issue("ERROR", "DATA_DIR_MISSING", f"Folder not found: {cfg.impulse_dir}"))
    elif not files:
        issues.append(_issue("ERROR", "NO_DATA_FILES",
                             f"No .txt file found in any '{cfg.data_dir_name}' folder under {cfg.impulse_dir}"))

    sess_rows, pulse_rows, skipped = [], [], []
    for f in files:
        s = parse_session_file(f, cfg.data_dir_name, getattr(cfg, "axis_variants", ()))
        if s is None:
            skipped.append(f.name)
            issues.append(_issue("WARNING", "NOT_A_PNS_FILE", "Not a PNS summary file: skipped.", file=f.name))
            continue
        issues.extend(s.issues)
        m = s.meta
        if m["axis"] is None or m["tau_us"] is None or m["subject"] is None:
            skipped.append(f.name)
            continue
        sess_rows.append(m)
        for p in s.pulses:
            pulse_rows.append({"subject": m["subject"], "axis": m["axis"], "session_date": m["session_date"],
                               "file": m["file"], **p})

    sessions = pd.DataFrame(sess_rows)
    pulses = pd.DataFrame(pulse_rows)
    if sessions.empty:
        return ParseResult(pulses, sessions, _issues_df(issues), demo, skipped)

    if cfg.drop_exact_duplicates:
        sessions, pulses = _drop_duplicates(sessions, pulses, issues)
    sessions = apply_pooling(sessions, cfg.pooling)
    kept_files = set(zip(sessions.loc[sessions["kept"], "subject"], sessions.loc[sessions["kept"], "file"]))
    pulses = pulses[[(s, f) in kept_files for s, f in zip(pulses["subject"], pulses["file"])]].copy()

    pulses["tau_ms"] = pulses["tau_us"] / 1000.0
    pulses = pulses.merge(demo.reset_index(), on="subject", how="left")
    pulses["demographics_complete"] = pulses[["sex", "age_years", "bmi"]].notna().all(axis=1)
    pulses = pulses.sort_values(["axis", "subject", "tau_us", "session_date", "pulse"],
                                key=lambda s: s.map(subject_sort_key) if s.name == "subject" else s)
    cols = ["subject", "axis", "tau_us", "tau_ms", "pulse", "gradient_mTm", "stimulated",
            "session_date", "file", "sex", "age_years", "height_cm", "weight_kg", "bmi",
            "demographics_complete", "est_threshold", "est_threshold_sd"]
    pulses = pulses[cols].reset_index(drop=True)
    return ParseResult(pulses, sessions, _issues_df(issues), demo, skipped)


def _drop_duplicates(sessions: pd.DataFrame, pulses: pd.DataFrame, issues: list):
    """Remove files that are exact copies (same subject, signature) of an earlier file."""
    sessions = sessions.sort_values(["subject", "file"]).reset_index(drop=True)
    dup = sessions.duplicated(["subject", "signature"], keep="first")
    for r in sessions[dup].itertuples():
        first = sessions[(sessions["subject"] == r.subject) & (sessions["signature"] == r.signature)].iloc[0]["file"]
        issues.append(_issue("WARNING", "DUPLICATE_SESSION",
                             f"Exact copy of {first} (same date, axis, tau and pulses): ignored so that "
                             "pulses are not counted twice.", subject=r.subject, axis=r.axis,
                             tau_us=r.tau_us, file=r.file))
    drop = set(zip(sessions.loc[dup, "subject"], sessions.loc[dup, "file"]))
    if drop and not pulses.empty:
        pulses = pulses[[(a, b) not in drop for a, b in zip(pulses["subject"], pulses["file"])]]
    return sessions[~dup].reset_index(drop=True), pulses


def _issues_df(issues: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(issues, columns=ISSUE_COLS)
