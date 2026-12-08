"""Subject demographics (subjects_info.xlsx) and BMI."""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

COLUMN_MAP = {
    "Subject": "subject",
    "Sex": "sex",
    "Age (years)": "age_years",
    "Height (cm)": "height_cm",
    "Weight (kg)": "weight_kg",
}
DEMO_FIELDS = ["sex", "age_years", "height_cm", "weight_kg"]


def normalize_sex(v) -> str:
    """Return 'F', 'M' or '' (unknown). Accepts F/M, female/male, femme/homme, W/H."""
    s = str(v).strip().lower()
    if s in ("f", "femme", "female", "w", "woman"):
        return "F"
    if s in ("m", "h", "homme", "male", "man"):
        return "M"
    return ""


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1")


def load_demographics(path: Path | str) -> tuple[pd.DataFrame, list[dict]]:
    """Read subjects_info (.xlsx or .csv). Returns (table indexed by subject, issues).

    Columns: sex ('F'/'M'/NaN), age_years, height_cm, weight_kg, bmi (all float).
    BMI = weight_kg / (height_cm / 100) ** 2, NaN when height or weight is missing.
    """
    path = Path(path)
    issues: list[dict] = []
    if not path.is_file():
        issues.append(dict(level="ERROR", code="INFO_FILE_MISSING", subject="", axis="", tau_us=None,
                           file=path.name, message=f"Demographics file not found: {path}"))
        empty = pd.DataFrame(columns=DEMO_FIELDS + ["bmi"]).rename_axis("subject")
        return empty, issues

    if path.suffix.lower() in (".xlsx", ".xlsm", ".xls"):
        df = pd.read_excel(path, sheet_name=0, dtype={"Subject": str})
    else:
        df = pd.read_csv(io.StringIO(_read_text(path)), sep=None, engine="python", dtype=str)
    df.columns = [str(c).strip() for c in df.columns]
    if df.empty:
        issues.append(dict(level="WARNING", code="INFO_FILE_EMPTY", subject="", axis="", tau_us=None,
                           file=path.name, message="Demographics file contains no subject."))
        return pd.DataFrame(columns=DEMO_FIELDS + ["bmi"]).rename_axis("subject"), issues
    if "Subject" not in df.columns:
        raise ValueError(f"{path.name}: column 'Subject' is missing")
    df = df.rename(columns=COLUMN_MAP)
    for col in DEMO_FIELDS:
        if col not in df.columns:
            df[col] = pd.NA
    df = df.dropna(subset=["subject"]).copy()
    df["subject"] = df["subject"].astype(str).str.strip()
    df = df[df["subject"] != ""]

    for col in ("age_years", "height_cm", "weight_kg"):      # accept decimal commas
        df[col] = pd.to_numeric(df[col].astype(str).str.replace(",", ".").str.strip(),
                                errors="coerce")
    df["sex"] = df["sex"].map(normalize_sex).replace("", pd.NA)

    dup = df["subject"][df["subject"].duplicated(keep=False)].unique()
    for s in dup:
        issues.append(dict(level="WARNING", code="DUPLICATE_SUBJECT_IN_INFO", subject=s, axis="",
                           tau_us=None, file=path.name,
                           message="Subject appears several times in the demographics file; last row kept."))
    df = df.drop_duplicates("subject", keep="last").set_index("subject")
    df["bmi"] = df["weight_kg"] / (df["height_cm"] / 100.0) ** 2
    return df[DEMO_FIELDS + ["bmi"]], issues
