"""PNS thresholds of external sites (Berkeley, Erlangen, ...; same measurement methods as ours): reading, checks,
session table.

Sites. `berkeley:` in config.yaml describes the Berkeley site AND gives the default settings of every site;
`external_sites:` adds other sites (e.g. Erlangen), each with the same keys (missing keys taken from `berkeley:`).
Each site has a folder `dir` and optionally `sources`: sub-folders of `dir`, each with an axis variant tag, e.g.
    sources: [{dir: Berkeley_data_Zshift_0cm}, {dir: Berkeley_data_Zshift_2cm, variant: shift_20mm}]
A source with a variant gives the variant axes "X shift_20mm", ... (same convention as our shifted sessions: the
tag follows the axis); without `sources`, `dir` itself is the only source (no variant).

Input: one CSV per axis in each source folder, `<prefix> <A> axis.csv` (A = X, Y, Z; `file_pattern`, or any .csv
whose name contains "<A> axis", e.g. "Berkeley_data Z axis Zshift 2cm.csv"), one row per subject:

    Subject, Sex, Age (years), Height (cm), Weight (kg), G<a>_Location, G<a>_<tau>, G<a>_<tau>, ...

* G<a>_<tau>: threshold (mT/m) at rise time <tau> (`tau_unit`, us by default), or `No_PNS` / `NoPNS` = no stimulation
  up to the highest gradient that can be played at that rise time (censored).
* The same subject number is the same person in all the files of a site (every axis and every source).

`berkeley_sessions` returns a table in the SAME format as our individual sessions (`subject_curves.fit_all_sessions`):
a value -> status `ok`, G50 = the value; No_PNS -> status `no_stimulation`, G50 = NaN, g_max = highest gradient
reachable at that rise time = min(max_slew * tau, max_gradient) (`hardware`). So the existing threshold-line code
(`thresholds.session_thresholds`, `line_combination.subject_lines`, `mean_lines`) is used unchanged
(least squares through the thresholds: Berkeley has no pulses, unlike our data, whose lines are fitted on the pulses).
Subjects are renamed `<subject_prefix><number>` (BK01, ER01, ...) so they never mix with ours nor between sites; the
column `site` gives the site name.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .hardware import max_gradient_for_tau

TAU_FACTOR = {"us": 1.0, "ms": 1000.0, "s": 1e6}
CENSORED_WORDS = {"nopns"}
MISSING_WORDS = {"", "nan", "n/a", "na"}
RAW_COLUMNS = ["site", "subject", "number", "axis", "file_axis", "variant", "tau_us", "raw", "kind", "G_mTm", "sex",
               "age_years", "height_cm", "weight_kg", "bmi", "location", "source_file"]
SESSION_COLUMNS = ["subject", "axis", "tau_us", "tau_ms", "status", "G50", "g_max", "sex", "age_years", "height_cm",
                   "weight_kg", "bmi", "location", "site"]
ISSUE_COLUMNS = ["level", "code", "site", "subject", "axis", "tau_us", "value", "message"]
DEFAULT_SITE = "Berkeley"
SITE_COLOURS = {"Berkeley": "#ea580c", "Erlangen": "#0d9488"}      # figures: one colour per external site
_MORE_COLOURS = ["#9333ea", "#ca8a04", "#be185d", "#0369a1"]


def site_colour(site: str | None) -> str:
    """Colour of an external site in the figures (Berkeley orange, Erlangen teal, others from a fixed list)."""
    site = site or DEFAULT_SITE
    if site in SITE_COLOURS:
        return SITE_COLOURS[site]
    return _MORE_COLOURS[sum(map(ord, site)) % len(_MORE_COLOURS)]
SITE_KEYS = ("dir", "sources", "file_pattern", "tau_unit", "axis_map", "subject_prefix", "max_gradient_mTm",
             "max_slew_Tm_s", "outlier_mad", "exclude", "compare_n_boot", "compare_seed")


def berkeley_options(raw: dict | None, project_dir: Path | None = None) -> dict:
    """`berkeley:` section of config.yaml (see the comments there): options of the Berkeley site."""
    return site_options(DEFAULT_SITE, dict((raw or {}).get("berkeley", {}) or {}), raw, project_dir)


def external_site_options(raw: dict | None, project_dir: Path | None = None) -> list:
    """Options of every external site: Berkeley (`berkeley:`) then each site of `external_sites:` (missing keys taken
    from `berkeley:`). A site of `external_sites:` named like Berkeley overrides it."""
    base = dict((raw or {}).get("berkeley", {}) or {})
    extra = dict((raw or {}).get("external_sites", {}) or {})
    sites = {DEFAULT_SITE: base}
    for name, conf in extra.items():
        conf = dict(conf or {})
        merged = {k: v for k, v in base.items() if k not in ("dir", "sources", "file_pattern", "subject_prefix",
                                                                "exclude")}
        if str(name) == DEFAULT_SITE:
            merged = dict(base)
        merged.update(conf)
        if "subject_prefix" not in merged:
            merged["subject_prefix"] = str(name)[:2].upper()
        sites[str(name)] = merged
    return [site_options(n, c, raw, project_dir) for n, c in sites.items()]


def site_options(name: str, s: dict, raw: dict | None = None, project_dir: Path | None = None) -> dict:
    """Options of one site from its config dict `s` (keys of `berkeley:`; defaults from `hardware:` and below)."""
    hw = dict((raw or {}).get("hardware", {}) or {})
    d = Path(s.get("dir") or f"external/{name.lower()}")
    if not d.is_absolute() and project_dir is not None:
        d = Path(project_dir) / d
    sources = []
    for src in s.get("sources") or []:
        src = {"dir": src} if isinstance(src, str) else dict(src)
        sd = Path(src.get("dir") or ".")
        sources.append((sd if sd.is_absolute() else d / sd, str(src.get("variant") or "").strip()))
    if not sources:
        sources = [(d, "")]
    unit = str(s.get("tau_unit", "us")).lower()
    if unit not in TAU_FACTOR:
        raise ValueError(f"berkeley.tau_unit must be one of {list(TAU_FACTOR)}, got {unit!r}")
    amap = {str(k).upper(): str(v).upper() for k, v in (s.get("axis_map") or {"X": "X", "Y": "Y", "Z": "Z"}).items()}
    ex = []
    for e in s.get("exclude") or []:
        ex.append(dict(subject=int(e["subject"]), axis=str(e["axis"]).upper(),
                       tau_us=float(e["tau_us"]) if e.get("tau_us") is not None else None))
    return dict(name=name, dir=d, sources=sources,
                file_pattern=str(s.get("file_pattern", f"{name} data {{axis}} axis.csv")), tau_unit=unit,
                axis_map=amap, subject_prefix=str(s.get("subject_prefix", "BK" if name == DEFAULT_SITE else name[:2].upper())),
                max_gradient_mTm=float(s.get("max_gradient_mTm", hw.get("max_gradient_mTm", 200.0))),
                max_slew_Tm_s=float(s.get("max_slew_Tm_s", hw.get("max_slew_Tm_s", 900.0))),
                outlier_mad=float(s.get("outlier_mad", 3.5)), exclude=ex,
                compare_n_boot=int(s.get("compare_n_boot", 2000)), compare_seed=int(s.get("compare_seed", 0)))


def _norm(v) -> str:
    return re.sub(r"[\s_]", "", str(v)).lower()


def find_axis_file(folder, file_axis: str, pattern: str | None = None):
    """CSV of axis `file_axis` (X, Y, Z) in `folder`: `pattern` formatted with the axis if that file exists, else the
    only .csv whose name contains "<axis> axis" (spaces or underscores, any case). None if there is none."""
    folder = Path(folder)
    if pattern:
        p = folder / pattern.format(axis=file_axis)
        if p.is_file():
            return p
    if not folder.is_dir():
        return None
    rx = re.compile(rf"(?:^|[\s_]){re.escape(file_axis)}[\s_]+axis(?:[\s_.]|$)", re.IGNORECASE)
    hits = sorted(f for f in folder.glob("*.csv") if rx.search(f.name))
    if len(hits) > 1:
        raise ValueError(f"several files for axis {file_axis} in {folder}: {', '.join(f.name for f in hits)}")
    return hits[0] if hits else None


def site_files(opt: dict) -> list:
    """[(path, file_axis, axis, variant)] of every file read for this site."""
    out = []
    for folder, variant in opt.get("sources") or [(opt["dir"], "")]:
        for file_axis, axis in opt["axis_map"].items():
            p = find_axis_file(folder, file_axis, opt.get("file_pattern"))
            if p is not None:
                out.append((p, file_axis, f"{axis} {variant}" if variant else axis, variant))
    return out


def read_berkeley(opt: dict) -> pd.DataFrame:
    """Every cell of the site's files -> one row (RAW_COLUMNS). kind: value | censored | missing | unreadable."""
    rows = []
    for p, file_axis, axis, variant in site_files(opt):
        d = pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        d.columns = [c.strip().lstrip("\ufeff") for c in d.columns]
        a = file_axis.lower()
        loc_col = next((c for c in d.columns if c.lower() == f"g{a}_location"), None)
        tau_cols = [(c, float(c.split("_", 1)[1])) for c in d.columns
                    if c.lower().startswith(f"g{a}_") and re.fullmatch(r"\d+(\.\d+)?", c.split("_", 1)[1])]
        for _, r in d.iterrows():
            if not str(r.get("Subject", "")).strip():
                continue
            num = int(float(r["Subject"]))
            h, w = pd.to_numeric(r.get("Height (cm)"), errors="coerce"), pd.to_numeric(r.get("Weight (kg)"), errors="coerce")
            info = dict(site=opt.get("name", DEFAULT_SITE), subject=f"{opt['subject_prefix']}{num:02d}", number=num,
                        axis=axis, file_axis=file_axis, variant=variant,
                        sex=str(r.get("Sex", "")).strip().upper() or None,
                        age_years=pd.to_numeric(r.get("Age (years)"), errors="coerce"), height_cm=h, weight_kg=w,
                        bmi=w / (h / 100.0) ** 2 if h and h > 0 else np.nan,
                        location=str(r[loc_col]).strip() if loc_col else "", source_file=p.name)
            for c, tau in tau_cols:
                v = str(r[c]).strip()
                n = _norm(v)
                g = pd.to_numeric(v, errors="coerce")
                kind = ("value" if np.isfinite(g) else "censored" if n in CENSORED_WORDS else
                        "missing" if n in MISSING_WORDS else "unreadable")
                rows.append(dict(info, tau_us=tau * TAU_FACTOR[opt["tau_unit"]], raw=v, kind=kind,
                                 G_mTm=float(g) if kind == "value" else np.nan))
    return pd.DataFrame(rows, columns=RAW_COLUMNS)


def quality_checks(raw: pd.DataFrame, outlier_mad: float = 3.5) -> pd.DataFrame:
    """Messages (ISSUE_COLUMNS), nothing removed:
    unreadable_value; subject_info_differs (sex/age/height/weight not the same in the files);
    not_increasing (a threshold lower than at a shorter rise time, same subject and axis);
    outlier (|log G - median log G| > outlier_mad * 1.4826 * MAD of log G, at the same axis x rise time)."""
    out = []
    for _, r in raw[raw["kind"] == "unreadable"].iterrows():
        out.append(dict(level="warning", code="unreadable_value", site=r["site"], subject=r["subject"], axis=r["axis"],
                        tau_us=r["tau_us"], value=r["raw"], message=f"not a number nor No_PNS in {r['source_file']}"))
    info = raw.drop_duplicates(["subject", "axis"])
    for (site, s), g in info.groupby(["site", "subject"]):
        for c in ("sex", "age_years", "height_cm", "weight_kg"):
            vals = set(g[c].dropna())
            if len(vals) > 1:
                out.append(dict(level="warning", code="subject_info_differs", site=site, subject=s, axis="", tau_us=np.nan,
                                value=" / ".join(map(str, sorted(vals, key=str))), message=f"{c} differs between the files"))
    v = raw[raw["kind"] == "value"]
    for (site, s, a), g in v.groupby(["site", "subject", "axis"]):
        g = g.sort_values("tau_us")
        prev = g["G_mTm"].cummax().shift()
        for _, r in g[g["G_mTm"] < prev].iterrows():
            out.append(dict(level="info", code="not_increasing", site=site, subject=s, axis=a, tau_us=r["tau_us"],
                            value=r["G_mTm"], message="threshold lower than at a shorter rise time"))
    for (site, a, t), g in v.groupby(["site", "axis", "tau_us"]):
        lg = np.log(g["G_mTm"].to_numpy(float))
        med = np.median(lg)
        mad = 1.4826 * np.median(np.abs(lg - med))
        if len(g) < 5 or mad <= 0:
            continue
        for (_, r), x in zip(g.iterrows(), lg):
            z = abs(x - med) / mad
            if z > outlier_mad:
                out.append(dict(level="warning", code="outlier", site=site, subject=r["subject"], axis=a, tau_us=t,
                                value=r["G_mTm"],
                                message=f"{z:.1f} robust SD from the median of this axis x rise time "
                                        f"(median {np.exp(med):.0f} mT/m, n = {len(g)})"))
    return pd.DataFrame(out, columns=ISSUE_COLUMNS)


def berkeley_sessions(raw: pd.DataFrame, opt: dict) -> pd.DataFrame:
    """Session table (SESSION_COLUMNS), same statuses as ours; excluded cells (opt['exclude']) and missing cells are
    left out."""
    d = raw[raw["kind"].isin(["value", "censored"])].copy()
    for e in opt.get("exclude", []):
        m = (d["number"] == e["subject"]) & (d["axis"] == e["axis"])
        if e["tau_us"] is not None:
            m &= np.isclose(d["tau_us"], e["tau_us"])
        d = d[~m]
    d["status"] = np.where(d["kind"] == "value", "ok", "no_stimulation")
    d["G50"] = d["G_mTm"]
    d["g_max"] = [max_gradient_for_tau(t, opt["max_gradient_mTm"], opt["max_slew_Tm_s"], a)   # norm limit of the axis
                  for t, a in zip(d["tau_us"], d["axis"])]
    d["tau_ms"] = d["tau_us"] / 1000.0
    d["site"] = opt.get("name", DEFAULT_SITE)
    return d.reindex(columns=SESSION_COLUMNS).reset_index(drop=True)


def load_berkeley(raw_cfg: dict | None, project_dir: Path | None = None) -> dict:
    """Every external site (Berkeley and `external_sites:`): dict(options = Berkeley's, sites = {name: options}, raw,
    sessions, issues), the tables of all the sites together (column `site`); empty tables if no file is found."""
    sites = {o["name"]: o for o in external_site_options(raw_cfg, project_dir)}
    raws, sess, iss = [], [], []
    for o in sites.values():
        r = read_berkeley(o)
        if len(r):
            raws.append(r)
            sess.append(berkeley_sessions(r, o))
            iss.append(quality_checks(r, o["outlier_mad"]))
    cat = lambda parts, cols: pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)
    return dict(options=sites.get(DEFAULT_SITE) or berkeley_options(raw_cfg, project_dir), sites=sites,
                raw=cat(raws, RAW_COLUMNS), sessions=cat(sess, SESSION_COLUMNS), issues=cat(iss, ISSUE_COLUMNS))


def berkeley_summary(raw: pd.DataFrame) -> pd.DataFrame:
    """Per site x axis x rise time: subjects, values, No_PNS, missing, median / min / max of the values."""
    rows = []
    for (site, a, t), g in raw.groupby(["site", "axis", "tau_us"]):
        v = g.loc[g["kind"] == "value", "G_mTm"]
        rows.append(dict(site=site, axis=a, tau_us=t, n_subjects=g["subject"].nunique(), n_values=len(v),
                         n_no_pns=int((g["kind"] == "censored").sum()), n_missing=int(g["kind"].isin(["missing", "unreadable"]).sum()),
                         median_of_values=v.median(), min=v.min(), max=v.max()))
    return pd.DataFrame(rows)


def select_berkeley_subjects(sessions: pd.DataFrame, sexes=None, age_range=None) -> tuple:
    """Berkeley subjects passing the sex / age filters (same rules as `gui.state.Dataset.select_subjects`)."""
    if sessions is None or not len(sessions):
        return ()
    info = sessions.drop_duplicates("subject")[["subject", "sex", "age_years"]]
    if sexes is not None and len(set(sexes)) < 2:
        info = info[info["sex"].isin(list(sexes))]
    if age_range:
        lo, hi = age_range
        info = info[info["age_years"].between(lo, hi)]
    return tuple(sorted(info["subject"]))


def berkeley_line_analysis(sessions: pd.DataFrame, axes=("X", "Y", "Z"), subjects=None) -> dict:
    """Threshold lines with the project's method, unchanged (`mean_lines.mean_threshold_analysis`): each subject's
    least-squares line G = a + b tau through its thresholds (status ok; No_PNS censored, never fitted), written
    G = R (1 + tau / c) with R = a and c = a / b, and the mean line (mean of the a and of the b of the subjects).
    Returns dict(thresholds, censored, lines, mean)."""
    from .mean_lines import mean_threshold_analysis
    return mean_threshold_analysis(sessions, axes=list(axes), subjects=subjects)


def censored_counts(censored: pd.DataFrame) -> pd.DataFrame:
    """No_PNS grouped by (rise time, highest gradient reachable): one marker per group in the figures.
    Columns tau_us, g_max, n, subjects."""
    if censored is None or not len(censored):
        return pd.DataFrame(columns=["tau_us", "g_max", "n", "subjects"])
    return (censored.groupby(["tau_us", "g_max"])["subject"]
            .agg(n="size", subjects=lambda s: ", ".join(sorted(s))).reset_index())


BAND_EQUATION = ("25-75 % band: at each rise time tau, 25th and 75th percentiles of a_s + b_s tau over the subjects s "
                 "whose line was measured at tau (tau inside [first, last] rise time of the line); "
                 "drawn where at least {n} lines are measured")


def line_band(lines: pd.DataFrame, tau, q=(25.0, 75.0), min_lines: int = 3) -> pd.DataFrame:
    """Spread of the subjects' lines at each rise time: percentiles `q` of a_s + b_s * tau over the lines measured at
    tau (same lines as the mean: finite intercept and slope). Columns tau_us, lo_mTm, hi_mTm, n_lines (NaN where
    fewer than `min_lines` lines)."""
    tau = np.asarray(tau, float)
    use = lines[np.isfinite(lines["intercept_mTm"].astype(float)) & np.isfinite(lines["slope_mTm_per_us"].astype(float))] \
        if len(lines) else lines
    lo, hi, n = np.full(len(tau), np.nan), np.full(len(tau), np.nan), np.zeros(len(tau), int)
    for i, t in enumerate(tau):
        m = use[(use["tau_min_us"] <= t + 1e-9) & (use["tau_max_us"] >= t - 1e-9)] if len(use) else use
        n[i] = len(m)
        if len(m) >= min_lines:
            v = m["intercept_mTm"].to_numpy(float) + m["slope_mTm_per_us"].to_numpy(float) * t
            lo[i], hi[i] = np.percentile(v, q[0]), np.percentile(v, q[1])
    return pd.DataFrame(dict(tau_us=tau, lo_mTm=lo, hi_mTm=hi, n_lines=n))
