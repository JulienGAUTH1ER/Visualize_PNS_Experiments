"""GUI back-end (no Dash / Plotly import): data, model selection, cached fits and bootstrap.

Everything the GUI shows comes from the step 3-5 modules (models, lines, subject_curves). This
module only adds (i) the notion of a *Selection* (axis + subjects + model options + covariate
values), (ii) caches so that moving a slider never refits, and (iii) the export bundle.

Cache rules
  * fit and lines (delta-method band)   keyed by the model options + the subjects used;
  * covariate sliders                   only recompute the line from the cached fit (instant);
  * subject-level bootstrap             computed ON DEMAND, cached per (model, covariate values).
"""
from __future__ import annotations

import io
import json
import threading
import zipfile
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..axes import axis_sort_key, subject_sort_key, target_axes
from ..lines import axis_lines, subject_lines
from ..models.api import FitResult, fit_axis
from ..models.design import ALL_COVARIATES, ModelSpec
from ..scaling import scaling_analysis, scaling_options, scaling_uncertainty, with_intervals
from ..subject_curves import fit_all_sessions


@dataclass(frozen=True)
class Selection:
    axis: str
    subjects: tuple                       # subjects actually used (after the filters)
    covariates: tuple = ()
    tau_interactions: bool = True
    mixed: bool = False
    penalty: str = "firth"
    age: float | None = None              # raw covariate values at which the line is drawn
    sex: str | None = None
    bmi: float | None = None

    @property
    def model_key(self):
        return (self.axis, self.subjects, self.covariates, self.tau_interactions, self.mixed, self.penalty)

    @property
    def raw_cov(self) -> dict:
        vals = dict(age=self.age, sex=self.sex, bmi=self.bmi)
        return {c: vals[c] for c in self.covariates if vals[c] is not None}

    @property
    def cov_key(self):
        return tuple((c, round(float(v), 3) if c != "sex" else str(v)) for c, v in sorted(self.raw_cov.items()))

    def spec(self, base: ModelSpec) -> ModelSpec:
        return ModelSpec(covariates=self.covariates, tau_interactions=self.tau_interactions,
                         penalty=self.penalty, random_intercept=self.mixed, n_quad=base.n_quad,
                         prior_sd=base.prior_sd, reference=base.reference)

    def describe(self) -> dict:
        return dict(axis=self.axis, n_subjects=len(self.subjects), subjects=list(self.subjects),
                    covariates=list(self.covariates), tau_interactions=self.tau_interactions,
                    mixed_model=self.mixed, penalty=self.penalty, covariate_values=self.raw_cov)


@dataclass(frozen=True)
class ScaleSel:
    """What the 'Axis scaling' tab works on. Only `key` decides what is computed; the pair and rules drawn are display only."""
    subjects: tuple
    reference: str = "each"
    targets: tuple = ("X+Y", "X+Z", "Y+Z")
    statuses: tuple = ("ok", "separated")
    separated_value: str = "midpoint"
    interpolate: bool = True
    pair: tuple = ()                      # (reference, target) drawn in the figure
    rules: tuple = ("no_scaling", "geometric_mean", "best_axis")

    @property
    def key(self):
        return (self.subjects, self.reference, self.targets, self.statuses, self.separated_value, self.interpolate)

    @property
    def options(self) -> dict:
        return dict(reference=self.reference, targets=self.targets, statuses=self.statuses,
                    separated_value=self.separated_value, interpolate=self.interpolate)


class Dataset:
    """Pulse table + caches. `pulses` can be injected (tests, synthetic data) instead of a config."""

    def __init__(self, cfg=None, pulses: pd.DataFrame | None = None, issues: pd.DataFrame | None = None,
                 base_spec: ModelSpec | None = None, lines_cfg: dict | None = None, hardware: dict | None = None):
        self.cfg, self._inject, self._inject_issues = cfg, pulses, issues
        raw = cfg.raw if cfg is not None else {}
        self.base_spec = base_spec or (cfg.model_spec if cfg is not None else ModelSpec())
        lc = lines_cfg if lines_cfg is not None else (raw.get("lines", {}) or {})
        self.level, self.seed = float(lc.get("level", 0.95)), int(lc.get("seed", 0))
        self.n_grid, self.n_boot_default = int(lc.get("n_grid", 60)), int(lc.get("n_boot", 200))
        hw = hardware if hardware is not None else (raw.get("hardware", {}) or {})
        self.hw = dict(g_max=float(hw.get("max_gradient_mTm", 200.0)), slew_max=float(hw.get("max_slew_Tm_s", 900.0)))
        self.scaling_opt = scaling_options(raw)
        self._lock = threading.RLock()
        self.reload()

    # ------------------------------------------------------------------ data
    def reload(self):
        with self._lock:
            if self._inject is not None:
                self.pulses = self._inject.copy()
                self.issues = self._inject_issues if self._inject_issues is not None else pd.DataFrame(
                    columns=["level", "code", "subject", "axis", "tau_us", "file", "message"])
            else:
                from ..parsing import load_dataset
                from ..quality import full_issues
                res = load_dataset(self.cfg)
                self.pulses, self.issues = res.pulses, full_issues(res, self.cfg)
            self._fits, self._lines, self._boot, self._sessions, self._subj = {}, {}, {}, {}, {}
            self._sess_all, self._sess_ci = None, None
            self._scal, self._scalboot = {}, {}

    @property
    def empty(self) -> bool:
        return self.pulses is None or self.pulses.empty

    def axes(self) -> list:
        return [] if self.empty else sorted(self.pulses["axis"].unique(), key=axis_sort_key)

    def subjects(self, axis: str | None = None) -> list:
        if self.empty:
            return []
        d = self.pulses if axis is None else self.pulses[self.pulses["axis"] == axis]
        return sorted(d["subject"].unique(), key=subject_sort_key)

    def ranges(self) -> dict:
        """Observed min / max / mean of age and BMI over subjects (for the sliders)."""
        out = {}
        s = self.pulses.drop_duplicates("subject") if not self.empty else pd.DataFrame()
        for name, col, dflt in (("age", "age_years", (20.0, 60.0)), ("bmi", "bmi", (18.0, 32.0))):
            v = s[col].dropna() if col in s else pd.Series(dtype=float)
            out[name] = (float(np.floor(v.min())), float(np.ceil(v.max())), float(v.mean())) if len(v) else \
                (dflt[0], dflt[1], float(np.mean(dflt)))
        return out

    def select_subjects(self, axis, picked=None, sexes=None, age_range=None) -> tuple:
        """Subjects of `axis` that pass the filters. `picked` empty/None = every subject."""
        d = self.pulses[self.pulses["axis"] == axis]
        info = d.drop_duplicates("subject")[["subject", "sex", "age_years"]]
        if picked:
            info = info[info["subject"].isin(picked)]
        if sexes is not None and len(set(sexes)) < 2:
            info = info[info["sex"].isin(list(sexes))]
        if age_range and not info.empty:
            lo, hi = age_range
            full = self.ranges()["age"]
            if lo > full[0] or hi < full[1]:
                info = info[info["age_years"].between(lo, hi)]
        return tuple(sorted(info["subject"], key=subject_sort_key))

    def targets(self) -> list:
        """Combined axes present in the data (>= 2 components)."""
        return target_axes(self.axes())

    def select_subjects_any(self, picked=None, sexes=None, age_range=None) -> tuple:
        """Subjects passing the filters, over ALL axes (used by the axis-scaling tab)."""
        info = self.pulses.drop_duplicates("subject")[["subject", "sex", "age_years"]]
        if picked:
            info = info[info["subject"].isin(picked)]
        if sexes is not None and len(set(sexes)) < 2:
            info = info[info["sex"].isin(list(sexes))]
        if age_range and not info.empty:
            lo, hi = age_range
            full = self.ranges()["age"]
            if lo > full[0] or hi < full[1]:
                info = info[info["age_years"].between(lo, hi)]
        return tuple(sorted(info["subject"], key=subject_sort_key))

    def df(self, sel: Selection) -> pd.DataFrame:
        d = self.pulses
        return d[(d["axis"] == sel.axis) & d["subject"].isin(sel.subjects)]

    # ------------------------------------------------------------------ models (cached)
    def fit(self, sel: Selection) -> FitResult:
        with self._lock:
            k = sel.model_key
            if k not in self._fits:
                self._fits[k] = fit_axis(self.df(sel), sel.spec(self.base_spec), sel.axis)
            return self._fits[k]

    def line(self, sel: Selection) -> dict:
        """dict(curve, params, boot, fit, df, bootstrap: bool). Uses the bootstrap result when it was
        computed for exactly this model and these covariate values, else the delta-method band."""
        with self._lock:
            fit, d = self.fit(sel), self.df(sel)
            bk = (sel.model_key, sel.cov_key)
            if bk in self._boot:
                r = dict(self._boot[bk]); r["bootstrap"] = True
            else:
                if bk not in self._lines:
                    self._lines[bk] = axis_lines(d, fit, sel.raw_cov, n_boot=0, seed=self.seed,
                                                 level=self.level, n_grid=self.n_grid)
                r = dict(self._lines[bk]); r["bootstrap"] = False
            r["fit"], r["df"] = fit, d
            r["boot_stale"] = (not r["bootstrap"]) and any(
                k[0] == sel.model_key and k[1] != sel.cov_key for k in self._boot)
            return r

    def run_bootstrap(self, sel: Selection, n_boot: int) -> dict:
        """Subject-level bootstrap (resamples SUBJECTS, refits). Slow: only called on demand."""
        with self._lock:
            fit, d = self.fit(sel), self.df(sel)
            r = axis_lines(d, fit, sel.raw_cov, n_boot=int(n_boot), seed=self.seed, level=self.level,
                           n_grid=self.n_grid)
            self._boot[(sel.model_key, sel.cov_key)] = r
            return r

    def sessions(self, axis: str) -> pd.DataFrame:
        """Individual G50 per subject x rise time (profile likelihood), cached per axis."""
        with self._lock:
            if axis not in self._sessions:
                self._sessions[axis] = fit_all_sessions(self.pulses[self.pulses["axis"] == axis], self.level)
            return self._sessions[axis]

    def subject_lines(self, sel: Selection) -> tuple:
        with self._lock:
            k = sel.model_key
            if k not in self._subj:
                self._subj[k] = subject_lines(self.df(sel), self.fit(sel), level=self.level)
            return self._subj[k]

    # ------------------------------------------------------------------ all axes (axis scaling)
    def sessions_all(self) -> pd.DataFrame:
        """Individual G50 of every subject x axis x rise time (no profile CI: fast), cached."""
        with self._lock:
            if self._sess_all is None:
                self._sess_all = fit_all_sessions(self.pulses, self.level, with_ci=False)
            return self._sess_all

    def sessions_ci_all(self) -> pd.DataFrame:
        """Individual G50 of every subject x axis x rise time WITH profile CI (needed by the measurement bootstrap), cached."""
        with self._lock:
            if self._sess_ci is None:
                self._sess_ci = fit_all_sessions(self.pulses, self.level, with_ci=True)
            return self._sess_ci

    def scaling_targets(self) -> tuple:
        """Configured scaling targets that exist in the data (all combined axes if none of them does)."""
        have = set(self.targets())
        t = tuple(x for x in self.scaling_opt["targets"] if x in have)
        return t or tuple(self.targets())

    def scaling(self, ss: ScaleSel) -> dict:
        """Axis scaling between subjects (no bootstrap), cached. Uses the fast individual G50 (same values as with CI)."""
        with self._lock:
            if ss.key not in self._scal:
                self._scal[ss.key] = scaling_analysis(self.sessions_all(), ss.options, subjects=ss.subjects)
            return self._scal[ss.key]

    def run_scaling_bootstrap(self, ss: ScaleSel, n_boot: int) -> dict:
        """Measurement bootstrap (intervals only). Needs the interval of every individual G50: the first call computes
        them (about 30 s on the real data). Only called on demand."""
        with self._lock:
            r = scaling_analysis(self.sessions_ci_all(), ss.options, subjects=ss.subjects)
            unc = scaling_uncertainty(r, n_boot=int(n_boot), seed=self.seed, level=self.level)
            self._scalboot[ss.key] = unc
            return unc

    def scaling_result(self, ss: ScaleSel) -> tuple:
        """(result with the bootstrap intervals appended when they were computed for this selection, bootstrap_used).
        The main values are those of `scaling` in both cases."""
        with self._lock:
            unc = self._scalboot.get(ss.key)
            return with_intervals(self.scaling(ss), unc), unc is not None

    def _scaling_bundle(self, scal: dict | None) -> bytes:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for name, df in _scaling_files(scal).items():
                z.writestr(name, df.to_csv(index=False))
            z.writestr("selection.json", json.dumps(dict(level=self.level, scaling_bootstrap=(scal or {}).get("bootstrap"),
                                                         pairs=[list(p) for p in (scal or {}).get("pairs", [])]),
                                                    indent=2, default=str))
        return buf.getvalue()

    # ------------------------------------------------------------------ export
    def export_bundle(self, sel: Selection | None, scal: dict | None = None) -> bytes:
        """ZIP with the fitted parameters (betas + SE, dG_min, SR_min + CIs), curves and settings; with `scal`
        (axis scaling result) the scaling tables are added. `sel` None: scaling tables only."""
        if sel is None:
            return self._scaling_bundle(scal)
        r, fit = self.line(sel), self.fit(sel)
        sc, sp = self.subject_lines(sel)
        ses = self.sessions(sel.axis)
        ses = ses[ses["subject"].isin(sel.subjects)]
        betas = fit.params_table()
        betas.insert(0, "axis", sel.axis)
        files = {"line_parameters.csv": pd.DataFrame([r["params"]]), "line_curve.csv": r["curve"],
                 "model_parameters_betas.csv": betas, "subject_lines.csv": sc,
                 "subject_line_parameters.csv": sp, "subject_tau_curves.csv": ses,
                 "pulses_used.csv": r["df"]}
        files.update(_scaling_files(scal))
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for name, df in files.items():
                z.writestr(name, df.to_csv(index=False))
            info = sel.describe()
            info.update(level=self.level, bootstrap_used=bool(r["bootstrap"]),
                        bootstrap_replicates_ok=int(r["params"].get("boot_n_ok", 0) or 0),
                        flags=list(fit.flags))
            z.writestr("selection.json", json.dumps(info, indent=2, default=str))
        return buf.getvalue()


def _scaling_files(scal: dict | None) -> dict:
    if not scal:
        return {}
    return {"scaling_single_axis_factors.csv": scal["factors"], "scaling_rule_errors.csv": scal["errors"],
            "scaling_predictions.csv": scal["predictions"], "scaling_rule_summary.csv": scal["summary"],
            "scaling_unusable_sessions.csv": scal["unusable"]}


def make_selection(ds: Dataset, v: dict) -> Selection | None:
    """Raw widget values -> Selection (None if there is no axis)."""
    axis = v.get("axis")
    if not axis or ds.empty:
        return None
    subs = ds.select_subjects(axis, v.get("subjects"), v.get("sexes"), v.get("age_range"))
    covs = tuple(c for c in ALL_COVARIATES if c in (v.get("covariates") or ()))
    return Selection(axis=axis, subjects=subs, covariates=covs,
                     tau_interactions=bool(v.get("interactions")), mixed=(v.get("model") == "mixed"),
                     penalty=v.get("penalty") or "firth", age=v.get("age"), sex=v.get("sex"), bmi=v.get("bmi"))
