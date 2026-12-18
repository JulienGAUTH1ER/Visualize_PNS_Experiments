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


class Dataset:
    """Pulse table + caches. `pulses` can be injected (tests, synthetic data) instead of a config."""

    def __init__(self, cfg=None, pulses: pd.DataFrame | None = None, issues: pd.DataFrame | None = None,
                 base_spec: ModelSpec | None = None, lines_cfg: dict | None = None, hardware: dict | None = None,
                 simulations: pd.DataFrame | None = None, berkeley: pd.DataFrame | None = None):
        self.cfg, self._inject, self._inject_issues, self._inject_sim = cfg, pulses, issues, simulations
        self._inject_berk = berkeley                       # external sites' session table (berkeley.berkeley_sessions)
        raw = cfg.raw if cfg is not None else {}
        self.base_spec = base_spec or (cfg.model_spec if cfg is not None else ModelSpec())
        lc = lines_cfg if lines_cfg is not None else (raw.get("lines", {}) or {})
        self.level, self.seed = float(lc.get("level", 0.95)), int(lc.get("seed", 0))
        self.n_grid, self.n_boot_default = int(lc.get("n_grid", 60)), int(lc.get("n_boot", 200))
        from ..hardware import limits
        self.hw = limits({"hardware": hardware} if hardware is not None else raw)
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
            self.sim = self._load_simulations()
            self.berk = self._load_berkeley()
            self._fits, self._lines, self._boot, self._sessions, self._subj = {}, {}, {}, {}, {}
            self._sess_all, self._sess_ci = None, None

    def _load_simulations(self) -> pd.DataFrame:
        """Simulated thresholds (CSV written by `import-simulations`); empty table if there is none."""
        from ..simulations import SIM_COLUMNS, load_simulations, simulation_options
        if self._inject_sim is not None:
            return self._inject_sim.copy()
        if self.cfg is None:
            return pd.DataFrame(columns=SIM_COLUMNS)
        from ..config import PROJECT_DIR
        return load_simulations(simulation_options(self.cfg.raw, PROJECT_DIR)["file"])

    def _load_berkeley(self) -> pd.DataFrame:
        """Session table of every external site, column `site` (`berkeley.load_berkeley`); empty if there is no
        file."""
        from ..berkeley import SESSION_COLUMNS, load_berkeley
        if self._inject_berk is not None:
            return self._inject_berk.copy()
        if self.cfg is None:
            return pd.DataFrame(columns=SESSION_COLUMNS)
        from ..config import PROJECT_DIR
        return load_berkeley(self.cfg.raw, PROJECT_DIR)["sessions"]

    # ------------------------------------------------------------------ external sites (Berkeley, Erlangen, ...)
    def external_sites(self) -> list:
        """Names of the external sites with data, in the order of config.yaml (Berkeley first)."""
        return list(pd.unique(self.berk["site"].fillna("Berkeley"))) if len(self.berk) else []

    def site_sessions(self, site: str | None = None) -> pd.DataFrame:
        """Session table of one external site (None: the first one, i.e. Berkeley when present)."""
        if not len(self.berk):
            return self.berk
        site = site or self.external_sites()[0]
        return self.berk[self.berk["site"].fillna("Berkeley") == site]

    def _site_options(self, site: str) -> dict:
        from ..berkeley import external_site_options, site_options
        opts = {o["name"]: o for o in external_site_options(self.cfg.raw if self.cfg is not None else {})}
        return opts.get(site) or site_options(site, {})

    def _external_age_range(self, age_range):
        """Age filter for the external subjects: None when the slider covers the whole range of our subjects."""
        full = self.ranges()["age"]
        return age_range if age_range and (age_range[0] > full[0] or age_range[1] < full[1]) else None

    def berkeley_comparison(self, axis: str, subjects, sexes=None, age_range=None, site: str | None = None) -> dict | None:
        """Our thresholds (`subjects`) vs an external site (sex / age filters) on `axis` (`berkeley_compare`); None if
        that site has no data on this axis."""
        from ..berkeley import select_berkeley_subjects
        from ..berkeley_compare import compare_with_berkeley
        site = site or (self.external_sites() or ["Berkeley"])[0]
        if axis not in self.berkeley_axes(site):
            return None
        opt = self._site_options(site)
        ses = self.site_sessions(site)
        bsub = select_berkeley_subjects(ses[ses["axis"] == axis], sexes, self._external_age_range(age_range))
        with self._lock:
            key = ("berk_cmp", site, axis, tuple(subjects), bsub)
            if key not in self._lines:
                c = compare_with_berkeley(self.sessions(axis), ses, [axis], list(subjects), bsub,
                                          opt["compare_n_boot"], opt["compare_seed"])
                c["site"] = site
                self._lines[key] = c
            return self._lines[key]

    def variant_comparison(self, base: str, variant: str, subjects) -> dict:
        """Variant axis vs its base axis (`axis_variants.compare_variant`) for `subjects`, cached."""
        from ..axis_variants import compare_variant
        with self._lock:
            key = ("variant", base, variant, tuple(subjects))
            if key not in self._lines:
                self._lines[key] = compare_variant(self.pulses, self.sessions_all(), base, variant, list(subjects))
            return self._lines[key]

    def berkeley_axes(self, site: str | None = None) -> list:
        """Axes of one external site (None: of every site)."""
        b = self.berk if site is None else self.site_sessions(site)
        return sorted(b["axis"].unique(), key=axis_sort_key) if len(b) else []

    def berkeley_analysis(self, axis: str, sexes=None, age_range=None, site: str | None = None):
        """Subjects of an external site (None: the first, Berkeley) passing the sex / age filters on `axis`: thresholds,
        censored (No_PNS), subject lines, mean line (`berkeley.berkeley_line_analysis`, project method unchanged) and
        25-75 % band. None if that site has no data on this axis."""
        from ..berkeley import berkeley_line_analysis, line_band, select_berkeley_subjects
        site = site or (self.external_sites() or ["Berkeley"])[0]
        if axis not in self.berkeley_axes(site):
            return None
        ses = self.site_sessions(site)
        subs = select_berkeley_subjects(ses[ses["axis"] == axis], sexes, self._external_age_range(age_range))
        r = berkeley_line_analysis(ses, [axis], subs)
        taus = ses.loc[ses["axis"] == axis, "tau_us"]
        r["band"] = line_band(r["lines"], np.linspace(taus.min(), taus.max(), 81)) if len(taus) else None
        r["subjects"], r["axis"], r["site"] = subs, axis, site
        return r

    def external_analyses(self, axis: str, sites, sexes=None, age_range=None) -> dict:
        """{site: berkeley_analysis (None if the site has no data on this axis)} for the ticked sites."""
        return {s: self.berkeley_analysis(axis, sexes, age_range, s) for s in (sites or []) if s in self.external_sites()}

    def simulation_models(self) -> list:
        return sorted(self.sim["model"].unique()) if len(self.sim) else []

    def simulation_min(self, axis: str, models) -> dict:
        """{model: lowest simulated threshold on this axis (DataFrame, see simulations.simulation_min)}."""
        from ..simulations import simulation_min
        return {m: simulation_min(self.sim, m, axis) for m in (models or [])}

    def simulation_axes(self) -> list:
        """Axes that are both simulated and measured (never a variant axis such as "X shift_20mm")."""
        from ..axes import axis_sort_key, axis_variant
        return sorted({a for a in set(self.sim["axis"]) & set(self.axes()) if not axis_variant(a)},
                      key=axis_sort_key) if len(self.sim) else []

    @property
    def SCALE_SOURCES(self) -> tuple:
        """ours | one external site | both (ours + every external site)."""
        return ("ours", *self.external_sites(), "both") if len(self.berk) else ("ours", "Berkeley", "both")

    def scale_options(self) -> dict:
        from ..simulations import simulation_options
        return simulation_options(self.cfg.raw if self.cfg is not None else {})

    def scale_factor(self, reference: str, axes, subjects, pool: str = "subjects", source: str = "ours",
                     berk_subjects=None, n_boot: int | None = None, method: str = "geometric") -> dict:
        """Single factor alpha = measured / simulated (`scale_factor.scale_factor`) on `axes`. Measured thresholds
        (ok -> G50, separated -> bracket midpoint; external sites: their values) of `subjects` (ours) and / or
        `berk_subjects` (external subjects; None = all) according to `source` (ours | <site> | both = ours + every
        site); errors on every simulated axis.
        no_stimulation / No_PNS (and our all_stimulation) are counted (method geometric) or used as censored values
        (method censored). Bootstrap (pool subjects): simulations.scale_n_boot (scale_n_boot_censored for the censored
        method, slower). Cached."""
        from ..scale_factor import scale_factor
        from ..thresholds import session_thresholds
        if source not in self.SCALE_SOURCES:
            raise ValueError(f"source must be one of {self.SCALE_SOURCES}")
        from ..axes import axis_variant
        opt = self.scale_options()
        axes = [a for a in axes if not axis_variant(a)]       # variant axes (e.g. "X shift_20mm") never enter alpha
        thr, cen, subs = [], [], []
        if source in ("ours", "both"):
            sa = self.sessions_all()
            sex = self.pulses.drop_duplicates("subject").set_index("subject")["sex"] if not self.empty else {}
            t = session_thresholds(sa, ("ok", "separated"), "midpoint").copy()
            c = sa[sa["status"].isin(["no_stimulation", "all_stimulation"])].copy()
            for d in (t, c):
                d["site"] = "ours"
                d["sex"] = d["subject"].map(sex)
            thr.append(t); cen.append(c); subs += list(subjects)
        if source != "ours" and len(self.berk):
            b = self.berk if source == "both" else self.site_sessions(source)
            bs = list(b["subject"].unique()) if berk_subjects is None else \
                [x for x in berk_subjects if x in set(b["subject"])]
            thr.append(b[(b["status"] == "ok") & b["G50"].notna()])
            cen.append(b[b["status"] == "no_stimulation"].assign(g_min=np.nan))
            subs += bs
        cols = ["subject", "axis", "tau_us", "G50", "site", "sex"]
        thr = pd.concat([d[cols] for d in thr], ignore_index=True) if thr else pd.DataFrame(columns=cols)
        ccols = cols + ["status", "g_max", "g_min"]
        cen = pd.concat([d[ccols] for d in cen], ignore_index=True) if cen else pd.DataFrame(columns=ccols)
        thr = thr[thr["axis"].map(lambda a: not axis_variant(a))]
        cen = cen[cen["axis"].map(lambda a: not axis_variant(a))]
        eval_axes = sorted(set(self.simulation_axes()) | (set(self.berk["axis"]) & set(self.sim["axis"])
                                                          if len(self.berk) and len(self.sim) else set()),
                           key=axis_sort_key)
        if n_boot is None:
            n_boot = opt["scale_n_boot_censored"] if method == "censored" else opt["scale_n_boot"]
        key = ("scale", reference, tuple(axes), tuple(subs), pool, source, n_boot, method)
        with self._lock:
            if key in self._lines:
                return self._lines[key]
        res = scale_factor(thr, self.sim, reference, list(axes), subjects=subs, pool=pool, eval_axes=eval_axes,
                           n_boot=n_boot, seed=opt["scale_seed"], same_sex_models=opt["same_sex_models"],
                           censored=cen, method=method)
        t = thr[thr["subject"].isin(subs)].drop_duplicates("subject")
        res["no_model"] = sorted(t.loc[~t["sex"].astype(str).str.upper().isin(list(opt["same_sex_models"])),
                                       "subject"]) if reference == "same_sex" else []
        with self._lock:
            self._lines[key] = res
        return res

    def simulation_mean(self, axis: str):
        """Mean over ALL the simulated models of their lowest thresholds on this axis (simulations.simulation_mean)."""
        from ..simulations import simulation_mean
        return simulation_mean(self.sim, axis, self.simulation_models())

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
        berk = getattr(self, "berk", None)
        if berk is not None and len(berk) and berk["age_years"].notna().any():   # age filter covers Berkeley too
            b = berk.drop_duplicates("subject")["age_years"].dropna()
            lo, hi, m = out["age"]
            out["age"] = (min(lo, float(np.floor(b.min()))), max(hi, float(np.ceil(b.max()))), m)   # mean: ours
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
        """Subjects passing the filters, over ALL axes (for analyses that use several axes)."""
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

    def pulse_lines(self) -> pd.DataFrame:
        """Threshold line of every subject x axis fitted on its 0/1 pulses, with profile intervals on R and c
        (`pulse_lines.pulse_subject_lines`), computed once."""
        from ..pulse_lines import pulse_subject_lines
        with self._lock:
            if "pulse_lines" not in self._lines:
                self._lines["pulse_lines"] = (pulse_subject_lines(self.pulses, level=self.level) if not self.empty
                                              else pulse_subject_lines(pd.DataFrame()))
            return self._lines["pulse_lines"]

    def mean_threshold(self, sel: Selection) -> dict:
        """Subjects' threshold lines on the axis (fitted on their pulses, `pulse_lines`) + their mean line
        (`mean_lines.mean_threshold_analysis`); the session thresholds are kept for the figures."""
        from ..mean_lines import mean_threshold_analysis
        return mean_threshold_analysis(self.sessions(sel.axis), axes=[sel.axis], subjects=sel.subjects,
                                       lines=self.pulse_lines())

    def mean_threshold_axes(self, axes, subjects) -> dict:
        """`mean_threshold` of several axes at once (thresholds, censored sessions, subject lines, mean lines)."""
        from ..mean_lines import mean_threshold_analysis
        axes = [a for a in axes if a in self.axes()]
        key = ("axes_mean", tuple(axes), tuple(subjects))
        with self._lock:
            if key not in self._lines:
                self._lines[key] = mean_threshold_analysis(self.sessions_all(), axes=axes, subjects=list(subjects),
                                                           lines=self.pulse_lines())
            return self._lines[key]

    # ------------------------------------------------------------------ all axes (between-subject analyses)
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

    # ------------------------------------------------------------------ export
    def export_bundle(self, sel: Selection) -> bytes:
        """ZIP with the fitted parameters (betas + SE, dG_min, SR_min + CIs), curves and settings."""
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
