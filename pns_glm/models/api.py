"""High-level fitting: one model per gradient axis, with explicit status and flags."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit

from ..axes import axis_sort_key
from .design import Design, ModelSpec, build_design
from .glm import fit_logit, has_separation
from .mixed import fit_mixed
from .threshold import threshold_params


@dataclass
class FitResult:
    axis: str
    kind: str                       # "glm" | "mixed"
    spec: ModelSpec
    status: str                     # ok | no_data | no_stimulation | all_stimulation | not_converged
    design: Design | None = None
    names: list = field(default_factory=list)
    beta: np.ndarray | None = None
    cov: np.ndarray | None = None
    sigma: float | None = None
    sigma_se_log: float | None = None
    u: dict = field(default_factory=dict)       # conditional modes per subject (mixed)
    loglik: float | None = None
    n_obs: int = 0
    n_events: int = 0
    n_subjects: int = 0
    g_range: tuple = (np.nan, np.nan)
    flags: list = field(default_factory=list)   # human-readable warnings
    method: str = ""
    lrt_sigma: float | None = None              # approx. LR statistic vs. population GLM

    @property
    def ok(self) -> bool:
        return self.status == "ok" and self.beta is not None

    def params_table(self) -> pd.DataFrame:
        if self.beta is None:
            return pd.DataFrame(columns=["term", "estimate", "se", "z", "p"])
        se = np.sqrt(np.clip(np.diag(self.cov), 0, None)) if self.cov is not None else np.full(len(self.beta), np.nan)
        z = self.beta / se
        return pd.DataFrame(dict(term=self.names, estimate=self.beta, se=se, z=z,
                                 p=2 * stats.norm.sf(np.abs(z))))

    def thresholds(self, cov_values=None, subject=None) -> dict:
        """dG_min / SR_min at covariate values; `subject` adds that subject's random intercept."""
        if not self.ok:
            return dict(dG_min=np.nan, SR_min=np.nan, dG_min_se=np.nan, SR_min_se=np.nan, defined=False)
        u = self.u.get(subject, 0.0) if subject is not None else 0.0
        return threshold_params(self.names, self.beta, self.cov, cov_values, u)

    def predict_proba(self, df: pd.DataFrame, subject_effects: bool = False) -> np.ndarray:
        X = self.design.matrix(df)
        eta = X @ self.beta
        if subject_effects and self.u:
            eta = eta + df["subject"].map(self.u).fillna(0.0).to_numpy(float)
        return expit(eta)


def fit_axis(df_axis: pd.DataFrame, spec: ModelSpec, axis: str | None = None) -> FitResult:
    """Fit the model on the pulses of ONE axis. Never raises on awkward data: the status and
    `flags` say what happened (no stimulation, separation, constant covariate, ...)."""
    axis = axis or (str(df_axis["axis"].iloc[0]) if len(df_axis) else "?")
    kind = "mixed" if spec.random_intercept else "glm"
    res = FitResult(axis=axis, kind=kind, spec=spec, status="ok")
    design, d, X = build_design(df_axis, spec)
    res.design, res.names = design, list(design.terms)
    res.flags += list(design.notes)
    if len(d_used := design.terms):
        res.flags += [f"term '{t}' dropped: {why}" for t, why in design.dropped]

    y = d["stimulated"].to_numpy(float) if len(d) else np.array([])
    res.n_obs, res.n_events = len(y), int(y.sum())
    res.n_subjects = d["subject"].nunique() if len(d) else 0
    if len(d):
        res.g_range = (float(d["gradient_mTm"].min()), float(d["gradient_mTm"].max()))

    if res.n_obs == 0:
        res.status = "no_data"; res.flags.append("no usable pulse")
        return res
    if res.n_events == 0:
        res.status = "no_stimulation"
        res.flags.append(f"no stimulation in {res.n_obs} pulses: the threshold lies above the tested "
                         f"range (G50 > {res.g_range[1]:g} mT/m); model not estimable")
        return res
    if res.n_events == res.n_obs:
        res.status = "all_stimulation"
        res.flags.append(f"every pulse stimulated: G50 < {res.g_range[0]:g} mT/m; model not estimable")
        return res
    if "G" not in res.names:
        res.status = "no_data"; res.flags.append("gradient does not vary")
        return res

    per = d.groupby("subject")["stimulated"].agg(["sum", "size"])
    never, always = per.index[per["sum"] == 0].tolist(), per.index[per["sum"] == per["size"]].tolist()
    for lst, what in ((never, "never stimulated"), (always, "always stimulated")):
        if lst:
            shown = ", ".join(lst[:5]) + (f" (+{len(lst) - 5} more)" if len(lst) > 5 else "")
            res.flags.append(f"{len(lst)} subject(s) {what}: {shown} (kept as data; informative but "
                             "they have no individual threshold inside the tested range)")

    sep = has_separation(X, y)
    if sep:
        res.flags.append("(quasi-)complete separation in the data: estimates rely on the penalty "
                         "(Firth / weak prior) and are uncertain")

    use_firth = spec.penalty == "firth" or (spec.penalty == "auto" and sep)
    pop = fit_logit(X, y, firth=use_firth)
    res.method = "logistic GLM" + (" + Firth penalty" if use_firth else "")
    beta, cov, ll, conv = pop["beta"], pop["cov"], pop["loglik"], pop["converged"]

    if spec.random_intercept:
        if res.n_subjects < 3:
            res.flags.append(f"only {res.n_subjects} subject(s): random intercept not estimable, "
                             "population GLM returned")
        else:
            m = fit_mixed(X, y, d["subject"].to_numpy(), beta0=beta, n_quad=spec.n_quad,
                          prior_sd=spec.prior_sd)
            beta, cov, ll, conv = m["beta"], m["cov"], m["loglik"], m["converged"]
            res.sigma, res.sigma_se_log, res.u = m["sigma"], m["log_sigma_se"], m["u"]
            res.method = "mixed logistic (random intercept, adaptive Gauss-Hermite)"
            res.lrt_sigma = max(0.0, 2 * (m["loglik"] - pop["loglik"]))
            if m["at_boundary"]:
                res.flags.append("random-intercept SD at its lower bound: between-subject variance "
                                 "is ~0, the population GLM is adequate")
            if not m["hessian_ok"]:
                res.flags.append("Hessian not positive definite: standard errors unreliable")

    res.beta, res.cov, res.loglik = beta, cov, ll
    if not conv:
        res.status = "not_converged"; res.flags.append("optimiser did not converge")
    iG = res.names.index("G")
    if beta[iG] <= 0:
        res.flags.append("gradient coefficient <= 0: G50 is not defined")
    return res


def fit_all_axes(pulses: pd.DataFrame, spec: ModelSpec) -> dict:
    """{axis: FitResult} for every axis present in the tidy pulse table."""
    out = {}
    for axis in sorted(pulses["axis"].unique(), key=axis_sort_key):
        out[axis] = fit_axis(pulses[pulses["axis"] == axis], spec, axis)
    return out
