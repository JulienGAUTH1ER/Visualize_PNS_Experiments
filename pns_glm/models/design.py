"""Model specification and design matrix.

Linear predictor (Berkeley-style, one model per gradient axis):

    logit P(stim) = b0 + bG*G + bTau*tau + sum_k [ c_k*x_k + d_k*x_k*tau ]

with G in mT/m (norm of the gradient vector), tau in ms and covariates x_k (age, sex, BMI)
centred at a reference value (age, BMI) or coded 0/1 (sex: M = 1, F = 0).
P = 0.5  <=>  G50(tau) = dG_min + SR_min * tau  (see threshold.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

COV_COLUMN = {"age": "age_years", "sex": "sex", "bmi": "bmi"}
ALL_COVARIATES = ("age", "sex", "bmi")


@dataclass
class ModelSpec:
    covariates: tuple = ()          # subset of ("age", "sex", "bmi"); () = no covariate
    tau_interactions: bool = True   # covariate x tau terms (they let covariates change SR_min)
    penalty: str = "firth"          # population GLM: "firth" | "auto" | "none"
    random_intercept: bool = False  # mixed model: random intercept per subject
    prior_sd: float = 100.0         # mixed model: weak N(0, prior_sd^2) prior on scaled betas (only matters under separation)
    reference: dict | None = None   # centring values {"age": .., "bmi": ..}; default = subject means
    n_quad: int = 15                # adaptive Gauss-Hermite nodes (mixed model)

    def __post_init__(self):
        self.covariates = tuple(self.covariates)
        bad = set(self.covariates) - set(ALL_COVARIATES)
        if bad:
            raise ValueError(f"Unknown covariate(s): {sorted(bad)}")
        if self.penalty not in ("firth", "auto", "none"):
            raise ValueError("penalty must be 'firth', 'auto' or 'none'")


@dataclass
class Design:
    spec: ModelSpec
    terms: list                      # kept term names, e.g. ["const","G","tau","age","age:tau"]
    reference: dict                  # centring values actually used
    dropped: list = field(default_factory=list)   # [(term, reason)]
    notes: list = field(default_factory=list)     # data-related messages (rows/subjects excluded...)

    def matrix(self, df: pd.DataFrame) -> np.ndarray:
        """Design matrix for any table having gradient_mTm, tau_ms and the covariate columns."""
        cols = [self._column(t, df) for t in self.terms]
        return np.column_stack(cols).astype(float) if cols else np.empty((len(df), 0))

    def _column(self, term: str, df: pd.DataFrame) -> np.ndarray:
        n = len(df)
        if term == "const":
            return np.ones(n)
        if term == "G":
            return df["gradient_mTm"].to_numpy(float)
        if term == "tau":
            return df["tau_ms"].to_numpy(float)
        base, _, inter = term.partition(":")
        x = covariate_values(df, base, self.reference)
        return x * df["tau_ms"].to_numpy(float) if inter else x


def covariate_values(df: pd.DataFrame, cov: str, reference: dict) -> np.ndarray:
    col = df[COV_COLUMN[cov]]
    if cov == "sex":
        return col.map({"M": 1.0, "F": 0.0}).to_numpy(float)
    return col.to_numpy(float) - reference[cov]


def build_design(df: pd.DataFrame, spec: ModelSpec) -> tuple[Design, pd.DataFrame, np.ndarray]:
    """Return (design, rows actually used, X). Never raises on awkward data: constant,
    missing or collinear terms are dropped and reported in design.dropped / design.notes."""
    notes, dropped = [], []
    d = df.dropna(subset=["gradient_mTm", "tau_ms", "stimulated"]).copy()

    # ---- rows without the requested covariates cannot be used
    covs = list(spec.covariates)
    if covs:
        need = [COV_COLUMN[c] for c in covs]
        ok = d[need].notna().all(axis=1)
        if not ok.all():
            lost = d.loc[~ok, "subject"].nunique()
            notes.append(f"{int((~ok).sum())} pulse(s) from {lost} subject(s) excluded: missing "
                         f"{'/'.join(covs)}.")
        d = d[ok]
        if "sex" in covs:
            d = d[d["sex"].isin(["M", "F"])]

    # ---- reference values for centring (mean over subjects, not over pulses)
    subj = d.drop_duplicates("subject")
    ref = dict(spec.reference or {})
    for c in ("age", "bmi"):
        if c in covs and c not in ref:
            ref[c] = float(subj[COV_COLUMN[c]].mean()) if len(subj) else 0.0

    # ---- candidate terms in priority order
    terms = ["const", "G", "tau"]
    for c in covs:
        terms.append(c)
        if spec.tau_interactions:
            terms.append(f"{c}:tau")
    design = Design(spec=spec, terms=terms, reference=ref, notes=notes)
    if d.empty:
        design.dropped = [(t, "no usable data") for t in terms]
        design.terms = []
        return design, d, np.empty((0, 0))
    X = design.matrix(d)

    # ---- drop constant columns (never divide by a zero spread)
    keep = []
    const_base = {t for j, t in enumerate(terms) if t in covs and np.ptp(X[:, j]) < 1e-12}
    for j, t in enumerate(terms):
        if t != "const" and (np.ptp(X[:, j]) < 1e-12 or t.partition(":")[0] in const_base):
            what = {"G": "gradient never varies", "tau": "a single rise time: SR_min not identifiable"}.get(
                t, "constant among the subjects used")
            dropped.append((t, what))
        else:
            keep.append(j)
    # ---- drop terms that add no rank (collinearity), in priority order
    final, cur = [], np.empty((len(d), 0))
    scale = np.maximum(np.abs(X).max(axis=0), 1e-12)
    for j in keep:
        cand = np.column_stack([cur, X[:, j] / scale[j]])
        if np.linalg.matrix_rank(cand, tol=1e-9) > cur.shape[1]:
            final.append(j)
            cur = cand
        else:
            dropped.append((terms[j], "collinear with earlier terms"))
    design.terms = [terms[j] for j in final]
    design.dropped = dropped
    return design, d, X[:, final]
