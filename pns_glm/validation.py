"""Monte-Carlo validation of the models on synthetic data with known parameters."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .models import ModelSpec, fit_axis
from .synthetic import Truth, simulate

Z95 = 1.96


def _row(scn, qty, true, est, se=None):
    est = np.asarray(est, float)
    ok = np.isfinite(est)
    r = dict(scenario=scn, quantity=qty, truth=true, n_ok=int(ok.sum()), mean_est=est[ok].mean(),
             bias=est[ok].mean() - true, rmse=np.sqrt(np.mean((est[ok] - true) ** 2)))
    if se is not None:
        se = np.asarray(se, float)
        m = ok & np.isfinite(se)
        r["coverage95"] = float(np.mean(np.abs(est[m] - true) <= Z95 * se[m])) if m.any() else np.nan
    return r


def _collect(fits, truth):
    """Arrays of dG_min, SR_min, steepness (+SE) over replicate fits (reference subject)."""
    d = dict(dG=[], dGse=[], SR=[], SRse=[], bG=[], bGse=[], sig=[])
    for f in fits:
        if not f.ok:
            continue
        t = f.thresholds()
        d["dG"].append(t["dG_min"]); d["dGse"].append(t["dG_min_se"])
        d["SR"].append(t["SR_min"]); d["SRse"].append(t["SR_min_se"])
        tab = f.params_table().set_index("term")
        d["bG"].append(tab.loc["G", "estimate"]); d["bGse"].append(tab.loc["G", "se"])
        d["sig"].append(f.sigma if f.sigma is not None else np.nan)
    return {k: np.array(v) for k, v in d.items()}


def _block(scn, fits, truth, with_sigma=False):
    c = _collect(fits, truth)
    rows = [_row(scn, "dG_min (mT/m)", truth.dG_min, c["dG"], c["dGse"]),
            _row(scn, "SR_min (T/m/s)", truth.SR_min, c["SR"], c["SRse"]),
            _row(scn, "steepness bG (1/(mT/m))", truth.steepness, c["bG"], c["bGse"])]
    if with_sigma:
        rows.append(_row(scn, "sigma_u (logit)", truth.sigma_u, c["sig"]))
    return rows


# ------------------------------------------------------------------ scenarios
def scenario_population(n_rep, seed):
    tr = Truth()
    fits = [fit_axis(simulate(30, truth=tr, seed=seed + r), ModelSpec()) for r in range(n_rep)]
    return _block("S1 population GLM (Firth), adaptive design, 30 subj", fits, tr)


def scenario_design(n_rep, seed):
    tr, rows = Truth(), []
    for dsg in ("adaptive", "random"):
        fits = [fit_axis(simulate(30, truth=tr, seed=seed + r, design=dsg), ModelSpec()) for r in range(n_rep)]
        rows += _block(f"S2 design = {dsg}", fits, tr)
    return rows


def scenario_covariates(n_rep, seed):
    tr = Truth(a=dict(age=-0.2, sex=4.0, bmi=0.8), s=dict(age=-1.0, sex=25.0, bmi=5.0))
    spec = ModelSpec(covariates=("age", "sex", "bmi"), reference=tr.reference)   # same reference subject as the truth
    rows, cols = [], {k: [] for k in ("tr", "s_sex_a", "s_sex_s", "age_a", "age_s", "bmi_a", "bmi_s")}
    fits = []
    for r in range(n_rep):
        f = fit_axis(simulate(80, truth=tr, seed=seed + r), spec)
        fits.append(f)
        if f.ok:
            ref = f.thresholds(); sex = f.thresholds({"sex": 1.0})
            cols["s_sex_a"].append(sex["dG_min"] - ref["dG_min"]); cols["s_sex_s"].append(sex["SR_min"] - ref["SR_min"])
            ag = f.thresholds({"age": 10.0}); cols["age_a"].append((ag["dG_min"] - ref["dG_min"]) / 10)
            cols["age_s"].append((ag["SR_min"] - ref["SR_min"]) / 10)
            bm = f.thresholds({"bmi": 1.0}); cols["bmi_a"].append(bm["dG_min"] - ref["dG_min"])
            cols["bmi_s"].append(bm["SR_min"] - ref["SR_min"])
    scn = "S3 covariates (age+sex+BMI, x tau), 80 subj"
    rows += _block(scn, fits, tr)
    for key, name, true in [("s_sex_a", "sex(M-F) effect on dG_min", tr.a["sex"]), ("s_sex_s", "sex(M-F) effect on SR_min", tr.s["sex"]),
                            ("age_a", "age effect on dG_min per year", tr.a["age"]), ("age_s", "age effect on SR_min per year", tr.s["age"]),
                            ("bmi_a", "BMI effect on dG_min per unit", tr.a["bmi"]), ("bmi_s", "BMI effect on SR_min per unit", tr.s["bmi"])]:
        rows.append(_row(scn, name, true, cols[key]))
    return rows


def scenario_mixed(n_rep, seed):
    tr = Truth(sigma_u=0.8)
    glm, mix = [], []
    for r in range(n_rep):
        df = simulate(30, truth=tr, seed=seed + r)
        glm.append(fit_axis(df, ModelSpec()))
        mix.append(fit_axis(df, ModelSpec(random_intercept=True)))
    return (_block("S4 random intercept sigma=0.8: population GLM", glm, tr)
            + _block("S4 random intercept sigma=0.8: mixed model", mix, tr, with_sigma=True))


def scenario_small(n_rep, seed):
    """Very small experiments: 4 subjects, 2 rise times, 4 pulses each (32 pulses)."""
    tr, rows = Truth(), []
    for pen in ("none", "firth"):
        fits = [fit_axis(simulate(4, truth=tr, seed=seed + r, n_pulses=4, taus_us=(120, 500)), ModelSpec(penalty=pen))
                for r in range(n_rep)]
        rows += _block(f"S5 tiny sample (4 subj x 2 tau x 4 pulses), penalty={pen}", fits, tr)
        sep = sum(any("separation" in x for x in f.flags) for f in fits)
        fail = sum(not f.ok for f in fits)
        rows.append(dict(scenario=f"S5 tiny sample, penalty={pen}", quantity="% fits flagged 'separation'",
                         truth=np.nan, n_ok=n_rep, mean_est=100.0 * sep / n_rep))
        rows.append(dict(scenario=f"S5 tiny sample, penalty={pen}", quantity="% fits not estimable",
                         truth=np.nan, n_ok=n_rep, mean_est=100.0 * fail / n_rep))
    return rows


# ------------------------------------------------------------------ edge cases
def edge_cases() -> pd.DataFrame:
    base = simulate(12, truth=Truth(), seed=5)
    rows = []

    def add(name, df, spec):
        try:
            f = fit_axis(df, spec)
            rows.append(dict(case=name, crashed="no", status=f.status, n_obs=f.n_obs,
                             terms=",".join(f.names), flags=" | ".join(f.flags) or "-"))
        except Exception as e:                                         # pragma: no cover
            rows.append(dict(case=name, crashed=f"YES: {e!r}", status="-", n_obs=0, terms="-", flags="-"))

    full = ModelSpec(covariates=("age", "sex", "bmi"))
    one = base[base["subject"] == "S000"]
    add("empty table", base.iloc[0:0], ModelSpec())
    add("one subject, all 'No' (like the real data)", one.assign(stimulated=0, axis="Y"), full)
    add("all pulses 'Yes'", base.assign(stimulated=1), ModelSpec())
    add("complete separation (G < 50 No, G >= 50 Yes), 1 tau, 1 subject",
        one[one["tau_us"] == 120].assign(stimulated=lambda d: (d["gradient_mTm"] >= 50).astype(int)), ModelSpec())
    add("only one sex in the data (sex covariate requested)", base[base["sex"] == "F"], full)
    add("constant BMI (BMI requested)", base.assign(bmi=22.0), full)
    add("single rise time (SR_min not identifiable)", base[base["tau_us"] == 250], full)
    add("covariates missing for 3 subjects", base.assign(age_years=lambda d: d["age_years"].where(~d["subject"].isin(["S000", "S001", "S002"]))), full)
    add("mixed model with only 2 subjects", base[base["subject"].isin(["S000", "S001"])], ModelSpec(random_intercept=True))
    add("mixed model, one subject never stimulated", pd.concat([base, one.assign(subject="S_none", stimulated=0)]),
        ModelSpec(random_intercept=True))
    add("mixed model with covariates", base, ModelSpec(random_intercept=True, covariates=("age", "sex", "bmi")))
    return pd.DataFrame(rows)


def run_all(n_rep=150, n_rep_mixed=60, seed=1000):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parts = (scenario_population(n_rep, seed) + scenario_design(n_rep, seed) + scenario_covariates(n_rep // 2, seed)
                 + scenario_mixed(n_rep_mixed, seed) + scenario_small(n_rep, seed))
    return pd.DataFrame(parts), edge_cases()
