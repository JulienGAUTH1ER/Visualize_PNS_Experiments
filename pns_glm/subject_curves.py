"""Individual PNS curve of ONE subject at ONE rise time, from his/her own 0/1 pulses.

Model: logit P(stim) = k * (G - G50), k > 0  (a psychometric function of the gradient only).
Estimation: maximum likelihood when the 0/1 data overlap; Firth-penalised likelihood only when
they are completely separated (ML does not exist). Never crashes.
Interval on G50: profile of the same likelihood (more reliable than a Wald interval with ~10 adaptive pulses).
When the data cannot pin G50 down (no stimulation, all stimulation, complete separation, one
gradient level) the status and the bracket are reported instead of a made-up number.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit

from .models.glm import fit_logit, has_separation

STATUSES = ("ok", "separated", "no_stimulation", "all_stimulation", "single_level", "slope_not_positive",
            "too_few_pulses")


def _pen_ll(g, y, k, g50, firth=True):
    """Firth-penalised log-likelihood (Jeffreys penalty in the (b0, bG) parametrisation,
    b0 = -k*G50, bG = k): the same objective as fit_logit(firth=True)."""
    eta = k * (g - g50)
    p = expit(eta)
    X = np.column_stack([np.ones(len(g)), g])
    I = X.T @ (X * (p * (1 - p))[:, None])
    sign, logdet = np.linalg.slogdet(I)
    ll = float(np.sum(y * eta - np.logaddexp(0.0, eta)))
    return ll + (0.5 * logdet if sign > 0 else -1e12) if firth else ll


def _profile_ll(g, y, g50, firth=True):
    """Max over k in [1e-3, 10] of the (penalised if firth) log-likelihood at a fixed G50."""
    nll = lambda lk: -_pen_ll(g, y, np.exp(lk), g50, firth)
    r = minimize_scalar(nll, bounds=(np.log(1e-3), np.log(10.0)), method="bounded",
                        options=dict(xatol=1e-4))
    return -r.fun


def fit_session(g, y, level=0.95, n_grid=240, with_ci=True) -> dict:
    """One subject x axis x rise time. Returns a dict (never raises)."""
    g, y = np.asarray(g, float), np.asarray(y, float)
    m = np.isfinite(g) & np.isfinite(y)
    g, y = g[m], y[m]
    out = dict(status="ok", n_pulses=len(y), n_stim=int(y.sum()) if len(y) else 0, g_min=np.nan, g_max=np.nan,
               G50=np.nan, G50_lo=np.nan, G50_hi=np.nan, G50_se=np.nan, steepness=np.nan,
               b0=np.nan, bG=np.nan, cov00=np.nan, cov01=np.nan, cov11=np.nan,
               bracket_lo=np.nan, bracket_hi=np.nan, note="")
    if len(y) == 0:
        out.update(status="too_few_pulses", note="no pulse")
        return out
    out["g_min"], out["g_max"] = float(g.min()), float(g.max())
    if y.sum() == 0:
        out.update(status="no_stimulation", bracket_lo=out["g_max"],
                   note=f"no stimulation up to {out['g_max']:g} mT/m: G50 > {out['g_max']:g} (censored)")
        return out
    if y.sum() == len(y):
        out.update(status="all_stimulation", bracket_hi=out["g_min"],
                   note=f"stimulation at every level: G50 < {out['g_min']:g} mT/m (censored)")
        return out
    if np.ptp(g) < 1e-9:
        out.update(status="single_level", note="a single gradient level: slope and G50 not identifiable")
        return out
    out["bracket_lo"] = float(g[y == 0].max())            # highest level without stimulation
    out["bracket_hi"] = float(g[y == 1].min())            # lowest level with stimulation

    X = np.column_stack([np.ones(len(g)), g])
    sep = has_separation(X, y)
    # Maximum likelihood exists and is finite when the data overlap: use it (standard LR interval).
    # Firth's penalty is used only where ML does not exist (separation).
    fit = fit_logit(X, y, firth=sep)
    b0, bG = fit["beta"]
    out.update(b0=float(b0), bG=float(bG), steepness=float(bG), cov00=float(fit["cov"][0, 0]),
               cov01=float(fit["cov"][0, 1]), cov11=float(fit["cov"][1, 1]))
    if not fit["converged"]:
        out["note"] += "optimiser did not converge; "
    if bG <= 0:
        out.update(status="slope_not_positive", note=out["note"] + "fitted slope <= 0: G50 undefined")
        return out
    out["G50"] = float(-b0 / bG)
    grad = np.array([-1.0 / bG, b0 / bG ** 2])
    out["G50_se"] = float(np.sqrt(max(grad @ fit["cov"] @ grad, 0.0)))
    if sep:
        out["status"] = "separated"
        out["note"] += (f"complete separation: G50 only known to lie in [{out['bracket_lo']:g}, "
                        f"{out['bracket_hi']:g}] mT/m; the point estimate comes from the Firth penalty"
                        + ("" if out["bracket_lo"] <= out["G50"] <= out["bracket_hi"]
                           else " and falls outside that bracket") + "; ")

    if not with_ci:
        return out.copy()
    # ---- profile-likelihood interval on G50
    span = max(out["g_max"] - out["g_min"], 1.0)
    grid = np.linspace(out["g_min"] - 0.25 * span, out["g_max"] + 0.25 * span, n_grid)
    ll = np.array([_profile_ll(g, y, c, firth=sep) for c in grid])
    crit = 0.5 * {0.9: 2.706, 0.95: 3.841, 0.99: 6.635}.get(round(level, 2), 3.841)
    inside = np.where(ll >= ll.max() - crit)[0]
    lo, hi = grid[inside[0]], grid[inside[-1]]
    out["G50_lo"] = float(lo) if inside[0] > 0 else np.nan
    out["G50_hi"] = float(hi) if inside[-1] < n_grid - 1 else np.nan
    if np.isnan(out["G50_lo"]) or np.isnan(out["G50_hi"]):
        out["note"] += "interval open on one side (data do not bound G50 well); "
    return out.copy()


def psychometric(row, g_grid, level=0.95) -> pd.DataFrame:
    """P(stim) on a gradient grid with a delta-method band on the logit, from a fit_session result."""
    g = np.asarray(g_grid, float)
    nan = np.full(len(g), np.nan)
    if not np.isfinite(row.get("bG", np.nan)) or row["bG"] <= 0:
        return pd.DataFrame(dict(gradient_mTm=g, p=nan, lo=nan, hi=nan))
    from scipy import stats
    z = stats.norm.ppf(0.5 + level / 2)
    eta = row["b0"] + row["bG"] * g
    var = row["cov00"] + 2 * g * row["cov01"] + g ** 2 * row["cov11"]
    se = np.sqrt(np.clip(var, 0, None))
    return pd.DataFrame(dict(gradient_mTm=g, p=expit(eta), lo=expit(eta - z * se), hi=expit(eta + z * se)))


def fit_all_sessions(pulses: pd.DataFrame, level=0.95, with_ci=True) -> pd.DataFrame:
    """One row per (subject, axis, rise time) with the individual G50, interval and diagnostics.
    Also adds the adaptive algorithm's last running estimate (diagnostic comparison only)."""
    rows = []
    for (subj, axis, tau_us), d in pulses.groupby(["subject", "axis", "tau_us"]):
        r = fit_session(d["gradient_mTm"], d["stimulated"], level, with_ci=with_ci)
        last = d.sort_values(["session_date", "pulse"]).iloc[-1] if "session_date" in d else d.iloc[-1]
        r.update(subject=subj, axis=axis, tau_us=tau_us, tau_ms=tau_us / 1000.0,
                 n_sessions=int(d["file"].nunique()) if "file" in d else 1,
                 algo_threshold_mTm=float(last["est_threshold"]) if "est_threshold" in d and
                 pd.notna(last["est_threshold"]) else np.nan)
        rows.append(r)
    cols = ["subject", "axis", "tau_us", "tau_ms", "n_sessions", "n_pulses", "n_stim", "status", "G50", "G50_lo",
            "G50_hi", "G50_se", "steepness", "slope_mTm", "bracket_lo", "bracket_hi", "algo_threshold_mTm", "g_min", "g_max",
            "b0", "bG", "cov00", "cov01", "cov11", "note"]
    tab = pd.DataFrame(rows)
    if tab.empty:
        return pd.DataFrame(columns=cols)
    # experiment-GUI parametrisation: sigmoid scale in mT/m (= 1 / steepness)
    tab["slope_mTm"] = np.where(tab["steepness"] > 0, 1.0 / tab["steepness"], np.nan)
    return tab[cols]
