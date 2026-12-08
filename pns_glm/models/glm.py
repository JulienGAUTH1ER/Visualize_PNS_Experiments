"""Population logistic regression with optional Firth bias reduction (numpy/scipy only)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog
from scipy.special import expit


def has_separation(X: np.ndarray, y: np.ndarray, tol: float = 1e-7) -> bool:
    """Complete or quasi-complete separation (Konis' linear-programming test)."""
    if len(y) == 0 or y.min() == y.max():
        return True
    z = 2.0 * y - 1.0
    Xs = X / np.maximum(np.abs(X).max(axis=0), 1e-12)
    A = z[:, None] * Xs                         # want A @ b >= 0 with at least one > 0
    res = linprog(c=-A.sum(axis=0), A_ub=-A, b_ub=np.zeros(len(y)),
                  bounds=[(-1, 1)] * X.shape[1], method="highs")
    return bool(res.status == 0 and -res.fun > tol)


def _loglik(X, y, beta):
    eta = X @ beta
    return float(np.sum(y * eta - np.logaddexp(0.0, eta)))


def fit_logit(X: np.ndarray, y: np.ndarray, firth: bool = True, max_iter: int = 200,
              tol: float = 1e-8):
    """Newton-Raphson (IRLS) logistic fit, optionally with Firth's penalty.

    Columns are rescaled internally (max |x|) for conditioning and the result is mapped back.
    Returns dict(beta, cov, loglik, converged, n_iter). `cov` is the inverse (penalised)
    Fisher information at the estimate.
    """
    n, k = X.shape
    scale = np.maximum(np.abs(X).max(axis=0), 1e-12)
    Xs = X / scale
    pbar = np.clip(y.mean(), 1e-3, 1 - 1e-3)
    beta = np.zeros(k)
    const = np.where(np.ptp(Xs, axis=0) < 1e-12)[0]
    if len(const):
        beta[const[0]] = np.log(pbar / (1 - pbar)) / Xs[0, const[0]]

    def pen_ll(b):
        ll = _loglik(Xs, y, b)
        if firth:
            p = expit(Xs @ b)
            I = Xs.T @ (Xs * (p * (1 - p))[:, None])
            sign, logdet = np.linalg.slogdet(I)
            ll += 0.5 * logdet if sign > 0 else -1e12
        return ll

    cur, converged, it = pen_ll(beta), False, 0
    for it in range(1, max_iter + 1):
        p = expit(Xs @ beta)
        W = p * (1 - p)
        I = Xs.T @ (Xs * W[:, None])
        try:
            Iinv = np.linalg.inv(I)
        except np.linalg.LinAlgError:
            Iinv = np.linalg.pinv(I)
        if firth:
            h = np.einsum("ij,jk,ik->i", Xs, Iinv, Xs) * W            # hat-matrix diagonal
            score = Xs.T @ (y - p + h * (0.5 - p))
        else:
            score = Xs.T @ (y - p)
        step = Iinv @ score
        m = np.abs(step).max()
        if m > 5.0:                                                    # cap very large steps
            step *= 5.0 / m
        t = 1.0
        while t > 1e-10:
            new = pen_ll(beta + t * step)
            if new >= cur - 1e-12:
                break
            t /= 2.0
        beta = beta + t * step
        done = np.abs(t * step).max() < tol
        cur = new if t > 1e-10 else cur
        if done:
            converged = True
            break

    p = expit(Xs @ beta)
    I = Xs.T @ (Xs * (p * (1 - p))[:, None])
    try:
        cov_s = np.linalg.inv(I)
    except np.linalg.LinAlgError:
        cov_s = np.linalg.pinv(I)
    D = 1.0 / scale
    return dict(beta=beta * D, cov=cov_s * np.outer(D, D), loglik=_loglik(X, y, beta * D),
                converged=converged, n_iter=it)
