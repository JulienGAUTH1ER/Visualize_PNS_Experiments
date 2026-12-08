"""Mixed-effects logistic regression: random intercept per subject.

Marginal likelihood by adaptive Gauss-Hermite quadrature (numpy/scipy only), maximised with
L-BFGS-B. A weak Gaussian prior on the (scaled) fixed effects keeps estimates finite under
separation. Random intercept u_i ~ N(0, sigma^2) shifts a subject's whole threshold line.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

LOG_SIGMA_BOUNDS = (-6.0, 2.5)          # sigma in [0.0025, 12] on the logit scale


def _modes(eta0, y, sid, S, sigma, u0=None):
    """Conditional modes of the random intercepts (vectorised Newton) and curvature."""
    u = np.zeros(S) if u0 is None else u0.copy()
    for _ in range(50):
        p = expit(eta0 + u[sid])
        g = np.bincount(sid, y - p, S) - u / sigma ** 2
        h = np.bincount(sid, p * (1 - p), S) + 1.0 / sigma ** 2
        step = g / h
        u += step
        if np.abs(step).max() < 1e-9:
            break
    p = expit(eta0 + u[sid])
    h = np.bincount(sid, p * (1 - p), S) + 1.0 / sigma ** 2
    return u, h


def _neg_marginal_ll(theta, Xs, y, sid, S, z, w, prior_sd, fixed_idx):
    beta, sigma = theta[:-1], np.exp(theta[-1])
    eta0 = Xs @ beta
    u, h = _modes(eta0, y, sid, S, sigma)
    s = 1.0 / np.sqrt(h)
    K = len(z)
    logterms = np.empty((K, S))
    for k in range(K):
        uk = u + np.sqrt(2.0) * z[k] * s
        eta = eta0 + uk[sid]
        cl = np.bincount(sid, y * eta - np.logaddexp(0.0, eta), S)
        logprior = -0.5 * (uk / sigma) ** 2 - np.log(sigma) - 0.5 * np.log(2 * np.pi)
        logterms[k] = np.log(w[k]) + z[k] ** 2 + 0.5 * np.log(2.0) + np.log(s) + cl + logprior
    ll = logsumexp(logterms, axis=0).sum()
    pen = 0.5 * np.sum(beta[fixed_idx] ** 2) / prior_sd ** 2
    return -(ll) + pen


def _num_hessian(f, x, rel=1e-3):
    n = len(x)
    h = rel * (1.0 + np.abs(x))
    H = np.zeros((n, n))
    f0 = f(x)
    for i in range(n):
        ei = np.zeros(n); ei[i] = h[i]
        H[i, i] = (f(x + ei) - 2 * f0 + f(x - ei)) / h[i] ** 2
        for j in range(i + 1, n):
            ej = np.zeros(n); ej[j] = h[j]
            H[i, j] = H[j, i] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) \
                / (4 * h[i] * h[j])
    return H


def fit_mixed(X, y, subject_ids, beta0=None, n_quad=15, prior_sd=10.0):
    """Fit logit P = X beta + u_subject, u ~ N(0, sigma^2).

    Returns dict(beta, cov (fixed effects, original units), sigma, log_sigma_se, loglik,
    u (conditional modes per subject label), converged, at_boundary, hessian_ok).
    """
    labels, sid = np.unique(np.asarray(subject_ids), return_inverse=True)
    S = len(labels)
    scale = np.maximum(np.abs(X).max(axis=0), 1e-12)
    Xs = X / scale
    k = X.shape[1]
    fixed_idx = np.array([j for j in range(k) if np.ptp(Xs[:, j]) > 1e-12])   # exclude intercept
    z, w = np.polynomial.hermite.hermgauss(n_quad)
    if beta0 is None:
        beta0 = np.zeros(k)
    theta0 = np.append(np.asarray(beta0) * scale, np.log(0.5))
    f = lambda th: _neg_marginal_ll(th, Xs, y, sid, S, z, w, prior_sd, fixed_idx)
    bounds = [(-60, 60)] * k + [LOG_SIGMA_BOUNDS]
    res = minimize(f, theta0, method="L-BFGS-B", bounds=bounds, options=dict(maxiter=500, ftol=1e-12, gtol=1e-8))
    th = res.x
    at_boundary = bool(th[-1] <= LOG_SIGMA_BOUNDS[0] + 1e-3 or th[-1] >= LOG_SIGMA_BOUNDS[1] - 1e-3)

    H = _num_hessian(f, th)
    hessian_ok = True
    try:
        ev = np.linalg.eigvalsh(H)
        if ev.min() <= 1e-9:
            hessian_ok = False
        cov_th = np.linalg.inv(H) if hessian_ok else np.linalg.pinv(H)
    except np.linalg.LinAlgError:
        hessian_ok, cov_th = False, np.full_like(H, np.nan)

    D = 1.0 / scale
    beta = th[:-1] * D
    sigma = float(np.exp(th[-1]))
    cov_beta = cov_th[:-1, :-1] * np.outer(D, D)
    u, _ = _modes(Xs @ th[:-1], y, sid, S, sigma)
    return dict(beta=beta, cov=cov_beta, sigma=sigma, log_sigma_se=float(np.sqrt(max(cov_th[-1, -1], 0))),
                loglik=-(f(th) - 0.5 * np.sum(th[:-1][fixed_idx] ** 2) / prior_sd ** 2),
                u=dict(zip(labels.tolist(), u.tolist())), converged=bool(res.success),
                at_boundary=at_boundary, hessian_ok=hessian_ok)
