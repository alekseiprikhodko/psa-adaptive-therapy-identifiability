"""Likelihood, Fisher information and forecasting for the three-population model.

Parameters are handled in natural logarithms so that Fisher information refers to
relative changes and does not depend on units:

    theta = (log a12, log a13, log a21, log a23, log a31, log a32,
             log x_T+(0), log x_TP(0), log x_T-(0), log rho)

``rho`` converts model PSA to assay units. Observations are PSA values at visits,
visit 0 being the pre-treatment baseline. The error model is log-normal with
standard deviation ``sigma`` on the log scale, optionally with an additive
component ``add_sd`` (in assay units) for the assay's lower range:

    sd(log PSA_k) = sqrt(sigma^2 + (add_sd / PSA_k)^2).

Conditional on the recorded on/off schedule the likelihood of the PSA series is
that of the open-loop model, because each treatment decision is a function of
earlier observations only.
"""

from __future__ import annotations

import numpy as np

from . import model

PARAM_NAMES = model.COEFF_NAMES + ("x1_0", "x2_0", "x3_0", "rho")
N_PARAMS = len(PARAM_NAMES)
IDX_ALPHA = np.arange(6)
IDX_ALL = np.arange(N_PARAMS)


def pack(a: np.ndarray, x0: np.ndarray, rho: float = 1.0) -> np.ndarray:
    return np.log(np.concatenate([np.asarray(a, float), np.asarray(x0, float), [rho]]))


def unpack(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    e = np.exp(theta)
    return e[:6], e[6:9], float(e[9])


def predict_psa(theta: np.ndarray, on: np.ndarray, interval: float, dt: float = 1.0,
                r: np.ndarray = model.GROWTH_RATES) -> np.ndarray:
    """PSA in assay units at visits 0..len(on) under the recorded schedule."""
    a, x0, rho = unpack(theta)
    states = model.simulate_schedule(x0, a, r, np.ascontiguousarray(on, dtype=np.bool_), interval, dt)
    return rho * states[:, 3]


def log_sd(psa: np.ndarray, sigma: float, add_sd: float = 0.0) -> np.ndarray:
    return np.sqrt(sigma**2 + (add_sd / psa) ** 2)


def jacobian(theta: np.ndarray, on: np.ndarray, interval: float, dt: float = 1.0,
             h: float = 1e-4, r: np.ndarray = model.GROWTH_RATES) -> np.ndarray:
    """d log PSA_k / d theta_j by central differences; shape (n_visits + 1, N_PARAMS)."""
    n = len(on) + 1
    jac = np.empty((n, N_PARAMS))
    for j in range(N_PARAMS):
        e = np.zeros(N_PARAMS)
        e[j] = h
        up = np.log(predict_psa(theta + e, on, interval, dt, r))
        dn = np.log(predict_psa(theta - e, on, interval, dt, r))
        jac[:, j] = (up - dn) / (2 * h)
    return jac


def fisher(jac: np.ndarray, sd: np.ndarray, free: np.ndarray, n_obs: int | None = None) -> np.ndarray:
    """Fisher information for the ``free`` parameters from the first ``n_obs`` observations."""
    n_obs = jac.shape[0] if n_obs is None else n_obs
    w = jac[:n_obs][:, free] / sd[:n_obs, None]
    return w.T @ w


def cramer_rao_sd(fim: np.ndarray, prior_precision: np.ndarray | None = None) -> np.ndarray:
    """Cramér-Rao standard deviations of the log-parameters.

    With ``prior_precision`` (diagonal) the result is the Gaussian approximation to
    posterior standard deviations. A parameter with a component along a direction
    that carries no information (relative eigenvalue below 1e-10 after scaling the
    matrix to unit diagonal) gets inf.
    """
    m = fim.copy()
    if prior_precision is not None:
        m = m + np.diag(prior_precision)
    n = m.shape[0]
    out = np.full(n, np.inf)
    diag = np.diag(m)
    active = np.nonzero(diag > 0)[0]
    if active.size == 0:
        return out
    scale = np.sqrt(diag[active])
    corr = m[np.ix_(active, active)] / np.outer(scale, scale)
    w, v = np.linalg.eigh(0.5 * (corr + corr.T))
    informed = w > 1e-10 * w[-1]
    var = ((v[:, informed] ** 2) / w[informed]).sum(axis=1)
    touches_null = (np.abs(v[:, ~informed]) > 1e-4).any(axis=1) if (~informed).any() else np.zeros(active.size, bool)
    sd = np.where(touches_null, np.inf, np.sqrt(var) / scale)
    out[active] = sd
    return out


def log_likelihood(theta: np.ndarray, psa_obs: np.ndarray, on: np.ndarray, interval: float,
                   sigma: float, add_sd: float = 0.0, dt: float = 1.0,
                   r: np.ndarray = model.GROWTH_RATES) -> float:
    """Log-likelihood of an observed PSA series (visits 0..len(on))."""
    pred = predict_psa(theta, on[: len(psa_obs) - 1], interval, dt, r)
    if not np.all(np.isfinite(pred)) or np.any(pred <= 0):
        return -np.inf
    sd = log_sd(pred, sigma, add_sd)
    z = (np.log(psa_obs) - np.log(pred)) / sd
    return float(-0.5 * np.sum(z * z) - np.sum(np.log(sd)))



NO_START = np.array([-1.0, 0.0, 0.0, 0.0])
PROGRESSION_FRACTION = 0.5


def run_policy(a, x0, policy: int, n_visits: int, interval: float, dt: float = 1.0,
               off_level: float = 0.5, on_level: float = 1.0, r=model.GROWTH_RATES,
               y_start=NO_START, on_start: bool = True):
    """Closed-loop run with decisions on model PSA. Returns (states, on, t_prog or None)."""
    states, on, t_prog = model.simulate_policy(
        np.asarray(x0, float), np.asarray(a, float), r, policy, n_visits, interval, dt,
        off_level, on_level, np.asarray(y_start, float), on_start, PROGRESSION_FRACTION)
    return states, on, (None if t_prog < 0 else float(t_prog))


def detection_visit(a, x0, on, interval: float, sigma: float, add_sd: float = 0.0,
                    threshold: float = 3.84, dt: float = 1.0) -> int | None:
    """First visit at which PSA distinguishes the patient from one without T- cells.

    The comparison trajectory has the same parameters and schedule but a T-
    population that stays at the density floor (zero growth rate). The patient is
    counted as distinguishable once the cumulative squared standardised difference
    in log PSA exceeds ``threshold`` (3.84 is the 95% point of chi-square with one
    degree of freedom). All other parameters are taken as known, so this is the
    earliest visit at which any analysis of PSA could show the resistant population.
    """
    on = np.ascontiguousarray(on, dtype=np.bool_)
    with_t = model.simulate_schedule(np.asarray(x0, float), np.asarray(a, float), model.GROWTH_RATES, on, interval, dt)[:, 3]
    x_ref = np.array([x0[0], x0[1], model.FLOOR])
    r_ref = model.GROWTH_RATES.copy()
    r_ref[2] = 0.0
    without = model.simulate_schedule(x_ref, np.asarray(a, float), r_ref, on, interval, dt)[:, 3]
    # Same baseline in assay units: both series are normalised to their own visit-0 value.
    d = np.log(with_t / with_t[0]) - np.log(without / without[0])
    sd = log_sd(with_t / with_t[0], sigma, add_sd)
    z2 = np.cumsum((d / sd) ** 2)
    hit = np.nonzero(z2 >= threshold)[0]
    return int(hit[0]) if hit.size else None
