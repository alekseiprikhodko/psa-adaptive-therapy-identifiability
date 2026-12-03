"""Bayesian inference and forecasting for the three-population model.

Priors (independent):
  - competition coefficients a_ij ~ Uniform(0, 1), the range assumed a priori by
    Zhang et al. (2017);
  - initial T+ and TP densities ~ Uniform(0, 1.5e4) and Uniform(0, 1e4), their
    largest untreated carrying capacities;
  - initial T- density log-uniform on [1e-9, 1e3], from the density floor of the
    published code to about 10% of the tumour;
  - PSA scale rho log-uniform on [1e-4, 1e4].
The PSA error standard deviation is taken as known.
"""

from __future__ import annotations

import emcee
import numpy as np

from . import inference as inf
from . import model

LOWER = np.log(np.array([1e-3] * 6 + [1.0, 1.0, 1e-9, 1e-4]))
UPPER = np.log(np.array([1.0] * 6 + [1.5e4, 1.0e4, 1e3, 1e4]))
UNIFORM_IN_NATURAL = np.array([True] * 6 + [True, True, False, False])


def log_prior(theta: np.ndarray) -> float:
    if np.any(theta < LOWER) or np.any(theta > UPPER):
        return -np.inf
    # A uniform prior on exp(theta) has density proportional to exp(theta) in theta.
    return float(theta[UNIFORM_IN_NATURAL].sum())


def sample_prior(rng: np.random.Generator, n: int) -> np.ndarray:
    out = np.empty((n, inf.N_PARAMS))
    for j in range(inf.N_PARAMS):
        if UNIFORM_IN_NATURAL[j]:
            out[:, j] = np.log(rng.uniform(np.exp(LOWER[j]), np.exp(UPPER[j]), size=n))
        else:
            out[:, j] = rng.uniform(LOWER[j], UPPER[j], size=n)
    return out


class Posterior:
    """log posterior of theta given PSA at visits 0..n and the recorded schedule."""

    def __init__(self, psa_obs: np.ndarray, on: np.ndarray, interval: float, sigma: float,
                 add_sd: float = 0.0):
        self.psa_obs = np.asarray(psa_obs, float)
        self.on = np.ascontiguousarray(on[: len(psa_obs) - 1], dtype=np.bool_)
        self.interval = interval
        self.sigma = sigma
        self.add_sd = add_sd

    def __call__(self, theta: np.ndarray) -> float:
        lp = log_prior(theta)
        if not np.isfinite(lp):
            return -np.inf
        ll = inf.log_likelihood(theta, self.psa_obs, self.on, self.interval, self.sigma, self.add_sd)
        return lp + ll if np.isfinite(ll) else -np.inf


def run_emcee(post: Posterior, init: np.ndarray, n_steps: int, seed: int, thin: int = 1,
              progress: bool = False) -> emcee.EnsembleSampler:
    n_walkers, n_dim = init.shape
    moves = [(emcee.moves.DEMove(), 0.6), (emcee.moves.DESnookerMove(), 0.2), (emcee.moves.StretchMove(), 0.2)]
    sampler = emcee.EnsembleSampler(n_walkers, n_dim, post, moves=moves)
    state = np.random.default_rng(seed)
    np.random.seed(seed)
    sampler.run_mcmc(init, n_steps, thin_by=thin, progress=progress, skip_initial_state_check=True)
    del state
    return sampler


def split_rhat(chains: np.ndarray) -> np.ndarray:
    """Split-R-hat; chains has shape (n_steps, n_chains, n_dim)."""
    n = chains.shape[0] // 2
    parts = np.concatenate([chains[:n], chains[n: 2 * n]], axis=1)  # (n, 2*chains, dim)
    means = parts.mean(axis=0)
    variances = parts.var(axis=0, ddof=1)
    w = variances.mean(axis=0)
    b = n * means.var(axis=0, ddof=1)
    return np.sqrt(((n - 1) / n * w + b / n) / w)


def forecast(theta: np.ndarray, on_recorded: np.ndarray, interval: float, policy: int,
             n_future: int) -> float:
    """Time to progression (from time 0) if the patient follows ``policy`` after the last visit.

    Returns np.inf when no progression occurs within ``n_future`` further visits.
    Progression before the last recorded visit returns the time at which the model
    state crossed the threshold.
    """
    a, x0, _ = inf.unpack(theta)
    on_recorded = np.ascontiguousarray(on_recorded, dtype=np.bool_)
    n = len(on_recorded)
    states = model.simulate_schedule(x0, a, model.GROWTH_RATES, on_recorded, interval, 1.0)
    threshold = inf.PROGRESSION_FRACTION * x0.sum()
    past = np.nonzero(states[:, 2] >= threshold)[0]
    if past.size:
        return float(past[0] * interval)
    last_on = bool(on_recorded[-1]) if n else True
    _, _, t_prog = model.simulate_policy(x0, a, model.GROWTH_RATES, policy, n_future, interval, 1.0,
                                         0.5, 1.0, states[-1].copy(), last_on, inf.PROGRESSION_FRACTION)
    return np.inf if t_prog < 0 else n * interval + float(t_prog)
