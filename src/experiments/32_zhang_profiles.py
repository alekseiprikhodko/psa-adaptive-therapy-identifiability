"""Profile likelihoods for the three-population model from serial PSA.

Error-free PSA from the published representative patient #1 under the adaptive
protocol (28-day visits) is cut off at four points in the patient's course. For
each cut-off and each profiled parameter the deviance is minimised over the other
nine parameters within the prior bounds of ``zhang3pop.bayes``. With error-free
data the deviance is zero at the true value, and values of the parameter with
deviance below 3.84 form the 95% likelihood-based confidence interval expected
for 10% log-normal PSA error.

Outputs ``results/zhang_profiles.json``.

    PYTHONPATH=src python src/experiments/32_zhang_profiles.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from zhang3pop import bayes  # noqa: E402
from zhang3pop import inference as inf  # noqa: E402
from zhang3pop import model  # noqa: E402

SIGMA = 0.10
INTERVAL = 280.0
N_STARTS = 6
PROFILED = {
    "a12": np.geomspace(0.05, 1.0, 14),
    "a21": np.geomspace(0.05, 1.0, 14),
    "a31": np.geomspace(0.02, 1.0, 14),
    "a32": np.geomspace(0.02, 1.0, 14),
    "x3_0": np.geomspace(1e-9, 1e3, 25),
}


def profile_point(j: int, value: float, theta_true: np.ndarray, log_obs: np.ndarray, on: np.ndarray,
                  rng: np.random.Generator) -> float:
    free = np.array([k for k in range(inf.N_PARAMS) if k != j])
    lo, hi = bayes.LOWER[free], bayes.UPPER[free]

    def residuals(z: np.ndarray) -> np.ndarray:
        theta = np.empty(inf.N_PARAMS)
        theta[free] = z
        theta[j] = np.log(value)
        pred = inf.predict_psa(theta, on, INTERVAL)
        if not np.all(np.isfinite(pred)) or np.any(pred <= 0):
            return np.full(len(log_obs), 1e3)
        return (np.log(pred) - log_obs) / SIGMA

    best = np.inf
    for s in range(N_STARTS):
        if s == 0:
            z0 = theta_true[free].copy()
        else:
            z0 = theta_true[free] + rng.normal(scale=0.3, size=free.size)
            prior = bayes.sample_prior(rng, 1)[0]
            for k in (1, 3, 4, 5, 8):            # parameters PSA barely constrains: start anywhere in the prior
                if k != j:
                    z0[np.nonzero(free == k)[0][0]] = prior[k]
        z0 = np.clip(z0, lo + 1e-9, hi - 1e-9)
        fit = least_squares(residuals, z0, bounds=(lo, hi), method="trf", x_scale=1.0, diff_step=1e-4, max_nfev=400)
        best = min(best, 2.0 * fit.cost)
    return float(best)


def main() -> None:
    a = model.PATIENT_1
    x0 = model.published_start_state(a)
    theta_true = inf.pack(a, x0)
    states, on, t_prog = inf.run_policy(a, x0, 1, 40, INTERVAL)
    n_prog = int(np.ceil(t_prog / INTERVAL))
    restarts = np.nonzero(np.diff(on.astype(int)) == 1)[0] + 1
    cutoffs = [int(restarts[0]), int(restarts[1]), n_prog - 2, n_prog]
    out = {"sigma": SIGMA, "ttp_d": t_prog / model.STEPS_PER_DAY, "cutoff_visits": cutoffs,
           "truth": dict(zip(inf.PARAM_NAMES, np.exp(theta_true).tolist())), "profiles": {}}
    rng = np.random.default_rng(7)
    for cutoff in cutoffs:
        log_obs = np.log(states[: cutoff + 1, 3])
        on_c = on[:cutoff]
        for name, grid in PROFILED.items():
            j = inf.PARAM_NAMES.index(name)
            dev = [profile_point(j, v, theta_true, log_obs, on_c, rng) for v in grid]
            out["profiles"][f"{name}@{cutoff}"] = {"grid": grid.tolist(), "deviance": dev}
            inside = grid[np.array(dev) < 3.84]
            print(f"cut-off visit {cutoff:2d}  {name:5s} truth {np.exp(theta_true[j]):.3g}  95% interval on grid: "
                  f"[{inside.min():.3g}, {inside.max():.3g}]  max deviance {max(dev):.1f}", flush=True)
    (ROOT / "results" / "zhang_profiles.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
