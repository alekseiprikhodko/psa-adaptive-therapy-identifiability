"""How well does serial PSA forecast progression in the three-population model?

A virtual patient with the published parameters of representative patient #1 is
followed with PSA every 28 days (log-normal error, CV 10%) under the adaptive
protocol and, separately, under continuous abiraterone. At a series of data
cut-offs the posterior of all ten parameters is sampled and each draw is run
forward to give the predictive distribution of time to progression.

Outputs ``results/zhang_forecast.json`` and ``results/zhang_forecast_samples.npz``.

    PYTHONPATH=src python src/experiments/33_zhang_forecast.py
"""

from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from zhang3pop import bayes  # noqa: E402
from zhang3pop import inference as inf  # noqa: E402
from zhang3pop import model  # noqa: E402

DAY = model.STEPS_PER_DAY
SIGMA = 0.10
INTERVAL = 280.0
N_VISITS = 60
N_FUTURE = 130            # ten years of further visits
N_WALKERS = 64
N_STEPS = 40_000
BURN = 10_000
THIN = 50
DATA_SEED = 20261203


def generate_patient(policy: int, seed: int) -> dict:
    """Simulate the virtual patient with decisions taken on the observed (noisy) PSA."""
    a = model.PATIENT_1
    x0 = model.published_start_state(a)
    rng = np.random.default_rng(seed)
    y = np.append(x0, x0.sum() / model.PHI)
    threshold = inf.PROGRESSION_FRACTION * x0.sum()
    obs = [y[3] * np.exp(SIGMA * rng.normal())]
    on, states, treating, t_prog = [], [y.copy()], True, None
    for k in range(N_VISITS):
        if policy == 1:
            if treating and obs[-1] <= 0.5 * obs[0]:
                treating = False
            elif (not treating) and obs[-1] >= obs[0]:
                treating = True
        on.append(treating)
        for s in range(int(INTERVAL)):
            model._advance(y, a, model.GROWTH_RATES, treating, 1, 1.0)
            if t_prog is None and y[2] >= threshold:
                t_prog = k * INTERVAL + s + 1
        states.append(y.copy())
        obs.append(y[3] * np.exp(SIGMA * rng.normal()))
    return {"a": a, "x0": x0, "obs": np.array(obs), "on": np.array(on), "states": np.array(states), "t_prog": float(t_prog)}


def forecast_noisy(theta: np.ndarray, on_recorded: np.ndarray, obs_last: float, obs0: float,
                   policy: int, rng: np.random.Generator) -> float:
    """Posterior-predictive time to progression with decisions on noisy PSA after the cut-off."""
    a, x0, rho = inf.unpack(theta)
    n = len(on_recorded)
    states = model.simulate_schedule(x0, a, model.GROWTH_RATES, np.ascontiguousarray(on_recorded, dtype=np.bool_), INTERVAL, 1.0)
    threshold = inf.PROGRESSION_FRACTION * x0.sum()
    past = np.nonzero(states[:, 2] >= threshold)[0]
    if past.size:
        return float(past[0] * INTERVAL)
    y = states[-1].copy()
    treating = bool(on_recorded[-1]) if n else True
    last_obs = obs_last
    for k in range(N_FUTURE):
        if policy == 0:
            treating = True
        elif n + k > 0 or True:
            if treating and last_obs <= 0.5 * obs0:
                treating = False
            elif (not treating) and last_obs >= obs0:
                treating = True
        x3_before = y[2]
        model._advance(y, a, model.GROWTH_RATES, treating, int(INTERVAL), 1.0)
        if y[2] >= threshold:
            # T- grows close to exponentially between visits; interpolate on the log scale.
            frac = np.log(threshold / x3_before) / np.log(y[2] / x3_before)
            return float((n + k + frac) * INTERVAL)
        last_obs = rho * y[3] * np.exp(SIGMA * rng.normal())
    return np.inf


def analyse(task: dict) -> dict:
    name, cutoff = task["name"], task["cutoff"]
    obs, on = task["obs"], task["on"]
    theta_true = task["theta_true"]
    rng = np.random.default_rng(task["seed"])
    t0 = time.time()
    if cutoff == 0:
        # Baseline PSA only fixes rho times the total burden; sample the prior directly.
        draws = bayes.sample_prior(rng, 20_000)
        total = np.exp(draws[:, 6:9]).sum(axis=1)
        draws[:, 9] = np.log(obs[0] * model.PHI / total) + SIGMA * rng.normal(size=len(draws))
        rhat = np.ones(inf.N_PARAMS)
        tau = np.zeros(inf.N_PARAMS)
        agreement = 0.0
    else:
        post = bayes.Posterior(obs[: cutoff + 1], on, INTERVAL, SIGMA)
        chains = []
        for ens in range(2):
            if ens == 0:
                init = theta_true + 0.05 * rng.normal(size=(N_WALKERS, inf.N_PARAMS))
                prior = bayes.sample_prior(rng, N_WALKERS)
                for j in (1, 3, 4, 5):
                    init[:, j] = prior[:, j]
                init[:, 8] = rng.uniform(np.log(1e-9), np.log(1e-6), N_WALKERS)
                init = np.clip(init, bayes.LOWER + 1e-6, bayes.UPPER - 1e-6)
            else:
                cand = bayes.sample_prior(rng, 60_000)
                # Put rho where the baseline is matched so that candidates are not all rejected on scale.
                cand[:, 9] = np.log(obs[0] * model.PHI / np.exp(cand[:, 6:9]).sum(axis=1))
                lp = np.array([post(c) for c in cand])
                init = cand[np.argsort(lp)[-N_WALKERS:]]
            sampler = bayes.run_emcee(post, init, N_STEPS, seed=task["seed"] + ens)
            chains.append(sampler.get_chain(discard=BURN, thin=THIN))
            if ens == 0:
                try:
                    tau = sampler.get_autocorr_time(tol=0)
                except Exception:  # noqa: BLE001
                    tau = np.full(inf.N_PARAMS, np.nan)
        both = np.concatenate(chains, axis=1)                 # (steps, 2 * walkers, dim)
        rhat = bayes.split_rhat(both)
        # Between-ensemble agreement: largest difference of posterior medians in units of pooled SD.
        m0 = np.median(chains[0].reshape(-1, inf.N_PARAMS), axis=0)
        m1 = np.median(chains[1].reshape(-1, inf.N_PARAMS), axis=0)
        agreement = float(np.max(np.abs(m0 - m1) / both.reshape(-1, inf.N_PARAMS).std(axis=0)))
        draws = both.reshape(-1, inf.N_PARAMS)
        draws = draws[rng.choice(len(draws), size=min(6000, len(draws)), replace=False)]

    res = {"name": name, "cutoff": cutoff, "cutoff_day": cutoff * INTERVAL / DAY,
           "rhat_max": float(np.max(rhat)), "rhat": np.asarray(rhat).tolist(), "tau": np.asarray(tau).tolist(),
           "ensemble_median_gap_sd": agreement,
           "param_quantiles": np.percentile(draws, [2.5, 25, 50, 75, 97.5], axis=0).T.tolist()}
    forecasts = {}
    for policy, pname in ((1, "adaptive"), (0, "continuous")):
        if name == "continuous" and policy == 1:
            continue
        ttp = np.array([forecast_noisy(th, on[:cutoff], obs[cutoff], obs[0], policy, rng) for th in draws]) / DAY
        finite = np.isfinite(ttp)
        q = np.percentile(np.where(finite, ttp, 1e9), [2.5, 10, 25, 50, 75, 90, 97.5])
        forecasts[pname] = {
            "quantiles_d": [None if v > 1e8 else float(v) for v in q],
            "p_no_progression_in_horizon": float(1 - finite.mean()),
            "p_within_56d_of_cutoff": float(np.mean(ttp <= res["cutoff_day"] + 56)),
            "p_within_365d_of_cutoff": float(np.mean(ttp <= res["cutoff_day"] + 365)),
        }
        res[f"ttp_draws_{pname}"] = ttp
    res["forecast"] = forecasts
    res["draws"] = draws
    res["seconds"] = time.time() - t0
    return res


def main() -> None:
    tasks, truth = [], {}
    for policy, name in ((1, "adaptive"), (0, "continuous")):
        pat = generate_patient(policy, DATA_SEED)
        theta_true = inf.pack(pat["a"], pat["x0"])
        n_prog = int(np.ceil(pat["t_prog"] / INTERVAL))
        restarts = (np.nonzero(np.diff(pat["on"].astype(int)) == 1)[0] + 1).tolist()
        if name == "adaptive":
            cutoffs = [0, restarts[0], restarts[1]] + [n_prog - k for k in (4, 3, 2, 1)]
        else:
            cutoffs = [0, 6] + [n_prog - k for k in (4, 3, 2, 1)]
        cutoffs = sorted(set(c for c in cutoffs if c >= 0))
        truth[name] = {"ttp_d": pat["t_prog"] / DAY, "n_prog_visit": n_prog, "restart_visits": restarts[:6],
                       "obs_over_baseline": (pat["obs"][: n_prog + 2] / pat["obs"][0]).tolist(),
                       "true_psa_over_baseline": (pat["states"][: n_prog + 2, 3] / pat["states"][0, 3]).tolist(),
                       "tminus": pat["states"][: n_prog + 2, 2].tolist(),
                       "on": pat["on"][: n_prog + 1].astype(int).tolist(), "cutoffs": cutoffs}
        for i, c in enumerate(cutoffs):
            tasks.append({"name": name, "cutoff": c, "obs": pat["obs"], "on": pat["on"], "theta_true": theta_true,
                          "seed": 1000 * (policy + 1) + i})
    print("truth:", json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ("ttp_d", "n_prog_visit", "restart_visits", "cutoffs")} for k, v in truth.items()}))

    with Pool(8) as pool:
        results = pool.map(analyse, tasks, chunksize=1)

    arrays, summary = {}, []
    for r in results:
        key = f"{r['name']}_{r['cutoff']}"
        arrays[f"{key}_draws"] = r.pop("draws")
        for pname in ("adaptive", "continuous"):
            if f"ttp_draws_{pname}" in r:
                arrays[f"{key}_ttp_{pname}"] = r.pop(f"ttp_draws_{pname}")
        summary.append(r)
        print(f"{r['name']:10s} cutoff visit {r['cutoff']:2d} (day {r['cutoff_day']:.0f}): rhat_max {r['rhat_max']:.3f}, ensemble gap {r['ensemble_median_gap_sd']:.2f} SD, "
              + "; ".join(f"{p}: median {f['quantiles_d'][3]}, 95% [{f['quantiles_d'][0]}, {f['quantiles_d'][6]}], P(none)={f['p_no_progression_in_horizon']:.2f}" for p, f in r["forecast"].items())
              + f"  ({r['seconds']:.0f} s)")
    out = {"sigma": SIGMA, "interval_d": INTERVAL / DAY, "truth": truth, "results": summary,
           "settings": {"walkers": N_WALKERS, "steps": N_STEPS, "burn": BURN, "thin": THIN, "ensembles": 2}}
    (ROOT / "results" / "zhang_forecast.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(ROOT / "results" / "zhang_forecast_samples.npz", **arrays)


if __name__ == "__main__":
    main()
