"""Reproduction of the Zhang et al. (2017) simulations and their dependence on monitoring.

Outputs ``results/zhang_reproduction.json``. Run from the repository root:

    PYTHONPATH=src python src/experiments/30_zhang_reproduction.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from zhang3pop import inference as inf  # noqa: E402
from zhang3pop import model  # noqa: E402
from zhang3pop import reference_port as port  # noqa: E402

DAY = model.STEPS_PER_DAY


def main() -> None:
    out: dict = {}

    # 1. Literal port against Table 1 of the paper.
    published = {
        "patient1": {"SOC": (3950, 4621, 100.0), "Metronomic": (4556, 4950, 24.1), "Adaptive": (8557, None, 1.0)},
        "patient2": {"SOC": (323, 784, 100.0), "Metronomic": (323, 784, 24.1), "Adaptive": (323, None, 1.0)},
    }
    rows = {"patient1": port.PATIENT_1_ROW, "patient2": port.PATIENT_2_ROW}
    table = {}
    for pat, row in rows.items():
        for treatment, ref in published[pat].items():
            res = port.run(row, treatment)
            table[f"{pat}/{treatment}"] = {
                "port": [res["time_to_5pct"], res["time_to_90pct"], round(res["pct_of_soc_dose"], 2)],
                "published": list(ref),
                "first_treatment_step": res["first_treatment_time"],
            }
    out["table1"] = table

    # 2. Same code, window doubled from 10,000 to 20,000 steps.
    long = port.run(port.PATIENT_1_ROW, "Adaptive", max_time=20_000)
    starts = np.nonzero(np.diff(long["on"].astype(int)) == 1)[0] + 1
    out["extended_window_patient1_adaptive"] = {
        "time_to_5pct": long["time_to_5pct"],
        "time_to_90pct": long["time_to_90pct"],
        "first_treatment_step": long["first_treatment_time"],
        "treatment_start_steps": starts.tolist(),
        "tminus_density_at_treatment_starts": long["solution"][starts, 2].tolist(),
        "tminus_growth_factor_per_cycle": (long["solution"][starts[2:], 2] / long["solution"][starts[1:-1], 2]).tolist(),
    }
    # The same check under the settings stated in the Methods of the paper.
    variants = []
    for initial_fraction in (0.4, 0.25):
        for withdraw_fraction in (0.4, 0.5):
            v = port.run(port.PATIENT_1_ROW, "Adaptive", max_time=30_000, initial_fraction=initial_fraction,
                         withdraw_fraction=withdraw_fraction)
            variants.append({"initial_fraction": initial_fraction, "withdraw_fraction": withdraw_fraction,
                             "time_to_5pct": v["time_to_5pct"], "time_to_90pct": v["time_to_90pct"]})
    out["extended_window_variants_patient1_adaptive"] = variants
    long2 = port.run(port.PATIENT_2_ROW, "Adaptive", max_time=20_000)
    out["extended_window_patient2_adaptive"] = {"time_to_5pct": long2["time_to_5pct"], "time_to_90pct": long2["time_to_90pct"]}

    # 3. Continuous-time model: time to progression against monitoring interval.
    a = model.PATIENT_1
    x0 = model.published_start_state(a)
    out["patient1_start_state"] = x0.tolist()
    scan = {}
    for label, interval in (("0.1 d", 1.0), ("7 d", 70.0), ("14 d", 140.0), ("28 d", 280.0), ("56 d", 560.0)):
        n_visits = int(40_000 / interval)
        _, _, t_soc = inf.run_policy(a, x0, 0, n_visits, interval)
        states, on, t_at = inf.run_policy(a, x0, 1, n_visits, interval)
        starts = np.concatenate([[0], np.nonzero(np.diff(on.astype(int)) == 1)[0] + 1])
        n_prog = int(np.ceil(t_at / interval))
        scan[label] = {
            "ttp_continuous_d": t_soc / DAY,
            "ttp_adaptive_d": t_at / DAY,
            "ratio": t_at / t_soc,
            "cycle_lengths_d": (np.diff(starts) * interval / DAY).tolist()[:12],
            "on_fraction_until_progression": float(on[:n_prog].mean()),
            "treatment_restarts_before_progression": int((np.diff(on[:n_prog].astype(int)) == 1).sum()),
        }
    out["monitoring_interval_scan"] = scan

    # 4. Initial resistant density.
    ic = {}
    for x3 in (x0[2], 1e-6, 1e-3, 1.0, 10.0, 100.0):
        x = x0.copy()
        x[2] = x3
        _, _, t_soc = inf.run_policy(a, x, 0, 400, 280.0)
        _, on, t_at = inf.run_policy(a, x, 1, 400, 280.0)
        ic[f"{x3:.3g}"] = {
            "fraction": x3 / x.sum(), "ttp_continuous_d": t_soc / DAY, "ttp_adaptive_d": t_at / DAY,
            "ratio": t_at / t_soc,
            "treatment_restarts_before_progression": int((np.diff(on[: int(np.ceil(t_at / 280.0))].astype(int)) == 1).sum()),
        }
    out["initial_resistant_density_scan_28d"] = ic

    path = ROOT / "results" / "zhang_reproduction.json"
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
