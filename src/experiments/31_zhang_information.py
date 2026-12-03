"""Fisher information about the three-population model in serial PSA.

Computes, for the published representative patient #1 under continuous and
adaptive abiraterone with PSA at 4-week visits:
  - sensitivities of log PSA to each log-parameter at every visit;
  - Cramér-Rao standard deviations as visits accumulate;
  - the first visit at which PSA can show the resistant population at all, and
    the resulting lead time before progression, across noise levels, visit
    intervals, initial resistant densities and competition matrices.

Outputs ``results/zhang_information.json``.

    PYTHONPATH=src python src/experiments/31_zhang_information.py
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
SIGMA = 0.10
HORIZON = 60_000.0  # time units (6000 days)


def lead_time(a, x0, policy, interval, sigma, add_sd_frac=0.0):
    n_visits = int(HORIZON / interval)
    states, on, t_prog = inf.run_policy(a, x0, policy, n_visits, interval)
    if t_prog is None:
        return {"ttp_d": None, "detect_d": None, "lead_d": None}
    n_prog = int(np.ceil(t_prog / interval))
    add_sd = add_sd_frac * 1.0  # series are normalised to baseline inside detection_visit
    k = inf.detection_visit(a, x0, on[: n_prog + 2], interval, sigma, add_sd)
    restarts = int((np.diff(on[:n_prog].astype(int)) == 1).sum())
    if k is None:
        return {"ttp_d": t_prog / DAY, "detect_d": None, "lead_d": None, "restarts": restarts}
    return {"ttp_d": t_prog / DAY, "detect_d": k * interval / DAY, "lead_d": (t_prog - k * interval) / DAY, "restarts": restarts}


def main() -> None:
    out: dict = {"sigma": SIGMA, "param_names": list(inf.PARAM_NAMES)}
    a = model.PATIENT_1
    x0 = model.published_start_state(a)
    theta = inf.pack(a, x0)
    interval = 280.0

    for policy, name in ((1, "adaptive"), (0, "continuous")):
        states, on, t_prog = inf.run_policy(a, x0, policy, 40, interval)
        n_prog = int(np.ceil(t_prog / interval))
        n_keep = n_prog + 1                     # visits 0..n_prog (the first visit after progression)
        on_k = on[: n_keep - 1]
        psa = states[:n_keep, 3]
        jac = inf.jacobian(theta, on_k, interval, h=1e-3)
        sd = inf.log_sd(psa, SIGMA)
        crb = {"alpha_only": [], "all": []}
        for n in range(1, n_keep + 1):
            crb["alpha_only"].append(inf.cramer_rao_sd(inf.fisher(jac, sd, inf.IDX_ALPHA, n)).tolist())
            crb["all"].append(inf.cramer_rao_sd(inf.fisher(jac, sd, inf.IDX_ALL, n)).tolist())
        f_all = inf.fisher(jac, sd, inf.IDX_ALL)
        w, v = np.linalg.eigh(f_all)
        out[name] = {
            "ttp_d": t_prog / DAY, "visit_days": (np.arange(n_keep) * interval / DAY).tolist(),
            "on": on_k.astype(int).tolist(), "psa_over_baseline": (psa / psa[0]).tolist(),
            "populations": states[:n_keep, :3].tolist(),
            "jacobian": jac.tolist(), "crb_sd": crb,
            "fim_eigenvalues_all": w[::-1].tolist(), "fim_eigenvectors_all": v[:, ::-1].tolist(),
            "detection_visit": inf.detection_visit(a, x0, on_k, interval, SIGMA),
        }

    # Lead time before progression at which PSA first shows the resistant population.
    grid = []
    for policy, name in ((0, "continuous"), (1, "adaptive")):
        for visit_days in (7, 14, 28):
            for sigma in (0.05, 0.10, 0.20):
                res = lead_time(a, x0, policy, visit_days * DAY, sigma)
                grid.append({"policy": name, "visit_days": visit_days, "sigma": sigma, "x3_0": float(x0[2]), **res})
    for policy, name in ((0, "continuous"), (1, "adaptive")):
        for x3 in (1e-6, 1e-3, 1.0):
            x = x0.copy()
            x[2] = x3
            res = lead_time(a, x, policy, 280.0, SIGMA)
            grid.append({"policy": name, "visit_days": 28, "sigma": SIGMA, "x3_0": x3, **res})
        res = lead_time(a, x0, policy, 280.0, SIGMA, add_sd_frac=0.005)
        grid.append({"policy": name, "visit_days": 28, "sigma": SIGMA, "x3_0": float(x0[2]), "assay_floor_frac": 0.005, **res})
    out["lead_time_grid"] = grid

    # The twelve published competition matrices in which T- is absent before treatment.
    matrices = []
    for row, coeffs in enumerate(port.MATRIX_COEFFICIENTS):
        eq = model.untreated_equilibrium(coeffs)
        if eq[2] > 1e-6:
            continue
        xs = model.published_start_state(coeffs)
        entry = {"row": row + 1, "coefficients": coeffs.tolist(), "start_state": xs.tolist()}
        for policy, name in ((0, "continuous"), (1, "adaptive")):
            entry[name] = lead_time(coeffs, xs, policy, 280.0, SIGMA)
        matrices.append(entry)
    out["matrices_without_tminus"] = matrices

    (ROOT / "results" / "zhang_information.json").write_text(json.dumps(out, indent=1))

    np.set_printoptions(linewidth=200, precision=3, suppress=True)
    for name in ("adaptive", "continuous"):
        d = out[name]
        print(f"\n{name}: TTP {d['ttp_d']:.0f} d, detection at visit {d['detection_visit']} (day {d['detection_visit'] * 28})")
        print(" CRB SD (all 10 unknown) at last visit:", dict(zip(inf.PARAM_NAMES, np.round(d["crb_sd"]["all"][-1], 3))))
        print(" CRB SD (alpha only)     at last visit:", dict(zip(model.COEFF_NAMES, np.round(d["crb_sd"]["alpha_only"][-1], 3))))
        print(" eigenvalues:", np.array(d["fim_eigenvalues_all"]))
    print("\nlead-time grid")
    for g in grid:
        print(" ", g)
    print("\nmatrices")
    for mrow in matrices:
        print(" ", mrow["row"], mrow["coefficients"], "cont:", mrow["continuous"], "adapt:", mrow["adaptive"])


if __name__ == "__main__":
    main()
