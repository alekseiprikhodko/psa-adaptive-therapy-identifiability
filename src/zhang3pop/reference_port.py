"""Line-by-line Python port of the simulation published with Zhang et al. (2017).

Source: Abiraterone_Main.m in
https://github.com/cunninghamjj/Integrating-evolutionary-dynamics-into-treatment-of-mCRPC
(explicit Euler, unit time step, density floor 1e-9). Used only to check that we
reproduce the numbers in Table 1 of the paper; the analysis uses ``model.py``.
"""

from __future__ import annotations

import numpy as np

# Rows of ``matrixCoefficients`` in the published code: (a12, a13, a21, a23, a31, a32).
MATRIX_COEFFICIENTS = np.array([
    [0.7, 0.9, 0.4, 0.6, 0.5, 0.8], [0.7, 0.8, 0.4, 0.6, 0.5, 0.9], [0.6, 0.9, 0.4, 0.8, 0.5, 0.7],
    [0.6, 0.9, 0.4, 0.7, 0.5, 0.8], [0.6, 0.8, 0.4, 0.7, 0.5, 0.9], [0.7, 0.9, 0.4, 0.5, 0.6, 0.8],
    [0.7, 0.8, 0.4, 0.5, 0.6, 0.9], [0.6, 0.9, 0.4, 0.5, 0.7, 0.8], [0.6, 0.8, 0.4, 0.5, 0.7, 0.9],
    [0.6, 0.7, 0.4, 0.5, 0.8, 0.9], [0.5, 0.9, 0.4, 0.8, 0.6, 0.7], [0.5, 0.9, 0.4, 0.7, 0.6, 0.8],
    [0.5, 0.8, 0.4, 0.7, 0.6, 0.9], [0.5, 0.9, 0.4, 0.6, 0.7, 0.8], [0.5, 0.8, 0.4, 0.6, 0.7, 0.9],
    [0.5, 0.7, 0.4, 0.6, 0.8, 0.9], [0.4, 0.9, 0.5, 0.8, 0.6, 0.7], [0.4, 0.9, 0.5, 0.7, 0.6, 0.8],
    [0.4, 0.8, 0.5, 0.7, 0.6, 0.9], [0.4, 0.9, 0.5, 0.6, 0.7, 0.8], [0.4, 0.8, 0.5, 0.6, 0.7, 0.9],
    [0.4, 0.7, 0.5, 0.6, 0.8, 0.9],
])
PATIENT_1_ROW = 6  # matrixIndex = 7 in the 1-based MATLAB code
PATIENT_2_ROW = 4  # matrixIndex = 5
GROWTH_RATES = np.array([0.27726, 0.34657, 0.66542]) * 0.01
SIGMA_PSA = 0.5
FLOOR = 1e-9


def _step(y: np.ndarray, a: np.ndarray, r: np.ndarray, on: bool) -> np.ndarray:
    k1 = y[1] * (0.5 if on else 1.5)
    k2 = 100.0 if on else 10000.0
    k3 = 10000.0
    d = np.empty(4)
    d[0] = y[0] * r[0] * (1 - (y[0] + a[0] * y[1] + a[1] * y[2]) / k1)
    d[1] = y[1] * r[1] * (1 - (a[2] * y[0] + y[1] + a[3] * y[2]) / k2)
    d[2] = y[2] * r[2] * (1 - (a[4] * y[0] + a[5] * y[1] + y[2]) / k3)
    d[3] = y[0] + y[1] + y[2] - SIGMA_PSA * y[3]
    return y + d


def ess(a: np.ndarray, n_steps: int = 100_000) -> np.ndarray:
    """ESSAnalysis.m: unit growth rates, long run, floor applied at the end."""
    y = np.array([100.0, 100.0, 100.0, 0.0])
    r = np.ones(3)
    for _ in range(n_steps - 1):
        y = _step(y, a, r, on=False)
    return np.maximum(y, FLOOR)


def run(row: int, treatment: str, max_time: int = 10_000, initial_fraction: float = 0.4,
        withdraw_fraction: float = 0.4) -> dict:
    """Abiraterone_Main.m for one coefficient row and one treatment type.

    The defaults are the values in the published code: the tumour starts at 40% of
    its untreated equilibrium, and adaptive therapy is withdrawn when PSA falls to
    0.8 / 2 = 40% of the PSA at the first dose. The Methods of the paper state 25%
    and 50%; both can be set here.
    """
    a = MATRIX_COEFFICIENTS[row]
    r = GROWTH_RATES
    ess_state = ess(a)
    y0 = ess_state * initial_fraction
    psa_zenith = ess_state[3] * 0.8
    psa_nadir = psa_zenith * withdraw_fraction

    y = y0.copy()
    first = 0
    while y[3] < psa_zenith:
        first += 1
        y = _step(y, a, r, on=False)

    flag = np.zeros(max_time + 1, dtype=bool)  # 1-based indexing as in MATLAB
    if treatment == "SOC":
        flag[first:] = True
    elif treatment == "Metronomic":
        flag[first:first + 801] = True
        for c in range(11):
            s = first + 2000 + c * 1000
            flag[s:min(s + 201, max_time + 1)] = True

    y = y0.copy()
    sol = np.empty((max_time, 4))
    sol[0] = y
    for time in range(2, max_time + 1):
        if treatment == "Adaptive":
            if y[3] > psa_zenith:
                flag[time] = True
            elif y[3] < psa_nadir:
                flag[time] = False
            else:
                flag[time] = flag[time - 1]
        y = _step(y, a, r, on=bool(flag[time]))
        y = np.maximum(y, FLOOR)
        sol[time - 1] = y

    freq = sol[:, 2] / sol[:, :3].sum(axis=1) * 100
    def first_above(level: float) -> int | None:
        idx = np.nonzero(freq > level)[0]
        return int(idx[0]) + 1 if idx.size else None

    soc_dose = max_time - first + 1
    return {
        "first_treatment_time": first,
        "time_to_5pct": first_above(5.0),
        "time_to_90pct": first_above(90.0),
        "pct_of_soc_dose": 100.0 * flag[1:].sum() / soc_dose,
        "solution": sol,
        "on": flag[1:],
        "ess": ess_state,
    }


if __name__ == "__main__":
    published = {
        (1, "SOC"): (3950, 4621, "100%"), (1, "Metronomic"): (4556, 4950, "24.1%"), (1, "Adaptive"): (8557, None, "1.0%"),
        (2, "SOC"): (323, 784, "100%"), (2, "Metronomic"): (323, 784, "24.1%"), (2, "Adaptive"): (323, None, "<1.0%"),
    }
    for (patient, treatment), ref in published.items():
        out = run(PATIENT_1_ROW if patient == 1 else PATIENT_2_ROW, treatment)
        print(f"patient #{patient} {treatment:10s} first_tx={out['first_treatment_time']:5d}  "
              f"5%: {out['time_to_5pct']}  90%: {out['time_to_90pct']}  dose: {out['pct_of_soc_dose']:.1f}%   | Table 1: {ref}")
