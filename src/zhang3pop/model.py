"""Three-population Lotka-Volterra model of abiraterone therapy (Zhang et al. 2017).

Cell types: T+ (androgen dependent), TP (testosterone producing), T- (androgen
independent). State vector y = (x_T+, x_TP, x_T-, PSA).

    dx_i/dt = r_i x_i (1 - sum_j a_ij x_j / K_i)
    dPSA/dt = sum_i x_i - phi * PSA

Carrying capacities: K_T+ = mu * x_TP with mu = 1.5 off abiraterone and 0.5 on;
K_TP = 10^4 off and 10^2 on; K_T- = 10^4.

Time is measured in the time step of the published simulation code. The paper
states growth rates of 10% of the cell-line rates per day and the code uses 1%
per step, so one step is 0.1 day; ``STEPS_PER_DAY`` records that conversion.

The integrator is fixed-step classical Runge-Kutta, compiled with numba. The step
is small against the fastest rate in the system (r_TP * x_TP / K_TP on treatment,
about 0.3 per time unit); ``tests/test_zhang3pop.py`` checks it against LSODA.
As in the published code, densities are not allowed to fall below 1e-9.
"""

from __future__ import annotations

import numpy as np
from numba import njit

STEPS_PER_DAY = 10.0
GROWTH_RATES = np.array([0.27726, 0.34657, 0.66542]) * 0.01  # per time unit
PHI = 0.5                                                    # PSA decay per time unit
K_TP_OFF, K_TP_ON, K_TMINUS = 1.0e4, 1.0e2, 1.0e4
MU_OFF, MU_ON = 1.5, 0.5
FLOOR = 1.0e-9  # density floor of the published code ("keep a small density of any cell type")

# Off-diagonal competition coefficients, in the order used by the published code.
COEFF_NAMES = ("a12", "a13", "a21", "a23", "a31", "a32")
PATIENT_1 = np.array([0.7, 0.8, 0.4, 0.5, 0.6, 0.9])  # Table 3, representative patient #1
PATIENT_2 = np.array([0.6, 0.8, 0.4, 0.7, 0.5, 0.9])  # Table 3, representative patient #2


@njit(cache=True)
def _rhs(y, a, r, on, out):
    x1, x2, x3 = y[0], y[1], y[2]
    if on:
        k1 = MU_ON * max(x2, FLOOR)
        k2 = K_TP_ON
    else:
        k1 = MU_OFF * max(x2, FLOOR)
        k2 = K_TP_OFF
    out[0] = r[0] * x1 * (1.0 - (x1 + a[0] * x2 + a[1] * x3) / k1)
    out[1] = r[1] * x2 * (1.0 - (a[2] * x1 + x2 + a[3] * x3) / k2)
    out[2] = r[2] * x3 * (1.0 - (a[4] * x1 + a[5] * x2 + x3) / K_TMINUS)
    out[3] = x1 + x2 + x3 - PHI * y[3]
    # A population sitting on the density floor cannot decline further.
    for i in range(3):
        if y[i] <= FLOOR and out[i] < 0.0:
            out[i] = 0.0


@njit(cache=True)
def _rk4(y, a, r, on, n_steps, h, k1, k2, k3, k4, tmp):
    for _ in range(n_steps):
        _rhs(y, a, r, on, k1)
        for i in range(4):
            tmp[i] = y[i] + 0.5 * h * k1[i]
        for i in range(3):
            if tmp[i] < FLOOR:
                tmp[i] = FLOOR
        _rhs(tmp, a, r, on, k2)
        for i in range(4):
            tmp[i] = y[i] + 0.5 * h * k2[i]
        for i in range(3):
            if tmp[i] < FLOOR:
                tmp[i] = FLOOR
        _rhs(tmp, a, r, on, k3)
        for i in range(4):
            tmp[i] = y[i] + h * k3[i]
        for i in range(3):
            if tmp[i] < FLOOR:
                tmp[i] = FLOOR
        _rhs(tmp, a, r, on, k4)
        for i in range(4):
            y[i] += h * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) / 6.0
        for i in range(3):
            if y[i] < FLOOR:
                y[i] = FLOOR


@njit(cache=True)
def _advance(y, a, r, on, n_steps, dt):
    """Advance y in place by n_steps steps of size dt under constant treatment.

    Each step is one classical Runge-Kutta step, subdivided when the fastest
    per-capita rate exceeds 0.25 / dt. Subdivision is needed only when TP has
    collapsed, where the T+ equation (carrying capacity proportional to TP)
    becomes stiff.
    """
    k1 = np.empty(4)
    k2 = np.empty(4)
    k3 = np.empty(4)
    k4 = np.empty(4)
    tmp = np.empty(4)
    for _ in range(n_steps):
        _rhs(y, a, r, on, k1)
        rate = 0.0
        for i in range(3):
            q = abs(k1[i]) / y[i]
            if q > rate:
                rate = q
        n_sub = int(np.ceil(rate * dt / 0.25))
        if n_sub < 1:
            n_sub = 1
        elif n_sub > 200000:
            n_sub = 200000
        _rk4(y, a, r, on, n_sub, dt / n_sub, k1, k2, k3, k4, tmp)


@njit(cache=True)
def simulate_schedule(x0, a, r, on, interval, dt):
    """Open-loop simulation under a recorded on/off schedule.

    Args:
        x0: initial densities (x_T+, x_TP, x_T-) at the first visit (time 0).
        a: six off-diagonal competition coefficients (a12, a13, a21, a23, a31, a32).
        r: three growth rates.
        on: boolean array; on[k] is the treatment between visit k and visit k+1.
        interval: time between visits.
        dt: integration step; interval / dt must be an integer.

    Returns:
        (len(on) + 1, 4) array of states at the visits, PSA in the last column.
    """
    n = on.shape[0]
    out = np.empty((n + 1, 4))
    y = np.empty(4)
    y[0], y[1], y[2] = x0[0], x0[1], x0[2]
    y[3] = (x0[0] + x0[1] + x0[2]) / PHI
    out[0] = y
    n_steps = int(round(interval / dt))
    for k in range(n):
        _advance(y, a, r, on[k], n_steps, dt)
        out[k + 1] = y
    return out


@njit(cache=True)
def simulate_policy(x0, a, r, policy, n_visits, interval, dt, off_level, on_level,
                    y_start, on_start, progression_fraction):
    """Closed-loop simulation with decisions taken at visits.

    policy 0: continuous abiraterone. policy 1: the trial rule, treatment is stopped
    at a visit where PSA <= off_level * baseline and restarted at a visit where
    PSA >= on_level * baseline.

    Baseline PSA is (sum x0) / PHI, the value at time 0. To continue a patient whose
    history is already observed, pass the current state in ``y_start`` (length 4,
    y_start[0] >= 0) and the current treatment status in ``on_start``; otherwise
    pass y_start[0] < 0 and the run starts at x0 on treatment.

    Progression is the first time, checked at every integration step, at which T-
    cells alone produce PSA above ``progression_fraction`` of baseline, that is
    x_T- / PHI >= progression_fraction * baseline. From then on abiraterone cannot
    bring PSA below that level.

    Returns:
        states: (n_visits + 1, 4) states at visits.
        on: (n_visits,) treatment given after each visit.
        t_prog: time of progression measured from the start of this run, or -1.
    """
    states = np.empty((n_visits + 1, 4))
    on = np.zeros(n_visits, dtype=np.bool_)
    baseline = (x0[0] + x0[1] + x0[2]) / PHI
    y = np.empty(4)
    if y_start[0] < 0:
        y[0], y[1], y[2] = x0[0], x0[1], x0[2]
        y[3] = baseline
        treating = True
    else:
        for i in range(4):
            y[i] = y_start[i]
        treating = on_start
    states[0] = y
    n_steps = int(round(interval / dt))
    threshold = progression_fraction * baseline * PHI
    t_prog = -1.0
    for k in range(n_visits):
        if policy == 0:
            treating = True
        else:
            if treating and y[3] <= off_level * baseline:
                treating = False
            elif (not treating) and y[3] >= on_level * baseline:
                treating = True
        on[k] = treating
        if t_prog < 0:
            for s in range(n_steps):
                _advance(y, a, r, treating, 1, dt)
                if y[2] >= threshold:
                    t_prog = k * interval + (s + 1) * dt
                    _advance(y, a, r, treating, n_steps - s - 1, dt)
                    break
        else:
            _advance(y, a, r, treating, n_steps, dt)
        states[k + 1] = y
    return states, on, t_prog


def untreated_equilibrium(a: np.ndarray, t_end: float = 2.0e5, dt: float = 1.0) -> np.ndarray:
    """Untreated steady state reached from (100, 100, 100), as in the published ESSAnalysis.m."""
    y = np.array([100.0, 100.0, 100.0, 0.0])
    _advance(y, np.asarray(a, float), np.ones(3) * 0.05, False, int(t_end / dt), dt)
    return y


def published_start_state(a: np.ndarray, initial_fraction: float = 0.4, trigger: float = 0.8,
                          floor: float = FLOOR, dt: float = 0.5) -> np.ndarray:
    """Densities at the first abiraterone dose under the published initialisation.

    The tumour starts at ``initial_fraction`` of the untreated equilibrium (with the
    code's density floor) and grows untreated until PSA reaches ``trigger`` times the
    equilibrium PSA. Returns (x_T+, x_TP, x_T-) at that moment.
    """
    a = np.asarray(a, float)
    eq = np.maximum(untreated_equilibrium(a), floor)
    y = eq * initial_fraction
    target = trigger * eq[3]
    while y[3] < target:
        _advance(y, a, GROWTH_RATES, False, 1, dt)
        y[:3] = np.maximum(y[:3], floor)
    return y[:3].copy()
