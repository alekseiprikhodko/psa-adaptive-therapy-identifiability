"""Tests for the three-population model used in the PSA identifiability paper."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from zhang3pop import bayes, model
from zhang3pop import inference as inf
from zhang3pop import reference_port as port

R = model.GROWTH_RATES


@pytest.fixture(scope="module")
def patient1():
    a = model.PATIENT_1
    return a, model.published_start_state(a)


class TestReferencePort:
    """The literal port must stay close to Table 1 of Zhang et al. (2017)."""

    @pytest.mark.slow
    def test_patient1_continuous_matches_published_table(self):
        res = port.run(port.PATIENT_1_ROW, "SOC")
        assert res["time_to_5pct"] == pytest.approx(3950, rel=0.02)
        assert res["time_to_90pct"] == pytest.approx(4621, rel=0.02)

    @pytest.mark.slow
    def test_patient1_adaptive_progresses_just_outside_published_window(self):
        short = port.run(port.PATIENT_1_ROW, "Adaptive")
        assert short["time_to_5pct"] == pytest.approx(8557, rel=0.02)
        assert short["time_to_90pct"] is None
        long = port.run(port.PATIENT_1_ROW, "Adaptive", max_time=20_000)
        assert 10_000 < long["time_to_90pct"] < 11_000

    def test_representative_matrices_match_table_3(self):
        np.testing.assert_allclose(port.MATRIX_COEFFICIENTS[port.PATIENT_1_ROW], model.PATIENT_1)
        np.testing.assert_allclose(port.MATRIX_COEFFICIENTS[port.PATIENT_2_ROW], model.PATIENT_2)


class TestIntegrator:
    def _lsoda(self, a, x0, on, interval):
        def rhs(t, y, flag):
            out = np.empty(4)
            model._rhs.py_func(np.maximum(y, [model.FLOOR] * 3 + [0.0]), a, R, flag, out)
            return out

        y = np.append(x0, x0.sum() / model.PHI)
        out = [y.copy()]
        for flag in on:
            y = solve_ivp(rhs, (0, interval), y, args=(bool(flag),), method="LSODA", rtol=1e-10, atol=1e-13).y[:, -1]
            y[:3] = np.maximum(y[:3], model.FLOOR)
            out.append(y.copy())
        return np.array(out)

    def test_agrees_with_lsoda_through_progression(self, patient1):
        a, x0 = patient1
        on = np.ones(18, dtype=bool)                      # continuous therapy past progression (day 432)
        ours = model.simulate_schedule(x0, a, R, on, 280.0, 1.0)
        ref = self._lsoda(a, x0, on, 280.0)
        assert np.max(np.abs(ours[:, 3] / ref[:, 3] - 1)) < 1e-5
        assert np.max(np.abs(ours[:, 2] / ref[:, 2] - 1)) < 1e-5

    def test_agrees_with_lsoda_on_adaptive_schedule(self, patient1):
        a, x0 = patient1
        _, on, _ = inf.run_policy(a, x0, 1, 24, 280.0)
        ours = model.simulate_schedule(x0, a, R, on, 280.0, 1.0)
        ref = self._lsoda(a, x0, on, 280.0)
        assert np.max(np.abs(ours[:, 3] / ref[:, 3] - 1)) < 1e-5

    def test_densities_stay_finite_and_above_floor(self, patient1):
        a, x0 = patient1
        x = x0.copy()
        x[2] = 500.0                                       # large resistant population: TP collapses to the floor
        states = model.simulate_schedule(x, a, R, np.ones(40, dtype=bool), 280.0, 1.0)
        assert np.all(np.isfinite(states))
        assert np.all(states[:, :3] >= model.FLOOR)

    def test_untreated_equilibrium_of_patient1_has_no_tminus(self):
        eq = model.untreated_equilibrium(model.PATIENT_1)
        # Closed form with T- absent: x1 = 0.8 x2 and 0.4 x1 + x2 = 1e4.
        assert eq[1] == pytest.approx(1e4 / 1.32, rel=1e-6)
        assert eq[0] == pytest.approx(0.8e4 / 1.32, rel=1e-6)
        assert eq[2] <= 1e-6


class TestPolicy:
    def test_continuous_and_adaptive_progression_times(self, patient1):
        a, x0 = patient1
        _, _, t_cont = inf.run_policy(a, x0, 0, 100, 280.0)
        _, on, t_adapt = inf.run_policy(a, x0, 1, 100, 280.0)
        assert t_cont / model.STEPS_PER_DAY == pytest.approx(432, abs=2)
        assert t_adapt / model.STEPS_PER_DAY == pytest.approx(706, abs=2)
        assert on[0] and not on[1]                         # stopped at the first visit

    def test_closed_loop_matches_open_loop_replay(self, patient1):
        a, x0 = patient1
        states, on, _ = inf.run_policy(a, x0, 1, 20, 280.0)
        replay = model.simulate_schedule(x0, a, R, on, 280.0, 1.0)
        np.testing.assert_allclose(states, replay, rtol=1e-9, atol=1e-12)

    def test_progression_time_shifts_by_ln10_over_r3_per_decade(self, patient1):
        a, x0 = patient1
        times = []
        for x3 in (1e-6, 1e-5):
            x = x0.copy()
            x[2] = x3
            times.append(inf.run_policy(a, x, 0, 100, 280.0)[2])
        assert times[0] - times[1] == pytest.approx(np.log(10) / R[2], rel=0.01)


class TestInference:
    def test_jacobian_step_independent(self, patient1):
        a, x0 = patient1
        _, on, _ = inf.run_policy(a, x0, 1, 22, 280.0)
        theta = inf.pack(a, x0)
        j1 = inf.jacobian(theta, on, 280.0, h=1e-3)
        j2 = inf.jacobian(theta, on, 280.0, h=3e-4)
        assert np.max(np.abs(j1 - j2)) < 1e-3

    def test_rho_sensitivity_is_one_and_baseline_row_is_composition(self, patient1):
        a, x0 = patient1
        theta = inf.pack(a, x0)
        jac = inf.jacobian(theta, np.ones(3, dtype=bool), 280.0)
        np.testing.assert_allclose(jac[:, 9], 1.0, atol=1e-6)
        np.testing.assert_allclose(jac[0, 6:9], x0 / x0.sum(), atol=1e-6)
        np.testing.assert_allclose(jac[0, :6], 0.0, atol=1e-9)

    def test_cramer_rao_handles_uninformed_parameters(self):
        fim = np.diag([4.0, 0.0, 1.0])
        sd = inf.cramer_rao_sd(fim)
        assert sd[0] == pytest.approx(0.5) and np.isinf(sd[1]) and sd[2] == pytest.approx(1.0)

    def test_likelihood_peaks_at_truth_on_error_free_data(self, patient1):
        a, x0 = patient1
        _, on, _ = inf.run_policy(a, x0, 1, 12, 280.0)
        theta = inf.pack(a, x0)
        obs = inf.predict_psa(theta, on, 280.0)
        best = inf.log_likelihood(theta, obs, on, 280.0, 0.1)
        shifted = theta.copy()
        shifted[2] += 0.3                                   # a21
        assert inf.log_likelihood(shifted, obs, on, 280.0, 0.1) < best - 1.0

    def test_prior_sampler_respects_bounds(self):
        draws = bayes.sample_prior(np.random.default_rng(0), 2000)
        assert np.all(draws >= bayes.LOWER - 1e-12) and np.all(draws <= bayes.UPPER + 1e-12)
        assert all(np.isfinite(bayes.log_prior(d)) for d in draws[:50])
        # Uniform(0, 1) coefficients have mean about one half.
        assert np.exp(draws[:, 0]).mean() == pytest.approx(0.5, abs=0.03)
