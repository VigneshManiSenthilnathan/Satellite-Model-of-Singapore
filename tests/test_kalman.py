"""Exact-diffuse Kalman filter and Durbin-Koopman smoother against statsmodels (P2.7)."""

import numpy as np
import pytest
import statsmodels.api as sm
from statsmodels.tsa.statespace.initialization import Initialization

from model.kalman import diffuse_init, kalman_filter, kalman_smoother

PARAMS = [1.0, 0.25, 0.01]      # irregular, level, trend variances
T_LLT = np.array([[1.0, 1.0], [0.0, 1.0]])
Z_LLT = np.array([[1.0, 0.0]])


@pytest.fixture(scope="module")
def y():
    rng = np.random.default_rng(0)
    n = 80
    trend = np.cumsum(np.cumsum(rng.normal(0, 0.1, n)) + rng.normal(0, 0.5, n))
    out = trend + rng.normal(0, 1, n)
    out[[10, 11, 40]] = np.nan                                       # missing observations
    return out


def _ours(y, Q, shock_scale=None):
    f = kalman_filter(y[:, None], Z_LLT, np.zeros(1), np.diag([PARAMS[0]]), T_LLT, np.zeros(2), np.eye(2), Q,
                      np.zeros(2), np.zeros((2, 2)), np.eye(2), shock_scale=shock_scale)
    return f, kalman_smoother(f)


def _compare(res, f, s):
    n = len(f.a)
    assert f.loglike == pytest.approx(res.llf, abs=1e-9)
    assert f.nobs_diffuse == res.filter_results.nobs_diffuse
    assert np.abs(res.filtered_state.T - f.filtered).max() < 1e-9
    assert np.abs(res.predicted_state_cov.transpose(2, 0, 1)[:n] - f.P).max() < 1e-9
    assert np.abs(res.smoothed_state.T - s.states).max() < 1e-9
    assert np.abs(res.smoothed_state_cov.transpose(2, 0, 1) - s.cov).max() < 1e-9


def test_local_linear_trend_matches_statsmodels(y):
    mod = sm.tsa.UnobservedComponents(y, "local linear trend", use_exact_diffuse=True)
    res = mod.smooth(PARAMS)
    _compare(res, *_ours(y, np.diag(PARAMS[1:])))


class _LLT(sm.tsa.statespace.MLEModel):
    """Local linear trend with a time-varying state covariance (statsmodels timing: Q_t drives x_{t+1})."""

    def __init__(self, y, state_cov):
        super().__init__(y, k_states=2, k_posdef=2, initialization="diffuse")
        self["design"] = Z_LLT
        self["transition"] = T_LLT
        self["selection"] = np.eye(2)
        self["obs_cov"] = np.array([[PARAMS[0]]])
        self["state_cov"] = state_cov


def test_time_varying_shock_covariance_matches_statsmodels(y):
    n = len(y)
    scale = np.ones(n)
    scale[50:58] = [3.0, 2.5, 2.0, 1.7, 1.5, 1.3, 1.1, 1.05]        # COVID-style factors (D5)
    Q = np.diag(PARAMS[1:])
    # ours: Q_t scales e_t in x_t = T x_{t-1} + R e_t; statsmodels: state_cov[..., t-1] drives x_t
    sm_cov = np.stack([Q * scale[t + 1] ** 2 if t + 1 < n else Q for t in range(n)], axis=2)
    res = _LLT(y, sm_cov).smooth([])
    f, s = _ours(y, Q, shock_scale=scale)
    _compare(res, f, s)
    assert f.loglike != pytest.approx(_ours(y, Q)[0].loglike)


def test_stationary_initialisation():
    phi, sig2 = 0.8, 0.5
    a1, Pstar, Pinf = diffuse_init(np.array([[phi]]), np.eye(1), np.array([[sig2]]), c=np.array([0.4]))
    assert Pinf.max() == 0
    assert Pstar[0, 0] == pytest.approx(sig2 / (1 - phi**2))
    assert a1[0] == pytest.approx(0.4 / (1 - phi))


def test_diffuse_init_spans_unit_roots():
    a1, Pstar, Pinf = diffuse_init(T_LLT, np.eye(2), np.eye(2))
    assert np.allclose(Pinf, np.eye(2)) and np.allclose(Pstar, 0)


class _TwoSeries(sm.tsa.statespace.MLEModel):
    """Two series on one local linear trend plus an AR(1) term in the second: in the diffuse period the
    second observation has F_inf = 0 once the first has been processed (exercises that smoother branch)."""

    def __init__(self, y):
        super().__init__(y, k_states=3, k_posdef=3)
        self["design"] = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 1.0]])
        self["transition"] = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.6]])
        self["selection"] = np.eye(3)
        self["obs_cov"] = np.diag([0.5, 0.2])
        self["state_cov"] = np.diag([0.3, 0.02, 0.4])
        init = Initialization(3)
        init.set((0, 2), "diffuse")
        init.set((2, 3), "stationary")
        self.ssm.initialization = init


def test_two_series_with_stationary_state_matches_statsmodels():
    rng = np.random.default_rng(3)
    n = 60
    level = np.cumsum(np.cumsum(rng.normal(0, 0.15, n)) + rng.normal(0, 0.5, n))
    y2 = np.column_stack([level + rng.normal(0, 0.7, n), level + rng.normal(0, 1.0, n)])
    y2[5, 0] = np.nan
    mod = _TwoSeries(y2)
    res = mod.smooth([])
    T, Z, Q = mod["transition"], mod["design"], mod["state_cov"]
    a1, Pstar, Pinf = diffuse_init(T, np.eye(3), Q)
    assert np.allclose(Pinf, np.diag([1.0, 1.0, 0.0])) and Pstar[2, 2] == pytest.approx(0.4 / (1 - 0.36))
    f = kalman_filter(y2, Z, np.zeros(2), mod["obs_cov"], T, np.zeros(3), np.eye(3), Q, a1, Pstar, Pinf)
    assert (f.kind == 3).any()
    _compare(res, f, kalman_smoother(f))
