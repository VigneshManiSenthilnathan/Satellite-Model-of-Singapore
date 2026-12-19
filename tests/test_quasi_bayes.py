"""Laplace-type quasi-Bayesian MCMC (P3.11): proposal, sampler on a known target, diagnostics."""

import numpy as np
import pytest

import estimation.quasi_bayes as qb
from estimation.irf_matching import LOWER, NAMES, UPPER, Spec, build_targets, theta_of


@pytest.fixture(scope="module")
def spec():
    return Spec()


def test_proposal_cov_floors_and_caps():
    rng = np.random.default_rng(0)
    jac = rng.normal(size=(60, len(NAMES)))
    jac[:, 0] = 0.0                                              # an unidentified direction
    C = qb.proposal_cov(jac)
    assert np.allclose(C, C.T) and np.all(np.linalg.eigvalsh(C) > 0)
    assert np.all(np.sqrt(np.diag(C)) <= qb.MAX_STEP_SHARE * (UPPER - LOWER) * (1 + 1e-9))
    np.testing.assert_allclose(np.sqrt(C[0, 0]), qb.MAX_STEP_SHARE * (UPPER[0] - LOWER[0]))


def test_sampler_recovers_a_gaussian_quasi_posterior(monkeypatch, spec):
    """With r(x) = (x - mu)/s the quasi-posterior exp(-r'r/2) is N(mu, s^2) per coordinate."""
    mu = np.clip(theta_of(spec.base), LOWER + 0.1 * (UPPER - LOWER), UPPER - 0.1 * (UPPER - LOWER))
    s = 0.01 * (UPPER - LOWER)
    monkeypatch.setattr(qb, "residuals", lambda x, *_: (x - mu) / s)
    cov = np.diag(s ** 2)
    draws, J, acc, _ = qb.run_chain(mu, cov, None, None, draws=6000, burn=2000, seed=1)
    assert 0.15 < acc < 0.4
    z = (draws - mu) / s
    assert np.abs(z.mean(axis=0)).max() < 0.35 and np.abs(z.std(axis=0) - 1).max() < 0.25
    assert np.all((draws > LOWER) & (draws < UPPER)) and np.allclose(J, ((draws - mu) / s) ** 2 @ np.ones(25))


def test_box_and_unsolved_points_are_rejected(spec):
    targets = build_targets(spec)
    x = theta_of(spec.base)
    assert np.isfinite(qb.log_quasi_post(x, spec, targets))
    out = x.copy()
    out[NAMES.index("alpha2")] = 0.5                              # wrong sign: outside the box
    assert qb.log_quasi_post(out, spec, targets) == -np.inf
    bad = x.copy()
    bad[NAMES.index("lambda1")], bad[NAMES.index("beta3")] = 0.05, 2.0
    assert qb.log_quasi_post(bad, spec, targets) == -np.inf


def test_diagnostics_flag_unmixed_chains():
    rng = np.random.default_rng(0)
    good = rng.normal(size=(4, 2000, len(NAMES)))
    d = qb.diagnostics(good)
    assert d["rhat"].max() < 1.01 and d["ess_bulk"].min() > 2000
    assert (d["q05"] < d["q50"]).all() and (d["q50"] < d["q95"]).all()
    bad = good + np.arange(4)[:, None, None]                      # chains centred apart
    assert qb.diagnostics(bad)["rhat"].min() > 1.1


def test_box_follows_the_spec_with_rho_yf():
    s = Spec(anticipated=False, secondary="band2014", extra=("rho_yf",))
    targets = build_targets(s)
    x = theta_of(s.base, s.names)
    assert len(x) == 26 and np.isfinite(qb.log_quasi_post(x, s, targets))
    out = x.copy()
    out[-1] = 1.5                                                  # rho_yf outside (0, 1)
    assert qb.log_quasi_post(out, s, targets) == -np.inf
    assert list(qb.diagnostics(np.zeros((2, 10, 26)) + np.arange(26), s.names).index) == list(s.names)
