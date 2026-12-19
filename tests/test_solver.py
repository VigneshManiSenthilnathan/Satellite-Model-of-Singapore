"""Klein solver (P2.4): BK flags and unit roots, the 3-equation NK cross-check (P2.5), the SMS solution."""

import numpy as np
import pytest

from model.equations import POLICIES, SMSParams, build_system
from model.linear import matrices, namespaces, system
from model.solver import DETERMINATE, EXPLOSIVE, INDETERMINATE, klein, solve


def _nk(phi_pi=1.5, phi_x=0.125, beta=0.99, kappa=0.1, sigma=1.0, rho_g=0.7, rho_u=0.5):
    """Textbook NK model (Gali 2015 ch. 3) with AR(1) demand and cost-push shocks, no rate smoothing."""
    x, e = namespaces(["X", "PI", "I", "G", "U"], ["EG", "EU"])
    eqs = [
        ("IS", x.X, x.X(+1) - (x.I - x.PI(+1)) / sigma + x.G),
        ("PC", x.PI, beta * x.PI(+1) + kappa * x.X + x.U),
        ("TR", x.I, phi_pi * x.PI + phi_x * x.X),
        ("G", x.G, rho_g * x.G(-1) + e.EG),
        ("U", x.U, rho_u * x.U(-1) + e.EU),
    ]
    return matrices(system(["X", "PI", "I", "G", "U"], ["EG", "EU"], eqs))


def _nk_closed_form(rho, demand, phi_pi=1.5, phi_x=0.125, beta=0.99, kappa=0.1, sigma=1.0):
    """Method of undetermined coefficients: x = b*s, pi = a*s for an AR(1) shock s with persistence rho."""
    # (1-rho) b = -(phi_pi a + phi_x b - rho a)/sigma + [demand];  (1 - beta rho) a = kappa b + [cost push]
    A = np.array([[(1 - rho) + phi_x / sigma, (phi_pi - rho) / sigma], [-kappa, 1 - beta * rho]])
    b, a = np.linalg.solve(A, [1.0, 0.0] if demand else [0.0, 1.0])
    return b, a


def test_nk_matches_closed_form():
    H_m, H_0, H_p, G, _ = _nk()
    k = klein(H_m, H_0, H_p, G)
    assert k.bk == DETERMINATE
    for col, rho, demand in [(3, 0.7, True), (4, 0.5, False)]:      # columns of G and U in T
        b, a = _nk_closed_form(rho, demand)
        assert k.T[0, col] == pytest.approx(rho * b, abs=1e-10)    # x_t = b (rho s_{t-1} + e_t)
        assert k.T[1, col] == pytest.approx(rho * a, abs=1e-10)
        assert k.R[0, col - 3] == pytest.approx(b, abs=1e-10)
        assert k.R[1, col - 3] == pytest.approx(a, abs=1e-10)
        assert k.R[2, col - 3] == pytest.approx(1.5 * a + 0.125 * b, abs=1e-10)


def test_matrix_quadratic_holds():
    H_m, H_0, H_p, G, _ = _nk()
    k = klein(H_m, H_0, H_p, G)
    assert np.abs(H_p @ k.T @ k.T + H_0 @ k.T + H_m).max() < 1e-10


def test_bk_flags():
    H_m, H_0, H_p, G, _ = _nk(phi_pi=0.5)                           # violates the Taylor principle
    assert klein(H_m, H_0, H_p, G).bk == INDETERMINATE
    x, e = namespaces(["Z"], ["E"])
    for coef, flag in [(1.1, EXPLOSIVE), (1.0, DETERMINATE), (1.0 + 1e-7, DETERMINATE), (0.9, DETERMINATE)]:
        H_m, H_0, H_p, G, _ = matrices(system(["Z"], ["E"], [("Z", x.Z, coef * x.Z(-1) + e.E)]))
        assert klein(H_m, H_0, H_p, G).bk == flag, coef            # unit roots within 1 + 1e-6 are stable
    # purely forward explosive root on a jump variable: unique bounded solution exists
    H_m, H_0, H_p, G, _ = matrices(system(["Z"], ["E"], [("Z", x.Z, 0.5 * x.Z(+1) + e.E)]))
    assert klein(H_m, H_0, H_p, G).bk == DETERMINATE


@pytest.fixture(scope="module")
def p():
    return SMSParams.load()


@pytest.mark.parametrize("policy", POLICIES)
def test_sms_determinate_with_unit_roots(p, policy):
    sol = solve(p, policy)
    assert sol.bk == DETERMINATE, sol.message
    eig = np.linalg.eigvals(sol.T)
    n_unit = int(np.sum(np.abs(np.abs(eig) - 1) < 1e-6))
    # LGDP_BAR, LS_BAR, LZ_BAR, LCPIF, CAPREQ_BAR; under exogenous policy LS is a random walk too
    assert n_unit == (5 if policy == "endogenous" else 6)
    assert np.abs(eig).max() < 1 + 1e-6
    H_m, H_0, H_p, _, _ = matrices(build_system(p, policy))
    assert np.abs(H_p @ sol.T @ sol.T + H_0 @ sol.T + H_m).max() < 1e-8


def test_sms_levels_constant_reproduces_steady_state_path(p):
    sol = solve(p)
    assert np.abs(sol.ss_growth - sol.T @ sol.ss_growth).max() < 1e-10    # growth lies in the unit-root space
    x = sol.ss_level
    for _ in range(1, 50):
        x = sol.c + sol.T @ x
    assert np.abs(x - (sol.ss_level + 49 * sol.ss_growth)).max() < 1e-8


def test_explosive_parameters_are_flagged(p):
    sol = solve(p.replace(lambda1=0.3, beta3=0.3))        # backward PC + strong real-rate channel
    assert sol.bk == EXPLOSIVE and sol.T is None
