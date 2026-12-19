"""Parameters, equations and the canonical linear form (P2.1, P2.2) and the steady state (P2.3)."""

import numpy as np
import pytest

from model.equations import (
    ALL_SHOCKS,
    CORE_VARIABLES,
    POLICIES,
    SHOCKS,
    VARIABLES,
    SMSParams,
    build_system,
    equations,
)
from model.linear import Var, expand, matrices, namespaces, system
from model.steady_state import core_steady_state, residuals, steady_state


@pytest.fixture(scope="module")
def p():
    return SMSParams.load()


def test_params_load_every_field_with_expected_signs(p):
    assert set(p.sigma) == set(ALL_SHOCKS) and len(SHOCKS) == 18
    assert p.sign_violations() == []
    assert p.RR_US_BAR_SS == 0.5 and p.growth_ss == 2.5          # placeholder fills calibration's null
    assert p.dot_ls_bar_ss == p.dot_lz_ss + p.PIETARF_SS - p.PIETAR_SS


def test_params_validation(p):
    with pytest.raises(ValueError, match="Q11"):
        p.replace(dot_lz_ss=0.5)
    with pytest.raises(ValueError, match="sigma missing"):
        SMSParams(**{**p.__dict__, "sigma": {"RES_Y": 1.0}})
    assert p.replace(alpha2=0.2).sign_violations() == ["alpha2 = 0.2 not < 0"]
    assert p.replace(sigma={"RES_Y": 0.5}).sigma["RES_PIE"] == p.sigma["RES_PIE"]


def test_expression_arithmetic():
    x, e = namespaces(["A", "B"], ["RES_A"])
    ex = 2 * x.A(-1) - (x.B + 3) / 2 + e.RES_A - x.A(-1)
    assert ex.terms == {("A", -1): 1.0, ("B", 0): -0.5}
    assert ex.shocks == {"RES_A": 1.0} and ex.const == -1.5
    with pytest.raises(TypeError):
        x.A * x.B


def test_expand_builds_aux_chains():
    x, _ = namespaces(["A"], [])
    sys = expand(system(["A"], [], [("a", x.A, 0.5 * x.A(-3) + 0.1 * x.A(+2))]))
    assert sys.variables == ["A", "A_L1", "A_L2", "A_F1"]
    assert sys.aux == {"A_L1": ("A", -1), "A_L2": ("A", -2), "A_F1": ("A", 1)}
    assert sys.equations[0][1].terms == {("A", 0): 1.0, ("A_L2", -1): -0.5, ("A_F1", 1): -0.1}
    H_m, H_0, H_p, _, _ = matrices(sys)
    assert H_m.shape == (4, 4) and np.count_nonzero(H_p) == 2


def test_undeclared_variable_and_unknown_policy(p):
    with pytest.raises(ValueError, match="undeclared"):
        expand(system(["A"], [], [("a", Var("A"), Var("B"))]))
    with pytest.raises(ValueError, match="policy"):
        equations(p, policy="peg")


@pytest.mark.parametrize("policy", POLICIES)
def test_system_has_37_core_equations_and_required_aux(p, policy):
    sys = build_system(p, policy)
    assert len(CORE_VARIABLES) == 37 and sys.n_core == len(VARIABLES)
    assert len(sys.equations) == len(sys.variables)
    for name in ["Y_F3", "CSI_BAR_L39", "E_CSI_L6", "PIE_L2", "LGDP_L3"]:
        assert name in sys.aux                  # Y(+4), CSI_BAR(-40), E_CSI(-7), PIE(-3), LGDP(-4)
    # PIE4(+3) appears only in the policy rule (eq 17), which the exogenous regime replaces
    assert ("PIE4_F2" in sys.aux) == (policy == "endogenous")


def test_eq14_weights_sum_to_one():
    from model.equations import E2_CSI_WEIGHTS
    assert sum(E2_CSI_WEIGHTS) == pytest.approx(1.0)


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("t", [0, 5, 80])
def test_steady_state_residuals(p, policy, t):
    sys = build_system(p, policy)
    anchors = {"LGDP_BAR": 1100.0, "LCPI": 460.0, "LS": 470.0, "LCPIF": 455.0, "CAPREQ_BAR": 6.0}
    assert np.abs(residuals(p, sys, anchors, t)).max() < 1e-10


def test_steady_state_values(p):
    ss = core_steady_state(p)
    gaps = ["Y", "CSI_GAP", "E_CSI", "E2_CSI", "UNR_GAP", "LS_GAP", "LZ_GAP", "UNR_G", "YF"]
    assert all(ss[v] == (0, 0) for v in gaps)
    assert ss["G"][0] == p.growth_ss and ss["UNR"][0] == p.unr_ss and ss["RR"][0] == p.rr_bar_ss
    assert ss["PIE"][0] == ss["PIE4"][0] == p.PIETAR_SS
    assert ss["LGDP"][1] == p.growth_ss / 4 and ss["LCPI"][1] == p.PIETAR_SS / 4
    assert ss["CSI_BAR"][0] == p.theta3                                    # CAPREQ_BAR at theta4
    sys = build_system(p)
    level, growth = steady_state(p, sys)
    i = sys.variables.index("CSI_BAR_L39")
    assert level[i] == ss["CSI_BAR"][0] and growth[i] == 0
