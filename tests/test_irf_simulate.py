"""IRF engine (P2.8), policy switch (P2.9), deterministic simulation (P2.10) and the smoke run (P2.11)."""

import time

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.linalg import spsolve

from analysis.verification import check_benchmarks, check_return_to_baseline
from model.equations import SHOCKS, SMSParams, build_system
from model.irf import UNITS, irf, irfs, to_long
from model.linear import matrices
from model.simulate import simulate
from model.solver import solve


@pytest.fixture(scope="module")
def p():
    return SMSParams.load()


@pytest.fixture(scope="module")
def sol(p):
    return solve(p)


@pytest.fixture(scope="module")
def sol_exo(p):
    return solve(p, "exogenous")


def test_irf_impact_is_one_sigma_column_of_R(sol):
    r = irf(sol, "RES_Y")
    assert list(r.index) == list(range(41)) and r.index.name == "h"
    k = sol.shocks.index("RES_Y")
    assert np.allclose(r.loc[0], sol.R[sol.index(r.columns), k] * sol.params.sigma["RES_Y"])
    assert np.allclose(r.loc[3], (np.linalg.matrix_power(sol.T, 3) @ sol.R[:, k])[sol.index(r.columns)]
                       * sol.params.sigma["RES_Y"])
    assert UNITS["LGDP"] == "% deviation" and UNITS["RS"] == "pp difference"


def test_all_18_irfs_under_one_second(p):
    start = time.perf_counter()
    r = irfs(solve(p))
    elapsed = time.perf_counter() - start
    assert set(r) == set(SHOCKS) and elapsed < 1.0, elapsed
    long = to_long(r)
    assert len(long) == 18 * 41 * r["RES_Y"].shape[1]


def test_identities_hold_along_irfs(sol):
    r = irf(sol, "RES_PIE")
    assert np.allclose(r.Y, r.LGDP - r.LGDP_BAR)
    assert np.allclose(r.LZ, r.LS - r.LCPIF + r.LCPI)
    assert np.allclose(r.PIE.iloc[1:], 4 * r.LCPI.diff().iloc[1:])
    assert np.allclose(r.UNR, r.UNR_BAR + r.UNR_GAP)


def test_unsolved_model_is_refused(p):
    with pytest.raises(ValueError, match="explosive"):
        irf(solve(p.replace(lambda1=0.3, beta3=0.3)), "RES_Y")


# --- P2.9 policy switch -------------------------------------------------------------------------------

def test_exogenous_policy_keeps_snneer_on_baseline(sol_exo):
    r = irfs(sol_exo)
    for shock, df in r.items():
        if shock not in ("RES_DOT_LS",):
            assert np.abs(df.LS).max() < 1e-10 and np.abs(df.DOT_LS).max() < 1e-10, shock


def test_exogenous_policy_equals_endogenous_with_ls_exogenised(sol, sol_exo):
    """Replacing eq 17 == keeping eq 17 and solving for the anticipated RES_DOT_LS path that holds LS."""
    H, shock = 160, "RES_Y"
    size = sol.params.sigma[shock]
    via_shocks = simulate(sol, periods=H, shocks={shock: [size]}, exog={"LS": (np.zeros(H), "RES_DOT_LS")})
    replaced = irf(sol_exo, shock, horizon=H - 1)
    assert np.abs(via_shocks.LS).max() < 1e-9
    cols = ["Y", "LCPI", "PIE4", "UNR", "RS", "LZ"]
    assert np.abs(via_shocks[cols].iloc[:40].to_numpy() - replaced[cols].iloc[:40].to_numpy()).max() < 1e-6


# --- P2.10 deterministic simulation -------------------------------------------------------------------

def test_unanticipated_simulation_equals_irf(sol):
    s = simulate(sol, periods=41, shocks={"RES_Y": [sol.params.sigma["RES_Y"]]}, anticipated=False)
    assert np.allclose(s.to_numpy(), irf(sol, "RES_Y").to_numpy())


def _stacked_time(p, policy, shocks, H):
    """Perfect-foresight path with x_{-1} = 0 and terminal condition x_H = T x_{H-1} (sparse solve)."""
    sol = solve(p, policy)
    H_m, H_0, H_p, G, _ = matrices(build_system(p, policy))
    n = H_0.shape[0]
    blocks = [[None] * H for _ in range(H)]
    for t in range(H):
        blocks[t][t] = sparse.csr_matrix(H_0 + (H_p @ sol.T if t == H - 1 else 0))
        if t > 0:
            blocks[t][t - 1] = sparse.csr_matrix(H_m)
        if t < H - 1:
            blocks[t][t + 1] = sparse.csr_matrix(H_p)
    E = np.zeros((H, len(sol.shocks)))
    for s, v in shocks.items():
        E[:len(v), sol.shocks.index(s)] = v
    rhs = -(E @ G.T).ravel()
    return spsolve(sparse.bmat(blocks, format="csc"), rhs).reshape(H, n), sol


def test_anticipated_simulation_matches_stacked_time(p):
    yf = [0, 0, 0, -1.0, -1.0, -0.5]                      # foreign-demand news, hitting from t = 3
    shocks = {"RES_YF": yf, "RES_PIE": [0.0, 0.5]}
    X, sol = _stacked_time(p, "endogenous", shocks, H=120)
    sim = simulate(sol, periods=120, shocks=shocks, anticipated=True, variables=sol.variables)
    assert np.abs(sim.to_numpy()[:60] - X[:60]).max() < 1e-8


def test_anticipation_matters_and_exogenised_path_is_hit(sol):
    path = [-1.0] * 4 + [-0.75, -0.5, -0.25] + [0.0] * 33                 # Chart 6.1 foreign-GDP path
    ant = simulate(sol, periods=40, exog={"YF": (path, "RES_YF")}, anticipated=True)
    una = simulate(sol, periods=40, exog={"YF": (path, "RES_YF")}, anticipated=False)
    for s in (ant, una):
        assert np.allclose(s.YF, path, atol=1e-10)
        assert s.Y[:4].max() < 0 and s.LCPI[:8].min() < 0
    assert not np.allclose(ant.Y, una.Y)
    assert ant.attrs["shocks"]["RES_YF"].abs().sum() > 0


def test_exogenise_validation(sol):
    with pytest.raises(ValueError, match="own shock"):
        simulate(sol, periods=10, exog={"YF": ([0.0] * 10, "RES_YF"), "LS": ([0.0] * 10, "RES_YF")})


# --- P2.11 smoke run with placeholder parameters ------------------------------------------------------

def test_placeholder_irfs_match_benchmark_signs(sol):
    failed = [name for name, ok in check_benchmarks(irfs(sol)) if not ok]
    assert failed == []


@pytest.mark.parametrize("policy", ["endogenous", "exogenous"])
def test_placeholder_irfs_return_to_baseline(p, policy):
    s = solve(p, policy)
    failed = [x for x in check_return_to_baseline(s) if not x[1]]
    assert failed == []
