"""Rational-expectations solution by Klein (2000) (plan task P2.4).

Input: H_m x_{t-1} + H_0 x_t + H_p E_t x_{t+1} + G e_t = 0 (deviations from
the steady state). With b = the variables that appear lagged and
w_t = [x^b_{t-1}; x_t], the model is Klein's A E_t w_{t+1} = B w_t:

    [0  H_p] E w_{t+1} = -[H_m^b  H_0] w_t        (model rows)
    [I  0  ]   w_{t+1} =  [0      S_b] w_t        (x^b_t = S_b x_t)

``scipy.linalg.ordqz`` puts the stable generalised eigenvalues first, with
|lambda| < 1 + 1e-6 counted as stable so unit roots (the level trends) go with
the predetermined block. Blanchard-Kahn: the number of stable roots must equal
the number of predetermined variables n_b, and Z11 must be invertible.

Output: x_t = T x_{t-1} + R e_t, and for anticipated shocks
x_t = T x_{t-1} + sum_j Phi^j R e_{t+j|t} with Phi = -(H_p T + H_0)^{-1} H_p.

``solve(p, policy)`` adds the levels constant c = xbar_1 - T xbar_0 from the
analytic steady-state path, so x_t = c + T x_{t-1} + R e_t holds in levels.
"""

from dataclasses import dataclass

import numpy as np
from scipy import linalg

from model.equations import build_system
from model.linear import matrices
from model.steady_state import steady_state

UNIT_ROOT_TOL = 1e-6
DETERMINATE, INDETERMINATE, EXPLOSIVE = "determinate", "indeterminate", "explosive"


@dataclass
class KleinSolution:
    T: np.ndarray            # n x n
    R: np.ndarray            # n x k
    Phi: np.ndarray          # n x n, anticipated-shock propagator
    bk: str                  # determinate / indeterminate / explosive
    message: str
    eigenvalues: np.ndarray  # generalised eigenvalues (moduli may be inf), stable first
    n_predetermined: int
    n_stable: int


def klein(H_m, H_0, H_p, G, tol=UNIT_ROOT_TOL):
    """Solve the linear RE model; T, R, Phi are None unless bk == 'determinate'."""
    n = H_0.shape[0]
    b = np.flatnonzero(np.any(H_m != 0, axis=0))
    nb = len(b)
    A = np.block([[np.zeros((n, nb)), H_p], [np.eye(nb), np.zeros((nb, n))]])
    B = np.block([[-H_m[:, b], -H_0], [np.zeros((nb, nb)), np.eye(n)[b]]])

    # ordqz(B, A): eigenvalues alpha/beta solve B v = mu A v, i.e. w_{t+1} = mu w_t.
    scale = max(np.abs(A).max(), np.abs(B).max())
    BB, AA, alpha, beta, _, Z = linalg.ordqz(
        B, A, sort=lambda a, c: np.abs(a) < (1 + tol) * np.abs(c), output="complex")
    with np.errstate(divide="ignore", invalid="ignore"):
        eig = alpha / beta
    singular = (np.abs(alpha) < 1e-11 * scale) & (np.abs(beta) < 1e-11 * scale)
    ns = int(np.sum(np.abs(alpha) < (1 + tol) * np.abs(beta)))

    def fail(flag, msg):
        return KleinSolution(None, None, None, flag, msg, eig, nb, ns)

    if singular.any():
        return fail(INDETERMINATE, "singular pencil (0/0 eigenvalue): equations are not independent")
    if ns > nb:
        return fail(INDETERMINATE, f"{ns} stable roots for {nb} predetermined variables")
    if ns < nb:
        return fail(EXPLOSIVE, f"{ns} stable roots for {nb} predetermined variables")
    Z11, Z21 = Z[:nb, :nb], Z[nb:, :nb]
    if nb and np.linalg.cond(Z11) > 1e12:
        return fail(INDETERMINATE, "rank condition fails: Z11 is singular")

    F = np.linalg.solve(Z11.T, Z21.T).T                 # x_t = F x^b_{t-1}
    if F.size and np.abs(F.imag).max() > 1e-8:
        return fail(INDETERMINATE, "complex solution")
    T = np.zeros((n, n))
    T[:, b] = F.real
    M = H_p @ T + H_0
    R = -np.linalg.solve(M, G)
    Phi = -np.linalg.solve(M, H_p)
    return KleinSolution(T, R, Phi, DETERMINATE, "ok", eig, nb, ns)


@dataclass
class Solution:
    """Solved SMS: x_t = c + T x_{t-1} + R e_t in levels (variables and shocks in model order)."""

    params: object
    policy: str
    variables: list
    shocks: list
    n_core: int
    T: np.ndarray
    R: np.ndarray
    Phi: np.ndarray
    c: np.ndarray
    ss_level: np.ndarray     # steady-state path at t = 0
    ss_growth: np.ndarray    # per quarter
    bk: str
    message: str
    eigenvalues: np.ndarray

    @property
    def determinate(self):
        return self.bk == DETERMINATE

    def index(self, names):
        pos = {v: i for i, v in enumerate(self.variables)}
        return [pos[v] for v in names]

    @property
    def sigma(self):
        return np.array([self.params.sigma[s] for s in self.shocks])


def solve(p, policy="endogenous", anchors=None, tol=UNIT_ROOT_TOL):
    """Build, solve and attach the steady state. Check .bk before using T and R."""
    sys = build_system(p, policy)
    H_m, H_0, H_p, G, _ = matrices(sys)
    k = klein(H_m, H_0, H_p, G, tol)
    level, growth = steady_state(p, sys, anchors)
    c = None if k.T is None else level + growth - k.T @ level
    return Solution(p, policy, sys.variables, sys.shocks, sys.n_core, k.T, k.R, k.Phi, c,
                    level, growth, k.bk, k.message, k.eigenvalues)
