"""Linear equations and the canonical RE matrices (plan task P2.2).

Equations are written with small expression objects, close to the README
notation::

    x.Y(-1), x.PIE4(+3), x.CSI_BAR(-40)       # variable at a lag or lead
    e.RES_Y                                   # shock (current period only)
    ("10 Y", x.Y, p.beta1 * x.Y(-1) + ... + e.RES_Y)

``expand`` replaces leads and lags beyond one period with chains of auxiliary
variables (``X_L1`` = X(-1), ``X_Lj`` = X_L(j-1)(-1); ``X_F1`` = E X(+1),
``X_Fj`` = E X_F(j-1)(+1)), so every equation involves only t-1, t and t+1.
``matrices`` then gives

    H_m x_{t-1} + H_0 x_t + H_p E_t x_{t+1} + G e_t + d = 0

which the solver turns into Klein's form A E_t w_{t+1} = B w_t (model.solver).
"""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np


class Expr:
    """Linear combination of variables at lags/leads, shocks and a constant."""

    def __init__(self, terms=None, shocks=None, const=0.0):
        self.terms = dict(terms or {})     # (name, lag) -> coefficient; lag < 0 lag, > 0 lead
        self.shocks = dict(shocks or {})   # shock name -> coefficient
        self.const = float(const)

    @staticmethod
    def _lift(other):
        return other if isinstance(other, Expr) else Expr(const=other)

    def __add__(self, other):
        other = self._lift(other)
        terms, shocks = dict(self.terms), dict(self.shocks)
        for k, c in other.terms.items():
            terms[k] = terms.get(k, 0.0) + c
        for k, c in other.shocks.items():
            shocks[k] = shocks.get(k, 0.0) + c
        return Expr(terms, shocks, self.const + other.const)

    __radd__ = __add__

    def __mul__(self, scalar):
        if isinstance(scalar, Expr):
            raise TypeError("the model is linear: only scalar * expression is allowed")
        return Expr({k: c * scalar for k, c in self.terms.items()},
                    {k: c * scalar for k, c in self.shocks.items()}, self.const * scalar)

    __rmul__ = __mul__

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-self._lift(other))

    def __rsub__(self, other):
        return self._lift(other) + (-self)

    def __truediv__(self, scalar):
        return self * (1.0 / scalar)


class Var(Expr):
    """A model variable at t; call it with a lag (< 0) or lead (> 0)."""

    def __init__(self, name):
        super().__init__({(name, 0): 1.0})
        self.name = name

    def __call__(self, lag):
        return Expr({(self.name, int(lag)): 1.0})


def namespaces(variables, shocks):
    """(x, e): attribute access to Var objects and shock expressions."""
    x = SimpleNamespace(**{v: Var(v) for v in variables})
    e = SimpleNamespace(**{s: Expr(shocks={s: 1.0}) for s in shocks})
    return x, e


@dataclass
class System:
    """Equations (label, residual = lhs - rhs) over an ordered variable and shock list."""

    variables: list
    shocks: list
    equations: list          # [(label, Expr)]
    n_core: int              # first n_core variables are the model's own; the rest are auxiliaries
    aux: dict                # aux name -> (base variable, signed offset): X_L2 -> (X, -2), X_F3 -> (X, +3)


def system(variables, shocks, equations):
    """Build a System from (label, lhs, rhs) triples."""
    eqs = [(label, lhs - rhs) for label, lhs, rhs in equations]
    return System(list(variables), list(shocks), eqs, len(variables), {})


def expand(sys):
    """Replace |lead|/|lag| > 1 with auxiliary chains; returns a new System."""
    variables, aux, extra = list(sys.variables), {}, []

    def chain(name, k):
        """Name of the variable whose (+/-1) shift equals name at offset k (|k| >= 2)."""
        tag, step = ("L", -1) if k < 0 else ("F", 1)
        for j in range(1, abs(k)):
            a = f"{name}_{tag}{j}"
            if a not in aux:
                prev = name if j == 1 else f"{name}_{tag}{j - 1}"
                aux[a] = (name, step * j)
                variables.append(a)
                extra.append((f"aux {a}", Expr({(a, 0): 1.0, (prev, step): -1.0})))
        return f"{name}_{tag}{abs(k) - 1}", step

    eqs = []
    for label, ex in sys.equations:
        terms = {}
        for (name, k), c in ex.terms.items():
            key = (name, k) if abs(k) <= 1 else chain(name, k)
            terms[key] = terms.get(key, 0.0) + c
        eqs.append((label, Expr(terms, ex.shocks, ex.const)))
    unknown = {n for _, ex in eqs for n, _ in ex.terms} - set(variables)
    if unknown:
        raise ValueError(f"equations use undeclared variables: {sorted(unknown)}")
    return System(variables, list(sys.shocks), eqs + extra, sys.n_core, aux)


def matrices(sys):
    """(H_m, H_0, H_p, G, d) for H_m x_{t-1} + H_0 x_t + H_p E x_{t+1} + G e + d = 0."""
    n, k = len(sys.variables), len(sys.shocks)
    if len(sys.equations) != n:
        raise ValueError(f"{len(sys.equations)} equations for {n} variables")
    col = {v: i for i, v in enumerate(sys.variables)}
    scol = {s: i for i, s in enumerate(sys.shocks)}
    H = {-1: np.zeros((n, n)), 0: np.zeros((n, n)), 1: np.zeros((n, n))}
    G, d = np.zeros((n, k)), np.zeros(n)
    for i, (label, ex) in enumerate(sys.equations):
        for (name, lag), c in ex.terms.items():
            if abs(lag) > 1:
                raise ValueError(f"{label}: {name}({lag:+d}) — call expand() first")
            H[lag][i, col[name]] += c
        for s, c in ex.shocks.items():
            if s not in scol:
                raise ValueError(f"{label}: unknown shock {s}")
            G[i, scol[s]] += c
        d[i] = ex.const
    return H[-1], H[0], H[1], G, d
