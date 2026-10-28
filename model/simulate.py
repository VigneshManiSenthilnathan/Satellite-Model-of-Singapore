"""Deterministic simulation with anticipated or unanticipated paths (plan task P2.10).

Everything is in deviations from the steady-state path (the model is linear).

- Unanticipated: each period's shocks are a surprise, x_t = T x_{t-1} + R e_t.
- Anticipated (news-shock expansion, session-3 decision): the whole shock path
  is known in period 0, x_t = T x_{t-1} + sum_{j>=0} Phi^j R e_{t+j}, computed
  backwards as a_t = R e_t + Phi a_{t+1}.

Exogenous paths ("exogenize X, endogenize RES_X"): give a target path for a
variable (NaN where it is free) and the shock that moves it; the shock values
that hit the path exactly are solved for (one linear system).

Usage:
    from model.simulate import simulate
    yf = [-1, -1, -1, -1, -0.75, -0.5, -0.25] + [0] * 33          # Chart 6.1 foreign-demand path
    simulate(sol, periods=40, exog={"YF": (yf, "RES_YF")}, anticipated=True)
"""

import numpy as np
import pandas as pd


def _paths(sol, E, anticipated, x0=None):
    """Deviation paths (periods x n) for a shock matrix E (periods x k)."""
    H, n = E.shape[0], sol.T.shape[0]
    impulses = E @ sol.R.T                                  # R e_t, periods x n
    if anticipated:
        a = np.zeros(n)
        for t in range(H - 1, -1, -1):
            a = impulses[t] + sol.Phi @ a
            impulses[t] = a
    X = np.empty((H, n))
    prev = np.zeros(n) if x0 is None else np.asarray(x0, float)
    for t in range(H):
        prev = sol.T @ prev + impulses[t]
        X[t] = prev
    return X


def simulate(sol, periods=40, shocks=None, exog=None, anticipated=True, x0=None, variables=None):
    """Deviation paths (DataFrame, t = 0..periods-1).

    shocks: DataFrame or {shock: sequence} of shock values (absolute, not in sigmas), from t = 0.
    exog:   {variable: (path, shock)}; path has NaN where the variable is left free.
    """
    if not sol.determinate:
        raise ValueError(f"model not solved ({sol.bk}: {sol.message})")
    E = np.zeros((periods, len(sol.shocks)))
    for s, values in dict(shocks or {}).items():
        v = np.asarray(values, float)[:periods]
        E[:len(v), sol.shocks.index(s)] += v

    X = _paths(sol, E, anticipated, x0)
    if exog:
        targets, unknowns = [], []                          # (row, period, value), (shock column, period)
        for var, (path, shock) in exog.items():
            path = np.full(periods, np.nan) if path is None else np.asarray(path, float)[:periods]
            path = np.concatenate([path, np.full(periods - len(path), np.nan)])
            row, col = sol.index([var])[0], sol.shocks.index(shock)
            for t in np.flatnonzero(~np.isnan(path)):
                targets.append((row, t, path[t]))
                unknowns.append((col, t))
        if len(set(unknowns)) != len(unknowns):
            raise ValueError("each exogenised variable needs its own shock")
        M = np.empty((len(targets), len(unknowns)))
        for j, (col, t) in enumerate(unknowns):
            U = np.zeros_like(E)
            U[t, col] = 1.0
            resp = _paths(sol, U, anticipated)
            M[:, j] = [resp[tt, row] for row, tt, _ in targets]
        gap = np.array([v - X[tt, row] for row, tt, v in targets])
        u = np.linalg.solve(M, gap)
        for (col, t), val in zip(unknowns, u, strict=True):
            E[t, col] += val
        X = _paths(sol, E, anticipated, x0)

    variables = variables or sol.variables[:sol.n_core]
    out = pd.DataFrame(X[:, sol.index(variables)], index=pd.RangeIndex(periods, name="t"), columns=variables)
    out.attrs["shocks"] = pd.DataFrame(E, index=out.index, columns=sol.shocks)
    return out
