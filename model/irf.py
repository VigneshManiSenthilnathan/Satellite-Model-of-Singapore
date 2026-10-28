"""Impulse responses to one-sigma shocks (plan task P2.8).

Responses are deviations from the steady-state path in the model's own units,
which are those of the MAS charts: 100*ln levels (LGDP, LCPI, LS, LZ, ...) give
% deviation from baseline; rates, gaps and growth rates give percentage-point
differences. h = 0 is the impact quarter.

Usage:
    from model.irf import irf, irfs
    sol = solve(SMSParams.load())
    irf(sol, "RES_Y")                       # DataFrame, h = 0..40, one column per model variable
    irfs(sol)                               # {shock: DataFrame} for the 18 RES_* shocks
"""

import numpy as np
import pandas as pd

from model.equations import CORE_VARIABLES, FOREIGN_VARIABLES, SHOCKS

HORIZON = 40

# 100*ln levels (and their trends): responses are % deviations from baseline.
LEVELS = ("LGDP_BAR", "LGDP", "LS_BAR", "LS", "LS_E", "LZ_BAR", "LZ", "LCPI", "LCPIF")
UNITS = {v: ("% deviation" if v in LEVELS else "pp difference") for v in CORE_VARIABLES + FOREIGN_VARIABLES}


def _require(sol):
    if not sol.determinate:
        raise ValueError(f"model not solved ({sol.bk}: {sol.message})")


def irfs(sol, shocks=SHOCKS, horizon=HORIZON, variables=None):
    """{shock: DataFrame (h x variables)} for one-sigma shocks; all core + foreign variables by default."""
    _require(sol)
    variables = variables or sol.variables[:sol.n_core]
    rows, cols = sol.index(variables), [sol.shocks.index(s) for s in shocks]
    X = sol.R[:, cols] * sol.sigma[cols]                    # n x k, impact of one-sigma shocks
    out = np.empty((horizon + 1, len(variables), len(shocks)))
    for h in range(horizon + 1):
        out[h] = X[rows]
        X = sol.T @ X
    index = pd.RangeIndex(horizon + 1, name="h")
    return {s: pd.DataFrame(out[:, :, j], index=index, columns=variables) for j, s in enumerate(shocks)}


def irf(sol, shock, horizon=HORIZON, variables=None):
    """One-sigma impulse response to a single shock."""
    return irfs(sol, [shock], horizon, variables)[shock]


def to_long(responses):
    """{shock: DataFrame} -> long frame (shock, h, variable, value) for saving."""
    frames = [df.stack().rename("value").reset_index().assign(shock=s) for s, df in responses.items()]
    long = pd.concat(frames, ignore_index=True).rename(columns={"level_1": "variable"})
    return long[["shock", "h", "variable", "value"]]
