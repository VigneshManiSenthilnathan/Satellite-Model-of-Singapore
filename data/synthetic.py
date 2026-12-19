"""Synthetic quarterly panel simulated from the solved SMS (plan tasks P0.7, Phase 2).

The panel is a draw from the model itself at the placeholder parameters
(config/placeholder_params.yaml), so tests can check that the Kalman filter
recovers the simulated states and, from Phase 4, that estimation recovers the
parameters. Same columns, index and units as the real panel (see data.panel).

- Levels are anchored to Singapore-like magnitudes (GDP ~ S$60bn a quarter,
  price indices ~ 100) at the start of a 20-quarter burn-in.
- Shocks are N(0, sigma^2) for every RES_* except RES_CAPREQ_BAR, which is zero
  apart from one +0.5 pp regulatory step in 2013Q1 (CAPREQ_BAR 6.0 -> 6.5).

Usage:
    from data.synthetic import make_panel, simulate_panel
    panel = make_panel(seed=0)
    panel, states = simulate_panel(seed=0)      # states = every model variable, for recovery tests
"""

import numpy as np
import pandas as pd

from data.panel import COLUMNS

BURN_IN = 20
CAPREQ_START, CAPREQ_STEP, CAPREQ_STEP_QUARTER = 6.0, 0.5, "2013Q1"
ANCHORS = {"LGDP_BAR": 100 * np.log(60_000), "LCPI": 100 * np.log(100), "LS": 100 * np.log(100),
           "LCPIF": 100 * np.log(100), "CAPREQ_BAR": CAPREQ_START}


def simulate_panel(start="1995Q1", end="2025Q4", seed=0, params=None):
    """(panel, states): the observable panel and all model variables, simulated in levels."""
    from model.equations import SMSParams
    from model.solver import solve

    sol = solve(params or SMSParams.load(), anchors=ANCHORS)
    if not sol.determinate:
        raise ValueError(f"cannot simulate: model {sol.bk} ({sol.message})")
    rng = np.random.default_rng(seed)
    index = pd.period_range(start, end, freq="Q", name="quarter")
    n = len(index)
    e = rng.normal(size=(BURN_IN + n, len(sol.shocks))) * sol.sigma
    k = sol.shocks.index("RES_CAPREQ_BAR")
    e[:, k] = 0.0
    step = index.get_loc(pd.Period(CAPREQ_STEP_QUARTER, "Q")) if index[0] <= pd.Period(
        CAPREQ_STEP_QUARTER, "Q") <= index[-1] else None
    if step is not None:
        e[BURN_IN + step, k] = CAPREQ_STEP

    x = sol.ss_level - BURN_IN * sol.ss_growth          # anchored levels at the start of the burn-in
    X = np.empty((BURN_IN + n, len(x)))
    for t in range(BURN_IN + n):
        x = sol.c + sol.T @ x + sol.R @ e[t]
        X[t] = x
    states = pd.DataFrame(X[BURN_IN:, :sol.n_core], index=index, columns=sol.variables[:sol.n_core])
    states["CAPREQ_BAR"] = states["CAPREQ_BAR"].round(10)      # exact step; recursion leaves ~1e-15 noise
    return states[COLUMNS].copy(), states


def make_panel(start="1995Q1", end="2025Q4", seed=0):
    """Generate the synthetic panel. Same seed -> identical frame."""
    return simulate_panel(start, end, seed)[0]
