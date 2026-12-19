"""Measurement equations: the solved SMS as a state-space model (plan task P2.6).

The state is the full variable vector x_t of the solved model (levels,
auxiliaries included): x_t = c + T x_{t-1} + R e_t. Each panel column maps one
to one to a model variable (y_t = Z x_t + u_t, d = 0):

- the six domestic observables LGDP, UNR, LCPI, RS, LS, CSI, with no
  measurement error by default; ``csi_error`` adds a small one on CSI only;
- the foreign inputs YF, LCPIF, RR_US, RR_US_BAR and CAPREQ_BAR, observed
  exactly; they follow their AR(1) / random-walk closures inside the model.

Usage:
    ss = state_space(solve(p))
    f = ss.filter(panel)                       # panel with data.panel.COLUMNS (NaN allowed)
    sm = ss.smooth(panel)                      # DataFrame of smoothed model variables
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from data.panel import COLUMNS
from model.kalman import diffuse_init, kalman_filter, kalman_smoother, period_Q

OBSERVED = list(COLUMNS)     # LGDP UNR LCPI RS LS CSI YF LCPIF RR_US RR_US_BAR CAPREQ_BAR


@dataclass
class StateSpace:
    sol: object
    observed: list
    Z: np.ndarray
    H: np.ndarray
    Q: np.ndarray

    def _y(self, panel):
        missing = set(self.observed) - set(panel.columns)
        if missing:
            raise ValueError(f"panel lacks observed columns {sorted(missing)}")
        return panel[self.observed].to_numpy(float)

    def filter(self, panel, shock_scale=None):
        """Exact-diffuse Kalman filter on the panel; shock_scale = per-quarter sigma factors (D5)."""
        s, y = self.sol, self._y(panel)
        Qs = period_Q(self.Q, shock_scale, len(y))
        a1, Pstar, Pinf = diffuse_init(s.T, s.R, Qs[0], s.c)
        return kalman_filter(y, self.Z, np.zeros(len(self.observed)), self.H, s.T, s.c, s.R, Qs,
                             a1, Pstar, Pinf)

    def smooth(self, panel, shock_scale=None, variables=None):
        """Smoothed model variables as a DataFrame on the panel's index."""
        sm = kalman_smoother(self.filter(panel, shock_scale))
        variables = variables or self.sol.variables[:self.sol.n_core]
        return pd.DataFrame(sm.states[:, self.sol.index(variables)], index=panel.index, columns=variables)


def state_space(sol, observed=OBSERVED, csi_error=0.0):
    """StateSpace for a determinate Solution; csi_error = std dev of CSI measurement error."""
    if not sol.determinate:
        raise ValueError(f"model not solved ({sol.bk}: {sol.message})")
    n = len(sol.variables)
    Z = np.zeros((len(observed), n))
    Z[np.arange(len(observed)), sol.index(observed)] = 1.0
    h = np.array([csi_error**2 if v == "CSI" else 0.0 for v in observed])
    return StateSpace(sol, list(observed), Z, np.diag(h), np.diag(sol.sigma**2))
