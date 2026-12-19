"""Measurement equations and Kalman filter on the SMS (P2.6, P2.7), on the model-simulated panel (P0.7)."""

import numpy as np
import pytest

from data.panel import COLUMNS
from data.synthetic import simulate_panel
from model.equations import SMSParams
from model.solver import solve
from model.state_space import OBSERVED, state_space


@pytest.fixture(scope="module")
def sol():
    return solve(SMSParams.load())


@pytest.fixture(scope="module")
def sim():
    return simulate_panel(seed=4)


def test_measurement_maps_panel_columns_one_to_one(sol):
    ss = state_space(sol)
    assert ss.observed == COLUMNS and ss.Z.shape == (11, len(sol.variables))
    assert (ss.Z.sum(axis=1) == 1).all()
    assert [sol.variables[j] for j in ss.Z.argmax(axis=1)] == OBSERVED
    assert np.all(ss.H == 0)
    h = state_space(sol, csi_error=0.1).H
    i = OBSERVED.index("CSI")
    assert h[i, i] == pytest.approx(0.01) and h.sum() == pytest.approx(0.01)


def test_smoother_recovers_simulated_states(sol, sim):
    panel, states = sim
    sm = state_space(sol).smooth(panel)
    assert np.abs(sm[OBSERVED] - panel).to_numpy().max() < 1e-8           # no measurement error: exact fit
    for v in ["Y", "LGDP_BAR", "LZ_BAR", "UNR_GAP", "PIE", "DOT_LS"]:
        assert np.corrcoef(sm[v], states[v])[0, 1] > 0.9, v
    assert np.allclose(sm.Y, sm.LGDP - sm.LGDP_BAR)                        # identities hold in smoothed paths


def test_filter_handles_missing_values_and_diffuse_start(sol, sim):
    panel = sim[0].copy()
    panel.loc[panel.index[:8], "CAPREQ_BAR"] = np.nan                      # CAPREQ_BAR undefined early (P1.7)
    panel.loc[panel.index[30], "CSI"] = np.nan
    f = state_space(sol).filter(panel)
    assert np.isfinite(f.loglike) and 1 <= f.nobs_diffuse <= 9
    assert (f.kind[:8, OBSERVED.index("CAPREQ_BAR")] == 0).all()


def test_shock_scale_changes_likelihood(sol, sim):
    panel = sim[0]
    ss = state_space(sol)
    base = ss.filter(panel).loglike
    assert ss.filter(panel, shock_scale=np.ones(len(panel))).loglike == pytest.approx(base)
    scale = np.ones(len(panel))
    scale[100:108] = 3.0                                                   # COVID-style factors (D5)
    assert ss.filter(panel, shock_scale=scale).loglike != pytest.approx(base)


def test_unsolved_model_is_refused():
    with pytest.raises(ValueError, match="explosive"):
        state_space(solve(SMSParams.load().replace(lambda1=0.3, beta3=0.3)))
