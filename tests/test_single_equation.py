"""Single-equation checks (P3.14): 2SLS/HAC machinery and recovery of the true parameters."""

import numpy as np
import pandas as pd
import pytest

from data.synthetic import simulate_panel
from estimation.single_equation import EQUATIONS, checks, hp_series, iv
from model.equations import SMSParams


def test_iv_equals_ols_without_endogenous_regressors_and_corrects_bias():
    rng = np.random.default_rng(0)
    n = 4000
    z = rng.normal(size=n)
    u = rng.normal(size=n)
    x = z + 0.8 * u                                     # endogenous regressor
    y = pd.Series(1.0 + 2.0 * x + u, name="y")
    ols, _, _ = iv(y, pd.DataFrame({"x": x}))
    assert ols["x"] > 2.3                               # OLS biased upwards
    b, V, n_used = iv(y, pd.DataFrame(index=y.index), pd.DataFrame({"x": x}), pd.DataFrame({"z": z}))
    assert abs(b["x"] - 2.0) < 4 * np.sqrt(V.loc["x", "x"]) and n_used == n


def test_recovers_true_parameters_on_model_states():
    """On a long simulation with the true gaps, every estimator recovers the placeholder values."""
    p = SMSParams.load()
    _, states = simulate_panel("1500Q1", "2499Q4", seed=3)
    table = checks(None, series=states).set_index("parameter")
    assert set(table["equation"]) == set(EQUATIONS)
    for k, row in table.iterrows():
        assert abs(row["value"] - getattr(p, k)) < 4 * row["se"] + 0.03, (k, row["value"], getattr(p, k))


def test_hp_series_on_synthetic_panel():
    panel, _ = simulate_panel("1995Q1", "2025Q4", seed=0)
    s = hp_series(panel, "1995Q1", "2013Q4")
    assert s.index[0] == pd.Period("1995Q1", "Q") and s.index[-1] == pd.Period("2013Q4", "Q")
    assert abs(s["Y"].mean()) < 1e-8 and abs(s["UNR_GAP"].mean()) < 1e-8          # HP gaps average 0
    table = checks(panel, "1995Q1", "2013Q4")
    assert len(table) == 11 and np.isfinite(table[["value", "se"]].to_numpy()).all()


@pytest.mark.parametrize("name", list(EQUATIONS))
def test_equations_report_sample_size(name):
    _, states = simulate_panel("1995Q1", "2025Q4", seed=1)
    out = EQUATIONS[name](states)
    assert out["n"] > 100
