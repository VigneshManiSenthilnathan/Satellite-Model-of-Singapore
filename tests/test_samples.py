"""Samples, steady-state tables and break tests (P3.5, P3.6)."""

import numpy as np
import pandas as pd
import pytest

from data.synthetic import make_panel
from estimation.breaks import mean_breaks
from estimation.samples import break_tests, load_samples, steady_state_table
from estimation.steady_states import QUANTITIES, steady_states


def test_mean_breaks_finds_known_shifts():
    rng = np.random.default_rng(0)
    index = pd.period_range("1990Q1", periods=150, freq="Q")
    y = np.r_[np.full(50, 0.0), np.full(60, 3.0), np.full(40, 1.0)] + rng.normal(scale=0.5, size=150)
    r = mean_breaks(pd.Series(y, index=index))
    assert [str(b) for b in r.breaks] == [str(index[50]), str(index[110])]
    np.testing.assert_allclose(r.means, [0, 3, 1], atol=0.25)
    assert r.segments[0][0] == index[0] and r.segments[-1][1] == index[-1]
    assert min(r.bic, key=r.bic.get) == 2


def test_mean_breaks_none_on_white_noise():
    index = pd.period_range("1995Q1", periods=120, freq="Q")
    y = pd.Series(np.random.default_rng(1).normal(size=120), index=index)
    r = mean_breaks(y)
    assert r.breaks == [] and len(r.means) == 1
    assert r.ssr[0] >= r.ssr[1] >= r.ssr[2]                  # more breaks never fit worse


def test_mean_breaks_respects_trim():
    index = pd.period_range("2000Q1", periods=100, freq="Q")
    y = pd.Series(np.r_[np.full(5, 10.0), np.zeros(95)], index=index)   # shift inside the 15% trim
    r = mean_breaks(y, trim=0.15)
    assert all(index.get_loc(b) >= 15 for b in r.breaks)


def test_samples_config():
    samples, covid = load_samples()
    assert samples["replication"] == (pd.Period("1995Q1", "Q"), pd.Period("2013Q4", "Q"))
    assert samples["current"] == (pd.Period("1995Q1", "Q"), None)
    assert covid == (pd.Period("2020Q1", "Q"), pd.Period("2021Q4", "Q"))


def test_steady_state_table_per_sample():
    panel = make_panel(seed=0)
    t = steady_state_table(panel, vintage="synthetic (seed 0)")
    assert set(t["sample"]) == {"replication", "current"} and set(t["quantity"]) == set(QUANTITIES)
    rep = t[t["sample"] == "replication"].set_index("quantity")
    assert rep.loc["unr_ss", "end"] == "2013Q4" and rep.loc["theta4", "value"] == 6.5
    assert (t["lo"] <= t["value"]).all() and (t["value"] <= t["hi"]).all()
    single = steady_states(panel, as_of="2013Q4", start="1995Q1").estimates["growth_ss"].value
    assert rep.loc["growth_ss", "value"] == single


def test_rr_diff_is_rr_minus_us_rstar():
    panel = make_panel(seed=0)
    est = steady_states(panel).estimates
    pie = 4 * panel["LCPI"].diff()
    direct = (panel["RS"] - pie.shift(-1) - panel["RR_US_BAR"]).dropna().mean()
    assert est["rr_diff"].value == pytest.approx(direct)
    assert est["rr_diff"].value == pytest.approx(est["rr_bar_ss"].value - est["RR_US_BAR_SS"].value, abs=0.02)


def test_break_tests_run_on_panel():
    r = break_tests(make_panel(seed=0))
    assert set(r) == {"GROWTH", "PIE", "DOT_LS"}


def test_beta5_sensitivity_recovers_foreign_demand_effect():
    from data.synthetic import simulate_panel
    from estimation.single_equation import beta5_sensitivity

    panel, _ = simulate_panel(seed=0)
    noise = np.random.default_rng(0).normal(scale=2.0, size=len(panel))
    foreign = pd.DataFrame({"YF_noise": panel["YF"] + noise}, index=panel.index)
    out = beta5_sensitivity(panel, foreign).set_index("variant")
    assert out.loc["YF (panel)", "beta5"] > 0 and out.loc["YF (panel)", "n"] == len(panel) - 1
    assert out.loc["YF_noise", "beta5"] < out.loc["YF (panel)", "beta5"]        # attenuation with a noisy YF
