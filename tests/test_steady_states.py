"""Data-based steady states (P3.0): HAC means, no look-ahead, windows, wiring into SMSParams."""

import json

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from data.synthetic import make_panel
from estimation.steady_states import (
    PARAMETERS,
    PSEUDO_REAL_TIME,
    QUANTITIES,
    common_start,
    hac_mean,
    steady_states,
    steady_states_history,
)
from model.equations import SMSParams, resolve_steady_states

# Coverage-checked quantities; RR_US_BAR (near unit root, rho_rr_us_bar = 0.05) and theta3 (persistent
# CSI_BAR plus CSI_GAP noise) undercover with the AR(1) plug-in bandwidth (~60-70% over seeds), noted in P3.5.
WELL_BEHAVED = ("growth_ss", "unr_ss", "rr_bar_ss", "dot_lz_ss", "PIETARF_SS", "pie_mean")


@pytest.fixture(scope="module")
def p():
    return SMSParams.load()


@pytest.fixture(scope="module")
def panel():
    return make_panel(seed=0)


def truth(p):
    """Placeholder steady states as the synthetic panel realises them (CAPREQ_BAR ends at 6.5)."""
    return {"growth_ss": p.growth_ss, "unr_ss": p.unr_ss, "rr_bar_ss": p.rr_bar_ss, "dot_lz_ss": p.dot_lz_ss,
            "PIETARF_SS": p.PIETARF_SS, "RR_US_BAR_SS": p.RR_US_BAR_SS, "pie_mean": p.PIETAR_SS,
            "theta3": p.theta3 + p.theta2 * (6.5 - p.theta4), "theta4": 6.5}


def test_hac_matches_statsmodels_bartlett():
    x = np.cumsum(np.random.default_rng(1).normal(size=200)) * 0.1 + np.random.default_rng(2).normal(size=200)
    for lags in (0, 3, 8):
        m, lo, hi, n, _ = hac_mean(x, level=0.90, bandwidth=lags + 1)
        fit = sm.OLS(x, np.ones(n)).fit(cov_type="HAC", cov_kwds={"maxlags": lags, "use_correction": False})
        assert m == pytest.approx(fit.params[0])
        assert (hi - lo) / 2 == pytest.approx(1.6448536 * fit.bse[0], rel=1e-6)


def test_andrews_bandwidth_grows_with_persistence():
    rng = np.random.default_rng(0)
    e = rng.normal(size=400)
    ar = np.zeros(400)
    for t in range(1, 400):
        ar[t] = 0.9 * ar[t - 1] + e[t]
    assert hac_mean(ar)[4] > 5 * hac_mean(e)[4]


def test_intervals_cover_placeholder_steady_states(p):
    true = truth(p)
    hits = {k: 0 for k in true}
    for seed in range(20):
        est = steady_states(make_panel(seed=seed)).estimates
        for k, t in true.items():
            hits[k] += est[k].lo <= t <= est[k].hi
    assert hits["theta4"] == 20
    for k in WELL_BEHAVED:
        assert hits[k] >= 15, (k, hits[k])                 # nominal 90%: >= 75% of 20 seeds
    assert all(hits[k] >= 8 for k in true)                 # persistent ones still cover often


def test_point_estimates_near_truth(panel, p):
    est = steady_states(panel).estimates
    true = truth(p)
    for k in ("growth_ss", "unr_ss", "PIETARF_SS", "theta4"):
        assert est[k].value == pytest.approx(true[k], abs=0.3)
    assert set(est) == set(QUANTITIES)


def test_no_look_ahead(panel):
    as_of = pd.Period("2010Q4", "Q")
    base = steady_states(panel, as_of=as_of)
    changed = panel.copy()
    changed.loc[changed.index > as_of] *= 3.0                # rewrite everything after as_of
    again = steady_states(changed, as_of=as_of)
    for k in QUANTITIES:
        assert again.estimates[k].value == base.estimates[k].value
        assert again.estimates[k].hi == base.estimates[k].hi
    # rr uses PIE(t+1): the as_of quarter itself drops out
    assert base.estimates["rr_bar_ss"].n == base.estimates["unr_ss"].n - 1


def test_defaults_and_metadata(panel, tmp_path):
    ss = steady_states(panel, vintage="synthetic (seed 0)")
    assert ss.as_of == panel.index[-1] and ss.start == common_start(panel) and ss.window is None
    path = ss.save(tmp_path / "steady_states.json", used=resolve_steady_states(ss.values))
    rec = json.loads(path.read_text())
    assert rec["vintage"] == "synthetic (seed 0)" and rec["as_of"] == str(panel.index[-1])
    assert rec["note"] == PSEUDO_REAL_TIME
    assert set(rec["estimates"]) == set(QUANTITIES) and "lo" in rec["estimates"]["unr_ss"]
    assert rec["used"]["dot_lz_ss"]["source"].endswith("(override)")


def test_common_start_on_gappy_panel(panel):
    gappy = panel.copy()
    gappy.loc[:"1999Q4", "UNR"] = np.nan
    assert common_start(gappy) == pd.Period("2000Q1", "Q")
    assert steady_states(gappy).start == pd.Period("2000Q1", "Q")
    with pytest.raises(ValueError, match="after as_of"):
        steady_states(panel, as_of="2000Q1", start="2001Q1")


def test_theta3_falls_back_to_window_mean(panel):
    short = steady_states(panel, as_of="2014Q2")             # only 6 quarters at CAPREQ_BAR = 6.5
    assert "theta3" in short.notes
    assert short.estimates["theta3"].n == short.estimates["unr_ss"].n


def stationary_panel(n=600, seed=3):
    """AR(1) data around known means for every steady-state quantity."""
    rng = np.random.default_rng(seed)
    index = pd.period_range("1870Q1", periods=n, freq="Q", name="quarter")

    def ar(mean, sd, phi=0.5):
        x = np.zeros(n)
        for t in range(1, n):
            x[t] = phi * x[t - 1] + rng.normal(scale=sd)
        return mean + x

    pie = ar(2.0, 1.0)
    return pd.DataFrame({
        "LGDP": np.cumsum(ar(3.0, 2.0)) / 4, "UNR": ar(3.0, 0.3), "LCPI": np.cumsum(pie) / 4,
        "RS": ar(3.5, 0.5), "LS": np.cumsum(ar(0.5, 2.0)) / 4, "CSI": ar(2.0, 0.2), "YF": ar(0.0, 1.0),
        "LCPIF": np.cumsum(ar(2.5, 1.0)) / 4, "RR_US": ar(1.0, 0.5), "RR_US_BAR": ar(1.0, 0.1),
        "CAPREQ_BAR": np.full(n, 8.0),
    }, index=index)


def test_rolling_and_expanding_agree_on_stationary_sample():
    panel = stationary_panel()
    expanding, rolling = steady_states(panel), steady_states(panel, window=160)
    assert rolling.start == panel.index[-160] and rolling.estimates["unr_ss"].n == 160
    for k in QUANTITIES:
        r, e = rolling.estimates[k], expanding.estimates[k]
        assert r.lo <= e.value <= r.hi, k
        assert e.hi - e.lo <= r.hi - r.lo + 1e-12, k          # more data, tighter band


def test_history_rows_match_single_calls(panel):
    hist = steady_states_history(panel, "2010Q1", "2012Q4")
    assert list(hist.index.astype(str)) == [str(q) for q in pd.period_range("2010Q1", "2012Q4", freq="Q")]
    assert hist.attrs["note"] == PSEUDO_REAL_TIME
    single = steady_states(panel, as_of="2011Q3")
    assert hist.loc[pd.Period("2011Q3", "Q"), ("growth_ss", "value")] == single.estimates["growth_ss"].value
    assert hist.loc[pd.Period("2011Q3", "Q"), ("unr_ss", "hi")] == single.estimates["unr_ss"].hi


def test_load_precedence(panel, p, tmp_path):
    ss = steady_states(panel)
    q = SMSParams.load(steady_states=ss.values)
    assert q.growth_ss == ss.values["growth_ss"] and q.theta4 == 6.5
    assert q.dot_lz_ss == 0.0 and q.PIETAR_SS == 2.0           # overrides in calibration.yaml
    assert p.growth_ss == 2.5                                   # no data -> calibration fallback
    used = resolve_steady_states(ss.values)
    assert used["growth_ss"]["source"].startswith("data") and set(PARAMETERS) <= set(used)
    with pytest.raises(ValueError, match="unknown"):
        resolve_steady_states({"beta1": 0.5})

    cal = tmp_path / "calibration.yaml"
    cal.write_text("steady_state:\n  growth_ss: {value: 3.3, override: true}\n  unr_ss: 2.9\n"
                   "capital:\n  theta3: null\n")
    used = resolve_steady_states({"growth_ss": 4.0, "theta3": 1.1}, calibration_path=cal)
    assert used["growth_ss"] == {"value": 3.3, "source": "calibration.yaml (override)"}
    assert used["unr_ss"]["value"] == 2.9 and used["theta3"]["value"] == 1.1
    assert used["RR_US_BAR_SS"]["source"] == "placeholder_params.yaml"



def test_q14_widens_rr_us_bar_and_theta3(panel):
    """Q14: RR_US_BAR and theta3 half-widths are 1.5 x the HAC ones; the others are unchanged."""
    from estimation.steady_states import WIDEN
    assert WIDEN == {"RR_US_BAR_SS": 1.5, "theta3": 1.5}
    est = steady_states(panel).estimates
    first = common_start(panel)
    for name, col, k in (("RR_US_BAR_SS", "RR_US_BAR", 1.5), ("unr_ss", "UNR", 1.0)):
        v, lo, hi, *_ = hac_mean(panel[col].loc[first:])
        e = est[name]
        assert e.value == pytest.approx(v)
        assert (e.value - e.lo, e.hi - e.value) == pytest.approx((k * (v - lo), k * (hi - v)), rel=1e-9)
