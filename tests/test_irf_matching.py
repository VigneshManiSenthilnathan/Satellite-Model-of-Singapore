"""Minimum-distance IRF matching (P3.10): reduced solve, targets, weights, penalties, objective."""

import numpy as np
import pandas as pd
import pytest

from estimation.irf_matching import (
    FAIL_RESIDUAL,
    LOWER,
    NAMES,
    QUARTERLY_DOT_LS_SERIES,
    SECONDARY_SIGMA_SCALE,
    UPPER,
    Spec,
    at_bounds,
    build_targets,
    fit_one,
    objective,
    params_of,
    residuals,
    residuals_from,
    responses,
    theta_of,
)
from model.equations import SHOCKS
from model.irf import irfs
from model.solver import FINANCIAL_SHOCKS, solve


@pytest.fixture(scope="module")
def spec():
    return Spec()


@pytest.fixture(scope="module")
def targets(spec):
    return build_targets(spec)


@pytest.mark.parametrize("policy", ["endogenous", "exogenous"])
def test_dropping_the_financial_block_is_exact(spec, policy):
    full, red = solve(spec.base, policy), solve(spec.base, policy, financial=False)
    assert red.bk == full.bk == "determinate" and len(red.variables) < len(full.variables) - 40
    shocks = [s for s in SHOCKS if s not in FINANCIAL_SHOCKS]
    a, b = irfs(full, shocks), irfs(red, shocks)
    for s in shocks:
        assert np.abs(a[s][b[s].columns] - b[s]).max().max() < 1e-10, s
    assert not set(FINANCIAL_SHOCKS) & set(red.shocks)


def test_matched_parameters_and_bounds(spec):
    assert len(NAMES) == 25 and sum(k.startswith("sigma_") for k in NAMES) == 6
    x = theta_of(spec.base)
    assert np.allclose(theta_of(params_of(x, spec.base)), x)
    assert (LOWER < UPPER).all() and (x >= LOWER).all() and (x <= UPPER).all()
    assert UPPER[NAMES.index("alpha2")] < 0 and UPPER[NAMES.index("kappa")] == 1.0
    assert params_of(x * 1.1, spec.base).omega == spec.base.omega          # fixed parameters untouched
    assert at_bounds(np.where(np.arange(25) == 0, LOWER, x)) == ["tau"]


def test_targets_weights_and_readings(targets):
    assert len(targets.chart) == 30 and all(len(c[2]) == 21 for c in targets.chart)    # h = 0..20
    assert targets.size == 30 * 21 + len(targets.text)
    t = {x["id"]: x for x in targets.text}
    assert t["o11_t2_exog_gdp_y1"]["sigma_w"] == pytest.approx(SECONDARY_SIGMA_SCALE * 0.0025)  # var x 4
    assert t["irf_res_y_impact"]["sigma_w"] == pytest.approx(0.0025)
    assert t["fd_exog_gdp_peak_timing"]["sigma_ref"] == pytest.approx(0.025)           # GDP-peak sigma
    assert t["fd_exog_cpi_year2_below"]["sigma_ref"] == pytest.approx(0.025)           # CPI year-1 sigma
    assert t["o11_exog_gdp_peak_timing"]["sigma_ref"] == pytest.approx(0.05)           # hard sigma x 2
    scales = {c[6]: c[5] for c in build_targets(Spec(dot_ls_reading="quarterly")).chart}
    assert all(scales[s] == 0.25 for s in QUARTERLY_DOT_LS_SERIES)
    assert sum(v != 1 for v in scales.values()) == 2
    with pytest.raises(ValueError):
        Spec(dot_ls_reading="monthly")


def _fake_results(targets, fill=0.0):
    need = {}
    for exp, var, *_ in targets.chart:
        need.setdefault(exp, set()).add(var)
    for t in targets.text:
        need.setdefault(t["experiment"], set()).add(t["variable"])
    return {e: pd.DataFrame(fill, index=range(41), columns=sorted(v)) for e, v in need.items()}


def test_chart_residuals_vanish_on_the_targets(targets):
    res = _fake_results(targets)
    for exp, var, h, value, *_ in targets.chart:
        res[exp].loc[h, var] = value
    r = residuals_from(res, targets)
    assert np.abs(r[:30 * 21]).max() < 1e-12


def test_timing_and_inequality_penalties(targets):
    t = {x["id"]: i for i, x in enumerate(targets.text)}
    off = 30 * 21
    res = _fake_results(targets)
    gdp = np.zeros(41)
    gdp[1], gdp[2] = -2.0, -2.1                                    # trough one quarter late
    res["chart_6_1:exogenous"]["LGDP"] = gdp
    cpi = np.zeros(41)
    cpi[4:8] = 0.3                                                  # CPI above baseline in year 2
    res["chart_6_1:exogenous"]["LCPI"] = cpi
    r = residuals_from(res, targets)
    assert r[off + t["fd_exog_gdp_peak_timing"]] == pytest.approx(0.1 / 0.025)
    assert r[off + t["fd_exog_cpi_year2_below"]] == pytest.approx(0.3 / 0.025)
    gdp[2] = -1.9                                                   # trough now at h = 1: no penalty
    cpi[4:8] = -0.3
    res["chart_6_1:exogenous"]["LGDP"], res["chart_6_1:exogenous"]["LCPI"] = gdp, cpi
    r = residuals_from(res, targets)
    assert r[off + t["fd_exog_gdp_peak_timing"]] == 0 and r[off + t["fd_exog_cpi_year2_below"]] == 0


def test_responses_ignore_steady_states(spec, targets):
    x = theta_of(spec.base)
    other = Spec(base=spec.base.replace(growth_ss=1.0, unr_ss=6.0, rr_bar_ss=3.0, PIETARF_SS=4.0,
                                        RR_US_BAR_SS=-1.0, theta3=0.5, theta4=8.0))
    assert np.allclose(residuals(x, spec, targets), residuals(x, other, targets), atol=1e-10)


def test_anticipation_changes_only_the_scenario(spec, targets):
    x = theta_of(spec.base)
    a, u = responses(x, spec, targets), responses(x, Spec(anticipated=False), targets)
    assert np.allclose(a["irf:RES_Y"], u["irf:RES_Y"])
    assert not np.allclose(a["chart_6_1:exogenous"]["LGDP"], u["chart_6_1:exogenous"]["LGDP"])
    yf = responses(x, spec, targets, variables={"chart_6_1:exogenous": ["YF", "LS"]})["chart_6_1:exogenous"]
    assert np.allclose(yf["YF"][:8], [-1, -1, -1, -1, -0.75, -0.5, -0.25, 0]) and np.allclose(yf["YF"][8:], 0)
    assert np.allclose(yf["LS"], 0)                                 # exogenous policy: S$NEER on baseline


def test_no_solution_gives_large_residuals(spec, targets):
    x = theta_of(spec.base)
    x[NAMES.index("lambda1")], x[NAMES.index("beta3")] = 0.05, 2.0     # backward PC, strong rate loop
    assert responses(x, spec, targets) is None
    assert np.all(residuals(x, spec, targets) == FAIL_RESIDUAL)


def test_fit_lowers_the_objective(spec, targets):
    x0 = theta_of(spec.base)
    f = fit_one(x0, spec, targets, max_nfev=3)
    assert f["J"] < objective(x0, spec, targets)
    assert ((f["x"] >= LOWER) & (f["x"] <= UPPER)).all()


def test_q15_secondary_modes():
    """Q15 diagnostics: 2011 targets as timing checks only, or with the 2014 one-decimal band."""
    full = {t["id"]: t for t in build_targets(Spec()).text}
    timing = {t["id"]: t for t in build_targets(Spec(secondary="timing")).text}
    band = {t["id"]: t for t in build_targets(Spec(secondary="band2014")).text}
    sec = [k for k, t in full.items() if t["tier"] == "secondary"]
    kept = [k for k in sec if k in timing]
    assert kept and all(full[k]["stat"] in ("argmin", "argmax") for k in kept)
    assert all(timing[k] == full[k] for k in timing if full[k]["tier"] == "hard")
    assert band["o11_t2_exog_gdp_y1"]["sigma_w"] == pytest.approx(0.025 * SECONDARY_SIGMA_SCALE)
    assert band["irf_res_y_impact"]["sigma_w"] == full["irf_res_y_impact"]["sigma_w"]
    with pytest.raises(ValueError):
        Spec(secondary="none")


def test_freeing_rho_yf():
    from estimation.irf_matching import q15_specs
    s = Spec(anticipated=False, extra=("rho_yf",))
    assert s.names[-1] == "rho_yf" and len(s.lower) == len(s.upper) == 26
    t = build_targets(s)
    x = theta_of(s.base, s.names)
    x2 = x.copy()
    x2[-1] = 0.3
    a, b = responses(x, s, t), responses(x2, s, t)
    assert np.allclose(a["irf:RES_Y"], b["irf:RES_Y"])                       # IRFs untouched
    assert not np.allclose(a["chart_6_1:exogenous"]["LGDP"], b["chart_6_1:exogenous"]["LGDP"])
    assert len(q15_specs()) == 12 and "free=rho_yf" in s.label
    with pytest.raises(ValueError):
        Spec(extra=("mu",))


def test_decided_specs_and_summary_round_trip():
    """Q15 decision: 2014 band for 2011 magnitudes, rho_yf matched only when unanticipated."""
    import json

    from estimation.irf_matching import _key, decided_specs, spec_from_summary
    specs = decided_specs()
    assert len(specs) == 4 and all(s.secondary == "band2014" for s in specs)
    assert all(s.extra == (() if s.anticipated else ("rho_yf",)) for s in specs)
    for s in specs:
        entry = json.loads(json.dumps({"spec": _key(s)}))               # tuples become lists in JSON
        back = spec_from_summary(entry)
        assert back == s and back.label == s.label and back.names == s.names
