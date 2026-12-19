"""Matching targets and bands (P3.2-P3.4): committed chart/text targets, statistics, consistency checks."""

import numpy as np
import pandas as pd
import pytest

from analysis.targets import (
    CHART_BAND,
    chart_results,
    check_text_targets,
    load_charts,
    load_scenarios,
    load_text_targets,
    statistic,
)


@pytest.fixture(scope="module")
def charts():
    return load_charts(include_excluded=True)


def test_chart_targets_shape_and_bands(charts):
    assert charts["series"].nunique() == 33 and (charts.groupby("series").size() == 41).all()
    used = load_charts()
    assert used["series"].nunique() == 30                       # 5.1(c) x2 and the 6.1 GDPF input excluded
    assert not used["series"].isin(["chart_5_1_sneer", "chart_5_1_sreer", "chart_6_1_gdpf"]).any()
    y = charts[charts["series"] == "chart_5_1_output_gap"]
    assert y["band"].iloc[0] == pytest.approx(CHART_BAND * 0.5)          # axis -0.1 .. 0.4
    assert (charts["sigma"] == charts["band"] / 2).all()
    assert set(charts["experiment"]) == {"irf:RES_Y", "irf:RES_PIE", "irf:RES_DOT_LS", "irf:RES_RS_DIFF",
                                         "irf:RES_G", "irf:RES_LGDP_BAR", "chart_6_1:endogenous",
                                         "chart_6_1:exogenous", "chart_6_1:both"}


def test_scenario_input_matches_text_path(charts):
    path = load_scenarios()["chart_6_1"]["exog"]["YF"]
    gdpf = charts.loc[charts["series"] == "chart_6_1_gdpf", "value"].to_numpy()
    np.testing.assert_allclose(gdpf[:len(path)], path, atol=1e-3)
    np.testing.assert_allclose(gdpf[len(path):], 0, atol=1e-3)


def test_statistic():
    s = pd.Series([-1.0, -2.0, -1.5, 0.5, 1.0])
    assert statistic(s, "value", 1) == -2.0 and statistic(s, "min") == -2.0 and statistic(s, "argmin") == 1
    assert statistic(s, "mean", [0, 3]) == -1.0 and statistic(s, "argmax") == 4
    with pytest.raises(ValueError):
        statistic(s, "median")


def test_text_targets_bands():
    t = {x["id"]: x for x in load_text_targets()}
    assert t["irf_res_y_impact"]["band"] == pytest.approx(0.005) and t["fd_exog_gdp_q1"]["band"] == 0.05
    assert t["fd_exog_gdp_peak_timing"]["band"] == 0
    assert t["o11_t2_exog_gdp_y1"]["band"] == pytest.approx(0.005)
    assert {x["tier"] for x in t.values()} == {"hard", "secondary"}
    assert len(load_text_targets(tiers=("hard",))) == 11


def test_hard_text_targets_agree_with_digitised_charts():
    """The 2014 text numbers agree with the 2014 charts (checks both the PDF and the extraction)."""
    res = check_text_targets(chart_results(), load_text_targets(tiers=("hard",)))
    assert len(res) == 11
    assert all(ok for *_, ok in res), [r for r in res if not r[-1]]


def test_2011_targets_share_signs_and_timing_with_2014_charts():
    res = check_text_targets(chart_results(), load_text_targets(tiers=("secondary",)))
    timing = [r for r in res if r[0].endswith("timing")]
    assert timing and all(ok for *_, ok in timing)
    for _, _, computed, target, _, _ in res:
        assert np.sign(computed) == np.sign(target)          # earlier model: same direction, smaller size
