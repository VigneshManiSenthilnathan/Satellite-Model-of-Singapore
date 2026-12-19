"""P3.15 prior builder: families, covering spreads, unmatched table, smoothness ratio, YAML round trip."""

import numpy as np
import pandas as pd
import pytest

from estimation import build_priors as bp
from estimation.irf_matching import BOUNDS, EXTRA_BOUNDS
from estimation.priors import Priors
from model.equations import ALL_SHOCKS, SMSParams


def test_families_follow_the_matching_box():
    for k, (_lo, hi) in {**BOUNDS, **EXTRA_BOUNDS}.items():
        dist = bp.family(k)
        if k.startswith("sigma_"):
            assert dist == "invgamma"
        elif hi < 0:
            assert dist == "neg_gamma"
        elif hi <= 1.0:
            assert dist == "beta", k
        else:
            assert dist == "gamma", k


@pytest.mark.parametrize("dist,mean,cover", [
    ("gamma", 4.7, [4.5, 5.1, 0.3]), ("beta", 0.69, [0.68, 0.97]),
    ("invgamma", 0.31, [0.30, 0.32]), ("neg_gamma", -0.08, [-0.078])])
def test_covering_sd_is_the_smallest_on_the_grid(dist, mean, cover):
    sd, ok = bp.covering_sd(dist, mean, cover)
    assert ok and sd >= bp.FLOOR * abs(mean) - 1e-12
    lo, hi = bp.interval(dist, mean, sd)
    assert lo <= min(cover) and hi >= max(cover)
    if sd > bp.FLOOR * abs(mean) * 1.0001:                              # one grid step less fails
        lo2, hi2 = bp.interval(dist, mean, sd / 1.05)
        assert lo2 > min(cover) or hi2 < max(cover)


def test_beta_cap_reported():
    sd, ok = bp.covering_sd("beta", 0.97, [0.01])
    assert not ok and sd == pytest.approx(bp.sd_cap("beta", 0.97))


def test_matched_priors_centre_cover_and_bounds():
    entry = {"theta": {"gamma2": 4.7, "psi1": 0.999, "lambda3": 0.21}, "at_bounds": ["psi1"]}
    ranges = pd.DataFrame({"q05": [4.5, 0.88, 0.20], "q50": [4.75, 0.966, 0.21], "q95": [5.1, 0.996, 0.22]},
                          index=["gamma2", "psi1", "lambda3"])
    out = bp.matched_priors(entry, ranges, {"gamma2": 0.30, "psi1": 0.96, "lambda3": -0.65})
    assert out["gamma2"]["mean"] == 4.7 and bp.interval("gamma", 4.7, out["gamma2"]["sd"])[0] <= 0.30
    assert out["psi1"]["mean"] == 0.966 and "box bound" in out["psi1"]["source"]
    assert "outside the domain" in out["lambda3"]["source"]
    assert out["lambda3"]["sd"] == pytest.approx(bp.FLOOR * 0.21, rel=0.06)


def test_unmatched_cover_every_other_parameter_and_shock():
    p = SMSParams.load()
    matched = {k for k in {**BOUNDS, **EXTRA_BOUNDS}}
    un = bp.unmatched_priors()
    names = set(un) | matched
    assert {f"sigma_{s}" for s in ALL_SHOCKS} <= names
    for k in bp.UNMATCHED:
        assert hasattr(p, k)
    assert un["omega"]["dist"] == "normal" and un["omega"]["mean"] - 1.645 * un["omega"]["sd"] < 0 < \
        un["omega"]["mean"] + 1.645 * un["omega"]["sd"]


def test_smoothness_ratio():
    t = np.arange(200.0)
    trend = 0.01 * t ** 2
    gap = np.sin(t)
    expected = np.var(np.full(198, 0.02)) / np.var(gap)
    assert bp.smoothness(trend + gap, trend) == pytest.approx(expected, abs=1e-12)
    rng = np.random.default_rng(0)
    rough = trend + rng.normal(size=200)
    assert bp.smoothness(trend + gap, rough) > 1e-3


def test_yaml_round_trip(tmp_path):
    entries = {"tau": {"dist": "beta", "mean": 0.06, "sd": 0.015, "source": "P3.10"},
               "sigma_RES_Y": {"dist": "invgamma", "mean": 0.31, "sd": 0.08, "source": "P3.10"}}
    path = tmp_path / "priors.yaml"
    bp.write_yaml(entries, path, "# test\n")
    pri = Priors.load(path)
    assert pri.names == ["tau", "sigma_RES_Y"]
    assert pri.priors["sigma_RES_Y"].mean == 0.31


def test_unmatched_trend_sigmas_are_wide_and_uncalibrated():
    un = bp.unmatched_priors()
    trend = {s for _, _, shocks in bp.TREND_BLOCKS.values() for s in shocks}
    for s in trend:
        e = un[f"sigma_{s}"]
        assert e["mean"] == bp.UNMATCHED_SIGMA[s][0] and e["sd"] == pytest.approx(bp.TREND_WIDE * e["mean"])
        assert "not HP-calibrated" in e["source"]
    assert un["sigma_RES_YF"]["sd"] == pytest.approx(bp.LOOSE * un["sigma_RES_YF"]["mean"])
