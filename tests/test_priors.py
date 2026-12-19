"""Prior distributions (P3.13/P3.15) and the prior predictive check (P3.16)."""

import numpy as np
import pytest
import yaml

from estimation.irf_matching import Spec
from estimation.prior_predictive import draw_outcomes, summarise
from estimation.priors import Prior, Priors, frozen


@pytest.mark.parametrize("dist,mean,sd", [("beta", 0.7, 0.1), ("gamma", 1.5, 0.3), ("invgamma", 0.4, 0.2),
                                          ("normal", -1.0, 0.5)])
def test_moment_matching(dist, mean, sd):
    f = frozen(dist, mean, sd)
    assert f.mean() == pytest.approx(mean) and f.std() == pytest.approx(sd)


def test_neg_gamma_sign_and_source_required():
    p = Prior("alpha2", "neg_gamma", -0.2, 0.05, "test")
    x = p.sample(5000, np.random.default_rng(0))
    assert (x < 0).all() and x.mean() == pytest.approx(-0.2, abs=0.01)
    assert p.logpdf(-0.2) > p.logpdf(-0.5) and p.logpdf(0.1) == -np.inf
    lo, hi = p.interval()
    assert lo < -0.2 < hi < 0
    with pytest.raises(ValueError):
        Prior("tau", "beta", 0.1, 0.05, "")
    with pytest.raises(ValueError):
        frozen("beta", 0.5, 0.6)


@pytest.fixture
def toy_priors(tmp_path):
    spec = {"params": {"beta1": {"dist": "beta", "mean": 0.44, "sd": 0.05, "source": "test"},
                       "alpha2": {"dist": "neg_gamma", "mean": -0.2, "sd": 0.02, "source": "test"}},
            "sigma": {"RES_Y": {"dist": "invgamma", "mean": 0.3, "sd": 0.05, "source": "test"}}}
    path = tmp_path / "priors.yaml"
    path.write_text(yaml.safe_dump(spec))
    return Priors.load(path)


def test_priors_apply_and_logpdf(toy_priors):
    base = Spec().base
    row = toy_priors.sample(1, np.random.default_rng(1)).iloc[0]
    p = toy_priors.apply(base, row)
    assert p.beta1 == pytest.approx(row["beta1"]) and p.sigma["RES_Y"] == pytest.approx(row["sigma_RES_Y"])
    assert p.lambda1 == base.lambda1 and np.isfinite(toy_priors.logpdf(p))
    assert set(toy_priors.table().columns) >= {"dist", "q05", "q95", "source"}


def test_prior_predictive_on_tight_priors_around_placeholders(toy_priors):
    """Tight priors around the placeholders reproduce the placeholders' benchmark results."""
    out = summarise(*draw_outcomes(toy_priors, Spec(), n=30, seed=0))
    assert out["draws"] == 30 and out["determinate_share"] == 1.0
    assert out["all_benchmarks_share"] > 0.7
    assert 0 <= out["chart_coverage"] <= 1 and len(out["text_targets"]) == 8
