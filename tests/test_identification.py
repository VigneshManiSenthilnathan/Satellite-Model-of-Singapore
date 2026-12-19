"""Iskrev rank test (P3.12): rank, collinearity, sensitivity and classification."""

import numpy as np

from estimation.identification import collinearity, iskrev, moment_jacobian, moment_rows
from estimation.irf_matching import NAMES, Spec, build_targets, theta_of


def test_rank_deficiency_and_collinearity_are_detected():
    rng = np.random.default_rng(0)
    D = rng.normal(size=(200, 4))
    D[:, 3] = 2 * D[:, 1] - D[:, 2]                     # exact combination: one null direction
    names = ["a", "b", "c", "d"]
    table, summary = iskrev(D, np.ones(4), names)
    assert summary["rank"] == 3 and not summary["full_rank"]
    assert table.loc["a", "status"] == "identified"
    assert (table.loc[["b", "c", "d"], "collinearity"] > 0.999).all()
    assert (table.loc[["b", "c", "d"], "status"] == "not identified").all()
    D2 = D.copy()
    D2[:, 3] = 1e-7 * rng.normal(size=200)              # a parameter the targets barely see
    t2, s2 = iskrev(D2, np.ones(4), names)
    assert t2.loc["d", "status"] == "not identified" and t2.loc["d", "rel_sensitivity"] < 1e-4
    assert collinearity(np.eye(3)).max() < 1e-12


def test_moment_jacobian_at_placeholders():
    spec = Spec()
    targets = build_targets(spec)
    mask = moment_rows(targets)
    assert mask.sum() == 30 * 21 + sum(t["stat"] in ("value", "mean", "min", "max") for t in targets.text)
    x = theta_of(spec.base)
    D = moment_jacobian(x, spec, targets)
    assert D.shape == (mask.sum(), len(NAMES)) and np.isfinite(D).all()
    table, summary = iskrev(D, x)
    assert summary["rank"] <= len(NAMES) and set(table["status"]) <= {"identified", "weak", "not identified"}
