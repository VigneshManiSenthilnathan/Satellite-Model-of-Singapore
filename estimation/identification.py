"""Local identification of the matched parameters by the published targets (plan task P3.12).

Iskrev (2010): theta is locally identified by the targets iff the Jacobian
D = dm/dtheta of the target statistics has full column rank at the estimate.
m(theta) stacks the P3.10 chart points and the magnitude text statistics
(value / mean / min / max), each divided by its sigma (so D is the Jacobian of
the weighted residuals; rank is unaffected by the weights). Timing and
inequality targets are excluded: they are zero-gradient penalties at a fit
that meets them.

Reported per parameter (columns scaled by |theta_j|, i.e. elasticities):
- sensitivity     ||D_j * theta_j||: change in sqrt(J) per 1% move, relative to the largest;
- collinearity    Iskrev's measure: the multiple correlation of D_j with the other
                  columns (1 = an exact linear combination of the others);
- null loading    weight of the parameter in the singular vectors of the
                  near-zero singular values.
Classification (session-5 thresholds): 'not identified' if the rank test fails in
its direction (null loading > 0.5) or collinearity > 0.999 or relative
sensitivity < 1e-4; 'weak' if collinearity > 0.99 or relative sensitivity < 1e-2.

Usage:
    python -m estimation.identification --fit estimation/results/p3_10/summary.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from estimation.irf_matching import NAMES, RESULTS_DIR, build_targets, residuals, spec_from_summary

RANK_TOL = 1e-6           # singular value / largest singular value below this counts as zero
NOT_ID = {"null": 0.5, "collin": 0.999, "sens": 1e-4}
WEAK = {"collin": 0.99, "sens": 1e-2}


def moment_rows(targets):
    """Boolean mask over the residual vector: True for differentiable magnitude targets."""
    n_chart = sum(len(c[2]) for c in targets.chart)
    keep = [t["stat"] in ("value", "mean", "min", "max") for t in targets.text]
    return np.concatenate([np.ones(n_chart, bool), np.array(keep, bool)])


def moment_jacobian(x, spec, targets, rel=1e-5):
    """Central-difference Jacobian of the weighted magnitude residuals (rows) w.r.t. theta (columns)."""
    LOWER, UPPER = spec.lower, spec.upper
    x = np.asarray(x, float)
    mask = moment_rows(targets)
    cols = []
    for i in range(len(x)):
        h = rel * max(abs(x[i]), 1e-3)
        lo, hi = x.copy(), x.copy()
        lo[i], hi[i] = max(x[i] - h, LOWER[i]), min(x[i] + h, UPPER[i])
        diff = residuals(hi, spec, targets)[mask] - residuals(lo, spec, targets)[mask]
        cols.append(diff / (hi[i] - lo[i]))
    return np.column_stack(cols)


def collinearity(D):
    """Multiple correlation of each column with all the others (Iskrev 2010)."""
    out = []
    for j in range(D.shape[1]):
        y, X = D[:, j], np.delete(D, j, axis=1)
        if not np.any(y):
            out.append(1.0)
            continue
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        fit = X @ beta
        out.append(float(np.sqrt(max(0.0, 1 - np.sum((y - fit) ** 2) / np.sum(y ** 2)))))
    return np.array(out)


def iskrev(D, x, names=NAMES, rank_tol=RANK_TOL):
    """(table per parameter, summary dict) for the Jacobian D at x."""
    E = D * np.abs(np.asarray(x, float))[None, :]                     # elasticity scaling
    s = np.linalg.svd(E, compute_uv=False)
    _, _, Vt = np.linalg.svd(E, full_matrices=False)
    rel_s = s / s.max()
    null = rel_s < rank_tol
    loading = (Vt[null] ** 2).sum(axis=0) if null.any() else np.zeros(len(names))
    sens = np.linalg.norm(E, axis=0)
    rel_sens = sens / sens.max()
    col = collinearity(E)
    status = []
    for ld, c, r in zip(loading, col, rel_sens, strict=True):
        if ld > NOT_ID["null"] or c > NOT_ID["collin"] or r < NOT_ID["sens"]:
            status.append("not identified")
        elif c > WEAK["collin"] or r < WEAK["sens"]:
            status.append("weak")
        else:
            status.append("identified")
    table = pd.DataFrame({"value": x, "rel_sensitivity": rel_sens, "collinearity": col,
                          "null_loading": loading, "status": status}, index=pd.Index(names, name="parameter"))
    summary = {"n_params": len(names), "rank": int((~null).sum()), "full_rank": bool(not null.any()),
               "singular_values_rel": rel_s.tolist(), "condition": float(s.max() / s.min())}
    return table, summary


def run(fit_summary, label, out=RESULTS_DIR / "p3_12"):
    out.mkdir(parents=True, exist_ok=True)
    s = json.loads(Path(fit_summary).read_text())["readings"][label]
    spec = spec_from_summary(s)
    targets = build_targets(spec)
    x = np.array([s["theta"][k] for k in spec.names])
    table, summary = iskrev(moment_jacobian(x, spec, targets), x, spec.names)
    table.to_csv(out / "identification.csv")
    (out / "summary.json").write_text(json.dumps({"label": label, **summary}, indent=2))
    return table, summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fit", type=Path, default=RESULTS_DIR / "p3_10" / "summary.json")
    ap.add_argument("--label", default=None)
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "p3_12")
    a = ap.parse_args(argv)
    label = a.label or min(json.loads(a.fit.read_text())["readings"].items(), key=lambda kv: kv[1]["J"])[0]
    table, summary = run(a.fit, label, a.out)
    print(f"[p3.12] {label}: rank {summary['rank']}/{summary['n_params']}, "
          f"condition {summary['condition']:.3g}")
    print(table.round(4).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
