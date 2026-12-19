"""Acceptable-range region by Laplace-type quasi-Bayesian MCMC (plan task P3.11).

Chernozhukov-Hong (2003): treat exp(-J(theta)/2), with J the P3.10 minimum-distance
objective, as a quasi-likelihood, and sample it under a flat prior on the wide
sign-respecting box of estimation.irf_matching.BOUNDS (session-4 decision). Draws
outside the box or without a unique stable solution are rejected.

Random-walk Metropolis-Hastings, 4 chains (parallel processes). Proposal covariance
= scale^2 * (Jac' Jac)^-1, the Gauss-Newton inverse Hessian of J/2 at the
minimum-distance estimate (eigenvalues floored, step sizes capped at a quarter of
the box width). The scale starts at 2.38/sqrt(d) and is adapted during burn-in
only, towards 25% acceptance; after burn-in the chain is a plain RW-MH.

Outputs: draws, R-hat and bulk ESS per parameter (arviz), acceptance rates and the
5/50/95% quantiles that define the acceptable range.

Usage:
    python -m estimation.quasi_bayes --fit estimation/results/p3_10/summary.json
                                     [--draws 10000 --burn 5000 --chains 4]
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd

from estimation.irf_matching import (
    LOWER,
    NAMES,
    RESULTS_DIR,
    UPPER,
    Spec,
    build_targets,
    residuals,
    spec_from_summary,
)

TARGET_ACCEPT = 0.25
ADAPT_EVERY = 100
EIG_FLOOR = 1e-8            # relative to the largest Hessian eigenvalue
MAX_STEP_SHARE = 0.25       # proposal sd <= this share of the box width


def _box(spec):
    """(lower, upper) of the matched parameters (spec.names; the 25 NAMES when spec is None)."""
    return (LOWER, UPPER) if spec is None else (spec.lower, spec.upper)


def jacobian(x, spec, targets, rel=1e-5):
    """Central-difference Jacobian of the weighted residuals at x (columns = spec.names)."""
    LOWER, UPPER = _box(spec)
    x = np.asarray(x, float)
    cols = []
    for i in range(len(x)):
        h = rel * max(abs(x[i]), 1e-3)
        lo, hi = x.copy(), x.copy()
        lo[i], hi[i] = max(x[i] - h, LOWER[i]), min(x[i] + h, UPPER[i])
        cols.append((residuals(hi, spec, targets) - residuals(lo, spec, targets)) / (hi[i] - lo[i]))
    return np.column_stack(cols)


def proposal_cov(jac, lower=LOWER, upper=UPPER):
    """(Jac' Jac)^-1 with floored eigenvalues and per-parameter sd capped at MAX_STEP_SHARE x box width."""
    H = jac.T @ jac
    w, V = np.linalg.eigh(H)
    w = np.maximum(w, EIG_FLOOR * w.max())
    C = (V / w) @ V.T
    sd = np.sqrt(np.diag(C))
    cap = np.minimum(1.0, MAX_STEP_SHARE * (upper - lower) / sd)
    return C * np.outer(cap, cap)


def log_quasi_post(x, spec, targets):
    LOWER, UPPER = _box(spec)
    if np.any(x <= LOWER) or np.any(x >= UPPER):
        return -np.inf
    r = residuals(x, spec, targets)
    if np.all(r == 1e3):                                     # no unique stable solution (FAIL_RESIDUAL)
        return -np.inf
    return -0.5 * float(r @ r)


def run_chain(x0, cov, spec, targets, draws, burn, seed, scale=None):
    """One RW-MH chain. Returns (draws x d array, J per draw, acceptance after burn-in, final scale)."""
    rng = np.random.default_rng(seed)
    d = len(x0)
    scale = 2.38 / np.sqrt(d) if scale is None else scale
    L = np.linalg.cholesky(cov)
    x, lp = np.array(x0, float), log_quasi_post(np.asarray(x0, float), spec, targets)
    if not np.isfinite(lp):
        raise ValueError("chain start has no finite quasi-posterior")
    out, J = np.empty((draws, d)), np.empty(draws)
    acc_window, accepted = 0, 0
    for it in range(burn + draws):
        y = x + scale * (L @ rng.standard_normal(d))
        lq = log_quasi_post(y, spec, targets)
        ok = np.log(rng.uniform()) < lq - lp
        if ok:
            x, lp = y, lq
        if it < burn:
            acc_window += ok
            if (it + 1) % ADAPT_EVERY == 0:
                scale *= np.exp((acc_window / ADAPT_EVERY - TARGET_ACCEPT) * 2)
                acc_window = 0
        else:
            accepted += ok
            out[it - burn], J[it - burn] = x, -2 * lp
    return out, J, accepted / max(draws, 1), scale


def _chain_job(args):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    x0, cov, key, draws, burn, seed = args
    spec = Spec(**key)
    return run_chain(x0, cov, spec, build_targets(spec), draws, burn, seed)


def starts(x_hat, cov, n, spec, targets, seed=0, spread=2.0, max_tries=1000):
    """n overdispersed starting points (N(x_hat, spread^2 cov)) with a finite quasi-posterior."""
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(cov)
    out = []
    for _ in range(max_tries):
        y = x_hat + spread * (L @ rng.standard_normal(len(x_hat)))
        if np.isfinite(log_quasi_post(y, spec, targets)):
            out.append(y)
            if len(out) == n:
                return out
    raise RuntimeError("could not find overdispersed starting points")


def diagnostics(chains, names=NAMES):
    """DataFrame per parameter: q05, q50, q95, mean, sd, R-hat (rank-normalised split), bulk ESS.

    chains: array (n_chains, n_draws, d)."""
    rows = []
    for i, k in enumerate(names):
        c = chains[:, :, i]
        q = np.quantile(c, [0.05, 0.5, 0.95])
        rows.append({"parameter": k, "q05": q[0], "q50": q[1], "q95": q[2], "mean": c.mean(), "sd": c.std(),
                     "rhat": float(az.rhat(c)), "ess_bulk": float(az.ess(c))})
    return pd.DataFrame(rows).set_index("parameter")


def run(fit_summary, label, draws=10000, burn=5000, n_chains=4, seed=0, out=RESULTS_DIR / "p3_11"):
    out.mkdir(parents=True, exist_ok=True)
    s = json.loads(Path(fit_summary).read_text())["readings"][label]
    spec = spec_from_summary(s)
    targets = build_targets(spec)
    lower, upper = spec.lower, spec.upper
    x_hat = np.array([s["theta"][k] for k in spec.names])
    x_hat = np.clip(x_hat, lower + 1e-6 * (upper - lower), upper - 1e-6 * (upper - lower))
    cov = proposal_cov(jacobian(x_hat, spec, targets), lower, upper)
    x0s = starts(x_hat, cov, n_chains, spec, targets, seed)
    key = {k: v for k, v in s["spec"].items()}
    key["tiers"], key["extra"] = tuple(key["tiers"]), tuple(key["extra"])
    jobs = [(x0, cov, key, draws, burn, seed + 1 + c) for c, x0 in enumerate(x0s)]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=n_chains) as pool:
        res = list(pool.map(_chain_job, jobs))
    chains = np.stack([r[0] for r in res])
    J = np.stack([r[1] for r in res])
    np.savez_compressed(out / "draws.npz", draws=chains, J=J, names=np.array(spec.names),
                        x_hat=x_hat, cov=cov)
    diag = diagnostics(chains, spec.names)
    diag.to_csv(out / "ranges.csv")
    meta = {"label": label, "draws": draws, "burn": burn, "chains": n_chains, "seed": seed,
            "acceptance": [r[2] for r in res], "scale": [r[3] for r in res],
            "J_hat": float(s["J"]), "J_quantiles": np.quantile(J, [0.05, 0.5, 0.95]).tolist(),
            "max_rhat": float(diag["rhat"].max()), "min_ess": float(diag["ess_bulk"].min()),
            "seconds": time.perf_counter() - t0}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return diag, meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fit", type=Path, default=RESULTS_DIR / "p3_10" / "summary.json")
    ap.add_argument("--label", default=None, help="reading to sample (default: the best P3.10 fit)")
    ap.add_argument("--draws", type=int, default=10000)
    ap.add_argument("--burn", type=int, default=5000)
    ap.add_argument("--chains", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "p3_11")
    a = ap.parse_args(argv)
    label = a.label or min(json.loads(a.fit.read_text())["readings"].items(), key=lambda kv: kv[1]["J"])[0]
    diag, meta = run(a.fit, label, a.draws, a.burn, a.chains, a.seed, a.out)
    print(f"[p3.11] {label}: acceptance {np.round(meta['acceptance'], 3)}, max R-hat {meta['max_rhat']:.3f}, "
          f"min ESS {meta['min_ess']:.0f}, {meta['seconds']:.0f}s")
    print(diag.round(4).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
