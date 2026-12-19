"""Prior predictive check (plan task P3.16).

Draw n parameter vectors from config/priors.yaml (every other value at its
placeholder), solve under both policies, and record:
- the share of determinate draws;
- the share of determinate draws passing *every* README benchmark statement
  (analysis.verification.check_benchmarks), and the pass rate per statement
  (plan: >= ~70%);
- coverage: the share of the published chart points (h = 0..20, P3.10 targets,
  `dot_ls_reading` as chosen in P3.10) inside the 5-95% prior predictive band, and
  whether each hard text target's statistic lies inside its prior predictive band.

Usage:
    python -m estimation.prior_predictive [--draws 2000] [--reading quarterly] [--unanticipated]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.targets import statistic
from analysis.verification import check_benchmarks
from estimation.irf_matching import RESULTS_DIR, Spec, build_targets, responses
from estimation.priors import Priors
from model.irf import irfs
from model.solver import solve

BENCH_SHOCKS = ("RES_Y", "RES_PIE", "RES_DOT_LS", "RES_RS_DIFF", "RES_G", "RES_LGDP_BAR")


def draw_outcomes(priors, spec, n=1000, seed=0):
    """(benchmarks DataFrame (draw x statement), chart array (draw x point), text array (draw x target))."""
    rng = np.random.default_rng(seed)
    targets = build_targets(spec)
    texts = [t for t in targets.text if t["tier"] == "hard" and t["stat"] in ("value", "mean", "min", "max")]
    sample = priors.sample(n, rng)
    bench, charts, stats_, ok = [], [], [], []
    for _, row in sample.iterrows():
        p = priors.apply(spec.base, row)
        sol = solve(p, "endogenous", financial=False)
        res = responses(None, spec, targets, params=p) if sol.determinate else None
        if res is None:
            ok.append(False)
            continue
        ok.append(True)
        bench.append(dict(check_benchmarks(irfs(sol, BENCH_SHOCKS))))
        charts.append(np.concatenate([res[e][v].to_numpy()[h] * sc
                                      for e, v, h, _, _, sc, _ in targets.chart]))
        stats_.append([statistic(res[t["experiment"]][t["variable"]], t["stat"], t.get("h")) for t in texts])
    return (np.array(ok), pd.DataFrame(bench), np.array(charts), np.array(stats_), targets, texts)


def summarise(ok, bench, charts, stats_, targets, texts, level=0.90):
    lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
    value = np.concatenate([c[3] for c in targets.chart])
    lo, hi = np.quantile(charts, [lo_q, hi_q], axis=0)
    inside = (value >= lo) & (value <= hi)
    series = np.concatenate([[c[6]] * len(c[2]) for c in targets.chart])
    tlo, thi = np.quantile(stats_, [lo_q, hi_q], axis=0)
    text = [{"id": t["id"], "target": t["value"], "q05": a, "q95": b, "inside": bool(a <= t["value"] <= b)}
            for t, a, b in zip(texts, tlo, thi, strict=True)]
    return {
        "draws": int(len(ok)), "determinate_share": float(ok.mean()),
        "all_benchmarks_share": float(bench.all(axis=1).mean()),
        "benchmark_pass_rates": bench.mean().round(3).to_dict(),
        "chart_coverage": float(inside.mean()),
        "chart_coverage_by_series": pd.Series(inside).groupby(series).mean().round(3).to_dict(),
        "text_targets": text,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reading", default="annualised")
    ap.add_argument("--unanticipated", action="store_true")
    ap.add_argument("--out", default=str(RESULTS_DIR / "p3_16"))
    a = ap.parse_args(argv)
    spec = Spec(not a.unanticipated, a.reading, secondary="band2014")       # Q15 decision
    out = summarise(*draw_outcomes(Priors.load(), spec, a.draws, a.seed))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "chart_coverage_by_series"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
