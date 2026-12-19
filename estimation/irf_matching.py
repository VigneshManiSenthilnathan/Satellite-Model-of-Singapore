"""Minimum-distance IRF matching to the published MAS charts and text (plan task P3.10).

Finds the 25 matched parameters theta (session-4 list; the decision says 24, Q16) minimising

    J(theta) = sum_i ((m_i(theta) - mhat_i) / sigma_i)^2 = r(theta)' r(theta)

over the P3.1-P3.4 targets: digitised chart points h = 0..20 (Chart 5.1(c) and the
Chart 6.1 GDPF input excluded), the 2014 'hard' text targets, and the 2011
'secondary' ones with variance x 4 (sigma x 2). Q15 decision (2026-12-19): the 2011
magnitudes get the 2014 one-decimal band (secondary='band2014') and the YF closure
persistence rho_yf is matched too in the unanticipated readings (``decided_specs``).
Timing targets (argmin/argmax) and the 'below' inequality cost nothing when met; a miss costs the smooth gap
((x[h*] - extreme) / sigma_ref)^2, or (max(0, mean - bound) / sigma_ref)^2, with
sigma_ref the sigma of the matching magnitude target (session-5 decision).

Every other parameter stays at its placeholder (config/placeholder_params.yaml).
Steady states are fixed at the P3.0 values, but IRFs and the Chart 6.1 deviations
do not depend on them (linear model in deviations; tested).

Two open readings are spec options, fitted both ways:
- Q13 ``anticipated``: the Chart 6.1 YF path known in quarter 0 (news shocks) or a
  sequence of surprises (agents expect YF to decay at rho_yf);
- Q12 ``dot_ls_reading``: Charts 5.3(c)/5.4(c) in DOT_LS units ('annualised', % p.a.)
  or DOT_LS/4 ('quarterly').

Solves use solve(..., financial=False): exact for these experiments, ~13x faster.

Usage:
    python -m estimation.irf_matching [--starts 24] [--workers 8] [--out estimation/results/p3_10]
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from analysis.targets import check_text_targets, load_charts, load_scenarios, load_text_targets
from model.equations import SMSParams
from model.simulate import simulate
from model.solver import solve

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "estimation" / "results"
H_MAX = 20                         # chart points used (session-4 decision)
HORIZON = 40                       # text min/max are over h = 0..40
SECONDARY_SIGMA_SCALE = 2.0        # 2011 targets: variance x 4
FAIL_RESIDUAL = 1e3                # residual per target when the model has no unique stable solution
RESTARTS = 30                      # least_squares restarts per start (fit_one)
QUARTERLY_DOT_LS_SERIES = ("chart_5_3_sneer_appreciation", "chart_5_4_sneer_appreciation")
CHART_SHOCKS = ("RES_Y", "RES_PIE", "RES_DOT_LS", "RES_RS_DIFF", "RES_G", "RES_LGDP_BAR")

# Matched parameters and their wide, sign-respecting bounds (README sign table; session-5 decision).
UNIT = (1e-3, 0.999)
POS = (1e-4, 10.0)
SIG = (1e-4, 10.0)
BOUNDS = {
    "tau": UNIT, "beta1": POS, "beta2": POS, "beta3": POS, "beta4": POS, "beta5": POS,
    "lambda1": UNIT, "lambda2": POS, "lambda3": POS, "lambda4": POS, "lambda5": POS,
    "gamma1": UNIT, "gamma2": POS, "gamma3": POS, "gamma4": POS,
    "kappa": (1e-3, 1.0), "psi1": UNIT, "alpha1": UNIT, "alpha2": (-10.0, -1e-4),
    **{f"sigma_{s}": SIG for s in CHART_SHOCKS},
}
NAMES = tuple(BOUNDS)
LOWER = np.array([BOUNDS[k][0] for k in NAMES])
UPPER = np.array([BOUNDS[k][1] for k in NAMES])
# Fixed parameters a diagnostic Spec may free, and 2011-target treatments (Q15 round, session 6).
EXTRA_BOUNDS = {"rho_yf": UNIT}
SECONDARY_MODES = ("full", "timing", "band2014")
BAND_2014 = 0.05                   # +/- half of 0.1, the 2014 text precision (one decimal)


@dataclass(frozen=True)
class Spec:
    """One reading of the targets (Q12, Q13) and the fixed parameters."""

    anticipated: bool = True
    dot_ls_reading: str = "annualised"        # or "quarterly" (chart = DOT_LS / 4)
    h_max: int = H_MAX
    tiers: tuple = ("hard", "secondary")     # text tiers used; ("hard",) only for diagnostics
    secondary: str = "full"                  # 2011 targets: full | timing | band2014 (decided, Q15)
    extra: tuple = ()                        # fixed parameters also matched, e.g. ("rho_yf",)
    base: SMSParams = field(default=None, compare=False, hash=False, repr=False)

    def __post_init__(self):
        if self.dot_ls_reading not in ("annualised", "quarterly"):
            raise ValueError(f"dot_ls_reading: 'annualised' or 'quarterly', not {self.dot_ls_reading!r}")
        if self.secondary not in SECONDARY_MODES:
            raise ValueError(f"secondary must be one of {SECONDARY_MODES}, not {self.secondary!r}")
        unknown = set(self.extra) - set(EXTRA_BOUNDS)
        if unknown:
            raise ValueError(f"cannot free {sorted(unknown)}; known: {sorted(EXTRA_BOUNDS)}")
        if self.base is None:                       # placeholders + calibration, loaded once
            object.__setattr__(self, "base", SMSParams.load())

    @property
    def label(self):
        tag = "" if set(self.tiers) == {"hard", "secondary"} else "/" + "+".join(self.tiers)
        tag += "" if self.secondary == "full" else f"/2011={self.secondary}"
        tag += "".join(f"/free={k}" for k in self.extra)
        return f"{'anticipated' if self.anticipated else 'unanticipated'}/{self.dot_ls_reading}{tag}"

    def params(self):
        return self.base

    @property
    def names(self):
        return NAMES + tuple(self.extra)

    @property
    def lower(self):
        return np.concatenate([LOWER, [EXTRA_BOUNDS[k][0] for k in self.extra]])

    @property
    def upper(self):
        return np.concatenate([UPPER, [EXTRA_BOUNDS[k][1] for k in self.extra]])


def theta_of(p, names=NAMES):
    """Matched-parameter vector of an SMSParams."""
    return np.array([p.sigma[k[6:]] if k.startswith("sigma_") else getattr(p, k) for k in names])


def params_of(theta, base, names=NAMES):
    """SMSParams with the matched parameters (names) set to theta."""
    kw = {k: float(v) for k, v in zip(names, theta, strict=True) if not k.startswith("sigma_")}
    sig = {k[6:]: float(v) for k, v in zip(names, theta, strict=True) if k.startswith("sigma_")}
    return base.replace(**kw, sigma=sig)


# --- targets ---------------------------------------------------------------------------------------

@dataclass
class Targets:
    chart: list          # [(experiment, variable, h array, value array, sigma array, scale, series)]
    text: list           # target dicts + sigma_w (weighting sigma) and sigma_ref (timing / below)
    scenario: dict       # Chart 6.1 YF path

    @property
    def size(self):
        return sum(len(c[2]) for c in self.chart) + len(self.text)


def build_targets(spec):
    charts = load_charts()
    charts = charts[charts["h"] <= spec.h_max]
    chart = []
    for series, g in charts.groupby("series", sort=False):
        scale = 0.25 if spec.dot_ls_reading == "quarterly" and series in QUARTERLY_DOT_LS_SERIES else 1.0
        chart.append((g["experiment"].iloc[0], g["variable"].iloc[0], g["h"].to_numpy(int),
                      g["value"].to_numpy(float), g["sigma"].to_numpy(float), scale, series))
    texts = load_text_targets(tiers=spec.tiers)
    if spec.secondary == "band2014":                 # 2011 magnitudes get the 2014 one-decimal band
        texts = [{**t, "band": BAND_2014, "sigma": BAND_2014 / 2}
                 if t["tier"] == "secondary" and t["stat"] in ("value", "mean", "min", "max") else t
                 for t in texts]
    tier_scale = {"hard": 1.0, "secondary": SECONDARY_SIGMA_SCALE}
    ref_stat = {"argmin": "min", "argmax": "max", "below": "mean"}
    out = []
    for t in texts:
        t = dict(t)
        if t["stat"] in ref_stat:
            same = [u for u in texts if u["experiment"] == t["experiment"] and u["variable"] == t["variable"]
                    and u["stat"] == ref_stat[t["stat"]]]
            same.sort(key=lambda u: u["tier"] != t["tier"])            # prefer the same tier
            if not same:
                raise ValueError(f"no magnitude target to scale timing target {t['id']}")
            t["sigma_ref"] = same[0]["band"] / 2 * tier_scale[t["tier"]]
        else:
            t["sigma_w"] = t["sigma"] * tier_scale[t["tier"]]
            if spec.secondary == "timing" and t["tier"] == "secondary":
                continue                             # 2011 targets as sign/timing checks only
        out.append(t)
    return Targets(chart, out, load_scenarios()["chart_6_1"])


# --- model responses --------------------------------------------------------------------------------

def _needed(targets):
    need = {}
    for exp, var, *_ in targets.chart:
        need.setdefault(exp, set()).add(var)
    for t in targets.text:
        need.setdefault(t["experiment"], set()).add(t["variable"])
    return {k: sorted(v) for k, v in need.items()}


def responses(theta, spec, targets, variables=None, params=None):
    """{experiment: DataFrame h = 0..40} at theta (or at a full SMSParams `params`), or None without a
    unique stable solution."""
    p = params if params is not None else params_of(theta, spec.params(), spec.names)
    need = variables or _needed(targets)
    out = {}
    sol = solve(p, "endogenous", financial=False)
    if not sol.determinate:
        return None
    exo = solve(p, "exogenous", financial=False)
    if not exo.determinate:
        return None
    path = targets.scenario["exog"]["YF"]
    for exp, vars_ in need.items():
        if exp.startswith("irf:"):
            shock = exp[4:]
            rows, k = sol.index(vars_), sol.shocks.index(shock)
            x = sol.R[:, k] * p.sigma[shock]
            arr = np.empty((HORIZON + 1, len(vars_)))
            for h in range(HORIZON + 1):
                arr[h] = x[rows]
                x = sol.T @ x
            out[exp] = pd.DataFrame(arr, columns=vars_)
        else:
            s = sol if exp.endswith(":endogenous") else exo
            out[exp] = simulate(s, HORIZON + 1, exog={"YF": (path, "RES_YF")},
                                anticipated=spec.anticipated, variables=vars_).reset_index(drop=True)
    return out


def residuals_from(res, targets):
    """Weighted residual vector r (J = r'r) from model responses."""
    arrays = {exp: (df.to_numpy(), {c: i for i, c in enumerate(df.columns)}) for exp, df in res.items()}

    def path(exp, var):
        a, col = arrays[exp]
        return a[:, col[var]]

    r = []
    for exp, var, h, value, sigma, scale, _ in targets.chart:
        r.append((path(exp, var)[h] * scale - value) / sigma)
    tr = []
    for t in targets.text:
        x = path(t["experiment"], t["variable"])
        stat, target = t["stat"], t["value"]
        if stat == "value":
            tr.append((x[t["h"]] - target) / t["sigma_w"])
        elif stat == "mean":
            tr.append((x[t["h"][0]:t["h"][1] + 1].mean() - target) / t["sigma_w"])
        elif stat in ("min", "max"):
            tr.append((getattr(x, stat)() - target) / t["sigma_w"])
        elif stat == "argmin":
            tr.append((x[target] - x.min()) / t["sigma_ref"])
        elif stat == "argmax":
            tr.append((x.max() - x[target]) / t["sigma_ref"])
        elif stat == "below":
            tr.append(max(0.0, x[t["h"][0]:t["h"][1] + 1].mean() - target) / t["sigma_ref"])
        else:
            raise ValueError(f"unknown statistic {stat!r}")
    return np.concatenate([*r, np.array(tr)])


def residuals(theta, spec, targets):
    res = responses(theta, spec, targets)
    if res is None:
        return np.full(targets.size, FAIL_RESIDUAL)
    return residuals_from(res, targets)


def objective(theta, spec, targets):
    r = residuals(theta, spec, targets)
    return float(r @ r)


def contributions(theta, spec, targets):
    """Long frame of each target's contribution to J (series or text id, h, model, target, sigma, r^2)."""
    res = responses(theta, spec, targets)
    rows = []
    for exp, var, h, value, sigma, scale, series in targets.chart:
        m = res[exp][var].to_numpy()[h] * scale
        rows += [{"target": series, "kind": "chart", "experiment": exp, "variable": var, "h": int(hh),
                  "model": mm, "value": vv, "sigma": ss, "r2": ((mm - vv) / ss) ** 2}
                 for hh, mm, vv, ss in zip(h, m, value, sigma, strict=True)]
    r_text = residuals_from(res, targets)[-len(targets.text):]
    for t, rr in zip(targets.text, r_text, strict=True):
        rows.append({"target": t["id"], "kind": f"text:{t['tier']}:{t['stat']}",
                     "experiment": t["experiment"],
                     "variable": t["variable"], "h": None, "model": None, "value": t["value"],
                     "sigma": t.get("sigma_w", t.get("sigma_ref")), "r2": rr ** 2})
    return pd.DataFrame(rows)


def check_hard_targets(theta, spec, targets):
    """check_text_targets on the model at theta (Phase 3 exit criterion)."""
    return check_text_targets(responses(theta, spec, targets), load_text_targets(tiers=("hard",)))


# --- optimisation -----------------------------------------------------------------------------------

def random_starts(n, spec, targets, seed=0, max_tries=200):
    """n determinate starting points: the placeholders, then uniform draws in a plausible box."""
    rng = np.random.default_rng(seed)
    base = theta_of(spec.params(), spec.names)
    L, U = spec.lower, spec.upper
    starts = [np.clip(base, L, U)]
    lo = np.where(L > 0, np.maximum(L, base / 3), base * 3)        # alpha2 < 0
    hi = np.where(L > 0, np.minimum(U, base * 3), base / 3)
    unit = U < 1.0 + 1e-12
    lo[unit], hi[unit] = 0.05, 0.95
    tries = 0
    while len(starts) < n and tries < max_tries * n:
        tries += 1
        x = rng.uniform(lo, hi)
        if responses(x, spec, targets, variables={"irf:RES_Y": ["Y"]}) is not None:
            starts.append(x)
    return starts


def fit_one(x0, spec, targets, max_nfev=3000, restarts=0, rel_gain=1e-4):
    """least_squares (trf, unbounded) in logit coordinates z = to_z(x), so the box bounds never bind
    (bounded trf stalled at the box edges), restarted from its own end point while J falls by more than
    rel_gain (a step into a region without a stable solution collapses the trust region). Returns a dict."""
    t0 = time.perf_counter()
    L, U = spec.lower, spec.upper
    z, nfev, J = to_z(x0, L, U), 0, np.inf

    def fun(zz):
        return residuals(from_z(zz, L, U), spec, targets)

    for _ in range(restarts + 1):
        fit = least_squares(fun, z, method="trf", x_scale="jac", diff_step=1e-6, max_nfev=max_nfev,
                            xtol=1e-10, ftol=1e-10)
        nfev += int(fit.nfev)
        gain, J, z = J - 2 * fit.cost, float(2 * fit.cost), fit.x
        if gain <= rel_gain * J:
            break
    return {"x": from_z(z, L, U), "J": J, "nfev": nfev, "status": int(fit.status), "message": fit.message,
            "seconds": time.perf_counter() - t0, "x0": x0}


Z_CLIP = 30.0


def to_z(x, lower=LOWER, upper=UPPER):
    """Logit of the position inside the box (bounds -> +/- Z_CLIP)."""
    u = np.clip((np.asarray(x, float) - lower) / (upper - lower), 1e-13, 1 - 1e-13)
    return np.clip(np.log(u / (1 - u)), -Z_CLIP, Z_CLIP)


def from_z(z, lower=LOWER, upper=UPPER):
    return lower + (upper - lower) / (1 + np.exp(-np.clip(z, -Z_CLIP, Z_CLIP)))


def _fit_job(args):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    x0, key = args
    spec = Spec(**key)
    return fit_one(x0, spec, build_targets(spec), restarts=RESTARTS)


def at_bounds(x, spec=None, rel=1e-3):
    names, L, U = (NAMES, LOWER, UPPER) if spec is None else (spec.names, spec.lower, spec.upper)
    return [k for k, v, lo, hi in zip(names, x, L, U, strict=True)
            if v - lo < rel * (hi - lo) or hi - v < rel * (hi - lo)]


def _key(spec):
    return {"anticipated": spec.anticipated, "dot_ls_reading": spec.dot_ls_reading, "tiers": spec.tiers,
            "secondary": spec.secondary, "extra": spec.extra}


def readings(**kw):
    """The four Q12 x Q13 readings with the other Spec options fixed."""
    return [Spec(a, r, **kw) for a in (True, False) for r in ("annualised", "quarterly")]


def decided_specs():
    """Q15 decision (2026-12-19): 2011 magnitudes at the 2014 band; rho_yf matched where it matters.

    rho_yf only shapes expectations of a surprise YF path, so it is freed in the unanticipated
    readings and stays at its placeholder in the anticipated ones (where it has no effect)."""
    return [Spec(a, r, secondary="band2014", extra=() if a else ("rho_yf",))
            for a in (True, False) for r in ("annualised", "quarterly")]


def spec_from_summary(entry):
    """The Spec a P3.10 summary.json reading was fitted under."""
    key = dict(entry["spec"])
    key["tiers"], key["extra"] = tuple(key["tiers"]), tuple(key["extra"])
    return Spec(**key)


def run(starts=16, workers=8, seed=0, out=RESULTS_DIR / "p3_10", specs=None):
    """Multistart fit for each Spec (default: the four Q12 x Q13 readings); saves fits and best estimates."""
    out.mkdir(parents=True, exist_ok=True)
    specs = specs or readings()
    jobs = []
    for spec in specs:
        jobs += [(x0, _key(spec)) for x0 in random_starts(starts, spec, build_targets(spec), seed=seed)]
    print(f"[p3.10] {len(jobs)} fits ({starts} starts x {len(specs)} specs) on {workers} workers", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for (_, key), f in zip(jobs, pool.map(_fit_job, jobs), strict=True):
            spec = Spec(**key)
            rows.append({"label": spec.label, "J": f["J"], "nfev": f["nfev"],
                         "seconds": round(f["seconds"], 1), "status": f["status"],
                         **dict(zip(spec.names, f["x"], strict=True))})
            print(f"  {spec.label:50s} J {f['J']:12.2f}  nfev {f['nfev']:5d}  {f['seconds']:6.1f}s",
                  flush=True)
    fits = pd.DataFrame(rows)
    fits.to_csv(out / "fits.csv", index=False)
    summary = {"readings": {}}
    for spec in specs:
        g = fits[fits["label"] == spec.label]
        b = g.loc[g["J"].idxmin()]
        targets = build_targets(spec)
        x = b[list(spec.names)].to_numpy(float)
        checks = check_hard_targets(x, spec, targets)
        summary["readings"][spec.label] = {
            "J": float(b["J"]), "spec": _key(spec), "names": list(spec.names),
            "theta": dict(zip(spec.names, x.tolist(), strict=True)), "at_bounds": at_bounds(x, spec),
            "hard_targets": [{"id": i, "model": v, "target": t, "band": bd, "passed": ok}
                             for i, _, v, t, bd, ok in checks],
            "n_converged_within_1pct": int((g["J"] <= 1.01 * b["J"]).sum()), "n_starts": len(g),
        }
        name = spec.label.replace("/", "_").replace("=", "-")
        contributions(x, spec, targets).to_csv(out / f"contributions_{name}.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    return fits, summary


# Q15 diagnostic round (session 6): name -> (Spec options, readings: None = all four, False = unanticipated)
Q15_VARIANTS = {
    "timing": ({"secondary": "timing"}, None),
    "band2014": ({"secondary": "band2014"}, None),
    "timing_rho_yf": ({"secondary": "timing", "extra": ("rho_yf",)}, False),
    "band2014_rho_yf": ({"secondary": "band2014", "extra": ("rho_yf",)}, False),
}


def q15_specs(names=tuple(Q15_VARIANTS)):
    """Specs of the Q15 round; rho_yf matters only for the unanticipated readings."""
    out = []
    for n in names:
        kw, anticipated = Q15_VARIANTS[n]
        out += [s for s in readings(**kw) if anticipated is None or s.anticipated == anticipated]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--starts", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "p3_10")
    ap.add_argument("--hard-only", action="store_true", help="diagnostic: 2014 targets only (no 2011)")
    ap.add_argument("--q15", action="store_true", help="diagnostic round Q15_VARIANTS (session 6)")
    a = ap.parse_args(argv)
    specs = q15_specs() if a.q15 else readings(tiers=("hard",)) if a.hard_only else decided_specs()
    _, summary = run(a.starts, a.workers, a.seed, a.out, specs)
    for label, s in summary["readings"].items():
        miss = [h["id"] for h in s["hard_targets"] if not h["passed"]]
        print(f"{label:50s} J {s['J']:10.2f}  hard misses {len(miss)}: {miss}  at bounds {s['at_bounds']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
