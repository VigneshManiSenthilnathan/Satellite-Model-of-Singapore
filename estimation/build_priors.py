"""Build config/priors.yaml from the Phase 3 evidence (plan task P3.15).

Rules (user decisions 2026-12-19):

- **Matched parameters** (the 25 P3.10 parameters plus rho_yf): centre = the accepted P3.10
  estimate (the P3.11 median if P3.10 sits on its box bound); sd = the smallest value
  >= FLOOR x |centre| whose 90% prior interval covers the P3.11 5-95% range and every P3.14
  single-equation estimate (replication sample) that lies in the parameter's domain. The
  policy-rule gammas follow the same rule: centred on P3.10, wide enough to cover P3.14.
- **Unmatched parameters and shock sigmas**: centre = the P3.13 literature value where one
  exists, else the placeholder (``UNMATCHED``); sd = LOOSE x |centre| (beta sd capped).
- **Trend-shock sigmas of unmatched blocks** (UNR, exchange-rate, CSI and real-rate trends):
  uncalibrated centres (placeholder / literature) with wide priors, sd = TREND_WIDE x centre,
  so the P4 data decide (user decision 2026-12-19). Not scaled to HP(1600): MAS's own GDP
  trend is not HP-smooth (Chart 5.6 is a one-sd level shock of ~0.83%, kept from P3.10).
  ``trend_report`` compares every smoothed trend with HP(1600) for information only;
  ``calibrate_trends`` (``--hp-calibrate``) keeps the HP signal-to-noise scaling as an option.
- Families: beta on (0, 1), gamma on (0, inf), neg_gamma for alpha2, invgamma for sigmas,
  normal for omega (sign free).

Usage:
    python -m estimation.build_priors [--fit estimation/results/p3_10/summary.json]
                                      [--ranges estimation/results/p3_11/ranges.csv]
                                      [--out config/priors.yaml]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from estimation.irf_matching import RESULTS_DIR, params_of, spec_from_summary
from estimation.priors import PRIORS_PATH, Prior, frozen

FLOOR = 0.25                 # matched: sd >= 25% of |centre|
LOOSE = 0.50                 # unmatched: sd = 50% of |centre|
BETA_SD_CAP = 0.7            # beta sd <= 0.7 sqrt(m(1-m)) (keeps both shape parameters > ~1)
LEVEL = 0.90
OMEGA_SD = 0.20              # omega: normal, sign free -> sd wide enough to straddle 0
TREND_WIDE = 1.00            # unmatched trend-shock sigmas: sd = 100% of the centre

# family of each matched parameter (P3.10 box: UNIT / (0, 1] -> beta; POS -> gamma)
BETA_PARAMS = {"tau", "lambda1", "gamma1", "kappa", "psi1", "alpha1", "rho_yf"}

# Unmatched: name -> (dist, centre, source). Literature values from config/literature_priors.yaml.
UNMATCHED = {
    "mu": ("gamma", 2.80, "placeholder (LEI10: mu/4 x theta2 ~ 0.09 output loss per 1 pp capital)"),
    "alpha3": ("beta", 0.20, "placeholder (TUNED P2.11); no literature counterpart (P3.13)"),
    "alpha4": ("beta", 0.2214,
               "P3.13: MC08 median of eu/ja/us posterior modes 0.101/0.221/0.365, Table 1 p.35"),
    "rho": ("beta", 0.20, "P3.13: GPM6 EA6 calibration, Table 1 p.47"),
    "psi2": ("beta", 0.05, "P3.13: GPM6 EA6/LA6/RC6 calibration (chi), Table 1 p.47"),
    "beta6": ("gamma", 0.30, "placeholder (ASSUME); no literature counterpart (P3.13)"),
    "omega": ("normal", -0.10, "placeholder (ASSUME, session 3); sign free; no literature counterpart"),
    "theta1": ("beta", 0.90, "placeholder (ASSUME); no literature counterpart (P3.13)"),
    "theta2": ("gamma", 0.13, "P3.13: LEI10 ~13 bp lending spread per 1 pp capital ratio"),
    "lambda6": ("gamma", 0.10, "placeholder (ASSUME); no literature counterpart (P3.13)"),
    "rho_rr_us": ("beta", 0.80, "placeholder (ASSUME: US real-rate gap AR(1))"),
    "rho_rr_us_bar": ("beta", 0.05, "placeholder (ASSUME: US r* reverts slowly)"),
}
UNMATCHED_SIGMA = {
    "RES_UNR_BAR": (0.05, "placeholder"), "RES_UNR_G": (0.02, "placeholder"),
    "RES_RR_BAR": (0.10, "placeholder"), "RES_LS_BAR": (0.50, "placeholder"),
    "RES_LZ_BAR": (0.50, "placeholder"),
    "RES_DOT_LZ_BAR": (0.0994, "P3.13: GPM6 EA6 posterior mode, Table 5 p.51"),
    "RES_DOT_LS_BAR": (0.50, "placeholder"), "RES_CSI_GAP": (0.10, "placeholder"),
    "RES_CSI_BAR": (0.05, "placeholder"), "RES_CAPREQ_BAR": (0.10, "placeholder"),
    "RES_UNR_GAP": (0.0724, "P3.13: MC08 median Okun residual, Table 4 p.38"),
    "RES_LCPIF": (0.50, "placeholder (foreign closure)"), "RES_YF": (0.50, "placeholder (foreign closure)"),
    "RES_RR_US": (0.30, "placeholder (foreign closure)"),
    "RES_RR_US_BAR": (0.05, "placeholder (foreign closure)"),
}

# Signal-to-noise blocks: observable, trend, the trend shocks scaled together
TREND_BLOCKS = {
    "UNR": ("UNR", "UNR_BAR", ("RES_UNR_BAR", "RES_UNR_G")),
    "LS": ("LS", "LS_BAR", ("RES_LS_BAR", "RES_DOT_LS_BAR", "RES_LZ_BAR", "RES_DOT_LZ_BAR")),
    "CSI": ("CSI", "CSI_BAR", ("RES_CSI_BAR",)),
    "RR": ("RR", "RR_BAR", ("RES_RR_BAR",)),
}
HP_CHECK = ("LGDP", "LGDP_BAR")


def family(name):
    if name.startswith("sigma_"):
        return "invgamma"
    if name == "alpha2":
        return "neg_gamma"
    return "beta" if name in BETA_PARAMS else "gamma"


def in_domain(dist, x):
    return {"beta": 0 < x < 1, "gamma": x > 0, "invgamma": x > 0, "neg_gamma": x < 0}.get(dist, True)


def sd_cap(dist, mean):
    return BETA_SD_CAP * np.sqrt(mean * (1 - mean)) if dist == "beta" else np.inf


def interval(dist, mean, sd, level=LEVEL):
    return Prior("x", dist, mean, sd, "-").interval(level)


def covering_sd(dist, mean, cover, floor_share=FLOOR, step=1.05, max_iter=400):
    """(sd, covered): the smallest sd >= floor_share |mean| (on a x1.05 grid) whose 90% interval
    contains every value in `cover`; at the beta cap, (cap, False) if it still does not."""
    cap = sd_cap(dist, mean)
    sd = min(floor_share * abs(mean), cap)
    lo, hi = (min(cover), max(cover)) if len(cover) else (mean, mean)
    for _ in range(max_iter):
        q05, q95 = interval(dist, mean, sd)
        if q05 <= lo and q95 >= hi:
            return float(sd), True
        if sd >= cap:
            return float(cap), False
        sd = min(sd * step, cap)
    return float(sd), False


def matched_priors(fit_entry, ranges, single_eq):
    """{name: entry} for the P3.10 parameters. ranges: DataFrame (q05, q50, q95) by parameter;
    single_eq: {parameter: estimate} (P3.14, replication sample)."""
    out = {}
    at_bounds = set(fit_entry.get("at_bounds", []))
    for k, v in fit_entry["theta"].items():
        dist = family(k)
        centre, why = float(v), "P3.10 estimate"
        if k in at_bounds and k in ranges.index:
            centre, why = float(ranges.loc[k, "q50"]), "P3.11 median (P3.10 at its box bound)"
        cover = [float(ranges.loc[k, "q05"]), float(ranges.loc[k, "q95"])] if k in ranges.index else []
        se = single_eq.get(k)
        if se is not None and in_domain(dist, se):
            cover.append(float(se))
        sd, ok = covering_sd(dist, centre, cover)
        covered_se = se is not None and in_domain(dist, se)
        src = (f"{why}; sd covers P3.11 5-95%" + (f" and P3.14 {se:.3g}" if covered_se else "")
               + ("" if ok else " (not fully: beta sd cap)"))
        if se is not None and not in_domain(dist, se):
            src += f"; P3.14 {se:.3g} outside the domain, not covered"
        out[k] = {"dist": dist, "mean": round(centre, 6), "sd": round(sd, 6), "source": src}
    return out


def unmatched_priors():
    out = {}
    for k, (dist, m, src) in UNMATCHED.items():
        sd = OMEGA_SD if dist == "normal" else min(LOOSE * abs(m), sd_cap(dist, m))
        out[k] = {"dist": dist, "mean": m, "sd": round(float(sd), 6), "source": src}
    trend = {s for _, _, shocks in TREND_BLOCKS.values() for s in shocks}
    for k, (m, src) in UNMATCHED_SIGMA.items():
        wide = k in trend
        sd = (TREND_WIDE if wide else LOOSE) * m
        note = "; trend shock: wide, not HP-calibrated (P3.15)" if wide else ""
        out[f"sigma_{k}"] = {"dist": "invgamma", "mean": m, "sd": round(sd, 6), "source": src + note}
    return out


def smoothness(obs, trend):
    """var(D^2 trend) / var(obs - trend): the HP(1600) criterion's signal-to-noise ratio."""
    obs, trend = np.asarray(obs, float), np.asarray(trend, float)
    return float(np.var(np.diff(trend, 2)) / np.var(obs - trend))


def params_at_means(entries, base):
    kw = {k: v["mean"] for k, v in entries.items() if not k.startswith("sigma_")}
    sig = {k[6:]: v["mean"] for k, v in entries.items() if k.startswith("sigma_")}
    return base.replace(**kw, sigma=sig)


def smoothed(p, sample, variables):
    from model.solver import solve
    from model.state_space import state_space
    return state_space(solve(p)).smooth(sample, variables=variables)


def _series(sample, sm, name):
    return (sample[name] if name in sample.columns else sm[name]).to_numpy(float)


def calibrate_trends(entries, base, sample, blocks=TREND_BLOCKS, passes=2, iters=18, bracket=(1e-3, 10.0)):
    """Scale each block's trend-shock prior means so the smoothed trend matches HP(1600) smoothness.

    Bisection on log(scale) per block, blocks in turn, `passes` sweeps. Returns (entries with scaled
    means and sds, report DataFrame)."""
    from estimation.single_equation import hp_trend
    entries = {k: dict(v) for k, v in entries.items()}
    orig = {s: entries[f"sigma_{s}"]["mean"] for _, _, shocks in blocks.values() for s in shocks}
    variables = sorted({v for o, t, _ in blocks.values() for v in (o, t)} | set(HP_CHECK))
    scale = {b: 1.0 for b in blocks}

    def set_scale(b, k):
        for s in blocks[b][2]:
            entries[f"sigma_{s}"]["mean"] = orig[s] * k

    def ratio(b):
        sm = smoothed(params_at_means(entries, base), sample, variables)
        o, t = blocks[b][0], blocks[b][1]
        return smoothness(_series(sample, sm, o), sm[t].to_numpy(float))

    targets = {}
    for b, (o, _, _) in blocks.items():
        sm = smoothed(params_at_means(entries, base), sample, variables)
        x = pd.Series(_series(sample, sm, o), index=sample.index)
        targets[b] = smoothness(x, hp_trend(x).to_numpy(float))
    for _ in range(passes):
        for b in blocks:
            lo, hi = np.log(bracket[0]), np.log(bracket[1])
            for _ in range(iters):
                mid = 0.5 * (lo + hi)
                set_scale(b, np.exp(mid))
                if ratio(b) > targets[b]:
                    hi = mid
                else:
                    lo = mid
            scale[b] = float(np.exp(0.5 * (lo + hi)))
            set_scale(b, scale[b])
    rows = []
    for b, (_, t, shocks) in blocks.items():
        rows.append({"block": b, "scale": scale[b], "ratio_model": ratio(b), "ratio_hp": targets[b],
                     "at_bracket": not (bracket[0] * 1.01 < scale[b] < bracket[1] / 1.01)})
        for s in shocks:
            e = entries[f"sigma_{s}"]
            e["mean"] = round(orig[s] * scale[b], 6)
            e["sd"] = round(LOOSE * e["mean"], 6)
            e["source"] += f"; x{scale[b]:.3g} so smoothed {t} matches HP(1600) smoothness (P3.15)"
    return entries, pd.DataFrame(rows).set_index("block")


def trend_report(entries, base, sample):
    """Smoothed trends at the prior means vs HP(1600), for information: per block (GDP included)
    the smoothness ratio of each and the correlations of gaps and trend growth."""
    from estimation.single_equation import hp_trend
    blocks = {"GDP": (*HP_CHECK, ()), **TREND_BLOCKS}
    variables = sorted({v for o, t, _ in blocks.values() for v in (o, t)})
    sm = smoothed(params_at_means(entries, base), sample, variables)
    rows = []
    for b, (o, t, _) in blocks.items():
        x = pd.Series(_series(sample, sm, o), index=sample.index)
        hp, tr = hp_trend(x), sm[t]
        rows.append({"block": b, "trend": t, "ratio_model": smoothness(x, tr), "ratio_hp": smoothness(x, hp),
                     "gap_sd_model": float((x - tr).std()), "gap_sd_hp": float((x - hp).std()),
                     "corr_gap": float(np.corrcoef(x - tr, x - hp)[0, 1]),
                     "corr_trend_growth": float(np.corrcoef(np.diff(tr), np.diff(hp))[0, 1])})
    return pd.DataFrame(rows).set_index("block")


def write_yaml(entries, path, header):
    params = {k: v for k, v in entries.items() if not k.startswith("sigma_")}
    sigma = {k[6:]: v for k, v in entries.items() if k.startswith("sigma_")}
    body = yaml.safe_dump({"params": params, "sigma": sigma}, sort_keys=False, allow_unicode=True, width=200)
    Path(path).write_text(header + body, encoding="utf-8")


HEADER = """# =============================================================================
# SMS replication — prior distributions (IMPLEMENTATION_PLAN.md, P3.15)
# =============================================================================
# GENERATED by `python -m estimation.build_priors` — edit the rules there, not here.
# Matched parameters: centre = accepted P3.10 fit ({label}), sd >= 25% of the
# centre and wide enough that the 90% interval covers the P3.11 5-95% range and
# the in-domain P3.14 estimates. Unmatched: P3.13 literature value or
# placeholder, sd = 50%; unmatched trend-shock sigmas wide (sd = 100%), not
# HP-calibrated. Every entry has its source. Built {date}.
# =============================================================================
"""


def build(fit=RESULTS_DIR / "p3_10" / "summary.json", ranges=RESULTS_DIR / "p3_11" / "ranges.csv",
          out=PRIORS_PATH, report=RESULTS_DIR / "p3_15", calibrate=False):
    from data.panel import load_panel
    from estimation.samples import load_samples
    from estimation.single_equation import checks
    from estimation.steady_states import steady_states
    from model.equations import SMSParams

    readings = json.loads(Path(fit).read_text())["readings"]
    label, entry = min(readings.items(), key=lambda kv: kv[1]["J"])
    rng = pd.read_csv(ranges, index_col=0)
    panel = load_panel()
    start, end = load_samples()[0]["replication"]
    sample = panel.loc[start:end]
    se = checks(panel, start, end)
    single_eq = dict(zip(se["parameter"], se["value"], strict=True))

    entries = {**matched_priors(entry, rng, single_eq), **unmatched_priors()}
    base = SMSParams.load(steady_states=steady_states(panel, as_of=end, start=start).values)
    spec = spec_from_summary(entry)
    base = params_of(np.array([entry["theta"][k] for k in spec.names]), base, spec.names)
    snr = None
    if calibrate:
        entries, snr = calibrate_trends(entries, base, sample)
    check = trend_report(entries, base, sample)
    for v in entries.values():                                           # validates every entry
        frozen(v["dist"], v["mean"], v["sd"])
    write_yaml(entries, out, HEADER.format(label=label, date=pd.Timestamp.today().date()))
    report = Path(report)
    report.mkdir(parents=True, exist_ok=True)
    if snr is not None:
        snr.to_csv(report / "trend_calibration.csv")
    check.to_csv(report / "trend_report.csv")
    return entries, snr, check, label


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fit", type=Path, default=RESULTS_DIR / "p3_10" / "summary.json")
    ap.add_argument("--ranges", type=Path, default=RESULTS_DIR / "p3_11" / "ranges.csv")
    ap.add_argument("--out", type=Path, default=PRIORS_PATH)
    ap.add_argument("--hp-calibrate", action="store_true", help="scale unmatched trend sigmas to HP(1600)")
    a = ap.parse_args(argv)
    entries, snr, check, label = build(a.fit, a.ranges, a.out, calibrate=a.hp_calibrate)
    print(f"[p3.15] {len(entries)} priors from {label} -> {a.out}")
    if snr is not None:
        print(snr.round(6).to_string())
    print("Smoothed trends vs HP(1600) at the prior means (information only):")
    print(check.round(6).to_string())
    from estimation.priors import Priors
    print(Priors.load(a.out).table().round(4).drop(columns="source").to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
