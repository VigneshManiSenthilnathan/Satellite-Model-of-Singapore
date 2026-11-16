"""Matching targets with uncertainty bands: digitised charts and text values (plan tasks P3.1-P3.4).

- Chart targets: targets/charts.yaml + the CSVs written by analysis.digitise. Band
  = +/- 2.5% of the panel's axis range (P3.4, session-4 decision); sigma = band / 2.
- Text targets: targets/text_targets.yaml (2014 "hard", 2011 "secondary"). Band =
  +/- half the last printed digit; timing (argmin/argmax) exact; sigma = band / 2.

An experiment is named "irf:SHOCK" (one-sigma IRF, endogenous policy) or
"chart_6_1:POLICY" (the foreign-demand scenario). ``check_text_targets`` takes
{experiment: DataFrame (h x variables)} and returns pass/fail per target, so the
same code checks the digitised charts against the text (a consistency test) and,
from P3.10, the model.

Usage:
    charts = load_charts()                     # long frame, excluded series dropped
    texts = load_text_targets()
    check_text_targets({"irf:RES_Y": irf_frame, ...}, texts)
"""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
TARGETS_DIR = ROOT / "targets"
TEXT_TARGETS_PATH = TARGETS_DIR / "text_targets.yaml"
CHART_BAND = 0.025                 # share of the panel's axis range
SIGMA_PER_BAND = 0.5               # sigma = band / 2
SCENARIO_INPUT = "scenario input (the YF path of Chart 6.1), not a response"


def experiment_of(chart, shock, policy):
    """Experiment name for a chart series."""
    return f"irf:{shock}" if chart.startswith("5.") else f"chart_6_1:{policy}"


def load_charts(directory=TARGETS_DIR, include_excluded=False):
    """Long frame: series, chart, panel, experiment, variable, units, h, value, band, sigma, excluded."""
    with open(directory / "charts.yaml", encoding="utf-8") as f:
        manifest = yaml.safe_load(f)["series"]
    frames = []
    for m in manifest:
        df = pd.read_csv(directory / m["file"]).rename(columns={"quarter": "h"})
        band = CHART_BAND * (m["axis"]["max"] - m["axis"]["min"])
        excluded = m.get("exclude") or (SCENARIO_INPUT if m["policy"] == "both" else None)
        frames.append(df.assign(series=m["file"][:-4], chart=m["chart"], panel=m["panel"],
                                experiment=experiment_of(m["chart"], m["shock"], m["policy"]),
                                variable=m["variable"], units=m["units"], band=band,
                                sigma=SIGMA_PER_BAND * band, excluded=excluded))
    out = pd.concat(frames, ignore_index=True)
    if not include_excluded:
        out = out[out["excluded"].isna()].reset_index(drop=True)
    cols = ["series", "chart", "panel", "experiment", "variable", "units", "h", "value", "band", "sigma",
            "excluded"]
    return out[cols]


def load_text_targets(path=TEXT_TARGETS_PATH, tiers=("hard", "secondary")):
    """List of target dicts with `experiment` (name), `band` and `sigma` added."""
    with open(path, encoding="utf-8") as f:
        spec = yaml.safe_load(f)
    out = []
    for t in spec["targets"]:
        if t["tier"] not in tiers:
            continue
        exp = t["experiment"]
        name = f"irf:{exp['irf']}" if "irf" in exp else f"{exp['scenario']}:{exp['policy']}"
        band = 0.0 if t["stat"] in ("argmin", "argmax", "below") else 0.5 * 10.0 ** -t["decimals"]
        out.append({**t, "experiment": name, "band": band, "sigma": SIGMA_PER_BAND * band})
    return out


def load_scenarios(path=TEXT_TARGETS_PATH):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)["scenarios"]


def statistic(series, stat, h=None):
    """A text statistic of one response path (index = h)."""
    s = pd.Series(series).reset_index(drop=True)
    if stat == "value":
        return float(s.iloc[h])
    if stat in ("mean", "below"):
        return float(s.iloc[h[0]:h[1] + 1].mean())
    if stat in ("min", "max"):
        return float(getattr(s, stat)())
    if stat in ("argmin", "argmax"):
        return int(getattr(np, stat)(s.to_numpy()))
    raise ValueError(f"unknown statistic {stat!r}")


def check_text_targets(results, targets):
    """[(id, tier, computed, target, band, passed)] where experiment and variable are given."""
    out = []
    for t in targets:
        frame = results.get(t["experiment"])
        if frame is None or t["variable"] not in frame:
            continue
        v = statistic(frame[t["variable"]], t["stat"], t.get("h"))
        if t["stat"] == "below":
            ok = v < t["value"]
        elif t["stat"] in ("argmin", "argmax"):
            ok = v == t["value"]
        else:
            ok = abs(v - t["value"]) <= t["band"] + 1e-12
        out.append((t["id"], t["tier"], v, t["value"], t["band"], bool(ok)))
    return out


def chart_results(charts=None):
    """{experiment: DataFrame (h x variables)} from the digitised charts (for consistency checks)."""
    charts = load_charts() if charts is None else charts
    return {exp: g.pivot_table(index="h", columns="variable", values="value") for exp, g in
            charts.groupby("experiment")}
