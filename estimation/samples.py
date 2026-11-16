"""Estimation samples, their steady states and break tests (plan tasks P3.5, P3.6).

config/samples.yaml names the replication (1995Q1-2013Q4) and current-use
(1995Q1-latest) samples. For each, ``steady_state_table`` gives every P3.0
steady state with its HAC 90% interval: these intervals are the acceptable
(5-95%) ranges of growth_ss, unr_ss, rr_bar_ss and dot_lz_ss, and rr_diff pins
rr_bar_ss - RR_US_BAR_SS. ``break_tests`` runs the Bai-Perron mean-break test on
GROWTH, PIE and DOT_LS (robustness of the sample start).

Usage:
    python -m estimation.samples               # tables for the loaded panel (SMS_SYNTHETIC decides which)
"""

import sys
from pathlib import Path

import pandas as pd
import yaml

from estimation.breaks import mean_breaks
from estimation.steady_states import QUANTITIES, steady_states

SAMPLES_PATH = Path(__file__).resolve().parent.parent / "config" / "samples.yaml"


def load_samples(path=SAMPLES_PATH):
    """{name: (start Period, end Period or None)} and the COVID window."""
    with open(path, encoding="utf-8") as f:
        spec = yaml.safe_load(f)
    q = lambda v: None if v is None else pd.Period(str(v), "Q")      # noqa: E731
    samples = {k: (q(v["start"]), q(v["end"])) for k, v in spec["samples"].items()}
    return samples, (q(spec["covid"]["start"]), q(spec["covid"]["end"]))


def steady_state_table(panel, samples=None, vintage=None):
    """Long frame: sample, start, end, quantity, value, lo, hi, n (P3.5)."""
    samples = load_samples()[0] if samples is None else samples
    rows = []
    for name, (start, end) in samples.items():
        ss = steady_states(panel, as_of=end, start=start, vintage=vintage)
        for k in QUANTITIES:
            e = ss.estimates[k]
            rows.append({"sample": name, "start": str(ss.start), "end": str(ss.as_of), "quantity": k,
                         "value": e.value, "lo": e.lo, "hi": e.hi, "n": e.n})
    return pd.DataFrame(rows)


def break_tests(panel, start=None, end=None):
    """{series: BreakResult} for GROWTH, PIE and DOT_LS over start..end (P3.6 robustness)."""
    data = panel.loc[start:end]
    series = {"GROWTH": 4 * data["LGDP"].diff(), "PIE": 4 * data["LCPI"].diff(),
              "DOT_LS": 4 * data["LS"].diff()}
    return {k: mean_breaks(s) for k, s in series.items()}


def main(argv=None):
    from data.panel import load_panel, panel_vintage

    panel = load_panel()
    table = steady_state_table(panel, vintage=panel_vintage())
    cell = table.apply(lambda r: f"{r.value:6.2f} [{r.lo:6.2f}, {r.hi:6.2f}]", axis=1)
    wide = table.assign(cell=cell)
    print(f"Steady states, 90% HAC intervals (vintage {panel_vintage()}):")
    print(wide.pivot(index="quantity", columns="sample", values="cell").loc[list(QUANTITIES)].to_string())
    for label, start in (("whole panel", None), ("from 1992Q1", "1992Q1")):
        print(f"Bai-Perron mean breaks (BIC), {label}:")
        for k, r in break_tests(panel, start).items():
            print(f"  {k:7s} breaks {[str(b) for b in r.breaks]}  means {[round(m, 2) for m in r.means]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
