"""Steady states from the loaded panel, floating with the data vintage (plan task P3.0).

Each steady state is a sample mean over quarters start..as_of with a HAC 90%
interval (Bartlett kernel, Andrews 1991 AR(1) plug-in bandwidth, so the band
widens with persistence; session-4 decision):

    growth_ss     mean GROWTH = 4*dLGDP
    unr_ss        mean UNR
    rr_bar_ss     mean ex-post real rate RS_t - PIE_{t+1} (the model's RR; as_of drops out)
    dot_lz_ss     mean 4*dLZ, LZ = LS - LCPIF + LCPI (reported; held at 0 until Q11)
    PIETARF_SS    mean 4*dLCPIF
    RR_US_BAR_SS  mean RR_US_BAR
    theta4        CAPREQ_BAR at as_of (no interval)
    theta3        mean CSI over the quarters with CAPREQ_BAR = theta4 (whole window if < 8)
    pie_mean      mean PIE, reported next to the PIETAR_SS assumption (not a parameter)
    rr_diff       mean RS_t - PIE_{t+1} - RR_US_BAR_t: pins rr_bar_ss - RR_US_BAR_SS (P3.5; reported)

Only quarters <= as_of are used (default: the panel's last quarter). The window
is expanding from ``start`` (default: the first quarter in which every panel
column has data, 1995Q1 on the real panel; session-4 decision), or the last
``window`` quarters for a rolling variant.

Bloomberg PX_LAST is revised history and only one vintage is cached, so results
for an earlier as_of are pseudo-real-time (P5B.2); PSEUDO_REAL_TIME says so.

Usage:
    ss = steady_states(panel, vintage="2026-10-27")
    SMSParams.load(steady_states=ss.values)
    ss.save(run_dir / "steady_states.json")
    steady_states_history(panel, "2005Q1", "2026Q2")      # one row per as_of quarter
"""

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

LEVEL = 0.90
MIN_THETA3_QUARTERS = 8
# Q14 decision (2026-12-19): the AR(1)-plug-in HAC intervals undercover in simulation for
# these (~60-70% for a nominal 90%), so their half-widths are scaled up.
WIDEN = {"RR_US_BAR_SS": 1.5, "theta3": 1.5}


def _widen(name, v, lo, hi):
    k = WIDEN.get(name, 1.0)
    return v - k * (v - lo), v + k * (hi - v)
MAX_RHO = 0.99           # caps the AR(1) coefficient in the bandwidth rule (finite for near-unit roots)

# Quantities that feed SMSParams, then those only reported.
PARAMETERS = ("growth_ss", "unr_ss", "rr_bar_ss", "dot_lz_ss", "PIETARF_SS", "RR_US_BAR_SS",
              "theta3", "theta4")
REPORTED = ("pie_mean", "rr_diff")
QUANTITIES = PARAMETERS + REPORTED

DESCRIPTIONS = {
    "growth_ss": "mean GROWTH = 4*dLGDP, % p.a.",
    "unr_ss": "mean UNR, %",
    "rr_bar_ss": "mean ex-post real rate RS_t - PIE_{t+1}, % p.a.",
    "dot_lz_ss": "mean 4*dLZ, LZ = LS - LCPIF + LCPI, % p.a. (held at 0 until Q11)",
    "PIETARF_SS": "mean 4*dLCPIF, % p.a.",
    "RR_US_BAR_SS": "mean RR_US_BAR (HLW r*), %",
    "theta3": "mean CSI over the quarters with CAPREQ_BAR = theta4, pp",
    "theta4": "CAPREQ_BAR at as_of, % of RWA",
    "pie_mean": "mean PIE = 4*dLCPI, % p.a. (PIETAR_SS stays an assumption)",
    "rr_diff": "mean Singapore-US real-rate differential RS_t - PIE_{t+1} - RR_US_BAR_t, pp",
}

PSEUDO_REAL_TIME = ("Pseudo-real-time: Bloomberg PX_LAST is revised history truncated at as_of, not "
                    "first-release data (one cached vintage); see IMPLEMENTATION_PLAN.md P5B.2.")


def andrews_bandwidth(u):
    """Andrews (1991) Bartlett bandwidth: S_T = 1.1447 (alpha n)^(1/3), alpha = 4 rho^2/((1-rho)(1+rho))^2."""
    n = len(u)
    rho = np.clip(np.dot(u[1:], u[:-1]) / np.dot(u[:-1], u[:-1]), -MAX_RHO, MAX_RHO)
    alpha = 4 * rho**2 / ((1 - rho) ** 2 * (1 + rho) ** 2)
    return min(1.1447 * (alpha * n) ** (1 / 3), float(n))


def hac_mean(x, level=LEVEL, bandwidth=None):
    """Mean of x with a HAC interval: (mean, lo, hi, n, bandwidth). Bartlett weights 1 - j/bandwidth."""
    x = np.asarray(pd.Series(x).dropna(), float)
    n = len(x)
    if n < 2:
        raise ValueError(f"need at least 2 observations, got {n}")
    u = x - x.mean()
    bw = andrews_bandwidth(u) if bandwidth is None else float(bandwidth)
    lrv = u @ u / n
    for j in range(1, int(np.ceil(bw))):
        lrv += 2 * (1 - j / bw) * (u[j:] @ u[:-j]) / n
    half = stats.norm.ppf(0.5 + level / 2) * np.sqrt(max(lrv, 0.0) / n)
    return x.mean(), x.mean() - half, x.mean() + half, n, bw


def common_start(panel):
    """First quarter in which every panel column has data."""
    starts = [panel[c].first_valid_index() for c in panel.columns]
    if any(s is None for s in starts):
        raise ValueError("a panel column has no data")
    return max(starts)


def _series(panel):
    """The per-quarter series whose means are the steady states (theta3/theta4 handled separately)."""
    pie = 4 * panel["LCPI"].diff()
    return {
        "growth_ss": 4 * panel["LGDP"].diff(),
        "unr_ss": panel["UNR"],
        "rr_bar_ss": panel["RS"] - pie.shift(-1),
        "dot_lz_ss": 4 * (panel["LS"] - panel["LCPIF"] + panel["LCPI"]).diff(),
        "PIETARF_SS": 4 * panel["LCPIF"].diff(),
        "RR_US_BAR_SS": panel["RR_US_BAR"],
        "pie_mean": pie,
        "rr_diff": panel["RS"] - pie.shift(-1) - panel["RR_US_BAR"],
    }


@dataclass
class Estimate:
    value: float
    lo: float
    hi: float
    n: int
    bandwidth: float | None
    description: str


@dataclass
class SteadyStates:
    estimates: dict                  # name -> Estimate
    as_of: pd.Period
    start: pd.Period
    window: int | None
    level: float
    vintage: str | None
    notes: dict = field(default_factory=dict)

    @property
    def values(self):
        """{parameter: value} for SMSParams.load(steady_states=...)."""
        return {k: self.estimates[k].value for k in PARAMETERS}

    def to_dict(self):
        return {
            "vintage": self.vintage, "as_of": str(self.as_of), "start": str(self.start),
            "window": self.window, "level": self.level,
            "hac": "Bartlett kernel, Andrews (1991) AR(1) plug-in bandwidth",
            "note": PSEUDO_REAL_TIME, "notes": self.notes,
            "estimates": {k: {"value": e.value, "lo": e.lo, "hi": e.hi, "n": e.n, "bandwidth": e.bandwidth,
                              "description": e.description} for k, e in self.estimates.items()},
        }

    def save(self, path, used=None):
        """Write the JSON record; `used` = the values and sources SMSParams actually took."""
        out = self.to_dict()
        if used is not None:
            out["used"] = used
        path.write_text(json.dumps(out, indent=2, default=float))
        return path


def steady_states(panel, as_of=None, start=None, window=None, level=LEVEL, vintage=None):
    """Steady states from quarters <= as_of; expanding from `start` or rolling over `window` quarters."""
    as_of = panel.index[-1] if as_of is None else pd.Period(as_of, "Q")
    data = panel.loc[:as_of]
    if data.empty:
        raise ValueError(f"no panel data at or before {as_of}")
    first = common_start(data) if start is None else pd.Period(start, "Q")
    if window is not None:
        first = max(first, as_of - (window - 1))
    if first > as_of:
        raise ValueError(f"sample start {first} is after as_of {as_of}")

    estimates, notes = {}, {}
    for name, s in _series(data).items():
        v, lo, hi, n, bw = hac_mean(s.loc[first:as_of], level)
        estimates[name] = Estimate(v, *_widen(name, v, lo, hi), n, bw, DESCRIPTIONS[name])

    capreq, csi = data["CAPREQ_BAR"].loc[first:as_of], data["CSI"].loc[first:as_of]
    theta4 = capreq.dropna().iloc[-1]
    estimates["theta4"] = Estimate(theta4, theta4, theta4, int(capreq.notna().sum()), None,
                                   DESCRIPTIONS["theta4"])
    at_theta4 = csi[capreq == theta4].dropna()
    if len(at_theta4) < MIN_THETA3_QUARTERS:
        notes["theta3"] = (f"only {len(at_theta4)} quarters at CAPREQ_BAR = {theta4}; "
                           f"mean CSI over the whole window used")
        at_theta4 = csi
    v, lo, hi, n, bw = hac_mean(at_theta4, level)
    estimates["theta3"] = Estimate(v, *_widen("theta3", v, lo, hi), n, bw, DESCRIPTIONS["theta3"])
    return SteadyStates({k: estimates[k] for k in QUANTITIES}, as_of, first, window, level, vintage, notes)


def steady_states_history(panel, first, last, start=None, window=None, level=LEVEL):
    """One row per as_of quarter in first..last; columns (quantity, value/lo/hi). Pseudo-real-time."""
    rows = {}
    for q in pd.period_range(first, last, freq="Q"):
        ss = steady_states(panel, as_of=q, start=start, window=window, level=level)
        rows[q] = {(k, s): getattr(e, s) for k, e in ss.estimates.items() for s in ("value", "lo", "hi")}
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index = pd.PeriodIndex(out.index, freq="Q", name="as_of")
    out.columns = pd.MultiIndex.from_tuples(out.columns, names=["quantity", "stat"])
    out.attrs["note"] = PSEUDO_REAL_TIME
    return out
