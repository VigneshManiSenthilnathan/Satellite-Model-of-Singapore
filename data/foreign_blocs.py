"""GPM7 bloc output gaps, YF and LCPIF (plan task P3.9).

Bloc aggregates: the weighted mean of the members' quarterly log changes,
chained into a 100*ln level; quarters where members with < 50% of the bloc's
weight report are dropped. Single-country blocs are the country itself. GDP
uses IMF WEO PPP shares, CPI uses Singapore's import shares within the bloc
(both fixed over the weight window; session-4 decisions: PPP weights would put
India at 41% of EA7 import prices).

Bloc output gaps, three methods (session-4 decision):
    hp    HP filter (lambda 1600) on the whole bloc GDP level (two-sided)
    hp1s  one-sided HP: the end-point of an HP filter run on data up to each quarter
          (real-time-like; the first 20 quarters are dropped)
    weo   IMF WEO annual output gaps, PPP-weighted over the members that have one
          (>= 50% of bloc weight), linearly interpolated between mid-years; WEO
          projections (years after the last full data year) dropped. Only US, EU,
          JA and RC7 have them; YF_weo uses the hp gap for the other blocs.

YF = omega-weighted mean of bloc gaps (renormalised over blocs present; >= 50%
of the weight covered); primary = hp gaps with fixed NODX weights. LCPIF =
chain-linked xi-weighted mean of bloc CPI log changes (fixed import weights).

Usage:
    out = build_blocs(foreign, weights, ppp, weo_gaps, last_year)
    out["YF"], out["LCPIF"], out["frame"]          # frame: every bloc series and YF / LCPIF variant
"""

import numpy as np
import pandas as pd
from statsmodels.tsa.filters.hp_filter import hpfilter

from data.trade_weights import PARTNER_ALIAS, quarterly

HP_LAMBDA = 1600
MIN_WEIGHT = 0.5
ONE_SIDED_MIN = 20


def ppp_weights(ppp, blocs, years):
    """{bloc: Series member -> within-bloc PPP weight} from WEO PPP shares (mean over years)."""
    mean = ppp.loc[years[0]:years[1]].mean()
    out = {}
    for name, bloc in blocs.items():
        m = bloc["members"]
        w = mean.reindex(m).fillna(0.0) if len(m) > 1 else pd.Series(1.0, index=m)
        out[name] = w / w.sum()
    return out


def import_weights(partner_imports, blocs, alias):
    """{bloc: Series member -> within-bloc share of Singapore's imports} (fixed shares by partner)."""
    out = {}
    for name, bloc in blocs.items():
        m = bloc["members"]
        w = pd.Series({k: partner_imports.get(alias.get(k, k), 0.0) for k in m}) if len(m) > 1 \
            else pd.Series(1.0, index=m)
        out[name] = w / w.sum()
    return out


def weighted_mean(frame, weights, min_weight=MIN_WEIGHT):
    """Row-wise weighted mean over non-missing columns, NaN where coverage < min_weight."""
    w = pd.DataFrame(np.broadcast_to(weights[frame.columns].to_numpy(), frame.shape),
                     index=frame.index, columns=frame.columns).where(frame.notna())
    covered = w.sum(axis=1)
    out = (frame * w).sum(axis=1) / covered
    return out.where(covered >= min_weight * weights[frame.columns].sum())


def bloc_level(levels, weights):
    """100*ln bloc level from members' 100*ln levels (chained PPP-weighted log changes)."""
    if len(weights) == 1:
        return levels[weights.index[0]]
    growth = weighted_mean(levels[weights.index].diff(), weights)
    first = growth.first_valid_index()
    level = growth.loc[first:].cumsum()
    return pd.concat([pd.Series(0.0, index=[first - 1]), level])


def hp_gap(level):
    s = level.dropna()
    return hpfilter(s, lamb=HP_LAMBDA)[0].reindex(level.index)


def one_sided_hp_gap(level, min_obs=ONE_SIDED_MIN):
    s = level.dropna()
    out = pd.Series(np.nan, index=s.index)
    for t in range(min_obs - 1, len(s)):
        out.iloc[t] = hpfilter(s.iloc[:t + 1], lamb=HP_LAMBDA)[0].iloc[-1]
    return out.reindex(level.index)


def interpolate_annual(annual, index):
    """Annual values at mid-year (between Q2 and Q3), linearly interpolated to the quarters in range."""
    annual = annual.dropna()
    if annual.empty:
        return pd.Series(np.nan, index=index)
    x = index.year + (index.quarter - 0.5) / 4
    vals = np.interp(x, annual.index + 0.5, annual.to_numpy(), left=np.nan, right=np.nan)
    inside = (index.year >= annual.index.min()) & (index.year <= annual.index.max())
    edge = np.interp(x, annual.index + 0.5, annual.to_numpy())               # flat in the outer half-years
    return pd.Series(np.where(inside, np.where(np.isnan(vals), edge, vals), np.nan), index=index)


def weo_bloc_gap(weo_gaps, weights, index, last_year):
    gaps = weo_gaps.loc[:last_year].reindex(columns=weights.index)
    annual = weighted_mean(gaps, weights)
    return interpolate_annual(annual, index)


def aggregate(gaps, weights, index):
    """omega-weighted YF from bloc gaps; weights: Series (fixed) or year x bloc frame (time-varying)."""
    frame = pd.DataFrame(gaps).reindex(index)
    if isinstance(weights, pd.Series):
        return weighted_mean(frame, weights[frame.columns])
    w = quarterly(weights[frame.columns], index).where(frame.notna())
    covered = w.sum(axis=1)
    return ((frame * w).sum(axis=1) / covered).where(covered >= MIN_WEIGHT)


def build_blocs(foreign, weights, ppp, weo_gaps, last_year, spec):
    """Bloc series (LGDPB_, LCPIB_, GAP_{bloc}_{method}), YF and LCPIF variants from LGDP_cc / LCPI_cc."""
    blocs = spec["blocs"]
    pw = ppp_weights(ppp, blocs, spec["weight_years"])
    iw = import_weights(weights["partner_imports"], blocs, PARTNER_ALIAS)
    lgdp = foreign.filter(like="LGDP_").rename(columns=lambda c: c[5:])
    lcpi = foreign.filter(like="LCPI_").rename(columns=lambda c: c[5:])
    index = foreign.index
    cols, gaps = {}, {"hp": {}, "hp1s": {}, "weo": {}}
    for name in blocs:
        level = bloc_level(lgdp, pw[name]).reindex(index)
        cols[f"LGDPB_{name}"] = level                                   # B: bloc (US is also a country)
        cols[f"LCPIB_{name}"] = bloc_level(lcpi, iw[name]).reindex(index)
        gaps["hp"][name] = hp_gap(level)
        gaps["hp1s"][name] = one_sided_hp_gap(level)
        gaps["weo"][name] = weo_bloc_gap(weo_gaps, pw[name], index, last_year)
        for method in gaps:
            cols[f"GAP_{name}_{method}"] = gaps[method][name]

    omega, xi = weights["omega"], weights["xi"]["imports"]
    yf = {"YF_hp": aggregate(gaps["hp"], omega["nodx"]["fixed"], index),
          "YF_hp1s": aggregate(gaps["hp1s"], omega["nodx"]["fixed"], index),
          "YF_weo": aggregate({b: gaps["weo"][b].fillna(gaps["hp"][b]) if gaps["weo"][b].notna().any()
                               else gaps["hp"][b] for b in blocs}, omega["nodx"]["fixed"], index),
          "YF_hp_tv": aggregate(gaps["hp"], omega["nodx"]["rolling"], index),
          "YF_hp_exports": aggregate(gaps["hp"], omega["exports"]["fixed"], index),
          "YF_hp_tiva": aggregate(gaps["hp"], omega["tiva"]["fixed"], index)}
    dcpi = pd.DataFrame({b: cols[f"LCPIB_{b}"].diff() for b in blocs})
    lcpif = {}
    for label, w in (("LCPIF_fixed", xi["fixed"]), ("LCPIF_tv", xi["rolling"])):
        growth = aggregate({b: dcpi[b] for b in blocs}, w, index).dropna()
        if len(growth) and (np.diff(growth.index.asi8) != 1).any():
            raise ValueError(f"{label}: coverage drops below {MIN_WEIGHT:.0%} mid-sample; can't chain-link")
        lcpif[label] = (100 * np.log(100) + growth.cumsum()).reindex(index)
    frame = pd.DataFrame({**cols, **yf, **lcpif}, index=index)
    return {"YF": yf["YF_hp"].rename("YF"), "LCPIF": lcpif["LCPIF_fixed"].rename("LCPIF"), "frame": frame,
            "ppp_weights": {b: w.round(4).to_dict() for b, w in pw.items()},
            "cpi_weights": {b: w.round(4).to_dict() for b, w in iw.items()}}
