"""GPM7 bloc trade weights for YF (omega) and LCPIF (xi) (plan task P3.8).

Annual partner flows -> bloc flows (config/blocs.yaml) -> bloc shares per year.

omega variants (export shares):
    nodx     non-oil domestic exports, the primary. A partner's own NODX is used only if it
             covers every year of the weight window (2003-2013); otherwise (PH, AU, and the
             LA7 / CA / GB partners with no NODX series) it is total exports x the mean
             NODX / total-exports ratio of the partners with both that year (decisions
             2026-10-28). India's NODX ends in 2024 and is imputed after. The NODX "EU" series
             is the whole EU, so it is scaled by euro-area / EU total exports each year.
    exports  total exports incl. re-exports (robustness)
    tiva     OECD TiVA: Singapore value added in the partner's final demand (robustness; to 2022)
xi: imports, total imports by partner (retained imports by partner are not available).

Fixed weights = mean of annual shares over the weight window; time-varying =
trailing 3-year means, held at their first full-coverage value before every bloc
reports and at their last value after the data end. A bloc is missing in a year
if any member partner is.

Usage:
    w = trade_weights(builder)        # {"omega": {variant: ...}, "xi": {...}, "ranges": DataFrame}
"""

import numpy as np
import pandas as pd

from data.public_sources import load_blocs, tiva

PARTNER_ALIAS = {"EZ": "EU", "JP": "JA", "CN": "CH"}    # bloc member key -> trade partner code


def annual(series):
    """Annual sums over complete years (12 months) of a monthly flow."""
    s = series.dropna()
    years = s.groupby(s.index.year)
    return years.sum()[years.size() == 12]


def partner_flows(b, group, role="primary"):
    """year x partner annual flows of a registry trade group."""
    rows = b.rows(group=group)
    rows = rows[rows["role"].fillna("primary") == role] if role else rows
    return pd.DataFrame({r["partner"]: annual(b.load(r)) for _, r in rows.iterrows()
                         if r["partner"] not in ("total", "other")}).sort_index()


def nodx_flows(b, exports, years):
    """year x partner NODX on a euro-area basis, imputed where a partner lacks full window coverage."""
    nodx = partner_flows(b, "nodx_by_partner")
    if "EU" in nodx:      # NODX "EU" is the whole EU: scale by euro-area (primary) / EU (crosscheck) exports
        tx = b.rows(group="total_exports_by_partner")
        tx = tx[tx["partner"] == "EU"]
        role = tx["role"].fillna("primary")
        ez, eu = (annual(b.load(tx[role == r].iloc[0])) for r in ("primary", "crosscheck"))
        nodx["EU"] = nodx["EU"] * (ez / eu)
    window = range(years[0], years[1] + 1)
    own = [p for p in nodx if nodx[p].reindex(window).notna().all()]
    ratio = (nodx[own] / exports[own]).mean(axis=1)                 # mean NODX/TX of partners with both
    out = exports.copy()
    for p in exports:
        actual = nodx[p] if p in own else pd.Series(dtype=float)
        out[p] = actual.reindex(exports.index).fillna(exports[p] * ratio)
    imputed = sorted(set(exports) - set(own))
    return out, {"own": sorted(own), "imputed": imputed}


def bloc_shares(flows, spec):
    """year x bloc shares (rows sum to 1 over the blocs present)."""
    blocs = {}
    for name, bloc in spec["blocs"].items():
        cols = [PARTNER_ALIAS.get(m, m) for m in bloc["members"]]
        blocs[name] = flows[cols].sum(axis=1, min_count=len(cols)).where(flows[cols].notna().all(axis=1))
    frame = pd.DataFrame(blocs)
    return frame.div(frame.sum(axis=1), axis=0)


def fixed_weights(shares, years):
    w = shares.loc[years[0]:years[1]].mean()
    return w / w.sum()


def rolling_weights(shares, n):
    """Trailing n-year mean shares; held at the first full-coverage value before, last value after."""
    full = shares.dropna()
    roll = full.rolling(n, min_periods=n).mean().dropna()
    roll = roll.div(roll.sum(axis=1), axis=0)
    years = range(int(shares.index.min()), int(shares.index.max()) + 1)
    return roll.reindex(years).bfill().ffill()


def quarterly(weights_by_year, index):
    """Annual weights -> one row per quarter of a PeriodIndex."""
    return weights_by_year.reindex(index.year).set_axis(index)


def trade_weights(b, spec=None, va=None):
    """All weight variants, their notes and the per-bloc acceptable range (P3.8).

    va: TiVA frame (year x country key); default the latest cached copy (data.public_sources).
    """
    spec = spec or load_blocs()
    years, n = spec["weight_years"], spec["rolling_years"]
    exports = partner_flows(b, "total_exports_by_partner")
    imports = partner_flows(b, "imports_by_partner")
    nodx, nodx_notes = nodx_flows(b, exports, years)
    va = (tiva(vintage="latest") if va is None else va).rename(columns=PARTNER_ALIAS)
    flows = {"omega": {"nodx": nodx, "exports": exports, "tiva": va}, "xi": {"imports": imports}}
    window = imports.loc[years[0]:years[1]]
    out, rows = {"notes": {"nodx": nodx_notes},
                 "partner_imports": (window.div(window.sum(axis=1), axis=0)).mean()}, []   # within-bloc CPI
    for kind, variants in flows.items():
        out[kind] = {}
        for name, f in variants.items():
            shares = bloc_shares(f, spec)
            fixed, rolling = fixed_weights(shares, years), rolling_weights(shares, n)
            out[kind][name] = {"shares": shares, "fixed": fixed, "rolling": rolling}
            rep = rolling.loc[years[0]:years[1]]
            for bloc in fixed.index:
                rows.append({"weight": kind, "bloc": bloc, "variant": name, "fixed": fixed[bloc],
                             "rolling_min": rep[bloc].min(), "rolling_max": rep[bloc].max()})
    table = pd.DataFrame(rows)
    ranges = table.groupby(["weight", "bloc"]).agg(
        primary=("fixed", "first"), lo=("fixed", "min"), hi=("fixed", "max"),
        rolling_lo=("rolling_min", "min"), rolling_hi=("rolling_max", "max"))
    ranges["lo"] = np.minimum(ranges["lo"], ranges.pop("rolling_lo"))
    ranges["hi"] = np.maximum(ranges["hi"], ranges.pop("rolling_hi"))
    out["table"], out["ranges"] = table, ranges.reset_index()
    return out
