"""Qualitative IRF checks from the README benchmark table (plan tasks P2.11, P7.3).

Each check encodes one statement of the "IRF benchmarks (Charts 5.1-5.6)" table
as a sign/shape test on one-sigma responses (h = 0 is the impact quarter), plus
the sanity check that responses return to baseline within 40 quarters.

Usage:
    from analysis.verification import check_benchmarks, check_return_to_baseline
    for name, ok in check_benchmarks(irfs(sol)): print("PASS" if ok else "FAIL", name)
    check_return_to_baseline(sol)              # [(shock, passed, worst variable)]
"""

import numpy as np
import pandas as pd

from model.irf import HORIZON, LEVELS, irfs

# Shocks with permanent level effects: their stationary variables must return, levels must settle.
PERMANENT = ("RES_LGDP_BAR", "RES_G", "RES_LS_BAR", "RES_LZ_BAR", "RES_DOT_LZ_BAR", "RES_DOT_LS_BAR",
             "RES_CAPREQ_BAR", "RES_CSI_BAR", "RES_LCPIF")
# Trend levels driven by the permanent shocks (CSI follows CAPREQ_BAR through eq 15).
NONSTATIONARY = (*LEVELS, "CAPREQ_BAR", "CSI_BAR", "CSI")
# Exogenous policy (eq 17 replaced): LS no longer tracks LS_BAR, so the S$NEER and its gap are random walks.
EXOGENOUS_NONSTATIONARY = ("LS_GAP",)
# Shocks acting through eq 1's 40-quarter CSI_BAR drag on potential output.
DRAG_SHOCKS = ("RES_CSI_BAR", "RES_CAPREQ_BAR")


def _benchmarks(r):
    y, cpi, pie4, unr = r["RES_Y"], r["RES_PIE"], r["RES_DOT_LS"], r["RES_RS_DIFF"]
    g, lb = r["RES_G"], r["RES_LGDP_BAR"]
    return [
        # Chart 5.1 — AD shock
        ("RES_Y: output gap up on impact and one more quarter", y.Y[0] > 0 and y.Y[1] > 0),
        ("RES_Y: CPI level above baseline for ~10 quarters", (y.LCPI[1:10] > 0).all()),
        ("RES_Y: unemployment falls", y.UNR[:8].min() < 0),
        ("RES_Y: S$NEER appreciates", y.LS[:8].max() > 0),
        # Chart 5.2 — negative inflation shock (RES_PIE enters eq 16 with a minus sign)
        ("RES_PIE: REER depreciates", cpi.LZ[0] < 0),
        ("RES_PIE: output gap above baseline ~2 years", (cpi.Y[1:8] > 0).all()),
        ("RES_PIE: S$NEER dips on impact", cpi.LS[0] < 0),
        ("RES_PIE: S$NEER above baseline from the next quarter", cpi.LS[1] > 0),
        ("RES_PIE: unemployment falls", cpi.UNR[:8].min() < 0),
        # Chart 5.3 — faster S$NEER appreciation
        ("RES_DOT_LS: output gap falls", pie4.Y[:8].min() < 0),
        ("RES_DOT_LS: y-o-y CPI inflation falls", pie4.PIE4[:8].min() < 0),
        ("RES_DOT_LS: policy reverses to slower appreciation", pie4.DOT_LS[0] > 0
         and pie4.DOT_LS[1:13].min() < 0),
        ("RES_DOT_LS: unemployment rises", pie4.UNR[:12].max() > 0),
        # Chart 5.4 — risk-premium shock
        ("RES_RS_DIFF: interest rate up persistently", (unr.RS[:5] > 0).all()),
        ("RES_RS_DIFF: output gap falls", unr.Y[:8].min() < 0),
        ("RES_RS_DIFF: inflation falls", unr.PIE4[:12].min() < 0),
        ("RES_RS_DIFF: S$NEER appreciation slower at first", unr.DOT_LS[:4].min() < 0),
        # Chart 5.5 — potential-growth shock
        ("RES_G: GDP growth persistently higher", (g.GROWTH4[1:21] > 0).all() and g.LGDP.iloc[-1] > 0),
        ("RES_G: output gap barely moves", g.Y.abs().max() < 0.25 * g.GROWTH4.abs().max()),
        ("RES_G: CPI slightly below baseline", g.LCPI[:9].max() <= 0 and g.LCPI.min() < 0),
        # Chart 5.6 — potential-level shock
        ("RES_LGDP_BAR: GDP growth spikes and reverts quickly",
         lb.GROWTH[0] > 0 and abs(lb.GROWTH[4]) < 0.25 * lb.GROWTH[0]),
        ("RES_LGDP_BAR: output gap barely moves", lb.Y.abs().max() < 0.25 * abs(lb.LGDP.iloc[-1])),
        ("RES_LGDP_BAR: CPI slightly below baseline", lb.LCPI[:9].max() <= 0 and lb.LCPI.min() < 0),
    ]


def check_benchmarks(responses):
    """[(statement, passed)] for the README IRF benchmark table."""
    return [(name, bool(ok)) for name, ok in _benchmarks(responses)]


def check_return_to_baseline(sol, tol=0.05, horizon=HORIZON):
    """[(shock, passed, worst variable)] for the 18 shocks: at the horizon every stationary response is
    within tol of its peak; level responses have settled (permanent shocks) or returned to 0.

    RES_CSI_BAR and RES_CAPREQ_BAR are checked at twice the horizon: eq 1's drag
    (CSI_BAR - CSI_BAR(-40))/40 keeps potential growth off baseline for exactly 40 quarters by design.
    """
    responses = irfs(sol, horizon=horizon)
    responses.update(irfs(sol, DRAG_SHOCKS, horizon=2 * horizon))
    exogenous = sol.policy == "exogenous"
    nonstationary = NONSTATIONARY + (EXOGENOUS_NONSTATIONARY if exogenous else ())
    permanent = PERMANENT + (("RES_DOT_LS",) if exogenous else ())
    out = []
    for shock, df in responses.items():
        peak = df.abs().max()
        peak = peak.where(peak > 1e-8 * peak.max(), np.nan)        # ignore variables that do not respond
        last = (df.iloc[-1].abs() / peak).fillna(0)
        step = ((df.iloc[-1] - df.iloc[-2]).abs() / peak).fillna(0) * 10   # settled: tiny last step
        levels = [v for v in df.columns if v in nonstationary]
        settle = step[levels] if shock in permanent else last[levels]
        bad = pd.concat([last.drop(levels), settle])
        worst = bad.idxmax()
        out.append((shock, bool(bad.max() <= tol), f"{worst} {bad.max():.3f}"))
    return out
