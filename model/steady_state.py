"""Analytic steady state: zero gaps and balanced growth (plan task P2.3).

The steady state is a path x_t = level + growth * t (growth per quarter). Gaps,
shocks and the CSI terms are zero; rates sit at their steady states; the 100*ln
levels grow at constant rates:

    LGDP, LGDP_BAR              growth_ss / 4
    LS, LS_BAR, LS_E            DOT_LS_BAR_ss / 4 = (dot_lz_ss + PIETARF_SS - PIETAR_SS) / 4
    LZ, LZ_BAR                  dot_lz_ss / 4
    LCPI                        PIETAR_SS / 4
    LCPIF                       PIETARF_SS / 4

The levels of the unit-root variables are free. ``anchors`` fixes them (default
0, with CAPREQ_BAR = theta4 so CSI_BAR = theta3); the Kalman filter treats them
as diffuse anyway. Auxiliary leads/lags take the base variable's value shifted
by their offset.

Usage:
    level, growth = steady_state(p, sys)       # arrays in sys.variables order
"""

import numpy as np

from model.linear import matrices

ANCHORS = ("LGDP_BAR", "LCPI", "LS", "LCPIF", "CAPREQ_BAR")


def core_steady_state(p, anchors=None):
    """{variable: (level at t=0, growth per quarter)} for the model's own variables."""
    a = {"LGDP_BAR": 0.0, "LCPI": 0.0, "LS": 0.0, "LCPIF": 0.0, "CAPREQ_BAR": p.theta4}
    unknown = set(anchors or {}) - set(ANCHORS)
    if unknown:
        raise ValueError(f"anchors only fix {ANCHORS}; got {sorted(unknown)}")
    a.update(anchors or {})

    g_gdp, g_ls, g_lz = p.growth_ss / 4, p.dot_ls_bar_ss / 4, p.dot_lz_ss / 4
    g_cpi, g_cpif = p.PIETAR_SS / 4, p.PIETARF_SS / 4
    csi_bar = p.theta3 + p.theta2 * (a["CAPREQ_BAR"] - p.theta4)
    lz = a["LS"] - a["LCPIF"] + a["LCPI"]
    rs = p.rr_bar_ss + p.PIETAR_SS - p.dot_lz_ss          # eq 18 at the steady state
    return {
        "LGDP_BAR": (a["LGDP_BAR"], g_gdp), "G": (p.growth_ss, 0), "UNR_BAR": (p.unr_ss, 0),
        "UNR_G": (0, 0), "RR_BAR": (p.rr_bar_ss, 0), "LS_BAR": (a["LS"], g_ls), "LZ_BAR": (lz, g_lz),
        "DOT_LZ_BAR": (p.dot_lz_ss, 0), "DOT_LS_BAR": (p.dot_ls_bar_ss, 0),
        "Y": (0, 0), "CSI": (csi_bar, 0), "CSI_GAP": (0, 0), "E_CSI": (0, 0), "E2_CSI": (0, 0),
        "CSI_BAR": (csi_bar, 0), "CAPREQ_BAR": (a["CAPREQ_BAR"], 0), "PIE": (p.PIETAR_SS, 0),
        "DOT_LS": (p.dot_ls_bar_ss, 0), "RS": (rs, 0),
        "LS_E": (a["LS"] + (2 * p.psi1 - 1) * g_ls, g_ls),     # psi1*LS(+1) + (1-psi1)*LS(-1)
        "UNR_GAP": (0, 0),
        "LGDP": (a["LGDP_BAR"], g_gdp), "GROWTH": (p.growth_ss, 0), "GROWTH4": (p.growth_ss, 0),
        "GROWTH_BAR": (p.growth_ss, 0), "GROWTH4_BAR": (p.growth_ss, 0), "LS": (a["LS"], g_ls),
        "DOT4_LS": (p.dot_ls_bar_ss, 0), "LZ": (lz, g_lz), "LS_GAP": (0, 0), "LZ_GAP": (0, 0),
        "LCPI": (a["LCPI"], g_cpi), "PIE4": (p.PIETAR_SS, 0), "RR": (rs - p.PIETAR_SS, 0),
        "UNR": (p.unr_ss, 0), "PIETAR": (p.PIETAR_SS, 0), "PIETARF": (p.PIETARF_SS, 0),
        "LCPIF": (a["LCPIF"], g_cpif), "PIEF": (p.PIETARF_SS, 0), "YF": (0, 0),
        "RR_US": (p.RR_US_BAR_SS, 0), "RR_US_BAR": (p.RR_US_BAR_SS, 0),
    }


def steady_state(p, sys, anchors=None):
    """(level, growth) arrays over sys.variables, auxiliaries included."""
    core = core_steady_state(p, anchors)
    level, growth = np.empty(len(sys.variables)), np.empty(len(sys.variables))
    for i, v in enumerate(sys.variables):
        base, offset = sys.aux.get(v, (v, 0))
        lv, gv = core[base]
        level[i], growth[i] = lv + offset * gv, gv
    return level, growth


def residuals(p, sys, anchors=None, t=0):
    """Equation residuals on the steady-state path at period t (should be ~0)."""
    H_m, H_0, H_p, _, d = matrices(sys)
    level, growth = steady_state(p, sys, anchors)
    x = level + growth * t
    return H_m @ (x - growth) + H_0 @ x + H_p @ (x + growth) + d
