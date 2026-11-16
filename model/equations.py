"""SMS parameters and the 37-equation system (plan task P2.1).

Follows the README "Full Model Specification" (Appendix B of the 2014 Technical
Overview) with its adopted resolutions: mu in eq 1, psi2 in eq 8, psi1 in eq 19,
theta1-4 with CAPREQ_BAR(-1) in eq 15, the change in LZ_GAP in eq 16, the
appendix forms of eqs 6-7, UNR = UNR_BAR + UNR_GAP (alpha2 < 0), +PIETARF/4 in
the LCPIF closure, RES_CAPREQ_BAR, and -RES_PIE in eq 16.

Beyond the 37 equations the system holds the foreign block: PIEF, the LCPIF
closure, and AR(1) closures for YF, RR_US and RR_US_BAR (session-3 decision,
GPM-style gap/trend split). PIETAR and PIETARF stay as variables pinned to their
steady states, as in Appendix B.

policy="exogenous" (P2.9) replaces eq 17 with DOT_LS = DOT_LS_BAR_ss + RES_DOT_LS,
so S$NEER deviations from baseline are zero for every other shock.

Usage:
    from model.equations import SMSParams, build_system
    p = SMSParams.load()                     # placeholder params + calibration.yaml
    p = SMSParams.load(steady_states=estimation.steady_states.steady_states(panel).values)   # P3.0
    sys = build_system(p, policy="endogenous")
"""

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from model.linear import expand, namespaces, system

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
CALIBRATION_PATH = CONFIG_DIR / "calibration.yaml"
PLACEHOLDER_PATH = CONFIG_DIR / "placeholder_params.yaml"

POLICIES = ("endogenous", "exogenous")

# Variables of the 37-equation system (Blocks A, B, C), then the foreign block.
CORE_VARIABLES = [
    # Block A — trends (eqs 1-9)
    "LGDP_BAR", "G", "UNR_BAR", "UNR_G", "RR_BAR", "LS_BAR", "LZ_BAR", "DOT_LZ_BAR", "DOT_LS_BAR",
    # Block B — behavioural (eqs 10-20)
    "Y", "CSI", "CSI_GAP", "E_CSI", "E2_CSI", "CSI_BAR", "CAPREQ_BAR", "PIE", "DOT_LS", "RS", "LS_E",
    "UNR_GAP",
    # Block C — identities
    "LGDP", "GROWTH", "GROWTH4", "GROWTH_BAR", "GROWTH4_BAR", "LS", "DOT4_LS", "LZ", "LS_GAP", "LZ_GAP",
    "LCPI", "PIE4", "RR", "UNR", "PIETAR", "PIETARF",
]
FOREIGN_VARIABLES = ["LCPIF", "PIEF", "YF", "RR_US", "RR_US_BAR"]
VARIABLES = CORE_VARIABLES + FOREIGN_VARIABLES

# The 18 shocks of the README, then the three foreign-closure shocks.
SHOCKS = [
    "RES_LGDP_BAR", "RES_G", "RES_UNR_BAR", "RES_UNR_G", "RES_RR_BAR", "RES_LS_BAR", "RES_LZ_BAR",
    "RES_DOT_LZ_BAR", "RES_DOT_LS_BAR", "RES_Y", "RES_CSI_GAP", "RES_CSI_BAR", "RES_CAPREQ_BAR",
    "RES_PIE", "RES_DOT_LS", "RES_RS_DIFF", "RES_UNR_GAP", "RES_LCPIF",
]
CLOSURE_SHOCKS = ["RES_YF", "RES_RR_US", "RES_RR_US_BAR"]
ALL_SHOCKS = SHOCKS + CLOSURE_SHOCKS

# Eq 14 distributed-lag weights on E_CSI(-1) ... E_CSI(-7); they sum to 1.
E2_CSI_WEIGHTS = (0.12, 0.12, 0.12, 0.16, 0.20, 0.16, 0.12)

# Expected signs / ranges (README "Parameters to calibrate or estimate").
UNIT_INTERVAL = ("tau", "alpha3", "alpha4", "rho", "psi2", "theta1", "lambda1", "gamma1", "psi1", "alpha1",
                 "rho_yf", "rho_rr_us", "rho_rr_us_bar")
POSITIVE = ("mu", "beta1", "beta2", "beta3", "beta4", "beta5", "beta6", "lambda2", "lambda3", "lambda4",
            "lambda5", "lambda6", "gamma2", "gamma3", "gamma4", "theta2")


@dataclass
class SMSParams:
    """Every parameter, steady state and shock standard deviation of the SMS."""

    # Block A — trends
    tau: float
    mu: float
    alpha3: float
    alpha4: float
    rho: float
    psi2: float
    # Aggregate demand (eq 10)
    beta1: float
    beta2: float
    beta3: float
    beta4: float
    beta5: float
    beta6: float
    # Financial block (eqs 12, 15)
    omega: float
    theta1: float
    theta2: float
    theta3: float
    theta4: float
    # Phillips curve (eq 16)
    lambda1: float
    lambda2: float
    lambda3: float
    lambda4: float
    lambda5: float
    lambda6: float
    # Policy rule (eq 17)
    gamma1: float
    gamma2: float
    gamma3: float
    gamma4: float
    # UIP, S$NEER expectations, Okun's law (eqs 18-20)
    kappa: float
    psi1: float
    alpha1: float
    alpha2: float
    # Foreign closures
    rho_yf: float
    rho_rr_us: float
    rho_rr_us_bar: float
    # Steady states (% p.a., % for unemployment)
    growth_ss: float
    unr_ss: float
    rr_bar_ss: float
    dot_lz_ss: float
    PIETAR_SS: float
    PIETARF_SS: float
    RR_US_BAR_SS: float
    # One-sigma shock sizes, keyed by RES_* name
    sigma: dict = field(default_factory=dict)

    def __post_init__(self):
        self.validate()

    @property
    def dot_ls_bar_ss(self):
        """README steady-state consistency: DOT_LS_BAR_ss = dot_lz_ss + PIETARF_SS - PIETAR_SS."""
        return self.dot_lz_ss + self.PIETARF_SS - self.PIETAR_SS

    def validate(self):
        """Hard constraints; sign expectations are reported by sign_violations()."""
        if self.dot_lz_ss != 0.0:
            # Q11 (resolved 2026-10-28: keep 0, the data do not reject it): with dot_lz_ss != 0, eq 18 gives
            # RR_ss = rr_bar_ss - dot_lz_ss, so eq 10 needs LZ_GAP_ss = beta3*dot_lz_ss/beta4 != 0.
            raise ValueError("dot_lz_ss must be 0 (Q11 decision; otherwise steady-state LZ_GAP != 0)")
        missing = set(ALL_SHOCKS) - set(self.sigma)
        if missing:
            raise ValueError(f"sigma missing for {sorted(missing)}")
        extra = set(self.sigma) - set(ALL_SHOCKS)
        if extra:
            raise ValueError(f"sigma given for unknown shocks {sorted(extra)}")
        if any(s < 0 for s in self.sigma.values()):
            raise ValueError("shock standard deviations must be >= 0")

    def sign_violations(self):
        """Parameters outside the README's expected sign/range, as a list of messages."""
        out = [f"{k} = {getattr(self, k)} not in (0, 1)" for k in UNIT_INTERVAL
               if not 0 < getattr(self, k) < 1]
        out += [f"{k} = {getattr(self, k)} not > 0" for k in POSITIVE if not getattr(self, k) > 0]
        if not 0 < self.kappa <= 1:
            out.append(f"kappa = {self.kappa} not in (0, 1]")
        if not self.alpha2 < 0:
            out.append(f"alpha2 = {self.alpha2} not < 0")
        return out

    def replace(self, **changes):
        """Copy with some fields changed (sigma entries via sigma={...} merge)."""
        if "sigma" in changes:
            changes["sigma"] = {**self.sigma, **changes["sigma"]}
        return dataclasses.replace(self, **changes)

    @classmethod
    def load(cls, placeholder_path=PLACEHOLDER_PATH, calibration_path=CALIBRATION_PATH, steady_states=None):
        """Parameters and sigmas from the placeholder file (P2.11); steady states resolved by
        resolve_steady_states() (P3.0: data-based values ahead of calibration.yaml)."""
        with open(placeholder_path, encoding="utf-8") as f:
            ph = yaml.safe_load(f)
        kw = {k: v["value"] for k, v in (ph.get("params") or {}).items()}
        used = resolve_steady_states(steady_states, placeholder_path, calibration_path)
        kw.update({k: u["value"] for k, u in used.items()})
        kw["sigma"] = {k: v["value"] for k, v in (ph.get("sigma") or {}).items()}
        missing = [f.name for f in dataclasses.fields(cls) if kw.get(f.name) is None]
        if missing:
            raise ValueError(f"no value for {missing} in {calibration_path.name} or {placeholder_path.name}")
        return cls(**kw)


def resolve_steady_states(steady_states=None, placeholder_path=PLACEHOLDER_PATH,
                          calibration_path=CALIBRATION_PATH):
    """{name: {value, source}} for every steady state and theta3/theta4 (plan task P3.0).

    Precedence: a calibration.yaml entry marked `override: true`; then `steady_states`
    (data-based, from estimation.steady_states); then a non-null calibration.yaml entry;
    then the placeholder file. calibration.yaml entries are a number or {value, override}.
    """
    with open(calibration_path, encoding="utf-8") as f:
        cal = yaml.safe_load(f)
    with open(placeholder_path, encoding="utf-8") as f:
        ph = yaml.safe_load(f)
    data = dict(steady_states or {})
    known = set()
    used = {}
    for section in ("steady_state", "capital"):
        entries = cal.get(section) or {}
        fallback = {k: v["value"] for k, v in (ph.get(section) or {}).items()}
        known |= set(entries) | set(fallback)
        for k in dict.fromkeys([*entries, *fallback]):
            entry = entries.get(k)
            value, override = (entry.get("value"), entry.get("override", False)) if isinstance(entry, dict) \
                else (entry, False)
            if override:
                used[k] = {"value": value, "source": f"{calibration_path.name} (override)"}
            elif data.get(k) is not None:
                used[k] = {"value": float(data[k]), "source": "data (estimation.steady_states)"}
            elif value is not None:
                used[k] = {"value": value, "source": calibration_path.name}
            else:
                used[k] = {"value": fallback.get(k), "source": placeholder_path.name}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"steady_states given for unknown names {sorted(unknown)}")
    return used


def equations(p, policy="endogenous"):
    """(label, lhs, rhs) for every equation, numbered as in the README."""
    if policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}, got {policy!r}")
    x, e = namespaces(VARIABLES, ALL_SHOCKS)
    e2_csi = sum(w * x.E_CSI(-(j + 1)) for j, w in enumerate(E2_CSI_WEIGHTS))
    if policy == "endogenous":
        rule = ("17 DOT_LS", x.DOT_LS - x.DOT_LS_BAR,
                p.gamma1 * (x.DOT_LS(-1) - x.DOT_LS_BAR(-1))
                + (1 - p.gamma1) * (p.gamma2 * (x.PIE4(+3) - x.PIETAR) - p.gamma3 * x.LS_GAP + p.gamma4 * x.Y)
                + e.RES_DOT_LS)
    else:
        rule = ("17x DOT_LS (exogenous policy)", x.DOT_LS, p.dot_ls_bar_ss + e.RES_DOT_LS)
    return [
        # Block A — trend processes
        ("1 LGDP_BAR", x.LGDP_BAR,
         x.LGDP_BAR(-1) + x.G / 4 - (p.mu / 4) * (x.CSI_BAR - x.CSI_BAR(-40)) / 40 + e.RES_LGDP_BAR),
        ("2 G", x.G, p.tau * p.growth_ss + (1 - p.tau) * x.G(-1) + e.RES_G),
        ("3 UNR_BAR", x.UNR_BAR,
         (1 - p.alpha3) * x.UNR_BAR(-1) + p.alpha3 * p.unr_ss + x.UNR_G + e.RES_UNR_BAR),
        ("4 UNR_G", x.UNR_G, (1 - p.alpha4) * x.UNR_G(-1) + e.RES_UNR_G),
        ("5 RR_BAR", x.RR_BAR, p.rho * p.rr_bar_ss + (1 - p.rho) * x.RR_BAR(-1) + e.RES_RR_BAR),
        ("6 LS_BAR", x.LS_BAR, x.LS_BAR(-1) + x.DOT_LS_BAR / 4 + e.RES_LS_BAR),
        ("7 LZ_BAR", x.LZ_BAR, x.LZ_BAR(-1) + x.DOT_LZ_BAR / 4 + e.RES_LZ_BAR),
        ("8 DOT_LZ_BAR", x.DOT_LZ_BAR,
         p.psi2 * p.dot_lz_ss + (1 - p.psi2) * x.DOT_LZ_BAR(-1) + e.RES_DOT_LZ_BAR),
        ("9 DOT_LS_BAR", x.DOT_LS_BAR, x.DOT_LZ_BAR + x.PIETARF - x.PIETAR + e.RES_DOT_LS_BAR),
        # Block B — behavioural equations
        ("10 Y", x.Y,
         p.beta1 * x.Y(-1) + p.beta2 * x.Y(+1) - p.beta3 * (x.RR(-1) - x.RR_BAR(-1))
         - p.beta4 * x.LZ_GAP(-1) + p.beta5 * x.YF - p.beta6 * x.E2_CSI + e.RES_Y),
        ("11 CSI_GAP", x.CSI_GAP, x.CSI - x.CSI_BAR),
        ("12 CSI_GAP", x.CSI_GAP, p.omega * x.Y(+4) + e.RES_CSI_GAP),
        ("13 E_CSI", x.E_CSI, e.RES_CSI_GAP),
        ("14 E2_CSI", x.E2_CSI, e2_csi),
        ("15 CSI_BAR", x.CSI_BAR,
         (1 - p.theta1) * (p.theta3 - p.theta2 * p.theta4) + p.theta1 * x.CSI_BAR(-1)
         + (1 - p.theta1) * p.theta2 * x.CAPREQ_BAR(-1) + e.RES_CSI_BAR),
        ("15b CAPREQ_BAR", x.CAPREQ_BAR, x.CAPREQ_BAR(-1) + e.RES_CAPREQ_BAR),
        ("16 PIE", x.PIE,
         p.lambda1 * x.PIE(+1) + (1 - p.lambda1) * x.PIE(-1) + p.lambda2 * x.Y
         - p.lambda3 * (x.LZ_GAP - x.LZ_GAP(-1))
         - p.lambda4 * e.RES_G - p.lambda5 * e.RES_LGDP_BAR + p.lambda6 * e.RES_CAPREQ_BAR - e.RES_PIE),
        rule,
        ("18 RS", x.RS,
         p.kappa * (x.RR_US + x.PIEF(+1) - 4 * (x.LS_E - x.LS_E(-1)) + (x.RR_BAR(+1) - x.RR_US_BAR(+1)))
         + (1 - p.kappa) * x.RS(-1) + e.RES_RS_DIFF),
        ("19 LS_E", x.LS_E, p.psi1 * x.LS(+1) + (1 - p.psi1) * x.LS(-1)),
        ("20 UNR_GAP", x.UNR_GAP, p.alpha1 * x.UNR_GAP(-1) + p.alpha2 * x.Y + e.RES_UNR_GAP),
        # Block C — identities and definitions
        ("C Y", x.Y, x.LGDP - x.LGDP_BAR),
        ("C GROWTH", x.GROWTH, 4 * (x.LGDP - x.LGDP(-1))),
        ("C GROWTH4", x.GROWTH4, x.LGDP - x.LGDP(-4)),
        ("C GROWTH_BAR", x.GROWTH_BAR, 4 * (x.LGDP_BAR - x.LGDP_BAR(-1))),
        ("C GROWTH4_BAR", x.GROWTH4_BAR, x.LGDP_BAR - x.LGDP_BAR(-4)),
        ("C LS", x.LS, x.LS(-1) + x.DOT_LS / 4),
        ("C DOT4_LS", x.DOT4_LS, x.LS - x.LS(-4)),
        ("C LZ", x.LZ, x.LS - x.LCPIF + x.LCPI),
        ("C LS_GAP", x.LS_GAP, x.LS - x.LS_BAR),
        ("C LZ_GAP", x.LZ_GAP, x.LZ - x.LZ_BAR),
        ("C LCPI", x.LCPI, x.LCPI(-1) + x.PIE / 4),
        ("C PIE4", x.PIE4, (x.PIE + x.PIE(-1) + x.PIE(-2) + x.PIE(-3)) / 4),
        ("C RR", x.RR, x.RS - x.PIE(+1)),
        ("C UNR", x.UNR, x.UNR_BAR + x.UNR_GAP),
        ("C PIETAR", x.PIETAR, p.PIETAR_SS),
        ("C PIETARF", x.PIETARF, p.PIETARF_SS),
        # Foreign block (exogenous to the SMS; closures for a standalone model)
        ("F PIEF", x.PIEF, 4 * (x.LCPIF - x.LCPIF(-1))),
        ("F LCPIF", x.LCPIF, x.LCPIF(-1) + x.PIETARF / 4 + e.RES_LCPIF),
        ("F YF", x.YF, p.rho_yf * x.YF(-1) + e.RES_YF),
        ("F RR_US_BAR", x.RR_US_BAR,
         p.rho_rr_us_bar * p.RR_US_BAR_SS + (1 - p.rho_rr_us_bar) * x.RR_US_BAR(-1) + e.RES_RR_US_BAR),
        ("F RR_US", x.RR_US - x.RR_US_BAR, p.rho_rr_us * (x.RR_US(-1) - x.RR_US_BAR(-1)) + e.RES_RR_US),
    ]


def build_system(p, policy="endogenous"):
    """The expanded linear system (auxiliary leads/lags added), ready for model.linear.matrices."""
    return expand(system(VARIABLES, ALL_SHOCKS, equations(p, policy)))
