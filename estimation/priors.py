"""Prior distributions from config/priors.yaml (plan tasks P3.13, P3.15; used by P3.16 and P4.1).

Each entry is {dist, mean, sd, source}, parametrised by its mean and standard
deviation (moment matching):

    beta       on (0, 1)                 a = m*k, b = (1-m)*k, k = m(1-m)/sd^2 - 1
    gamma      on (0, inf)               shape m^2/sd^2, scale sd^2/m
    neg_gamma  on (-inf, 0)              -X with X ~ gamma(|m|, sd)   (alpha2 < 0)
    invgamma   on (0, inf)               shape m^2/sd^2 + 2, scale m*(shape - 1)   (shock sigmas)
    normal     on R

Entries live under `params` (SMSParams fields) and `sigma` (RES_* names).

Usage:
    pri = Priors.load()
    pri.logpdf(p)                     # sum of log densities at an SMSParams
    draws = pri.sample(1000, rng)     # DataFrame, one column per entry ("sigma_RES_Y" for sigmas)
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

PRIORS_PATH = Path(__file__).resolve().parent.parent / "config" / "priors.yaml"
DISTS = ("beta", "gamma", "neg_gamma", "invgamma", "normal")


def frozen(dist, mean, sd):
    """scipy frozen distribution with the given mean and sd (neg_gamma returns the gamma of -X)."""
    if sd <= 0:
        raise ValueError("sd must be > 0")
    if dist == "beta":
        if not 0 < mean < 1 or sd ** 2 >= mean * (1 - mean):
            raise ValueError(f"beta needs 0 < mean < 1 and sd^2 < m(1-m); got {mean}, {sd}")
        k = mean * (1 - mean) / sd ** 2 - 1
        return stats.beta(mean * k, (1 - mean) * k)
    if dist in ("gamma", "neg_gamma"):
        m = abs(mean) if dist == "neg_gamma" else mean
        if m <= 0:
            raise ValueError(f"{dist} needs a non-zero mean of the right sign; got {mean}")
        return stats.gamma(m ** 2 / sd ** 2, scale=sd ** 2 / m)
    if dist == "invgamma":
        if mean <= 0:
            raise ValueError("invgamma needs mean > 0")
        a = mean ** 2 / sd ** 2 + 2
        return stats.invgamma(a, scale=mean * (a - 1))
    if dist == "normal":
        return stats.norm(mean, sd)
    raise ValueError(f"unknown dist {dist!r}; use one of {DISTS}")


@dataclass
class Prior:
    name: str            # SMSParams field, or "sigma_RES_*"
    dist: str
    mean: float
    sd: float
    source: str

    def __post_init__(self):
        if not str(self.source or "").strip():
            raise ValueError(f"{self.name}: every prior needs a source (P3.13)")
        self._f = frozen(self.dist, self.mean, self.sd)
        self._sign = -1.0 if self.dist == "neg_gamma" else 1.0

    def logpdf(self, x):
        return float(self._f.logpdf(self._sign * x))

    def sample(self, n, rng):
        return self._sign * self._f.rvs(size=n, random_state=rng)

    def interval(self, level=0.90):
        lo, hi = self._sign * np.array(self._f.interval(level))
        return tuple(sorted((float(lo), float(hi))))


class Priors:
    def __init__(self, priors):
        self.priors = {p.name: p for p in priors}

    @classmethod
    def load(cls, path=PRIORS_PATH):
        with open(path, encoding="utf-8") as f:
            spec = yaml.safe_load(f) or {}
        out = [Prior(k, v["dist"], v["mean"], v["sd"], v.get("source"))
               for k, v in (spec.get("params") or {}).items()]
        out += [Prior(f"sigma_{k}", v["dist"], v["mean"], v["sd"], v.get("source"))
                for k, v in (spec.get("sigma") or {}).items()]
        return cls(out)

    @property
    def names(self):
        return list(self.priors)

    def value_of(self, p, name):
        return p.sigma[name[6:]] if name.startswith("sigma_") else getattr(p, name)

    def logpdf(self, p):
        return sum(pr.logpdf(self.value_of(p, k)) for k, pr in self.priors.items())

    def sample(self, n, rng):
        return pd.DataFrame({k: pr.sample(n, rng) for k, pr in self.priors.items()})

    def apply(self, base, row):
        """SMSParams with the prior entries set from a draw (Series or dict)."""
        kw = {k: float(v) for k, v in row.items() if not k.startswith("sigma_")}
        sig = {k[6:]: float(v) for k, v in row.items() if k.startswith("sigma_")}
        return base.replace(**kw, sigma=sig)

    def table(self, level=0.90):
        rows = []
        for k, pr in self.priors.items():
            lo, hi = pr.interval(level)
            rows.append({"parameter": k, "dist": pr.dist, "mean": pr.mean, "sd": pr.sd, "q05": lo, "q95": hi,
                         "source": pr.source})
        return pd.DataFrame(rows).set_index("parameter")
