"""Bai-Perron multiple mean-break test, for the sample-period robustness check (plan task P3.6).

Model: y_t = mu_j + u_t within segment j. The least-squares break dates for
each number of breaks m come from Bai and Perron's (2003) dynamic programme over
segment sums of squares; m is chosen by BIC (session-4 choice; Bai-Perron's
sup-F sequence is not needed for a robustness check). Segments are at least
``trim`` of the sample long (15% by default).

Usage:
    mean_breaks(4 * panel["LGDP"].diff())      # BreakResult(breaks=[Period...], means=[...], bic=...)
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

TRIM = 0.15
MAX_BREAKS = 5


@dataclass
class BreakResult:
    breaks: list           # first quarter of each new segment
    means: list            # segment means
    segments: list         # (start, end) quarters
    bic: dict              # m -> BIC
    ssr: dict              # m -> sum of squared residuals


def _ssr_table(y, h):
    """ssr[i, j] = SSR of y[i:j+1] around its mean, for segments of length >= h (else inf)."""
    n = len(y)
    c1, c2 = np.r_[0, np.cumsum(y)], np.r_[0, np.cumsum(y * y)]
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    length = j - i + 1
    with np.errstate(invalid="ignore", divide="ignore"):
        s = c1[j + 1] - c1[i]
        ssr = c2[j + 1] - c2[i] - s * s / length
    return np.where(length >= h, ssr, np.inf)


def mean_breaks(series, max_breaks=MAX_BREAKS, trim=TRIM):
    """Least-squares mean breaks with the number chosen by BIC."""
    s = pd.Series(series).dropna()
    y, n = s.to_numpy(float), len(s)
    h = max(2, int(np.ceil(trim * n)))
    max_breaks = min(max_breaks, n // h - 1)
    table = _ssr_table(y, h)
    # best[m][j]: min SSR of y[0..j] with m breaks; arg[m][j]: start of the last segment
    best, arg = [table[0].copy()], [np.zeros(n, int)]
    for m in range(1, max_breaks + 1):
        b, a = np.full(n, np.inf), np.zeros(n, int)
        for j in range((m + 1) * h - 1, n):
            starts = np.arange(m * h, j - h + 2)
            cand = best[m - 1][starts - 1] + table[starts, j]
            k = int(np.argmin(cand))
            b[j], a[j] = cand[k], starts[k]
        best.append(b)
        arg.append(a)

    ssr = {m: float(best[m][n - 1]) for m in range(max_breaks + 1)}
    bic = {m: n * np.log(v / n) + (2 * m + 1) * np.log(n) for m, v in ssr.items()}
    m = min(bic, key=bic.get)
    starts, j = [], n - 1
    for k in range(m, 0, -1):
        starts.append(int(arg[k][j]))
        j = starts[-1] - 1
    starts = sorted(starts)
    bounds = list(zip([0, *starts], [*(x - 1 for x in starts), n - 1], strict=True))
    return BreakResult([s.index[x] for x in starts], [float(y[a:b + 1].mean()) for a, b in bounds],
                       [(s.index[a], s.index[b]) for a, b in bounds], bic, ssr)
