"""
Paired statistics for benchmark arm comparisons (stdlib only, no SciPy).

- `wilson_interval`: Wilson score 95% confidence interval for a binomial proportion.
- `mcnemar_exact_p`: Exact two-sided McNemar test (binomial test on discordant pairs).
"""

from __future__ import annotations

from fractions import Fraction
from math import comb, sqrt

Z_95 = 1.959963984540054


def wilson_interval(successes: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval for `successes / n`. Returns `(0.0, 0.0)` when `n == 0`."""
    if n <= 0:
        return 0.0, 0.0
    if successes < 0 or successes > n:
        raise ValueError(f"successes={successes} must be within [0, n={n}]")
    p = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))) / denom
    return max(0.0, center - half), min(1.0, center + half)


def mcnemar_exact_p(b: int, c: int) -> float:
    """
    Exact two-sided McNemar p-value.

    `b` = pairs where arm X is correct and arm Y is wrong,
    `c` = pairs where arm X is wrong and arm Y is correct.
    Under H0 the discordant pairs follow Binomial(b + c, 0.5).
    """
    if b < 0 or c < 0:
        raise ValueError("discordant counts must be non-negative")
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = Fraction(sum(comb(n, i) for i in range(k + 1)), 2**n)
    return float(min(Fraction(1), 2 * tail))
