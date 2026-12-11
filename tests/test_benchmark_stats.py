import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))

from stats import mcnemar_exact_p, wilson_interval  # noqa: E402


def test_wilson_interval_matches_reference_values():
    # Reference: Wilson 95% CI for 81/263 (Newcombe 1998, Table I example) ~= (0.2553, 0.3662)
    lo, hi = wilson_interval(81, 263)
    assert lo == pytest.approx(0.2553, abs=5e-4)
    assert hi == pytest.approx(0.3662, abs=5e-4)
    # Boundary cases stay within [0, 1] and are non-degenerate
    lo0, hi0 = wilson_interval(0, 10)
    assert lo0 == 0.0 and 0.25 < hi0 < 0.35
    lo1, hi1 = wilson_interval(10, 10)
    assert hi1 == pytest.approx(1.0) and 0.65 < lo1 < 0.75
    assert wilson_interval(0, 0) == (0.0, 0.0)
    with pytest.raises(ValueError):
        wilson_interval(11, 10)


def test_mcnemar_exact_matches_binomial_reference():
    # No discordant pairs -> no evidence of difference
    assert mcnemar_exact_p(0, 0) == 1.0
    # Symmetric discordance -> p == 1
    assert mcnemar_exact_p(5, 5) == 1.0
    # b=0, c=6 -> 2 * 0.5**6 = 0.03125
    assert mcnemar_exact_p(0, 6) == pytest.approx(0.03125)
    # b=2, c=10 -> 2 * P(X<=2 | n=12) = 2 * (1 + 12 + 66) / 4096
    assert mcnemar_exact_p(2, 10) == pytest.approx(2 * 79 / 4096)
    # Order of arguments does not matter for a two-sided test
    assert mcnemar_exact_p(10, 2) == mcnemar_exact_p(2, 10)
    # Large n stays numerically exact (no float overflow)
    assert 0.0 < mcnemar_exact_p(480, 520) < 1.0
