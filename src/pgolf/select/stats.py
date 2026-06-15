"""Statistical utilities for significance claims, no scipy dependency.

The selection gate compares a candidate's per-seed BPB (bits per byte) against a
baseline reproduction. To call one config "better" we want more than a lower
mean: we want the difference to survive unequal-variance noise across a handful
of seeds. Welch's t-test does that. The competition's record bar (a fixed nats
margin at p<0.01 versus the merged rank-1) is the motivating use, but the test is
generic.

Everything here is pure-Python so the selection step runs anywhere, including a
laptop with no compiled numerics installed. The t-distribution CDF is computed
from the regularized incomplete beta function via Lentz's continued fraction,
which is accurate across the p-value range we care about (roughly 1e-4 to 0.5).
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class TTestResult:
    candidate_mean: float
    candidate_std: float
    candidate_n: int
    baseline_mean: float
    baseline_std: float
    baseline_n: int
    delta: float  # candidate - baseline (negative means candidate is better)
    t: float
    df: float
    p_one_sided: float  # P(candidate < baseline)
    significant_at_001: bool
    significant_at_005: bool


def _welch_t_and_df(
    x_mean: float, x_std: float, x_n: int,
    y_mean: float, y_std: float, y_n: int,
) -> tuple[float, float]:
    """Welch's t statistic and Satterthwaite degrees of freedom.

    x and y are independent samples with possibly unequal variances.
    """
    if x_n < 2 or y_n < 2:
        return float("nan"), float("nan")
    sx2_n = (x_std ** 2) / x_n
    sy2_n = (y_std ** 2) / y_n
    denom = math.sqrt(sx2_n + sy2_n)
    if denom == 0:
        return float("nan"), float("nan")
    t = (x_mean - y_mean) / denom
    num = (sx2_n + sy2_n) ** 2
    den = (sx2_n ** 2) / (x_n - 1) + (sy2_n ** 2) / (y_n - 1)
    df = num / den if den > 0 else float("nan")
    return t, df


def _student_t_cdf(t: float, df: float) -> float:
    """One-sided P(T < t) for Student's t with df degrees of freedom.

    Uses the regularized incomplete beta function. Accurate enough for the
    p-values we care about and free of any scipy dependency.
    """
    if math.isnan(t) or math.isnan(df) or df <= 0:
        return float("nan")
    # P(T < t) = 1 - 0.5 * I_{df/(df+t^2)}(df/2, 1/2) when t > 0
    # Symmetric case for t < 0: P(T < t) = 0.5 * I_{df/(df+t^2)}(df/2, 1/2)
    x = df / (df + t * t)
    p = 0.5 * _regularized_incomplete_beta(x, df / 2.0, 0.5)
    return p if t < 0 else 1.0 - p


def _regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    """I_x(a, b) via Lentz's continued-fraction evaluation."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    # Use the symmetry I_x(a,b) = 1 - I_{1-x}(b,a) when x > (a+1)/(a+b+2) for stability
    if x > (a + 1.0) / (a + b + 2.0):
        return 1.0 - _regularized_incomplete_beta(1.0 - x, b, a)

    log_front = (
        a * math.log(x) + b * math.log(1.0 - x)
        - math.log(a)
        - _log_beta(a, b)
    )
    front = math.exp(log_front)

    eps = 1e-12
    fpmin = 1e-300
    c = 1.0
    d = 1.0 - (a + b) * x / (a + 1.0)
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, 200):
        m2 = 2 * m
        # Even step
        aa = m * (b - m) * x / ((a + m2 - 1.0) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        # Odd step
        aa = -(a + m) * (a + b + m) * x / ((a + m2) * (a + m2 + 1.0))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return front * h / a


def _log_beta(a: float, b: float) -> float:
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def welch_one_sided(
    candidate_seeds: list[float],
    baseline_seeds: list[float],
) -> TTestResult:
    """One-sided test: is candidate strictly less than baseline?

    Returns a TTestResult. p_one_sided is P(candidate < baseline) under H0.
    Lower BPB is better, so a candidate that beats the baseline gives a small p.
    """
    if len(candidate_seeds) < 2 or len(baseline_seeds) < 2:
        raise ValueError("need at least 2 seeds per group")

    cn, bn = len(candidate_seeds), len(baseline_seeds)
    cmean = sum(candidate_seeds) / cn
    bmean = sum(baseline_seeds) / bn
    cstd = math.sqrt(sum((x - cmean) ** 2 for x in candidate_seeds) / (cn - 1))
    bstd = math.sqrt(sum((x - bmean) ** 2 for x in baseline_seeds) / (bn - 1))

    t, df = _welch_t_and_df(cmean, cstd, cn, bmean, bstd, bn)
    p = _student_t_cdf(t, df)
    delta = cmean - bmean

    return TTestResult(
        candidate_mean=cmean,
        candidate_std=cstd,
        candidate_n=cn,
        baseline_mean=bmean,
        baseline_std=bstd,
        baseline_n=bn,
        delta=delta,
        t=t,
        df=df,
        p_one_sided=p,
        significant_at_001=(p < 0.01),
        significant_at_005=(p < 0.05),
    )


def required_n_for_power(
    expected_delta: float,
    expected_std: float,
    alpha: float = 0.01,
    power: float = 0.80,
) -> int:
    """Approximate per-group sample size for Welch's t at a given alpha and power.

    Uses the normal (z) approximation for speed and returns a conservative
    integer. For alpha=0.01 one-sided z=2.326; for power=0.80 z=0.8416. Useful
    for deciding how many seeds a confirmation run needs before you pay for them.
    """
    if expected_delta == 0 or expected_std == 0:
        return 999
    z_alpha = 2.326  # one-sided 0.01
    z_beta = 0.8416  # power 0.80
    n = 2 * ((z_alpha + z_beta) ** 2) * (expected_std ** 2) / (expected_delta ** 2)
    return max(2, math.ceil(n))
