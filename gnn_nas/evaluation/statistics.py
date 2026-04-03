"""
Statistical utilities for publication-quality results.

Provides bootstrap confidence intervals, hypothesis testing with
multiple-comparison correction, and formatted summary strings.

Author: Jose Santiago Echevarria
"""

import numpy as np
from typing import List, Tuple, Union
from scipy import stats


def bootstrap_ci(
    values: Union[np.ndarray, List[float]],
    confidence: float = 0.95,
    n_bootstrap: int = 1000,
    random_state: int = 42,
) -> Tuple[float, float, float]:
    """
    Compute a bootstrap confidence interval for the mean.

    Args:
        values: Array of observed values.
        confidence: Confidence level (e.g. 0.95 for 95% CI).
        n_bootstrap: Number of bootstrap resamples.
        random_state: Random seed for reproducibility.

    Returns:
        (mean, lower, upper) where lower/upper are the CI bounds.
    """
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.RandomState(random_state)

    n = len(values)
    boot_means = np.empty(n_bootstrap, dtype=np.float64)
    for i in range(n_bootstrap):
        sample = values[rng.randint(0, n, size=n)]
        boot_means[i] = sample.mean()

    alpha = 1.0 - confidence
    lower = float(np.percentile(boot_means, 100 * alpha / 2))
    upper = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
    mean = float(values.mean())

    return mean, lower, upper


def wilcoxon_test(
    a: Union[np.ndarray, List[float]],
    b: Union[np.ndarray, List[float]],
) -> Tuple[float, float, float]:
    """
    Perform a Wilcoxon signed-rank test and compute rank-biserial effect size.

    The Wilcoxon test is a non-parametric paired test suitable for comparing
    two models evaluated on the same set of folds or benchmarks.

    Args:
        a: Metric values for method A (one per fold / dataset).
        b: Metric values for method B (one per fold / dataset).

    Returns:
        (statistic, p_value, effect_size) where effect_size is the
        rank-biserial correlation r = 1 - 2T / (n*(n+1)/2), ranging
        from -1 to 1.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    differences = a - b
    # Drop zero differences (Wilcoxon convention)
    nonzero_mask = differences != 0.0
    differences = differences[nonzero_mask]

    if len(differences) == 0:
        return 0.0, 1.0, 0.0

    statistic, p_value = stats.wilcoxon(differences, alternative="two-sided")

    n = len(differences)
    effect_size = 1.0 - (2.0 * statistic) / (n * (n + 1) / 2.0)

    return float(statistic), float(p_value), float(effect_size)


def bonferroni_correct(
    p_values: Union[np.ndarray, List[float]],
    alpha: float = 0.05,
) -> List[Tuple[float, bool]]:
    """
    Apply Bonferroni correction for multiple comparisons.

    Args:
        p_values: Raw p-values from individual tests.
        alpha: Family-wise significance level.

    Returns:
        List of (corrected_p_value, is_significant) tuples. Corrected
        p-values are clipped at 1.0.
    """
    p_values = np.asarray(p_values, dtype=np.float64)
    m = len(p_values)

    results: List[Tuple[float, bool]] = []
    for p in p_values:
        corrected = min(p * m, 1.0)
        results.append((float(corrected), corrected < alpha))

    return results


def format_mean_std(
    values: Union[np.ndarray, List[float]],
    precision: int = 4,
    latex: bool = True,
) -> str:
    """
    Format values as "mean ± std".

    Args:
        values: Observed values.
        precision: Number of decimal places.
        latex: If True, use LaTeX $\\pm$; if False, use Unicode ±.

    Returns:
        Formatted string, e.g. "0.8542 $\\pm$ 0.0123" (LaTeX) or
        "0.8542 ± 0.0123" (plain text).
    """
    values = np.asarray(values, dtype=np.float64)
    mean = values.mean()
    std = values.std(ddof=1) if len(values) > 1 else 0.0
    pm = r"$\pm$" if latex else "\u00b1"
    return f"{mean:.{precision}f} {pm} {std:.{precision}f}"


def format_mean_ci(
    values: Union[np.ndarray, List[float]],
    confidence: float = 0.95,
    precision: int = 4,
    n_bootstrap: int = 1000,
) -> str:
    """
    Format values as "mean [lower, upper]" using bootstrap CI.

    Args:
        values: Observed values.
        confidence: Confidence level for the interval.
        precision: Number of decimal places.
        n_bootstrap: Number of bootstrap resamples.

    Returns:
        Formatted string, e.g. "0.8542 [0.8321, 0.8765]".
    """
    mean, lower, upper = bootstrap_ci(
        values, confidence=confidence, n_bootstrap=n_bootstrap
    )
    return f"{mean:.{precision}f} [{lower:.{precision}f}, {upper:.{precision}f}]"
