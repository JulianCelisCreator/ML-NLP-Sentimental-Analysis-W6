"""Clinical and agreement metrics for Workshop 6.

So far this holds the agreement statistics used by the EDA. Sensitivity, specificity, PPV, NPV,
threshold sweeps and subgroup metrics will be added with the training code.
"""

from __future__ import annotations

import numpy as np


def fleiss_kappa(counts: np.ndarray) -> float:
    """Fleiss' kappa for an (items x categories) matrix of rating counts.

    Every row must sum to the same number of raters n >= 2.
    """
    counts = np.asarray(counts, dtype=float)
    n = counts.sum(axis=1)
    if not np.allclose(n, n[0]) or n[0] < 2:
        raise ValueError("every item needs the same number (>= 2) of ratings")
    n = n[0]
    p_j = counts.sum(axis=0) / counts.sum()
    p_i = (np.square(counts).sum(axis=1) - n) / (n * (n - 1))
    p_bar, p_e = p_i.mean(), np.square(p_j).sum()
    return float((p_bar - p_e) / (1 - p_e))


def fleiss_kappa_per_category(counts: np.ndarray) -> np.ndarray:
    """Category-wise Fleiss' kappa (agreement on "this category vs the rest")."""
    counts = np.asarray(counts, dtype=float)
    n = counts.sum(axis=1)[0]
    m = counts.shape[0]
    p_j = counts.sum(axis=0) / (m * n)
    num = (counts * (n - counts)).sum(axis=0)
    return 1 - num / (m * n * (n - 1) * p_j * (1 - p_j))
