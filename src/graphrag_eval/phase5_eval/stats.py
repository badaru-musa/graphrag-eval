# src/graphrag_eval/phase5_eval/stats.py
from __future__ import annotations
import numpy as np


def paired_bootstrap_ci(a: np.ndarray, b: np.ndarray,
                        n_resamples: int = 10000, alpha: float = 0.05,
                        seed: int = 42) -> tuple[float, float, float]:
    """Returns (mean_delta, ci_low, ci_high) on a-b."""
    rng = np.random.default_rng(seed)
    deltas = a - b
    n = len(deltas)
    samples = rng.choice(deltas, size=(n_resamples, n), replace=True).mean(axis=1)
    lo = float(np.quantile(samples, alpha / 2))
    hi = float(np.quantile(samples, 1 - alpha / 2))
    return float(deltas.mean()), lo, hi


def permutation_test(a: np.ndarray, b: np.ndarray,
                     n_iter: int = 10000, seed: int = 42) -> float:
    """Two-sided paired permutation test on the mean of a-b. Returns p-value."""
    rng = np.random.default_rng(seed)
    deltas = a - b
    observed = abs(deltas.mean())
    signs = rng.choice([-1, 1], size=(n_iter, len(deltas)))
    null_means = np.abs((signs * deltas).mean(axis=1))
    return float((null_means >= observed).mean())
