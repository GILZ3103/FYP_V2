"""CSP one-vs-rest spatial filters inside the real rank of the data (Flow 7.4, stage 5; REQ-M4-04, REQ-M4-05)."""

from typing import NamedTuple

import numpy as np
from scipy.linalg import eigh

# Directions weaker than this share of the strongest are empty (the average reference removes one).
# ASSUMPTION A50 → Documentation/ASSUMPTIONS.md#a50
RANK_CUTOFF_RATIO = 1e-10


class CspFilters(NamedTuple):
    """Output of fit_csp_filters.

    weights: (2 * filters_per_end, n_channels), one filter per row, largest eigenvalue first.
    eigenvalues: (2 * filters_per_end,) in [0, 1], descending; 0.5 = no difference.
    rank: number of independent directions in the data.
    """

    weights: np.ndarray
    eigenvalues: np.ndarray
    rank: int


def compute_window_covariances(windows_uv):
    """Normalised covariance C = X X' / trace(X X') of every window.

    Inputs: windows_uv (n_windows, n_channels, n_window_samples) µV.
    Output: (n_windows, n_channels, n_channels), unit trace, no unit.
    Raises: ValueError for non-finite samples or a window with zero power.
    Assumptions: none.
    """
    # Step 1: Flow 7.4, stage 5: X X' per window, then divide by its trace.
    windows_array = np.asarray(windows_uv, dtype=np.float64)
    if not np.isfinite(windows_array).all():
        raise ValueError("EEG windows hold NaN or inf")
    products = windows_array @ windows_array.swapaxes(-1, -2)
    traces = np.trace(products, axis1=-2, axis2=-1)
    if not (traces > 0).all():
        raise ValueError("an EEG window has zero power (trace 0), its covariance cannot be normalised")
    return products / traces[:, None, None]


def fit_csp_filters(class_covariance, rest_covariance, filters_per_end):
    """Solve Sigma_c w = lambda (Sigma_c + Sigma_not_c) w inside the real rank and keep both ends.

    Inputs: class_covariance and rest_covariance (n_channels, n_channels): mean normalised covariance of the
    class and of all other classes ("not class"); filters_per_end (csp_filters_per_end).
    Output: CspFilters; w'(Sigma_c + Sigma_not_c)w = 1, the largest-magnitude entry of w is positive.
    Raises: ValueError when the rank is below 2 * filters_per_end.
    Assumptions: A50.
    """
    # Step 1: keep the non-empty directions of the sum and whiten them.
    values, vectors = eigh(class_covariance + rest_covariance)
    keep = values > RANK_CUTOFF_RATIO * values[-1]
    rank = int(keep.sum())
    if rank < 2 * filters_per_end:
        raise ValueError(f"data rank {rank} is below the {2 * filters_per_end} CSP filters needed")
    whitening = vectors[:, keep] / np.sqrt(values[keep])

    # Step 2: Flow 7.4, stage 5: eigen-decomposition of the whitened class covariance, largest first.
    eigenvalues, rotations = eigh(whitening.T @ class_covariance @ whitening)
    filters = (whitening @ rotations[:, ::-1]).T
    chosen = np.r_[0:filters_per_end, rank - filters_per_end:rank]

    # Step 3: fix the sign so a rerun gives the same filters.
    weights = filters[chosen]
    largest = weights[np.arange(len(weights)), np.abs(weights).argmax(axis=1)]
    return CspFilters(weights * np.sign(largest)[:, None], eigenvalues[::-1][chosen], rank)
