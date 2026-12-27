"""Log-variance CSP features per band (Flow 7.4, stage 6)."""

import numpy as np


def compute_log_variance_features(band_windows_uv, weights):
    """g_j = log(var(w_j' X) / sum of var over the filters of that band).

    Inputs: band_windows_uv (n_windows, n_bands, n_channels, n_window_samples) µV;
    weights (n_bands, n_filters, n_channels) CSP filters of one class model.
    Output: (n_windows, n_bands * n_filters); feature index = band_idx * n_filters + filter_idx.
    Raises: ValueError when a feature is not finite (a window with no variance).
    Assumptions: none.
    """
    # Step 1: project every band with its own filters and take the variance over time.
    variances = np.stack(
        [(band_weights @ band_windows_uv[:, band_idx]).var(axis=-1) for band_idx, band_weights in enumerate(weights)],
        axis=1,
    )
    # Step 2: Flow 7.4, stage 6: log of the share inside the band.
    with np.errstate(divide="ignore", invalid="ignore"):
        features = np.log(variances / variances.sum(axis=-1, keepdims=True))
    if not np.isfinite(features).all():
        raise ValueError("log-variance feature is not finite: a window has no variance in a band")
    return features.reshape(len(band_windows_uv), len(weights) * weights.shape[1])
