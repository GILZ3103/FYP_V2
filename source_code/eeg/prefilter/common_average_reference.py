"""Common average reference for the 16-channel EEG (Flow 7.3, stage 4)."""

import numpy as np


def apply_common_average_reference(eeg_uv: np.ndarray) -> np.ndarray:
    """Subtract the mean over channels from every sample (common average reference).

    Inputs:
        eeg_uv: EEG in µV, shape (n_channels, n_samples), n_channels >= 2, all finite.
    Output:
        New array in µV, same shape; the mean over channels is 0 at every sample.
    Raises:
        ValueError if eeg_uv is not 2-D, has fewer than 2 channels, or has a NaN / inf
        (one bad sample would spread to every channel through the mean).
    Assumptions: none (MASTERPLAN section 7.3 fixes the CAR over the 16 channels).
    """
    # Step 1: reject inputs the mean would silently corrupt.
    if eeg_uv.ndim != 2:
        raise ValueError(f"eeg_uv must be 2-D (n_channels, n_samples), got {eeg_uv.ndim}-D")
    if eeg_uv.shape[0] < 2:
        raise ValueError(f"CAR needs at least 2 channels, got {eeg_uv.shape[0]}")
    if not np.isfinite(eeg_uv).all():
        raise ValueError("eeg_uv holds NaN or inf; CAR would spread it to every channel")

    # Step 2: Flow 7.3, stage 4: subtract the across-channel mean at each sample.
    return eeg_uv - eeg_uv.mean(axis=0, keepdims=True)
