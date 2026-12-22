"""Sliding-window cutter on a shared end-time grid (Flow 7.3 stage 6, Flow 7.5 stage 4; MASTERPLAN section 10).

Window ends sit at k * step_s for integer k, so EEG and EMG windows with the same k end at the
same time whatever their sampling rates.
"""

import math
from typing import NamedTuple

import numpy as np

# Float-grid guard for ceil/floor of (time / step_s); not a tunable.
GRID_TOLERANCE = 1e-9


class SlidingWindows(NamedTuple):
    """Windows (W, C, n) uV, their end times (W,) s and end sample indices (W,) (window = [end - n, end))."""

    windows_uv: np.ndarray
    window_end_times_s: np.ndarray
    window_end_sample_indices: np.ndarray


def window_sample_count(window_length_s, sampling_rate_hz):
    """Samples per window = floor(window_length_s * rate + 0.5). Raises ValueError if < 1.
    Assumptions: A34."""
    # Step 1: round half up.
    sample_count = math.floor(window_length_s * sampling_rate_hz + 0.5)
    if sample_count < 1:
        raise ValueError(f"window of {window_length_s} s at {sampling_rate_hz} Hz has < 1 sample")
    return sample_count


def window_end_step_indices(signal_duration_s, window_length_s, step_s, signal_start_time_s=0.0):
    """Integer k values whose end time k * step_s lies in [start + L, start + T].

    Inputs: signal_duration_s T, window_length_s L, step_s S, signal_start_time_s: all s.
    Output: int array of k (may be empty). Assumptions: A22, A35.
    """
    # Step 1: ASSUMPTION A35 → Documentation/ASSUMPTIONS.md#a35 : window ends on the k * step_s grid.
    first_k = math.ceil((signal_start_time_s + window_length_s) / step_s - GRID_TOLERANCE)
    last_k = math.floor((signal_start_time_s + signal_duration_s) / step_s + GRID_TOLERANCE)
    return np.arange(first_k, last_k + 1, dtype=np.int64)


def cut_sliding_windows(signal_uv, sampling_rate_hz, window_length_s, step_s, signal_start_time_s=0.0):
    """Cut a (C, N) signal into windows ending on the k * step_s grid.

    Inputs: signal_uv (C, N) uV; sampling_rate_hz Hz; window_length_s, step_s, signal_start_time_s s.
    Output: SlidingWindows. Flow 7.3 stage 6. Assumptions: A22, A34, A35.
    """
    # Step 1: window size and grid (T = N / fs).
    signal_array = np.asarray(signal_uv, dtype=np.float64)
    if signal_array.ndim != 2:
        raise ValueError(f"signal must be 2-D (n_channels, n_samples), got {signal_array.ndim}-D")
    window_samples = window_sample_count(window_length_s, sampling_rate_hz)
    step_indices = window_end_step_indices(
        signal_array.shape[1] / sampling_rate_hz, window_length_s, step_s, signal_start_time_s
    )
    # Step 2: end times from integer k, end samples by rounding half up.
    window_end_times_s = step_indices * step_s
    window_end_sample_indices = np.floor((window_end_times_s - signal_start_time_s) * sampling_rate_hz + 0.5).astype(np.int64)
    # Step 3: stack the windows [end - n, end).
    windows_uv = np.stack(
        [signal_array[:, end - window_samples:end] for end in window_end_sample_indices]
    ) if len(step_indices) else np.empty((0, signal_array.shape[0], window_samples))
    return SlidingWindows(windows_uv, window_end_times_s, window_end_sample_indices)
