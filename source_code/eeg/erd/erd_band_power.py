"""ERD: mu/beta power drop at C3 against rest (Flows 7.6 and 7.9; REQ-M4-08). Listed under M9a too: built once."""

import math

import numpy as np
from scipy.signal import welch


def compute_erd_band_power(windows_uv, session_config):
    """Power in erd_band_freq_hz at erd_channel_name of each pre-filtered 1 s window.

    No extra band filter, so no extra delay and no state.
    Inputs: windows_uv (n_windows, n_channels, n_window_samples) µV at eeg_sampling_rate_hz, already
    pre-filtered (prefilter_eeg_windows, window_purpose="erd"); session_config.
    Output: (n_windows,) band power in µV².
    Assumptions: A04, A24.
    """
    # ASSUMPTION A24 → Documentation/ASSUMPTIONS.md#a24
    # Step 1: find the site by name.
    channel_row = session_config["eeg_channel_names"].index(session_config["erd_channel_name"])
    # Step 2: segments at least half overlapped and spread so that the last one ends at the window end; with scipy's
    # default overlap the newest 0.23 s of a 1 s window would be ignored.
    window_samples, segment_samples = np.shape(windows_uv)[-1], session_config["welch_segment_length_samples"]
    spare_samples = window_samples - segment_samples
    if spare_samples < 0:
        raise ValueError(f"window of {window_samples} samples is shorter than one Welch segment ({segment_samples})")
    segment_step = max(1, spare_samples // max(1, math.ceil(spare_samples / (segment_samples / 2))))
    # Step 3: Welch density per window, summed over the band times the bin width.
    frequencies_hz, density = welch(np.asarray(windows_uv)[:, channel_row], session_config["eeg_sampling_rate_hz"],
                                    nperseg=segment_samples, noverlap=segment_samples - segment_step, axis=-1)
    low_freq_hz, high_freq_hz = session_config["erd_band_freq_hz"]
    in_band = (frequencies_hz >= low_freq_hz) & (frequencies_hz <= high_freq_hz)
    return density[:, in_band].sum(axis=-1) * (frequencies_hz[1] - frequencies_hz[0])


def compute_erd_ratio(movement_power_uv2, rest_window_powers_uv2):
    """erd_ratio = (P_rest - P_move) / P_rest, P_rest = mean over the rest windows.

    Inputs: movement_power_uv2 (scalar or array) µV²; rest_window_powers_uv2 (n_rest_windows,) µV².
    Output: ratio, same shape as movement_power_uv2; positive = power drop, negative = power rise.
    Raises: ValueError when P_rest is not finite or not above 0.
    Assumptions: A08.
    """
    # Step 1: reference power at rest.
    rest_powers = np.asarray(rest_window_powers_uv2, dtype=np.float64)
    rest_power_uv2 = rest_powers.mean() if rest_powers.size else np.nan
    if not (np.isfinite(rest_power_uv2) and rest_power_uv2 > 0):
        raise ValueError(f"rest power must be a positive number, got {rest_power_uv2}")
    # Step 2: relative drop.
    return (rest_power_uv2 - np.asarray(movement_power_uv2)) / rest_power_uv2
