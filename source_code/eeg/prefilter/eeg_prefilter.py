"""EEG pre-filter chain: rate conversion, notch, band-pass, CAR, windows, artefact flags (Flow 7.3, stages 2-7)."""

from fractions import Fraction
from typing import NamedTuple

import numpy as np
from scipy.signal import resample_poly

from source_code.common.bandpass_filter import bandpass_filter_causal, bandpass_filter_zero_phase
from source_code.common.notch_filter import notch_filter_causal, notch_filter_zero_phase
from source_code.common.sliding_windows import cut_sliding_windows
from source_code.eeg.prefilter.artefact_flags import EegArtefactFlags, flag_eeg_artefact_windows
from source_code.eeg.prefilter.common_average_reference import apply_common_average_reference

# Window purpose -> (window length key, step key) in the session config.
EEG_WINDOW_KEYS = {
    "decoder": ("eeg_window_length_s", "activity_step_s"),
    "erd": ("fatigue_window_length_s", "fatigue_step_s"),
}


class CleanEegWindows(NamedTuple):
    """Output of prefilter_eeg_windows.

    windows_uv: unflagged windows in µV after CAR, (n_kept, n_channels, n_window_samples).
    window_end_times_s: end time in s of each kept window, (n_kept,).
    window_end_sample_indices: end sample index of each kept window at the target rate, (n_kept,).
    artefact_flags: EegArtefactFlags over ALL windows before dropping (for reporting).
    """

    windows_uv: np.ndarray
    window_end_times_s: np.ndarray
    window_end_sample_indices: np.ndarray
    artefact_flags: EegArtefactFlags


def filter_eeg_recording(eeg_uv, sampling_rate_hz, session_config):
    """Offline EEG chain: convert to the target rate, zero-phase notch and band-pass, then CAR.

    Inputs: eeg_uv (n_channels, n_samples) µV, finite; sampling_rate_hz Hz; session_config dict.
    Output: (bandpassed_uv, referenced_uv), both (n_channels, n_samples') µV at eeg_sampling_rate_hz.
    Raises: ValueError for non-2-D input, wrong channel count or non-finite samples.
    Flow 7.3, stages 2-4. Assumptions: A36, A38, A42.
    """
    # Step 1: validate shape, channel count and finiteness.
    eeg_array = np.asarray(eeg_uv, dtype=np.float64)
    if eeg_array.ndim != 2 or eeg_array.shape[0] != len(session_config["eeg_channel_names"]):
        raise ValueError(
            f"eeg_uv must be (n_channels={len(session_config['eeg_channel_names'])}, n_samples), got {eeg_array.shape}"
        )
    if not np.isfinite(eeg_array).all():
        raise ValueError("eeg_uv holds NaN or inf")

    # Step 2: convert to the target rate; the only place EEG is resampled.
    # ASSUMPTION A42 → Documentation/ASSUMPTIONS.md#a42
    target_rate_hz = session_config["eeg_sampling_rate_hz"]
    if sampling_rate_hz != target_rate_hz:
        rate_ratio = Fraction(target_rate_hz) / Fraction(sampling_rate_hz)  # loaders return float rates
        # padtype "line": the default pads with 0 and turns a large DC offset into a jump at both ends.
        eeg_array = resample_poly(
            eeg_array, rate_ratio.numerator, rate_ratio.denominator, axis=-1, padtype="line"
        )

    # Step 3: Flow 7.3, stage 2-3: zero-phase notch, then zero-phase band-pass.
    # → notch_filter_zero_phase: source_code/common/notch_filter.py
    # → bandpass_filter_zero_phase: source_code/common/bandpass_filter.py
    notched_uv = notch_filter_zero_phase(
        eeg_array, target_rate_hz, session_config["notch_freq_hz"], session_config["notch_quality_factor"]
    )
    bandpassed_uv = bandpass_filter_zero_phase(
        notched_uv, target_rate_hz, session_config["eeg_bandpass_freq_hz"], session_config["filter_order"]
    )

    # Step 4: Flow 7.3, stage 4: common average reference.
    # → apply_common_average_reference: source_code/eeg/prefilter/common_average_reference.py
    return bandpassed_uv, apply_common_average_reference(bandpassed_uv)


def filter_eeg_chunk(eeg_chunk_uv, sampling_rate_hz, session_config, chain_state=None):
    """Live EEG chain on one chunk: causal notch, causal band-pass, CAR.

    Inputs: eeg_chunk_uv (n_channels, n_chunk_samples) µV; sampling_rate_hz Hz (must equal
    eeg_sampling_rate_hz); session_config dict; chain_state from the previous call or None.
    Output: (referenced_chunk_uv µV, chain_state dict with notch_states and bandpass_states).
    Raises: ValueError for a wrong rate, channel count or non-finite samples.
    Flow 7.5, stage 3. Assumptions: A36, A37, A38.
    """
    # Step 1: live path is native 500 Hz, no conversion.
    if sampling_rate_hz != session_config["eeg_sampling_rate_hz"]:
        raise ValueError(
            f"live EEG must arrive at {session_config['eeg_sampling_rate_hz']} Hz, got {sampling_rate_hz} Hz"
        )
    chunk_array = np.asarray(eeg_chunk_uv, dtype=np.float64)
    if chunk_array.ndim != 2 or chunk_array.shape[0] != len(session_config["eeg_channel_names"]):
        raise ValueError(f"eeg_chunk_uv must be (n_channels, n_samples) with 16 channels, got {chunk_array.shape}")
    if not np.isfinite(chunk_array).all():
        raise ValueError("eeg_chunk_uv holds NaN or inf")

    # Step 2: causal notch then causal band-pass, carrying filter states between chunks.
    # → notch_filter_causal: source_code/common/notch_filter.py
    # → bandpass_filter_causal: source_code/common/bandpass_filter.py
    chain_state = chain_state or {"notch_states": None, "bandpass_states": None}
    notched_uv, notch_states = notch_filter_causal(
        chunk_array, sampling_rate_hz, session_config["notch_freq_hz"], session_config["notch_quality_factor"],
        chain_state["notch_states"],
    )
    bandpassed_uv, bandpass_states = bandpass_filter_causal(
        notched_uv, sampling_rate_hz, session_config["eeg_bandpass_freq_hz"], session_config["filter_order"],
        chain_state["bandpass_states"],
    )

    # Step 3: CAR, then hand back the states for the next chunk.
    # → apply_common_average_reference: source_code/eeg/prefilter/common_average_reference.py
    return apply_common_average_reference(bandpassed_uv), {
        "notch_states": notch_states,
        "bandpass_states": bandpass_states,
    }


def prefilter_eeg_windows(eeg_uv, sampling_rate_hz, session_config, window_purpose="decoder", signal_start_time_s=0.0):
    """Offline EEG chain to clean windows: filter, cut, flag, drop flagged windows.

    Inputs: eeg_uv (n_channels, n_samples) µV; sampling_rate_hz Hz; session_config dict;
    window_purpose "decoder" or "erd"; signal_start_time_s s.
    Output: CleanEegWindows (kept windows µV, end times s, end sample indices, flags for all windows).
    Raises: ValueError for an unknown purpose or bad input.
    Flow 7.3, stages 2-7. Assumptions: A22, A34-A36, A38-A42.
    """
    # Step 1: look up window length and step for this purpose.
    if window_purpose not in EEG_WINDOW_KEYS:
        raise ValueError(f"window_purpose must be one of {sorted(EEG_WINDOW_KEYS)}, got {window_purpose!r}")
    window_length_key, step_key = EEG_WINDOW_KEYS[window_purpose]
    window_length_s, step_s = session_config[window_length_key], session_config[step_key]

    # Step 2: filter the whole recording (stages 2-4).
    # → filter_eeg_recording: this file
    bandpassed_uv, referenced_uv = filter_eeg_recording(eeg_uv, sampling_rate_hz, session_config)

    # Step 3: Flow 7.3, stage 6: cut both arrays on the same grid.
    # → cut_sliding_windows: source_code/common/sliding_windows.py
    target_rate_hz = session_config["eeg_sampling_rate_hz"]
    bandpassed_windows = cut_sliding_windows(bandpassed_uv, target_rate_hz, window_length_s, step_s, signal_start_time_s)
    referenced_windows = cut_sliding_windows(referenced_uv, target_rate_hz, window_length_s, step_s, signal_start_time_s)

    # Step 4: Flow 7.3, stage 5: flat rule on band-passed (before CAR), amplitude rule on referenced (A39).
    # → flag_eeg_artefact_windows: source_code/eeg/prefilter/artefact_flags.py
    artefact_flags = flag_eeg_artefact_windows(
        bandpassed_windows.windows_uv, referenced_windows.windows_uv, session_config
    )

    # Step 5: Flow 7.3, stage 7: drop flagged windows.
    keep = ~artefact_flags.window_is_flagged
    return CleanEegWindows(
        referenced_windows.windows_uv[keep],
        referenced_windows.window_end_times_s[keep],
        referenced_windows.window_end_sample_indices[keep],
        artefact_flags,
    )
