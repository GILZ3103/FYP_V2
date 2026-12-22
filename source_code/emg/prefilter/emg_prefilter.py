"""EMG pre-filter: rate check, notch, band-pass, windows (Flow 7.5, stages 3-4; REQ-M2-03, -04, -08)."""

from source_code.common.bandpass_filter import bandpass_filter_causal, bandpass_filter_zero_phase
from source_code.common.config_loader import require_min_emg_sampling_rate
from source_code.common.notch_filter import notch_filter_causal, notch_filter_zero_phase
from source_code.common.sliding_windows import SlidingWindows, cut_sliding_windows

# Window purpose -> (window length key, step key) in the session config.
EMG_WINDOW_KEYS = {
    "decoder": ("emg_window_length_s", "activity_step_s"),
    "fatigue": ("fatigue_window_length_s", "fatigue_step_s"),
}


def filter_emg_recording(emg_uv, sampling_rate_hz, session_config):
    """Zero-phase notch then band-pass over a whole recording (offline).

    Inputs: emg_uv (M, N) µV, M = 1 or 2 muscles; sampling_rate_hz in Hz (native, no resampling);
        session_config dict.
    Output: filtered array (M, N) µV. Raises ConfigValidationError if the rate is below the minimum.
    Assumptions: A07, A29, A36, A41 (no EMG artefact rule).
    """
    # Step 1: Flow 7.5, stage 3: ASSUMPTION A07 → Documentation/ASSUMPTIONS.md#a07 : rate must be >= minimum.
    # → require_min_emg_sampling_rate: source_code/common/config_loader.py
    require_min_emg_sampling_rate(sampling_rate_hz, session_config["emg_min_sampling_rate_hz"])
    # Step 2: zero-phase notch (the notch and band-pass commute).
    # → notch_filter_zero_phase: source_code/common/notch_filter.py
    notched_uv = notch_filter_zero_phase(
        emg_uv, sampling_rate_hz, session_config["notch_freq_hz"], session_config["notch_quality_factor"]
    )
    # Step 3: zero-phase band-pass.
    # → bandpass_filter_zero_phase: source_code/common/bandpass_filter.py
    return bandpass_filter_zero_phase(
        notched_uv, sampling_rate_hz, session_config["emg_bandpass_freq_hz"], session_config["filter_order"]
    )


def filter_emg_chunk(emg_chunk_uv, sampling_rate_hz, session_config, chain_state=None):
    """Causal notch then band-pass over one live chunk, carrying filter state.

    Inputs: emg_chunk_uv (M, n) µV; sampling_rate_hz in Hz; session_config dict;
        chain_state: dict {"notch_states", "bandpass_states"} from the previous call, or None.
    Output: (filtered chunk (M, n) µV, new chain_state dict).
    Assumptions: A07, A29, A37, A41.
    """
    # Step 1: Flow 7.5, stage 3: same rate check as the offline path.
    # → require_min_emg_sampling_rate: source_code/common/config_loader.py
    require_min_emg_sampling_rate(sampling_rate_hz, session_config["emg_min_sampling_rate_hz"])
    chain_state = chain_state or {"notch_states": None, "bandpass_states": None}
    # Step 2: causal notch.
    # → notch_filter_causal: source_code/common/notch_filter.py
    notched_uv, notch_states = notch_filter_causal(
        emg_chunk_uv, sampling_rate_hz, session_config["notch_freq_hz"],
        session_config["notch_quality_factor"], chain_state["notch_states"],
    )
    # Step 3: causal band-pass.
    # → bandpass_filter_causal: source_code/common/bandpass_filter.py
    filtered_uv, bandpass_states = bandpass_filter_causal(
        notched_uv, sampling_rate_hz, session_config["emg_bandpass_freq_hz"],
        session_config["filter_order"], chain_state["bandpass_states"],
    )
    return filtered_uv, {"notch_states": notch_states, "bandpass_states": bandpass_states}


def prefilter_emg_windows(emg_uv, sampling_rate_hz, session_config, window_purpose="decoder",
                          signal_start_time_s=0.0) -> SlidingWindows:
    """Filter an EMG recording and cut it into sliding windows.

    Inputs: emg_uv (M, N) µV; sampling_rate_hz in Hz; session_config dict;
        window_purpose "decoder" or "fatigue"; signal_start_time_s in s.
    Output: SlidingWindows (windows in µV). Raises ValueError for an unknown purpose.
    Assumptions: A22, A34, A35 (windows), A07, A41.
    """
    # Step 1: pick the window length and step for this purpose.
    if window_purpose not in EMG_WINDOW_KEYS:
        raise ValueError(f"window_purpose must be one of {sorted(EMG_WINDOW_KEYS)}, got {window_purpose!r}")
    length_key, step_key = EMG_WINDOW_KEYS[window_purpose]
    # Step 2: Flow 7.5, stage 3: filter.
    # → filter_emg_recording: this file
    filtered_uv = filter_emg_recording(emg_uv, sampling_rate_hz, session_config)
    # Step 3: Flow 7.5, stage 4: cut windows.
    # → cut_sliding_windows: source_code/common/sliding_windows.py
    return cut_sliding_windows(
        filtered_uv, sampling_rate_hz, session_config[length_key], session_config[step_key],
        signal_start_time_s,
    )
