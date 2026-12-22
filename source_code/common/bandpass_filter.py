"""Band-pass filter plus the shared SOS helpers (Flow 7.3 stage 3, Flow 7.5 stage 3; REQ-M2-03).

Holds the zero-phase (offline) and causal (live) SOS runners once; notch_filter.py reuses them.
Arrays are float64 uV, shape (n_channels, n_samples), filtered along the last axis.
"""

import numpy as np
from scipy import signal

# Assumptions: A36 (Butterworth SOS), A37 (live filter starts from steady state).


def validate_signal_2d(signal_uv):
    """Return signal_uv as a float64 array; raise ValueError unless it is 2-D and finite.

    Inputs: signal_uv: array-like (n_channels, n_samples), uV.
    Output: float64 ndarray, same shape.
    """
    # Step 1: convert and check shape.
    signal_array = np.asarray(signal_uv, dtype=np.float64)
    if signal_array.ndim != 2:
        raise ValueError(f"signal must be 2-D (n_channels, n_samples), got {signal_array.ndim}-D")
    # Step 2: reject NaN / inf.
    if not np.all(np.isfinite(signal_array)):
        raise ValueError("signal contains non-finite samples (NaN or inf)")
    return signal_array


def apply_sos_zero_phase(sos, signal_uv):
    """Zero-phase (forward-backward) SOS filtering for offline use.

    Inputs: sos: (n_sections, 6); signal_uv: (n_channels, n_samples), uV.
    Output: filtered array, same shape, uV. Assumptions: A36.
    """
    # Step 1: validate, then filter forward and backward.
    return signal.sosfiltfilt(sos, validate_signal_2d(signal_uv), axis=-1)


def apply_sos_causal(sos, signal_chunk_uv, section_states=None):
    """Causal SOS filtering of one chunk, carrying state between chunks for live use.

    Inputs: sos: (n_sections, 6); signal_chunk_uv: (n_channels, n_samples), uV;
        section_states: (n_sections, n_channels, 2) from the previous call, or None.
    Output: (filtered chunk, new section_states). Assumptions: A37.
    """
    # Step 1: validate the chunk.
    chunk = validate_signal_2d(signal_chunk_uv)
    # Step 2: ASSUMPTION A37 → Documentation/ASSUMPTIONS.md#a37 : first call starts at steady state.
    if section_states is None:
        section_states = signal.sosfilt_zi(sos)[:, None, :] * chunk[:, 0][None, :, None]
    # Step 3: filter and return the carried state.
    return signal.sosfilt(sos, chunk, axis=-1, zi=section_states)


def design_bandpass_sos(band_freq_hz, filter_order, sampling_rate_hz):
    """Design a Butterworth band-pass as second-order sections.

    Inputs: band_freq_hz: (low, high) in Hz; filter_order: int (4 -> 4 sections);
        sampling_rate_hz: Hz.
    Output: sos (n_sections, 6). Assumptions: A36.
    """
    # Step 1: ASSUMPTION A36 → Documentation/ASSUMPTIONS.md#a36 : edges must satisfy 0 < low < high < Nyquist.
    low_freq_hz, high_freq_hz = band_freq_hz
    nyquist_hz = sampling_rate_hz / 2
    if high_freq_hz >= nyquist_hz:
        raise ValueError(
            f"upper band edge {high_freq_hz} Hz must be below Nyquist {nyquist_hz} Hz "
            f"(sampling_rate_hz = {sampling_rate_hz})"
        )
    if not 0 < low_freq_hz < high_freq_hz:
        raise ValueError(f"band edges must satisfy 0 < low < high, got {low_freq_hz}, {high_freq_hz}")
    # Step 2: design.
    return signal.butter(
        N=filter_order, Wn=[low_freq_hz, high_freq_hz], btype="bandpass",
        fs=sampling_rate_hz, output="sos",
    )


def bandpass_filter_zero_phase(signal_uv, sampling_rate_hz, band_freq_hz, filter_order):
    """Zero-phase band-pass (offline). Inputs: signal_uv (C, N) uV; rate Hz; band Hz; order.
    Output: (C, N) uV. Flow 7.3 stage 3. Assumptions: A36."""
    # Step 1: design and run.
    return apply_sos_zero_phase(design_bandpass_sos(band_freq_hz, filter_order, sampling_rate_hz), signal_uv)


def bandpass_filter_causal(signal_chunk_uv, sampling_rate_hz, band_freq_hz, filter_order,
                           section_states=None):
    """Causal band-pass of one chunk (live). Output: (chunk uV, section_states).
    Flow 7.5 stage 3. Assumptions: A36, A37."""
    # Step 1: design and run.
    sos = design_bandpass_sos(band_freq_hz, filter_order, sampling_rate_hz)
    return apply_sos_causal(sos, signal_chunk_uv, section_states)


def causal_group_delay_s(sos, freq_hz, sampling_rate_hz):
    """Group delay of a causal SOS filter at one frequency (works for notch and band-pass).

    Inputs: sos (n_sections, 6); freq_hz: Hz; sampling_rate_hz: Hz.
    Output: delay in s (float): sum of section delays in samples / sampling_rate_hz.
    """
    # Step 1: delays of the cascaded sections add.
    delay_samples = 0.0
    for section in sos:
        _, section_delay_samples = signal.group_delay(
            (section[:3], section[3:]), w=[freq_hz], fs=sampling_rate_hz
        )
        delay_samples += float(section_delay_samples[0])
    # Step 2: samples → seconds.
    return delay_samples / sampling_rate_hz
