"""Mains notch filter (Flow 7.3 stage 2, Flow 7.5 stage 3; REQ-M2-02).

Reuses the validation and zero-phase / causal runners from bandpass_filter.py.
"""

from scipy import signal

from source_code.common.bandpass_filter import apply_sos_causal, apply_sos_zero_phase

# Assumptions: A36 (IIR notch), A37 (live steady-state start), A38 (notch freq / Q).


def design_notch_sos(notch_freq_hz, notch_quality_factor, sampling_rate_hz):
    """Design a second-order IIR notch as one SOS section.

    Inputs: notch_freq_hz: Hz; notch_quality_factor: Q (> 0); sampling_rate_hz: Hz.
    Output: sos (1, 6). Assumptions: A36, A38.
    """
    # Step 1: ASSUMPTION A38 → Documentation/ASSUMPTIONS.md#a38 : 0 < freq < Nyquist and Q > 0.
    nyquist_hz = sampling_rate_hz / 2
    if not 0 < notch_freq_hz < nyquist_hz:
        raise ValueError(
            f"notch_freq_hz {notch_freq_hz} must be in (0, Nyquist {nyquist_hz} Hz) "
            f"(sampling_rate_hz = {sampling_rate_hz})"
        )
    if notch_quality_factor <= 0:
        raise ValueError(f"notch_quality_factor must be > 0, got {notch_quality_factor}")
    # Step 2: design and convert to SOS.
    numerator, denominator = signal.iirnotch(notch_freq_hz, notch_quality_factor, fs=sampling_rate_hz)
    return signal.tf2sos(numerator, denominator)


def notch_filter_zero_phase(signal_uv, sampling_rate_hz, notch_freq_hz, notch_quality_factor):
    """Zero-phase notch (offline). Inputs: signal_uv (C, N) uV; rate Hz; notch Hz; Q.
    Output: (C, N) uV. Flow 7.3 stage 2. Assumptions: A36, A38."""
    # Step 1: design and run.
    # → design_notch_sos: this file
    # → apply_sos_zero_phase: source_code/common/bandpass_filter.py
    return apply_sos_zero_phase(design_notch_sos(notch_freq_hz, notch_quality_factor, sampling_rate_hz), signal_uv)


def notch_filter_causal(signal_chunk_uv, sampling_rate_hz, notch_freq_hz, notch_quality_factor,
                        section_states=None):
    """Causal notch of one chunk (live). Output: (chunk uV, section_states (1, C, 2)).
    Flow 7.5 stage 3. Assumptions: A36, A37, A38."""
    # Step 1: design and run.
    # → design_notch_sos: this file
    # → apply_sos_causal: source_code/common/bandpass_filter.py
    sos = design_notch_sos(notch_freq_hz, notch_quality_factor, sampling_rate_hz)
    return apply_sos_causal(sos, signal_chunk_uv, section_states)
