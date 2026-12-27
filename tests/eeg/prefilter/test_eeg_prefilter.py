"""Unit tests for source_code/eeg/prefilter/eeg_prefilter.py (REQ-M2-03, REQ-M2-05, REQ-M2-07; Flow 7.3, stages 2-7)."""

import numpy as np
import pytest

from source_code.common.bandpass_filter import bandpass_filter_zero_phase
from source_code.common.config_loader import load_session_config
from source_code.common.notch_filter import notch_filter_zero_phase
from source_code.common.sliding_windows import cut_sliding_windows
from source_code.eeg.prefilter.artefact_flags import flag_eeg_artefact_windows
from source_code.eeg.prefilter.common_average_reference import apply_common_average_reference
from source_code.eeg.prefilter.eeg_prefilter import (
    filter_eeg_chunk,
    filter_eeg_recording,
    prefilter_eeg_windows,
)

SAMPLING_RATE_HZ = 500
SAMPLE_COUNT = 5000
SESSION_CONFIG = load_session_config()
CHANNEL_NAMES = SESSION_CONFIG["eeg_channel_names"]
FC3_ROW = CHANNEL_NAMES.index("FC3")
CP4_ROW = CHANNEL_NAMES.index("CP4")


def make_base_eeg_uv(sample_count=SAMPLE_COUNT):
    """5 µV noise + 8 µV at 10 Hz + 20 µV at 50 Hz + 300 µV DC, 16 channels at 500 Hz."""
    time_s = np.arange(sample_count) / SAMPLING_RATE_HZ
    noise_uv = np.random.default_rng(0).normal(0.0, 5.0, (len(CHANNEL_NAMES), sample_count))
    return noise_uv + 8 * np.sin(2 * np.pi * 10 * time_s) + 20 * np.sin(2 * np.pi * 50 * time_s) + 300.0


def test_eeg_chain_equals_parts_called_by_hand():
    eeg_uv = make_base_eeg_uv()
    result = prefilter_eeg_windows(eeg_uv, SAMPLING_RATE_HZ, SESSION_CONFIG, filter_mode="zero_phase")
    notched_uv = notch_filter_zero_phase(
        eeg_uv, SAMPLING_RATE_HZ, SESSION_CONFIG["notch_freq_hz"], SESSION_CONFIG["notch_quality_factor"]
    )
    bandpassed_uv = bandpass_filter_zero_phase(
        notched_uv, SAMPLING_RATE_HZ, SESSION_CONFIG["eeg_bandpass_freq_hz"], SESSION_CONFIG["filter_order"]
    )
    referenced_uv = apply_common_average_reference(bandpassed_uv)
    args = (SAMPLING_RATE_HZ, SESSION_CONFIG["eeg_window_length_s"], SESSION_CONFIG["activity_step_s"])
    bandpassed_windows = cut_sliding_windows(bandpassed_uv, *args)
    referenced_windows = cut_sliding_windows(referenced_uv, *args)
    flags = flag_eeg_artefact_windows(bandpassed_windows.windows_uv, referenced_windows.windows_uv, SESSION_CONFIG)
    keep = ~flags.window_is_flagged
    np.testing.assert_array_equal(result.windows_uv, referenced_windows.windows_uv[keep])
    np.testing.assert_array_equal(result.window_end_times_s, referenced_windows.window_end_times_s[keep])
    np.testing.assert_array_equal(result.window_end_sample_indices, referenced_windows.window_end_sample_indices[keep])
    np.testing.assert_array_equal(result.artefact_flags.window_is_flagged, flags.window_is_flagged)
    np.testing.assert_array_equal(result.artefact_flags.flat_channel_mask, flags.flat_channel_mask)
    np.testing.assert_array_equal(result.artefact_flags.amplitude_channel_mask, flags.amplitude_channel_mask)


def test_eeg_flags_read_filtered_signal():
    eeg_uv = make_base_eeg_uv() + 500.0
    eeg_uv[FC3_ROW] += 150 * np.sin(2 * np.pi * 50 * np.arange(SAMPLE_COUNT) / SAMPLING_RATE_HZ)
    result = prefilter_eeg_windows(eeg_uv, SAMPLING_RATE_HZ, SESSION_CONFIG, filter_mode="zero_phase")
    assert result.artefact_flags.window_is_flagged.sum() == 0


def test_eeg_chain_drops_flagged_windows():
    eeg_uv = make_base_eeg_uv()
    burst_samples = slice(int(5.0 * SAMPLING_RATE_HZ), int(5.2 * SAMPLING_RATE_HZ))
    burst_time_s = np.arange(burst_samples.stop - burst_samples.start) / SAMPLING_RATE_HZ
    eeg_uv[FC3_ROW, burst_samples] += 200 * np.sin(2 * np.pi * 20 * burst_time_s)
    result = prefilter_eeg_windows(eeg_uv, SAMPLING_RATE_HZ, SESSION_CONFIG, filter_mode="zero_phase")
    flags = result.artefact_flags.window_is_flagged
    window_length_s = SESSION_CONFIG["eeg_window_length_s"]
    all_end_times_s = np.arange(len(flags)) * SESSION_CONFIG["activity_step_s"] + window_length_s
    spans_burst = (all_end_times_s - window_length_s < 5.1) & (5.1 <= all_end_times_s)
    assert len(flags) == 77
    assert spans_burst.any() and flags[spans_burst].all()
    assert len(result.windows_uv) == 77 - flags.sum()
    kept_spans_burst = (result.window_end_times_s - window_length_s < 5.1) & (5.1 <= result.window_end_times_s)
    assert not kept_spans_burst.any()


def test_eeg_chain_flags_flat_channel_before_car():
    eeg_uv = make_base_eeg_uv()
    eeg_uv[CP4_ROW] = 0.0
    result = prefilter_eeg_windows(eeg_uv, SAMPLING_RATE_HZ, SESSION_CONFIG, filter_mode="zero_phase")
    assert result.artefact_flags.flat_channel_mask[:, CP4_ROW].all()
    assert result.artefact_flags.window_is_flagged.all()
    assert len(result.artefact_flags.window_is_flagged) == 77
    assert len(result.windows_uv) == 0


def test_eeg_chunk_chain_equals_one_pass():
    eeg_uv = make_base_eeg_uv()
    one_pass_uv, _, _ = filter_eeg_chunk(eeg_uv, SAMPLING_RATE_HZ, SESSION_CONFIG)
    chunk_sizes = [1, 7, 62, 63, 500]
    chunk_edges = np.cumsum([0] + chunk_sizes + [SAMPLE_COUNT - sum(chunk_sizes)])
    chain_state = None
    pieces_uv = []
    for start, stop in zip(chunk_edges[:-1], chunk_edges[1:]):
        piece_uv, chain_state, _ = filter_eeg_chunk(eeg_uv[:, start:stop], SAMPLING_RATE_HZ, SESSION_CONFIG, chain_state)
        pieces_uv.append(piece_uv)
    np.testing.assert_allclose(np.concatenate(pieces_uv, axis=1), one_pass_uv, atol=1e-9)


def test_eeg_chain_rejects_bad_input():
    with pytest.raises(ValueError):
        filter_eeg_recording(make_base_eeg_uv()[:15], SAMPLING_RATE_HZ, SESSION_CONFIG, filter_mode="zero_phase")
    eeg_uv = make_base_eeg_uv()
    eeg_uv[3, 100] = np.nan
    with pytest.raises(ValueError):
        filter_eeg_recording(eeg_uv, SAMPLING_RATE_HZ, SESSION_CONFIG, filter_mode="zero_phase")
    with pytest.raises(ValueError):
        filter_eeg_chunk(make_base_eeg_uv(250), 250, SESSION_CONFIG)


def test_eeg_250hz_input_is_converted_to_500hz():
    def one_channel_sine_uv(rate_hz):
        eeg_uv = np.zeros((len(CHANNEL_NAMES), 10 * rate_hz))
        eeg_uv[FC3_ROW] = 50 * np.sin(2 * np.pi * 10 * np.arange(10 * rate_hz) / rate_hz)
        return eeg_uv

    _, referenced_250_uv = filter_eeg_recording(one_channel_sine_uv(250), 250, SESSION_CONFIG, filter_mode="zero_phase")
    _, referenced_500_uv = filter_eeg_recording(one_channel_sine_uv(500), 500, SESSION_CONFIG, filter_mode="zero_phase")
    assert referenced_250_uv.shape[1] == referenced_500_uv.shape[1] == 5000
    inner = slice(1 * SAMPLING_RATE_HZ, 9 * SAMPLING_RATE_HZ)
    assert np.abs(referenced_250_uv[:, inner] - referenced_500_uv[:, inner]).max() < 0.01 * 50
    # Like Biomed_SPC: float rate and a different large offset per channel (CAR cannot cancel it, so any jump at the ends
    # shows up as flagged windows). Noise keeps the channels from being flat.
    offset_uv = np.linspace(0.0, 17000.0, len(CHANNEL_NAMES))[:, None]
    noise_uv = np.random.default_rng(0).normal(0.0, 5.0, (len(CHANNEL_NAMES), 2500))
    result = prefilter_eeg_windows(one_channel_sine_uv(250) + noise_uv + offset_uv, 250.0, SESSION_CONFIG, filter_mode="zero_phase")
    assert not result.artefact_flags.window_is_flagged.any()
    assert result.windows_uv.shape == (77, 16, 250)


def test_erd_purpose_uses_fatigue_windows():
    eeg_uv = make_base_eeg_uv(10 * SAMPLING_RATE_HZ)
    result = prefilter_eeg_windows(eeg_uv, SAMPLING_RATE_HZ, SESSION_CONFIG, window_purpose="erd", filter_mode="zero_phase")
    assert len(result.artefact_flags.window_is_flagged) == 19
    assert result.windows_uv.shape[1:] == (16, 500)
    with pytest.raises(ValueError):
        prefilter_eeg_windows(eeg_uv, SAMPLING_RATE_HZ, SESSION_CONFIG, window_purpose="other", filter_mode="zero_phase")


def test_causal_recording_equals_chunk_chain_and_returns_band_passed():
    """REQ-M4-01: the default (causal) recording chain is the live chain; the third value is before the reference."""
    eeg_uv = make_base_eeg_uv()
    bandpassed_uv, referenced_uv = filter_eeg_recording(eeg_uv, SAMPLING_RATE_HZ, SESSION_CONFIG)
    chunk_referenced_uv, _, chunk_bandpassed_uv = filter_eeg_chunk(eeg_uv, SAMPLING_RATE_HZ, SESSION_CONFIG)
    np.testing.assert_array_equal(referenced_uv, chunk_referenced_uv)
    np.testing.assert_array_equal(bandpassed_uv, chunk_bandpassed_uv)
    np.testing.assert_array_equal(referenced_uv, apply_common_average_reference(bandpassed_uv))


def test_causal_windows_skip_the_settling_time_and_unknown_mode_raises():
    """REQ-M4-02: causal windows start at 1.5 s or later (A50); zero-phase keeps all; other modes raise."""
    eeg_uv = make_base_eeg_uv()
    causal = prefilter_eeg_windows(eeg_uv, SAMPLING_RATE_HZ, SESSION_CONFIG)
    assert causal.window_end_times_s[0] == pytest.approx(2.0)
    assert len(causal.artefact_flags.window_is_flagged) == 65
    zero_phase = prefilter_eeg_windows(eeg_uv, SAMPLING_RATE_HZ, SESSION_CONFIG, filter_mode="zero_phase")
    assert len(zero_phase.artefact_flags.window_is_flagged) == 77
    with pytest.raises(ValueError):
        filter_eeg_recording(eeg_uv, SAMPLING_RATE_HZ, SESSION_CONFIG, filter_mode="acausal")
    with pytest.raises(ValueError):
        prefilter_eeg_windows(eeg_uv, SAMPLING_RATE_HZ, SESSION_CONFIG, filter_mode="acausal")
