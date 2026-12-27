"""Filter bank and feature path tests (REQ-M4-01, REQ-M4-02, REQ-M4-03)."""

import numpy as np
import pytest
from scipy.signal import sosfreqz

from source_code.common.bandpass_filter import causal_group_delay_s, design_bandpass_sos
from source_code.common.config_loader import load_session_config
from source_code.common.notch_filter import design_notch_sos
from source_code.eeg.fbcsp.filter_bank import apply_filter_bank, cut_filter_bank_windows
from source_code.eeg.fbcsp.log_variance_features import compute_log_variance_features
from source_code.eeg.prefilter.eeg_prefilter import filter_eeg_chunk

SESSION_CONFIG = load_session_config()
RATE_HZ = SESSION_CONFIG["eeg_sampling_rate_hz"]
SAMPLE_COUNT = 10 * RATE_HZ
CHANGE_SAMPLE = 3000


def make_eeg_uv():
    """10 s of 16-channel noise, 8 µV SD."""
    return np.random.default_rng(0).normal(0.0, 8.0, (16, SAMPLE_COUNT))


def replay(eeg_uv):
    """Live path: uneven pieces through pre-filter and bank with carried states -> (9, 16, n_samples)."""
    edges = np.cumsum([0, 1, 7, 62, 63, 500, 1234])
    chain_state, bank_states, pieces = None, None, []
    for start, stop in zip(edges, [*edges[1:], eeg_uv.shape[1]]):
        referenced_uv, chain_state, _ = filter_eeg_chunk(eeg_uv[:, start:stop], RATE_HZ, SESSION_CONFIG, chain_state)
        band_uv, bank_states = apply_filter_bank(referenced_uv, SESSION_CONFIG, bank_states)
        pieces.append(band_uv)
    return np.concatenate(pieces, axis=-1)


def test_live_replay_features_equal_training_features():
    """REQ-M4-01: features from one pass and from a replay in uneven pieces differ by at most 1e-9."""
    eeg_uv = make_eeg_uv()
    offline = cut_filter_bank_windows(eeg_uv, RATE_HZ, SESSION_CONFIG)
    band_uv = replay(eeg_uv)
    live_windows = np.stack([band_uv[:, :, end - 250:end] for end in offline.window_end_sample_indices])
    weights = np.random.default_rng(1).normal(size=(9, 4, 16))
    difference = np.abs(compute_log_variance_features(live_windows, weights)
                        - compute_log_variance_features(offline.band_windows_uv, weights)).max()
    assert difference <= 1e-9
    assert offline.band_windows_uv.shape[1:] == (9, 16, 250)


def test_first_settling_time_is_left_out():
    """REQ-M4-01: no window starts before 1.5 s (A50), and the flags count only the windows after it."""
    result = cut_filter_bank_windows(make_eeg_uv(), RATE_HZ, SESSION_CONFIG)
    assert result.window_end_times_s[0] == pytest.approx(2.0)
    assert len(result.artefact_flags.window_is_flagged) == 65


def test_future_samples_change_nothing_earlier():
    """REQ-M4-02: changing samples after time t leaves bank output and windows before t exactly equal."""
    eeg_uv = make_eeg_uv()
    changed_uv = eeg_uv.copy()
    changed_uv[:, CHANGE_SAMPLE:] = np.random.default_rng(5).normal(0.0, 20.0, changed_uv[:, CHANGE_SAMPLE:].shape)
    np.testing.assert_array_equal(replay(eeg_uv)[..., :CHANGE_SAMPLE], replay(changed_uv)[..., :CHANGE_SAMPLE])
    first, second = (cut_filter_bank_windows(signal, RATE_HZ, SESSION_CONFIG) for signal in (eeg_uv, changed_uv))
    count = (first.window_end_sample_indices <= CHANGE_SAMPLE).sum()
    assert count > 0
    np.testing.assert_array_equal(first.window_end_sample_indices[:count], second.window_end_sample_indices[:count])
    np.testing.assert_array_equal(first.band_windows_uv[:count], second.band_windows_uv[:count])


@pytest.mark.parametrize("filter_order, limit_s", [(4, 0.300), (2, 0.200)])
def test_group_delay_at_each_band_centre(filter_order, limit_s):
    """REQ-M4-03: notch + 4-40 Hz + band filter delay at every band centre is within the limit."""
    soses = [design_notch_sos(SESSION_CONFIG["notch_freq_hz"], SESSION_CONFIG["notch_quality_factor"], RATE_HZ),
             design_bandpass_sos(SESSION_CONFIG["eeg_bandpass_freq_hz"], SESSION_CONFIG["filter_order"], RATE_HZ)]
    for low_freq_hz, high_freq_hz in SESSION_CONFIG["fbcsp_bands_freq_hz"]:
        centre_hz = (low_freq_hz + high_freq_hz) / 2
        band_sos = design_bandpass_sos((low_freq_hz, high_freq_hz), filter_order, RATE_HZ)
        assert np.abs(sosfreqz(band_sos, worN=[centre_hz], fs=RATE_HZ)[1])[0] > 0.9
        delay_s = sum(causal_group_delay_s(sos, centre_hz, RATE_HZ) for sos in [*soses, band_sos])
        assert delay_s <= limit_s, f"{low_freq_hz}-{high_freq_hz} Hz: {1000 * delay_s:.0f} ms"
