"""Unit tests for config/session.yaml (REQ-M0-01).

Every MASTERPLAN section 8 config number and every section 2/4/7/9/10/11 constant must be
present with its MASTERPLAN value, and no other key may exist.
"""

import pytest

from source_code.common.config_loader import load_session_config

# MASTERPLAN section 8, every row with "Set by" = config (36 keys).
SECTION_8_CONFIG_VALUES = {
    "eeg_sampling_rate_hz": 500,
    "emg_sampling_rate_hz": 1000,
    "eeg_channel_names": [
        "FC3", "FC1", "FC2", "FC4",
        "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
        "CP3", "CP1", "CPz", "CP2", "CP4",
    ],
    "notch_freq_hz": 50,
    "notch_quality_factor": 30,
    "eeg_bandpass_freq_hz": [4, 40],
    "emg_bandpass_freq_hz": [20, 450],
    "filter_order": 4,
    "eeg_flat_sd_uv": 0.5,
    "eeg_artefact_amplitude_uv": 100,
    "eeg_window_length_s": 0.5,
    "emg_window_length_s": 0.25,
    "activity_step_s": 0.125,
    "fatigue_window_length_s": 1.0,
    "fatigue_step_s": 0.5,
    "fbcsp_bands_freq_hz": [
        [4, 8], [8, 12], [12, 16], [16, 20], [20, 24], [24, 28], [28, 32], [32, 36], [36, 40],
    ],
    "csp_filters_per_end": 2,
    "selected_feature_count": 8,
    "fbcsp_filter_order": 2,
    "fbcsp_random_seed": 20261226,
    "fbcsp_min_trials_per_class": 10,
    "erd_band_freq_hz": [8, 30],
    "knn_neighbour_count": 5,
    "distance_epsilon": 0.01,
    "level_cutoff_low": 0.33,
    "level_cutoff_high": 0.66,
    "alpha_intercept": 0.2,
    "alpha_slope": 0.6,
    "eeg_fallback_accuracy_min": 0.60,
    "vote_window_count": 3,
    "emg_onset_sd_multiplier": 3,
    "emg_onset_min_duration_s": 0.05,
    "erd_onset_drop_fraction": 0.30,
    "impedance_max_kohm": 10,
    "borg_stop_rating": 8,
    "max_latency_ms": 500,
}

# MASTERPLAN sections 2, 4, 7, 9, 10, 11 constants (20 keys).
SECTIONS_9_TO_11_CONSTANT_VALUES = {
    "emg_min_sampling_rate_hz": 1000,
    "erd_channel_name": "C3",
    "count_threshold_rest_sd_multiplier": 3,
    "borg_low_band_ratings": [0, 3],
    "borg_moderate_band_ratings": [4, 6],
    "borg_high_band_ratings": [7, 10],
    "fatigue_label_low": 0.0,
    "fatigue_label_moderate": 0.5,
    "fatigue_label_high": 1.0,
    "alternative_level_cutoffs_low_high": [[0.40, 0.70], [0.25, 0.75]],
    "fatigue_display_vote_count": 3,
    "welch_segment_length_samples": 256,
    "eeg_window_length_candidates_s": [0.25, 0.5],
    "baseline_rest_duration_s": 90,
    "calibration_trial_count": 40,
    "fatigue_set_repetition_count": 10,
    "recovery_rest_durations_min": [1, 2, 5],
    "recovery_test_set_repetition_count": 5,
    "fatigue_slope_repetition_count": 10,
    "dominance_fixed_alpha": 0.5,
}


# M2 blink check (5 keys; Sponsor decisions D7, D8 at M2 G1).
BLINK_CHECK_VALUES = {
    "blink_eog_band_freq_hz": [1, 10],
    "blink_peak_mad_multiplier": 5,
    "blink_min_separation_s": 0.3,
    "blink_epoch_s": [-0.5, 0.5],
    "blink_leak_max_ratio": 0.10,
}

# M9 subject screen (11 keys; presumed values, SPONSOR_TODO items 8 and 11).
SUBJECT_SCREEN_VALUES = {
    "impedance_moderate_max_kohm": 20,
    "practice_cue_count": 3,
    "skip_video_from_session_number": 2,
    "start_countdown_duration_s": 3,
    "live_calibration_rest_range_s": [2.0, 4.0],
    "live_calibration_cue_duration_s": 3.0,
    "live_flexion_phase_duration_s": 1.0,
    "live_extension_phase_duration_s": 1.0,
    "live_inter_set_rest_duration_s": 3.0,
    "live_sets_per_block": 10,
    "live_set_max_count": 20,
}


@pytest.fixture(scope="module")
def session_config():
    """config/session.yaml loaded through the validating loader."""
    return load_session_config()


@pytest.mark.parametrize("config_key", list(SECTION_8_CONFIG_VALUES))
def test_every_section_8_config_key_has_its_section_8_value(session_config, config_key):
    """REQ-M0-01: section 8 key config_key is present with its section 8 value."""
    assert config_key in session_config
    assert session_config[config_key] == SECTION_8_CONFIG_VALUES[config_key]


@pytest.mark.parametrize("config_key", list(SECTIONS_9_TO_11_CONSTANT_VALUES))
def test_every_section_9_to_11_constant_has_its_value(session_config, config_key):
    """REQ-M0-01: section 2/4/7/9/10/11 constant config_key is present with its MASTERPLAN value."""
    assert config_key in session_config
    assert session_config[config_key] == SECTIONS_9_TO_11_CONSTANT_VALUES[config_key]


@pytest.mark.parametrize("config_key", list(BLINK_CHECK_VALUES))
def test_every_blink_check_key_has_its_value(session_config, config_key):
    """REQ-M2-10: blink-check key config_key is present with the value approved at M2 G1."""
    assert config_key in session_config
    assert session_config[config_key] == BLINK_CHECK_VALUES[config_key]


@pytest.mark.parametrize("config_key", list(SUBJECT_SCREEN_VALUES))
def test_every_subject_screen_key_has_its_value(session_config, config_key):
    """M9 subject screen: key config_key is present with its presumed value."""
    assert session_config[config_key] == SUBJECT_SCREEN_VALUES[config_key]


def test_session_yaml_has_no_unlisted_keys(session_config):
    """REQ-M0-01: session.yaml holds exactly the 36 + 20 + 5 + 11 listed keys, nothing else."""
    assert set(session_config) == (
        set(SECTION_8_CONFIG_VALUES) | set(SECTIONS_9_TO_11_CONSTANT_VALUES) | set(BLINK_CHECK_VALUES)
        | set(SUBJECT_SCREEN_VALUES)
    )
