"""Unit tests for source_code/common/config_loader.py (REQ-M0-02, REQ-M0-03).

Flow 7.2, stages 3-4; MASTERPLAN section 9 "EMG rate check" and "EEG channel check".
"""

from pathlib import Path

import pytest
import yaml

from source_code.common.config_loader import (
    ConfigValidationError,
    load_session_config,
    validate_session_config,
)

# MASTERPLAN section 4, typed out here on purpose so the test does not reuse the code constant.
SECTION_4_SITES_LITERAL = [
    "FC3", "FC1", "FC2", "FC4",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP3", "CP1", "CPz", "CP2", "CP4",
]


@pytest.fixture
def real_session_config():
    """The repository's config/session.yaml, loaded and validated."""
    return load_session_config()


def write_session_yaml(tmp_path, session_config):
    """Write session_config to tmp_path/session.yaml and return the file path.

    Inputs: tmp_path (pytest temporary folder), session_config (dict of config keys).
    Output: Path to the written YAML file.
    """
    config_path = Path(tmp_path) / "session.yaml"
    config_path.write_text(yaml.safe_dump(session_config), encoding="utf-8")
    return config_path


# REQ-M0-02: EMG sampling rate must be >= 1000 Hz.

def test_default_config_loads_with_emg_1000_hz(real_session_config):
    """REQ-M0-02: default config/session.yaml loads; emg_sampling_rate_hz == 1000."""
    assert real_session_config["emg_sampling_rate_hz"] == 1000


def test_emg_rate_1000_hz_file_loads(tmp_path, real_session_config):
    """REQ-M0-02: a YAML file with emg_sampling_rate_hz 1000 loads with that value."""
    session_config = dict(real_session_config, emg_sampling_rate_hz=1000)
    loaded_config = load_session_config(write_session_yaml(tmp_path, session_config))
    assert loaded_config["emg_sampling_rate_hz"] == 1000


def test_emg_rate_999_hz_file_is_rejected(tmp_path, real_session_config):
    """REQ-M0-02: a YAML file with emg_sampling_rate_hz 999 raises ConfigValidationError naming 999 and 1000."""
    session_config = dict(real_session_config, emg_sampling_rate_hz=999)
    with pytest.raises(ConfigValidationError, match="999") as raised_error:
        load_session_config(write_session_yaml(tmp_path, session_config))
    assert "1000" in str(raised_error.value)


def test_emg_rate_999_hz_dict_is_rejected(real_session_config):
    """REQ-M0-02: a config dict with emg_sampling_rate_hz 999 raises ConfigValidationError."""
    session_config = dict(real_session_config, emg_sampling_rate_hz=999)
    with pytest.raises(ConfigValidationError, match="999"):
        validate_session_config(session_config)


def test_emg_rate_given_as_text_is_rejected(real_session_config):
    """REQ-M0-02: emg_sampling_rate_hz given as the text "1000" raises ConfigValidationError."""
    session_config = dict(real_session_config, emg_sampling_rate_hz="1000")
    with pytest.raises(ConfigValidationError):
        validate_session_config(session_config)


@pytest.mark.parametrize(
    "non_finite_rate_hz",
    [pytest.param(float("nan"), id="nan"), pytest.param(float("inf"), id="inf")],
)
def test_non_finite_emg_rate_is_rejected(real_session_config, non_finite_rate_hz):
    """REQ-M0-02 (FX1): emg_sampling_rate_hz NaN or inf raises ConfigValidationError."""
    session_config = dict(real_session_config, emg_sampling_rate_hz=non_finite_rate_hz)
    with pytest.raises(ConfigValidationError, match="finite"):
        validate_session_config(session_config)


def test_emg_minimum_given_as_text_is_rejected(real_session_config):
    """REQ-M0-02 (FX2): emg_min_sampling_rate_hz given as the text "1000" raises ConfigValidationError."""
    session_config = dict(real_session_config, emg_min_sampling_rate_hz="1000")
    with pytest.raises(ConfigValidationError, match="emg_min_sampling_rate_hz"):
        validate_session_config(session_config)


@pytest.mark.parametrize(
    "invalid_rate_hz",
    [pytest.param(True, id="bool"), pytest.param(None, id="none")],
)
def test_emg_rate_bool_or_none_is_rejected(real_session_config, invalid_rate_hz):
    """REQ-M0-02 (FX4): emg_sampling_rate_hz True or None raises ConfigValidationError."""
    session_config = dict(real_session_config, emg_sampling_rate_hz=invalid_rate_hz)
    with pytest.raises(ConfigValidationError, match="emg_sampling_rate_hz"):
        validate_session_config(session_config)


# Loader error branches (FX4).

@pytest.mark.parametrize("required_key", ["emg_sampling_rate_hz", "emg_min_sampling_rate_hz", "eeg_channel_names"])
def test_missing_required_key_is_rejected(real_session_config, required_key):
    """REQ-M0-02/03 (FX4): a config without required_key raises ConfigValidationError naming that key."""
    session_config = {config_key: config_value for config_key, config_value in real_session_config.items()
                      if config_key != required_key}
    with pytest.raises(ConfigValidationError, match=required_key):
        validate_session_config(session_config)


def test_empty_yaml_file_is_rejected(tmp_path):
    """REQ-M0-02/03 (FX4): an empty YAML file raises ConfigValidationError."""
    config_path = Path(tmp_path) / "session.yaml"
    config_path.write_text("", encoding="utf-8")
    with pytest.raises(ConfigValidationError, match="mapping"):
        load_session_config(config_path)


def test_top_level_yaml_list_is_rejected(tmp_path):
    """REQ-M0-02/03 (FX4): a YAML file whose top level is a list raises ConfigValidationError."""
    config_path = Path(tmp_path) / "session.yaml"
    config_path.write_text("- emg_sampling_rate_hz\n- 1000\n", encoding="utf-8")
    with pytest.raises(ConfigValidationError, match="mapping"):
        load_session_config(config_path)


# REQ-M0-03: EEG channel list must equal the 16 section-4 sites, same order and case.

def test_correct_16_channels_load(tmp_path, real_session_config):
    """REQ-M0-03: the 16 section-4 sites in order load unchanged."""
    session_config = dict(real_session_config, eeg_channel_names=list(SECTION_4_SITES_LITERAL))
    loaded_config = load_session_config(write_session_yaml(tmp_path, session_config))
    assert loaded_config["eeg_channel_names"] == SECTION_4_SITES_LITERAL


def _channels_without(site_name):
    """Section-4 list with site_name dropped."""
    return [channel_name for channel_name in SECTION_4_SITES_LITERAL if channel_name != site_name]


def _channels_replacing(old_site_name, new_site_name):
    """Section-4 list with old_site_name replaced by new_site_name."""
    return [new_site_name if channel_name == old_site_name else channel_name
            for channel_name in SECTION_4_SITES_LITERAL]


def _channels_with_c3_and_c4_swapped():
    """Section-4 list with C3 and C4 swapped."""
    swapped_names = list(SECTION_4_SITES_LITERAL)
    c3_position, c4_position = swapped_names.index("C3"), swapped_names.index("C4")
    swapped_names[c3_position], swapped_names[c4_position] = (
        swapped_names[c4_position], swapped_names[c3_position]
    )
    return swapped_names


@pytest.mark.parametrize(
    ("wrong_channel_names", "expected_message_text"),
    [
        pytest.param(_channels_without("CPz"), "CPz", id="missing"),
        pytest.param(SECTION_4_SITES_LITERAL + ["Pz"], "Pz", id="extra"),
        pytest.param(_channels_replacing("C3", "P3"), "P3", id="renamed"),
        pytest.param(_channels_replacing("CP4", "C3"), "C3", id="duplicate"),
        pytest.param(_channels_with_c3_and_c4_swapped(), "order", id="reordered"),
        pytest.param(_channels_replacing("Cz", "CZ"), "CZ", id="case"),
    ],
)
def test_wrong_eeg_channel_list_is_rejected(real_session_config, wrong_channel_names, expected_message_text):
    """REQ-M0-03: a missing/extra/renamed/duplicate/reordered/wrong-case channel list raises ConfigValidationError."""
    session_config = dict(real_session_config, eeg_channel_names=wrong_channel_names)
    with pytest.raises(ConfigValidationError, match=expected_message_text):
        validate_session_config(session_config)


def test_channel_names_given_as_text_is_rejected(real_session_config):
    """REQ-M0-03 (FX4): eeg_channel_names given as the text "C3" raises ConfigValidationError."""
    session_config = dict(real_session_config, eeg_channel_names="C3")
    with pytest.raises(ConfigValidationError, match="list of strings"):
        validate_session_config(session_config)


def test_wrong_channel_list_file_is_rejected(tmp_path, real_session_config):
    """REQ-M0-03: a YAML file with 15 channels (CPz dropped) raises ConfigValidationError."""
    session_config = dict(real_session_config, eeg_channel_names=_channels_without("CPz"))
    with pytest.raises(ConfigValidationError, match="CPz"):
        load_session_config(write_session_yaml(tmp_path, session_config))
