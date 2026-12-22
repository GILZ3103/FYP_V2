"""Unit tests for source_code/datasets/simulator/simulator_config.py (config/simulator.yaml, approved at M1 G1).

Same style as tests/common/test_config_loader.py: missing or invalid keys raise ConfigValidationError.
"""

from pathlib import Path

import pytest
import yaml

from source_code.common.config_loader import REPOSITORY_ROOT, ConfigValidationError
from source_code.datasets.simulator.simulator_config import load_simulator_config, validate_simulator_config


@pytest.fixture
def real_simulator_config():
    """The repository's config/simulator.yaml, loaded and validated."""
    return load_simulator_config()


def test_default_simulator_config_loads(real_simulator_config):
    """The repository's simulator.yaml loads and names a model file that exists."""
    assert (REPOSITORY_ROOT / real_simulator_config["simulator_model_file"]).is_file()


def test_simulator_config_file_round_trip(tmp_path, real_simulator_config):
    """A YAML file written from the default config loads back equal."""
    config_path = Path(tmp_path) / "simulator.yaml"
    config_path.write_text(yaml.safe_dump(real_simulator_config), encoding="utf-8")
    assert load_simulator_config(config_path) == real_simulator_config


def test_top_level_list_is_rejected(tmp_path):
    """A YAML file whose top level is a list raises ConfigValidationError."""
    config_path = Path(tmp_path) / "simulator.yaml"
    config_path.write_text("- mdf_drop_fraction\n", encoding="utf-8")
    with pytest.raises(ConfigValidationError, match="mapping"):
        load_simulator_config(config_path)


def test_missing_key_is_rejected(real_simulator_config):
    """A config without mdf_drop_fraction raises ConfigValidationError naming it."""
    simulator_config = dict(real_simulator_config)
    del simulator_config["mdf_drop_fraction"]
    with pytest.raises(ConfigValidationError, match="mdf_drop_fraction"):
        validate_simulator_config(simulator_config)


def test_unknown_key_is_rejected(real_simulator_config):
    """A misspelt extra key raises ConfigValidationError naming it."""
    simulator_config = dict(real_simulator_config, mdf_drop_fractoin=0.3)
    with pytest.raises(ConfigValidationError, match="mdf_drop_fractoin"):
        validate_simulator_config(simulator_config)


@pytest.mark.parametrize(
    ("config_key", "invalid_value", "expected_message_text"),
    [
        pytest.param("fatigue_rise_time_constant_s", float("nan"), "finite", id="nan"),
        pytest.param("fatigue_rise_time_constant_s", float("inf"), "finite", id="inf"),
        pytest.param("fatigue_recovery_time_constant_s", 0, ">", id="zero-time-constant"),
        pytest.param("inter_set_rest_duration_s", "10", "finite", id="text"),
        pytest.param("inter_set_rest_duration_s", True, "finite", id="bool"),
        pytest.param("mdf_drop_fraction", 1.0, "below 1", id="fraction-1"),
        pytest.param("rms_rise_fraction", -0.1, ">=", id="negative-rise"),
        pytest.param("fatigue_set_max_count", 2.5, "integer", id="float-count"),
        pytest.param("fatigue_set_max_count", 0, "integer", id="zero-count"),
        pytest.param("calibration_rest_duration_range_s", [4.0, 2.0], "low < high", id="range-reversed"),
        pytest.param("calibration_rest_duration_range_s", [2.0], "low, high", id="range-one-value"),
        pytest.param("simulator_model_file", "model.csv", ".npz", id="model-file-type"),
    ],
)
def test_invalid_value_is_rejected(real_simulator_config, config_key, invalid_value, expected_message_text):
    """Each invalid value raises ConfigValidationError with a clear message."""
    simulator_config = dict(real_simulator_config, **{config_key: invalid_value})
    with pytest.raises(ConfigValidationError, match=expected_message_text):
        validate_simulator_config(simulator_config)
