"""Load and validate config/simulator.yaml (MASTERPLAN P3; section 5, dataset 1).

Every simulator number lives in config/simulator.yaml (approved at M1 G1). Protocol constants
stay in config/session.yaml and are never repeated here. Errors use the same
ConfigValidationError as the session-config loader.
"""

import math
from collections.abc import Mapping
from numbers import Real
from pathlib import Path
from typing import Any

import yaml

from source_code.common.config_loader import REPOSITORY_ROOT, SECTION_4_EEG_CHANNEL_NAMES, ConfigValidationError

DEFAULT_SIMULATOR_CONFIG_PATH = REPOSITORY_ROOT / "config" / "simulator.yaml"

POSITIVE_NUMBER_KEYS = (
    "calibration_cue_duration_s", "flexion_phase_duration_s", "extension_phase_duration_s",
    "inter_set_rest_duration_s", "fatigue_rise_time_constant_s", "fatigue_recovery_time_constant_s",
    "emg_active_rms_uv", "emg_baseline_rms_uv", "eeg_background_rms_uv",
    "mu_rhythm_rms_uv", "beta_rhythm_rms_uv",
)
FRACTION_KEYS = ("mdf_drop_fraction", "erd_depth_fraction")          # 0 <= value < 1
NON_NEGATIVE_NUMBER_KEYS = ("rms_rise_fraction", "erd_fatigue_gain")
POSITIVE_INTEGER_KEYS = ("fatigue_set_max_count",)
NON_NEGATIVE_INTEGER_KEYS = ("simulator_random_seed",)
RANGE_KEYS = (                                                       # [low, high], 0 <= low < high
    "calibration_rest_duration_range_s", "emg_active_band_freq_hz", "emg_baseline_band_freq_hz",
    "mu_rhythm_band_freq_hz", "beta_rhythm_band_freq_hz",
)
SPATIAL_WEIGHT_KEYS = ("erd_spatial_weights_flexion", "erd_spatial_weights_extension")
ALL_SIMULATOR_KEYS = (POSITIVE_NUMBER_KEYS + FRACTION_KEYS + NON_NEGATIVE_NUMBER_KEYS + POSITIVE_INTEGER_KEYS
                      + NON_NEGATIVE_INTEGER_KEYS + RANGE_KEYS + SPATIAL_WEIGHT_KEYS)


def load_simulator_config(config_path: str | Path = DEFAULT_SIMULATOR_CONFIG_PATH) -> dict[str, Any]:
    """Read, validate and return the simulator config.

    Inputs:
        config_path: path to a simulator YAML file (default: config/simulator.yaml).
    Output:
        A new dict of config keys to values.
    Raises:
        FileNotFoundError or yaml.YAMLError from reading; ConfigValidationError on a rule break.
    Assumptions: A19, A26, A27, A28.
    """
    # Step 1: read the file as UTF-8 and parse it safely.
    with open(config_path, encoding="utf-8") as config_file:
        simulator_config = yaml.safe_load(config_file)

    # Step 2: the top level must be a key-value mapping.
    if not isinstance(simulator_config, dict):
        raise ConfigValidationError(
            f"{config_path} must hold a mapping of config keys, got {type(simulator_config).__name__}"
        )

    # Step 3: apply the rules and return a fresh dict.
    validate_simulator_config(simulator_config)
    return dict(simulator_config)


def validate_simulator_config(simulator_config: Mapping[str, Any]) -> None:
    """Check a simulator config dict; raise ConfigValidationError on the first rule break.

    Inputs:
        simulator_config: dict of config keys to values.
    Output:
        None.
    Assumptions: A26, A27, A28.
    """
    # Step 1: exactly the known keys (a typo would otherwise be ignored silently).
    missing_keys = [config_key for config_key in ALL_SIMULATOR_KEYS if config_key not in simulator_config]
    unknown_keys = [config_key for config_key in simulator_config if config_key not in ALL_SIMULATOR_KEYS]
    if missing_keys or unknown_keys:
        raise ConfigValidationError(f"simulator config keys: missing {missing_keys}; unknown {unknown_keys}")

    # Step 2: scalar numbers.
    for config_key in POSITIVE_NUMBER_KEYS:
        _require_number(simulator_config[config_key], config_key, minimum=0, minimum_allowed=False)
    for config_key in FRACTION_KEYS:
        _require_number(simulator_config[config_key], config_key, minimum=0, minimum_allowed=True)
        if simulator_config[config_key] >= 1:
            raise ConfigValidationError(f"{config_key} must be below 1, got {simulator_config[config_key]!r}")
    for config_key in NON_NEGATIVE_NUMBER_KEYS:
        _require_number(simulator_config[config_key], config_key, minimum=0, minimum_allowed=True)

    # Step 3: integers.
    for config_key in POSITIVE_INTEGER_KEYS + NON_NEGATIVE_INTEGER_KEYS:
        config_value = simulator_config[config_key]
        lowest_allowed = 1 if config_key in POSITIVE_INTEGER_KEYS else 0
        if not isinstance(config_value, int) or isinstance(config_value, bool) or config_value < lowest_allowed:
            raise ConfigValidationError(f"{config_key} must be an integer >= {lowest_allowed}, got {config_value!r}")

    # Step 4: [low, high] ranges and the two ERD weight maps.
    for config_key in RANGE_KEYS:
        _require_range(simulator_config[config_key], config_key)
    for config_key in SPATIAL_WEIGHT_KEYS:
        _require_spatial_weights(simulator_config[config_key], config_key)

    # Step 5: the deepest ERD (weight 1, F = 1) must not flip the rhythm sign.
    deepest_erd_fraction = simulator_config["erd_depth_fraction"] * (1 + simulator_config["erd_fatigue_gain"])
    if deepest_erd_fraction > 1:
        raise ConfigValidationError(
            f"erd_depth_fraction × (1 + erd_fatigue_gain) = {deepest_erd_fraction} must be <= 1"
        )


def _require_number(config_value: Any, config_key: str, minimum: float, minimum_allowed: bool) -> None:
    """Raise ConfigValidationError unless config_value is a finite real number above (or at) minimum.

    Inputs: config_value, config_key (for the message), minimum, minimum_allowed (True: >=, False: >).
    Output: None.
    Assumptions: none.
    """
    # Step 1: a real, finite number that is not a bool.
    is_number = isinstance(config_value, Real) and not isinstance(config_value, bool)
    if not is_number or not math.isfinite(config_value):
        raise ConfigValidationError(f"{config_key} must be a finite number, got {config_value!r}")
    # Step 2: the lower bound.
    if config_value < minimum or (config_value == minimum and not minimum_allowed):
        relation = ">=" if minimum_allowed else ">"
        raise ConfigValidationError(f"{config_key} must be {relation} {minimum}, got {config_value!r}")


def _require_range(config_value: Any, config_key: str) -> None:
    """Raise ConfigValidationError unless config_value is [low, high] with finite 0 <= low < high.

    Inputs: config_value, config_key (for the message).
    Output: None.
    Assumptions: none.
    """
    if not isinstance(config_value, list) or len(config_value) != 2:
        raise ConfigValidationError(f"{config_key} must be a [low, high] list, got {config_value!r}")
    for bound_value in config_value:
        _require_number(bound_value, config_key, minimum=0, minimum_allowed=True)
    if config_value[0] >= config_value[1]:
        raise ConfigValidationError(f"{config_key} needs low < high, got {config_value!r}")


def _require_spatial_weights(config_value: Any, config_key: str) -> None:
    """Raise ConfigValidationError unless config_value maps every section-4 site (and no other) to 0-1.

    Inputs: config_value (dict site name -> weight), config_key (for the message).
    Output: None.
    Assumptions: A23, A25 (sites are found by name, never by position), A28.
    """
    # Step 1: a mapping with exactly the 16 section-4 site names.
    if not isinstance(config_value, dict) or set(config_value) != set(SECTION_4_EEG_CHANNEL_NAMES):
        raise ConfigValidationError(
            f"{config_key} must map exactly the 16 section-4 sites {list(SECTION_4_EEG_CHANNEL_NAMES)} to weights"
        )
    # Step 2: each weight in [0, 1].
    for site_name, weight_value in config_value.items():
        _require_number(weight_value, f"{config_key}[{site_name}]", minimum=0, minimum_allowed=True)
        if weight_value > 1:
            raise ConfigValidationError(f"{config_key}[{site_name}] must be <= 1, got {weight_value!r}")
