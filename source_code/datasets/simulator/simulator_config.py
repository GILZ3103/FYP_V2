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

from source_code.common.config_loader import REPOSITORY_ROOT, ConfigValidationError

DEFAULT_SIMULATOR_CONFIG_PATH = REPOSITORY_ROOT / "config" / "simulator.yaml"

POSITIVE_NUMBER_KEYS = (
    "calibration_cue_duration_s", "flexion_phase_duration_s", "extension_phase_duration_s",
    "inter_set_rest_duration_s", "fatigue_rise_time_constant_s", "fatigue_recovery_time_constant_s",
)
FRACTION_KEYS = ("mdf_drop_fraction",)                               # 0 <= value < 1
NON_NEGATIVE_NUMBER_KEYS = ("rms_rise_fraction", "erd_fatigue_gain", "paced_movement_skip_s")
POSITIVE_INTEGER_KEYS = ("fatigue_set_max_count",)
NON_NEGATIVE_INTEGER_KEYS = ("simulator_random_seed",)
RANGE_KEYS = ("calibration_rest_duration_range_s",)                  # [low, high], 0 <= low < high
FILE_KEYS = ("simulator_model_file",)                                # path from the repository root
ALL_SIMULATOR_KEYS = (POSITIVE_NUMBER_KEYS + FRACTION_KEYS + NON_NEGATIVE_NUMBER_KEYS + POSITIVE_INTEGER_KEYS
                      + NON_NEGATIVE_INTEGER_KEYS + RANGE_KEYS + FILE_KEYS)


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

    # Step 4: [low, high] ranges and the fitted model file.
    for config_key in RANGE_KEYS:
        _require_range(simulator_config[config_key], config_key)
    for config_key in FILE_KEYS:
        config_value = simulator_config[config_key]
        # Existence is checked on use (load_simulator_model): fit_simulator_model.py reads this config to create it.
        if not isinstance(config_value, str) or not config_value.endswith(".npz"):
            raise ConfigValidationError(f"{config_key} must be the path of an .npz file, got {config_value!r}")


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
