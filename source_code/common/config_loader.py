"""Load and validate config/session.yaml (MASTERPLAN P3; flow 7.2, stages 3-4; section 9).

Every tunable number lives in config/session.yaml. This module reads it and stops with an
error when the EMG rate or the EEG channel list breaks a section-9 rule.
"""

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SESSION_CONFIG_PATH = REPOSITORY_ROOT / "config" / "session.yaml"

# MASTERPLAN section 4: the 16 g.Nautilus PRO EEG sites, in this order and spelling.
# ASSUMPTION A23 → Documentation/ASSUMPTIONS.md#a23
# ASSUMPTION A25 → Documentation/ASSUMPTIONS.md#a25
SECTION_4_EEG_CHANNEL_NAMES = (
    "FC3", "FC1", "FC2", "FC4",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP3", "CP1", "CPz", "CP2", "CP4",
)

REQUIRED_VALIDATION_KEYS = ("emg_sampling_rate_hz", "emg_min_sampling_rate_hz", "eeg_channel_names")


class ConfigValidationError(ValueError):
    """Raised when config/session.yaml breaks a MASTERPLAN section 9 rule."""


def load_session_config(config_path: str | Path = DEFAULT_SESSION_CONFIG_PATH) -> dict[str, Any]:
    """Read, validate and return the session config.

    Inputs:
        config_path: path to a session YAML file (default: config/session.yaml).
    Output:
        A new dict of config keys to values.
    Raises:
        FileNotFoundError or yaml.YAMLError from reading; ConfigValidationError on a rule break.
    Assumptions: A7, A23, A25.
    """
    # Step 1: read the file as UTF-8 and parse it safely.
    with open(config_path, encoding="utf-8") as config_file:
        session_config = yaml.safe_load(config_file)

    # Step 2: the top level must be a key-value mapping.
    if not isinstance(session_config, dict):
        raise ConfigValidationError(
            f"{config_path} must hold a mapping of config keys, got {type(session_config).__name__}"
        )

    # Step 3: apply the section-9 rules.
    validate_session_config(session_config)

    # Step 4: return a fresh dict, parsed from the file on every call.
    return dict(session_config)


def validate_session_config(session_config: Mapping[str, Any]) -> None:
    """Check a session config dict against the MASTERPLAN section 9 start-up rules.

    Inputs:
        session_config: dict of config keys to values.
    Output:
        None; raises ConfigValidationError on the first rule break.
    Assumptions: A7, A23, A25.
    """
    # Step 1: the keys the rules need must be present.
    for required_key in REQUIRED_VALIDATION_KEYS:
        if required_key not in session_config:
            raise ConfigValidationError(f"config key '{required_key}' is missing")

    # Step 2: Flow 7.2, stage 4 / section 9 "EMG rate check".
    require_min_emg_sampling_rate(
        session_config["emg_sampling_rate_hz"], session_config["emg_min_sampling_rate_hz"]
    )

    # Step 3: Flow 7.2, stage 3 / section 9 "EEG channel check".
    require_eeg_channel_names(session_config["eeg_channel_names"], SECTION_4_EEG_CHANNEL_NAMES)


def require_min_emg_sampling_rate(emg_sampling_rate_hz: float, emg_min_sampling_rate_hz: float) -> None:
    """Stop when the EMG sampling rate is below the minimum (MASTERPLAN section 9 "EMG rate check").

    Inputs:
        emg_sampling_rate_hz: EMG sampling rate in Hz (int or float).
        emg_min_sampling_rate_hz: lowest allowed EMG rate in Hz, from config.
    Output:
        None; raises ConfigValidationError when either value is not a finite number or the rate is too low.
    Assumptions: A7.
    """
    # ASSUMPTION A07 → Documentation/ASSUMPTIONS.md#a07
    # Step 1: both the rate and the minimum must be finite real numbers.
    _require_finite_number(emg_sampling_rate_hz, "emg_sampling_rate_hz")
    _require_finite_number(emg_min_sampling_rate_hz, "emg_min_sampling_rate_hz")

    # Step 2: Flow 7.2, stage 4: rate below the minimum stops the run.
    if emg_sampling_rate_hz < emg_min_sampling_rate_hz:
        raise ConfigValidationError(
            f"emg_sampling_rate_hz = {emg_sampling_rate_hz} Hz is below the minimum "
            f"{emg_min_sampling_rate_hz} Hz (MASTERPLAN section 9, A7)"
        )


def require_eeg_channel_names(channel_names: Sequence[str], expected_channel_names: Sequence[str]) -> None:
    """Stop when the EEG channel list differs from the expected one (MASTERPLAN section 9 "EEG channel check").

    The check is strict: same sites, same order, same case.

    Inputs:
        channel_names: list or tuple of EEG channel name strings.
        expected_channel_names: the reference list (normally SECTION_4_EEG_CHANNEL_NAMES).
    Output:
        None; raises ConfigValidationError on any difference.
    Assumptions: A23, A25.
    """
    # ASSUMPTION A25 → Documentation/ASSUMPTIONS.md#a25
    # Step 1: the list must be a list or tuple of strings.
    if not isinstance(channel_names, (list, tuple)) or not all(
        isinstance(channel_name, str) for channel_name in channel_names
    ):
        raise ConfigValidationError(
            f"eeg_channel_names must be a list of strings, got {channel_names!r}"
        )

    # Step 2: Flow 7.2, stage 3: any difference in sites, order or case stops the run.
    if list(channel_names) != list(expected_channel_names):
        raise ConfigValidationError(
            "eeg_channel_names does not match the 16 MASTERPLAN section 4 sites (A25): "
            + _describe_channel_difference(channel_names, expected_channel_names)
        )


def _require_finite_number(value_hz: Any, config_key: str) -> None:
    """Stop unless value_hz is a finite int or float (bool, text, None, NaN and inf are rejected).

    Inputs:
        value_hz: the config value to check, in Hz.
        config_key: the config key name, used in the error message.
    Output:
        None; raises ConfigValidationError when the value is not a finite number.
    Assumptions: A7.
    """
    # Step 1: bool is an int subclass, so reject it before the number check.
    is_number = isinstance(value_hz, (int, float)) and not isinstance(value_hz, bool)

    # Step 2: NaN and inf would slip through a "<" comparison, so require a finite value.
    if not is_number or not math.isfinite(value_hz):
        raise ConfigValidationError(f"{config_key} must be a finite number in Hz, got {value_hz!r}")


def _describe_channel_difference(channel_names: Sequence[str], expected_channel_names: Sequence[str]) -> str:
    """Describe how a channel list differs from the expected list.

    Counts names (not sets), so a duplicate shows up as an extra name.

    Inputs:
        channel_names: list or tuple of channel name strings.
        expected_channel_names: the reference list.
    Output:
        e.g. "missing: ['CPz']; extra: ['Pz']", or "same sites, different order".
    Assumptions: A25.
    """
    # Step 1: count each name in both lists.
    channel_counts = Counter(channel_names)
    expected_counts = Counter(expected_channel_names)

    # Step 2: same names and counts means only the order differs.
    if channel_counts == expected_counts:
        return "same sites, different order"

    # Step 3: list the names that are short or surplus.
    missing_names = list((expected_counts - channel_counts).elements())
    extra_names = list((channel_counts - expected_counts).elements())
    return f"missing: {missing_names}; extra: {extra_names}"
