"""True fatigue curve F(t) and the Borg rating derived from it (MASTERPLAN section 5, dataset 1).

The simulator's protocol is a list of ProtocolPhase. Loaded work (fatigue sets and recovery
test sets) drives F towards 1 with a saturating exponential; every other phase lets F decay
towards 0. Calibration is unloaded, so the participant stays fresh for the baselines (A2).

ASSUMPTION A26 → Documentation/ASSUMPTIONS.md#a26
ASSUMPTION A19 → Documentation/ASSUMPTIONS.md#a19
"""

import math
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np


class ProtocolPhase(NamedTuple):
    """One stretch of the simulated protocol.

    start_s: start time in seconds from the session start.
    duration_s: length in seconds.
    movement_label: "rest", "flexion" or "extension" (what the arm does).
    is_loaded: True for fatigue-set and recovery-test-set repetitions (the only work that builds fatigue).
    """

    start_s: float
    duration_s: float
    movement_label: str
    is_loaded: bool


def advance_fatigue(fatigue_start: float, elapsed_s: np.ndarray | float, is_loaded: bool,
                    simulator_config: Mapping[str, Any]) -> np.ndarray | float:
    """Return F after elapsed_s seconds of one phase that started at fatigue_start.

    Loaded: F = 1 - (1 - F0) exp(-t / fatigue_rise_time_constant_s).
    Rest:   F = F0 exp(-t / fatigue_recovery_time_constant_s).

    Inputs:
        fatigue_start: F at the phase start (0-1).
        elapsed_s: time since the phase start in seconds (scalar or array).
        is_loaded: True for loaded work, False for rest or unloaded movement.
        simulator_config: dict with fatigue_rise_time_constant_s, fatigue_recovery_time_constant_s.
    Output:
        F in [0, 1], same shape as elapsed_s.
    Assumptions: A26.
    """
    # ASSUMPTION A26 → Documentation/ASSUMPTIONS.md#a26
    if is_loaded:
        return 1.0 - (1.0 - fatigue_start) * np.exp(-elapsed_s / simulator_config["fatigue_rise_time_constant_s"])
    return fatigue_start * np.exp(-elapsed_s / simulator_config["fatigue_recovery_time_constant_s"])


def phase_index_at_times(protocol_phases: Sequence[ProtocolPhase], time_s: np.ndarray) -> np.ndarray:
    """Return, for each time, the index of the phase it falls in (times past the end -> last phase).

    Inputs: protocol_phases (in time order, back to back), time_s (array of times in seconds).
    Output: integer array, same shape as time_s.
    Assumptions: none.
    """
    phase_start_s = np.array([protocol_phase.start_s for protocol_phase in protocol_phases])
    return np.clip(np.searchsorted(phase_start_s, time_s, side="right") - 1, 0, len(protocol_phases) - 1)


def simulate_fatigue_curve(protocol_phases: Sequence[ProtocolPhase], time_s: np.ndarray,
                           simulator_config: Mapping[str, Any]) -> np.ndarray:
    """Return the true fatigue F(t) at each requested time; F = 0 at the session start.

    Inputs:
        protocol_phases: the protocol, in time order, back to back.
        time_s: times in seconds (any order).
        simulator_config: dict with the two fatigue time constants.
    Output:
        float64 array of F in [0, 1], same shape as time_s.
    Assumptions: A26.
    """
    time_s = np.asarray(time_s, dtype=np.float64)

    # Step 1: chain F from phase to phase to get F at every phase start.
    fatigue_at_phase_start = np.zeros(len(protocol_phases))
    for phase_idx in range(1, len(protocol_phases)):
        previous_phase = protocol_phases[phase_idx - 1]
        fatigue_at_phase_start[phase_idx] = advance_fatigue(
            fatigue_at_phase_start[phase_idx - 1], previous_phase.duration_s, previous_phase.is_loaded,
            simulator_config,
        )

    # Step 2: closed form inside the phase each time falls in.
    phase_idx_per_time = phase_index_at_times(protocol_phases, time_s)
    fatigue_true = np.empty_like(time_s)
    for phase_idx in np.unique(phase_idx_per_time):
        in_phase = phase_idx_per_time == phase_idx
        protocol_phase = protocol_phases[phase_idx]
        fatigue_true[in_phase] = advance_fatigue(
            fatigue_at_phase_start[phase_idx], time_s[in_phase] - protocol_phase.start_s,
            protocol_phase.is_loaded, simulator_config,
        )
    return fatigue_true


def borg_rating_from_fatigue(fatigue_value: float, session_config: Mapping[str, Any]) -> int:
    """Return the simulated (always honest) Borg CR-10 rating for a true fatigue value.

    The Borg bands line up with the fatigue-level cut-offs, so the simulated Borg band always
    matches the level: F < level_cutoff_low -> borg_low_band_ratings (0-3);
    level_cutoff_low <= F < level_cutoff_high -> borg_moderate_band_ratings (4-6);
    F >= level_cutoff_high -> borg_high_band_ratings (7-10). Inside a band the ratings are
    spread evenly: Borg = band_low + floor(position_in_band x ratings_in_band), clipped to band_high.

    Inputs:
        fatigue_value: true F at the end of a set (0-1).
        session_config: dict with level_cutoff_low, level_cutoff_high and the three borg_*_band_ratings.
    Output:
        integer Borg rating.
    Assumptions: A12, A13, A26.
    """
    # ASSUMPTION A12 → Documentation/ASSUMPTIONS.md#a12
    # ASSUMPTION A13 → Documentation/ASSUMPTIONS.md#a13
    # Step 1: the fatigue range of each band (0 and 1 are the limits of F, not tunables).
    cutoff_low, cutoff_high = session_config["level_cutoff_low"], session_config["level_cutoff_high"]
    bands = (
        (0.0, cutoff_low, session_config["borg_low_band_ratings"]),
        (cutoff_low, cutoff_high, session_config["borg_moderate_band_ratings"]),
        (cutoff_high, 1.0, session_config["borg_high_band_ratings"]),
    )
    fatigue_value = float(fatigue_value)

    # Step 2: find the band F falls in (the last band includes F = 1) and spread its ratings evenly.
    for band_idx, (fatigue_band_low, fatigue_band_high, (borg_band_low, borg_band_high)) in enumerate(bands):
        if fatigue_value < fatigue_band_high or band_idx == len(bands) - 1:
            position_in_band = (fatigue_value - fatigue_band_low) / (fatigue_band_high - fatigue_band_low)
            ratings_in_band = borg_band_high - borg_band_low + 1
            return int(min(borg_band_low + math.floor(position_in_band * ratings_in_band), borg_band_high))
    raise AssertionError("unreachable: the last band always returns")
