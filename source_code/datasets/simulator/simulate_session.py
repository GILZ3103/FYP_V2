"""Simulate one full session of the MASTERPLAN section 11 protocol as a SessionRecording.

Protocol: baseline rest -> calibration trials (rest / flexion / extension, random rest
lengths) -> fatigue sets (repetition = flexion phase + extension phase) with a Borg rating
after each set until Borg >= borg_stop_rating -> recovery rests, each followed by a short
test set -> closing rest. Same seed -> identical output. Development check data only: it
proves the code, not the method.

ASSUMPTION A19 → Documentation/ASSUMPTIONS.md#a19
ASSUMPTION A26 → Documentation/ASSUMPTIONS.md#a26
ASSUMPTION A29 → Documentation/ASSUMPTIONS.md#a29
"""

from collections.abc import Mapping
from typing import Any

import warnings

import numpy as np

from source_code.datasets.session_recording import CUE_LABELS, Marker, SessionRecording, borg_marker_label
from source_code.datasets.simulator.eeg_simulator import simulate_eeg
from source_code.datasets.simulator.emg_simulator import SIMULATED_EMG_CHANNEL_NAMES, simulate_emg
from source_code.datasets.simulator.fatigue_curve import ProtocolPhase, borg_rating_from_fatigue, simulate_fatigue_curve

SECONDS_PER_MINUTE = 60.0


def simulate_session(session_config: Mapping[str, Any], simulator_config: Mapping[str, Any],
                     random_seed: int | None = None) -> SessionRecording:
    """Return a simulated SessionRecording of the whole section-11 protocol, with its true F(t).

    Inputs:
        session_config: dict from config/session.yaml (rates, channel names, protocol constants).
            Tests may pass a copy with smaller protocol constants for a shorter session.
        simulator_config: dict from config/simulator.yaml.
        random_seed: integer seed; None uses simulator_random_seed.
    Output:
        SessionRecording with EEG at eeg_sampling_rate_hz, EMG (biceps, triceps) at
        emg_sampling_rate_hz, markers, and fatigue_true on the EMG sample times.
    Assumptions: A19, A26, A27, A28, A29.
    """
    # Step 1: one seeded generator drives the timeline, then the EMG, then the EEG.
    seed = simulator_config["simulator_random_seed"] if random_seed is None else random_seed
    random_generator = np.random.default_rng(seed)

    # Step 2: protocol phases and markers (the fatigue block length depends on the simulated Borg).
    protocol_phases, markers = build_protocol_timeline(session_config, simulator_config, random_generator)
    session_duration_s = protocol_phases[-1].start_s + protocol_phases[-1].duration_s

    # Step 3: sample counts at the native rates from config (nothing is resampled; A29).
    eeg_sampling_rate_hz = session_config["eeg_sampling_rate_hz"]
    emg_sampling_rate_hz = session_config["emg_sampling_rate_hz"]
    eeg_sample_count = round(session_duration_s * eeg_sampling_rate_hz)
    emg_sample_count = round(session_duration_s * emg_sampling_rate_hz)

    # Step 4: signals.
    emg_uv = simulate_emg(protocol_phases, emg_sample_count, emg_sampling_rate_hz, simulator_config,
                          random_generator)
    eeg_uv = simulate_eeg(protocol_phases, eeg_sample_count, eeg_sampling_rate_hz,
                          session_config["eeg_channel_names"], simulator_config, random_generator)

    # Step 5: the known answer: true F on the EMG sample times.
    fatigue_time_s = np.arange(emg_sample_count) / emg_sampling_rate_hz
    fatigue_true = simulate_fatigue_curve(protocol_phases, fatigue_time_s, simulator_config)

    # Step 6: pack into the standard container.
    return SessionRecording(
        eeg_uv=eeg_uv, eeg_sampling_rate_hz=eeg_sampling_rate_hz,
        eeg_channel_names=list(session_config["eeg_channel_names"]),
        emg_uv=emg_uv, emg_sampling_rate_hz=emg_sampling_rate_hz,
        emg_channel_names=list(SIMULATED_EMG_CHANNEL_NAMES),
        markers=markers, source="simulator", participant_code=f"SIM-{seed}",
        fatigue_true=fatigue_true, fatigue_time_s=fatigue_time_s,
    )


def build_protocol_timeline(session_config: Mapping[str, Any], simulator_config: Mapping[str, Any],
                            random_generator: np.random.Generator) -> tuple[list[ProtocolPhase], list[Marker]]:
    """Return the protocol phases and markers of one simulated session (MASTERPLAN section 11).

    Inputs:
        session_config: dict with baseline_rest_duration_s, calibration_trial_count,
            fatigue_set_repetition_count, borg_stop_rating, recovery_rest_durations_min,
            recovery_test_set_repetition_count.
        simulator_config: dict from config/simulator.yaml.
        random_generator: seeded numpy Generator (calibration order and rest lengths).
    Output:
        (protocol_phases back to back from 0 s, markers in time order).
    Assumptions: A12, A14, A18, A26.
    """
    protocol_phases: list[ProtocolPhase] = []
    markers: list[Marker] = []

    # Step 1: section 11 step 2: baseline rest.
    markers.append(Marker(0.0, "baseline_start"))
    _append_phase(protocol_phases, markers, session_config["baseline_rest_duration_s"], "rest", is_loaded=False)

    # Step 2: section 11 step 3: calibration cues in a balanced, shuffled order, each after a random rest.
    markers.append(Marker(_timeline_end_s(protocol_phases), "calibration_start"))
    calibration_cues = random_generator.permutation(np.resize(CUE_LABELS, session_config["calibration_trial_count"]))
    rest_low_s, rest_high_s = simulator_config["calibration_rest_duration_range_s"]
    for cue_label in calibration_cues:
        _append_phase(protocol_phases, markers, random_generator.uniform(rest_low_s, rest_high_s), "rest", False)
        _append_phase(protocol_phases, markers, simulator_config["calibration_cue_duration_s"], str(cue_label), False)

    # Step 3: section 11 step 4: fatigue sets until Borg >= borg_stop_rating (or the max-set guard).
    # ASSUMPTION A14 → Documentation/ASSUMPTIONS.md#a14
    for _set_idx in range(simulator_config["fatigue_set_max_count"]):
        borg_rating = _append_set(protocol_phases, markers, session_config["fatigue_set_repetition_count"],
                                  session_config, simulator_config)
        if borg_rating >= session_config["borg_stop_rating"]:
            break
        _append_phase(protocol_phases, markers, simulator_config["inter_set_rest_duration_s"], "rest", False)
    else:
        # F12: the guard ended the block, not the Borg stop rating: say so.
        warnings.warn(
            f"fatigue block truncated by the max-set guard: {simulator_config['fatigue_set_max_count']} sets "
            f"done and Borg never reached borg_stop_rating={session_config['borg_stop_rating']}",
            stacklevel=2,
        )

    # Step 4: section 11 step 5: each recovery rest is followed by a short test set.
    # ASSUMPTION A18 → Documentation/ASSUMPTIONS.md#a18
    for recovery_rest_duration_min in session_config["recovery_rest_durations_min"]:
        markers.append(Marker(_timeline_end_s(protocol_phases), "recovery_rest_start"))
        _append_phase(protocol_phases, markers, recovery_rest_duration_min * SECONDS_PER_MINUTE, "rest", False)
        markers.append(Marker(_timeline_end_s(protocol_phases), "recovery_test_start"))
        # D1: no Borg rating after a recovery test set.
        _append_set(protocol_phases, markers, session_config["recovery_test_set_repetition_count"],
                    session_config, simulator_config, add_borg_marker=False)

    # Step 5: closing rest, so every marker lies inside the recording.
    _append_phase(protocol_phases, markers, simulator_config["inter_set_rest_duration_s"], "rest", False)
    return protocol_phases, markers


def _timeline_end_s(protocol_phases: list[ProtocolPhase]) -> float:
    """Return the end time of the timeline.

    Inputs: protocol_phases (back to back from 0 s).
    Output: end of the last phase in seconds (0.0 for an empty timeline).
    Assumptions: none.
    """
    if not protocol_phases:
        return 0.0
    return protocol_phases[-1].start_s + protocol_phases[-1].duration_s


def _append_phase(protocol_phases: list[ProtocolPhase], markers: list[Marker], duration_s: float,
                  movement_label: str, is_loaded: bool) -> None:
    """Append one phase at the end of the timeline and its cue marker (rest / flexion / extension).

    Inputs: protocol_phases and markers (lists, changed in place), duration_s (seconds),
        movement_label (cue label), is_loaded (True for set repetitions).
    Output: None.
    Assumptions: A26.
    """
    start_s = _timeline_end_s(protocol_phases)
    protocol_phases.append(ProtocolPhase(start_s, float(duration_s), movement_label, is_loaded))
    markers.append(Marker(start_s, movement_label))


def _append_set(protocol_phases: list[ProtocolPhase], markers: list[Marker], repetition_count: int,
                session_config: Mapping[str, Any], simulator_config: Mapping[str, Any],
                add_borg_marker: bool = True) -> int:
    """Append one loaded set (set_start, repetitions, set_end, borg:<rating>) and return the Borg rating.

    Inputs: protocol_phases and markers (changed in place), repetition_count (flexion + extension
        pairs), session_config (Borg bands and level cut-offs), simulator_config (phase durations,
        fatigue constants), add_borg_marker (False for recovery test sets, Sponsor decision D1).
    Output: the simulated Borg CR-10 rating at the set end.
    Assumptions: A12, A13, A26.
    """
    # Step 1: set start and the repetitions (flexion phase then extension phase).
    markers.append(Marker(_timeline_end_s(protocol_phases), "set_start"))
    for _repetition_idx in range(repetition_count):
        _append_phase(protocol_phases, markers, simulator_config["flexion_phase_duration_s"], "flexion", True)
        _append_phase(protocol_phases, markers, simulator_config["extension_phase_duration_s"], "extension", True)

    # Step 2: honest Borg from the true F at the set end, in the band of its fatigue level.
    set_end_s = _timeline_end_s(protocol_phases)
    fatigue_at_set_end = simulate_fatigue_curve(protocol_phases, np.array([set_end_s]), simulator_config)[0]
    borg_rating = borg_rating_from_fatigue(fatigue_at_set_end, session_config)
    markers.append(Marker(set_end_s, "set_end"))
    if add_borg_marker:
        markers.append(Marker(set_end_s, borg_marker_label(borg_rating)))
    return borg_rating
