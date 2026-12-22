"""Fitted numbers of the simulator and the parts shared by the EEG and EMG simulators (MASTERPLAN section 5, dataset 1).

config/simulator_model.npz holds statistics of real people (Biomed_SPC, Kueper), written by fit_simulator_model.py.
One simulated person = a random mix of two real people, with the differences between people restored. The level of a
rhythm or muscle follows a real average curve around each cue plus random changes from trial to trial.

ASSUMPTION A27 → Documentation/ASSUMPTIONS.md#a27
ASSUMPTION A28 → Documentation/ASSUMPTIONS.md#a28
"""

from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np

from source_code.common.config_loader import REPOSITORY_ROOT
from source_code.datasets.simulator.fatigue_curve import ProtocolPhase

MOVEMENT_LABELS = ("flexion", "extension")
# The real epochs behind every fitted curve: 1.5 s before the cue, the 3 s cue, 1.5 s after it (Biomed_SPC timing).
EPOCH_BEFORE_S, EPOCH_CUE_S, EPOCH_AFTER_S = 1.5, 3.0, 1.5


@lru_cache(maxsize=4)
def load_simulator_model(model_file: str) -> dict[str, np.ndarray]:
    """Return the fitted arrays by name.

    Inputs: model_file: path relative to the repository root, or absolute (simulator.yaml simulator_model_file).
    Output: dict of numpy arrays (names in fit_simulator_model.fit_simulator_model). Do not change them in place.
    Assumptions: A27, A28.
    """
    with np.load(REPOSITORY_ROOT / Path(model_file), allow_pickle=False) as arrays:
        return {name: arrays[name] for name in arrays.files}


def draw_person_mix(person_count: int, random_generator: np.random.Generator) -> np.ndarray:
    """Return the weights of one simulated person: a random mix of two real people (sum 1).

    Inputs: person_count (real people in the model), random_generator.
    Output: person_count weights.
    Assumptions: A27, A28.
    """
    mix, first_share = np.zeros(person_count), random_generator.random()
    mix[random_generator.choice(person_count, 2, replace=False)] = first_share, 1 - first_share
    return mix


def widen_mix(mix: np.ndarray) -> np.ndarray:
    """Return mix with the differences between people restored; use it for log levels only.

    Mixing two people keeps only 2/3 - 1/n of the variance around the group mean; a new real person has 1 + 1/n.
    Only the group size sets the amount; nothing is tuned.

    Inputs: mix: weights from draw_person_mix. Output: weights (sum 1; some may be negative).
    Assumptions: A27, A28.
    """
    n = len(mix)
    return 1 / n + np.sqrt((1 + 1 / n) / (2 / 3 - 1 / n)) * (mix - 1 / n)


def build_level_track(protocol_phases: Sequence[ProtocolPhase], bin_count: int, bin_s: float,
                      draw_epoch: Callable[[ProtocolPhase], np.ndarray], draw_rest: Callable[[], np.ndarray],
                      simulator_config: Mapping) -> np.ndarray:
    """Return the log level per row and time bin over the whole session.

    Every movement phase places one real-shaped epoch: before, during and after the cue. Paced repetitions (loaded)
    start paced_movement_skip_s into the curve, because nobody reacts to a cue there. The next movement always wins.
    ponytail: no public data has 1 s repetitions, so they reuse a 1 s piece of the 3 s curve; refit on own recordings.

    Inputs:
        protocol_phases: the protocol, in time order, back to back.
        bin_count, bin_s: length of the track and of one bin in seconds.
        draw_epoch: phase -> rows x epoch bins, one random trial of that movement.
        draw_rest: () -> rows x some bins, one random piece of rest.
        simulator_config: dict with paced_movement_skip_s.
    Output: rows x bin_count float64 array.
    Assumptions: A27, A28.
    """
    # The cue may fall inside a bin (1.5 s = 7.5 EEG bins), so everything counts from the start of the epoch.
    epoch_bins = round((EPOCH_BEFORE_S + EPOCH_CUE_S + EPOCH_AFTER_S) / bin_s)
    before, cue = int(EPOCH_BEFORE_S / bin_s + 1e-9), round(EPOCH_CUE_S / bin_s)
    after = epoch_bins - before - cue
    track = np.full((len(draw_rest()), bin_count), np.nan)

    # Step 1: one epoch per movement phase.
    for phase in protocol_phases:
        start = round((phase.start_s - EPOCH_BEFORE_S) / bin_s) + before
        if phase.movement_label not in MOVEMENT_LABELS or start >= bin_count:      # past the end: a shortened session
            continue
        epoch = draw_epoch(phase)
        phase_bins = round(phase.duration_s / bin_s)
        skip = round(simulator_config["paced_movement_skip_s"] / bin_s) if phase.is_loaded else 0
        # Before the cue: only where no earlier movement has written.
        for bin_idx in range(max(start - before, 0), start):
            if np.isnan(track[0, bin_idx]):
                track[:, bin_idx] = epoch[:, before + bin_idx - start]
        # During the phase, then the part of the curve that follows a movement (beta rebound, muscle relaxing).
        during = np.minimum(before + skip + np.arange(phase_bins), before + cue - 1)
        curve_idx = np.concatenate([during, before + cue + np.arange(after)])[:bin_count - start]
        track[:, start:start + len(curve_idx)] = epoch[:, curve_idx]

    # Step 2: everything else is rest, filled piece by piece.
    empty = np.flatnonzero(np.isnan(track[0]))
    while empty.size:
        piece = draw_rest()[:, :empty.size]
        track[:, empty[:piece.shape[1]]] = piece
        empty = empty[piece.shape[1]:]
    return track
