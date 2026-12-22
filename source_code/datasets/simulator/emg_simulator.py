"""Simulated biceps / triceps EMG fitted to real people, carrying fatigue (MASTERPLAN section 5, dataset 1).

Noise with a real muscle spectrum, whose level follows real single trials: pulses of about 0.45 s, both muscles
active in both movements. Fatigue lowers every frequency (× (1 - mdf_drop_fraction × F), so MNF/MDF fall) and raises
the amplitude of movements (× (1 + rms_rise_fraction × F)). Synthesis only; no EMG processing here.
PROVISIONAL: the triceps comes from people moved by an orthosis (Kueper); refit it on own recordings.

ASSUMPTION A27 → Documentation/ASSUMPTIONS.md#a27
ASSUMPTION A08 → Documentation/ASSUMPTIONS.md#a08
ASSUMPTION A07 → Documentation/ASSUMPTIONS.md#a07
ASSUMPTION A19 → Documentation/ASSUMPTIONS.md#a19
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.fft import next_fast_len

from source_code.datasets.session_recording import BICEPS_CHANNEL_NAME, TRICEPS_CHANNEL_NAME
from source_code.datasets.simulator.fatigue_curve import ProtocolPhase, simulate_fatigue_curve
from source_code.datasets.simulator.simulator_model import (
    EPOCH_BEFORE_S, EPOCH_CUE_S, MOVEMENT_LABELS, build_level_track, draw_person_mix, load_simulator_model, widen_mix,
)

SIMULATED_EMG_CHANNEL_NAMES = (BICEPS_CHANNEL_NAME, TRICEPS_CHANNEL_NAME)
LEVEL_BIN_S = 0.05                      # time step of the fitted muscle level
OVERSAMPLING = 4                        # finer noise grid, so slowing it down (fatigue) needs only straight lines
LEVEL_REFERENCE_TRIALS = 400            # random trials that define "the level of a typical flexion"


def simulate_emg(protocol_phases: Sequence[ProtocolPhase], sample_count: int, emg_sampling_rate_hz: float,
                 simulator_config: Mapping[str, Any], random_generator: np.random.Generator) -> np.ndarray:
    """Return simulated EMG of one new simulated person, rows (biceps, triceps), in microvolts.

    Inputs:
        protocol_phases: the protocol, in time order, back to back.
        sample_count: samples per channel.
        emg_sampling_rate_hz: EMG rate in Hz (session.yaml emg_sampling_rate_hz, >= 1000 Hz; A7).
        simulator_config: dict from config/simulator.yaml.
        random_generator: seeded numpy Generator.
    Output:
        2 x sample_count float64 array, microvolts.
    Assumptions: A7, A8, A19, A27.
    """
    # ASSUMPTION A27 → Documentation/ASSUMPTIONS.md#a27
    model = load_simulator_model(simulator_config["simulator_model_file"])
    # Step 1: draw the person: biceps pattern from Biomed_SPC; spectra, triceps and biceps size from Kueper.
    biceps_mix = draw_person_mix(len(model["biomed_people"]), random_generator)
    kueper_mix = draw_person_mix(len(model["kueper_people"]), random_generator)

    # Step 2: noise with that person's muscle spectra, slowed down as F rises.
    sample_time_s = np.arange(sample_count) / emg_sampling_rate_hz
    fatigue_true = simulate_fatigue_curve(protocol_phases, sample_time_s, simulator_config)
    noise = _fatigued_unit_noise(np.tensordot(kueper_mix, model["emg_spectra"], axes=1), fatigue_true,
                                 emg_sampling_rate_hz, simulator_config, random_generator)

    # Step 3: multiply by the muscle level.
    log_level_uv = muscle_log_level(protocol_phases, sample_count / emg_sampling_rate_hz, biceps_mix, kueper_mix,
                                    simulator_config, random_generator)
    bin_centre_s = (np.arange(log_level_uv.shape[1]) + 0.5) * LEVEL_BIN_S
    return noise * np.exp([np.interp(sample_time_s, bin_centre_s, row) for row in log_level_uv])


def muscle_log_level(protocol_phases: Sequence[ProtocolPhase], duration_s: float, biceps_mix: np.ndarray,
                     kueper_mix: np.ndarray, simulator_config: Mapping[str, Any],
                     random_generator: np.random.Generator) -> np.ndarray:
    """Return log(RMS in µV) of biceps and triceps per 0.05 s step.

    Inputs: as simulate_emg; duration_s, biceps_mix and kueper_mix (weights from draw_person_mix).
    Output: 2 x bins float64 array.
    Assumptions: A8, A27.
    """
    model = load_simulator_model(simulator_config["simulator_model_file"])
    before, cue_end = round(EPOCH_BEFORE_S / LEVEL_BIN_S), round((EPOCH_BEFORE_S + EPOCH_CUE_S) / LEVEL_BIN_S)
    tracks = []
    for muscle, mix in ((BICEPS_CHANNEL_NAME, widen_mix(biceps_mix)), (TRICEPS_CHANNEL_NAME, widen_mix(kueper_mix))):
        mean = {label: mix @ model[f"emg_mean_{muscle}_{label}"] for label in MOVEMENT_LABELS}
        root = {label: model[f"emg_root_{muscle}_{label}"] for label in MOVEMENT_LABELS}

        def draw_epoch(phase: ProtocolPhase, mean=mean, root=root) -> np.ndarray:
            # ASSUMPTION A08 → Documentation/ASSUMPTIONS.md#a08: the amplitude of a movement rises with F.
            middle_s = np.array([phase.start_s + phase.duration_s / 2])
            fatigue = simulate_fatigue_curve(protocol_phases, middle_s, simulator_config)[0]
            label = phase.movement_label
            epoch = mean[label] + root[label] @ random_generator.standard_normal(root[label].shape[1])
            epoch[before:cue_end] += np.log(1 + simulator_config["rms_rise_fraction"] * fatigue)
            return epoch[np.newaxis]

        def draw_rest(mean=mean, root=root) -> np.ndarray:
            label = MOVEMENT_LABELS[random_generator.integers(2)]
            piece = mean[label] + root[label] @ random_generator.standard_normal(root[label].shape[1])
            return piece[np.newaxis, :before]

        track = build_level_track(protocol_phases, int(np.ceil(duration_s / LEVEL_BIN_S)), LEVEL_BIN_S, draw_epoch,
                                  draw_rest, simulator_config)[0]
        if muscle == BICEPS_CHANNEL_NAME:
            # Biomed_SPC units are unknown (A31): set the size so that a typical flexion has a real Kueper level.
            random_trials = np.random.default_rng(0).standard_normal((root["flexion"].shape[1], LEVEL_REFERENCE_TRIALS))
            trials = (mean["flexion"][:, np.newaxis] + root["flexion"] @ random_trials)[before:cue_end]
            typical = 0.5 * np.median(np.log(np.mean(np.exp(2 * trials), axis=0)))
            track += widen_mix(kueper_mix) @ model["emg_biceps_log_level_uv"] - typical
        tracks.append(track)
    return np.array(tracks)


def _fatigued_unit_noise(power_spectra: np.ndarray, fatigue_true: np.ndarray, sampling_rate_hz: float,
                         simulator_config: Mapping[str, Any], random_generator: np.random.Generator) -> np.ndarray:
    """Return random-phase noise, RMS 1 per row; at fatigue F all its frequencies are × (1 - mdf_drop_fraction × F).

    Inputs: power_spectra (rows x frequencies, emg 2 Hz steps), fatigue_true (F per sample), sampling_rate_hz,
        simulator_config, random_generator.
    Output: rows x len(fatigue_true) float64 array.
    Assumptions: A8, A27.
    """
    # Step 1: noise with the fresh spectrum on a finer time grid.
    sample_count = len(fatigue_true)
    fine_length = next_fast_len(OVERSAMPLING * (sample_count + 1), real=True)
    bin_freq_hz = np.fft.rfftfreq(fine_length, 1 / (OVERSAMPLING * sampling_rate_hz))
    measured_freq_hz = np.arange(power_spectra.shape[1]) * 2.0
    amplitude = np.sqrt([np.interp(bin_freq_hz, measured_freq_hz, row, right=0) for row in power_spectra])
    fine_noise = np.fft.irfft(amplitude * np.exp(2j * np.pi * random_generator.random(amplitude.shape)), fine_length)
    fine_noise /= fine_noise.std(axis=1, keepdims=True)
    # Step 2: read it more slowly as F rises: every frequency falls by the same factor, the amplitude stays.
    speed = 1 - simulator_config["mdf_drop_fraction"] * fatigue_true
    position = OVERSAMPLING * np.concatenate([[0.0], np.cumsum(speed)[:-1]])
    return np.array([np.interp(position, np.arange(fine_length), row) for row in fine_noise])
