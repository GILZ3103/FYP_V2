"""Simulated 16-channel EEG with movement ERD, fitted to real people (MASTERPLAN section 5, dataset 1).

Noise with a real person's cross-spectrum (so neighbouring sites share signal), whose mu and beta level follows real
single-trial statistics around every cue: drop during movement, beta rebound after it, changes from trial to trial.
The drop deepens with fatigue F. Synthesis only; no EEG processing here.

ASSUMPTION A28 → Documentation/ASSUMPTIONS.md#a28
ASSUMPTION A08 → Documentation/ASSUMPTIONS.md#a08 (ERD grows with fatigue: project hypothesis)
ASSUMPTION A20 → Documentation/ASSUMPTIONS.md#a20
ASSUMPTION A23 → Documentation/ASSUMPTIONS.md#a23
ASSUMPTION A25 → Documentation/ASSUMPTIONS.md#a25
ASSUMPTION A19 → Documentation/ASSUMPTIONS.md#a19
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.fft import next_fast_len

from source_code.datasets.simulator.fatigue_curve import ProtocolPhase, simulate_fatigue_curve
from source_code.datasets.simulator.simulator_model import (
    MOVEMENT_LABELS, build_level_track, draw_person_mix, load_simulator_model, widen_mix,
)

LEVEL_BIN_S = 0.2                                       # time step of the fitted rhythm level
SHAPED_BANDS_HZ = {"mu": (7, 13), "beta": (14, 30)}     # what follows the rhythm level; the rest of the EEG stays steady


def simulate_eeg(protocol_phases: Sequence[ProtocolPhase], sample_count: int, eeg_sampling_rate_hz: float,
                 eeg_channel_names: Sequence[str], simulator_config: Mapping[str, Any],
                 random_generator: np.random.Generator) -> np.ndarray:
    """Return simulated EEG of one new simulated person, rows in eeg_channel_names order, in microvolts.

    Inputs:
        protocol_phases: the protocol, in time order, back to back.
        sample_count: samples per channel.
        eeg_sampling_rate_hz: EEG rate in Hz (session.yaml eeg_sampling_rate_hz).
        eeg_channel_names: site names from session.yaml (found in the model by name, never by position).
        simulator_config: dict from config/simulator.yaml.
        random_generator: seeded numpy Generator.
    Output:
        len(eeg_channel_names) x sample_count float64 array, microvolts.
    Assumptions: A8, A19, A20, A23, A25, A28.
    """
    # ASSUMPTION A28 → Documentation/ASSUMPTIONS.md#a28
    model = load_simulator_model(simulator_config["simulator_model_file"])
    # Step 1: draw the person; noise with that person's cross-spectrum (16 sites + their shared signal).
    person_mix = draw_person_mix(len(model["biomed_people"]), random_generator)
    fft_length = next_fast_len(sample_count, real=True)
    spectrum = _person_noise_spectrum(model, person_mix, fft_length, eeg_sampling_rate_hz, random_generator)
    bin_freq_hz = np.fft.rfftfreq(fft_length, 1 / eeg_sampling_rate_hz)

    # Step 2: scale the mu and beta part of the noise by the rhythm level over time.
    sample_time_s = np.arange(sample_count) / eeg_sampling_rate_hz
    eeg_uv, is_steady = np.zeros((17, sample_count)), np.ones(len(bin_freq_hz), dtype=bool)
    for band_name, (low_hz, high_hz) in SHAPED_BANDS_HZ.items():
        in_band = (bin_freq_hz >= low_hz) & (bin_freq_hz < high_hz)
        is_steady &= ~in_band
        level = rhythm_power_gain(protocol_phases, sample_count / eeg_sampling_rate_hz, band_name, person_mix,
                                  simulator_config, random_generator)
        level = np.vstack([level, level.mean(axis=0)])          # the shared signal follows the mean over sites
        bin_centre_s = (np.arange(level.shape[1]) + 0.5) * LEVEL_BIN_S
        band_uv = np.fft.irfft(spectrum * in_band, fft_length)[:, :sample_count]
        for row, row_level in enumerate(level):
            eeg_uv[row] += band_uv[row] * np.sqrt(np.interp(sample_time_s, bin_centre_s, row_level))
    eeg_uv += np.fft.irfft(spectrum * is_steady, fft_length)[:, :sample_count]

    # Step 3: site part + shared part, in the requested channel order.
    model_sites = model["eeg_site_names"].tolist()
    return eeg_uv[[model_sites.index(name) for name in eeg_channel_names]] + eeg_uv[16]


def rhythm_power_gain(protocol_phases: Sequence[ProtocolPhase], duration_s: float, band_name: str,
                      person_mix: np.ndarray, simulator_config: Mapping[str, Any],
                      random_generator: np.random.Generator) -> np.ndarray:
    """Return the power of one rhythm per site and 0.2 s step, 1 = that person's average over a real recording.

    Inputs: as simulate_eeg; band_name ("mu" or "beta"), person_mix (weights from draw_person_mix).
    Output: 16 (model site order) x bins float64 array.
    Assumptions: A8, A20, A28.
    """
    model = load_simulator_model(simulator_config["simulator_model_file"])
    # Step 1: this person's mean log level per movement and size of the trial-to-trial changes.
    wide_mix = widen_mix(person_mix)
    mean_level = {label: np.tensordot(wide_mix, model[f"eeg_mean_{band_name}_{label}"], axes=1)
                  for label in MOVEMENT_LABELS}
    site_root, time_root = model[f"eeg_site_root_{band_name}"], model[f"eeg_time_root_{band_name}"]
    own_size = max(float(wide_mix @ model[f"eeg_own_size_{band_name}"]), 0.0)

    def random_change() -> np.ndarray:
        return own_size * site_root @ random_generator.standard_normal((16, time_root.shape[1])) @ time_root.T

    def draw_epoch(phase: ProtocolPhase) -> np.ndarray:
        # ASSUMPTION A08 → Documentation/ASSUMPTIONS.md#a08: a drop deepens with F; a rise is left alone.
        middle_s = np.array([phase.start_s + phase.duration_s / 2])
        fatigue = simulate_fatigue_curve(protocol_phases, middle_s, simulator_config)[0]
        mean = mean_level[phase.movement_label]
        return mean + simulator_config["erd_fatigue_gain"] * fatigue * np.minimum(mean, 0) + random_change()

    # Step 2: the level over the session.
    track = build_level_track(protocol_phases, int(np.ceil(duration_s / LEVEL_BIN_S)), LEVEL_BIN_S, draw_epoch,
                              random_change, simulator_config)

    # Step 3: scale so that a session timed like the real recordings has exactly the measured average power.
    change_variance = own_size ** 2 * np.outer((site_root ** 2).sum(axis=1), (time_root ** 2).sum(axis=1))
    average_power = np.mean([np.exp(mean + change_variance / 2).mean(axis=1) for mean in mean_level.values()], axis=0)
    return np.exp(track) / average_power[:, np.newaxis]


def _person_noise_spectrum(model: Mapping[str, np.ndarray], person_mix: np.ndarray, fft_length: int,
                           sampling_rate_hz: float, random_generator: np.random.Generator) -> np.ndarray:
    """Return the FFT of steady noise with this person's cross-spectrum (17 rows: 16 sites, then the shared signal).

    Inputs: model, person_mix, fft_length, sampling_rate_hz, random_generator.
    Output: 17 x (fft_length // 2 + 1) complex array; zero below 1 Hz and above the measured range (125 Hz).
    Assumptions: A28.
    """
    # Step 1: matrix square root of the cross-spectrum at every measured frequency.
    values, vectors = np.linalg.eigh(np.tensordot(person_mix, model["eeg_cross_spectra"], axes=1))
    roots = vectors * np.sqrt(np.clip(values, 0, None))[:, np.newaxis, :]
    # Step 2: white complex noise through the root of the nearest measured frequency.
    bin_freq_hz = np.fft.rfftfreq(fft_length, 1 / sampling_rate_hz)
    nearest = np.round(bin_freq_hz / float(model["eeg_frequency_step_hz"])).astype(int)
    white = random_generator.standard_normal((2, 17, len(bin_freq_hz)))
    white = (white[0] + 1j * white[1]) / np.sqrt(2)
    spectrum = np.zeros((17, len(bin_freq_hz)), dtype=complex)
    edges = np.searchsorted(nearest, np.arange(len(roots) + 1))
    for root, first, end in zip(roots, edges[:-1], edges[1:]):
        spectrum[:, first:end] = root @ white[:, first:end]
    spectrum[:, bin_freq_hz < 1] = 0
    return spectrum * np.sqrt(fft_length * sampling_rate_hz / 2)
