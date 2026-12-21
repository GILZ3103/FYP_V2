"""Simulated 16-channel EEG with movement ERD (MASTERPLAN section 5, dataset 1).

Every channel = 1/f background + mu (~10 Hz) and beta (~20 Hz) rhythms. During movement the
rhythms are suppressed with a class-specific spatial weight per site (flexion and extension
patterns differ, both strongest at C3), and the suppression deepens with fatigue F.
Synthesis only; no EEG processing here.

ASSUMPTION A28 → Documentation/ASSUMPTIONS.md#a28
ASSUMPTION A08 → Documentation/ASSUMPTIONS.md#a08 (ERD grows with fatigue: project hypothesis)
ASSUMPTION A23 → Documentation/ASSUMPTIONS.md#a23
ASSUMPTION A25 → Documentation/ASSUMPTIONS.md#a25
ASSUMPTION A19 → Documentation/ASSUMPTIONS.md#a19
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from source_code.datasets.simulator.emg_simulator import band_limited_noise_unit_rms
from source_code.datasets.simulator.fatigue_curve import ProtocolPhase, phase_index_at_times, simulate_fatigue_curve

SPATIAL_WEIGHT_KEY_BY_MOVEMENT = {
    "flexion": "erd_spatial_weights_flexion",
    "extension": "erd_spatial_weights_extension",
}


def simulate_eeg(protocol_phases: Sequence[ProtocolPhase], sample_count: int, eeg_sampling_rate_hz: float,
                 eeg_channel_names: Sequence[str], simulator_config: Mapping[str, Any],
                 random_generator: np.random.Generator) -> np.ndarray:
    """Return simulated EEG, rows in eeg_channel_names order, in microvolts.

    Inputs:
        protocol_phases: the protocol, in time order, back to back.
        sample_count: samples per channel.
        eeg_sampling_rate_hz: EEG rate in Hz (session.yaml eeg_sampling_rate_hz).
        eeg_channel_names: site names from session.yaml (the 16 section-4 sites, in order).
        simulator_config: dict from config/simulator.yaml.
        random_generator: seeded numpy Generator.
    Output:
        len(eeg_channel_names) x sample_count float64 array, microvolts.
    Assumptions: A8, A19, A23, A25, A28.
    """
    channel_count = len(eeg_channel_names)

    # Step 1: 1/f background on every channel.
    background_uv = simulator_config["eeg_background_rms_uv"] * _pink_noise_unit_rms(
        channel_count, sample_count, random_generator
    )

    # Step 2: independent mu and beta rhythms on every channel.
    rhythm_uv = (
        simulator_config["mu_rhythm_rms_uv"] * band_limited_noise_unit_rms(
            channel_count, sample_count, simulator_config["mu_rhythm_band_freq_hz"], eeg_sampling_rate_hz,
            random_generator)
        + simulator_config["beta_rhythm_rms_uv"] * band_limited_noise_unit_rms(
            channel_count, sample_count, simulator_config["beta_rhythm_band_freq_hz"], eeg_sampling_rate_hz,
            random_generator)
    )

    # Step 3: suppress the rhythms during movement (ERD) and add the background.
    rhythm_gain = _erd_rhythm_gain(protocol_phases, sample_count, eeg_sampling_rate_hz, eeg_channel_names,
                                   simulator_config)
    return background_uv + rhythm_gain * rhythm_uv


def _erd_rhythm_gain(protocol_phases: Sequence[ProtocolPhase], sample_count: int, eeg_sampling_rate_hz: float,
                     eeg_channel_names: Sequence[str], simulator_config: Mapping[str, Any]) -> np.ndarray:
    """Return the rhythm amplitude gain per channel and sample: 1 at rest, lower during movement.

    gain = 1 - weight(site, class) × erd_depth_fraction × (1 + erd_fatigue_gain × F).

    Inputs: as simulate_eeg.
    Output: channels x samples float64 array in [0, 1].
    Assumptions: A8, A25, A28.
    """
    # ASSUMPTION A28 → Documentation/ASSUMPTIONS.md#a28
    # Step 1: the movement class and true F at every EEG sample.
    sample_time_s = np.arange(sample_count) / eeg_sampling_rate_hz
    movement_labels = np.array([protocol_phase.movement_label for protocol_phase in protocol_phases])
    movement_per_sample = movement_labels[phase_index_at_times(protocol_phases, sample_time_s)]
    fatigue_true = simulate_fatigue_curve(protocol_phases, sample_time_s, simulator_config)

    # Step 2: ERD depth grows with F (A8 hypothesis).
    # ASSUMPTION A08 → Documentation/ASSUMPTIONS.md#a08
    erd_depth = simulator_config["erd_depth_fraction"] * (1.0 + simulator_config["erd_fatigue_gain"] * fatigue_true)

    # Step 3: apply each class's spatial weights, looked up by site name (never by position).
    rhythm_gain = np.ones((len(eeg_channel_names), sample_count))
    for movement_label, weight_key in SPATIAL_WEIGHT_KEY_BY_MOVEMENT.items():
        in_movement = movement_per_sample == movement_label
        site_weights = np.array([simulator_config[weight_key][channel_name] for channel_name in eeg_channel_names])
        rhythm_gain[:, in_movement] = 1.0 - site_weights[:, np.newaxis] * erd_depth[np.newaxis, in_movement]
    return rhythm_gain


def _pink_noise_unit_rms(channel_count: int, sample_count: int, random_generator: np.random.Generator) -> np.ndarray:
    """Return 1/f (pink) noise with RMS 1 per channel: white noise with amplitude spectrum ∝ 1/sqrt(f).

    Inputs: channel_count, sample_count, random_generator (seeded numpy Generator).
    Output: channel_count x sample_count float64 array.
    Assumptions: A28.
    """
    # Step 1: white noise to the frequency domain; frequency-bin index is proportional to frequency.
    spectrum = np.fft.rfft(random_generator.standard_normal((channel_count, sample_count)), axis=1)
    frequency_bin_index = np.arange(spectrum.shape[1])
    # Step 2: remove DC and scale amplitude by 1/sqrt(f), so power falls as 1/f.
    spectrum[:, 0] = 0
    spectrum[:, 1:] /= np.sqrt(frequency_bin_index[1:])
    pink_noise = np.fft.irfft(spectrum, n=sample_count, axis=1)
    # Step 3: unit RMS per channel.
    return pink_noise / np.sqrt(np.mean(pink_noise ** 2, axis=1, keepdims=True))
