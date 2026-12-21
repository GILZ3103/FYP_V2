"""Simulated biceps / triceps EMG that carries fatigue (MASTERPLAN section 5, dataset 1).

Each movement phase adds a flat-band, random-phase noise burst on the active muscle (biceps in flexion,
triceps in extension) on top of a low noise floor. Fatigue compresses the burst spectrum
(both band edges × (1 - mdf_drop_fraction × F), so MNF/MDF fall) and raises its amplitude
(× (1 + rms_rise_fraction × F), so RMS rises). Synthesis only; no EMG processing here.

ASSUMPTION A27 → Documentation/ASSUMPTIONS.md#a27
ASSUMPTION A08 → Documentation/ASSUMPTIONS.md#a08
ASSUMPTION A07 → Documentation/ASSUMPTIONS.md#a07
ASSUMPTION A19 → Documentation/ASSUMPTIONS.md#a19
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from source_code.datasets.session_recording import BICEPS_CHANNEL_NAME, TRICEPS_CHANNEL_NAME
from source_code.datasets.simulator.fatigue_curve import ProtocolPhase, simulate_fatigue_curve

SIMULATED_EMG_CHANNEL_NAMES = (BICEPS_CHANNEL_NAME, TRICEPS_CHANNEL_NAME)
ACTIVE_CHANNEL_BY_MOVEMENT = {"flexion": BICEPS_CHANNEL_NAME, "extension": TRICEPS_CHANNEL_NAME}


def band_limited_noise_unit_rms(channel_count: int, sample_count: int, band_freq_hz: Sequence[float],
                                sampling_rate_hz: float, random_generator: np.random.Generator) -> np.ndarray:
    """Return random-phase noise with a flat power spectrum inside band_freq_hz, RMS 1 on every channel.

    Every FFT bin inside the band gets amplitude 1 and a random phase; all other bins are 0.
    The power spectrum is therefore known exactly (flat band, median frequency at the band
    centre), which keeps per-repetition spectral estimates steady (A27).

    Inputs:
        channel_count: number of independent channels.
        sample_count: samples per channel.
        band_freq_hz: [low, high] band in Hz (high at most sampling_rate_hz / 2).
        sampling_rate_hz: rate in Hz.
        random_generator: seeded numpy Generator.
    Output:
        channel_count x sample_count float64 array, RMS 1 per channel.
    Assumptions: A27.
    """
    # Step 1: unit-amplitude, random-phase spectrum inside the band.
    bin_freq_hz = np.fft.rfftfreq(sample_count, d=1.0 / sampling_rate_hz)
    in_band = (bin_freq_hz >= band_freq_hz[0]) & (bin_freq_hz <= band_freq_hz[1])
    if not np.any(in_band):
        raise ValueError(
            f"band {band_freq_hz} Hz holds no frequency bin for {sample_count} samples at {sampling_rate_hz} Hz"
        )
    spectrum = np.zeros((channel_count, bin_freq_hz.size), dtype=np.complex128)
    spectrum[:, in_band] = np.exp(2j * np.pi * random_generator.random((channel_count, int(np.sum(in_band)))))
    # Step 2: back to time and scale to unit RMS per channel.
    band_noise = np.fft.irfft(spectrum, n=sample_count, axis=1)
    return band_noise / np.sqrt(np.mean(band_noise ** 2, axis=1, keepdims=True))


def simulate_emg(protocol_phases: Sequence[ProtocolPhase], sample_count: int, emg_sampling_rate_hz: float,
                 simulator_config: Mapping[str, Any], random_generator: np.random.Generator) -> np.ndarray:
    """Return simulated EMG, rows in SIMULATED_EMG_CHANNEL_NAMES order (biceps, triceps), in microvolts.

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
    # Step 1: low noise floor on both muscles.
    emg_uv = simulator_config["emg_baseline_rms_uv"] * band_limited_noise_unit_rms(
        len(SIMULATED_EMG_CHANNEL_NAMES), sample_count, simulator_config["emg_baseline_band_freq_hz"],
        emg_sampling_rate_hz, random_generator,
    )

    # Step 2: true F at every EMG sample.
    fatigue_true = simulate_fatigue_curve(
        protocol_phases, np.arange(sample_count) / emg_sampling_rate_hz, simulator_config
    )

    # Step 3: one fatigue-shaped burst on the active muscle per movement phase (channel found by name).
    for protocol_phase in protocol_phases:
        if protocol_phase.movement_label not in ACTIVE_CHANNEL_BY_MOVEMENT:
            continue
        first_sample = round(protocol_phase.start_s * emg_sampling_rate_hz)
        end_sample = min(round((protocol_phase.start_s + protocol_phase.duration_s) * emg_sampling_rate_hz),
                         sample_count)
        channel_idx = SIMULATED_EMG_CHANNEL_NAMES.index(ACTIVE_CHANNEL_BY_MOVEMENT[protocol_phase.movement_label])
        emg_uv[channel_idx, first_sample:end_sample] += _fatigued_burst_uv(
            fatigue_true[first_sample:end_sample], emg_sampling_rate_hz, simulator_config, random_generator
        )
    return emg_uv


def _fatigued_burst_uv(fatigue_segment: np.ndarray, emg_sampling_rate_hz: float,
                       simulator_config: Mapping[str, Any], random_generator: np.random.Generator) -> np.ndarray:
    """Return one active-muscle burst whose spectrum and amplitude follow F.

    Inputs:
        fatigue_segment: true F at each sample of the phase.
        emg_sampling_rate_hz: EMG rate in Hz.
        simulator_config: dict from config/simulator.yaml.
        random_generator: seeded numpy Generator.
    Output:
        float64 array, same length as fatigue_segment, microvolts.
    Assumptions: A8, A27.
    """
    # ASSUMPTION A27 → Documentation/ASSUMPTIONS.md#a27
    # Step 1: spectral compression from the mean F of the phase (both band edges scale together).
    spectral_scale = 1.0 - simulator_config["mdf_drop_fraction"] * float(np.mean(fatigue_segment))
    burst_band_freq_hz = [edge_freq_hz * spectral_scale for edge_freq_hz in simulator_config["emg_active_band_freq_hz"]]
    burst_unit_rms = band_limited_noise_unit_rms(
        1, len(fatigue_segment), burst_band_freq_hz, emg_sampling_rate_hz, random_generator,
    )[0]
    # Step 2: amplitude rise sample by sample.
    amplitude_gain = 1.0 + simulator_config["rms_rise_fraction"] * fatigue_segment
    amplitude_uv = simulator_config["emg_active_rms_uv"] * amplitude_gain
    return burst_unit_rms * amplitude_uv
