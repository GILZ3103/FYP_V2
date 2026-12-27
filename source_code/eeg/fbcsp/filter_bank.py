"""Causal FBCSP filter bank on the running EEG, then decoder windows (Flow 7.4, stage 4; REQ-M4-01..03).

Development check data only so far: the 9 bands are provisional (EEG-Q01 open).
"""

from typing import NamedTuple

import numpy as np

from source_code.common.bandpass_filter import apply_sos_causal, design_bandpass_sos
from source_code.common.sliding_windows import window_sample_count
from source_code.eeg.prefilter.artefact_flags import EegArtefactFlags
from source_code.eeg.prefilter.eeg_prefilter import filter_eeg_recording, prefilter_eeg_windows


class FilterBankWindows(NamedTuple):
    """Output of cut_filter_bank_windows.

    band_windows_uv: kept windows in µV, (n_windows, n_bands, n_channels, n_window_samples).
    window_end_times_s: end time in s of each kept window, (n_windows,).
    window_end_sample_indices: end sample index at eeg_sampling_rate_hz, (n_windows,).
    artefact_flags: EegArtefactFlags of every settled window, flagged ones included.
    """

    band_windows_uv: np.ndarray
    window_end_times_s: np.ndarray
    window_end_sample_indices: np.ndarray
    artefact_flags: EegArtefactFlags


def apply_filter_bank(referenced_chunk_uv, session_config, bank_states=None):
    """Run one chunk of pre-filtered EEG through every band, past samples only.

    Inputs: referenced_chunk_uv (n_channels, n_samples) µV, the running 4-40 Hz average-referenced signal;
    session_config (fbcsp_bands_freq_hz, fbcsp_filter_order, eeg_sampling_rate_hz); bank_states from the
    previous call, or None for the first chunk.
    Output: (band_chunk_uv (n_bands, n_channels, n_samples) µV, new bank_states list, one per band).
    Assumptions: A36, A37, A50.
    """
    # ASSUMPTION A50 → Documentation/ASSUMPTIONS.md#a50
    bands_freq_hz = session_config["fbcsp_bands_freq_hz"]
    bank_states = bank_states or [None] * len(bands_freq_hz)
    # Step 1: Flow 7.4, stage 4: one Butterworth band-pass per band, state carried between chunks.
    # → design_bandpass_sos, apply_sos_causal: source_code/common/bandpass_filter.py
    outputs = [
        apply_sos_causal(
            design_bandpass_sos(band_freq_hz, session_config["fbcsp_filter_order"],
                                session_config["eeg_sampling_rate_hz"]),
            referenced_chunk_uv, band_state,
        )
        for band_freq_hz, band_state in zip(bands_freq_hz, bank_states)
    ]
    return np.stack([band_uv for band_uv, _ in outputs]), [band_state for _, band_state in outputs]


def cut_filter_bank_windows(eeg_uv, sampling_rate_hz, session_config, signal_start_time_s=0.0):
    """Whole recording -> decoder windows per band: pre-filter, bank, cut, drop settling, flag.

    Inputs: eeg_uv (n_channels, n_samples) µV; sampling_rate_hz Hz (another rate than eeg_sampling_rate_hz is
    resampled first, offline only); session_config; signal_start_time_s s.
    Output: FilterBankWindows. Flagged windows are not returned (live: "no EEG decision").
    Assumptions: A22, A34, A35, A39, A40, A50.
    """
    # Step 1: Flow 7.3: causal windows, settling discard and artefact flags on the 4-40 Hz signals.
    # → prefilter_eeg_windows: source_code/eeg/prefilter/eeg_prefilter.py
    clean = prefilter_eeg_windows(eeg_uv, sampling_rate_hz, session_config, "decoder", signal_start_time_s)

    # Step 2: Flow 7.4, stage 4: bank on the running signal, before windowing.
    # → filter_eeg_recording: source_code/eeg/prefilter/eeg_prefilter.py
    referenced_uv = filter_eeg_recording(eeg_uv, sampling_rate_hz, session_config)[1]
    band_signal_uv = apply_filter_bank(referenced_uv, session_config)[0]

    # Step 3: cut the bank output at the same kept window ends.
    # → window_sample_count: source_code/common/sliding_windows.py
    window_samples = window_sample_count(session_config["eeg_window_length_s"],
                                         session_config["eeg_sampling_rate_hz"])
    band_windows_uv = np.empty((len(clean.window_end_sample_indices), *band_signal_uv.shape[:2], window_samples))
    for window_idx, end_sample in enumerate(clean.window_end_sample_indices):
        band_windows_uv[window_idx] = band_signal_uv[:, :, end_sample - window_samples:end_sample]
    return FilterBankWindows(band_windows_uv, clean.window_end_times_s, clean.window_end_sample_indices,
                             clean.artefact_flags)
