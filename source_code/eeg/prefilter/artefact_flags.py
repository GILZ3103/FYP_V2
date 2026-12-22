"""Window-level EEG artefact flags: flat channels and blink / jaw amplitude (Flow 7.3, stage 5)."""

from collections.abc import Mapping
from typing import Any, NamedTuple

import numpy as np


class EegArtefactFlags(NamedTuple):
    """Artefact masks for W windows and C channels.

    flat_channel_mask, amplitude_channel_mask: bool (W, C).
    window_is_flagged: bool (W,); True when any channel trips either rule.
    """

    flat_channel_mask: np.ndarray
    amplitude_channel_mask: np.ndarray
    window_is_flagged: np.ndarray


def flag_flat_channels(windows_uv: np.ndarray, flat_sd_uv: float) -> np.ndarray:
    """Mark channels whose standard deviation inside a window is below flat_sd_uv.

    Inputs:
        windows_uv: EEG windows in µV, shape (n_windows, n_channels, n_window_samples).
        flat_sd_uv: flat-channel limit in µV (eeg_flat_sd_uv); a SD equal to it is not flat.
    Output:
        bool array (n_windows, n_channels), True = flat.
    Assumptions: A6, A40.
    """
    # ASSUMPTION A40 → Documentation/ASSUMPTIONS.md#a40
    # Step 1: Flow 7.3, stage 5: population SD (ddof=0) per window and channel, strict "<".
    return windows_uv.std(axis=-1, ddof=0) < flat_sd_uv


def flag_amplitude_artefacts(windows_uv: np.ndarray, artefact_amplitude_uv: float) -> np.ndarray:
    """Mark channels whose peak |amplitude| inside a window exceeds artefact_amplitude_uv.

    Inputs:
        windows_uv: EEG windows in µV, shape (n_windows, n_channels, n_window_samples).
        artefact_amplitude_uv: blink / jaw limit in µV (eeg_artefact_amplitude_uv); a peak equal to it passes.
    Output:
        bool array (n_windows, n_channels), True = artefact.
    Assumptions: A6, A39.
    """
    # ASSUMPTION A39 → Documentation/ASSUMPTIONS.md#a39
    # Step 1: Flow 7.3, stage 5: peak absolute value per window and channel, strict ">".
    return np.abs(windows_uv).max(axis=-1) > artefact_amplitude_uv


def flag_eeg_artefact_windows(
    flat_check_windows_uv: np.ndarray,
    amplitude_check_windows_uv: np.ndarray,
    session_config: Mapping[str, Any],
) -> EegArtefactFlags:
    """Flag windows with a flat channel or a blink / jaw amplitude artefact.

    The flat rule reads the band-passed windows before CAR; the amplitude rule reads the
    windows after CAR (A39). The caller passes both.

    Inputs:
        flat_check_windows_uv: band-passed windows in µV before CAR, (n_windows, n_channels, n_window_samples).
        amplitude_check_windows_uv: windows in µV after CAR, same shape.
        session_config: dict with eeg_flat_sd_uv (µV) and eeg_artefact_amplitude_uv (µV).
    Output:
        EegArtefactFlags (flat mask, amplitude mask, window_is_flagged).
    Raises:
        ValueError unless both inputs are 3-D with the same shape.
    Assumptions: A6, A39, A40.
    """
    # ASSUMPTION A06 → Documentation/ASSUMPTIONS.md#a06
    # Step 1: both inputs must be 3-D and describe the same windows.
    if flat_check_windows_uv.ndim != 3 or flat_check_windows_uv.shape != amplitude_check_windows_uv.shape:
        raise ValueError(
            "both inputs must be 3-D (n_windows, n_channels, n_window_samples) with the same shape, got "
            f"{flat_check_windows_uv.shape} and {amplitude_check_windows_uv.shape}"
        )

    # Step 2: Flow 7.3, stage 5: apply each rule with its limit from config.
    flat_channel_mask = flag_flat_channels(flat_check_windows_uv, session_config["eeg_flat_sd_uv"])
    amplitude_channel_mask = flag_amplitude_artefacts(
        amplitude_check_windows_uv, session_config["eeg_artefact_amplitude_uv"]
    )

    # Step 3: a window is flagged when any channel trips either rule.
    window_is_flagged = (flat_channel_mask | amplitude_channel_mask).any(axis=-1)
    return EegArtefactFlags(flat_channel_mask, amplitude_channel_mask, window_is_flagged)
