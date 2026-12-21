"""Biomed_SPC loader: one run of one subject -> one SessionRecording (Flow 7.2, stages 1-7; REQ-M1-07).

Dataset: Galdieri et al., "Biomed_SPC: Measuring SMR during Active and Resistive Movement" (Mendeley Data,
CC BY 4.0; 9 subjects S01-S09, 16 runs each). Layout read from README.txt and data_dictionary.xlsx:
    Dataset/S0x/S0x_EEG_<run>.csv   header Time, 28 named EEG sites, EOG1-4, AccX-Z, Class; 250 Hz
    Dataset/S0x/S0x_EMG_<run>.csv   header Time, EMG1-64 (1-32 = biceps grid), AUX, QUAT, CTRL, Class; 2000 Hz
    Class: -1 = lead-in before the first trial (7-47 s typically; the ONLY rest in the files), 0 = 2 s fixation
    (NOT rest), 1 = flexion, 2 = extension. The 3 s cue and the 1-2 s pause that follows it both carry the
    movement class; the pause is flagged noise with a pause_noise marker at cue start + 3.0 s.
    The Time column is chunk-stamped (~89 % of rows repeat a timestamp), so it is NOT used: every marker
    is placed by row index (sample index / sampling rate).
Not in this dataset: triceps (the recording has none, so it is left out of the EMG channels), EEG sites
other than the 28 named ones.

Alignment: the two files are aligned at the first Class change (first row where Class leaves -1) of each file,
the earlier-starting side is cropped; EMG stays at 2000 Hz and EEG at 250 Hz. A residual EEG/EMG offset of
a few ms is a logged limitation (Time-based vs row-based markers differ by -7..+24 ms).
Observed S04 run 01: lead-in is 118.6 s (EEG) / 120.0 s (EMG), both files agree; it loads like any other run.

ASSUMPTION A05 -> Documentation/ASSUMPTIONS.md#a05 (EEG and EMG share one clock; here shared through the first Class change)
ASSUMPTION A29 -> Documentation/ASSUMPTIONS.md#a29 (native 250 / 2000 Hz kept, nothing resampled)
ASSUMPTION A31 -> Documentation/ASSUMPTIONS.md#a31 (EMG: unverified file units, scale 1; the file says mV but values are integer counts) - proposed
ASSUMPTION A32 -> Documentation/ASSUMPTIONS.md#a32 (lead-in = only rest; fixation is not rest; pause = pause_noise; movement/rest windows for M5 come from the signal) - proposed
ASSUMPTION A33 -> Documentation/ASSUMPTIONS.md#a33 (markers by row index; EEG/EMG aligned at the first Class change) - proposed
"""

from pathlib import Path
from typing import Any, Mapping

import numpy as np

from source_code.common.config_loader import REPOSITORY_ROOT, require_min_emg_sampling_rate
from source_code.datasets.session_recording import (
    BICEPS_CHANNEL_NAME,
    Marker,
    SessionRecording,
)

DEFAULT_BIOMED_SPC_ROOT = REPOSITORY_ROOT / "recordings" / "public" / "biomed_spc" / "Dataset"
BIOMED_SPC_SOURCE_NAME = "biomed_spc"

# Dataset facts from README.txt (fixed by the dataset, not tunable).
BIOMED_SPC_EEG_SAMPLING_RATE_HZ = 250.0
BIOMED_SPC_EMG_SAMPLING_RATE_HZ = 2000.0
BICEPS_GRID_COLUMN_NAMES = [f"EMG{grid_index}" for grid_index in range(1, 33)]   # EMG1-32 = biceps grid
EMG_UV_PER_FILE_UNIT = 1.0   # ASSUMPTION A31 -> Documentation/ASSUMPTIONS.md#a31 (unverified file units, scale 1)
CLASS_COLUMN_NAME = "Class"
TIME_COLUMN_NAME = "Time"
LEAD_IN_CLASS = -1   # Class -1 = lead-in before the first trial (the only rest)
CLASS_MARKER_LABELS = {0: "fixation", 1: "flexion", 2: "extension"}   # ASSUMPTION A32: fixation is NOT rest
# Protocol constant (README: 3 s cue, then a 1-2 s pause): the pause starts this long after the cue start.
# ASSUMPTION A32 -> Documentation/ASSUMPTIONS.md#a32
CUE_DURATION_S = 3.0


def load_biomed_spc_run(
    subject: str,
    session_config: Mapping[str, Any],
    run_index: int,
    dataset_root: str | Path = DEFAULT_BIOMED_SPC_ROOT,
) -> SessionRecording:
    """Load one run of one Biomed_SPC subject as a time-aligned SessionRecording (Flow 7.2, stages 1-7).

    Inputs:
        subject: subject code "S01".."S09"; used as participant_code (pseudonymous).
        session_config: loaded config/session.yaml (eeg_channel_names, emg_min_sampling_rate_hz).
        run_index: run number 1..16 (README run table: active / resistive, with or without SMR).
        dataset_root: folder holding S01/ ... S09/.
    Output: SessionRecording with the config sites that exist in the file (config order and spelling;
        absent ones listed in missing_eeg_channel_names) at 250 Hz, one EMG channel "biceps"
        (mean of the 32-electrode grid) at 2000 Hz, rest (lead-in) / fixation / flexion / extension / pause_noise markers in seconds from
        the common start, source "biomed_spc".
    Raises: FileNotFoundError (missing file), ValueError (no overlap, EMG grid missing),
        ConfigValidationError (EMG rate below the minimum).
    Assumptions: A5, A25, A29, A31, A32, A33.
    """
    # Step 1: Flow 7.2, stage 4: EMG rate check (A7).
    require_min_emg_sampling_rate(BIOMED_SPC_EMG_SAMPLING_RATE_HZ, session_config["emg_min_sampling_rate_hz"])

    # Step 2: read only the needed columns of both files.
    run_text = f"{run_index:02d}"
    subject_folder = Path(dataset_root) / subject
    eeg_columns, eeg_present_sites, missing_sites = _read_columns(
        subject_folder / f"{subject}_EEG_{run_text}.csv", session_config["eeg_channel_names"], allow_missing=True
    )
    emg_columns, _, _ = _read_columns(
        subject_folder / f"{subject}_EMG_{run_text}.csv", BICEPS_GRID_COLUMN_NAMES, allow_missing=False
    )

    # Step 3: Flow 7.2, stage 5: align both files at their first Class change (A5, A33).
    eeg_columns, emg_columns = _align_at_first_class_change(eeg_columns, emg_columns)

    # Step 4: signals as channels x samples; EEG is already µV (data dictionary); biceps = grid mean (A31).
    eeg_uv = eeg_columns["signal"].T
    emg_uv = emg_columns["signal"].mean(axis=1, keepdims=True).T * EMG_UV_PER_FILE_UNIT

    # Step 5: markers from the EEG Class column, placed by row index (A32, A33).
    markers = _markers_from_class(eeg_columns["class"], BIOMED_SPC_EEG_SAMPLING_RATE_HZ)

    return SessionRecording(
        eeg_uv=eeg_uv,
        eeg_sampling_rate_hz=BIOMED_SPC_EEG_SAMPLING_RATE_HZ,
        eeg_channel_names=eeg_present_sites,
        emg_uv=emg_uv,
        emg_sampling_rate_hz=BIOMED_SPC_EMG_SAMPLING_RATE_HZ,
        emg_channel_names=[BICEPS_CHANNEL_NAME],
        markers=markers,
        source=BIOMED_SPC_SOURCE_NAME,
        participant_code=subject,
        missing_eeg_channel_names=missing_sites,
    )


def _read_columns(
    csv_path: Path, wanted_names: list[str], allow_missing: bool
) -> tuple[dict[str, np.ndarray], list[str], list[str]]:
    """Read Time, the wanted channels (by header name) and Class from one csv file.

    Inputs: csv_path (Biomed_SPC EEG or EMG csv), wanted_names (header names, in the wanted order),
        allow_missing (True: absent names are returned as missing; False: they raise).
    Output: ({"time_s", "signal" (samples x present channels), "class"}, present names, missing names).
        Raises FileNotFoundError, or ValueError when a name is absent and allow_missing is False.
    Assumptions: A25 (by name, never by index).
    """
    # ASSUMPTION A25 -> Documentation/ASSUMPTIONS.md#a25
    # Step 1: header -> column positions by name.
    with open(csv_path, encoding="utf-8") as csv_file:
        header_names = csv_file.readline().strip().split(",")
    present_names = [name for name in wanted_names if name in header_names]
    missing_names = [name for name in wanted_names if name not in header_names]
    if missing_names and not allow_missing:
        raise ValueError(f"{csv_path.name} lacks the columns {missing_names}")

    # Step 2: one pass over the file, only Time, the channels and Class.
    column_positions = [header_names.index(name) for name in [TIME_COLUMN_NAME, *present_names, CLASS_COLUMN_NAME]]
    values = np.loadtxt(csv_path, delimiter=",", skiprows=1, usecols=column_positions, ndmin=2)
    columns = {"time_s": values[:, 0], "signal": values[:, 1:-1], "class": values[:, -1].astype(int)}
    return columns, present_names, missing_names


def _first_trial_sample(class_values: np.ndarray, file_label: str) -> int:
    """Return the row index where Class first leaves -1 (the first Class change).

    Inputs: class_values (Class per row), file_label (for the message).
    Output: row index; raises ValueError when Class never leaves -1.
    Assumptions: A33.
    """
    trial_rows = np.flatnonzero(class_values != LEAD_IN_CLASS)
    if trial_rows.size == 0:
        raise ValueError(f"{file_label}: Class never leaves {LEAD_IN_CLASS}, no trial to align on")
    return int(trial_rows[0])


def _align_at_first_class_change(
    eeg_columns: dict[str, np.ndarray], emg_columns: dict[str, np.ndarray]
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Crop the longer lead-in so the first Class change falls on the same instant in both files.

    Inputs: eeg_columns / emg_columns (dicts from _read_columns; rows are samples at 250 / 2000 Hz).
    Output: both dicts cropped. The side whose first change comes later (in seconds from its own start)
        loses that many seconds from its start (EEG: rounded to a whole 4 ms sample).
        Raises ValueError when a file has no Class change.
    Assumptions: A05, A33 (row index / rate, never the chunk-stamped Time column).
    """
    # ASSUMPTION A33 -> Documentation/ASSUMPTIONS.md#a33
    # Step 1: first Class change of each file, in seconds from the file start.
    eeg_change_s = _first_trial_sample(eeg_columns["class"], "EEG file") / BIOMED_SPC_EEG_SAMPLING_RATE_HZ
    emg_change_s = _first_trial_sample(emg_columns["class"], "EMG file") / BIOMED_SPC_EMG_SAMPLING_RATE_HZ

    # Step 2: drop the extra lead-in from the file whose change comes later.
    offset_s = emg_change_s - eeg_change_s
    eeg_first_sample = round(-offset_s * BIOMED_SPC_EEG_SAMPLING_RATE_HZ) if offset_s < 0 else 0
    emg_first_sample = round(offset_s * BIOMED_SPC_EMG_SAMPLING_RATE_HZ) if offset_s > 0 else 0
    return ({key: values[eeg_first_sample:] for key, values in eeg_columns.items()},
            {key: values[emg_first_sample:] for key, values in emg_columns.items()})


def _markers_from_class(class_values: np.ndarray, sampling_rate_hz: float) -> list[Marker]:
    """Markers from the Class column, placed by row index / rate.

    Rules (A32): a lead-in at the start (Class -1) gives "rest" at its start (the only rest); Class 0 gives
    "fixation" (not rest); Class 1 / 2 give "flexion" / "extension" and a "pause_noise" marker CUE_DURATION_S
    later, when the segment lasts that long. A later Class -1 gives nothing; an unknown Class raises.

    Inputs: class_values (Class per EEG row), sampling_rate_hz (EEG rate in Hz).
    Output: markers in seconds from the first row, in time order.
    Assumptions: A32, A33.
    """
    # ASSUMPTION A32 -> Documentation/ASSUMPTIONS.md#a32
    # Step 1: segment starts and ends (row indices).
    segment_starts = np.concatenate([[0], np.flatnonzero(np.diff(class_values) != 0) + 1])
    segment_ends = np.append(segment_starts[1:], class_values.size)

    # Step 2: one marker per segment, plus pause_noise inside movement segments.
    markers = []
    for start_sample, end_sample in zip(segment_starts, segment_ends):
        class_value = int(class_values[start_sample])
        start_s = start_sample / sampling_rate_hz
        if class_value == LEAD_IN_CLASS:
            if start_sample == 0:
                markers.append(Marker(start_s, "rest"))
            continue
        if class_value not in CLASS_MARKER_LABELS:
            raise ValueError(f"unknown Class value {class_value} at row {start_sample}")
        markers.append(Marker(start_s, CLASS_MARKER_LABELS[class_value]))
        if class_value in (1, 2) and start_s + CUE_DURATION_S < end_sample / sampling_rate_hz:
            markers.append(Marker(start_s + CUE_DURATION_S, "pause_noise"))
    return markers
