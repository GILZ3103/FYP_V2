"""Kueper 2024 loader: one experimental run -> one SessionRecording (Flow 7.2, stages 1-7; REQ-M1-06).

Dataset: Kueper et al. 2024, https://doi.org/10.5281/zenodo.8345429 (8 healthy subjects, active
elbow orthosis, 15 flexions + 15 extensions per run). Layout read from its readme files:
    EEG/<code>/data/<date>_<code>_orthosisErrorIjcai_<run>.vhdr/.eeg/.vmrk
        BrainVision, LiveAmp64, 64 EEG + 3 accelerometer channels, 500 Hz, float32, microvolts.
        Channel names are upper case (CZ, CPZ); markers: S 1 = EMG start/stop trigger,
        S 64 = flexion start, S 32 = extension start, S 96 = error, S 48 / S 80 not used here.
    EMG/<code>/<date>_<code>_orthosisErrorIjcai_<run>.txt
        ANT eego mini, 1000 Hz, whitespace text, 10 columns per row: 8 bipolar EMG channels
        (1 R biceps, 2 R triceps lateral, 3 R triceps medial, 4 R finger flexor, 5-8 left arm),
        column 9 unused (all zero), column 10 the amplifier sample counter.
    The EEG and EMG file names carry different dates; the run name after the subject code matches.

Time alignment: EEG and EMG come from two amplifiers with separate clocks. The EEG file holds the
EMG start and stop triggers (two S 1 markers). EMG sample 0 is placed on the first S 1, and the EEG
is cropped to the span between the two S 1 markers, so t = 0 s is the EMG start for both signals.
Measured on all 77 runs with both triggers: the EEG span between the triggers is 3-12 ms longer than
the EMG file (median 9 ms, not growing with run length, so it is a trigger latency, not clock drift);
the data cannot tell whether those ms are lost at the start or the stop (see the M1 hand-off report).

ASSUMPTION A05 → Documentation/ASSUMPTIONS.md#a05 (one shared clock after alignment)
ASSUMPTION A29 → Documentation/ASSUMPTIONS.md#a29 (native 500 / 1000 Hz kept, nothing resampled)
ASSUMPTION A30 → Documentation/ASSUMPTIONS.md#a30 (EMG text values are volts; S 1 = EMG sample 0) - proposed
"""

import logging
import re
from pathlib import Path
from typing import Any, Mapping

import mne
import numpy as np

from source_code.common.config_loader import REPOSITORY_ROOT, require_min_emg_sampling_rate
from source_code.datasets.session_recording import (
    BICEPS_CHANNEL_NAME,
    TRICEPS_CHANNEL_NAME,
    Marker,
    SessionRecording,
)

logger = logging.getLogger(__name__)

DEFAULT_KUEPER_ROOT = REPOSITORY_ROOT / "recordings" / "public" / "kueper" / "extracted"
KUEPER_SOURCE_NAME = "kueper"

# Dataset facts from "EMG/readme EMG.txt" (fixed by the dataset, not tunable).
KUEPER_EMG_SAMPLING_RATE_HZ = 1000.0
KUEPER_EMG_COLUMN_COUNT = 10
KUEPER_EMG_BICEPS_COLUMN = 0           # channel 1: right M. biceps brachii
KUEPER_EMG_TRICEPS_COLUMN = 1          # channel 2: right M. triceps brachii, lateral head
KUEPER_EMG_SAMPLE_COUNTER_COLUMN = 9   # amplifier sample counter
MICROVOLTS_PER_VOLT = 1e6

# Marker descriptions as MNE reads them from the .vmrk file ("Stimulus/S 64").
KUEPER_SYNC_DESCRIPTION = "Stimulus/S  1"
KUEPER_MARKER_LABELS = {
    "Stimulus/S 64": "flexion",
    "Stimulus/S 32": "extension",
    "Stimulus/S 96": "error",
}

_DATE_PREFIX = re.compile(r"^\d+_")


def list_kueper_runs(subject: str | Path, dataset_root: str | Path = DEFAULT_KUEPER_ROOT) -> list[str]:
    """List the run names of one subject that have an EEG header, e.g. ["multi_set1", "multi_set10", ...].

    Inputs: subject (subject code such as "AA56D", or the path EEG/<code>), dataset_root (folder with EEG/, EMG/).
    Output: sorted run names (text after "orthosisErrorIjcai_" in the file name).
    Assumptions: none.
    """
    subject_code = Path(subject).name
    eeg_folder = Path(dataset_root) / "EEG" / subject_code / "data"
    return sorted(header_path.stem.split("orthosisErrorIjcai_", 1)[1] for header_path in eeg_folder.glob("*.vhdr"))


def load_kueper_subject(
    subject: str | Path,
    session_config: Mapping[str, Any],
    run_name: str,
    dataset_root: str | Path = DEFAULT_KUEPER_ROOT,
) -> SessionRecording:
    """Load one run of one Kueper subject as a time-aligned SessionRecording (Flow 7.2, stages 1-7).

    Inputs:
        subject: subject code ("AA56D") or a path ending in it; used as participant_code (pseudonymous).
        session_config: loaded config/session.yaml (eeg_channel_names, emg_min_sampling_rate_hz).
        run_name: e.g. "multi_set1" (see list_kueper_runs).
        dataset_root: folder holding EEG/ and EMG/.
    Output: SessionRecording with the 16 config sites (config order and spelling) at 500 Hz in microvolts,
        EMG ("biceps", "triceps") at 1000 Hz in microvolts, flexion / extension / error markers in seconds
        from the EMG start, source "kueper".
    Raises: FileNotFoundError (missing file), ValueError (missing site, sync triggers, bad EMG file),
        ConfigValidationError (EMG rate below the minimum).
    Assumptions: A5, A7, A25, A29, A30.
    """
    # Step 1: find the EEG header and the EMG text file of this run.
    subject_code = Path(subject).name
    eeg_header_path, emg_text_path = _find_run_files(Path(dataset_root), subject_code, run_name)

    # Step 2: Flow 7.2, stage 4: EMG rate check (A7).
    require_min_emg_sampling_rate(KUEPER_EMG_SAMPLING_RATE_HZ, session_config["emg_min_sampling_rate_hz"])

    # Step 3: read EEG lazily and locate the EMG start / stop triggers.
    raw_eeg = mne.io.read_raw_brainvision(eeg_header_path, preload=False, verbose="error")
    eeg_sampling_rate_hz = float(raw_eeg.info["sfreq"])
    sync_start_sample, sync_stop_sample = _find_sync_samples(raw_eeg, eeg_sampling_rate_hz)

    # Step 4: Flow 7.2, stage 3: pick the sites by name, cropped to the EMG span (A25, A29).
    eeg_uv, eeg_channel_names = _read_eeg_sites(
        raw_eeg, session_config["eeg_channel_names"], sync_start_sample, sync_stop_sample
    )

    # Step 5: biceps + triceps EMG, starting at the first trigger.
    emg_uv = _read_emg_biceps_triceps(emg_text_path)

    # Step 6: markers as seconds from the EMG start; triggers outside the span are dropped.
    markers = _read_markers(raw_eeg, eeg_sampling_rate_hz, sync_start_sample, sync_stop_sample)

    return SessionRecording(
        eeg_uv=eeg_uv,
        eeg_sampling_rate_hz=eeg_sampling_rate_hz,
        eeg_channel_names=eeg_channel_names,
        emg_uv=emg_uv,
        emg_sampling_rate_hz=KUEPER_EMG_SAMPLING_RATE_HZ,
        emg_channel_names=[BICEPS_CHANNEL_NAME, TRICEPS_CHANNEL_NAME],
        markers=markers,
        source=KUEPER_SOURCE_NAME,
        participant_code=subject_code,
    )


def _find_run_files(dataset_root: Path, subject_code: str, run_name: str) -> tuple[Path, Path]:
    """Return (EEG .vhdr path, EMG .txt path) of one run; the date prefixes of the two files may differ.

    Inputs: dataset_root (folder with EEG/, EMG/), subject_code ("AA56D"), run_name ("multi_set1").
    Output: the two file paths. Raises FileNotFoundError when either is missing (e.g. BY74D multi_set3 EMG).
    Assumptions: none.
    """
    # Step 1: the shared part of both file names.
    run_stem = f"{subject_code}_orthosisErrorIjcai_{run_name}"

    # Step 2: exactly one file of each kind must carry it after the date prefix.
    found_paths = []
    for folder, suffix in ((dataset_root / "EEG" / subject_code / "data", ".vhdr"),
                           (dataset_root / "EMG" / subject_code, ".txt")):
        matches = [file_path for file_path in folder.glob(f"*{suffix}")
                   if _DATE_PREFIX.sub("", file_path.stem) == run_stem]
        if len(matches) != 1:
            raise FileNotFoundError(f"expected one {suffix} file for {run_stem} in {folder}, found {len(matches)}")
        found_paths.append(matches[0])
    return found_paths[0], found_paths[1]


def _find_sync_samples(raw_eeg: mne.io.BaseRaw, eeg_sampling_rate_hz: float) -> tuple[int, int]:
    """Return the EEG sample indices of the EMG start and stop triggers (the two S 1 markers).

    Inputs: raw_eeg (MNE raw with annotations), eeg_sampling_rate_hz (Hz).
    Output: (start sample, stop sample). Raises ValueError unless exactly two triggers exist.
    Assumptions: A30 (the first S 1 marks EMG sample 0).
    """
    # ASSUMPTION A30 → Documentation/ASSUMPTIONS.md#a30
    sync_samples = [round(annotation["onset"] * eeg_sampling_rate_hz)
                    for annotation in raw_eeg.annotations if annotation["description"] == KUEPER_SYNC_DESCRIPTION]
    if len(sync_samples) != 2:
        raise ValueError(f"expected 2 EMG start/stop triggers (S 1) in the EEG markers, found {len(sync_samples)}; "
                         "EEG and EMG cannot be aligned for this run")
    return sync_samples[0], sync_samples[1]


def _read_eeg_sites(
    raw_eeg: mne.io.BaseRaw, target_channel_names: list[str], start_sample: int, stop_sample: int
) -> tuple[np.ndarray, list[str]]:
    """Select the target EEG sites by name (case-insensitive, reported) and return them in microvolts.

    Inputs: raw_eeg (MNE raw), target_channel_names (config eeg_channel_names, in config order),
        start_sample / stop_sample (EEG sample range to keep, stop excluded).
    Output: (channels x samples array in microvolts, names in config spelling and order).
        Raises ValueError listing every missing site, or when a name matches two file channels.
    Assumptions: A25 (by name, never by index), A29.
    """
    # ASSUMPTION A25 → Documentation/ASSUMPTIONS.md#a25
    # Step 1: index the file's names by their upper-case form; two names that collide are ambiguous.
    file_names_by_upper = {}
    for file_channel_name in raw_eeg.ch_names:
        if file_channel_name.upper() in file_names_by_upper:
            raise ValueError(f"EEG channels {file_names_by_upper[file_channel_name.upper()]!r} and "
                             f"{file_channel_name!r} differ only in case; cannot select by name")
        file_names_by_upper[file_channel_name.upper()] = file_channel_name

    # Step 2: every target site must be present.
    missing_sites = [site for site in target_channel_names if site.upper() not in file_names_by_upper]
    if missing_sites:
        raise ValueError(f"Kueper EEG file lacks the sites {missing_sites}")
    file_channel_names = [file_names_by_upper[site.upper()] for site in target_channel_names]

    # Step 3: report every spelling difference instead of renaming silently.
    renamed_pairs = [f"{file_name}->{site}" for file_name, site in zip(file_channel_names, target_channel_names)
                     if file_name != site]
    if renamed_pairs:
        logger.info("Kueper EEG channel names matched case-insensitively: %s", ", ".join(renamed_pairs))

    # Step 4: MNE returns volts in the order of picks; convert to microvolts.
    eeg_volts = raw_eeg.get_data(picks=file_channel_names, start=start_sample, stop=stop_sample)
    return eeg_volts * MICROVOLTS_PER_VOLT, list(target_channel_names)


def _read_emg_biceps_triceps(emg_text_path: Path) -> np.ndarray:
    """Read the right biceps and right triceps (lateral head) columns of an EMG text file, in microvolts.

    Inputs: emg_text_path (10-column eego text file, 1000 Hz).
    Output: 2 x samples array (biceps, triceps) in microvolts.
        Raises ValueError on a wrong column count or a gap in the sample counter (dropped samples).
    Assumptions: A30 (file values are volts).
    """
    # ASSUMPTION A30 → Documentation/ASSUMPTIONS.md#a30
    # Step 1: check the column count on the first row, then read only the needed columns.
    with open(emg_text_path, encoding="ascii") as emg_file:
        column_count = len(emg_file.readline().split())
    if column_count != KUEPER_EMG_COLUMN_COUNT:
        raise ValueError(f"{emg_text_path.name}: expected {KUEPER_EMG_COLUMN_COUNT} columns, found {column_count}")
    emg_columns = np.loadtxt(
        emg_text_path,
        usecols=(KUEPER_EMG_BICEPS_COLUMN, KUEPER_EMG_TRICEPS_COLUMN, KUEPER_EMG_SAMPLE_COUNTER_COLUMN),
        ndmin=2,
    )

    # Step 2: a contiguous counter proves no sample was dropped (alignment depends on it).
    if np.any(np.diff(emg_columns[:, 2]) != 1):
        raise ValueError(f"{emg_text_path.name}: EMG sample counter has gaps; samples were dropped")

    # Step 3: rows -> channels x samples, volts -> microvolts.
    return emg_columns[:, :2].T * MICROVOLTS_PER_VOLT


def _read_markers(
    raw_eeg: mne.io.BaseRaw, eeg_sampling_rate_hz: float, start_sample: int, stop_sample: int
) -> list[Marker]:
    """Map S 64 / S 32 / S 96 to flexion / extension / error, timed in seconds from the EMG start.

    Inputs: raw_eeg (MNE raw with annotations), eeg_sampling_rate_hz (Hz), start_sample / stop_sample
        (EEG span kept, stop excluded).
    Output: markers inside the span, in time order.
    Assumptions: A5.
    """
    markers = []
    for annotation in raw_eeg.annotations:
        label = KUEPER_MARKER_LABELS.get(annotation["description"])
        marker_sample = round(annotation["onset"] * eeg_sampling_rate_hz)
        if label is not None and start_sample <= marker_sample < stop_sample:
            markers.append(Marker((marker_sample - start_sample) / eeg_sampling_rate_hz, label))
    return markers
