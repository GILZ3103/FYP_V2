"""SessionRecording: the one data container every later stage reads (Flow 7.2, stage 7).

Holds one session: EEG and EMG (channels x samples, microvolts) at their native sampling
rates, channel names, event markers and, for the simulator only, the true fatigue curve F(t).
Saved and loaded as ONE .npz file (arrays + a JSON metadata string, no pickle).

Marker vocabulary (Marker.label); Marker.time_s is seconds from the recording start:
    rest, flexion, extension   cue; the class holds until the next cue (order rest, flexion, extension)
    fixation                   Biomed_SPC 2 s fixation (Class 0): NOT rest
    pause_noise                Biomed_SPC 1-2 s pause after a 3 s cue: flagged noise, neither rest nor movement
    error                      Kueper S96: orthosis torque error
    baseline_start             start of the baseline rest (MASTERPLAN section 11, step 2)
    calibration_start          start of the calibration trials (section 11, step 3)
    set_start, set_end         start / end of one set of repetitions (section 11, steps 4-5)
    borg:<integer>             Borg CR-10 rating (0-10) given at the end of a fatigue set
    recovery_rest_start        start of a recovery rest (section 11, step 5)
    recovery_test_start        start of a recovery test set (section 11, step 5)

ASSUMPTION A05 → Documentation/ASSUMPTIONS.md#a05 (EEG, EMG and markers share one clock)
ASSUMPTION A29 → Documentation/ASSUMPTIONS.md#a29 (native sampling rates kept, nothing resampled)
"""

import json
import math
import zipfile
from dataclasses import dataclass, field
from numbers import Real
from pathlib import Path
from typing import NamedTuple

import numpy as np

CUE_LABELS = ("rest", "flexion", "extension")
EVENT_LABELS = (
    "error", "baseline_start", "calibration_start", "set_start", "set_end",
    "recovery_rest_start", "recovery_test_start", "fixation", "pause_noise",
)
BORG_LABEL_PREFIX = "borg:"

# EMG channel names shared by the simulator and the dataset loaders.
BICEPS_CHANNEL_NAME = "biceps"
TRICEPS_CHANNEL_NAME = "triceps"


class Marker(NamedTuple):
    """One event: time_s (seconds from the recording start) and label (module vocabulary)."""

    time_s: float
    label: str


def borg_marker_label(borg_rating: int) -> str:
    """Return the marker label for a Borg CR-10 rating, e.g. 7 -> "borg:7".

    Inputs: borg_rating (integer Borg CR-10 rating).
    Output: the label string.
    Assumptions: A12.
    """
    return f"{BORG_LABEL_PREFIX}{int(borg_rating)}"


def is_valid_marker_label(label: object) -> bool:
    """Return True when label is in the marker vocabulary (module docstring).

    Inputs: label (any object).
    Output: True for a cue, an event label or "borg:<non-negative integer>".
    Assumptions: none.
    """
    # Step 1: only strings can be labels.
    if not isinstance(label, str):
        return False
    # Step 2: Borg labels carry a non-negative integer after the prefix.
    if label.startswith(BORG_LABEL_PREFIX):
        rating_text = label[len(BORG_LABEL_PREFIX):]
        return rating_text.isascii() and rating_text.isdigit()   # F1: ASCII digits only, any count
    # Step 3: everything else must be a cue or an event label.
    return label in CUE_LABELS or label in EVENT_LABELS


@dataclass(eq=False)
class SessionRecording:
    """One recorded or simulated session (Flow 7.2, stage 7).

    Fields:
        eeg_uv: EEG, channels x samples, microvolts.
        eeg_sampling_rate_hz: native EEG rate in Hz (any finite positive rate; A29).
        eeg_channel_names: one name per EEG row, in row order.
        emg_uv: EMG, channels x samples, microvolts (any channel count, e.g. 1 for Biomed_SPC).
        emg_sampling_rate_hz: native EMG rate in Hz.
        emg_channel_names: one name per EMG row, in row order.
        markers: list of Marker(time_s, label), time_s from the recording start.
        source: where the data came from, e.g. "simulator", "kueper", "lsl_replay".
        participant_code: coded ID (P01, P02, ...; SIM-<seed> for the simulator); never a real name.
        fatigue_true: simulator only, true F(t) in [0, 1] at fatigue_time_s.
        fatigue_time_s: simulator only, time base of fatigue_true in seconds.
        missing_eeg_channel_names: target sites the source does not have (Biomed_SPC).
    Raises ValueError from __post_init__ on any inconsistent field.
    Assumptions: A5, A29.
    """

    eeg_uv: np.ndarray
    eeg_sampling_rate_hz: float
    eeg_channel_names: list[str]
    emg_uv: np.ndarray
    emg_sampling_rate_hz: float
    emg_channel_names: list[str]
    markers: list[Marker]
    source: str
    participant_code: str
    fatigue_true: np.ndarray | None = None
    fatigue_time_s: np.ndarray | None = None
    missing_eeg_channel_names: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Validate and normalise every field (see class docstring); raise ValueError on the first problem.

        Assumptions: A5, A25, A26, A29.
        """
        # Step 1: each signal block is channels x samples with one unique name per row.
        self.eeg_sampling_rate_hz = _require_positive_rate(self.eeg_sampling_rate_hz, "eeg_sampling_rate_hz")
        self.emg_sampling_rate_hz = _require_positive_rate(self.emg_sampling_rate_hz, "emg_sampling_rate_hz")
        self.eeg_channel_names = _require_channel_names(self.eeg_uv, self.eeg_channel_names, "eeg")
        self.emg_channel_names = _require_channel_names(self.emg_uv, self.emg_channel_names, "emg")

        # Step 2: missing sites are names that are not also present.
        self.missing_eeg_channel_names = [str(channel_name) for channel_name in self.missing_eeg_channel_names]
        present_and_missing = set(self.missing_eeg_channel_names) & set(self.eeg_channel_names)
        if present_and_missing:
            raise ValueError(f"channels listed as missing but present: {sorted(present_and_missing)}")

        # Step 3: markers lie inside the recording and use the vocabulary.
        self.markers = [_require_marker(marker, self.duration_s) for marker in self.markers]

        # Step 4: the true fatigue curve comes with its time base, or not at all.
        _require_fatigue_curve(self.fatigue_true, self.fatigue_time_s)

    @property
    def duration_s(self) -> float:
        """Recording length in seconds: the longer of the EEG and EMG blocks (samples / native rate).

        Assumptions: A29.
        """
        return max(self.eeg_uv.shape[1] / self.eeg_sampling_rate_hz,
                   self.emg_uv.shape[1] / self.emg_sampling_rate_hz)


def save_session_recording(recording: SessionRecording, file_path: str | Path) -> None:
    """Write a SessionRecording to one .npz file (arrays + JSON metadata; no pickle).

    Inputs:
        recording: the SessionRecording to store.
        file_path: target path; written as given (numpy does not append a suffix).
    Output: None.
    Assumptions: A5, A29.
    """
    # Step 1: everything that is not an array goes into one JSON string.
    metadata = {
        "eeg_sampling_rate_hz": recording.eeg_sampling_rate_hz,
        "eeg_channel_names": recording.eeg_channel_names,
        "emg_sampling_rate_hz": recording.emg_sampling_rate_hz,
        "emg_channel_names": recording.emg_channel_names,
        "marker_labels": [marker.label for marker in recording.markers],
        "source": recording.source,
        "participant_code": recording.participant_code,
        "missing_eeg_channel_names": recording.missing_eeg_channel_names,
    }

    # Step 2: arrays are stored as they are (float64 marker times keep exact values).
    arrays = {
        "eeg_uv": recording.eeg_uv,
        "emg_uv": recording.emg_uv,
        "marker_time_s": np.array([marker.time_s for marker in recording.markers], dtype=np.float64),
        "metadata_json": np.array(json.dumps(metadata)),
    }
    if recording.fatigue_true is not None:
        arrays["fatigue_true"] = recording.fatigue_true
        arrays["fatigue_time_s"] = recording.fatigue_time_s

    # Step 3: write through an open file so the path is used exactly as given.
    with open(file_path, "wb") as output_file:
        np.savez(output_file, **arrays)


def load_session_recording(file_path: str | Path) -> SessionRecording:
    """Read a SessionRecording written by save_session_recording.

    Inputs: file_path (path to the .npz file).
    Output: the SessionRecording, validated again by __post_init__.
    Raises: ValueError naming the file and the problem (missing file, not a valid .npz, missing entry,
        unreadable metadata); FileNotFoundError is wrapped into the same message style (F2).
    Assumptions: A5, A29.
    """
    # Step 1: open without pickle; strings are stored as numpy unicode arrays. Name the file in every error (F2).
    file_name = Path(file_path).name
    try:
        stored_arrays = np.load(file_path, allow_pickle=False)
    except FileNotFoundError as error:
        raise ValueError(f"recording file {file_name!r} not found") from error
    except (zipfile.BadZipFile, OSError, ValueError, EOFError) as error:
        raise ValueError(f"recording file {file_name!r} is not a valid .npz file: {error}") from error
    if not isinstance(stored_arrays, np.lib.npyio.NpzFile):
        raise ValueError(f"recording file {file_name!r} is not a .npz archive")

    with stored_arrays:
        try:
            # Step 2: rebuild the markers and the dataclass.
            metadata = json.loads(str(stored_arrays["metadata_json"]))
            marker_time_s = stored_arrays["marker_time_s"]
            has_fatigue_curve = "fatigue_true" in stored_arrays.files
            return SessionRecording(
                eeg_uv=stored_arrays["eeg_uv"],
                eeg_sampling_rate_hz=metadata["eeg_sampling_rate_hz"],
                eeg_channel_names=metadata["eeg_channel_names"],
                emg_uv=stored_arrays["emg_uv"],
                emg_sampling_rate_hz=metadata["emg_sampling_rate_hz"],
                emg_channel_names=metadata["emg_channel_names"],
                markers=[Marker(float(time_s), label)
                         for time_s, label in zip(marker_time_s, metadata["marker_labels"], strict=True)],
                source=metadata["source"],
                participant_code=metadata["participant_code"],
                fatigue_true=stored_arrays["fatigue_true"] if has_fatigue_curve else None,
                fatigue_time_s=stored_arrays["fatigue_time_s"] if has_fatigue_curve else None,
                missing_eeg_channel_names=metadata["missing_eeg_channel_names"],
            )
        except KeyError as error:
            raise ValueError(f"recording file {file_name!r} is incomplete: missing entry {error}") from error
        except (json.JSONDecodeError, zipfile.BadZipFile, OSError) as error:
            raise ValueError(f"recording file {file_name!r} is corrupt: {error}") from error


def _require_positive_rate(sampling_rate_hz: object, field_name: str) -> float:
    """Return sampling_rate_hz as a float; raise ValueError unless it is a finite number > 0 (not bool).

    Inputs: sampling_rate_hz (rate in Hz), field_name (for the message).
    Output: the rate as float.
    Assumptions: A29 (any native rate is allowed).
    """
    is_number = isinstance(sampling_rate_hz, Real) and not isinstance(sampling_rate_hz, bool)
    if not is_number or not math.isfinite(sampling_rate_hz) or sampling_rate_hz <= 0:
        raise ValueError(f"{field_name} must be a finite number > 0 Hz, got {sampling_rate_hz!r}")
    return float(sampling_rate_hz)


def _require_channel_names(signal_uv: object, channel_names: object, block_name: str) -> list[str]:
    """Check a channels x samples array against its names; return the names as a list.

    Inputs: signal_uv (numpy array, microvolts), channel_names (sequence of str), block_name ("eeg"/"emg").
    Output: list of channel names.
    Assumptions: A25 (channels are found by name, so names must be unique).
    """
    # Step 1: the block is a 2-D numpy array.
    if not isinstance(signal_uv, np.ndarray) or signal_uv.ndim != 2:
        raise ValueError(f"{block_name}_uv must be a 2-D numpy array (channels x samples)")

    # Step 2: one unique string name per row.
    names = list(channel_names) if isinstance(channel_names, (list, tuple)) else None
    if names is None or not all(isinstance(channel_name, str) for channel_name in names):
        raise ValueError(f"{block_name}_channel_names must be a list of strings, got {channel_names!r}")
    if len(names) != signal_uv.shape[0]:
        raise ValueError(
            f"{block_name}_uv has {signal_uv.shape[0]} channels but {len(names)} channel names were given"
        )
    if len(set(names)) != len(names):
        raise ValueError(f"{block_name}_channel_names has duplicates: {names}")
    return names


def _require_marker(marker: object, duration_s: float) -> Marker:
    """Return marker as a Marker(float, str); raise ValueError if it is outside the recording or unknown.

    Inputs: marker (Marker or a (time_s, label) pair), duration_s (recording length in seconds).
    Output: the normalised Marker.
    Assumptions: A5.
    """
    # Step 1: accept a Marker or a plain (time_s, label) pair.
    time_s, label = marker
    # Step 2: the time is finite and inside [0, duration_s).
    if not isinstance(time_s, Real) or not math.isfinite(time_s) or not 0 <= time_s < duration_s:
        raise ValueError(f"marker {marker!r} lies outside the recording [0, {duration_s}) s")
    # Step 3: the label is in the vocabulary.
    if not is_valid_marker_label(label):
        raise ValueError(f"marker label {label!r} is not in the marker vocabulary")
    return Marker(float(time_s), label)


def _require_fatigue_curve(fatigue_true: object, fatigue_time_s: object) -> None:
    """Raise ValueError unless both are None, or both are equal-length 1-D arrays with F finite in [0, 1].

    Inputs: fatigue_true (true F), fatigue_time_s (its time base in seconds).
    Output: None.
    Assumptions: A26.
    """
    # Step 1: both absent is fine (all non-simulator data).
    if fatigue_true is None and fatigue_time_s is None:
        return
    # Step 2: both present, 1-D, same length.
    if not (isinstance(fatigue_true, np.ndarray) and isinstance(fatigue_time_s, np.ndarray)
            and fatigue_true.ndim == 1 and fatigue_true.shape == fatigue_time_s.shape):
        raise ValueError("fatigue_true and fatigue_time_s must both be given as 1-D arrays of the same length")
    # Step 3: F is a finite fraction.
    if not np.all(np.isfinite(fatigue_true)) or np.any(fatigue_true < 0) or np.any(fatigue_true > 1):
        raise ValueError("fatigue_true must be finite and within [0, 1]")
