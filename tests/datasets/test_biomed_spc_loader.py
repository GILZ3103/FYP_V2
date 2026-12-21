"""Unit tests for source_code/datasets/biomed_spc_loader.py (REQ-M1-07).

Flow 7.2, stages 1-7: a tiny run in the real Biomed_SPC csv format checks selection by name, the grid
average, alignment at the first Class change and the Class markers (by row index) without the real data; one smoke test loads
S01 run 01 when recordings/public/biomed_spc exists. Fixture and smoke results are development checks.
"""

import numpy as np
import pytest

from source_code.common.config_loader import ConfigValidationError, load_session_config
from source_code.datasets.biomed_spc_loader import DEFAULT_BIOMED_SPC_ROOT, load_biomed_spc_run

SUBJECT = "S99"
EEG_START_S = 1000.0
EMG_LEAD_S = 0.5            # EMG file starts this long before the EEG file
EEG_RATE_HZ = 250
EMG_RATE_HZ = 2000
DURATION_S = 10
# Scrambled file order with two distractors; value of channel k is k + 1.
EEG_FILE_SITES = ["F3", "CP4", "CP2", "CPz", "CP1", "CP3", "C6", "C4", "C2", "Cz",
                  "C1", "C3", "C5", "FC4", "FC2", "FC1", "FC3", "Fz"]
# (start s from EEG start, Class): -1 until 1 s, rest 1-3, flexion 3-7, rest 7-9, extension 9-10.
CLASS_CHANGES = [(0, -1), (1, 0), (3, 1), (7, 0), (9, 2)]


def class_at(eeg_time_s):
    """Class value at times in seconds from the EEG start (CLASS_CHANGES)."""
    class_per_sample = np.full(np.shape(eeg_time_s), -1)
    for start_s, class_value in CLASS_CHANGES:
        class_per_sample[eeg_time_s >= start_s] = class_value
    return class_per_sample


def write_run(dataset_root, eeg_sites=EEG_FILE_SITES, emg_lead_s=EMG_LEAD_S, emg_class=True):
    """Write S99 run 01 EEG and EMG csv files; EMG1..EMG32 hold 1..32, EMG33 (spinal distractor) holds 1000.

    The EMG file starts emg_lead_s before the EEG file (negative: after). Its Time column is chunk-stamped
    (1 s steps, like the real files) so any use of it would misplace the markers. emg_class False writes Class -1 only.
    """
    subject_folder = dataset_root / SUBJECT
    subject_folder.mkdir(parents=True)

    eeg_index = np.arange(DURATION_S * EEG_RATE_HZ)
    eeg_rows = np.column_stack([EEG_START_S + eeg_index / EEG_RATE_HZ,
                                *[np.full(eeg_index.size, k + 1.0) for k in range(len(eeg_sites))],
                                class_at(eeg_index / EEG_RATE_HZ)])
    np.savetxt(subject_folder / f"{SUBJECT}_EEG_01.csv", eeg_rows, delimiter=",", comments="",
               header=",".join(["Time", *eeg_sites, "Class"]))

    emg_index = np.arange(round((DURATION_S + emg_lead_s) * EMG_RATE_HZ))
    emg_eeg_time_s = emg_index / EMG_RATE_HZ - emg_lead_s          # same instants on the EEG time axis
    emg_class_values = class_at(emg_eeg_time_s) if emg_class else np.full(emg_index.size, -1)
    emg_rows = np.column_stack([EEG_START_S + np.floor(emg_index / EMG_RATE_HZ),
                                *[np.full(emg_index.size, float(k)) for k in range(1, 33)],
                                np.full(emg_index.size, 1000.0), emg_class_values])
    np.savetxt(subject_folder / f"{SUBJECT}_EMG_01.csv", emg_rows, delimiter=",", comments="",
               header=",".join(["Time", *[f"EMG{k}" for k in range(1, 34)], "Class"]))


def _approx_markers(expected):
    """(label, time_s) pairs compared with a time tolerance."""
    return [(label, pytest.approx(time_s)) for label, time_s in expected]


@pytest.fixture
def session_config():
    """The project config (16 sites, EMG minimum 1000 Hz)."""
    return load_session_config()


def test_sites_by_name_grid_average_and_alignment(tmp_path, session_config):
    """REQ-M1-07, A25, A33: sites by name in config order; biceps = grid mean; triceps absent; EMG lead cropped at the first Class change."""
    write_run(tmp_path)
    recording = load_biomed_spc_run(SUBJECT, session_config, 1, dataset_root=tmp_path)

    assert recording.eeg_channel_names == session_config["eeg_channel_names"]
    expected_values = [EEG_FILE_SITES.index(site) + 1.0 for site in session_config["eeg_channel_names"]]
    assert np.allclose(recording.eeg_uv[:, 0], expected_values)
    assert recording.missing_eeg_channel_names == []
    assert recording.emg_channel_names == ["biceps"]
    assert np.allclose(recording.emg_uv, 16.5)            # mean of 1..32, spinal channel excluded
    assert recording.eeg_sampling_rate_hz == EEG_RATE_HZ and recording.emg_sampling_rate_hz == EMG_RATE_HZ
    assert recording.eeg_uv.shape[1] == DURATION_S * EEG_RATE_HZ
    assert recording.emg_uv.shape[1] == DURATION_S * EMG_RATE_HZ
    assert recording.participant_code == SUBJECT and recording.source == "biomed_spc"


def test_markers_by_row_with_lead_in_fixation_and_pause_noise(tmp_path, session_config):
    """REQ-M1-07, A32/A33 (D3, D4): rest only for the lead-in, fixation is its own label, pause_noise at cue + 3.0 s."""
    write_run(tmp_path)
    recording = load_biomed_spc_run(SUBJECT, session_config, 1, dataset_root=tmp_path)

    # Class: -1 0-1 s, 0 1-3, flexion 3-7 (pause from 6.0), 0 7-9, extension 9-10 (1 s: no pause_noise).
    assert [(marker.label, marker.time_s) for marker in recording.markers] == _approx_markers([
        ("rest", 0.0), ("fixation", 1.0), ("flexion", 3.0), ("pause_noise", 6.0), ("fixation", 7.0),
        ("extension", 9.0)])
    assert [marker.label for marker in recording.markers].count("rest") == 1


def test_eeg_crop_when_emg_lead_in_is_shorter(tmp_path, session_config):
    """D3: the EMG file starts 0.5 s after the EEG file: the EEG loses 0.5 s, markers stay on the first Class change."""
    write_run(tmp_path, emg_lead_s=-EMG_LEAD_S)
    recording = load_biomed_spc_run(SUBJECT, session_config, 1, dataset_root=tmp_path)

    assert recording.eeg_uv.shape[1] == (DURATION_S - EMG_LEAD_S) * EEG_RATE_HZ
    assert recording.emg_uv.shape[1] == (DURATION_S - EMG_LEAD_S) * EMG_RATE_HZ
    assert [marker.label for marker in recording.markers][:2] == ["rest", "fixation"]
    assert recording.markers[1].time_s == pytest.approx(1.0 - EMG_LEAD_S)   # first change, 0.5 s into the lead-in


def test_class_never_leaving_lead_in_is_rejected(tmp_path, session_config):
    """D4e: a file whose Class stays -1 raises a clear ValueError instead of emitting nonsense."""
    write_run(tmp_path, emg_class=False)
    with pytest.raises(ValueError, match="EMG file: Class never leaves"):
        load_biomed_spc_run(SUBJECT, session_config, 1, dataset_root=tmp_path)


def test_missing_site_is_listed_not_fatal(tmp_path, session_config):
    """Sponsor choice: absent target sites are listed and the present ones returned."""
    write_run(tmp_path, eeg_sites=[site for site in EEG_FILE_SITES if site != "C3"])
    recording = load_biomed_spc_run(SUBJECT, session_config, 1, dataset_root=tmp_path)

    assert recording.missing_eeg_channel_names == ["C3"]
    assert "C3" not in recording.eeg_channel_names and recording.eeg_uv.shape[0] == 15


def test_emg_rate_below_minimum_is_rejected(tmp_path, session_config):
    """A7: a config minimum above the dataset's 2000 Hz EMG rate is rejected before any file is read."""
    with pytest.raises(ConfigValidationError):
        load_biomed_spc_run(SUBJECT, {**session_config, "emg_min_sampling_rate_hz": 2500}, 1, dataset_root=tmp_path)


@pytest.mark.skipif(not (DEFAULT_BIOMED_SPC_ROOT / "S01" / "S01_EEG_01.csv").exists(),
                    reason="Biomed_SPC data not present")
def test_real_s01_run01_development_check(session_config):
    """Development check (proves the code, not the method): S01 run 01 loads with all 16 sites and labelled trials."""
    recording = load_biomed_spc_run("S01", session_config, 1)

    assert recording.eeg_channel_names == session_config["eeg_channel_names"]
    assert recording.missing_eeg_channel_names == []
    labels = [marker.label for marker in recording.markers]
    assert labels.count("flexion") == labels.count("extension") > 0
    assert labels.count("rest") == 1 and labels.count("pause_noise") == labels.count("flexion") + labels.count("extension")
    assert recording.emg_uv.shape[0] == 1
