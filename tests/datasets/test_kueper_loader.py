"""Unit tests for source_code/datasets/kueper_loader.py (REQ-M1-06).

Flow 7.2, stages 1-7: a tiny run written in the real Kueper file format (BrainVision EEG + eego
EMG text) checks selection by name, markers, EMG columns and alignment without the real data;
one smoke test loads a real run when recordings/public/kueper/extracted exists.
"""

import collections

import numpy as np
import pytest

from source_code.common.config_loader import ConfigValidationError, load_session_config
from source_code.datasets.kueper_loader import DEFAULT_KUEPER_ROOT, list_kueper_runs, load_kueper_subject

SUBJECT_CODE = "ZZ00D"
RUN_NAME = "multi_set1"
FIXTURE_EEG_RATE_HZ = 500
FIXTURE_EEG_SAMPLE_COUNT = 800
FIXTURE_EMG_SAMPLE_COUNT = 1000
# File channel order is scrambled and upper case; the distractor must never be picked.
FIXTURE_FILE_CHANNELS = ["FP1", "CP4", "CP2", "CPZ", "CP1", "CP3", "C6", "C4", "C2", "CZ",
                         "C1", "C3", "C5", "FC4", "FC2", "FC1", "FC3", "x_dir"]
# (1-based vmrk position, description); S  1 at 101 and 601 are the EMG start / stop triggers.
FIXTURE_MARKERS = [(51, "S 64"), (101, "S  1"), (201, "S 64"), (301, "S 32"), (351, "S 96"),
                   (360, "S 48"), (601, "S  1"), (700, "S 32")]


def write_kueper_run(dataset_root, file_channels=FIXTURE_FILE_CHANNELS, markers=FIXTURE_MARKERS,
                     emg_counter_gap=False):
    """Write one run in the Kueper layout under dataset_root; EEG channel k holds the constant k (microvolts)."""
    # Step 1: BrainVision header (dates differ between EEG and EMG names, as in the dataset).
    eeg_folder = dataset_root / "EEG" / SUBJECT_CODE / "data"
    emg_folder = dataset_root / "EMG" / SUBJECT_CODE
    eeg_folder.mkdir(parents=True)
    emg_folder.mkdir(parents=True)
    stem = f"20230427_{SUBJECT_CODE}_orthosisErrorIjcai_{RUN_NAME}"
    channel_lines = "\n".join(f"Ch{index + 1}={name},,1,µV" for index, name in enumerate(file_channels))
    (eeg_folder / f"{stem}.vhdr").write_text(
        "Brain Vision Data Exchange Header File Version 1.0\n[Common Infos]\nCodepage=UTF-8\n"
        f"DataFile={stem}.eeg\nMarkerFile={stem}.vmrk\nDataFormat=BINARY\nDataOrientation=MULTIPLEXED\n"
        f"NumberOfChannels={len(file_channels)}\nSamplingInterval={1e6 / FIXTURE_EEG_RATE_HZ:.0f}\n"
        f"[Binary Infos]\nBinaryFormat=IEEE_FLOAT_32\n[Channel Infos]\n{channel_lines}\n",
        encoding="utf-8",
    )

    # Step 2: multiplexed float32 samples, channel k = k.
    channel_values = np.arange(len(file_channels), dtype=np.float32)
    np.tile(channel_values, FIXTURE_EEG_SAMPLE_COUNT).tofile(eeg_folder / f"{stem}.eeg")

    # Step 3: marker file.
    marker_lines = "\n".join(f"Mk{index + 2}=Stimulus,{description},{position},1,0"
                             for index, (position, description) in enumerate(markers))
    (eeg_folder / f"{stem}.vmrk").write_text(
        "Brain Vision Data Exchange Marker File, Version 1.0\n[Common Infos]\nCodepage=UTF-8\n"
        f"DataFile={stem}.eeg\n[Marker Infos]\nMk1=New Segment,,1,1,0,20230427153206820000\n{marker_lines}\n",
        encoding="utf-8",
    )

    # Step 4: EMG text: column c (0-based) holds (c + 1) microvolts in volts, column 10 the counter.
    sample_counter = np.arange(FIXTURE_EMG_SAMPLE_COUNT) + 43930
    if emg_counter_gap:
        sample_counter[500:] += 1
    emg_rows = np.column_stack([np.full(FIXTURE_EMG_SAMPLE_COUNT, (column + 1) * 1e-6) for column in range(8)]
                               + [np.zeros(FIXTURE_EMG_SAMPLE_COUNT), sample_counter])
    np.savetxt(emg_folder / f"20230426_{SUBJECT_CODE}_orthosisErrorIjcai_{RUN_NAME}.txt", emg_rows, fmt="%.6f")


@pytest.fixture
def session_config():
    """The project config (16 sites, EMG minimum 1000 Hz)."""
    return load_session_config()


def test_sites_selected_by_name_in_config_order(tmp_path, session_config):
    """REQ-M1-06, A25: the 16 sites come out by name in config order and spelling (CZ -> Cz, CPZ -> CPz)."""
    write_kueper_run(tmp_path)
    recording = load_kueper_subject(SUBJECT_CODE, session_config, RUN_NAME, dataset_root=tmp_path)

    assert recording.eeg_channel_names == session_config["eeg_channel_names"]
    expected_values = [FIXTURE_FILE_CHANNELS.index(site.upper()) for site in session_config["eeg_channel_names"]]
    np.testing.assert_allclose(recording.eeg_uv[:, 0], expected_values, atol=1e-6)
    assert recording.eeg_sampling_rate_hz == FIXTURE_EEG_RATE_HZ
    assert recording.source == "kueper" and recording.participant_code == SUBJECT_CODE
    assert list_kueper_runs(SUBJECT_CODE, tmp_path) == [RUN_NAME]


def test_missing_site_is_listed(tmp_path, session_config):
    """REQ-M1-06, A25: every missing site is named in the error."""
    write_kueper_run(tmp_path, file_channels=[name for name in FIXTURE_FILE_CHANNELS if name not in ("C5", "CPZ")])
    with pytest.raises(ValueError, match=r"\['C5', 'CPz'\]"):
        load_kueper_subject(SUBJECT_CODE, session_config, RUN_NAME, dataset_root=tmp_path)


def test_markers_mapped_and_timed_from_emg_start(tmp_path, session_config):
    """REQ-M1-06, A5: S 64 / S 32 / S 96 -> flexion / extension / error, seconds from the first S  1."""
    write_kueper_run(tmp_path)
    recording = load_kueper_subject(SUBJECT_CODE, session_config, RUN_NAME, dataset_root=tmp_path)

    # S 64 / S 32 outside the two S  1 triggers are dropped; S 48 is not mapped.
    assert [(round(marker.time_s, 6), marker.label) for marker in recording.markers] == [
        (0.2, "flexion"), (0.4, "extension"), (0.5, "error")]
    # EEG cropped to the trigger span: 500 samples = 1 s, same as the EMG.
    assert recording.eeg_uv.shape[1] == 500


def test_emg_biceps_and_triceps_columns_in_microvolts(tmp_path, session_config):
    """REQ-M1-06, A30: columns 1 and 2 (R biceps, R triceps lateral) at 1000 Hz, volts -> microvolts."""
    write_kueper_run(tmp_path)
    recording = load_kueper_subject(SUBJECT_CODE, session_config, RUN_NAME, dataset_root=tmp_path)

    assert recording.emg_channel_names == ["biceps", "triceps"]
    assert recording.emg_sampling_rate_hz == 1000
    assert recording.emg_uv.shape == (2, FIXTURE_EMG_SAMPLE_COUNT)
    np.testing.assert_allclose(recording.emg_uv[:, 0], [1.0, 2.0])


def test_emg_counter_gap_rejected(tmp_path, session_config):
    """REQ-M1-06, A5: a gap in the EMG sample counter stops the load (alignment would break)."""
    write_kueper_run(tmp_path, emg_counter_gap=True)
    with pytest.raises(ValueError, match="gaps"):
        load_kueper_subject(SUBJECT_CODE, session_config, RUN_NAME, dataset_root=tmp_path)


def test_missing_stop_trigger_rejected(tmp_path, session_config):
    """REQ-M1-06, A30: a run without both EMG triggers cannot be aligned and is rejected."""
    write_kueper_run(tmp_path, markers=[marker for marker in FIXTURE_MARKERS if marker[0] != 601])
    with pytest.raises(ValueError, match="found 1"):
        load_kueper_subject(SUBJECT_CODE, session_config, RUN_NAME, dataset_root=tmp_path)


def test_emg_rate_below_config_minimum_rejected(tmp_path, session_config):
    """REQ-M1-06, A7: EMG rate check against emg_min_sampling_rate_hz."""
    write_kueper_run(tmp_path)
    with pytest.raises(ConfigValidationError):
        load_kueper_subject(SUBJECT_CODE, {**session_config, "emg_min_sampling_rate_hz": 2000}, RUN_NAME,
                            dataset_root=tmp_path)


@pytest.mark.skipif(not DEFAULT_KUEPER_ROOT.exists(), reason="Kueper data not downloaded (git-ignored)")
def test_real_kueper_run_smoke(session_config):
    """Development check on one real run (AA56D multi_set1): sites, rates, markers, finite data."""
    recording = load_kueper_subject("AA56D", session_config, "multi_set1")

    assert recording.eeg_channel_names == session_config["eeg_channel_names"]
    assert recording.eeg_sampling_rate_hz == 500 and recording.emg_sampling_rate_hz == 1000
    assert recording.emg_uv.shape[0] == 2
    label_counts = collections.Counter(marker.label for marker in recording.markers)
    assert label_counts["flexion"] > 0 and label_counts["extension"] > 0
    assert np.isfinite(recording.eeg_uv).all() and np.isfinite(recording.emg_uv).all()
