"""Unit tests for the sweep buffer and the three traces (Flow 7.8, traces)."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QWidget

from source_code.twin.signal_traces_view import SignalTracesView, SweepBuffer, auto_scale_uv
from source_code.twin.realtime_pipeline import LiveState


def test_sweep_overwrites_oldest_behind_a_gap():
    buffer = SweepBuffer(sampling_rate_hz=10, window_s=1, gap_s=0.2)
    buffer.add(np.arange(8))
    buffer.add(np.arange(8, 13))
    assert buffer.values_uv.tolist() == [10, 11, 12, 3, 4, 5, 6, 7, 8, 9]
    assert np.isnan(buffer.displayed_uv()[3:5]).all()
    assert buffer.displayed_uv()[5] == 5


def test_chunk_longer_than_the_buffer_keeps_the_newest():
    buffer = SweepBuffer(sampling_rate_hz=10, window_s=1, gap_s=0)
    buffer.add(np.arange(23))
    assert buffer.write_index == 3
    assert buffer.values_uv.tolist() == [20, 21, 22, 13, 14, 15, 16, 17, 18, 19]


SITES = ["FC3", "C3", "Cz", "C4", "CP3"]


@pytest.fixture
def view():
    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    yield SignalTracesView(parent, SITES, 500, 1000, "C3")
    app.processEvents()


def shown_signals(view):
    return [row.signal_name for row in view.shown_rows()]


def test_add_up_to_three_and_not_more(view):
    assert shown_signals(view) == ["Biceps", "Triceps", "EEG C3"]
    for _ in range(4):
        view.rows[2].button.click()
    assert shown_signals(view) == ["Biceps", "Triceps", "EEG C3", "EEG C4", "EEG Cz"]
    assert view.rows[2].button.isHidden()
    view.reset()
    assert shown_signals(view) == ["Biceps", "Triceps", "EEG C3"] and not view.rows[2].button.isHidden()


def test_removing_the_middle_row_keeps_the_other_channel(view):
    view.add_eeg()
    view.add_eeg()
    view.rows[3].button.click()
    assert shown_signals(view) == ["Biceps", "Triceps", "EEG C3", "EEG Cz"]
    assert view.rows[4].menu.isHidden() and view.focusWidget() is None


def test_added_channel_shows_its_last_ten_seconds(view):
    view.show_state(LiveState(new_samples_uv={"EEG C4": np.full(5000, 7.0)}))
    view.add_eeg()
    assert np.count_nonzero(view.rows[3].curve.getOriginalDataset()[1] == 7.0) == 5000 - 125


def test_scale_follows_the_signal_but_not_one_spike():
    quiet_uv = np.random.default_rng(7).normal(0, 2, 5000)
    assert auto_scale_uv(quiet_uv, 20) == 20
    assert auto_scale_uv(quiet_uv * 30, 20) == 200
    spike_uv = quiet_uv.copy()
    spike_uv[100] = 400
    assert auto_scale_uv(spike_uv, 20) == 20
    assert auto_scale_uv(np.full(10, np.nan), 150) == 150


@pytest.mark.parametrize("eeg_row_count", [1, 2, 3])
def test_rows_do_not_overlap_and_stay_in_the_panel(view, eeg_row_count):
    for _ in range(eeg_row_count - 1):
        view.add_eeg()
    bottom_px = 0
    for row in view.shown_rows():
        boxes = [widget.geometry() for widget in row.widgets() if not widget.isHidden()]
        assert min(box.top() for box in boxes) > bottom_px
        bottom_px = max(box.bottom() for box in boxes)
        assert max(box.right() for box in boxes) < view.width()
    assert bottom_px < view.height()
    if eeg_row_count == 1:
        assert [504 + row.plot.y() + row.plot.height() // 2 for row in view.shown_rows()] == [560, 649, 738]
