"""Unit tests for the subject window, run without a display (Flow 7.8, subject screen)."""

import os
import time
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from source_code.common.config_loader import load_session_config
from source_code.twin.session_flow import run_session_steps
from source_code.twin.subject_screen import CUE_OUTLINES, SubjectScreen


@pytest.fixture
def make_screen():
    """Return a function that opens a started window with 1 ms steps; it is closed after the test."""
    app = QApplication.instance() or QApplication([])
    screens = []

    def make(session_number=2, duration_s=0.001):
        config = load_session_config()
        for key in config:
            if key.startswith(("live_", "start_", "baseline_rest")) and key.endswith("_s"):
                config[key] = [duration_s] * 2 if isinstance(config[key], list) else duration_s
        config["recovery_rest_durations_min"] = [duration_s / 60] * 3
        screen = SubjectScreen(config, session_number, np.random.default_rng(7), lambda label: screen.markers.append(label))
        screen.markers, screen.steps, screen.endings = [], [], []
        screen.step_shown.connect(screen.steps.append)
        screen.session_ended.connect(screen.endings.append)
        screens.append(screen)
        screen.resize(1920, 1080)
        screen.show()
        screen.start()
        return screen

    yield make
    for screen in screens:
        screen.close()
    app.processEvents()


def wait_for(screen, *pages):
    """Let the window run until it shows one of the pages."""
    deadline_s = time.monotonic() + 20
    while screen.step.page not in pages:
        assert time.monotonic() < deadline_s, f"stuck on {screen.step.page}"
        QTest.qWait(1)


def rate(screen, borg_rating):
    """Click a rating and Confirm."""
    QTest.mouseClick(screen._rating_buttons.button(borg_rating), Qt.MouseButton.LeftButton)
    QTest.mouseClick(screen._confirm_button, Qt.MouseButton.LeftButton)


def go_to_first_form(screen):
    """Operator Continue twice, spacebar twice, then wait for the first fatigue form."""
    screen.continue_session()
    screen.continue_session()
    for _ in range(2):
        wait_for(screen, "ready")
        QTest.keyClick(screen, Qt.Key.Key_Space)
    wait_for(screen, "fatigue_form")


def test_full_session_shows_every_step_and_writes_every_marker(make_screen):
    screen = make_screen()
    go_to_first_form(screen)
    for borg_rating in [3] * 10 + [8]:
        wait_for(screen, "fatigue_form", "break")
        if screen.step.page == "break":
            assert screen._labels["line"].text() == "Sets completed: 10"
            QTest.keyClick(screen, Qt.Key.Key_Space)
            wait_for(screen, "fatigue_form")
        rate(screen, borg_rating)
    wait_for(screen, "end")

    expected_steps, flow, answer = [], run_session_steps(load_session_config(), 2, np.random.default_rng(7)), None
    ratings = iter([3] * 10 + [8])
    while not expected_steps or expected_steps[-1].page != "end":
        expected_steps.append(flow.send(answer))
        answer = next(ratings) if expected_steps[-1].page == "fatigue_form" else None
    assert [step.page for step in screen.steps] == [step.page for step in expected_steps]
    assert screen.markers == [label for step in expected_steps for label in step.marker_labels]
    assert screen.endings == [True]


def test_form_starts_empty_and_needs_a_rating(make_screen):
    screen = make_screen()
    go_to_first_form(screen)
    assert not screen._confirm_button.isEnabled()
    rate(screen, 4)
    wait_for(screen, "fatigue_form")
    assert screen._rating_buttons.checkedId() == -1 and not screen._confirm_button.isEnabled()


def test_esc_stops_only_once_recording_and_ends_the_last_cue(make_screen):
    screen = make_screen(duration_s=0.05)
    QTest.keyClick(screen, Qt.Key.Key_Escape)
    assert screen.step.page == "device_calibration"
    screen.continue_session()
    screen.continue_session()
    wait_for(screen, "ready")
    QTest.keyClick(screen, Qt.Key.Key_Space)
    wait_for(screen, "decoder_calibration")
    QTest.keyClick(screen, Qt.Key.Key_Escape)
    assert (screen.step.page, screen.markers[-1], screen.endings) == ("stopped", "pause_noise", [False])
    QTest.qWait(150)
    assert screen.step.page == "stopped"


def test_operator_continue_cannot_skip_a_timed_page(make_screen):
    screen = make_screen(duration_s=5)
    screen.continue_session()
    screen.continue_session()
    screen.continue_session()
    assert screen.step.page == "practice" and sum(step.page == "practice" for step in screen.steps) == 1


def test_skip_button_only_from_session_two(make_screen):
    for session_number, is_shown in ((1, False), (2, True)):
        screen = make_screen(session_number)
        screen.continue_session()
        assert screen._skip_button.isVisible() is is_shown


def test_cue_keeps_its_place_on_every_page(make_screen):
    screen = make_screen()
    positions = set()
    screen.step_shown.connect(lambda _step: positions.add((screen._cue.x(), screen._cue.y())))
    go_to_first_form(screen)
    rate(screen, 8)
    wait_for(screen, "end")
    assert len(positions) == 1


def test_repetition_count_is_centred_under_the_cue_at_any_window_size(make_screen):
    screen = make_screen(duration_s=5)
    while screen.step.page != "exercise_set":
        screen._advance()
    count_label = screen._labels["under_cue"]
    assert count_label.text() == "1 / 10" and count_label.isVisible()
    for window_size in ((1920, 1080), (1440, 900), (1280, 720)):
        screen.resize(*window_size)
        cue_rect, count_rect = screen._cue.geometry(), count_label.geometry()
        assert count_rect.top() > cue_rect.bottom() and screen.rect().contains(count_rect)
        assert abs(count_rect.center().x() - cue_rect.center().x()) <= 1


@pytest.mark.parametrize("page, place, expected_texts", [
    ("baseline", "time_left", {0: "1:30", 9.9: "1:30", 10: "1:20", 80: "0:10", 89.9: "0:10", 90: "0:10"}),
    ("countdown", "countdown", {0: "3", 0.9: "3", 1: "2", 2: "1", 2.9: "1", 3: "1"}),
])
def test_time_left_changes_every_10_s_and_the_countdown_every_1_s(make_screen, page, place, expected_texts):
    screen = make_screen(duration_s=90 if page == "baseline" else 3)
    while screen.step.page != page:
        screen._advance()
    for elapsed_s, expected_text in expected_texts.items():
        screen._step_clock = SimpleNamespace(elapsed=lambda: elapsed_s * 1000, start=lambda: None)
        screen._show_time_left()
        assert screen._labels[place].text() == expected_text


def test_arrows_have_the_same_centre_and_size():
    for outline in CUE_OUTLINES.values():
        assert {min(axis) for axis in zip(*outline)} == {0} and {max(axis) for axis in zip(*outline)} == {1}
