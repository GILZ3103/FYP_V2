"""Unit tests for the operator window, run without a display (Flow 7.8, operator screen)."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")  # real Segoe UI widths, so the fit check means something

from dataclasses import replace

import pytest
from PySide6.QtCore import QRect, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel, QPushButton

from apps.preview_operator_dashboard import STATE_IDS, sample_state, show_sample
from source_code.common.config_loader import load_session_config
from source_code.twin.operator_dashboard import OperatorDashboard

EXPECTED_TEXTS = {
    "live_intro": ("Video", "Starts after baseline", "Starts after calibration"),
    "live_baseline": ("Measuring resting level +, 0:42 left", "Starts after baseline"),
    "live_calibration": ("Learning movements ↑, 14 / 40", "Building, 8 / 10", "Starts after calibration"),
    "live_session_1": ("Session 1", "Exercise set ↑", "Fatigue score starts in session 2"),
    "live_low": ("0.5", "LOW", "Building, 4 / 10", "Brain 23 %, muscle 77 %"),
    "live_moderate": ("5.4", "MODERATE", "EXTENSION", "Triceps more active"),
    "live_high": ("6.6", "HIGH", "FLEXION", "4.5 ×", "1.4 ×", "High fatigue: plan a rest", "Set 6", "6 / 10",
                  "08:09", "Delay 84 ms", "08:08 High fatigue: plan a rest", "Decision support, not diagnosis"),
    "live_popup_score": ("Overexertion", "Fatigue score 7.5 / 10. Stop the set and rest.", "Acknowledge"),
    "live_popup_borg": ("Borg 8. The fatigue block ends, recovery starts.", "Recovery 1 / 3 +, 0:59 left"),
    "live_break": ("Break", "Both near rest", "6.3"),
    "live_recovery": ("Recovery 2 / 3 +, 1:20 left", "4.8"),
    "live_poor_signal": ("Poor signal",),
    "live_signal_lost": ("EEG signal lost", "08:09 EEG signal lost"),
    "live_end_block_confirm": ("End block?", "Recovery starts now.", "Cancel"),
    "live_stop_confirm": ("Stop session?", "Recorded data is kept.", "Cancel"),
}


@pytest.fixture
def make_dashboard():
    """Return a function that opens a window off screen; all are closed after the test."""
    app = QApplication.instance() or QApplication([])
    dashboards = []

    def make():
        dashboard = OperatorDashboard(load_session_config())
        dashboard.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        dashboard.show()
        dashboards.append(dashboard)
        return dashboard

    yield make
    for dashboard in dashboards:
        dashboard.close()
    app.processEvents()


def visible_texts(dashboard):
    widgets = [*dashboard.page.findChildren(QLabel), *dashboard.page.findChildren(QPushButton)]
    return [widget for widget in widgets if widget.isVisibleTo(dashboard.page) and widget.text()]


def picture(dashboard):
    if dashboard.focusWidget():
        dashboard.focusWidget().clearFocus()
    QApplication.processEvents()
    return dashboard.page.grab().toImage()


@pytest.mark.parametrize("state_id", STATE_IDS)
def test_state_texts_are_shown_and_fit(make_dashboard, state_id):
    dashboard = make_dashboard()
    show_sample(dashboard, state_id)
    widgets = visible_texts(dashboard)
    texts = " | ".join(widget.text().replace("<b>", "").replace("</b>", "") for widget in widgets)
    for expected in EXPECTED_TEXTS[state_id]:
        assert expected in texts
    for widget in widgets:
        if isinstance(widget, QLabel) and widget.wordWrap():
            assert widget.heightForWidth(widget.width()) <= widget.height(), widget.text()
        else:
            needed = widget.sizeHint() if isinstance(widget, QLabel) else widget.fontMetrics().size(0, widget.text())
            assert needed.width() <= widget.width() and needed.height() <= widget.height(), widget.text()


def test_one_window_through_all_states_has_no_leftovers(make_dashboard):
    reused = make_dashboard()
    for state_id in STATE_IDS:
        show_sample(reused, state_id)
        fresh = make_dashboard()
        show_sample(fresh, state_id)
        assert picture(reused) == picture(fresh), state_id


def test_red_popup_stays_until_acknowledged_and_takes_no_focus(make_dashboard):
    dashboard = make_dashboard()
    show_sample(dashboard, "live_popup_score")
    popup = dashboard.overexertion_popup
    dashboard.show_state(sample_state("live_high"))
    assert popup.isVisible()
    assert dashboard.focusWidget() is None
    assert not popup.geometry().intersects(QRect(dashboard.traces.geometry()))
    QTest.mouseClick(popup.first_button, Qt.MouseButton.LeftButton)
    assert not popup.isVisible()


def test_end_block_asks_first(make_dashboard):
    dashboard = make_dashboard()
    requests = []
    dashboard.end_block_requested.connect(lambda: requests.append("end block"))
    show_sample(dashboard, "live_popup_score")
    red, question = dashboard.overexertion_popup, dashboard.question_popup
    QTest.mouseClick(red.second_button, Qt.MouseButton.LeftButton)
    assert question.isVisible() and dashboard.focusWidget() is question.second_button
    QTest.keyClick(question.second_button, Qt.Key.Key_Escape)
    assert red.isVisible() and not question.isVisible() and requests == []
    QTest.mouseClick(red.second_button, Qt.MouseButton.LeftButton)
    QTest.mouseClick(question.first_button, Qt.MouseButton.LeftButton)
    assert requests == ["end block"] and not red.isVisible() and not question.isVisible()


def test_overexertion_closes_an_open_question(make_dashboard):
    dashboard = make_dashboard()
    show_sample(dashboard, "live_stop_confirm")
    dashboard.show_overexertion()
    assert dashboard.overexertion_popup.isVisible() and not dashboard.question_popup.isVisible()
    assert dashboard.focusWidget() is None


@pytest.mark.parametrize("answer", ["cancel", "escape", "confirm", "acknowledge"])
def test_closing_a_popup_leaves_no_focus(make_dashboard, answer):
    dashboard = make_dashboard()
    show_sample(dashboard, "live_popup_score" if answer == "acknowledge" else "live_stop_confirm")
    question = dashboard.question_popup
    if answer == "acknowledge":
        button = dashboard.overexertion_popup.first_button
        button.setFocus(Qt.FocusReason.TabFocusReason)
        QTest.keyClick(button, Qt.Key.Key_Space)
    elif answer == "escape":
        QTest.keyClick(question.second_button, Qt.Key.Key_Escape)
    else:
        button = question.first_button if answer == "confirm" else question.second_button
        button.setFocus(Qt.FocusReason.TabFocusReason)
        QTest.keyClick(button, Qt.Key.Key_Space)
    assert dashboard.focusWidget() is None


def test_texts_fit_with_three_eeg_rows(make_dashboard):
    dashboard = make_dashboard()
    show_sample(dashboard, "live_poor_signal")
    dashboard.traces.add_eeg()
    dashboard.traces.add_eeg()
    for widget in visible_texts(dashboard):
        if isinstance(widget, QLabel) and not widget.wordWrap():
            assert widget.sizeHint().width() <= widget.width(), widget.text()
            assert widget.sizeHint().height() <= widget.height(), widget.text()
        elif isinstance(widget, QPushButton):
            assert widget.fontMetrics().horizontalAdvance(widget.text()) <= widget.width() - 8, widget.text()


def test_stop_asks_first_and_cancel_does_nothing(make_dashboard):
    dashboard = make_dashboard()
    requests = []
    dashboard.stop_requested.connect(lambda: requests.append("stop"))
    show_sample(dashboard, "live_high")
    QTest.mouseClick(dashboard.stop_button, Qt.MouseButton.LeftButton)
    QTest.mouseClick(dashboard.question_popup.second_button, Qt.MouseButton.LeftButton)
    assert requests == []
    QTest.mouseClick(dashboard.stop_button, Qt.MouseButton.LeftButton)
    QTest.mouseClick(dashboard.question_popup.first_button, Qt.MouseButton.LeftButton)
    assert requests == ["stop"]


@pytest.mark.parametrize("state_id, check_enabled, end_block_enabled", [
    ("live_intro", False, False), ("live_high", False, True), ("live_break", True, True),
    ("live_recovery", False, False), ("live_popup_borg", False, False)])
def test_buttons_per_state(make_dashboard, state_id, check_enabled, end_block_enabled):
    dashboard = make_dashboard()
    show_sample(dashboard, state_id)
    assert dashboard.check_button.isEnabled() == check_enabled
    assert dashboard.end_block_button.isEnabled() == end_block_enabled
    assert dashboard.stop_button.isEnabled()


def test_slow_delay_and_hidden_tag(make_dashboard):
    dashboard = make_dashboard()
    dashboard.show_state(replace(sample_state("live_high"), latency_ms=640))
    assert dashboard.delay_label.text() == "Delay 640 ms" and dashboard.slow_label.isVisible()
    assert dashboard.stand_in_label.geometry().right() < dashboard.delay_icon.x()
    buttons_before = dashboard.stop_button.pos()
    dashboard.show_state(replace(sample_state("live_high"), is_stand_in=False))
    assert not dashboard.stand_in_label.isVisible() and not dashboard.slow_label.isVisible()
    assert dashboard.stop_button.pos() == buttons_before
