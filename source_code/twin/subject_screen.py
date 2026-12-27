"""Subject window: shows the steps of session_flow.py to the participant (Flow 7.8, subject screen).

The look follows the Sponsor's Claude Design screen: every position is in pixels on a 1920 x 1080 page, and
the page is scaled to fit the window.
This window has no input for fatigue results, so it cannot show them (they could bias the Borg ratings).
"""

import math
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from PySide6.QtCore import QElapsedTimer, QPointF, QRect, Qt, QTimer, Signal
from PySide6.QtGui import (QCloseEvent, QColor, QFont, QKeyEvent, QPainter, QPaintEvent, QPalette, QPen, QPolygonF,
                           QResizeEvent)
from PySide6.QtWidgets import QButtonGroup, QLabel, QPushButton, QWidget

from source_code.twin.session_flow import SessionStep, run_session_steps

PAGE_WIDTH_PX, PAGE_HEIGHT_PX = 1920, 1080
BACKGROUND, BLACK, DARK_GREY, LIGHT_GREY = "#EBEBEB", "#000000", "#4D4D4D", "#D6D6D6"
FONT_FAMILY = "Segoe UI"
FOCUS_RING_PX, BUTTON_MARGIN_PX = 6, 12  # the ring is drawn in the margin around a button
BUTTON_BORDER_PX = 4

CUE_RECT = (816, 396, 288, 288)
VIDEO_RECT = (288, 162, 1344, 756)
# Text places: (x, y, width, height), font size, bold.
TEXT_PLACES = {
    "label": ((360, 104, 1200, 72), 54, False),
    "time_left": ((360, 176, 1200, 72), 54, False),
    "question": ((92, 232, 1736, 72), 54, True),
    "countdown": ((360, 242, 1200, 548), 412, True),
    "heading": ((360, 272, 1200, 128), 96, True),
    "centre": ((360, 472, 1200, 128), 96, True),
    "line": ((360, 488, 1200, 96), 72, False),
    "under_cue": ((360, 704, 1200, 96), 72, False),
    "prompt": ((360, 712, 1200, 72), 54, False),
    "esc_hint": ((48, 992, 240, 40), 30, False),
}

# Cue outlines in a unit square, same centre and size. The extension arrow is the flexion arrow upside down.
FLEXION_OUTLINE = ((0.5, 0), (1, 0.5), (2 / 3, 0.5), (2 / 3, 1), (1 / 3, 1), (1 / 3, 0.5), (0, 0.5))
PLUS_LOW, PLUS_HIGH = 110 / 288, 178 / 288
CUE_OUTLINES = {
    "flexion": FLEXION_OUTLINE,
    "extension": tuple((x_fraction, 1 - y_fraction) for x_fraction, y_fraction in FLEXION_OUTLINE),
    "rest": ((PLUS_LOW, 0), (PLUS_HIGH, 0), (PLUS_HIGH, PLUS_LOW), (1, PLUS_LOW), (1, PLUS_HIGH),
             (PLUS_HIGH, PLUS_HIGH), (PLUS_HIGH, 1), (PLUS_LOW, 1), (PLUS_LOW, PLUS_HIGH), (0, PLUS_HIGH),
             (0, PLUS_LOW), (PLUS_LOW, PLUS_LOW)),
}

# Exact wording of the design brief, with its text place. Pages that are not listed show no title.
PAGE_TITLES = {
    "device_calibration": ("centre", "Calibration"), "practice": ("label", "Practice"), "ready": ("heading", "Ready"),
    "baseline": ("label", "Baseline: stay still"),
    "fatigue_form": ("question", "How tired does your arm feel right now?"), "break": ("heading", "Break"),
    "recovery_rest": ("label", "Recovery"), "end": ("centre", "Session complete"),
    "stopped": ("centre", "Session stopped"),
}
PRACTICE_WORDS = {"flexion": "Bend", "extension": "Straighten", "rest": "Rest"}
# SPONSOR_TODO item 15: presumed Borg CR-10 wording.
BORG_WORDS = {0: "Nothing\nat all", 1: "Very\nweak", 2: "Weak", 3: "Moderate", 5: "Strong", 7: "Very\nstrong",
              10: "Extremely\nstrong"}
SPACEBAR_PAGES = ("ready", "break")
OPERATOR_PAGES = ("device_calibration", "video")
# Seconds between text changes: every change is a visual stimulus in the EEG, so the rest timers change rarely.
TIME_LEFT_STEPS_S = {"countdown": 1, "baseline": 10, "recovery_rest": 10}
POINTER_PAGES = ("video", "fatigue_form")


class CueWidget(QWidget):
    """Draws one still black cue that fills the widget."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.cue_label = "rest"

    def paintEvent(self, _event: QPaintEvent) -> None:  # noqa: N802 (Qt name)
        """Draw the outline of the current cue."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(Qt.GlobalColor.black)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawPolygon(QPolygonF([QPointF(x_fraction * self.width(), y_fraction * self.height())
                                       for x_fraction, y_fraction in CUE_OUTLINES[self.cue_label]]))
        painter.end()


class VideoPlaceholder(QWidget):
    """Grey box with a cross where the instruction video goes."""

    def paintEvent(self, _event: QPaintEvent) -> None:  # noqa: N802 (Qt name)
        """Draw the box."""
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(LIGHT_GREY))
        painter.setPen(QPen(QColor(DARK_GREY), 2))
        painter.drawLine(0, 0, self.width(), self.height())
        painter.drawLine(self.width(), 0, 0, self.height())
        painter.drawRect(self.rect().adjusted(1, 1, -1, -1))
        painter.end()


class FlatButton(QPushButton):
    """Flat button in page pixels. The widget includes a margin on every side for the keyboard focus ring."""

    def __init__(self, parent: QWidget, text: str, width_px: int, height_px: int, font_px: int,
                 is_filled: bool = False) -> None:
        super().__init__(text, parent)
        self._box = QRect(0, 0, width_px, height_px)
        self._is_filled = is_filled
        self.setFont(page_font(font_px, is_bold=True))
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)  # a mouse click shows no ring
        self.setAttribute(Qt.WidgetAttribute.WA_Hover)

    def paintEvent(self, _event: QPaintEvent) -> None:  # noqa: N802 (Qt name)
        """Draw the border, fill, text and focus ring."""
        fill, ink = BACKGROUND, BLACK
        if not self.isEnabled():
            ink = DARK_GREY
        elif self.isChecked():
            fill, ink = BLACK, BACKGROUND
        elif self._is_filled:
            fill, ink = DARK_GREY if self.underMouse() else BLACK, BACKGROUND
        elif self.underMouse():
            fill = LIGHT_GREY
        margin, border, ring = BUTTON_MARGIN_PX, BUTTON_BORDER_PX, FOCUS_RING_PX
        outer = self._box.adjusted(-margin, -margin, margin, margin)
        painter = QPainter(self)
        painter.setWindow(outer)  # draw in page pixels, whatever the scale
        if self.hasFocus():
            painter.fillRect(outer, QColor(BLACK))
            painter.fillRect(outer.adjusted(ring, ring, -ring, -ring), QColor(BACKGROUND))
        painter.fillRect(self._box, QColor(BLACK if self.isEnabled() else DARK_GREY))
        painter.fillRect(self._box.adjusted(border, border, -border, -border), QColor(fill))
        painter.setPen(QColor(ink))
        painter.drawText(self._box, Qt.AlignmentFlag.AlignCenter, self.text())
        painter.end()


def page_font(font_px: float, is_bold: bool = False) -> QFont:
    """Return the design font at a pixel size (at least 1)."""
    font = QFont(FONT_FAMILY)
    font.setPixelSize(max(1, round(font_px)))
    font.setWeight(QFont.Weight.DemiBold if is_bold else QFont.Weight.Normal)
    return font


class SubjectScreen(QWidget):
    """The participant's window. Call start(); the operator window calls continue_session() and stop_session().

    Signals:
        step_shown(SessionStep): after each step is drawn and its markers are written (for the operator window).
        session_ended(bool): True when the journey is complete, False when it was stopped.
    """

    step_shown = Signal(object)
    session_ended = Signal(bool)

    def __init__(self, session_config: Mapping[str, Any], session_number: int,
                 random_generator: np.random.Generator, write_marker: Callable[[str], None]) -> None:
        """Build the window.

        Inputs: session_config (config/session.yaml), session_number (from 1), random_generator (seeded),
            write_marker (called with each marker label right after its step is drawn).
        Assumptions: A45.
        """
        super().__init__()
        self._session_config = session_config
        self._steps = run_session_steps(session_config, session_number, random_generator)
        self._write_marker = write_marker
        self._is_recording = False
        self.step: SessionStep | None = None

        # Step 1: one timer ends timed steps, the other checks the time left.
        self._step_timer = QTimer(self, singleShot=True, timerType=Qt.TimerType.PreciseTimer)
        self._step_timer.timeout.connect(self._advance)
        self._clock_timer = QTimer(self, interval=100)
        self._clock_timer.timeout.connect(self._show_time_left)
        self._step_clock = QElapsedTimer()

        # Step 2: one set of widgets at fixed places for every page, so the cue never moves.
        self._build_page()

    def start(self) -> None:
        """Show the first page."""
        self._advance()

    def continue_session(self) -> None:
        """Operator Continue: leave the calibration page or the video; ignored on every other page."""
        if self.step is not None and self.step.page in OPERATOR_PAGES:
            self._advance()

    def stop_session(self) -> None:
        """Stop at once (Esc, operator or window closed). Data recorded so far is kept by the caller."""
        if self.step is None or self.step.page in ("end", "stopped"):
            return
        self._steps.close()
        # "pause_noise" ends the last cue, so later samples are not labelled as movement or rest.
        self._show_step(SessionStep("stopped", ("pause_noise",) if self._is_recording else ()))
        self.session_ended.emit(False)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 (Qt name)
        """Spacebar starts or continues; Esc stops from the baseline on. A held key counts once."""
        if event.isAutoRepeat() or self.step is None:
            return
        if event.key() == Qt.Key.Key_Space and self.step.page in SPACEBAR_PAGES:
            self._advance()
        elif event.key() == Qt.Key.Key_Escape and self._is_recording:
            self.stop_session()

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 (Qt name)
        """Closing the window stops the session."""
        self.stop_session()
        event.accept()

    def resizeEvent(self, _event: QResizeEvent) -> None:  # noqa: N802 (Qt name)
        """Scale the 1920 x 1080 page to the window and keep it centred."""
        scale = min(self.width() / PAGE_WIDTH_PX, self.height() / PAGE_HEIGHT_PX)
        left = (self.width() - PAGE_WIDTH_PX * scale) / 2
        top = (self.height() - PAGE_HEIGHT_PX * scale) / 2
        for widget, (x_px, y_px, width_px, height_px) in self._page_rects:
            widget.setGeometry(round(left + x_px * scale), round(top + y_px * scale),
                               round(width_px * scale), round(height_px * scale))
        for label, font_px, is_bold in self._label_fonts:
            label.setFont(page_font(font_px * scale, is_bold))

    def _advance(self, answer: int | None = None) -> None:
        """Ask session_flow for the next step and show it. answer: the Borg rating after the fatigue form."""
        step = self._steps.send(answer)
        self._show_step(step)
        if step.page == "end":
            self.session_ended.emit(True)

    def _show_step(self, step: SessionStep) -> None:
        """Draw one step, write its markers, then start its timer.

        Assumptions: A45.
        """
        # Step 1: set the content of every part of the page.
        self._step_timer.stop()
        self._clock_timer.stop()
        self.step = step
        self._is_recording = step.page not in ("end", "stopped") and (self._is_recording or step.page == "baseline")
        page_texts = self._page_texts(step)
        for place in TEXT_PLACES:
            self._set_text(place, page_texts.get(place, ""))
        if step.cue_label is not None:
            self._cue.cue_label = step.cue_label
        self._cue.setVisible(step.cue_label is not None)
        self._video_area.setVisible(step.page == "video")
        self._skip_button.setVisible(step.can_skip)
        for form_part in self._form_parts:
            form_part.setVisible(step.page == "fatigue_form")
        if step.page == "fatigue_form":
            self._clear_form()
        self.setCursor(Qt.CursorShape.ArrowCursor if step.page in POINTER_PAGES else Qt.CursorShape.BlankCursor)
        self.setFocus()

        # Step 2: draw now, then write the markers.
        # ASSUMPTION A45 → Documentation/ASSUMPTIONS.md#a45
        # ponytail: repaint() returns before the monitor refreshes (about 1 frame); measure with a light sensor at M9.
        self._step_clock.start()
        self._show_time_left()
        self.repaint()
        for marker_label in step.marker_labels:
            self._write_marker(marker_label)
        self.step_shown.emit(step)

        # Step 3: timed steps move on by themselves.
        if step.duration_s is not None:
            self._step_timer.start(round(step.duration_s * 1000))
            if step.page in TIME_LEFT_STEPS_S:
                self._clock_timer.start()

    def _page_texts(self, step: SessionStep) -> dict[str, str]:
        """Return the text of each used place in TEXT_PLACES for one step (the time left is added later)."""
        page_texts = dict([PAGE_TITLES[step.page]]) if step.page in PAGE_TITLES else {}
        if self._is_recording:
            page_texts["esc_hint"] = "Esc = stop"
        if step.page == "practice":
            page_texts["under_cue"] = PRACTICE_WORDS[step.cue_label]
        elif step.page == "exercise_set":
            count_key = "recovery_test_set_repetition_count" if step.set_number is None else "fatigue_set_repetition_count"
            page_texts["under_cue"] = f"{step.repetition_number} / {self._session_config[count_key]}"
        elif step.page == "ready":
            page_texts["line"] = "Exercise" if self._is_recording else "Baseline"
            page_texts["prompt"] = "Press spacebar to start"
        elif step.page == "break":
            page_texts["line"] = f"Sets completed: {step.set_number}"
            page_texts["prompt"] = "Press spacebar to continue"
        return page_texts

    def _set_text(self, place: str, text: str) -> None:
        """Show text in one place; an empty place is hidden, so it never covers a button."""
        self._labels[place].setText(text)
        self._labels[place].setVisible(bool(text))

    def _show_time_left(self) -> None:
        """Show the time left: every 1 s on the countdown, every 10 s on the baseline and recovery pages."""
        text_step_s = TIME_LEFT_STEPS_S.get(self.step.page)
        elapsed_s = self._step_clock.elapsed() / 1000
        if text_step_s is None or elapsed_s >= self.step.duration_s:
            return
        seconds_left = math.ceil(self.step.duration_s - elapsed_s // text_step_s * text_step_s)
        if self.step.page == "countdown":
            self._set_text("countdown", str(seconds_left))
        else:
            self._set_text("time_left", f"{seconds_left // 60}:{seconds_left % 60:02d}")

    def _build_page(self) -> None:
        """Create every widget once, hidden; _show_step shows the ones a page needs."""
        self.setWindowTitle("Subject screen")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        palette = self.palette()  # fixed colours, also when Windows is in dark mode
        palette.setColor(QPalette.ColorRole.Window, QColor(BACKGROUND))
        palette.setColor(QPalette.ColorRole.WindowText, QColor(BLACK))
        self.setPalette(palette)
        self._page_rects: list[tuple[QWidget, tuple[int, int, int, int]]] = []
        self._label_fonts: list[tuple[QLabel, int, bool]] = []

        self._cue = CueWidget(self)
        self._video_area = VideoPlaceholder(self)
        self._place(self._cue, CUE_RECT)
        self._place(self._video_area, VIDEO_RECT)
        self._labels = {place: self._add_label(*settings) for place, settings in TEXT_PLACES.items()}
        self._labels["esc_hint"].setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        palette.setColor(QPalette.ColorRole.WindowText, QColor(DARK_GREY))
        self._labels["esc_hint"].setPalette(palette)
        self._skip_button = self._add_button("Skip", (840, 952, 240, 80), 40)
        self._skip_button.clicked.connect(self.continue_session)
        self._build_form()

    def _place(self, widget: QWidget, page_rect: tuple[int, int, int, int]) -> None:
        """Register a widget at a page position and hide it."""
        self._page_rects.append((widget, page_rect))
        widget.hide()

    def _add_label(self, page_rect: tuple[int, int, int, int], font_px: int, is_bold: bool) -> QLabel:
        """Return a new centred label."""
        label = QLabel(self)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._label_fonts.append((label, font_px, is_bold))
        self._place(label, page_rect)
        return label

    def _add_button(self, text: str, box: tuple[int, int, int, int], font_px: int,
                    is_filled: bool = False) -> FlatButton:
        """Return a new button whose visible box is at the given page position."""
        x_px, y_px, width_px, height_px = box
        margin = BUTTON_MARGIN_PX
        button = FlatButton(self, text, width_px, height_px, font_px, is_filled)
        self._place(button, (x_px - margin, y_px - margin, width_px + 2 * margin, height_px + 2 * margin))
        return button

    def _build_form(self) -> None:
        """Create the fatigue form: 0-10 in one row, all the same colour, and Confirm."""
        self._rating_buttons = QButtonGroup(self)
        self._form_parts: list[QWidget] = []
        for borg_rating in range(11):
            x_px = 92 + 160 * borg_rating
            rating_button = self._add_button(str(borg_rating), (x_px, 416, 136, 136), 54)
            rating_button.setCheckable(True)
            self._rating_buttons.addButton(rating_button, borg_rating)
            self._form_parts.append(rating_button)
            if borg_rating in BORG_WORDS:
                word_label = self._add_label((x_px, 568, 136, 80), 30, False)
                word_label.setText(BORG_WORDS[borg_rating])
                word_label.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
                self._form_parts.append(word_label)
        self._confirm_button = self._add_button("Confirm", (800, 752, 320, 96), 40, is_filled=True)
        self._confirm_button.clicked.connect(self._confirm_rating)
        self._rating_buttons.idClicked.connect(lambda _rating: self._confirm_button.setEnabled(True))
        self._form_parts.append(self._confirm_button)

    def _clear_form(self) -> None:
        """Start with no rating selected, so the last answer does not suggest the next one."""
        self._rating_buttons.setExclusive(False)
        for rating_button in self._rating_buttons.buttons():
            rating_button.setChecked(False)
        self._rating_buttons.setExclusive(True)
        self._confirm_button.setEnabled(False)

    def _confirm_rating(self) -> None:
        """Send the selected rating (0-10) to session_flow."""
        self._advance(self._rating_buttons.checkedId())
