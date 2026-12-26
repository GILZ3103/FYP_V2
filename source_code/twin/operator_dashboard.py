"""Operator window, view `live`: top bar, panels, banner, alert line and pop-ups (Flow 7.8, operator screen).

It only draws the LiveState it is given; nothing is calculated from signals here. Decision support, not diagnosis.
"""

import math
from collections.abc import Mapping
from typing import Any

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFontMetricsF, QGuiApplication, QKeyEvent, QPainter, QPalette, QPen, QResizeEvent
from PySide6.QtWidgets import QApplication, QPushButton, QWidget

from source_code.twin import dashboard_style as style
from source_code.twin.brain_map_view import BrainMapView
from source_code.twin.fatigue_view import FatigueView, clock_text, score_text
from source_code.twin.realtime_pipeline import LiveState
from source_code.twin.signal_traces_view import SignalTracesView
from source_code.twin.twin_view import TwinView

PAGE_WIDTH_PX, PAGE_HEIGHT_PX = 1536, 864
CUE_SYMBOLS = {"flexion": "↑", "extension": "↓", "rest": "+"}
POPUP_RECT = (960, 108, 540, 364)
ALERT_LINE_COUNT = 4
DELAY_RIGHT_PX, TOP_GAP_PX = 1062, 28


class PopUp(QWidget):
    """Box over the fatigue trend with a title, a text and one or two buttons."""

    def __init__(self, parent: QWidget, fill: str) -> None:
        super().__init__(parent)
        self.fill = fill
        self.setGeometry(*POPUP_RECT)
        self.title_label = style.make_label(self, 32, 29, 476, 60, 44, colour="#ffffff", weight=600)
        self.text_label = style.make_label(self, 32, 101, 476, 90, 24, colour="#ffffff", wrap=True)
        self.first_button = self._make_button(style.button_style("#ffffff", style.INK, "0", 18, 600))
        self.second_button = self._make_button(style.button_style(fill, "#ffffff", "2px solid #ffffff", 18))
        self.hide()

    def _make_button(self, style_sheet: str) -> QPushButton:
        """Keyboard-friendly button that does not take focus on a mouse click."""
        button = QPushButton(self)
        button.setStyleSheet(style_sheet)
        button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        button.setAutoDefault(True)
        return button

    def open(self, title: str, text: str, first_text: str, second_text: str | None = None) -> None:
        """Fill in the texts, size the buttons and show the box on top."""
        self.title_label.setText(title)
        self.text_label.setText(text)
        left_px = 32.0
        for button, button_text, size_px, weight, border_px in ((self.first_button, first_text, 18, 600, 0),
                                                                (self.second_button, second_text, 18, 400, 4)):
            button.setVisible(button_text is not None)
            if button_text is None:
                continue
            button.setText(button_text)
            width_px = QFontMetricsF(style.page_font(size_px, weight)).horizontalAdvance(button_text) + 56 + border_px
            button.setGeometry(round(left_px), 276, math.ceil(width_px), 56)
            left_px += width_px + 12
        self.show()
        self.raise_()

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt name)
        """Draw the box."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(self.fill))
        painter.drawRoundedRect(QRectF(self.rect()), 8, 8)
        painter.end()


class FocusRing(QWidget):
    """Transparent layer that draws the 3 px keyboard focus ring, 2 px outside the control."""

    def __init__(self, page: QWidget) -> None:
        super().__init__(page)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setGeometry(0, 0, PAGE_WIDTH_PX, PAGE_HEIGHT_PX)
        QApplication.instance().focusChanged.connect(self.follow)

    def follow(self, *_widgets) -> None:
        """Redraw on top after the focus moved."""
        self.raise_()
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt name)
        """Draw the ring; controls only take focus from the keyboard (TabFocus)."""
        focused = QApplication.focusWidget()
        if focused is None or not self.parentWidget().isAncestorOf(focused):
            return
        rect = QRectF(focused.rect()).translated(focused.mapTo(self.parentWidget(), focused.rect().topLeft()))
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor("#ffffff" if isinstance(focused.parentWidget(), PopUp) else style.INK), 3))
        painter.drawRoundedRect(rect.adjusted(-3.5, -3.5, 3.5, 3.5), 8, 8)
        painter.end()


class OperatorDashboard(QWidget):
    """The operator's window. Give it a LiveState with show_state(); it reports button presses as signals."""

    check_electrodes_requested = Signal()
    end_block_requested = Signal()
    stop_requested = Signal()

    def __init__(self, session_config: Mapping[str, Any]) -> None:
        super().__init__()
        self.session_config = session_config
        self.live_state = LiveState()
        QGuiApplication.styleHints().setColorScheme(Qt.ColorScheme.Light)  # same look in Windows dark mode
        self.setWindowTitle("Operator screen")
        self._paint_background(self, style.PAGE_BACKGROUND)
        self.page = QWidget(self)
        self.page.setFixedSize(PAGE_WIDTH_PX, PAGE_HEIGHT_PX)
        self.resize(PAGE_WIDTH_PX, PAGE_HEIGHT_PX)
        # Step 1: top bar, panels and bottom line.
        self._make_top_bar()
        self.twin = TwinView(self.page)
        self.fatigue = FatigueView(self.page, session_config)
        self.traces = SignalTracesView(self.page, session_config["eeg_channel_names"],
                                       session_config["eeg_sampling_rate_hz"],
                                       session_config["emg_sampling_rate_hz"], session_config["erd_channel_name"])
        self.brain = BrainMapView(self.page, session_config["eeg_channel_names"])
        self.banner_label = style.make_label(self.page, 960, 112, 532, 44, 19, "High fatigue: plan a rest",
                                             weight=600, align=Qt.AlignmentFlag.AlignVCenter)
        self.banner_label.setIndent(0)
        self.banner_label.setStyleSheet(f"color: {style.BANNER_INK}; background: {style.BANNER_FILL};"
                                        " border-radius: 6px; padding-left: 16px")
        self._make_alert_line()
        # Step 2: pop-ups (the question was created last, so it opens over the red one) and the focus ring.
        self.overexertion_popup = PopUp(self.page, style.ALERT_RED)
        self.question_popup = PopUp(self.page, style.INK)
        self._confirm_action = ""
        self.overexertion_popup.first_button.clicked.connect(lambda: self._close(self.overexertion_popup))
        self.overexertion_popup.second_button.clicked.connect(self.ask_end_block)
        self.question_popup.first_button.clicked.connect(self._confirm)
        self.question_popup.second_button.clicked.connect(lambda: self._close(self.question_popup))
        self.focus_ring = FocusRing(self.page)
        self.show_state(self.live_state)

    @staticmethod
    def _paint_background(widget: QWidget, colour: str) -> None:
        """Fill a widget with one colour."""
        palette = widget.palette()
        palette.setColor(QPalette.ColorRole.Window, QColor(colour))
        widget.setPalette(palette)
        widget.setAutoFillBackground(True)

    def _make_top_bar(self) -> None:
        """Create the texts and the three buttons of the top bar."""
        self.participant_label = style.make_label(self.page, 20, 38, 80, 21, 15, weight=700)
        self.session_label = style.make_label(self.page, 60, 38, 90, 21, 15, colour=style.SECONDARY)
        self.trial_label = style.make_label(self.page, 136, 38, 70, 21, 15, colour=style.SECONDARY)
        self.page_label = style.make_label(self.page, 203, 30, 500, 36, 26, weight=600)
        self.set_label = style.make_label(self.page, 373, 36, 80, 28, 20)
        self.repetition_label = style.make_label(self.page, 433, 36, 80, 28, 20)
        self.time_label = style.make_label(self.page, 513, 30, 90, 36, 26)
        self.stand_in_label = style.make_label(self.page, 813, 35, 141, 26, 13, "SIMULATED RESULTS", weight=600,
                                               align=Qt.AlignmentFlag.AlignCenter)
        self.stand_in_label.setStyleSheet(f"color: {style.INK}; background: {style.NEUTRAL}; border-radius: 4px")
        self.delay_icon = style.WarningIcon(self.page)
        self.delay_label = style.make_label(self.page, 981, 38, 82, 21, 15, colour=style.SECONDARY)
        self.slow_label = style.make_label(self.page, 1030, 38, 40, 21, 15, "Slow", style.SECONDARY)
        outlined = style.button_style(style.PANEL, style.INK, "1px solid #6b7680", 15)
        self.check_button = self._make_button("Check electrodes", (1090, 26, 146, 44), outlined)
        self.end_block_button = self._make_button("End block", (1246, 26, 103, 44), outlined)
        self.stop_button = self._make_button("Stop session", (1359, 20, 157, 56),
                                             style.button_style(style.INK, "#ffffff", "0", 18, 600))
        self.check_button.clicked.connect(self.check_electrodes_requested)
        self.end_block_button.clicked.connect(self.ask_end_block)
        self.stop_button.clicked.connect(self.ask_stop)

    def _make_button(self, text: str, rect_px: tuple[int, int, int, int], style_sheet: str) -> QPushButton:
        """Top-bar button."""
        button = QPushButton(text, self.page)
        button.setGeometry(*rect_px)
        button.setStyleSheet(style_sheet)
        button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        button.setAutoDefault(True)
        return button

    def _make_alert_line(self) -> None:
        """Create the alert texts and the footer."""
        style.make_label(self.page, 20, 817, 45, 21, 15, "Alerts", style.SECONDARY)
        self.alert_labels = [style.make_label(self.page, 86, 817, 10, 21, 15) for _ in range(ALERT_LINE_COUNT)]
        style.make_label(self.page, 1296, 817, 220, 21, 15, "Decision support, not diagnosis", style.SECONDARY,
                         align=Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)

    def show_state(self, live_state: LiveState) -> None:
        """Show one LiveState on all parts of the page. An open pop-up stays open."""
        self.live_state = live_state
        self._show_top_bar(live_state)
        self.twin.show_state(live_state)
        self.fatigue.show_state(live_state)
        self.traces.show_state(live_state)
        self.brain.show_state(live_state)
        is_high = live_state.fatigue_level == "high" and self.fatigue.badge_label.isVisibleTo(self.fatigue)
        self.banner_label.setVisible(is_high)
        self._show_alerts(live_state.alerts)
        page = live_state.page
        self.check_button.setEnabled(page == "break")
        self.end_block_button.setEnabled(live_state.set_number is not None and page != "recovery_rest")

    def _page_text(self, live_state: LiveState) -> str:
        """Return what the participant sees now, in the brief's words."""
        cue = CUE_SYMBOLS.get(live_state.cue_label, "")
        time_left = ""
        if live_state.time_left_s is not None:
            minutes, seconds = divmod(int(live_state.time_left_s), 60)
            time_left = f", {minutes}:{seconds:02d} left"
        if live_state.page == "video":
            return "Video"
        if live_state.page == "baseline":
            return f"Measuring resting level {cue}{time_left}"
        if live_state.page == "decoder_calibration":
            return (f"Learning movements {cue}, {live_state.repetition_number} / "
                    f"{self.session_config['calibration_trial_count']}")
        if live_state.page == "exercise_set":
            return f"Exercise set {cue}"
        if live_state.page == "recovery_rest":
            rest_count = len(self.session_config["recovery_rest_durations_min"])
            return f"Recovery {live_state.recovery_rest_number} / {rest_count} {cue}{time_left}"
        return "Break" if live_state.page == "break" else ""

    def _show_top_bar(self, live_state: LiveState) -> None:
        """Lay out the top bar from the real text widths, with the gaps of the design."""
        number = live_state.repetition_number
        is_calibration = live_state.page == "decoder_calibration"
        # Step 1: the left part flows: (label, text, gap after it). Hidden parts take no room.
        flow = (
            (self.participant_label, live_state.participant_code, 14),
            (self.session_label, None if live_state.session_number is None else
                f"Session {live_state.session_number}", 14),
            (self.trial_label, None if live_state.trial_number is None else
                f"Trial {live_state.trial_number}", TOP_GAP_PX),
            (self.page_label, self._page_text(live_state), 16),
            (self.set_label, None if live_state.set_number is None else f"Set {live_state.set_number}", 16),
            (self.repetition_label, None if number is None or is_calibration else
                f"{number} / {self.session_config['fatigue_set_repetition_count']}", 16),
            (self.time_label, None if live_state.session_time_s is None else
                clock_text(live_state.session_time_s), 0),
        )
        left_px = 20.0
        for label, text, gap_px in flow:
            if label is self.time_label:
                left_px += TOP_GAP_PX - 16
            label.setVisible(bool(text))
            if not text:
                continue
            label.setText(text)
            width_px = QFontMetricsF(label.font()).horizontalAdvance(text)
            label.setGeometry(round(left_px), label.y(), math.ceil(width_px) + 1, label.height())
            left_px += width_px + gap_px
        # Step 2: the delay, right aligned before the buttons; too slow adds an icon and a word.
        is_slow = (live_state.latency_ms or 0) > self.session_config["max_latency_ms"]
        delay = style.MISSING if live_state.latency_ms is None else f"{round(live_state.latency_ms)} ms"
        self.delay_label.setText(f"Delay {delay}")
        delay_width_px = math.ceil(QFontMetricsF(self.delay_label.font()).horizontalAdvance(self.delay_label.text()))
        right_px = DELAY_RIGHT_PX
        self.slow_label.setVisible(is_slow)
        self.delay_icon.setVisible(is_slow)
        if is_slow:
            right_px -= self.slow_label.width()
            self.slow_label.move(right_px, self.slow_label.y())
            right_px -= 8
        delay_left_px = right_px - delay_width_px
        self.delay_label.setGeometry(delay_left_px, self.delay_label.y(), delay_width_px + 1, 21)
        if is_slow:
            delay_left_px -= 22
            self.delay_icon.move(delay_left_px, 41)
        # Step 3: the stand-in tag sits one gap left of the delay.
        self.stand_in_label.setVisible(bool(live_state.is_stand_in))
        self.stand_in_label.move(delay_left_px - TOP_GAP_PX - self.stand_in_label.width(), self.stand_in_label.y())

    def _show_alerts(self, alerts: tuple[tuple[float, str], ...]) -> None:
        """Show up to four alerts, newest first and semi-bold."""
        left_px = 85.8
        for index, label in enumerate(self.alert_labels):
            label.setVisible(index < len(alerts))
            if index >= len(alerts):
                continue
            session_time_s, text = alerts[index]
            label.setText(f"{clock_text(session_time_s)} {text}")
            label.setFont(style.page_font(15, 600 if index == 0 else 400))
            width_px = QFontMetricsF(label.font()).horizontalAdvance(label.text())
            label.setGeometry(round(left_px), 817, math.ceil(width_px) + 1, 21)
            left_px += width_px + TOP_GAP_PX

    def show_overexertion(self, borg_rating: int | None = None) -> None:
        """Open the red pop-up: by fatigue score (no rating given) or by Borg rating. It does not take focus.

        An open question is closed first, so no hidden button keeps the focus.
        """
        if not self.question_popup.isHidden():
            self._close(self.question_popup)
        if borg_rating is None:
            text = f"Fatigue score {score_text(self.live_state.fatigue_score)} / 10. Stop the set and rest."
            self.overexertion_popup.open("Overexertion", text, "Acknowledge", "End block")
        else:
            text = f"Borg {borg_rating}. The fatigue block ends, recovery starts."
            self.overexertion_popup.open("Overexertion", text, "Acknowledge")

    def ask_end_block(self) -> None:
        """Ask before ending the block."""
        self._ask("End block?", "Recovery starts now.", "End block")

    def ask_stop(self) -> None:
        """Ask before stopping the session."""
        self._ask("Stop session?", "Recorded data is kept.", "Stop session")

    def _ask(self, title: str, text: str, action: str) -> None:
        """Open a question with the focus on Cancel."""
        self._confirm_action = action
        self.question_popup.open(title, text, action, "Cancel")
        self.question_popup.second_button.setFocus(Qt.FocusReason.TabFocusReason)

    def _confirm(self) -> None:
        """Close both pop-ups and report the confirmed action."""
        self._close(self.question_popup, self.overexertion_popup)
        (self.end_block_requested if self._confirm_action == "End block" else self.stop_requested).emit()

    def _close(self, *popups: PopUp) -> None:
        """Hide pop-ups without letting Qt pass the focus on, or the space bar would press the next button."""
        focused = self.focusWidget()
        if focused is not None and focused.parentWidget() in popups:
            focused.clearFocus()
        for popup in popups:
            popup.hide()

    def reset(self) -> None:
        """Start clean for a new session: no pop-up, no samples, start signals, arm straight."""
        self._close(self.question_popup, self.overexertion_popup)
        self.traces.reset()
        self.twin.arm.jump_to(40.0)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 (Qt name)
        """Esc answers an open question with Cancel."""
        if event.key() == Qt.Key.Key_Escape and self.question_popup.isVisibleTo(self):
            self._close(self.question_popup)
        else:
            super().keyPressEvent(event)

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802 (Qt name)
        """Keep the fixed page in the middle of the window."""
        self.page.move(max(0, (self.width() - PAGE_WIDTH_PX) // 2), max(0, (self.height() - PAGE_HEIGHT_PX) // 2))
        super().resizeEvent(event)
