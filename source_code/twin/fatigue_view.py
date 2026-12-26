"""Fatigue score, level, trend of the session and Borg ratings (Flow 7.8, fatigue)."""

import math
from collections.abc import Mapping
from typing import Any

import pyqtgraph as pg
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter
from PySide6.QtWidgets import QWidget

from source_code.twin import dashboard_style as style
from source_code.twin.realtime_pipeline import LiveState, empty_panel_reason

OVEREXERTION_SCORE = 0.75  # stage 2 moves this to config/session.yaml (MASTERPLAN section 9)
AXIS_STEP_S = 300
TREND_RECT = (960, 166, 532, 235)
# The design draws the trend in 530 x 220 units, scaled by 532 / 530 and centred in TREND_RECT.
UNIT_PX = 532 / 530
MARGIN_UNITS = (235 / UNIT_PX - 220) / 2
PLOT_LEFT, PLOT_WIDTH, ZERO_Y, UNITS_PER_POINT = 28, 462, 196, 18.6
BADGES = {"low": ("LOW", "#0aac23", "#111417"), "moderate": ("MODERATE", "#fbb315", "#111417"),
          "high": ("HIGH", style.ALERT_RED, "#ffffff")}
BORG_CELL_COUNT, BORG_PITCH_PX = 20, 26.75


def score_text(fatigue_score: float) -> str:
    """Return the score as shown on screen: 10 x f, cut (not rounded) to one decimal.

    Inputs: fatigue_score (f, 0-1).
    Output: text, e.g. "6.5" for f = 0.658.
    Assumptions: none.
    """
    tenths = math.floor(round(fatigue_score * 100, 6))  # round() removes float noise before the cut
    return f"{tenths / 10:.1f}"


def time_axis(first_time_s: float, newest_time_s: float) -> tuple[int, int]:
    """Return the trend axis: whole 5-minute steps that hold all points.

    Inputs: first_time_s, newest_time_s (session time of the first and the newest score, s).
    Output: (start_s, length_s).
    Assumptions: none.
    """
    start_s = int(first_time_s // AXIS_STEP_S) * AXIS_STEP_S
    return start_s, max(1, math.ceil((newest_time_s - start_s) / AXIS_STEP_S)) * AXIS_STEP_S


def clock_text(time_s: float) -> str:
    """Return a session time as MM:SS.

    Inputs: time_s (s).
    Output: text, e.g. "08:09".
    Assumptions: none.
    """
    return f"{int(time_s) // 60:02d}:{int(time_s) % 60:02d}"


def _trend_px(x_units: float, y_units: float) -> tuple[float, float]:
    """Page position of a point of the design's trend drawing."""
    return TREND_RECT[0] + x_units * UNIT_PX, TREND_RECT[1] + (y_units + MARGIN_UNITS) * UNIT_PX


class FatigueView(style.Panel):
    """Panel with the fatigue score on the left, the trend and the Borg ratings on the right."""

    def __init__(self, parent: QWidget, session_config: Mapping[str, Any]) -> None:
        super().__init__(parent, (646, 92, 870, 396))
        self._borg_count = 0
        # Step 1: score column.
        style.make_label(self, 670, 112, 120, 22, 16, "Fatigue", style.SECONDARY)
        self.score_label = style.make_label(self, 670, 120, 215, 166, 124, weight=600)
        font = self.score_label.font()
        font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, -3)
        self.score_label.setFont(font)
        self.reason_label = style.make_label(self, 670, 160, 262, 90, 20, colour=style.SECONDARY, weight=600,
                                             wrap=True)
        self.out_of_label = style.make_label(self, 839, 226, 50, 36, 26, "/ 10", style.SECONDARY)
        self.badge_label = style.make_label(self, 670, 273, 100, 46, 26, weight=600,
                                            align=Qt.AlignmentFlag.AlignCenter)
        self.repetitions_label = style.make_label(self, 670, 421, 262, 24, 17)
        self.weight_label = style.make_label(self, 670, 447, 262, 20, 14, colour=style.SECONDARY)
        # Step 2: trend plot in the design's drawing units.
        self.plot = self._make_plot(session_config)
        right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop
        for text, y_px in (("0", 360), ("10", 174)):
            style.make_label(self, 950, y_px, 30, 18, 13, text, style.SECONDARY, align=right)
        for text, y_px in (("3.3", 299), ("6.6", 238), ("7.5", 219)):
            style.make_label(self, 1459, y_px, 26, 18, 13, text, style.SECONDARY)
        self.tick_labels = []
        for tick_index in range(6):
            x_px, y_px = _trend_px(PLOT_LEFT + tick_index * PLOT_WIDTH / 5, 215)
            self.tick_labels.append(style.make_label(
                self, x_px - 24, y_px - 14, 48, 18, 13, colour=style.SECONDARY,
                align=Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop))
        self.trend_reason_label = style.make_label(self, 988, 260, 462, 24, 15, colour=style.SECONDARY,
                                                   align=Qt.AlignmentFlag.AlignCenter)
        # Step 3: Borg ratings.
        style.make_label(self, 960, 411, 120, 22, 16, "Borg rating", style.SECONDARY)
        self.borg_labels = [style.make_label(self, 960 + index * BORG_PITCH_PX, 441, 24, 25, 18, weight=600,
                                             align=Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
                            for index in range(BORG_CELL_COUNT)]

    def _make_plot(self, session_config: Mapping[str, Any]) -> pg.GraphicsView:
        """Plot with the fixed lines; keeps the trend curve and the dot for later."""
        plot = pg.GraphicsView(self, background=style.PANEL)
        plot.setGeometry(TREND_RECT[0] - 646, TREND_RECT[1] - 92, *TREND_RECT[2:])
        plot.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        view_box = pg.ViewBox(enableMouse=False, enableMenu=False, defaultPadding=0, invertY=True)
        plot.setCentralItem(view_box)
        view_box.setRange(xRange=(0, 530), yRange=(-MARGIN_UNITS, 220 + MARGIN_UNITS), padding=0)
        lines = [(0, style.NEUTRAL, 1, False), (10, style.NEUTRAL, 1, False),
                 (10 * session_config["level_cutoff_low"], "#fbb315", 1.5, False),
                 (10 * session_config["level_cutoff_high"], "#dc3c3d", 1.5, False),
                 (10 * OVEREXERTION_SCORE, style.ALERT_RED, 1.5, True)]
        for score, colour, width_px, is_dashed in lines:
            pen = pg.mkPen(colour, width=width_px)
            if is_dashed:
                pen.setDashPattern([4, 2.7])  # in pen widths: 6 px on, 4 px off
                pen.setCapStyle(Qt.PenCapStyle.FlatCap)
            y_units = ZERO_Y - score * UNITS_PER_POINT
            view_box.addItem(pg.PlotCurveItem([PLOT_LEFT, PLOT_LEFT + PLOT_WIDTH], [y_units, y_units], pen=pen,
                                              antialias=True))
        self.curve = pg.PlotCurveItem(pen=pg.mkPen(style.INK, width=3), antialias=True)
        self.dot = pg.ScatterPlotItem(size=12, pen=pg.mkPen(style.INK, width=2), antialias=True)
        view_box.addItem(self.curve)
        view_box.addItem(self.dot)
        return plot

    def show_state(self, live_state: LiveState) -> None:
        """Show score, level, weights, trend and Borg ratings, or why there is no score."""
        reason = empty_panel_reason(live_state, "fatigue")
        fatigue_score = None if reason else live_state.fatigue_score
        level = None if fatigue_score is None else live_state.fatigue_level
        # Step 1: score, "/ 10" behind its real width, and the level badge.
        text = "" if fatigue_score is None else score_text(fatigue_score)
        self.score_label.setText(text)
        self.reason_label.setText(reason or (style.MISSING if fatigue_score is None else ""))
        self.out_of_label.setVisible(fatigue_score is not None)
        advance_px = QFontMetricsF(self.score_label.font()).horizontalAdvance(text)
        self.out_of_label.move(round(670 - 646 + advance_px + 10), self.out_of_label.y())
        self.badge_label.setVisible(level is not None)
        if level is not None:
            word, fill, ink = BADGES[level]
            self.badge_label.setText(word)
            self.badge_label.resize(math.ceil(QFontMetricsF(self.badge_label.font()).horizontalAdvance(word)) + 36, 46)
            self.badge_label.setStyleSheet(f"color: {ink}; background: {fill}; border-radius: 6px")
        # Step 2: repetitions to HIGH and the decision weight.
        repetitions = None if reason else live_state.repetitions_to_high
        self.repetitions_label.setText(
            f"Repetitions to HIGH: <b>{style.MISSING if repetitions is None else repetitions}</b>")
        alpha = None if fatigue_score is None else live_state.fusion_weight_alpha
        self.weight_label.setText(style.MISSING if alpha is None else
                                  f"Brain {round(100 * alpha)} %, muscle {100 - round(100 * alpha)} %")
        self._show_trend(() if reason else live_state.fatigue_trend, level)
        self.trend_reason_label.setText(reason or "")
        # Step 3: Borg cells (shown even without a score).
        self._borg_count = len(live_state.borg_ratings)
        for index, label in enumerate(self.borg_labels):
            label.setText(str(live_state.borg_ratings[index]) if index < self._borg_count else "")
        self.update()

    def _show_trend(self, trend: tuple[tuple[float, float], ...], level: str | None) -> None:
        """Draw (session_time_s, f) points and the time labels; the last point gets the level colour."""
        start_s, length_s = time_axis(trend[0][0], trend[-1][0]) if trend else (AXIS_STEP_S, AXIS_STEP_S)
        x_units = [PLOT_LEFT + (time_s - start_s) / length_s * PLOT_WIDTH for time_s, _ in trend]
        y_units = [ZERO_Y - 10 * fatigue_score * UNITS_PER_POINT for _, fatigue_score in trend]
        self.curve.setData(x_units, y_units)
        self.dot.setData(x_units[-1:], y_units[-1:],
                         brush=pg.mkBrush(style.LEVEL_COLOURS.get(level, style.CONTROL_BORDER)))
        for tick_index, label in enumerate(self.tick_labels):
            label.setText(clock_text(start_s + tick_index * length_s / 5))

    def paint_content(self, painter: QPainter) -> None:
        """Draw the 20 Borg cells."""
        painter.setPen(Qt.PenStyle.NoPen)
        for index in range(BORG_CELL_COUNT):
            painter.setBrush(QColor(style.NEUTRAL if index < self._borg_count else "#f3f5f7"))
            painter.drawRoundedRect(QRectF(960 + index * BORG_PITCH_PX, 438, 23.75, 30), 3, 3)
