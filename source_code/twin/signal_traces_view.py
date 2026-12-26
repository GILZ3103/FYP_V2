"""Traces of biceps, triceps and 1 to 3 EEG sites, each a sweep of the last 10 s (Flow 7.8, traces)."""

from collections.abc import Sequence

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QComboBox, QPushButton, QWidget

from source_code.twin import dashboard_style as style
from source_code.twin.realtime_pipeline import LiveState

WINDOW_S, GAP_S = 10.0, 0.25
SCALE_STEPS_UV = (10, 20, 50, 100, 150, 200, 300, 500)
START_SCALE_UV = {"EMG": 150, "EEG": 20}  # smallest scale, so that quiet noise is not blown up
SCALE_PERCENTILE = 99
MUSCLE_NAMES = ("Biceps", "Triceps")
MAX_EEG_ROWS = 3
PREFERRED_EEG_SITES = ("C3", "C4", "Cz")  # order in which "Add EEG" picks a site
ROWS_TOP_PX, ROWS_BOTTOM_PX = 516, 782
PLOT_WIDTH_PX, MAX_PLOT_HEIGHT_PX = 606, 76
MENU_STYLE = (f"QComboBox {{ background: {style.PANEL}; color: {style.INK}; border: 1px solid {style.CONTROL_BORDER};"
              " border-radius: 6px; padding-left: 12px; font-family: 'Segoe UI'; font-size: 17px; font-weight: 600; }"
              "QComboBox::drop-down { border: 0; width: 24px; } QComboBox::down-arrow { image: none; }"
              f"QComboBox QAbstractItemView {{ background: {style.PANEL}; color: {style.INK};"
              f" selection-background-color: {style.NEUTRAL}; selection-color: {style.INK}; outline: none; }}")


class SweepBuffer:
    """Ring buffer of one signal; new samples overwrite the oldest, left to right."""

    def __init__(self, sampling_rate_hz: int, window_s: float = WINDOW_S, gap_s: float = GAP_S) -> None:
        self.values_uv = np.full(round(sampling_rate_hz * window_s), np.nan)
        self.gap_sample_count = round(sampling_rate_hz * gap_s)
        self.write_index = 0

    def add(self, samples_uv: np.ndarray) -> None:
        """Write samples (µV) at the write position; of a longer chunk only the newest window stays."""
        window_sample_count = self.values_uv.size
        kept_uv = np.asarray(samples_uv, dtype=float)[-window_sample_count:]
        start_index = self.write_index + len(samples_uv) - kept_uv.size
        self.values_uv[(start_index + np.arange(kept_uv.size)) % window_sample_count] = kept_uv
        self.write_index = (start_index + kept_uv.size) % window_sample_count

    def clear(self) -> None:
        """Forget all samples."""
        self.values_uv[:] = np.nan
        self.write_index = 0

    def displayed_uv(self) -> np.ndarray:
        """Return the window as drawn: NaN in the gap ahead of the write position."""
        shown_uv = self.values_uv.copy()
        shown_uv[(self.write_index + np.arange(self.gap_sample_count)) % shown_uv.size] = np.nan
        return shown_uv


class SignalMenu(QComboBox):
    """Signal menu with the design's chevron."""

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt name)
        """Draw the menu, then the chevron."""
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(style.INK), 2))
        right_px = self.width() - 6
        painter.drawPolyline([QPointF(right_px - 9, 18), QPointF(right_px - 5, 22), QPointF(right_px - 1, 18)])
        painter.end()


def auto_scale_uv(values_uv: np.ndarray, start_scale_uv: int) -> int:
    """Return the smallest scale step that holds the 99th percentile of |signal|, at least the start scale.

    Inputs: values_uv (the 10 s buffer, NaN = no sample yet); start_scale_uv.
    Output: a value of SCALE_STEPS_UV (the largest one if the signal is larger still).
    Assumptions: none.
    """
    finite_uv = np.abs(values_uv[np.isfinite(values_uv)])
    needed_uv = max(start_scale_uv, np.percentile(finite_uv, SCALE_PERCENTILE) if finite_uv.size else 0)
    return next((step_uv for step_uv in SCALE_STEPS_UV if step_uv >= needed_uv), SCALE_STEPS_UV[-1])


class TraceRow:
    """Widgets of one trace. A muscle row has a fixed name, an EEG row a menu and possibly a button."""

    def __init__(self, panel: "SignalTracesView", muscle_name: str | None = None, eeg_signal_names: Sequence[str] = (),
                 eeg_row_number: int = 0) -> None:
        # Step 1: name or menu.
        self.menu = self.name_label = self.button = None
        if muscle_name:
            self.name_label = style.make_label(panel, 57, 0, 100, 24, 17, muscle_name, weight=600)
        else:
            self.menu = SignalMenu(panel)
            self.menu.addItems(eeg_signal_names)
            self.menu.resize(124, 40)
            self.menu.setStyleSheet(MENU_STYLE)
            self.menu.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            self.menu.setAccessibleName(f"EEG signal {eeg_row_number}")
        self.muscle_name = muscle_name
        # Step 2: plot, without axes, mouse or menus; the pen is exactly 1 px and not smoothed (speed).
        self.plot = pg.GraphicsView(panel, background=style.PANEL)
        self.plot.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.plot.setAntialiasing(False)
        self.view_box = pg.ViewBox(enableMouse=False, enableMenu=False, defaultPadding=0)
        self.plot.setCentralItem(self.view_box)
        self.baseline = pg.InfiniteLine(pos=0, angle=0, pen=pg.mkPen(style.DIVIDER, width=1))
        colour = style.MUSCLE_TRACE if muscle_name else style.BRAIN_TRACE
        self.curve = pg.PlotDataItem(connect="finite", antialias=False, pen=pg.mkPen(colour, width=1))
        self.view_box.addItem(self.baseline)
        self.view_box.addItem(self.curve)
        self.curve.setDownsampling(auto=True, method="peak")
        self.lost_label = style.make_label(panel, 188, 0, PLOT_WIDTH_PX, 22, 15, "EEG signal lost",
                                           style.SECONDARY, align=Qt.AlignmentFlag.AlignCenter)
        # Step 3: scale text, or the poor-signal mark in its place.
        self.scale_label = style.make_label(panel, 800, 0, 86, 21, 15,
                                            align=Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
        self.poor_icon = style.WarningIcon(panel)
        self.poor_label = style.make_label(panel, 819, 0, 74, 18, 13, "Poor signal")
        # Step 4: "Add EEG" on the first EEG row, "Remove" on the others.
        if eeg_row_number:
            self.button = QPushButton("Add EEG" if eeg_row_number == 1 else "Remove", panel)
            self.button.resize(84, 36)
            self.button.setStyleSheet(style.button_style(style.PANEL, style.INK, "1px solid #6b7680", 15)
                                      + "QPushButton { padding: 0; }")
            self.button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            self.button.setAutoDefault(True)
            self.button.setAccessibleName("Add EEG" if eeg_row_number == 1 else f"Remove EEG {eeg_row_number}")
        self.scale_uv = START_SCALE_UV["EMG" if muscle_name else "EEG"]

    @property
    def signal_name(self) -> str:
        """Name of the shown signal, as in the buffers."""
        return self.muscle_name or self.menu.currentText()

    def widgets(self) -> list[QWidget]:
        """All widgets of the row."""
        parts = (self.menu, self.name_label, self.button, self.plot, self.lost_label, self.scale_label,
                 self.poor_icon, self.poor_label)
        return [widget for widget in parts if widget is not None]

    def place(self, centre_px: float, row_height_px: float) -> None:
        """Centre everything of the row on centre_px (panel pixels)."""
        plot_height_px = min(MAX_PLOT_HEIGHT_PX, int(row_height_px - 6))
        places = ((self.menu, 24, 40), (self.name_label, 37, 24), (self.plot, 168, plot_height_px),
                  (self.lost_label, 168, 22), (self.scale_label, 780, 21), (self.poor_icon, 780, 14),
                  (self.poor_label, 799, 18), (self.button, 872, 36))
        for widget, left_px, height_px in places:
            if widget is None:
                continue
            if widget is self.plot:
                widget.setGeometry(left_px, round(centre_px - height_px / 2), PLOT_WIDTH_PX, height_px)
            else:
                widget.move(left_px, round(centre_px - height_px / 2))


class SignalTracesView(style.Panel):
    """Panel with 2 muscle and 1 to 3 EEG traces; keeps 10 s of all signals so an added trace is full at once."""

    def __init__(self, parent: QWidget, eeg_channel_names: Sequence[str], eeg_sampling_rate_hz: int,
                 emg_sampling_rate_hz: int, start_eeg_channel_name: str) -> None:
        super().__init__(parent, (20, 504, 980, 290))
        self._eeg_signal_names = [f"EEG {name}" for name in eeg_channel_names]
        self._start_eeg_signal = f"EEG {start_eeg_channel_name}"
        self.buffers = {name: SweepBuffer(eeg_sampling_rate_hz if name.startswith("EEG") else emg_sampling_rate_hz)
                        for name in (*MUSCLE_NAMES, *self._eeg_signal_names)}
        self._poor_signal_sites: tuple[str, ...] = ()
        self._is_eeg_signal_lost = False
        self.eeg_row_count = 1
        self.rows = [TraceRow(self, muscle_name=name) for name in MUSCLE_NAMES]
        self.rows += [TraceRow(self, eeg_signal_names=self._eeg_signal_names, eeg_row_number=number)
                      for number in range(1, MAX_EEG_ROWS + 1)]
        for row_index, row in enumerate(self.rows[len(MUSCLE_NAMES):], start=len(MUSCLE_NAMES)):
            row.menu.currentTextChanged.connect(lambda _name, row=row: self._draw(row))
            if row_index == len(MUSCLE_NAMES):
                row.button.clicked.connect(lambda _checked=False: self.add_eeg())
            else:
                row.button.clicked.connect(lambda _checked=False, row_index=row_index: self.remove_eeg(row_index))
        self.reset()

    def shown_rows(self) -> list[TraceRow]:
        """The rows on screen, top to bottom."""
        return self.rows[:len(MUSCLE_NAMES) + self.eeg_row_count]

    def reset(self) -> None:
        """Forget all samples and go back to one EEG trace."""
        for buffer in self.buffers.values():
            buffer.clear()
        self.eeg_row_count = 1
        self.set_signal(len(MUSCLE_NAMES), self._start_eeg_signal)
        self._layout_rows()

    def set_signal(self, row_index: int, signal_name: str) -> None:
        """Choose the site of an EEG row (row_index 2-4), as the operator does with its menu."""
        self.rows[row_index].menu.setCurrentText(signal_name)

    def add_eeg(self) -> None:
        """Add one EEG row with the first preferred site that is not shown; nothing at 3 rows."""
        if self.eeg_row_count == MAX_EEG_ROWS:
            return
        shown = {row.signal_name for row in self.shown_rows()}
        candidates = [*(f"EEG {site}" for site in PREFERRED_EEG_SITES), *self._eeg_signal_names]
        self.set_signal(len(self.shown_rows()), next(
            name for name in candidates if name in self._eeg_signal_names and name not in shown))
        self.eeg_row_count += 1
        self._layout_rows()

    def remove_eeg(self, row_index: int) -> None:
        """Take away the EEG row at row_index (3 or 4); the later rows move up."""
        kept = [row.signal_name for row in self.shown_rows()]
        del kept[row_index]
        if self.rows[row_index].button.hasFocus() or self.focusWidget() is self.rows[row_index].button:
            self.rows[row_index].button.clearFocus()
        for later_index in range(row_index, len(kept)):
            self.set_signal(later_index, kept[later_index])
        self.eeg_row_count -= 1
        self._layout_rows()

    def show_state(self, live_state: LiveState) -> None:
        """Store the new samples of all signals and redraw the shown traces."""
        self._poor_signal_sites = live_state.poor_signal_sites
        self._is_eeg_signal_lost = live_state.is_eeg_signal_lost
        for name, buffer in self.buffers.items():
            if live_state.is_eeg_signal_lost and name.startswith("EEG"):
                buffer.clear()
            elif name in live_state.new_samples_uv:
                buffer.add(live_state.new_samples_uv[name])
        for row in self.shown_rows():
            self._draw(row)

    def paint_content(self, painter: QPainter) -> None:
        """Draw the dividers between the rows."""
        row_height_px = self._row_height_px()
        for row_number in range(1, len(self.shown_rows())):
            y_px = round(ROWS_TOP_PX + row_number * (row_height_px + 1) - 1)
            painter.fillRect(44, y_px, 932, 1, QColor(style.DIVIDER))

    def _row_height_px(self) -> float:
        """Equal share of the inner height, without the 1 px dividers."""
        row_count = len(self.shown_rows())
        return (ROWS_BOTTOM_PX - ROWS_TOP_PX - (row_count - 1)) / row_count

    def _layout_rows(self) -> None:
        """Show, hide, place and redraw the rows."""
        row_height_px = self._row_height_px()
        shown_count = len(self.shown_rows())
        for row_index, row in enumerate(self.rows):
            is_shown = row_index < shown_count
            is_add_full = row.button is not None and row_index == len(MUSCLE_NAMES) and \
                self.eeg_row_count == MAX_EEG_ROWS
            for widget in row.widgets():
                is_visible = is_shown and not (widget is row.button and is_add_full)
                if not is_visible and self.focusWidget() is widget:
                    widget.clearFocus()  # or Qt passes the focus to the next control
                widget.setVisible(is_visible)
            if is_shown:
                top_px = ROWS_TOP_PX - self.origin[1] + row_index * (row_height_px + 1)
                row.place(top_px + row_height_px / 2, row_height_px)
                self._draw(row)
        self.update()

    def _draw(self, row: TraceRow) -> None:
        """Redraw one trace with its own scale; values beyond it stop at the row edge."""
        name = row.signal_name
        buffer = self.buffers[name]
        is_eeg = name.startswith("EEG")
        # Step 1: the scale value sits 36/38 of the way from the middle to the row edge.
        row.scale_uv = auto_scale_uv(buffer.values_uv, START_SCALE_UV["EEG" if is_eeg else "EMG"])
        row.view_box.setRange(xRange=(0, buffer.values_uv.size), yRange=(-row.scale_uv * 38 / 36,
                              row.scale_uv * 38 / 36), padding=0)
        row.curve.setData(np.clip(buffer.displayed_uv(), -row.scale_uv * 37 / 36, row.scale_uv * 37 / 36))
        row.scale_label.setText(f"±{row.scale_uv} µV")
        # Step 2: the two warnings.
        is_poor = is_eeg and name.removeprefix("EEG ") in self._poor_signal_sites
        is_lost = is_eeg and self._is_eeg_signal_lost
        row.scale_label.setVisible(not is_poor)
        row.poor_icon.setVisible(is_poor)
        row.poor_label.setVisible(is_poor)
        row.lost_label.setVisible(is_lost)
        row.baseline.setVisible(not is_lost)  # it would run through the text
