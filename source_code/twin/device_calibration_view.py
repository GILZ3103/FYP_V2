"""Electrode table for the operator's device calibration page: which EEG sites still need gel (Flow 7.8, page 2).

Only draws. The limits and the blocking rule are in device_calibration.py. The caller measures the impedance and
passes it to show_impedance().
"""

import math
from collections.abc import Mapping
from typing import Any

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QHBoxLayout, QHeaderView, QLabel, QPushButton, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from source_code.twin.device_calibration import find_blocking_sites, impedance_colour

TABLE_HEADINGS = ("Electrode", "Position", "kΩ", "Status", "What to do")
IMPEDANCE_COLUMN, STATUS_COLUMN = TABLE_HEADINGS.index("kΩ"), TABLE_HEADINGS.index("Status")
ROW_NAMES = {"FC": "Front", "C": "Centre", "CP": "Back"}
DOT_COLOURS = {"green": "#0aac23", "yellow": "#fbb315", "red": "#dc3c3d"}
QUIET_TEXT, STRONG_TEXT = "#a8a8a8", "#ffffff"  # strong = this site still blocks
DOT_SIZE_PX = 9
COLUMN_WIDTHS_PX = (78, 116, 56, 104)  # "What to do" gets the rest
# About a third of the 1536 x 864 operator screen, so the EMG check fits beside it.
PANEL_WIDTH_PX, PANEL_HEIGHT_PX = 520, 480

STYLE_SHEET = """
QWidget { background: #202020; color: #ffffff; font-family: "Segoe UI"; font-size: 13px; }
QLabel#device { color: #a8a8a8; font-size: 12px; }
QLabel#summary { font-size: 17px; font-weight: 600; }
QTableWidget { border: none; }
QHeaderView, QHeaderView::section { background: #202020; }
QHeaderView::section { color: #a8a8a8; border: none; border-bottom: 1px solid #4a4a4a; padding: 3px 8px;
                       font-size: 12px; }
QTableWidget::item { border-bottom: 1px solid #2d2d2d; padding: 0 8px; }
QPushButton { border: 1px solid #6a6a6a; border-radius: 6px; padding: 5px 16px; }
QPushButton:hover { background: #2d2d2d; }
QPushButton#primary { background: #f0f0f0; color: #000000; border-color: #f0f0f0; font-weight: 600; }
QPushButton#primary:disabled { background: #2a2a2a; color: #969696; border-color: #3a3a3a; }
QPushButton:focus, QPushButton#primary:focus { border: 2px solid #4da3ff; padding: 4px 15px; }
"""


def status_dot(colour_code: str) -> QIcon:
    """Return a small round icon in one colour, drawn at 4 times its size so it stays sharp.

    Inputs: colour_code (hex). Output: QIcon.
    Assumptions: none.
    """
    pixmap = QPixmap(DOT_SIZE_PX * 4, DOT_SIZE_PX * 4)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(colour_code))
    painter.drawEllipse(pixmap.rect())
    painter.end()
    return QIcon(pixmap)


def describe_position(site_name: str) -> str:
    """Return where a site is, e.g. "CP4" → "Back, right" (odd = left, even = right, z = middle).

    Inputs: site_name (a 10-10 name in the FC, C or CP row). Output: the description.
    Assumptions: none.
    """
    row_letters, column = site_name[:-1], site_name[-1]
    side = "middle" if column == "z" else "left" if int(column) % 2 else "right"
    return f"{ROW_NAMES[row_letters]}, {side}"


class ElectrodeTable(QWidget):
    """One row per EEG site, a summary of the sites that block, and the Recalibrate and Continue buttons.

    Signals:
        recalibrate_requested(): the caller measures again and calls show_impedance().
        continue_requested(): every site is good enough.
    """

    recalibrate_requested = Signal()
    continue_requested = Signal()

    def __init__(self, session_config: Mapping[str, Any]) -> None:
        """Build the table with no measurements yet, so every site blocks. Assumptions: A43."""
        super().__init__()
        self._session_config = session_config
        self.setWindowTitle("Electrode check")
        self.setStyleSheet(STYLE_SHEET)

        self.setFixedSize(PANEL_WIDTH_PX, PANEL_HEIGHT_PX)
        self._dots = {colour: status_dot(colour_code) for colour, colour_code in DOT_COLOURS.items()}

        self._summary = QLabel(objectName="summary", wordWrap=True)
        self._table = QTableWidget(len(session_config["eeg_channel_names"]), len(TABLE_HEADINGS))
        self._table.setHorizontalHeaderLabels(TABLE_HEADINGS)
        self._table.horizontalHeader().setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self._table.horizontalHeaderItem(IMPEDANCE_COLUMN).setTextAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._table.verticalHeader().hide()
        self._table.setShowGrid(False)
        self._table.setIconSize(QSize(DOT_SIZE_PX, DOT_SIZE_PX))
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self._table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        for column, width_px in enumerate(COLUMN_WIDTHS_PX):
            self._table.setColumnWidth(column, width_px)
        self._table.horizontalHeader().setStretchLastSection(True)
        self._table.verticalHeader().setMinimumSectionSize(18)
        self._table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)  # all 16 rows always fit
        self._recalibrate_button = QPushButton("Recalibrate")
        self._recalibrate_button.clicked.connect(self.recalibrate_requested)
        self._continue_button = QPushButton("Continue", objectName="primary")
        self._continue_button.clicked.connect(self.continue_requested)

        button_row = QHBoxLayout()
        button_row.addStretch()
        button_row.addWidget(self._recalibrate_button)
        button_row.addWidget(self._continue_button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 14)
        layout.addWidget(QLabel("EEG  ·  g.Nautilus PRO", objectName="device"))
        layout.addWidget(self._summary)
        layout.addWidget(self._table)
        layout.addLayout(button_row)
        self.show_impedance({})

    def show_impedance(self, impedance_by_site_kohm: Mapping[str, float | None]) -> None:
        """Show one measurement of all sites.

        Inputs: impedance_by_site_kohm (site name → kΩ; a missing site, None or NaN = no signal). Output: None.
        Assumptions: A43.
        """
        blocking_sites = find_blocking_sites(impedance_by_site_kohm, self._session_config)
        for row, site_name in enumerate(self._session_config["eeg_channel_names"]):
            impedance_kohm = impedance_by_site_kohm.get(site_name)
            colour = impedance_colour(impedance_kohm, self._session_config)
            has_signal = impedance_kohm is not None and math.isfinite(impedance_kohm) and impedance_kohm >= 0
            # Rounded up, so 10.04 reads 10.1 (moderate) and never "10.0" next to a yellow cell.
            value_text = f"{math.ceil(round(impedance_kohm * 10, 6)) / 10:.1f}" if has_signal else "—"
            status = {"green": "Good", "yellow": "Moderate", "red": "Poor" if has_signal else "No signal"}[colour]
            if colour == "red":
                action = "Add gel or refit"
            elif site_name in blocking_sites:
                action = "Add gel (required)"
            else:
                action = "" if colour == "green" else "Allowed"
            for column, text in enumerate((site_name, describe_position(site_name), value_text, status, action)):
                cell = QTableWidgetItem(text)
                side = Qt.AlignmentFlag.AlignRight if column == IMPEDANCE_COLUMN else Qt.AlignmentFlag.AlignLeft
                cell.setTextAlignment(side | Qt.AlignmentFlag.AlignVCenter)
                cell.setForeground(QColor(STRONG_TEXT if site_name in blocking_sites else QUIET_TEXT))
                if column == STATUS_COLUMN:
                    cell.setIcon(self._dots[colour])
                self._table.setItem(row, column, cell)
        site_count = len(self._session_config["eeg_channel_names"])
        blocking_text = "all" if len(blocking_sites) == site_count else ", ".join(blocking_sites)
        self._summary.setText(f"Not ready ({len(blocking_sites)}): {blocking_text}" if blocking_sites
                              else "All electrodes ready")
        self._continue_button.setEnabled(not blocking_sites)
