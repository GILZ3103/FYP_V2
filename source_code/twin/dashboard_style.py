"""Colours, fonts and small widgets shared by the operator screen (Flow 7.8). Sizes are design pixels."""

import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QLabel, QWidget

PAGE_BACKGROUND, PANEL, INK, SECONDARY = "#eef1f4", "#ffffff", "#1b1f24", "#55606b"
CONTROL_BORDER, NEUTRAL, DIVIDER = "#8a949e", "#d5dade", "#e3e7ea"
MUSCLE_RAMP = ("#cfe1f6", "#338ced", "#0b3f86")
BRAIN_RAMP = ("#f8e3ee", "#d067a2", "#7a1f52")
MUSCLE_TRACE, BRAIN_TRACE = "#1f6fc9", "#b8448a"
LEVEL_COLOURS = {"low": "#0aac23", "moderate": "#fbb315", "high": "#dc3c3d"}
ALERT_RED, BANNER_FILL, BANNER_INK = "#b3261e", "#fbe4e2", "#8f1d16"
MISSING = "—"
TOP_LEFT = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop


def page_font(size_px: int, weight: int = 400) -> QFont:
    """Return Segoe UI without hinting, so text widths match the design.

    Inputs: size_px (design pixels); weight (400 normal, 600 semi-bold, 700 bold).
    Output: QFont.
    Assumptions: none.
    """
    font = QFont("Segoe UI")
    font.setPixelSize(size_px)
    font.setWeight(QFont.Weight(weight))
    font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    return font


def make_label(parent: QWidget, x_px: float, y_px: float, width_px: float, height_px: float, size_px: int,
               text: str = "", colour: str = INK, weight: int = 400, wrap: bool = False,
               align: Qt.AlignmentFlag = TOP_LEFT) -> QLabel:
    """Create a text at a page position.

    Inputs: parent (the page or a Panel, whose own position is subtracted); x_px, y_px, width_px, height_px (page
        pixels); size_px (font); text; colour (hex); weight (400-700); wrap (break long lines); align.
    Output: the QLabel.
    Assumptions: none.
    """
    label = QLabel(text, parent)
    origin_x, origin_y = getattr(parent, "origin", (0, 0))
    label.setGeometry(round(x_px - origin_x), round(y_px - origin_y), math.ceil(width_px), math.ceil(height_px))
    label.setFont(page_font(size_px, weight))
    label.setStyleSheet(f"color: {colour}")
    label.setAlignment(align)
    label.setWordWrap(wrap)
    return label


def button_style(fill: str, ink: str, border: str, size_px: int, weight: int = 400) -> str:
    """Style sheet of a flat button; a disabled one has a dashed border.

    Inputs: fill, ink (hex colours); border (CSS border, e.g. "1px solid #6b7680"); size_px (font); weight (400-700).
    Output: Qt style sheet text.
    Assumptions: none.
    """
    return (f"QPushButton {{ background: {fill}; color: {ink}; border: {border}; border-radius: 6px;"
            f" font-family: 'Segoe UI'; font-size: {size_px}px; font-weight: {weight}; outline: none; }}"
            f"QPushButton:disabled {{ background: {PAGE_BACKGROUND}; color: {SECONDARY};"
            f" border: 1px dashed {CONTROL_BORDER}; }}")


def ramp_colour(colours: tuple[str, str, str], fraction: float) -> QColor:
    """Blend linearly through three colours, as in the heat maps.

    Inputs: colours (hex: low, middle, high); fraction (0-1, values outside are clipped).
    Output: QColor.
    Assumptions: none.
    """
    position = min(1.0, max(0.0, fraction)) * 2
    start_index = 0 if position < 1 else 1
    start, end = QColor(colours[start_index]), QColor(colours[start_index + 1])
    share = position - start_index
    return QColor(*(int(low + (high - low) * share + 0.5)
                    for low, high in zip(start.getRgb()[:3], end.getRgb()[:3])))


def paint_colour_bar(painter: QPainter, rect: QRectF, colours: tuple[str, str, str]) -> None:
    """Draw the colour scale of a heat map.

    Inputs: painter (active); rect (page pixels); colours (hex: low, middle, high).
    Output: None.
    Assumptions: none.
    """
    gradient = QLinearGradient(rect.topLeft(), rect.topRight())
    for position, colour in zip((0.0, 0.5, 1.0), colours):
        gradient.setColorAt(position, QColor(colour))
    painter.fillRect(rect, gradient)


class Panel(QWidget):
    """White rounded box at a page position (x, y, width, height)."""

    def __init__(self, parent: QWidget, rect_px: tuple[int, int, int, int]) -> None:
        super().__init__(parent)
        self.origin = rect_px[:2]
        self.setGeometry(*rect_px)

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt name)
        """Draw the box, then the parts of the subclass."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(PANEL))
        painter.drawRoundedRect(QRectF(self.rect()), 10, 10)
        painter.translate(-self.origin[0], -self.origin[1])
        self.paint_content(painter)
        painter.end()

    def paint_content(self, painter: QPainter) -> None:
        """Draw in page pixels; nothing by default."""


class WarningIcon(QWidget):
    """Neutral triangle with an exclamation mark, 16 x 14 px."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.resize(16, 14)

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt name)
        """Draw the icon."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        triangle = QPainterPath(QPointF(8, 1))
        triangle.lineTo(15, 13)
        triangle.lineTo(1, 13)
        triangle.closeSubpath()
        painter.setPen(QPen(QColor(INK), 1.5))
        painter.drawPath(triangle)
        painter.drawLine(QPointF(8, 5), QPointF(8, 8.5))
        painter.drawPoint(QPointF(8, 11))
        painter.end()
