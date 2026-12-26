"""Brain heat map: head from above with the 16 EEG sites (Flow 7.8, brain activity)."""

from collections.abc import Mapping, Sequence

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFontMetricsF, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QGraphicsEllipseItem, QGraphicsItem, QGraphicsLineItem, QGraphicsPathItem, \
    QGraphicsRectItem, QGraphicsSimpleTextItem, QWidget
from scipy.interpolate import RBFInterpolator

from source_code.twin import dashboard_style as style
from source_code.twin.realtime_pipeline import LiveState, empty_panel_reason

MIN_MOVEMENT_COUNT = 10  # ASSUMPTION A47 → Documentation/ASSUMPTIONS.md#a47
TOP_DROP_FRACTION = 0.6
HEAD_RECT = (1040, 520, 260, 258)
# Heat grid of the design: 4 px cells.
CELL_PX = 4
GRID_X_PX, GRID_Y_PX = np.arange(16, 244, CELL_PX), np.arange(64, 212, CELL_PX)
HULL = ((52, 66), (208, 66), (242, 138), (208, 210), (52, 210), (18, 138))
SITE_RADIUS_PX = 14
COLUMN_BY_SUFFIX = {"5": 0, "3": 1, "1": 2, "z": 3, "2": 4, "4": 5, "6": 6}
ROW_Y_PX = {"FC": 84, "C": 138, "CP": 192}


def site_position(site_name: str) -> tuple[int, int]:
    """Return the place of a 10-10 site in the head drawing.

    Inputs: site_name ("C3", "CPz", ...).
    Output: (x, y) in px of the 260 x 258 px drawing.
    Assumptions: none.
    """
    return 130 + (COLUMN_BY_SUFFIX[site_name[-1]] - 3) * 32, ROW_Y_PX[site_name[:-1]]


def interpolate_heat(drop_by_site: Mapping[str, float], poor_signal_sites: Sequence[str] = ()) -> np.ndarray:
    """Spread the site values over the grid.

    Inputs: drop_by_site {site: power drop, fraction}; poor_signal_sites are left out.
    Output: array (x cell, y cell) of drop fractions clipped to 0-0.6.
    Assumptions: A47.
    """
    sites = [site for site in drop_by_site if site not in poor_signal_sites]
    interpolator = RBFInterpolator([site_position(site) for site in sites], [drop_by_site[site] for site in sites],
                                   kernel="linear", degree=0)
    grid_x, grid_y = np.meshgrid(GRID_X_PX + CELL_PX / 2, GRID_Y_PX + CELL_PX / 2, indexing="ij")
    values = interpolator(np.column_stack([grid_x.ravel(), grid_y.ravel()]))
    return np.clip(values, 0, TOP_DROP_FRACTION).reshape(grid_x.shape)


class BrainMapView(style.Panel):
    """Panel with the head drawing, the number of movements and the colour bar."""

    def __init__(self, parent: QWidget, eeg_channel_names: Sequence[str]) -> None:
        super().__init__(parent, (1016, 504, 500, 290))
        self._drawn_heat_key: tuple | None = None
        self._make_head(eeg_channel_names)
        style.make_label(self, 1320, 520, 172, 22, 16, "Brain activity", style.SECONDARY)
        self.count_label = style.make_label(self, 1320, 550, 176, 52, 17, weight=600, wrap=True)
        style.make_label(self, 1320, 718, 176, 18, 13, "8–30 Hz power drop vs rest", style.SECONDARY)
        style.make_label(self, 1320, 761, 50, 18, 13, "0 %", style.SECONDARY)
        style.make_label(self, 1442, 761, 50, 18, 13, "60 %", style.SECONDARY,
                         align=Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)

    def _make_head(self, eeg_channel_names: Sequence[str]) -> None:
        """Build nose, head, heat image (clipped to the hull) and one mark per site."""
        self.plot = pg.GraphicsView(self, background=style.PANEL)
        self.plot.setGeometry(HEAD_RECT[0] - 1016, HEAD_RECT[1] - 504, *HEAD_RECT[2:])
        self.plot.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.plot.setRenderHint(QPainter.RenderHint.Antialiasing)
        view_box = pg.ViewBox(enableMouse=False, enableMenu=False, defaultPadding=0, invertY=True)
        self.plot.setCentralItem(view_box)
        view_box.setRange(xRange=(0, HEAD_RECT[2]), yRange=(0, HEAD_RECT[3]), padding=0)
        head_pen = QPen(QColor(style.CONTROL_BORDER), 2)
        nose = QPainterPath(QPointF(114, 24))
        nose.lineTo(130, 5)
        nose.lineTo(146, 24)
        nose_item = QGraphicsPathItem(nose)
        head = QGraphicsEllipseItem(14, 22, 232, 232)
        for item in (nose_item, head):
            item.setPen(head_pen)
            item.setBrush(QColor(style.PANEL))
            view_box.addItem(item, ignoreBounds=True)
        hull = QPainterPath()
        hull.addPolygon(QPolygonF([QPointF(*point) for point in HULL]))
        clip = QGraphicsPathItem(hull)
        clip.setPen(Qt.PenStyle.NoPen)
        clip.setFlag(QGraphicsItem.GraphicsItemFlag.ItemClipsChildrenToShape)
        view_box.addItem(clip, ignoreBounds=True)
        self.heat_image = pg.ImageItem()
        self.heat_image.setParentItem(clip)
        self.site_marks = {name: self._make_site(view_box, name) for name in eeg_channel_names}

    def _make_site(self, view_box: pg.ViewBox, site_name: str) -> dict:
        """Circle, cross (for a poor signal) and name of one site."""
        x_px, y_px = site_position(site_name)
        circle = QGraphicsEllipseItem(x_px - SITE_RADIUS_PX, y_px - SITE_RADIUS_PX, 2 * SITE_RADIUS_PX,
                                      2 * SITE_RADIUS_PX)
        circle.setPen(QPen(QColor("#7a1f52"), 1))
        reach = SITE_RADIUS_PX * 0.7
        cross = [QGraphicsLineItem(x_px - reach, y_px - side * reach, x_px + reach, y_px + side * reach)
                 for side in (1, -1)]
        for line in cross:
            line.setPen(QPen(QColor(style.INK), 2))
        name = QGraphicsSimpleTextItem(site_name)
        name.setFont(style.page_font(11, 600))
        name.setBrush(QBrush(QColor(style.INK)))
        metrics = QFontMetricsF(name.font())
        name.setPos(x_px - metrics.horizontalAdvance(site_name) / 2, y_px + 4 - metrics.ascent())
        backing = QGraphicsRectItem(name.sceneBoundingRect().adjusted(0, 2, 0, -2))  # keeps a crossed name readable
        backing.setPen(Qt.PenStyle.NoPen)
        backing.setBrush(QColor(style.NEUTRAL))
        for item in (circle, *cross, backing, name):
            view_box.addItem(item, ignoreBounds=True)
        return {"circle": circle, "crossed_parts": (*cross, backing)}

    def show_state(self, live_state: LiveState) -> None:
        """Show the heat map (from 10 movements on), the crossed-out sites and the text."""
        reason = empty_panel_reason(live_state, "brain")
        movement_count = live_state.brain_map_movement_count
        # Step 1: text.
        if reason:
            text = reason
        elif movement_count is None:
            text = style.MISSING
        elif movement_count < MIN_MOVEMENT_COUNT:
            text = f"Building, {movement_count} / {MIN_MOVEMENT_COUNT}"
        else:
            text = f"Average of this set, {movement_count} movements"
        self.count_label.setText(text)
        # Step 2: site circles.
        for site_name, mark in self.site_marks.items():
            is_poor = not reason and site_name in live_state.poor_signal_sites
            mark["circle"].setBrush(QColor(style.NEUTRAL if reason or is_poor else style.PANEL))
            for part in mark["crossed_parts"]:
                part.setVisible(is_poor)
        # Step 3: heat, only recalculated when the map or the poor sites change.
        # ASSUMPTION A47 → Documentation/ASSUMPTIONS.md#a47
        is_shown = (not reason and bool(live_state.brain_map) and (movement_count or 0) >= MIN_MOVEMENT_COUNT
                    and any(site not in live_state.poor_signal_sites for site in live_state.brain_map))
        self.heat_image.setVisible(is_shown)
        if is_shown:
            key = (tuple(sorted(live_state.brain_map.items())), live_state.poor_signal_sites)
            if key != self._drawn_heat_key:
                self._draw_heat(live_state)
                self._drawn_heat_key = key

    def _draw_heat(self, live_state: LiveState) -> None:
        """Colour the grid cells and place the image."""
        heat = interpolate_heat(live_state.brain_map, live_state.poor_signal_sites)
        pixels = np.array([[style.ramp_colour(style.BRAIN_RAMP, value / TOP_DROP_FRACTION).getRgb()
                            for value in column] for column in heat], dtype=np.uint8)
        self.heat_image.setImage(pixels, levels=None, autoLevels=False)
        self.heat_image.setRect(QRectF(int(GRID_X_PX[0]), int(GRID_Y_PX[0]), len(GRID_X_PX) * CELL_PX,
                                       len(GRID_Y_PX) * CELL_PX))

    def paint_content(self, painter: QPainter) -> None:
        """Draw the colour bar."""
        style.paint_colour_bar(painter, QRectF(1320, 743, 172, 10), style.BRAIN_RAMP)
