"""Recognised action, 2D arm and muscle heat map (Flow 7.8, action and arm; muscle activity).

The arm shapes are a line-by-line port of armPaths() in Documentation/M9_operator_design/operator.html,
in its 540 x 400 drawing units.
"""

import math
from collections.abc import Sequence

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QVariantAnimation
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

from source_code.twin import dashboard_style as style
from source_code.twin.realtime_pipeline import LiveState, empty_panel_reason

ARM_ANGLES_DEG = {"flexion": 100.0, "extension": 40.0}  # ASSUMPTION A48 → Documentation/ASSUMPTIONS.md#a48
START_ANGLE_DEG = 40.0
GLIDE_MS = 125
ARM_RECT = (132, 116, 486, 360)
NO_SENSOR, NO_LEVEL = "#cfd5da", "#8a949e"
MUSCLE_SENTENCES = {"biceps": "Biceps more active", "triceps": "Triceps more active", "equal": "About equal",
                    "rest": "Both near rest"}


def smooth_closed_path(points: list) -> QPainterPath:
    """Return a closed smooth (Catmull-Rom) curve through the points.

    Inputs: points (numpy arrays (x, y) in drawing units).
    Output: QPainterPath.
    Assumptions: none.
    """
    path = QPainterPath(QPointF(*points[0]))
    for index, start in enumerate(points):
        before, end, after = points[index - 1], points[(index + 1) % len(points)], points[(index + 2) % len(points)]
        path.cubicTo(QPointF(*(start + (end - before) / 6)), QPointF(*(end - (after - start) / 6)), QPointF(*end))
    path.closeSubpath()
    return path


def arm_paths(forearm_angle_deg: float) -> dict[str, QPainterPath]:
    """Return the shapes of the arm seen from the side.

    Inputs: forearm_angle_deg, angle between upper arm and forearm drawing (40 straight, 100 bent).
    Output: {shape name: QPainterPath} in drawing units.
    Assumptions: A48.
    """
    # Step 1: coordinates: the upper arm leans 4 degrees, the forearm turns around the elbow.
    tilt_rad = math.radians(-4)
    tilt = np.array([[math.cos(tilt_rad), -math.sin(tilt_rad)], [math.sin(tilt_rad), math.cos(tilt_rad)]])
    sine, cosine = math.sin(math.radians(forearm_angle_deg)), math.cos(math.radians(forearm_angle_deg))

    def on_page(point: Sequence[float]) -> np.ndarray:
        """Upper-arm coordinates to drawing units."""
        return np.array([278.0, 52.0]) + tilt @ np.asarray(point, dtype=float)

    def on_forearm(along: float, across: float) -> np.ndarray:
        """Forearm coordinates (from the elbow) to upper-arm coordinates."""
        return np.array([along * sine + across * cosine, 160 + along * cosine - across * sine])

    def curve_point(start: Sequence[float], control: Sequence[float], end: Sequence[float],
                    fraction: float) -> np.ndarray:
        """Point of a quadratic curve."""
        return ((1 - fraction) ** 2 * np.asarray(start) + 2 * fraction * (1 - fraction) * np.asarray(control)
                + fraction ** 2 * np.asarray(end))

    def outline(points: list) -> QPainterPath:
        """Smooth shape through upper-arm coordinates."""
        return smooth_closed_path([on_page(point) for point in points])

    def muscle(start: Sequence[float], control: Sequence[float], end: Sequence[float],
               half_width: float, from_fraction: float, to_fraction: float, skew: float,
               least_half_width: float) -> QPainterPath:
        """Spindle along a curve: widest in the middle of from_fraction..to_fraction."""
        left, right = [], []
        for point_index in range(15):
            fraction = point_index / 14
            point = curve_point(start, control, end, fraction)
            step = (curve_point(start, control, end, min(1, fraction + 0.01))
                    - curve_point(start, control, end, max(0, fraction - 0.01)))
            normal = np.array([-step[1], step[0]]) / math.hypot(*step)
            inside = (fraction - from_fraction) / (to_fraction - from_fraction)
            bulge = math.sin(math.pi * inside ** skew) ** 0.8 * half_width if 0 < inside < 1 else 0
            width = max(bulge, least_half_width)
            left.append(point + normal * width)
            right.insert(0, point - normal * width)
        return outline(left + right)

    # Step 2: muscles and hand; biceps and triceps get wider when they get shorter.
    biceps_top, biceps_end = (8, -6), on_forearm(25, 6)
    triceps_top, triceps_end = (-9, 2), on_forearm(-9, -14)
    shapes = {
        "biceps": muscle(biceps_top, (36, 86), biceps_end,
                         15.5 * math.sqrt(188 / math.dist(biceps_top, biceps_end)), 0.04, 0.86, 1, 2.2),
        "triceps": muscle(triceps_top, (-34, 72), triceps_end,
                          15 * math.sqrt(168 / math.dist(triceps_top, triceps_end)), 0, 0.88, 0.85, 3.5),
        "brachiorad": muscle((5, 114), on_forearm(26, 20), on_forearm(128, 8), 10, 0, 0.8, 0.8, 2),
        "deltoid": outline([(-31, 2), (-24, -22), (0, -33), (25, -22), (34, 4), (28, 32), (14, 58), (3, 78),
                            (-9, 58), (-25, 32)]),
        "hand": outline([on_forearm(*point) for point in ((126, 8), (138, 14), (156, 16), (170, 8), (173, -6),
                                                          (165, -17), (148, -18), (134, -10), (126, -7))]),
        "brachialis": muscle((5, 78), (16, 126), on_forearm(15, 4), 11, 0, 1, 1, 2),
        "extensors": muscle(on_forearm(-3, 3), on_forearm(48, 5), on_forearm(130, 1), 9, 0, 0.85, 0.8, 2),
        "flexors": muscle(on_forearm(2, -10), on_forearm(46, -20), on_forearm(130, -7), 8, 0, 0.85, 0.8, 2),
    }
    # Step 3: the skin is everything together.
    core = outline([(-14, 0), (14, 0), (13, 80), (16, 150), (0, 170), (-17, 152), (-13, 80)])
    fore = outline([on_forearm(*point) for point in ((-8, 0), (2, 13), (35, 18), (80, 12), (130, 8), (130, -8),
                                                     (80, -13), (35, -17), (0, -13))])
    skin = QPainterPath()
    skin.setFillRule(Qt.FillRule.WindingFill)
    for part in (core, shapes["deltoid"], shapes["biceps"], shapes["triceps"], fore, shapes["hand"],
                 shapes["brachiorad"]):
        skin.addPath(part)
    # Step 4: the line that splits the triceps, and the leader lines to the two labels.
    split = QPainterPath(QPointF(*on_page(curve_point((-16, 34), (-27, 76), (-13, 122), 0))))
    for fraction in (0.25, 0.5, 0.75, 1):
        split.lineTo(QPointF(*on_page(curve_point((-16, 34), (-27, 76), (-13, 122), fraction))))
    leaders = QPainterPath(QPointF(*on_page(curve_point(biceps_top, (36, 86), biceps_end, 0.42))))
    leaders.lineTo(404, 48)
    leaders.lineTo(418, 48)
    leaders.moveTo(QPointF(*on_page(curve_point(triceps_top, (-34, 72), triceps_end, 0.5))))
    leaders.lineTo(154, 146)
    leaders.lineTo(138, 146)
    return shapes | {"skin": skin, "split": split, "leaders": leaders}


class ArmDrawing(QWidget):
    """Draws the arm; the forearm glides to a new angle."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.angle_deg = self.target_angle_deg = START_ANGLE_DEG
        self.outline_colour = NO_LEVEL
        self.biceps_colour = self.triceps_colour = QColor(NO_SENSOR)
        self._glide = QVariantAnimation(self)
        self._glide.setDuration(GLIDE_MS)
        self._glide.valueChanged.connect(self._set_angle)

    def glide_to(self, angle_deg: float) -> None:
        """Move the forearm to angle_deg within 125 ms."""
        if angle_deg == self.target_angle_deg:
            return
        self._glide.stop()
        self.target_angle_deg = angle_deg
        self._glide.setStartValue(float(self.angle_deg))
        self._glide.setEndValue(float(angle_deg))
        self._glide.start()

    def jump_to(self, angle_deg: float) -> None:
        """Set the forearm angle at once."""
        self._glide.stop()
        self.target_angle_deg = angle_deg
        self._set_angle(angle_deg)

    def _set_angle(self, angle_deg: float) -> None:
        """Animation step."""
        self.angle_deg = angle_deg
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt name)
        """Draw the shapes in the design's order."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.scale(self.width() / 540, self.height() / 400)
        shapes = arm_paths(self.angle_deg)

        def draw(name: str, fill: QColor | str | None, line: str | None, line_width: float) -> None:
            """Draw one shape; None = no fill or no line."""
            pen = Qt.PenStyle.NoPen if line is None else QPen(QColor(line), line_width, Qt.PenStyle.SolidLine,
                                                              Qt.PenCapStyle.FlatCap, Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush if fill is None else QColor(fill))
            painter.drawPath(shapes[name])

        # Step 1: coloured outline, then the skin over its inner half. Each pass strokes first, then fills.
        for colour, line_width in ((self.outline_colour, 16), ("#eceff2", 8)):
            draw("skin", None, colour, line_width)
            draw("skin", colour, None, 0)
        # Step 2: muscles and hand with white edges.
        for name, fill in (("brachialis", NO_SENSOR), ("triceps", self.triceps_colour), ("split", None),
                           ("biceps", self.biceps_colour), ("flexors", NO_SENSOR), ("extensors", NO_SENSOR),
                           ("brachiorad", "#c1c8ce"), ("hand", "#dde1e5"), ("deltoid", NO_SENSOR)):
            draw(name, fill, "#ffffff", 2)
        # Step 3: lines to the two labels.
        draw("leaders", None, "#6b7680", 1)
        painter.end()


class TwinView(style.Panel):
    """Panel with the action word, the arm and the muscle activity."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent, (20, 92, 610, 396))
        self.arm = ArmDrawing(self)
        self.arm.setGeometry(ARM_RECT[0] - 20, ARM_RECT[1] - 92, *ARM_RECT[2:])
        style.make_label(self, 44, 112, 100, 22, 16, "Action", style.SECONDARY)
        self.action_label = style.make_label(self, 44, 129, 320, 68, 50, weight=600)
        self.action_reason_label = style.make_label(self, 44, 149, 290, 28, 20, colour=style.SECONDARY, weight=600)
        right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop
        style.make_label(self, 514, 137, 70, 23, 16, "Biceps")
        self.biceps_label = style.make_label(self, 514, 154, 90, 36, 23, weight=600)
        style.make_label(self, 181, 227, 70, 23, 16, "Triceps", align=right)
        self.triceps_label = style.make_label(self, 161, 244, 90, 36, 23, weight=600, align=right)
        style.make_label(self, 44, 327, 210, 22, 16, "Muscle activity", style.SECONDARY)
        self.muscle_label = style.make_label(self, 44, 356, 230, 28, 20, weight=600)
        style.make_label(self, 44, 409, 60, 18, 13, "Rest", style.SECONDARY)
        style.make_label(self, 134, 409, 120, 18, 13, "Strongest so far", style.SECONDARY, align=right)
        style.make_label(self, 44, 434, 210, 36, 13, "Recognised action, not a measured angle", style.SECONDARY,
                         wrap=True)

    def show_state(self, live_state: LiveState) -> None:
        """Show the action, move the arm and colour the two muscles."""
        # Step 1: action word, or why there is none; the arm stays where it is for rest.
        action_reason = empty_panel_reason(live_state, "action")
        action_label = None if action_reason else live_state.action_label
        self.action_label.setText(action_label.upper() if action_label else "")
        self.action_reason_label.setText(action_reason or "")
        self.arm.glide_to(ARM_ANGLES_DEG.get(action_label, self.arm.target_angle_deg))
        level = None if empty_panel_reason(live_state, "fatigue") else live_state.fatigue_level
        self.arm.outline_colour = style.LEVEL_COLOURS.get(level, NO_LEVEL)
        # Step 2: muscles on one shared scale from rest (1 x) to the strongest so far.
        # ASSUMPTION A49 → Documentation/ASSUMPTIONS.md#a49
        muscle_reason = empty_panel_reason(live_state, "muscle")
        values, colours = [], []
        for activity in (live_state.biceps_activity, live_state.triceps_activity):
            if muscle_reason or activity is None or live_state.strongest_activity is None:
                values.append(style.MISSING)
                colours.append(QColor(NO_SENSOR))
            else:
                values.append(f"{activity:.1f} ×")
                fraction = (activity - 1) / max(live_state.strongest_activity - 1, 1e-9)
                colours.append(style.ramp_colour(style.MUSCLE_RAMP, fraction))
        self.biceps_label.setText(values[0])
        self.triceps_label.setText(values[1])
        self.arm.biceps_colour, self.arm.triceps_colour = colours
        self.muscle_label.setText(muscle_reason or MUSCLE_SENTENCES.get(live_state.more_active_muscle,
                                                                        style.MISSING))
        self.arm.update()

    def paint_content(self, painter: QPainter) -> None:
        """Draw the muscle colour bar."""
        style.paint_colour_bar(painter, QRectF(44, 391, 210, 10), style.MUSCLE_RAMP)
