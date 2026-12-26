"""Unit tests for the muscle colour scale and the arm shapes (Flow 7.8, action and arm)."""

from source_code.twin.dashboard_style import MUSCLE_RAMP, ramp_colour
from source_code.twin.twin_view import arm_paths


def test_ramp_ends_and_middle():
    assert [ramp_colour(MUSCLE_RAMP, fraction).name() for fraction in (-1, 0, 0.5, 1, 2)] == [
        "#cfe1f6", "#cfe1f6", "#338ced", "#0b3f86", "#0b3f86"]


def test_bent_arm_brings_the_hand_up():
    straight, bent = arm_paths(40)["hand"].boundingRect(), arm_paths(100)["hand"].boundingRect()
    assert bent.center().y() < straight.center().y() - 50
