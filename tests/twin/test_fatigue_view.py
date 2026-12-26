"""Unit tests for the score text and the trend time axis (Flow 7.8, fatigue)."""

import pytest

from source_code.twin.fatigue_view import score_text, time_axis


@pytest.mark.parametrize("fatigue_score, expected", [(0.33, "3.3"), (0.658, "6.5"), (0.7599, "7.5"), (0.66, "6.6"),
                                                     (0.0, "0.0"), (1.0, "10.0")])
def test_score_is_cut_not_rounded(fatigue_score, expected):
    assert score_text(fatigue_score) == expected


@pytest.mark.parametrize("newest_time_s, expected", [(333, (300, 300)), (600, (300, 300)), (601, (300, 600)),
                                                     (1800, (300, 1500))])
def test_time_axis_grows_in_steps_of_five_minutes(newest_time_s, expected):
    assert time_axis(328, newest_time_s) == expected
