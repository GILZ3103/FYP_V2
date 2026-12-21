"""Unit tests for source_code/datasets/simulator/fatigue_curve.py (REQ-M1-02, REQ-M1-05; A26).

Known parameters -> hand-computed values of the saturating-exponential F(t) and the Borg rule.
"""

import math

import numpy as np
import pytest

from source_code.datasets.simulator.fatigue_curve import (
    ProtocolPhase,
    advance_fatigue,
    borg_rating_from_fatigue,
    phase_index_at_times,
    simulate_fatigue_curve,
)

HAND_CONFIG = {
    "fatigue_rise_time_constant_s": 10.0,
    "fatigue_recovery_time_constant_s": 20.0,
}
BORG_SESSION_CONFIG = {
    "level_cutoff_low": 0.33,
    "level_cutoff_high": 0.66,
    "borg_low_band_ratings": [0, 3],
    "borg_moderate_band_ratings": [4, 6],
    "borg_high_band_ratings": [7, 10],
}
# 10 s loaded work, then 20 s rest.
HAND_PHASES = [ProtocolPhase(0.0, 10.0, "flexion", True), ProtocolPhase(10.0, 20.0, "rest", False)]


def test_loaded_work_after_one_time_constant():
    """REQ-M1-02: from F0 = 0, one rise time constant of work gives F = 1 - e^-1; from 0.5, 1 - 0.5 e^-1."""
    assert advance_fatigue(0.0, 10.0, True, HAND_CONFIG) == pytest.approx(1 - math.exp(-1))
    assert advance_fatigue(0.5, 10.0, True, HAND_CONFIG) == pytest.approx(1 - 0.5 * math.exp(-1))


def test_rest_after_one_time_constant():
    """REQ-M1-02: from F0 = 0.6, one recovery time constant of rest gives F = 0.6 e^-1."""
    assert advance_fatigue(0.6, 20.0, False, HAND_CONFIG) == pytest.approx(0.6 * math.exp(-1))


def test_curve_matches_hand_values_and_is_continuous():
    """REQ-M1-02: F(0) = 0, F(10) = 1 - e^-1, F(30) = (1 - e^-1) e^-1; rises in work, falls in rest."""
    time_s = np.array([0.0, 5.0, 10.0, 20.0, 30.0])
    fatigue_true = simulate_fatigue_curve(HAND_PHASES, time_s, HAND_CONFIG)
    fatigue_after_work = 1 - math.exp(-1)
    assert fatigue_true[0] == 0.0
    assert fatigue_true[1] == pytest.approx(1 - math.exp(-0.5))
    assert fatigue_true[2] == pytest.approx(fatigue_after_work)
    assert fatigue_true[3] == pytest.approx(fatigue_after_work * math.exp(-0.5))
    assert fatigue_true[4] == pytest.approx(fatigue_after_work * math.exp(-1))
    # continuity at the work -> rest boundary
    just_before, just_after = simulate_fatigue_curve(HAND_PHASES, np.array([10.0 - 1e-9, 10.0]), HAND_CONFIG)
    assert just_before == pytest.approx(just_after, abs=1e-9)


def test_curve_stays_within_0_and_1():
    """REQ-M1-02: a long stretch of work and rest keeps F in [0, 1]."""
    long_phases = [ProtocolPhase(0.0, 1000.0, "flexion", True), ProtocolPhase(1000.0, 1000.0, "rest", False)]
    fatigue_true = simulate_fatigue_curve(long_phases, np.linspace(0, 2000, 4001), HAND_CONFIG)
    assert fatigue_true.min() >= 0.0 and fatigue_true.max() <= 1.0


def test_phase_index_at_times():
    """Times map to their phase; times past the end stay in the last phase."""
    assert phase_index_at_times(HAND_PHASES, np.array([0.0, 9.99, 10.0, 29.0, 35.0])).tolist() == [0, 0, 1, 1, 1]


@pytest.mark.parametrize(
    ("fatigue_value", "expected_borg"),
    [(0.0, 0), (0.2, 2), (0.329, 3), (0.33, 4), (0.5, 5), (0.659, 6), (0.66, 7), (0.75, 8), (1.0, 10)],
)
def test_borg_rule(fatigue_value, expected_borg):
    """REQ-M1-05: Borg band follows the level cut-offs (0.33 / 0.66); F = 1 is clipped to 10."""
    assert borg_rating_from_fatigue(fatigue_value, BORG_SESSION_CONFIG) == expected_borg
