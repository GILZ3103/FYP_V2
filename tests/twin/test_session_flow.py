"""Unit tests for the subject journey (Flow 7.8, subject screen)."""

import numpy as np
import pytest

from source_code.common.config_loader import load_session_config
from source_code.datasets.simulator.simulate_session import build_protocol_timeline
from source_code.datasets.simulator.simulator_config import load_simulator_config
from source_code.twin.session_flow import run_session_steps, validate_session_details


def walk_session(borg_ratings, session_number=1, seed=7):
    """Run one session, answering each fatigue form with the next rating; return every step."""
    steps, ratings = [], iter(borg_ratings)
    flow = run_session_steps(load_session_config(), session_number, np.random.default_rng(seed))
    answer = None
    while True:
        try:
            steps.append(flow.send(answer))
        except StopIteration:
            return steps
        answer = next(ratings) if steps[-1].page == "fatigue_form" else None


def test_live_markers_match_the_simulator():
    """Same seed and ratings: the live session writes the simulator's marker labels, in the same order."""
    _, simulated_markers = build_protocol_timeline(
        load_session_config(), load_simulator_config(), np.random.default_rng(7))
    simulated_labels = [marker.label for marker in simulated_markers]
    ratings = [int(label.split(":")[1]) for label in simulated_labels if label.startswith("borg:")]
    live_labels = [label for step in walk_session(ratings) for label in step.marker_labels]
    assert [label for label in live_labels if label != "pause_noise"] == simulated_labels


def test_borg_8_leads_to_recovery_and_7_does_not():
    steps = walk_session([7, 8])
    form_idxs = [idx for idx, step in enumerate(steps) if step.page == "fatigue_form"]
    assert [steps[idx + 1].page for idx in form_idxs] == ["rest", "recovery_rest"]
    assert steps[-1].page == "end"


def test_invalid_rating_shows_the_form_again_without_new_markers():
    steps = walk_session([None, 11, True, 8])
    forms = [step for step in steps if step.page == "fatigue_form"]
    assert [step.marker_labels for step in forms] == [("set_end", "pause_noise"), (), (), ()]


def test_set_guard_ends_the_block_when_borg_stays_low():
    max_count = load_session_config()["live_set_max_count"]
    steps = walk_session([3] * max_count)
    assert sum(step.page == "fatigue_form" for step in steps) == max_count


def test_sets_run_back_to_back_with_one_break_after_ten():
    """Set 1-10, break, set 11-20, no break after the last set; between sets only the form and a rest cue."""
    pages = [step.page for step in walk_session([3] * 20)]
    set_pages = pages[pages.index("exercise_set"):pages.index("recovery_rest")]
    changes = [page for idx, page in enumerate(set_pages) if idx == 0 or page != set_pages[idx - 1]]
    one_set = ["exercise_set", "fatigue_form", "rest"]
    assert changes == one_set * 10 + ["break", "countdown"] + one_set * 10


def test_video_skip_only_from_the_second_session_and_practice_is_not_data():
    for session_number, can_skip in ((1, False), (2, True)):
        steps = walk_session([8], session_number)
        assert next(step for step in steps if step.page == "video").can_skip is can_skip
        assert not any(step.marker_labels for step in steps if step.page == "practice")


def test_only_person_driven_pages_wait():
    waiting_pages = {step.page for step in walk_session([5, 8]) if step.duration_s is None}
    assert waiting_pages == {"device_calibration", "video", "ready", "fatigue_form", "end"}


@pytest.mark.parametrize("details", [("Ali", 1, 1), ("P1", 1, 1), ("P01\n", 1, 1), ("P01", 0, 1), ("P01", 1, True), ("P01", 1, "1")])
def test_bad_session_details_are_rejected(details):
    with pytest.raises(ValueError):
        validate_session_details(*details)


def test_good_session_details_pass():
    validate_session_details("P01", 1, 1)
