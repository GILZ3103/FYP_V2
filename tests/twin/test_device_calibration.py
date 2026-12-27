"""Unit tests for the impedance colours (Flow 7.8, page 2)."""

import pytest

from source_code.common.config_loader import load_session_config
from source_code.twin.device_calibration import find_blocking_sites, impedance_colour

SESSION_CONFIG = load_session_config()


@pytest.mark.parametrize("impedance_kohm, colour", [
    (0, "green"), (10, "green"), (10.1, "yellow"), (20, "yellow"), (20.1, "red"),
    (None, "red"), (float("nan"), "red"), (float("inf"), "red"), (-1, "red"),
])
def test_colour_at_the_limits(impedance_kohm, colour):
    assert impedance_colour(impedance_kohm, SESSION_CONFIG) == colour


def test_yellow_passes_except_on_c3_and_missing_sites_block():
    all_yellow = dict.fromkeys(SESSION_CONFIG["eeg_channel_names"], 15)
    assert find_blocking_sites(all_yellow, SESSION_CONFIG) == ["C3"]
    assert find_blocking_sites(all_yellow | {"C3": 5}, SESSION_CONFIG) == []
    assert find_blocking_sites({"C3": 5}, SESSION_CONFIG) == [
        site for site in SESSION_CONFIG["eeg_channel_names"] if site != "C3"]
