"""Unit tests for the brain heat interpolation (Flow 7.8, brain activity)."""

import numpy as np

from source_code.twin.brain_map_view import CELL_PX, GRID_X_PX, GRID_Y_PX, interpolate_heat, site_position

DROPS = {"C3": 0.5, "C5": 0.2, "C1": 0.2, "C4": 0.1, "FC3": 0.2, "CP3": 0.2, "Cz": 0.1}


def strongest_point(heat):
    x_index, y_index = np.unravel_index(np.argmax(heat), heat.shape)
    return GRID_X_PX[x_index] + CELL_PX / 2, GRID_Y_PX[y_index] + CELL_PX / 2


def test_strongest_at_c3():
    assert np.hypot(*np.subtract(strongest_point(interpolate_heat(DROPS)), site_position("C3"))) <= CELL_PX


def test_poor_site_is_left_out():
    without_c3 = {site: drop for site, drop in DROPS.items() if site != "C3"}
    np.testing.assert_allclose(interpolate_heat(DROPS, ("C3",)), interpolate_heat(without_c3))
    assert interpolate_heat(DROPS, ("C3",)).max() < 0.3
