"""Unit tests for the operator's electrode table, run without a display (Flow 7.8, page 2)."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from source_code.common.config_loader import load_session_config
from source_code.twin.device_calibration_view import ElectrodeTable, describe_position

SITE_NAMES = load_session_config()["eeg_channel_names"]


@pytest.fixture
def table():
    """Return a table that has no measurement yet."""
    app = QApplication.instance() or QApplication([])
    electrode_table = ElectrodeTable(load_session_config())
    yield electrode_table
    electrode_table.close()
    app.processEvents()


def row_texts(table, site_name):
    """Return the value, status and action shown for one site."""
    row = SITE_NAMES.index(site_name)
    assert table._table.item(row, 0).text() == site_name
    return tuple(table._table.item(row, column).text() for column in (2, 3, 4))


def test_every_site_blocks_before_the_first_measurement(table):
    assert table._table.rowCount() == 16 and not table._continue_button.isEnabled()
    assert table._summary.text() == "Not ready (16): all"


def test_table_names_the_sites_that_are_not_ready_and_unlocks_after_gel(table):
    first = dict.fromkeys(SITE_NAMES, 5) | {"C3": 14, "C4": 10.04, "CP2": 27, "CP4": None}
    table.show_impedance(first)
    assert table._summary.text() == "Not ready (3): C3, CP2, CP4" and not table._continue_button.isEnabled()
    assert row_texts(table, "FC3") == ("5.0", "Good", "")
    assert row_texts(table, "C3") == ("14.0", "Moderate", "Add gel (required)")
    assert row_texts(table, "C4") == ("10.1", "Moderate", "Allowed")
    assert row_texts(table, "CP2") == ("27.0", "Poor", "Add gel or refit")
    assert row_texts(table, "CP4") == ("—", "No signal", "Add gel or refit")

    clicks = []
    table.recalibrate_requested.connect(lambda: table.show_impedance(first | {"C3": 7, "CP2": 9, "CP4": 12}))
    table.continue_requested.connect(lambda: clicks.append("continue"))
    QTest.mouseClick(table._continue_button, Qt.MouseButton.LeftButton)
    assert clicks == []
    QTest.mouseClick(table._recalibrate_button, Qt.MouseButton.LeftButton)
    QTest.mouseClick(table._continue_button, Qt.MouseButton.LeftButton)
    assert table._summary.text() == "All electrodes ready" and clicks == ["continue"]


def test_all_rows_fit_in_the_small_panel(table):
    for blocking_sites in ([], SITE_NAMES[:-1], SITE_NAMES):
        table.show_impedance(dict.fromkeys(SITE_NAMES, 5) | dict.fromkeys(blocking_sites))
        table.show()
        QApplication.processEvents()
        assert not table._table.verticalScrollBar().isVisible()
        assert not table._table.horizontalScrollBar().isVisible()
    assert table.width() <= 1536 / 2


def test_positions():
    positions = {site_name: describe_position(site_name) for site_name in SITE_NAMES}
    assert (positions["FC3"], positions["Cz"], positions["CP4"]) == ("Front, left", "Centre, middle", "Back, right")
