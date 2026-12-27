"""Try the electrode table without devices: python -m apps.preview_electrode_table

The values are made up. Recalibrate shows a second made-up measurement, as if gel was added.
"""

import sys

from PySide6.QtWidgets import QApplication

from source_code.common.config_loader import load_session_config
from source_code.twin.device_calibration_view import ElectrodeTable

FIRST_MEASUREMENT_KOHM = {"FC3": 6, "FC1": 5, "FC2": 7, "FC4": 8, "C5": 9, "C3": 14, "C1": 4, "Cz": 5, "C2": 6,
                          "C4": 17, "C6": 8, "CP3": 7, "CP1": 6, "CPz": 5, "CP2": 27, "CP4": None}
AFTER_GEL_KOHM = FIRST_MEASUREMENT_KOHM | {"C3": 7, "CP2": 9, "CP4": 12}


def main() -> None:
    """Open the table with the first made-up measurement."""
    app = QApplication(sys.argv[:1])
    table = ElectrodeTable(load_session_config())
    table.setWindowTitle("Electrode check - SIMULATED VALUES")
    table.recalibrate_requested.connect(lambda: table.show_impedance(AFTER_GEL_KOHM))
    table.continue_requested.connect(table.close)
    table.show_impedance(FIRST_MEASUREMENT_KOHM)
    table.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
