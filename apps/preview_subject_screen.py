"""Try the subject window without devices: python -m apps.preview_subject_screen --speed 10

The C key stands in for the operator's Continue. Markers are printed, nothing is recorded.
"""

import argparse
import sys

import numpy as np
import pylsl
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QApplication

from source_code.common.config_loader import load_session_config
from source_code.twin.subject_screen import SubjectScreen


def main() -> None:
    """Read the options, shorten the durations and open the window."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=int, default=2, help="session number (Skip shows from session 2)")
    parser.add_argument("--speed", type=float, default=1, help="10 = ten times faster than a real session")
    parser.add_argument("--full-screen", action="store_true", help="full screen on the last monitor")
    options = parser.parse_args()
    if options.speed <= 0:
        parser.error("--speed must be above 0")

    session_config = load_session_config()
    for config_key in ("start_countdown_duration_s", "baseline_rest_duration_s", "live_calibration_cue_duration_s",
                       "live_flexion_phase_duration_s", "live_extension_phase_duration_s",
                       "live_inter_set_rest_duration_s"):
        session_config[config_key] /= options.speed
    for config_key in ("live_calibration_rest_range_s", "recovery_rest_durations_min"):
        session_config[config_key] = [duration / options.speed for duration in session_config[config_key]]

    app = QApplication(sys.argv[:1])
    screen = SubjectScreen(session_config, options.session, np.random.default_rng(),
                           lambda marker_label: print(f"{pylsl.local_clock():.3f}  {marker_label}", flush=True))
    QShortcut(QKeySequence("C"), screen, activated=screen.continue_session)
    if options.full_screen:
        screen.setGeometry(app.screens()[-1].geometry())
        screen.showFullScreen()
    else:
        screen.resize(1440, 900)
        screen.show()
    screen.start()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
