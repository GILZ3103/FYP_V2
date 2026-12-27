"""Impedance colours for the operator's device calibration page (Flow 7.8, page 2; section 9 "Impedance").

ASSUMPTION A43 → Documentation/ASSUMPTIONS.md#a43 (placeholder limits, SPONSOR_TODO item 8)
"""

import math
from collections.abc import Mapping
from typing import Any


def impedance_colour(impedance_kohm: float | None, session_config: Mapping[str, Any]) -> str:
    """Return "green", "yellow" or "red" for one EEG site.

    Inputs: impedance_kohm (kΩ; None, NaN, inf or negative = no signal), session_config (the two limits).
    Output: the colour name.
    Assumptions: A43.
    """
    if impedance_kohm is None or not math.isfinite(impedance_kohm) or impedance_kohm < 0:
        return "red"
    if impedance_kohm <= session_config["impedance_max_kohm"]:
        return "green"
    return "yellow" if impedance_kohm <= session_config["impedance_moderate_max_kohm"] else "red"


def find_blocking_sites(impedance_by_site_kohm: Mapping[str, float | None],
                        session_config: Mapping[str, Any]) -> list[str]:
    """Return the EEG sites that still need gel or a refit; Continue unlocks when the list is empty.

    Inputs: impedance_by_site_kohm (site name → kΩ; a site not in it counts as no signal), session_config.
    Output: red sites, plus the fatigue ERD site (C3) unless it is green, in config channel order.
    Assumptions: A43.
    """
    blocking_sites = []
    for site_name in session_config["eeg_channel_names"]:
        colour = impedance_colour(impedance_by_site_kohm.get(site_name), session_config)
        if colour == "red" or (site_name == session_config["erd_channel_name"] and colour != "green"):
            blocking_sites.append(site_name)
    return blocking_sites
