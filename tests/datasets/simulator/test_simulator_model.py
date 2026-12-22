"""Unit tests for simulator_model.py and fit_simulator_model.py (A27, A28)."""

import numpy as np
import pytest

from source_code.common.config_loader import SECTION_4_EEG_CHANNEL_NAMES
from source_code.datasets.simulator import fit_simulator_model as fit
from source_code.datasets.simulator.fatigue_curve import ProtocolPhase
from source_code.datasets.simulator.simulator_config import load_simulator_config
from source_code.datasets.simulator.simulator_model import (
    build_level_track, draw_person_mix, load_simulator_model, widen_mix,
)


def test_committed_model_is_complete():
    """The repository's model: 9 Biomed_SPC and 8 Kueper people, the 16 section-4 sites, finite numbers."""
    model = load_simulator_model(load_simulator_config()["simulator_model_file"])
    assert model["biomed_people"].tolist() == list(fit.BIOMED_PEOPLE)
    assert model["kueper_people"].tolist() == list(fit.KUEPER_PEOPLE)
    assert sorted(model["eeg_site_names"]) == sorted(SECTION_4_EEG_CHANNEL_NAMES)
    assert all(np.all(np.isfinite(values)) for values in model.values() if values.dtype.kind in "fc")


def test_simulated_people_differ_as_much_as_new_real_people():
    """widen_mix: same group mean, variance (1 + 1/n) x the group's own variance."""
    rng, group = np.random.default_rng(0), np.array([-2.0, 0.5, 1.0, 3.0, 4.0])
    people = np.array([widen_mix(draw_person_mix(5, rng)) @ group for _ in range(20000)])
    assert people.mean() == pytest.approx(group.mean(), abs=0.1)
    assert people.var() == pytest.approx(1.2 * group.var(ddof=1), rel=0.05)


@pytest.mark.parametrize("bin_s", [0.05, 0.2])
def test_level_track_places_curves_and_fills_rest(bin_s):
    """The curve follows the cue; a paced phase starts 0.5 s in and stops with the phase; the rest is rest (= -1)."""
    curve_time_s = (np.arange(round(6 / bin_s)) + 0.5) * bin_s - 1.5
    phases = [ProtocolPhase(0.0, 10.0, "rest", False), ProtocolPhase(10.0, 3.0, "flexion", False),
              ProtocolPhase(13.0, 7.0, "rest", False), ProtocolPhase(20.0, 1.0, "flexion", True),
              ProtocolPhase(21.0, 1.0, "extension", True), ProtocolPhase(22.0, 8.0, "rest", False)]
    track = build_level_track(phases, round(30 / bin_s), bin_s, lambda phase: curve_time_s[np.newaxis],
                              lambda: np.full((1, 7), -1.0), {"paced_movement_skip_s": 0.5})[0]
    time_s = (np.arange(len(track)) + 0.5) * bin_s
    at = lambda moment_s: track[np.argmin(np.abs(time_s - moment_s))]  # noqa: E731
    assert at(5.0) == -1.0 and at(16.0) == -1.0 and at(28.0) == -1.0
    for moment_s, curve_s in ((9.0, -1.0), (11.0, 1.0), (14.0, 4.0), (20.5, 1.0), (21.5, 1.0), (22.5, 3.5)):
        assert at(moment_s) == pytest.approx(curve_s, abs=1.01 * bin_s)


def _artificial_people(rng):
    """Two Biomed_SPC-like and two Kueper-like people with the right array shapes."""
    names, biomed, kueper = list(SECTION_4_EEG_CHANNEL_NAMES), {}, {}
    for code in ("A", "B"):
        biomed[code] = dict(names=names, spectrum=np.tile(np.eye(17, dtype=complex), (251, 1, 1)),
                            logs={(band, label): rng.normal(size=(20, 16, 30)) for band in fit.MEASURED_BANDS_HZ
                                  for label in fit.MOVEMENT_LABELS},
                            biceps={label: np.exp(rng.normal(size=(150, 120))) for label in fit.MOVEMENT_LABELS})
        kueper[code] = dict(rms={"flexion": np.array([15.0, 10.0])}, spectrum=np.ones((2, 251)),
                            trials={("triceps", label): np.exp(rng.normal(size=(150, 120))) for label in fit.MOVEMENT_LABELS})
    return biomed, kueper


def test_fit_saves_every_array_the_simulator_reads(tmp_path, monkeypatch):
    """A model fitted on artificial people has the same arrays as the committed one and survives saving."""
    monkeypatch.setattr(fit, "STEADY_PEOPLE", 1)
    monkeypatch.setattr(fit, "STEADY_TRIALS", 6)
    monkeypatch.setattr(fit.biomed_like_protocol, "__defaults__", (6,))
    model = fit.fit_simulator_model(*_artificial_people(np.random.default_rng(1)), load_simulator_config())
    fit.save_simulator_model(model, tmp_path / "model.npz")
    loaded = load_simulator_model(str(tmp_path / "model.npz"))
    assert set(loaded) == set(load_simulator_model(load_simulator_config()["simulator_model_file"]))
    assert loaded["biomed_people"].tolist() == ["A", "B"]


def test_unknown_person_to_exclude_is_rejected():
    """A misspelt --exclude code must stop the fit, or a test person would silently stay in the simulator."""
    with pytest.raises(SystemExit):
        fit.main(["--exclude", "S1"])
