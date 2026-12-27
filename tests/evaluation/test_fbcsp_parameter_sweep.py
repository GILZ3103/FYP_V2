"""Tests for the FBCSP parameter comparison (synthetic input, no recordings)."""

import numpy as np

from source_code.eeg.fbcsp.csp_spatial_filters import compute_window_covariances
from source_code.eeg.fbcsp.log_variance_features import compute_log_variance_features
from source_code.evaluation.fbcsp_parameter_sweep import (
    NINE, compact_windows, curve_lag_ms, equal_bands, paired_difference, verdict,
)


def test_compact_windows_give_the_same_csp_input_and_features():
    random_generator = np.random.default_rng(0)
    windows = random_generator.normal(size=(6, 2, 16, 250)) @ np.eye(250) + random_generator.normal(size=(6, 2, 16, 1))
    windows -= windows.mean(axis=2, keepdims=True)          # average reference: rank 15, as in the pipeline
    weights = random_generator.normal(size=(2, 4, 16))
    compact = compact_windows(windows)
    np.testing.assert_allclose(compute_window_covariances(compact[:, 0]), compute_window_covariances(windows[:, 0]), atol=1e-6)
    np.testing.assert_allclose(compute_log_variance_features(compact, weights),
                               compute_log_variance_features(windows, weights), atol=1e-4)


def test_bands_cover_the_range_without_gaps():
    assert NINE[0] == (4.0, 8.0) and NINE[-1] == (36.0, 40.0)
    for count in (6, 7, 12, 18):
        bands = equal_bands(count)
        assert len(bands) == count and all(first[1] == second[0] for first, second in zip(bands, bands[1:]))


def test_verdict_needs_an_interval_that_excludes_zero():
    current = np.full(9, 60.0)
    assert verdict(*paired_difference(current + 5 + np.linspace(-1, 1, 9), current)) == "BETTER"
    assert verdict(*paired_difference(current - 5 + np.linspace(-1, 1, 9), current)) == "WORSE"
    assert verdict(*paired_difference(current + np.linspace(-5, 5, 9), current)) == "no clear change"


def test_curve_lag_finds_a_known_delay():
    curve = np.random.default_rng(0).normal(size=500).cumsum()
    assert curve_lag_ms(curve[20:], curve[5:-15], step_ms=10) == 150
