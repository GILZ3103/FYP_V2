"""CSP, selection and whole-path model tests (REQ-M4-04..07, leakage). Synthetic data: proves the code only."""

import numpy as np
import pytest
from scipy.signal import butter, sosfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from source_code.common.config_loader import load_session_config
from source_code.eeg.fbcsp.csp_spatial_filters import compute_window_covariances, fit_csp_filters
from source_code.eeg.fbcsp.fbcsp_model import fit_fbcsp_model, transform_fbcsp
from source_code.eeg.fbcsp.filter_bank import cut_filter_bank_windows
from source_code.eeg.fbcsp.log_variance_features import compute_log_variance_features
from source_code.eeg.fbcsp.mutual_info_selection import select_features_by_mutual_information

SESSION_CONFIG = load_session_config()
CHANNEL_NAMES = SESSION_CONFIG["eeg_channel_names"]
RATE_HZ = SESSION_CONFIG["eeg_sampling_rate_hz"]
CLASSES = ("rest", "flexion", "extension")
TRIAL_S = 3
TRIALS_PER_CLASS = 16
TRAIN_TRIAL_COUNT = 36
# Class source: (band Hz, amplitude µV RMS)
CLASS_SOURCES = {"rest": (10, 14.0), "flexion": (22, 14.0), "extension": (14, 14.0)}


def make_recording(seed=0, flat_channel=None):
    """Spatially mixed noise plus one strong class-specific band source per trial -> (eeg_uv, trial labels)."""
    random_generator = np.random.default_rng(seed)
    mixing = random_generator.normal(size=(16, 16)) / 4
    patterns = {name: random_generator.normal(size=16) for name in CLASSES}
    labels = np.array([CLASSES[trial_idx % 3] for trial_idx in range(3 * TRIALS_PER_CLASS)])
    samples = TRIAL_S * RATE_HZ
    # Step 1: 2 s lead-in so that the settling time holds no trial.
    eeg_uv = mixing @ random_generator.normal(0.0, 6.0, (16, 2 * RATE_HZ + samples * len(labels)))
    for trial_idx, label in enumerate(labels):
        centre_hz, amplitude_uv = CLASS_SOURCES[label]
        sos = butter(2, (centre_hz - 1.5, centre_hz + 1.5), "bandpass", fs=RATE_HZ, output="sos")
        source = sosfilt(sos, random_generator.normal(size=samples + RATE_HZ))[RATE_HZ:]
        start = 2 * RATE_HZ + trial_idx * samples
        eeg_uv[:, start:start + samples] += np.outer(patterns[label], amplitude_uv * source / source.std())
    if flat_channel is not None:
        eeg_uv[CHANNEL_NAMES.index(flat_channel)] = 0.0
    return eeg_uv, labels


def trial_windows(eeg_uv, labels):
    """Windows wholly inside a trial -> (band windows, window labels, trial ids, artefact flags)."""
    result = cut_filter_bank_windows(eeg_uv, RATE_HZ, SESSION_CONFIG)
    ends = result.window_end_sample_indices - 2 * RATE_HZ
    trial_ids = (ends - 1) // (TRIAL_S * RATE_HZ)
    inside = (ends - 250 >= trial_ids * TRIAL_S * RATE_HZ) & (trial_ids >= 0) & (trial_ids < len(labels))
    return (result.band_windows_uv[inside], labels[trial_ids[inside]], trial_ids[inside], result.artefact_flags)


@pytest.fixture(scope="module")
def windows():
    return trial_windows(*make_recording())


def stacked_features(models, band_windows_uv):
    return np.hstack(list(transform_fbcsp(models, band_windows_uv).values()))


@pytest.mark.parametrize("class_names", [CLASSES, ("flexion", "extension")])
def test_known_pattern_is_found_through_the_whole_path(windows, class_names):
    """REQ-M4-06: > 90 % for three classes (chance 33 %) and for flexion vs extension (chance 50 %)."""
    band_windows_uv, labels, trial_ids, _ = windows
    use = np.isin(labels, class_names)
    train = use & (trial_ids < TRAIN_TRIAL_COUNT)
    test = use & (trial_ids >= TRAIN_TRIAL_COUNT)
    models = fit_fbcsp_model(band_windows_uv[train], labels[train], trial_ids[train], SESSION_CONFIG,
                             class_names=class_names)
    assert [model.class_name for model in models] == list(class_names)
    classifier = LinearDiscriminantAnalysis().fit(stacked_features(models, band_windows_uv[train]), labels[train])
    accuracy = classifier.score(stacked_features(models, band_windows_uv[test]), labels[test])
    print(f"{len(class_names)} classes, chance {1 / len(class_names):.0%}: {accuracy:.1%}")
    assert accuracy > 0.90


def test_each_model_keeps_eight_distinct_features_and_reruns_match(windows):
    """REQ-M4-07: exactly 8 distinct features per class model, the same on a rerun (filters too)."""
    band_windows_uv, labels, trial_ids, _ = windows
    first, second = (fit_fbcsp_model(band_windows_uv, labels, trial_ids, SESSION_CONFIG) for _ in range(2))
    for model, again in zip(first, second):
        assert len(set(model.selected_feature_indices.tolist())) == 8 == len(model.selected_feature_indices)
        np.testing.assert_array_equal(model.selected_feature_indices, again.selected_feature_indices)
        np.testing.assert_array_equal(model.weights, again.weights)
    assert transform_fbcsp(first, band_windows_uv)["rest"].shape == (len(labels), 8)


def test_selection_ignores_duplicated_windows_in_a_trial():
    """REQ-M4-07: selection ranks one average per trial, so doubling the windows of trials changes nothing."""
    random_generator = np.random.default_rng(3)
    trial_ids = np.repeat(np.arange(30), 5)
    labels = trial_ids % 2 == 0
    features = random_generator.normal(size=(150, 36)) + np.outer(labels, np.linspace(0, 1, 36))
    repeat = np.where(trial_ids < 10, 3, 1)
    plain = select_features_by_mutual_information(features, labels, trial_ids, 8, 1)
    doubled = select_features_by_mutual_information(
        np.repeat(features, repeat, axis=0), np.repeat(labels, repeat), np.repeat(trial_ids, repeat), 8, 1)
    np.testing.assert_array_equal(plain, doubled)


def test_changing_test_trials_does_not_change_the_fitted_model():
    """Leakage: new signal in the later (test) trials leaves the model fitted on the earlier trials unchanged."""
    eeg_uv, labels = make_recording()
    changed_uv = eeg_uv.copy()
    start = 2 * RATE_HZ + TRAIN_TRIAL_COUNT * TRIAL_S * RATE_HZ
    changed_uv[:, start:] = np.random.default_rng(9).normal(0.0, 15.0, changed_uv[:, start:].shape)
    models = []
    for signal_uv in (eeg_uv, changed_uv):
        band_windows_uv, window_labels, trial_ids, _ = trial_windows(signal_uv, labels)
        train = trial_ids < TRAIN_TRIAL_COUNT
        models.append(fit_fbcsp_model(band_windows_uv[train], window_labels[train], trial_ids[train], SESSION_CONFIG))
    for model, changed in zip(*models):
        np.testing.assert_array_equal(model.weights, changed.weights)
        np.testing.assert_array_equal(model.selected_feature_indices, changed.selected_feature_indices)


def test_csp_eigenvalues_and_normalisation_on_a_hand_made_mixture():
    """REQ-M4-05: two mixed sources with known class powers give lambda = p_c / (p_c + p_not) and unit norm."""
    mixing = np.array([[2.0, 1.0], [0.5, 1.5]])
    class_covariance = mixing @ np.diag([0.9, 0.2]) @ mixing.T
    rest_covariance = mixing @ np.diag([0.1, 0.8]) @ mixing.T
    result = fit_csp_filters(class_covariance, rest_covariance, 1)
    np.testing.assert_allclose(result.eigenvalues, [0.9, 0.2])
    assert result.rank == 2
    total = class_covariance + rest_covariance
    np.testing.assert_allclose(result.weights @ total @ result.weights.T, np.eye(2), atol=1e-12)
    # the first filter cancels source 2, the second cancels source 1
    np.testing.assert_allclose(result.weights @ mixing, np.diag(np.diag(result.weights @ mixing)), atol=1e-12)


def test_csp_eigenvalues_sorted_and_inside_0_1(windows):
    """REQ-M4-05: on real-shaped data the eigenvalues are sorted descending, in [0, 1], filters normalised."""
    band_windows_uv, labels, _, _ = windows
    for band_idx in range(9):
        covariances = compute_window_covariances(band_windows_uv[:, band_idx])
        class_covariance, rest_covariance = (covariances[labels == "rest"].mean(axis=0),
                                             covariances[labels != "rest"].mean(axis=0))
        result = fit_csp_filters(class_covariance, rest_covariance, 2)
        assert (np.diff(result.eigenvalues) <= 0).all()
        assert result.eigenvalues.min() >= -1e-12 and result.eigenvalues.max() <= 1 + 1e-12
        np.testing.assert_allclose(
            np.diag(result.weights @ (class_covariance + rest_covariance) @ result.weights.T), 1.0, rtol=1e-9)


@pytest.mark.parametrize("fault, expected_rank", [("flat", 15), ("copied", 14), ("noisy", 15)])
def test_bad_electrode_still_gives_finite_values(fault, expected_rank):
    """REQ-M4-04: average-referenced 16 channels (rank 15), also with a flat, copied or very noisy electrode."""
    random_generator = np.random.default_rng(2)
    raw_uv = random_generator.normal(0.0, 8.0, (30, 16, 250))
    if fault == "flat":
        raw_uv[:, 5] = 0.0
    elif fault == "copied":
        raw_uv[:, 5] = raw_uv[:, 6]
    else:
        raw_uv[:, 5] *= 100
    referenced_uv = raw_uv - raw_uv.mean(axis=1, keepdims=True)
    covariances = compute_window_covariances(referenced_uv)
    result = fit_csp_filters(covariances[:15].mean(axis=0), covariances[15:].mean(axis=0), 2)
    assert result.rank == expected_rank
    assert np.isfinite(result.weights).all() and np.isfinite(result.eigenvalues).all()
    assert np.isfinite(compute_log_variance_features(referenced_uv[:, None], result.weights[None])).all()


def test_zero_or_non_finite_window_is_rejected():
    """REQ-M4-04: a window with no power or with NaN raises instead of giving NaN."""
    with pytest.raises(ValueError):
        compute_window_covariances(np.zeros((1, 16, 250)))
    with pytest.raises(ValueError):
        compute_window_covariances(np.full((1, 16, 250), np.nan))


def test_flat_electrode_stops_training_and_is_named():
    """REQ-M4-04: a flat electrode flags every window, so training stops and the message names it."""
    band_windows_uv, labels, trial_ids, flags = trial_windows(*make_recording(flat_channel="C3"))
    with pytest.raises(ValueError, match=r"training stops.*C3 \(100%\)"):
        fit_fbcsp_model(band_windows_uv, labels, trial_ids, SESSION_CONFIG, flags)


def test_a_class_without_windows_stops_training(windows):
    """REQ-M4-04: losing every window of one class raises, instead of silently training on the other two."""
    band_windows_uv, labels, trial_ids, _ = windows
    kept = labels != "rest"
    with pytest.raises(ValueError, match=r"training stops.*'rest': 0"):
        fit_fbcsp_model(band_windows_uv[kept], labels[kept], trial_ids[kept], SESSION_CONFIG)


def test_too_few_trials_stops_training(windows):
    """REQ-M4-07: fewer than fbcsp_min_trials_per_class trials in a class raises."""
    band_windows_uv, labels, trial_ids, _ = windows
    few = trial_ids < 27
    with pytest.raises(ValueError, match="at least 2 classes with 10 trials"):
        fit_fbcsp_model(band_windows_uv[few], labels[few], trial_ids[few], SESSION_CONFIG)
