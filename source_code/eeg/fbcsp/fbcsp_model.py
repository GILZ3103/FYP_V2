"""One-vs-rest FBCSP: fit CSP and feature selection per class, turn band windows into features (Flow 7.4, stages 5-7).

No classifier here (M5). Refit inside each split, on training trials only. A flagged window gives no features.
"""

from typing import NamedTuple

import numpy as np

from source_code.datasets.session_recording import CUE_LABELS
from source_code.eeg.fbcsp.csp_spatial_filters import compute_window_covariances, fit_csp_filters
from source_code.eeg.fbcsp.log_variance_features import compute_log_variance_features
from source_code.eeg.fbcsp.mutual_info_selection import select_features_by_mutual_information


class FbcspClassModel(NamedTuple):
    """One class against the rest.

    class_name: "rest", "flexion" or "extension".
    weights: CSP filters (n_bands, 2 * csp_filters_per_end, n_channels).
    selected_feature_indices: (selected_feature_count,) into the n_bands * 2 * csp_filters_per_end features.
    """

    class_name: str
    weights: np.ndarray
    selected_feature_indices: np.ndarray


def describe_dropping_electrodes(artefact_flags, channel_names):
    """Name the electrodes that caused the dropped windows and the share of dropped windows each one tripped.

    Inputs: artefact_flags (EegArtefactFlags); channel_names (eeg_channel_names).
    Output: sentence for an error message. Assumptions: A39, A40.
    """
    # Step 1: share per electrode among the flagged windows, largest first.
    flagged = artefact_flags.window_is_flagged
    if not flagged.any():
        return "No window was dropped by the artefact flags."
    shares = (artefact_flags.flat_channel_mask | artefact_flags.amplitude_channel_mask)[flagged].mean(axis=0)
    named = ", ".join(f"{channel_names[row]} ({shares[row]:.0%})"
                      for row in np.argsort(-shares, kind="stable") if shares[row] > 0)
    return (f"{flagged.sum()} of {flagged.size} windows were dropped; share of the dropped windows per electrode: "
            f"{named}. Check these electrodes.")


def fit_fbcsp_model(band_windows_uv, window_labels, window_trial_ids, session_config, artefact_flags=None,
                    class_names=CUE_LABELS):
    """Fit CSP filters and select features for every expected class, on training windows only.

    Inputs: band_windows_uv (n_windows, n_bands, n_channels, n_window_samples) µV; window_labels (n_windows,) of
    "rest" / "flexion" / "extension"; window_trial_ids (n_windows,); session_config; artefact_flags
    (EegArtefactFlags of the recording, used only to name the bad electrode when training has to stop); class_names the classes that
    must be there: an expected class without windows stops training, it is never left out silently.
    Output: list of FbcspClassModel in the order of class_names.
    Raises: ValueError for unknown labels, mismatched lengths, fewer than 2 classes, or fewer than
    fbcsp_min_trials_per_class trials in a class.
    Assumptions: A50.
    """
    # ASSUMPTION A50 → Documentation/ASSUMPTIONS.md#a50
    # Step 1: check the labels, then count trials per class.
    labels, trial_ids = np.asarray(window_labels), np.asarray(window_trial_ids)
    if not len(band_windows_uv) == len(labels) == len(trial_ids):
        raise ValueError("band windows, labels and trial ids must have the same length")
    unknown = sorted(set(labels.tolist()) - set(class_names))
    if unknown:
        raise ValueError(f"unknown class labels {unknown}, expected {class_names}")
    trial_counts = {name: len(np.unique(trial_ids[labels == name])) for name in class_names}
    minimum = session_config["fbcsp_min_trials_per_class"]
    if len(class_names) < 2 or min(trial_counts.values()) < minimum:
        cause = "" if artefact_flags is None else " " + describe_dropping_electrodes(
            artefact_flags, session_config["eeg_channel_names"])
        raise ValueError(f"training stops: need at least 2 classes with {minimum} trials each, got "
                         f"{trial_counts}.{cause}")

    # Step 2: normalised covariance of every window in every band.
    # → compute_window_covariances: source_code/eeg/fbcsp/csp_spatial_filters.py
    covariances = [compute_window_covariances(band_windows_uv[:, band_idx])
                   for band_idx in range(band_windows_uv.shape[1])]

    class_models = []
    for class_name in class_names:
        # Step 3: Flow 7.4, stage 5: CSP of this class against the rest, per band.
        # → fit_csp_filters: source_code/eeg/fbcsp/csp_spatial_filters.py
        in_class = labels == class_name
        weights = np.stack([
            fit_csp_filters(band_covariances[in_class].mean(axis=0), band_covariances[~in_class].mean(axis=0),
                            session_config["csp_filters_per_end"]).weights
            for band_covariances in covariances
        ])
        # Step 4: Flow 7.4, stages 6-7: features, then the best ones for this class.
        # → compute_log_variance_features: source_code/eeg/fbcsp/log_variance_features.py
        # → select_features_by_mutual_information: source_code/eeg/fbcsp/mutual_info_selection.py
        selected = select_features_by_mutual_information(
            compute_log_variance_features(band_windows_uv, weights), in_class, trial_ids,
            session_config["selected_feature_count"], session_config["fbcsp_random_seed"])
        class_models.append(FbcspClassModel(class_name, weights, selected))
    return class_models


def transform_fbcsp(class_models, band_windows_uv):
    """Selected features of every class model.

    Inputs: class_models (from fit_fbcsp_model); band_windows_uv (n_windows, n_bands, n_channels, n_window_samples) µV.
    Output: dict class_name -> (n_windows, selected_feature_count), in the class order of the models.
    Assumptions: none.
    """
    # Step 1: Flow 7.4, stages 6-7: log-variance with the fitted filters, keep the selected columns.
    # → compute_log_variance_features: source_code/eeg/fbcsp/log_variance_features.py
    return {
        model.class_name:
            compute_log_variance_features(band_windows_uv, model.weights)[:, model.selected_feature_indices]
        for model in class_models
    }
