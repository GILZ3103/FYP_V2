"""Keep the features with the highest mutual information with the class (Flow 7.4, stage 7; REQ-M4-07)."""

import numpy as np
from sklearn.feature_selection import mutual_info_classif


def select_features_by_mutual_information(features, window_labels, window_trial_ids, selected_feature_count,
                                          random_seed):
    """Rank features on one average per trial and return the indices of the best ones.

    Inputs: features (n_windows, n_features); window_labels (n_windows,) class of each window (for one-vs-rest:
    True = the class); window_trial_ids (n_windows,); selected_feature_count; random_seed (fbcsp_random_seed).
    Output: (selected_feature_count,) feature indices, best first; ties go to the lower index.
    Assumptions: A50.
    """
    # ASSUMPTION A50 → Documentation/ASSUMPTIONS.md#a50
    # Step 1: one row per trial, so that overlapping windows do not count as independent examples.
    trial_ids, first_windows, trial_of_window = np.unique(window_trial_ids, return_index=True, return_inverse=True)
    trial_features = np.stack([features[trial_of_window == trial_idx].mean(axis=0)
                               for trial_idx in range(len(trial_ids))])
    trial_labels = np.asarray(window_labels)[first_windows]

    # Step 2: Flow 7.4, stage 7: mutual information, fixed seed; stable sort breaks ties by index.
    scores = mutual_info_classif(trial_features, trial_labels, random_state=random_seed)
    return np.argsort(-scores, kind="stable")[:selected_feature_count]
