"""M4 Evaluate: EEG feature checks (Flows 7.3 and 7.4; REQ-M4-03, REQ-M4-09, try-out accuracy of FBCSP).

Writes source_code/evaluation/results/04_eeg_features/<part>/: summary.md and config_used.yaml. No figures.
Development check: proves the code, not the method.

Run from the repository root:  .venv/Scripts/python.exe -m source_code.evaluation.eeg_feature_checks [delay] [simulator] [biomed] [blink]
No name runs all four; the parts are independent, so they can run at the same time. Run "delay" alone when its
computing times matter.
"""

import itertools
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import sosfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold

from source_code.common.bandpass_filter import causal_group_delay_s, design_bandpass_sos
from source_code.common.config_loader import DEFAULT_SESSION_CONFIG_PATH, load_session_config
from source_code.common.notch_filter import design_notch_sos
from source_code.common.sliding_windows import window_end_step_indices, window_sample_count
from source_code.datasets.biomed_spc_loader import CUE_DURATION_S, load_biomed_spc_run
from source_code.datasets.simulator.simulate_session import simulate_session
from source_code.datasets.simulator.simulator_config import load_simulator_config
from source_code.eeg.fbcsp.fbcsp_model import FbcspClassModel, fit_fbcsp_model, transform_fbcsp
from source_code.eeg.fbcsp.filter_bank import apply_filter_bank, cut_filter_bank_windows
from source_code.eeg.prefilter.artefact_flags import flag_eeg_artefact_windows
from source_code.eeg.prefilter.eeg_prefilter import filter_eeg_chunk
from source_code.evaluation.prefilter_checks import (
    BIOMED_RUNS_WITHOUT_SMR, BIOMED_SUBJECTS, LEAK_WINDOW_S, MIN_BLINKS_PER_SUBJECT, blink_leak_ratio,
    measure_subject_blinks,
)

RESULTS_FOLDER = Path(__file__).resolve().parent / "results" / "04_eeg_features"
NOTE = "Development check, public data: proves the code, not the method."
SIMULATED_NOTE = "Development check, SIMULATED data: proves the code, not the method."
ORDER_NOTE = ("The filter order must not be chosen on the simulator. This table informs the Sponsor; it does not "
              "decide. Nothing was tuned to improve a score.")

# Measuring choices of this check, not pipeline settings.
COMPARED_ORDERS = (4, 2)
SPLIT_COUNT = 5
SIMULATED_PERSON_SEEDS = (0, 1, 2, 3, 4)
ASSUMED_COMPUTE_WIRELESS_SCREEN_S = 0.060
IMPULSE_LENGTH_S = 10.0
TIMED_STEP_COUNT = 400
CAUSAL_BLINK_EPOCH_S = [-0.5, 1.0]       # wider than blink_epoch_s: the causal filters delay the leftover
CAUSAL_LEAK_WINDOW_S = (-0.2, 0.8)
MAX_WORKERS = 3
BIOMED_MAX_WORKERS = 2                   # each worker holds several hundred MB of band windows


def write_summary(part_name, lines):
    """Write summary.md of one part and copy the config used."""
    folder = RESULTS_FOLDER / part_name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    shutil.copyfile(DEFAULT_SESSION_CONFIG_PATH, folder / "config_used.yaml")
    print("\n".join(lines))


def table(header, rows):
    """Markdown table lines."""
    return ["", "| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *("| " + " | ".join(str(value) for value in row) + " |" for row in rows), ""]


def preamble(title, note):
    return [f"# {title}", "", f"{note} Made by [eeg_feature_checks.py](../../../eeg_feature_checks.py); "
            "settings: [config_used.yaml](config_used.yaml).", "",
            "9 bands, 2 CSP filters per end and 8 features are provisional.", ""]


# ── delay (REQ-M4-03) ─────────────────────────────────────────────────────────

def band_delays_s(session_config, filter_order, band_freq_hz):
    """Delay of notch + 4-40 Hz band-pass + one band filter: (centre, mean in band, worst, worst Hz, energy) in s."""
    rate_hz = session_config["eeg_sampling_rate_hz"]
    soses = [
        design_notch_sos(session_config["notch_freq_hz"], session_config["notch_quality_factor"], rate_hz),
        design_bandpass_sos(session_config["eeg_bandpass_freq_hz"], session_config["filter_order"], rate_hz),
        design_bandpass_sos(band_freq_hz, filter_order, rate_hz),
    ]
    # Step 1: group delays add in series; at the centre and on a grid over the band.
    # → causal_group_delay_s: source_code/common/bandpass_filter.py
    frequencies_hz = np.linspace(*band_freq_hz, 81)
    delays_s = np.array([sum(causal_group_delay_s(sos, freq_hz, rate_hz) for sos in soses)
                         for freq_hz in frequencies_hz])
    # Step 2: energy-weighted delay of the impulse response of all filters in series.
    impulse = np.zeros(round(IMPULSE_LENGTH_S * rate_hz))
    impulse[0] = 1.0
    energy = sosfilt(np.vstack(soses), impulse) ** 2
    energy_delay_s = (np.arange(energy.size) / rate_hz * energy).sum() / energy.sum()
    return (delays_s[40], delays_s.mean(), delays_s.max(), frequencies_hz[delays_s.argmax()], energy_delay_s)


def step_computing_times_ms(session_config):
    """Time of every live 125 ms step: pre-filter, bank, artefact flags, features of three class models."""
    rate_hz = session_config["eeg_sampling_rate_hz"]
    random_generator = np.random.default_rng(0)
    band_count = len(session_config["fbcsp_bands_freq_hz"])
    window_samples = window_sample_count(session_config["eeg_window_length_s"], rate_hz)
    # Step 1: stand-in models (computing time does not depend on the weight values).
    class_models = [FbcspClassModel(name, random_generator.normal(size=(band_count, 4, 16)), np.arange(8))
                    for name in ("rest", "flexion", "extension")]
    chunk_edges = np.floor(np.arange(TIMED_STEP_COUNT + 1) * session_config["activity_step_s"] * rate_hz + 0.5).astype(int)
    eeg_uv = random_generator.normal(0.0, 8.0, (16, chunk_edges[-1]))
    chain_state, bank_states, times_ms = None, None, []
    band_buffer_uv = np.zeros((band_count, 16, window_samples))
    bandpassed_buffer_uv, referenced_buffer_uv = np.zeros((16, window_samples)), np.zeros((16, window_samples))
    # Step 2: Flow 7.5: one chunk per step through the live path.
    for start, stop in zip(chunk_edges[:-1], chunk_edges[1:]):
        began_s = time.perf_counter()
        referenced_uv, chain_state, bandpassed_uv = filter_eeg_chunk(eeg_uv[:, start:stop], rate_hz, session_config,
                                                                     chain_state)
        band_uv, bank_states = apply_filter_bank(referenced_uv, session_config, bank_states)
        band_buffer_uv = np.concatenate([band_buffer_uv, band_uv], axis=-1)[..., -window_samples:]
        bandpassed_buffer_uv = np.concatenate([bandpassed_buffer_uv, bandpassed_uv], axis=-1)[:, -window_samples:]
        referenced_buffer_uv = np.concatenate([referenced_buffer_uv, referenced_uv], axis=-1)[:, -window_samples:]
        flag_eeg_artefact_windows(bandpassed_buffer_uv[None], referenced_buffer_uv[None], session_config)
        transform_fbcsp(class_models, band_buffer_uv[None])
        times_ms.append(1000 * (time.perf_counter() - began_s))
    return np.array(times_ms)


def run_delay_check(session_config):
    """REQ-M4-03: delay of all EEG filters per band, system delay, reaction time and computing time."""
    step_s, limit_ms = session_config["activity_step_s"], session_config["max_latency_ms"]
    filling_s = session_config["eeg_window_length_s"] / 2
    lines = preamble("EEG delay (REQ-M4-03)", "Calculated from the filter designs; computing time measured here. "
                                               "Development check: proves the code, not the method.")
    filter_rows, system_rows = [], []
    for filter_order in COMPARED_ORDERS:
        for low_freq_hz, high_freq_hz in session_config["fbcsp_bands_freq_hz"]:
            centre_s, mean_s, worst_s, worst_hz, energy_s = band_delays_s(session_config, filter_order,
                                                                          (low_freq_hz, high_freq_hz))
            band_name = f"{low_freq_hz}-{high_freq_hz}"
            limit_s = {4: 0.300, 2: 0.200}[filter_order]     # REQ-M4-03 pass marks
            filter_rows.append([filter_order, band_name, f"{1000 * centre_s:.0f}", f"{1000 * mean_s:.0f}",
                                f"{1000 * worst_s:.0f} at {worst_hz:.1f} Hz", f"{1000 * energy_s:.0f}",
                                "met" if centre_s <= limit_s else "NOT MET"])
            # System delay = filter + vote (one step) + assumed computing, wireless and screen.
            systems_ms = [1000 * (delay_s + step_s + ASSUMED_COMPUTE_WIRELESS_SCREEN_S)
                          for delay_s in (centre_s, energy_s)]
            cells = [f"{systems_ms[0]:.0f} / {systems_ms[1]:.0f}",
                     f"{systems_ms[0] + 1000 * step_s:.0f} / {systems_ms[1] + 1000 * step_s:.0f}",
                     f"{systems_ms[0] + 1000 * filling_s:.0f} / {systems_ms[1] + 1000 * filling_s:.0f}"]
            system_rows.append([filter_order, band_name, *cells])
    lines += ["## Delay of notch + 4-40 Hz band-pass + band filter (ms)", "",
              "Pass mark (REQ-M4-03), at the band centre: 300 ms at order 4, 200 ms at order 2. The band-pass and "
              "notch keep their own order in both cases; only the filter bank order changes."]
    lines += table(["Bank order", "Band (Hz)", "Centre", "Mean in band", "Worst in band", "Energy-weighted",
                    "Pass mark"], filter_rows)
    lines += ["## System delay and reaction time (ms), written as: from centre delay / from energy-weighted delay", "",
              f"System delay = filters + vote {1000 * step_s:.0f} + {1000 * ASSUMED_COMPUTE_WIRELESS_SCREEN_S:.0f} "
              f"assumed for computing, wireless and screen; limit {limit_ms} ms. One wrong decision adds "
              f"{1000 * step_s:.0f}. Full reaction time = system delay + {1000 * filling_s:.0f} window filling."]
    lines += table(["Bank order", "Band (Hz)", "System delay", "With one wrong decision",
                    "Full reaction time (no wrong decision)"], system_rows)
    computing_rows = []
    for filter_order in COMPARED_ORDERS:
        times_ms = step_computing_times_ms({**session_config, "fbcsp_filter_order": filter_order})
        computing_rows.append([filter_order, f"{np.median(times_ms):.1f}", f"{times_ms.max():.1f}"])
    lines += [f"## Computing time per 125 ms step on this laptop ({TIMED_STEP_COUNT} steps: pre-filter, bank, "
              "artefact flags, features of 3 class models; no classifier)"]
    lines += table(["Bank order", "Median (ms)", "Max (ms)"], computing_rows)
    write_summary("delay", lines)


# ── accuracy try-outs (simulator and Biomed_SPC) ──────────────────────────────

def cue_windows(recording_uv, rate_hz, session_config, trials, first_trial_id):
    """Band windows wholly inside a cue.

    Inputs: recording_uv (16, n_samples) µV; rate_hz; trials list of (start_s, end_s, label) in time order.
    Output: (band windows float32, window labels, window trial ids, window count before the artefact flags).
    """
    # → cut_filter_bank_windows: source_code/eeg/fbcsp/filter_bank.py
    result = cut_filter_bank_windows(recording_uv, rate_hz, session_config)
    target_rate_hz = session_config["eeg_sampling_rate_hz"]
    window_samples = result.band_windows_uv.shape[-1]
    # Step 1: all grid window ends, flagged or not, to count the losses.
    all_ends = np.floor(window_end_step_indices(
        recording_uv.shape[1] / rate_hz, session_config["eeg_window_length_s"], session_config["activity_step_s"]
    ) * session_config["activity_step_s"] * target_rate_hz + 0.5)
    chosen, labels, trial_ids, expected_count = [], [], [], 0
    for trial_id, (start_s, end_s, label) in enumerate(trials, start=first_trial_id):
        first_sample, last_sample = round(start_s * target_rate_hz), round(end_s * target_rate_hz)
        ends = result.window_end_sample_indices
        inside = np.flatnonzero((ends - window_samples >= first_sample) & (ends <= last_sample))
        expected_count += ((all_ends - window_samples >= first_sample) & (all_ends <= last_sample)).sum()
        chosen.extend(inside)
        labels += [label] * len(inside)
        trial_ids += [trial_id] * len(inside)
    return (result.band_windows_uv[chosen].astype(np.float32), np.array(labels), np.array(trial_ids), expected_count)


def evaluate_splits(band_windows_uv, window_labels, trial_ids, trial_labels, class_names, session_config):
    """5 time-ordered trial-wise splits; CSP, selection and classifier refitted inside each split.

    Output: dict accuracy (per window, pooled over the test folds), shared (mean features of 8 shared between two
    splits), band_counts (mean selected features per band per model); or dict with "error".
    """
    trial_rows = np.flatnonzero(np.isin(trial_labels, class_names))
    correct, tested, selections = 0, 0, {name: [] for name in class_names}
    folds = StratifiedKFold(n_splits=SPLIT_COUNT, shuffle=False).split(trial_rows, trial_labels[trial_rows])
    for train_rows, test_rows in folds:
        train, test = (np.isin(trial_ids, trial_rows[rows]) for rows in (train_rows, test_rows))
        try:
            # → fit_fbcsp_model, transform_fbcsp: source_code/eeg/fbcsp/fbcsp_model.py
            class_models = fit_fbcsp_model(band_windows_uv[train], window_labels[train], trial_ids[train],
                                           session_config, class_names=class_names)
        except ValueError as error:
            return {"error": str(error)}
        train_features = transform_fbcsp(class_models, band_windows_uv[train])
        test_features = transform_fbcsp(class_models, band_windows_uv[test])
        # One linear classifier per class model (that class against the rest); highest probability wins.
        probabilities = np.stack([
            LinearDiscriminantAnalysis().fit(train_features[name], window_labels[train] == name)
            .predict_proba(test_features[name])[:, 1] for name in train_features
        ], axis=1)
        predicted = np.array(list(train_features))[probabilities.argmax(axis=1)]
        correct, tested = correct + (predicted == window_labels[test]).sum(), tested + test.sum()
        for model in class_models:
            selections[model.class_name].append(model.selected_feature_indices)

    shared = np.mean([len(set(first) & set(second)) for folds_of_class in selections.values()
                      for first, second in itertools.combinations(folds_of_class, 2)])
    every_selection = np.array([selected for folds_of_class in selections.values() for selected in folds_of_class])
    band_count = len(session_config["fbcsp_bands_freq_hz"])
    filters_per_band = 2 * session_config["csp_filters_per_end"]
    band_counts = np.bincount(every_selection.ravel() // filters_per_band, minlength=band_count) / len(every_selection)
    return {"accuracy": correct / tested, "shared": shared, "band_counts": band_counts}


def evaluate_person(recordings_trials, session_config, class_sets):
    """Both bank orders for one person.

    Inputs: recordings_trials list of (eeg_uv, rate_hz, trials); class_sets list of class-name tuples.
    Output: {order: {"trials", "trials_lost", "windows_lost", "windows", class_names: evaluate_splits result}}.
    """
    results = {}
    trial_labels = np.array([label for _, _, trials in recordings_trials for _, _, label in trials])
    for filter_order in COMPARED_ORDERS:
        order_config = {**session_config, "fbcsp_filter_order": filter_order}
        parts, first_trial_id = [], 0
        for eeg_uv, rate_hz, trials in recordings_trials:
            parts.append(cue_windows(eeg_uv, rate_hz, order_config, trials, first_trial_id))
            first_trial_id += len(trials)
        band_windows_uv, window_labels, trial_ids = (np.concatenate([part[index] for part in parts])
                                                     for index in range(3))
        expected_count = sum(part[3] for part in parts)
        del parts
        results[filter_order] = {
            "trials": len(trial_labels),
            "trials_lost": len(trial_labels) - len(np.unique(trial_ids)),
            "windows": len(window_labels),
            "windows_lost": expected_count - len(window_labels),
        }
        for class_names in class_sets:
            results[filter_order][class_names] = evaluate_splits(
                band_windows_uv, window_labels, trial_ids, trial_labels, class_names, order_config)
    return results


def cell(result, key, text_format):
    """One table cell from an evaluate_splits result."""
    return "not trainable" if "error" in result else format(result[key], text_format)


def band_rows(people_results, class_names, session_config):
    """Table rows: how often each band is among the 8 selected features (mean per model)."""
    header = ["Person", "Bank order"] + [f"{low}-{high}" for low, high in session_config["fbcsp_bands_freq_hz"]]
    rows = [[person, order, *(f"{count:.1f}" for count in results[order][class_names]["band_counts"])]
            for person, results in people_results.items() for order in COMPARED_ORDERS
            if "band_counts" in results[order][class_names]]
    return table(header, rows)


def error_lines(people_results, class_sets):
    return [f"- {person}, order {order}, {len(class_names)} classes: {results[order][class_names]['error']}"
            for person, results in people_results.items() for order in COMPARED_ORDERS for class_names in class_sets
            if "error" in results[order][class_names]]


def simulated_person(seed):
    """Calibration block of one simulated person, both orders, three and two classes."""
    session_config = load_session_config()
    recording = simulate_session(session_config, load_simulator_config(), seed)
    # Step 1: trials = marker pairs (random rest, then cue) between calibration_start and the first set_start.
    labels = [marker.label for marker in recording.markers]
    first_marker, set_marker = labels.index("calibration_start") + 1, labels.index("set_start")
    calibration = recording.markers[first_marker:set_marker + 1]
    trials = [(calibration[row].time_s, calibration[row + 1].time_s, calibration[row].label)
              for row in range(1, len(calibration) - 1, 2)]
    if len(trials) != session_config["calibration_trial_count"]:
        raise ValueError(f"expected {session_config['calibration_trial_count']} calibration trials, got {len(trials)}")
    eeg_uv = recording.eeg_uv[:, :round(recording.markers[set_marker].time_s * recording.eeg_sampling_rate_hz)]
    class_sets = [("rest", "flexion", "extension"), ("flexion", "extension")]
    return recording.participant_code, evaluate_person(
        [(eeg_uv, recording.eeg_sampling_rate_hz, trials)], session_config, class_sets)


def biomed_person(subject):
    """Flexion vs extension of one real person over the runs without SMR, both orders."""
    session_config = load_session_config()
    recordings_trials = []
    for run_index in BIOMED_RUNS_WITHOUT_SMR:
        recording = load_biomed_spc_run(subject, session_config, run_index)
        if list(recording.eeg_channel_names) != list(session_config["eeg_channel_names"]):
            raise ValueError(f"{subject} run {run_index}: EEG sites differ from the config")
        trials = [(marker.time_s, marker.time_s + CUE_DURATION_S, marker.label) for marker in recording.markers
                  if marker.label in ("flexion", "extension")]
        recordings_trials.append((recording.eeg_uv, recording.eeg_sampling_rate_hz, trials))
    return subject, evaluate_person(recordings_trials, session_config, [("flexion", "extension")])


def run_people(worker, people, max_workers):
    """Run worker over people in a process pool; {code: results} in the order of people."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")   # one BLAS thread per worker process
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        return dict(pool.map(worker, people))


def run_simulator_check(session_config):
    """Three-class and flexion vs extension try-out on 5 simulated people, calibration block only."""
    people = run_people(simulated_person, SIMULATED_PERSON_SEEDS, MAX_WORKERS)
    three, two = ("rest", "flexion", "extension"), ("flexion", "extension")
    lines = preamble("EEG features on the simulator (calibration block)", SIMULATED_NOTE) + [ORDER_NOTE, "",
        "Each seed is a different simulated person. Accuracy is per 500 ms window, pooled over 5 time-ordered "
        "trial-wise splits (StratifiedKFold, no shuffle); CSP, selection and a linear classifier (LDA, one per class "
        "model; M5 will use the SVM) are refitted inside each split. Flexion vs extension is fitted on those two "
        "classes only. Shared = features of the 8 that two splits have in common, mean over split pairs and class "
        "models (chance 1.8, caution below 4).", ""]
    rows = [[person, order, cell(results[order][three], "accuracy", ".1%"), cell(results[order][two], "accuracy", ".1%"),
             cell(results[order][three], "shared", ".1f"), cell(results[order][two], "shared", ".1f"),
             f"{results[order]['trials_lost']} of {results[order]['trials']}", results[order]["windows"],
             results[order]["windows_lost"]]
            for person, results in people.items() for order in COMPARED_ORDERS]
    lines += table(["Person", "Bank order", "3 classes (chance 33 %)", "Flexion vs extension (chance 50 %)",
                    "Shared of 8, 3-class", "Shared of 8, 2-class", "Trials lost to flags", "Cue windows used",
                    "Cue windows flagged"], rows)
    lines += ["## Selected features per band, three-class models (mean count of the 8)"]
    lines += band_rows(people, three, session_config)
    lines += error_lines(people, [three, two])
    write_summary("simulator", lines)


def run_biomed_check(session_config):
    """Flexion vs extension try-out on 9 real people (Biomed_SPC)."""
    people = run_people(biomed_person, BIOMED_SUBJECTS, BIOMED_MAX_WORKERS)
    two = ("flexion", "extension")
    lines = preamble("EEG features on Biomed_SPC, flexion vs extension", NOTE) + [ORDER_NOTE, "",
        f"Real movement of one arm, runs {BIOMED_RUNS_WITHOUT_SMR} (active and resistive, without SMR); the data has "
        "no rest cue. EEG is recorded at 250 Hz and resampled to 500 Hz first (offline-only step). Accuracy is per "
        "500 ms window inside the 3 s cue, 2 classes, chance 50 %, pooled over 5 splits that keep whole trials "
        "together in time order (StratifiedKFold, no shuffle); LDA as the classifier. Shared = features of the 8 "
        "that two splits have in common (chance 1.8, caution below 4).", ""]
    rows = [[person, order, cell(results[order][two], "accuracy", ".1%"), cell(results[order][two], "shared", ".1f"),
             f"{results[order]['trials_lost']} of {results[order]['trials']}", results[order]["windows"],
             results[order]["windows_lost"]]
            for person, results in people.items() for order in COMPARED_ORDERS]
    for order in COMPARED_ORDERS:
        scores = [results[order][two]["accuracy"] for results in people.values() if "accuracy" in results[order][two]]
        rows.append([f"median of {len(scores)}", order, f"{np.median(scores):.1%}" if scores else "-", "", "", "", ""])
    lines += table(["Person", "Bank order", "Flexion vs extension (chance 50 %)", "Shared of 8",
                    "Trials lost to flags", "Cue windows used", "Cue windows flagged"], rows)
    lines += ["## Selected features per band (mean count of the 8)"]
    lines += band_rows(people, two, session_config)
    lines += error_lines(people, [two])
    write_summary("biomed", lines)


# ── blink (REQ-M4-09) ─────────────────────────────────────────────────────────

def blink_person(subject_and_index):
    """M2 blink measurement of one subject on the causal path, with the wider epoch."""
    subject, subject_index = subject_and_index
    session_config = {**load_session_config(), "blink_epoch_s": CAUSAL_BLINK_EPOCH_S}
    # → measure_subject_blinks: source_code/evaluation/prefilter_checks.py
    return subject, measure_subject_blinks(subject, session_config, np.random.default_rng([0, subject_index]),
                                           filter_mode="causal", leak_window_s=CAUSAL_LEAK_WINDOW_S)


def run_blink_check(session_config):
    """REQ-M4-09: leftover blink per site after the causal EEG pre-filter."""
    all_results = run_people(blink_person, [(subject, index) for index, subject in enumerate(BIOMED_SUBJECTS)],
                             MAX_WORKERS)
    results = {subject: result for subject, result in all_results.items()
               if result["blink_count"] >= MIN_BLINKS_PER_SUBJECT}
    names, pass_mark = session_config["eeg_channel_names"], session_config["blink_leak_max_ratio"]
    rate_hz, epoch_s = session_config["eeg_sampling_rate_hz"], CAUSAL_BLINK_EPOCH_S
    # Step 1: the same averages under three search windows, and where each peak lies.
    medians = np.median([result["ratio"] for result in results.values()], axis=0)
    null_medians = np.median([result["null_ratio"] for result in results.values()], axis=0)
    m2_window_medians, whole_medians = (
        np.median([blink_leak_ratio(result["after"][None], result["eye"][None, None], epoch_s, window_s)
                   for result in results.values()], axis=0)
        for window_s in (LEAK_WINDOW_S, tuple(epoch_s))
    )
    peak_times_s = np.array([epoch_s[0] + np.abs(result["after"]).argmax(axis=1) / rate_hz
                             for result in results.values()])
    failed = [name for name, ratio in zip(names, medians) if ratio > pass_mark]
    lines = preamble("Blink leftover on the causal (past samples only) path (REQ-M4-09)", NOTE) + [
        f"Biomed_SPC, {len(results)} subjects with at least {MIN_BLINKS_PER_SUBJECT} blinks, runs "
        f"{BIOMED_RUNS_WITHOUT_SMR}. Same measurement as M2 (REQ-M2-10); EEG pre-filter in causal mode.",
        f"The causal filters delay the leftover, so the verdict uses the peak search window {CAUSAL_LEAK_WINDOW_S} s "
        f"(M2 used {LEAK_WINDOW_S} s) and epochs of {epoch_s} s.", "",
        f"**Verdict: {'FAIL at ' + ', '.join(failed) if failed else 'PASS'}** (leftover ≤ {pass_mark:.2f} of the blink "
        f"at the eye, median over subjects, at every site). Highest site median {medians.max():.3f}.", ""]
    rows = [[name, f"{medians[row]:.3f}", f"{m2_window_medians[row]:.3f}", f"{whole_medians[row]:.3f}",
             f"{null_medians[row]:.3f}", f"{1000 * np.median(peak_times_s[:, row]):+.0f}",
             f"{max(result['ratio'][row] for result in results.values()):.3f}"] for row, name in enumerate(names)]
    lines += table(["Site", f"Ratio {CAUSAL_LEAK_WINDOW_S} s (verdict)", f"Ratio {LEAK_WINDOW_S} s",
                    f"Ratio {tuple(epoch_s)} s", "Random moments", "Median peak time (ms)", "Highest subject"], rows)
    subject_rows = [[subject, result["blink_count"], f"{result['ratio'].max():.3f} ({names[result['ratio'].argmax()]})"]
                    for subject, result in all_results.items()]
    lines += table(["Subject", "Blinks", "Highest site ratio"], subject_rows)
    lines += ["- Blinks inside the first 1.5 s of a run (filters still settling) are not removed from this measurement."]
    write_summary("blink", lines)


def main(part_names):
    """Run the named checks (all when none is named)."""
    sys.stdout.reconfigure(errors="replace")     # a Windows console cannot print every summary character
    checks = {"delay": run_delay_check, "simulator": run_simulator_check, "biomed": run_biomed_check,
              "blink": run_blink_check}
    session_config = load_session_config()
    for part_name in part_names or checks:
        checks[part_name](session_config)


if __name__ == "__main__":
    main(sys.argv[1:])
