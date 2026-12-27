"""What does each FBCSP setting do? One setting changed at a time, up and down, on 9 real people (EEG-Q01, A50).

Writes source_code/evaluation/results/04_eeg_features/parameters/ (summary.md, accuracy_per_person.csv, figures).
Two jobs are scored, both on real movement of one arm (Biomed_SPC, runs without SMR):
    moving   fixation before the cue vs movement: EEG carries a signal here, so settings can show a difference
    flex_ext flexion vs extension: near guessing with every setting so far
Training uses 3 runs (42 movement trials, about one calibration block), testing the other 5 runs; 4 rotations.
Rule fixed before the first run: a setting differs from the current one only when the 95 % interval of the paired
difference over the 9 people excludes 0. No correction for the number of settings. This informs, it tunes nothing.

The follow-up panel repeats the number of bands with filter order 2 and compares with 9 bands at order 2, because fewer
bands and a lower order both shorten the filter delay. Results are kept in accuracy_per_person.csv: a second run only
computes settings that are not in it (delete the file after a code change).

Run from the repository root:  .venv/Scripts/python.exe -m source_code.evaluation.fbcsp_parameter_sweep
"""

import csv
import itertools
from typing import NamedTuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import hilbert, sosfilt, sosfiltfilt, sosfreqz
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from source_code.common.bandpass_filter import design_bandpass_sos
from source_code.common.config_loader import load_session_config
from source_code.common.sliding_windows import window_sample_count
from source_code.datasets.biomed_spc_loader import CUE_DURATION_S, load_biomed_spc_run
from source_code.eeg.fbcsp.fbcsp_model import fit_fbcsp_model, transform_fbcsp
from source_code.eeg.fbcsp.filter_bank import apply_filter_bank
from source_code.eeg.prefilter.eeg_prefilter import filter_eeg_recording, prefilter_eeg_windows
from source_code.evaluation.eeg_feature_checks import (
    ASSUMED_COMPUTE_WIRELESS_SCREEN_S, BIOMED_RUNS_WITHOUT_SMR, BIOMED_SUBJECTS, RESULTS_FOLDER, band_delays_s,
    run_people, table,
)
from source_code.evaluation.prefilter_checks import BLUE, INK, INK2, ORANGE, save_figure

FOLDER = RESULTS_FOLDER / "parameters"
FIXATION_DURATION_S = 2.0
TRAINING_RUN_COUNT = 3
ROTATION_FIRST_RUNS = (0, 2, 4, 6)            # every run is used for training at least once
WORKERS = 2                                   # memory of a small laptop
T_95_NINE_PEOPLE = 2.306
JOBS = {"moving": "Before movement vs moving", "flex_ext": "Flexion vs extension"}
CURRENT = "current"


class Setting(NamedTuple):
    """One variant: panel (which setting is changed), label, and the values used."""

    panel: str
    label: str
    bands_freq_hz: tuple
    filters_per_end: int = 2
    feature_count: int = 8
    filter_order: int = 4
    window_length_s: float = 0.5


def equal_bands(count, low_freq_hz=4.0, high_freq_hz=40.0):
    edges = np.linspace(low_freq_hz, high_freq_hz, count + 1).round(3)
    return tuple(zip(edges[:-1].tolist(), edges[1:].tolist()))


NINE = equal_bands(9)
BASE = Setting(CURRENT, CURRENT, NINE)      # the setting this comparison started from: filter order 4
ADOPTED_FILTER_ORDER = 2                    # chosen from this comparison (Sponsor, 2026-12-28); the config holds it
PANELS = {   # panel -> (title, settings in display order; None = the current setting)
    "width": ("Number of bands over 4-40 Hz (band width)", [
        *(Setting("width", f"{count}\n({36 / count:.3g} Hz)", equal_bands(count)) for count in (1, 3, 6, 7)), None,
        *(Setting("width", f"{count}\n({36 / count:.3g} Hz)", equal_bands(count)) for count in (12, 18))]),
    "range": ("Frequency range, bands kept 4 Hz wide", [
        Setting("range", "8-32 Hz\n(6 bands)", NINE[1:7]), Setting("range", "4-28 Hz\n(6 bands)", NINE[:6]),
        Setting("range", "4-32 Hz\n(7 bands)", NINE[:7]), Setting("range", "8-40 Hz\n(8 bands)", NINE[1:]), None]),
    "filters": ("CSP filters per end", [
        Setting("filters", "1", NINE, filters_per_end=1), None,
        *(Setting("filters", str(count), NINE, filters_per_end=count) for count in (3, 4))]),
    "features": ("Number of selected features", [
        *(Setting("features", str(count), NINE, feature_count=count) for count in (2, 4)), None,
        *(Setting("features", str(count), NINE, feature_count=count) for count in (12, 16, 36))]),
    "order": ("Filter order (steepness of the band edges)", [
        Setting("order", "2", NINE, filter_order=2), None, Setting("order", "6", NINE, filter_order=6)]),
    "window": ("Window length (s)", [
        Setting("window", "0.25", NINE, window_length_s=0.25), None,
        *(Setting("window", str(length), NINE, window_length_s=length) for length in (1.0, 1.5))]),
    "width_order2": ("Follow-up: number of bands with order 2", [
        *(Setting("width_order2", f"{count}\n({36 / count:.3g} Hz)", equal_bands(count), filter_order=2)
          for count in (1, 3, 6, 7)), None]),
}
CURRENT_LABELS = {"width": "9\n(4 Hz)", "range": "4-40 Hz\n(9 bands)", "filters": "2", "features": "8", "order": "4",
                  "window": "0.5", "width_order2": "9\n(4 Hz)"}
SETTINGS = [BASE, *(setting for _, settings in PANELS.values() for setting in settings if setting)]
REFERENCE_ROWS = dict.fromkeys(PANELS, 0) | {   # the setting that None stands for and that a panel is compared with
    "width_order2": SETTINGS.index(Setting("order", "2", NINE, filter_order=2))}


def compact_windows(windows_uv):
    """32 stand-in samples per window with exactly the same mean and covariance as the real window.

    CSP and log-variance only use those two, so results are identical and 8 to 30 times less memory is needed.
    Input: (..., n_channels, n_samples). Output: (..., n_channels, 2 * n_channels), float32.
    """
    mean = windows_uv.mean(axis=-1, keepdims=True)
    centred = windows_uv - mean
    eigenvalues, vectors = np.linalg.eigh(centred @ centred.swapaxes(-1, -2) / windows_uv.shape[-1])
    root = vectors * np.sqrt(np.clip(eigenvalues, 0, None))[..., None, :] * np.sqrt(windows_uv.shape[-2])
    return (np.concatenate([root, -root], axis=-1) + mean).astype(np.float32)


def load_runs(subject, session_config):
    """Pre-filtered runs of one person: list of (raw EEG, rate, referenced 500 Hz signal, trials)."""
    runs = []
    for run_index in BIOMED_RUNS_WITHOUT_SMR:
        recording = load_biomed_spc_run(subject, session_config, run_index)
        if list(recording.eeg_channel_names) != list(session_config["eeg_channel_names"]):
            raise ValueError(f"{subject} run {run_index}: EEG sites differ from the config")
        durations_s = {"fixation": FIXATION_DURATION_S, "flexion": CUE_DURATION_S, "extension": CUE_DURATION_S}
        trials = [(marker.time_s, marker.time_s + durations_s[marker.label], marker.label)
                  for marker in recording.markers if marker.label in durations_s]
        rate_hz = recording.eeg_sampling_rate_hz
        # → filter_eeg_recording: source_code/eeg/prefilter/eeg_prefilter.py
        runs.append((recording.eeg_uv, rate_hz, filter_eeg_recording(recording.eeg_uv, rate_hz, session_config)[1],
                     trials))
    return runs


def windows_of_bank(runs, session_config):
    """(compact band windows, labels, trial ids, run rows) of all windows wholly inside a fixation or a cue."""
    rate_hz = session_config["eeg_sampling_rate_hz"]
    length = window_sample_count(session_config["eeg_window_length_s"], rate_hz)
    windows, labels, trial_ids, run_rows, next_trial_id = [], [], [], [], 0
    for run_row, (eeg_uv, raw_rate_hz, referenced_uv, trials) in enumerate(runs):
        # → prefilter_eeg_windows (kept window ends): source_code/eeg/prefilter/eeg_prefilter.py
        ends = prefilter_eeg_windows(eeg_uv, raw_rate_hz, session_config, "decoder").window_end_sample_indices
        # → apply_filter_bank: source_code/eeg/fbcsp/filter_bank.py
        band_signal_uv = apply_filter_bank(referenced_uv, session_config)[0]
        for start_s, end_s, label in trials:
            inside = ends[(ends - length >= round(start_s * rate_hz)) & (ends <= round(end_s * rate_hz))]
            if len(inside):
                windows.append(compact_windows(np.stack([band_signal_uv[..., end - length:end] for end in inside])))
            labels += [label] * len(inside)
            trial_ids += [next_trial_id] * len(inside)
            run_rows += [run_row] * len(inside)
            next_trial_id += 1
    return np.concatenate(windows), np.array(labels), np.array(trial_ids), np.array(run_rows)


def score(windows, labels, trial_ids, run_rows, class_names, session_config):
    """Mean over the rotations: (accuracy on other runs, accuracy on the training runs, share of features kept).

    Accuracy = mean of the two class accuracies, 0.5 = guessing.
    """
    run_count = len(np.unique(run_rows))
    accuracies, selections = [], []
    for first_run in ROTATION_FIRST_RUNS:
        training = np.isin(run_rows, (first_run + np.arange(TRAINING_RUN_COUNT)) % run_count)
        # → fit_fbcsp_model, transform_fbcsp: source_code/eeg/fbcsp/fbcsp_model.py
        # Two classes: the second class model mirrors the first, so only the first one feeds the classifier.
        models = fit_fbcsp_model(windows[training], labels[training], trial_ids[training], session_config,
                                 class_names=class_names)[:1]
        features, truth = transform_fbcsp(models, windows)[class_names[0]], labels == class_names[0]
        predicted = LinearDiscriminantAnalysis(priors=[0.5, 0.5]).fit(features[training], truth[training]).predict(features)
        accuracies.append([np.mean([(predicted == truth)[rows & (truth == value)].mean() for value in (True, False)])
                           for rows in (~training, training)])
        selections.append(set(models[0].selected_feature_indices.tolist()))
    kept = np.mean([len(first & second) / len(first) for first, second in itertools.combinations(selections, 2)])
    return (*np.mean(accuracies, axis=0), kept)


def sweep_person(subject_and_rows):
    """(subject, {(setting row, job): score}) of one person for the asked rows of SETTINGS."""
    subject, asked_rows = subject_and_rows
    base_config = load_session_config()
    runs, results = load_runs(subject, base_config), {}
    bank_of = lambda setting: (setting.bands_freq_hz, setting.filter_order, setting.window_length_s)
    for bank in dict.fromkeys(bank_of(SETTINGS[row]) for row in asked_rows):
        bank_config = {**base_config, "fbcsp_bands_freq_hz": [list(band) for band in bank[0]],
                       "fbcsp_filter_order": bank[1], "eeg_window_length_s": bank[2]}
        windows, labels, trial_ids, run_rows = windows_of_bank(runs, bank_config)
        moving_labels = np.where(labels == "fixation", "fixation", "movement")
        in_cue = labels != "fixation"
        for row in asked_rows:
            setting = SETTINGS[row]
            if bank_of(setting) == bank:
                config = {**bank_config, "csp_filters_per_end": setting.filters_per_end,
                          "selected_feature_count": setting.feature_count}
                results[row, "moving"] = score(windows, moving_labels, trial_ids, run_rows, ("movement", "fixation"), config)
                results[row, "flex_ext"] = score(windows[in_cue], labels[in_cue], trial_ids[in_cue], run_rows[in_cue],
                                                 ("flexion", "extension"), config)
    print(subject, "done", flush=True)
    return subject, results


def paired_difference(values, current_values):
    """Mean difference over people and half the width of its 95 % interval."""
    difference = np.asarray(values) - np.asarray(current_values)
    return difference.mean(), T_95_NINE_PEOPLE * difference.std(ddof=1) / np.sqrt(len(difference))


def verdict(mean, half_width):
    return "no clear change" if abs(mean) <= half_width else ("BETTER" if mean > 0 else "WORSE")


def slowest_delays_ms(setting, session_config):
    """(system delay, full reaction time) in ms of the slowest band, energy-weighted, no wrong decision."""
    filters_s = max(band_delays_s(session_config, setting.filter_order, band)[4] for band in setting.bands_freq_hz)
    system_s = filters_s + session_config["activity_step_s"] + ASSUMED_COMPUTE_WIRELESS_SCREEN_S
    return 1000 * system_s, 1000 * (system_s + setting.window_length_s / 2)


def panel_rows(panel):
    """(label, row in SETTINGS) in display order, the current setting included."""
    return [(CURRENT_LABELS[panel], REFERENCE_ROWS[panel]) if setting is None else (setting.label, SETTINGS.index(setting))
            for setting in PANELS[panel][1]]


def read_stored():
    """{(changed, value, job, person): (accuracy new runs, accuracy training runs, features kept)} from the csv file."""
    path = FOLDER / "accuracy_per_person.csv"
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as csv_file:
        return {tuple(row[:4]): tuple(map(float, row[4:])) for row in list(csv.reader(csv_file))[1:]}


def write_results(results, delays_ms, limit_ms):
    """summary.md and accuracy_per_person.csv. results: (settings, jobs, people, 3)."""
    lines = ["# What each FBCSP setting does (one changed at a time)", "",
             "9 real people (Biomed_SPC, one arm, real movement). Made by "
             "[fbcsp_parameter_sweep.py](../../../fbcsp_parameter_sweep.py). Trained on 3 runs (42 movement trials, about one "
             "calibration block), tested on the other 5, 4 rotations. Accuracy per window, 50 % = guessing.", "",
             "Change = difference from the current setting in points, with its 95 % interval over the 9 people. BETTER / "
             "WORSE only when the interval excludes 0; not corrected for the number of settings compared, so one or two "
             "false alarms are expected. The comparison started from filter order 4; order 2 was adopted afterwards. \"Before movement\" is the 2 s fixation, not true rest. Delay = slowest band, "
             f"energy-weighted, limit {limit_ms} ms; reaction = delay + half a window.", ""]
    for panel, (title, _) in PANELS.items():
        rows, reference = [], REFERENCE_ROWS[panel]
        for label, row in panel_rows(panel):
            cells = [label.replace("\n", " ") + (" **(start)**" if row == 0 else " **(compared with)**" if row == reference else "")]
            for job in range(len(JOBS)):
                accuracy = 100 * results[row, job, :, 0]
                mean, half = paired_difference(accuracy, 100 * results[reference, job, :, 0])
                cells += [f"{accuracy.mean():.1f} %",
                          "-" if row == reference else f"{mean:+.1f} ± {half:.1f} {verdict(mean, half)}"]
            cells += [f"{100 * results[row, 0, :, 1].mean():.1f} %", f"{100 * results[row, 0, :, 2].mean():.0f} %",
                      f"{delays_ms[row][0]:.0f}{' OVER' if delays_ms[row][0] > limit_ms else ''}", f"{delays_ms[row][1]:.0f}"]
            rows.append(cells)
        lines += [f"## {title}", *table(["Value", "Moving: accuracy", "Moving: change", "Flex/ext: accuracy",
                                         "Flex/ext: change", "Moving: on training trials", "Same features chosen again",
                                         "Delay (ms)", "Reaction (ms)"], rows)]
    (FOLDER / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(FOLDER / "accuracy_per_person.csv", "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["changed", "value", "job", "person", "accuracy_new_runs", "accuracy_training_runs", "features_kept"])
        for (row, setting), (job, job_name), (person, subject) in itertools.product(
                enumerate(SETTINGS), enumerate(JOBS), enumerate(BIOMED_SUBJECTS)):
            writer.writerow([setting.panel, setting.label.replace("\n", " "), job_name, subject,
                             *results[row, job, person].round(4)])
    print("\n".join(lines))


def plot_accuracy(results):
    fig, axes = plt.subplots(2, 4, figsize=(18, 8.6), sharey=True, layout="constrained")
    for axis, (panel, (title, _)) in zip(axes.flat, PANELS.items()):
        rows, reference = panel_rows(panel), REFERENCE_ROWS[panel]
        x = np.arange(len(rows))
        for job, (colour, marker) in enumerate(((BLUE, "o"), (ORANGE, "s"))):
            accuracy = 100 * results[[row for _, row in rows], job, :, 0]
            half = [paired_difference(values, 100 * results[reference, job, :, 0])[1] for values in accuracy]
            axis.errorbar(x, accuracy.mean(axis=1), yerr=half, color=colour, marker=marker, capsize=4, linewidth=2,
                          label=list(JOBS.values())[job])
        axis.plot(x, 100 * results[[row for _, row in rows], 0, :, 1].mean(axis=1), color=BLUE, linestyle=":",
                  linewidth=1.5, label="Before movement vs moving,\non the training trials (memorising)")
        axis.axhline(50, color=INK, linestyle="--", linewidth=1, label="guessing")
        axis.axvspan(*(np.array([-0.4, 0.4]) + [row for _, row in rows].index(reference)), color="#fff1b8", zorder=0,
                     label="setting compared with (start;\nfollow-up panel: 9 bands, order 2)")
        axis.set_xticks(x, [label for label, _ in rows])
        axis.set_title(title)
        axis.set_ylim(45, 95)
    for axis in axes[:, 0]:
        axis.set_ylabel("Correct windows (%)")
    axes[-1, -1].axis("off")
    axes[-1, -1].legend(*axes[0, 0].get_legend_handles_labels(), fontsize=11, frameon=False, loc="center")
    fig.suptitle("One FBCSP setting changed at a time: 9 real people, trained on 42 movement trials, tested on other runs")
    fig.text(0.01, -0.01, "Bars: 95 % interval of the difference from the highlighted setting. Only one setting changes per panel; "
             "all others stay at the starting value, order 4 (follow-up panel: order 2).", fontsize=9, color=INK2, va="top")
    save_figure(fig, FOLDER / "7_accuracy_per_setting.png", "")


def plot_delay(delays_ms, limit_ms):
    shown = ("width", "width_order2", "range", "order", "window")
    fig, axes = plt.subplots(1, len(shown), figsize=(21, 5), sharey=True, layout="constrained",
                             width_ratios=[max(4, len(panel_rows(panel))) for panel in shown])
    for axis, panel in zip(axes, shown):
        rows = panel_rows(panel)
        system = np.array([delays_ms[row][0] for _, row in rows])
        filling = np.array([delays_ms[row][1] for _, row in rows]) - system
        axis.bar(range(len(rows)), system, color=[ORANGE if value > limit_ms else BLUE for value in system])
        axis.bar(range(len(rows)), filling, bottom=system, color="#d9d9d9")
        for x, value in enumerate(system):
            axis.text(x, 20, f"{value:.0f}", ha="center", va="bottom", color="white", fontsize=10, fontweight="bold")
        axis.axhline(limit_ms, color=INK, linestyle="--", linewidth=1)
        axis.set_xticks(range(len(rows)), [label + ("\nstart" if row == 0 else "") for label, row in rows], fontsize=9)
        axis.set_title(PANELS[panel][0].replace(" (steepness of the band edges)", ""), fontsize=10)
        axis.grid(False)
    axes[0].set_ylabel("Time (ms), slowest band")
    fig.suptitle(f"Delay per setting. Coloured = system delay (limit {limit_ms} ms, orange = over), grey = extra waiting "
                 "until the window is half filled")
    fig.text(0.01, -0.01, "CSP filters per end and number of features do not change the filter delay.", fontsize=9,
             color=INK2, va="top")
    save_figure(fig, FOLDER / "8_delay_per_setting.png", "")


def curve_lag_ms(reference, delayed, step_ms, longest_ms=600):
    """How much later `delayed` follows `reference`: the shift with the highest correlation, in ms."""
    shifts = range(round(longest_ms / step_ms) + 1)
    match = [np.corrcoef(reference[:len(reference) - shift], delayed[shift:])[0, 1] for shift in shifts]
    return step_ms * int(np.argmax(match))


def mu_latency_person(subject):
    """(subject, (order 4, order 2)): ms until the live filters show the mu band (8-12 Hz) of the ERD site, real EEG.

    Strength of the mu band, averaged over all cues from 2 s before to 3 s after the cue. Reference = the same
    recording filtered forward and backward (OFFLINE ONLY), which has no delay.
    """
    session_config = load_session_config()
    rate_hz, site = session_config["eeg_sampling_rate_hz"], session_config["eeg_channel_names"].index(session_config["erd_channel_name"])
    before, after, step = round(2 * rate_hz), round(CUE_DURATION_S * rate_hz), 5
    epochs = []
    for eeg_uv, raw_rate_hz, live_uv, trials in load_runs(subject, session_config):
        # → filter_eeg_recording: source_code/eeg/prefilter/eeg_prefilter.py
        no_delay_uv = filter_eeg_recording(eeg_uv, raw_rate_hz, session_config, "zero_phase")[1][site]
        sos_4, sos_2 = (design_bandpass_sos(NINE[1], order, rate_hz) for order in (4, 2))
        strength = np.abs(hilbert([sosfiltfilt(sos_2, no_delay_uv), sosfilt(sos_4, live_uv[site]), sosfilt(sos_2, live_uv[site])])) ** 2
        for start_s, _, label in trials:
            cue = round(start_s * rate_hz)
            if label != "fixation" and cue - before >= 1.5 * rate_hz and cue + after <= strength.shape[1]:   # filters settled
                epochs.append(strength[:, cue - before:cue + after:step])
    reference, *live = np.mean(epochs, axis=0)
    print(subject, "mu latency done", flush=True)
    return subject, tuple(curve_lag_ms(reference, curve, 1000 * step / rate_hz) for curve in live)


def mu_latencies_ms():
    """(people, 2) latency with order 4 and order 2; stored in mu_latency.csv, delete it after a code change."""
    path = FOLDER / "mu_latency.csv"
    if not path.exists():
        people = run_people(mu_latency_person, list(BIOMED_SUBJECTS), WORKERS)
        with open(path, "w", newline="", encoding="utf-8") as csv_file:
            csv.writer(csv_file).writerows([["person", "order_4_ms", "order_2_ms"], *([name, *people[name]] for name in BIOMED_SUBJECTS)])
    with open(path, newline="", encoding="utf-8") as csv_file:
        return np.array([list(map(float, row[1:])) for row in list(csv.reader(csv_file))[1:]])


def plot_order_change(results, session_config, latencies_ms):
    """Before (filter order 4) and after (order 2): accuracy per person, delay per band, speed and band edge."""
    looks = ((0, 4, ORANGE, "BEFORE: order 4"), (REFERENCE_ROWS["width_order2"], 2, BLUE, "AFTER: order 2"))
    rate_hz, limit_ms = session_config["eeg_sampling_rate_hz"], session_config["max_latency_ms"]
    fig, ((people, delay), (speed, edge)) = plt.subplots(2, 2, figsize=(17, 12.5), layout="constrained")
    scores = [100 * results[row, 0, :, 0] for row, *_ in looks]
    mean, half = paired_difference(scores[1], scores[0])
    band = NINE[1]                                            # 8-12 Hz (mu) is the example band of the lower panels
    freqs_hz = np.linspace(2, 26, 1201)
    for side, ((_, order, colour, name), score) in enumerate(zip(looks, scores)):
        # A: every person, then the average.
        x = np.r_[np.arange(len(score)), len(score) + 0.6] + 0.4 * side - 0.2
        values = np.r_[score, score.mean()]
        people.bar(x, values, 0.38, color=colour, label=name)
        for left, value in zip(x, values):
            people.text(left, value + 0.5, f"{value:.0f}" if left < len(score) - 0.5 else f"{value:.1f}", ha="center",
                        fontsize=9.5, fontweight="bold")
        # B: system delay per band.
        delays_ms = [slowest_delays_ms(BASE._replace(bands_freq_hz=(each,), filter_order=order), session_config)[0]
                     for each in NINE]
        delay.bar(np.arange(9) + 0.4 * side - 0.2, delays_ms, 0.38, color=colour, label=name)
        for left, value in enumerate(delays_ms):
            delay.text(left + 0.4 * side - 0.2, value + 6, f"{value:.0f}", ha="center", fontsize=9.5, fontweight="bold")
        # C: measured time until the mu band is seen, every person, then the average.
        values = np.r_[latencies_ms[:, side], latencies_ms[:, side].mean()]
        speed.bar(x, values, 0.38, color=colour, label=name)
        for left, value in zip(x, values):
            speed.text(left, value + 4, f"{value:.0f}", ha="center", fontsize=9.5, fontweight="bold")
        # D: how well the 8-12 Hz filter blocks its neighbour.
        gain_db = 20 * np.log10(np.abs(sosfreqz(design_bandpass_sos(band, order, rate_hz), freqs_hz, fs=rate_hz)[1]))
        at_neighbour = np.interp(14, freqs_hz, gain_db)
        edge.plot(freqs_hz, gain_db, color=colour, linewidth=3, label=name)
        edge.plot(14, at_neighbour, "o", color=colour, markersize=10)
        edge.annotate(f"{name.split(':')[0]}: {at_neighbour:.1f} dB\n{100 * 10 ** (at_neighbour / 20):.0f} % leaks in".replace("-", "\u2212"),
                      (14, at_neighbour), xytext=(19.2, at_neighbour + (6 if order == 2 else -13)), color=colour, fontweight="bold",
                      fontsize=12, va="center", arrowprops={"arrowstyle": "-", "color": colour})
    people.axhline(50, color=INK, linestyle="--", linewidth=1)
    people.text(8.95, 50.4, "guessing", ha="center", fontsize=10)
    people.set_xticks([*range(9), 9.6], [*BIOMED_SUBJECTS, "AVERAGE"])
    people.set(ylim=(45, 90), ylabel="Correct windows (%)", xlabel="Person")
    people.set_title(f"A. BETTER: accuracy, baseline vs movement execution\nReal EEG of 9 people: {mean:+.1f} points on average (\u00b1 {half:.1f})",
                     loc="left", fontweight="bold")
    delay.axhline(limit_ms, color="#c00000", linestyle="--", linewidth=2)
    delay.text(8.45, limit_ms + 8, f"limit {limit_ms} ms", color="#c00000", ha="right", fontweight="bold")
    delay.set_xticks(range(9), [f"{low:.0f}\u2013{high:.0f}" for low, high in NINE])
    delay.set(ylim=(0, 600), ylabel="System delay (ms)", xlabel="Frequency band (Hz)")
    delay.set_title("B. BETTER: system delay of every band\nCalculated from the filters: the slowest band (4\u20138 Hz) is now under the limit", loc="left", fontweight="bold")
    speed.set_xticks([*range(9), 9.6], [*BIOMED_SUBJECTS, "AVERAGE"])
    speed.set(ylim=(0, 370), ylabel="Latency of the mu band (ms)", xlabel="Person")
    speed.set_title("C. BETTER: how fast the mu band (8\u201312 Hz) can be read at C3\nMeasured on real EEG of 9 people", loc="left", fontweight="bold")
    edge.axvspan(*band, color="#dcefdc", zorder=0)
    edge.axvspan(12, 16, color="#eeeeee", zorder=0)
    edge.text(10, 2.5, "wanted band\n8\u201312 Hz", ha="center", fontsize=10)
    edge.text(14, 2.5, "next band\n12\u201316 Hz", ha="center", fontsize=10)
    edge.set(ylim=(-60, 10), xlim=(2, 26), ylabel="Filter gain (dB, 0 = passes fully)", xlabel="Frequency (Hz)")
    edge.set_title("D. WORSE: how well the neighbouring band is blocked\nCalculated from the filters: the price of a faster filter", loc="left", fontweight="bold")
    for axis in (people, delay, speed, edge):
        axis.grid(False)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(loc="lower left" if axis is edge else "upper right", fontsize=11, framealpha=1)
    fig.suptitle("FBCSP filter order: before (4) and after (2)", fontsize=20, fontweight="bold")
    save_figure(fig, FOLDER / "9_filter_order_before_after.png", "")


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    session_config = load_session_config()
    now = (tuple(tuple(map(float, band)) for band in session_config["fbcsp_bands_freq_hz"]), session_config["csp_filters_per_end"],
           session_config["selected_feature_count"], session_config["fbcsp_filter_order"], session_config["eeg_window_length_s"])
    if now != tuple(BASE._replace(filter_order=ADOPTED_FILTER_ORDER)[2:]):
        raise ValueError(f"the config {now} no longer matches the setting adopted after this comparison")
    stored = read_stored()
    key = lambda row, job, subject: (SETTINGS[row].panel, SETTINGS[row].label.replace("\n", " "), job, subject)
    missing = [row for row in range(len(SETTINGS))
               if any(key(row, job, subject) not in stored for job in JOBS for subject in BIOMED_SUBJECTS)]
    if missing:
        people = run_people(sweep_person, [(subject, missing) for subject in BIOMED_SUBJECTS], WORKERS)
        stored |= {key(row, job, subject): values for subject, scores in people.items() for (row, job), values in scores.items()}
    results = np.array([[[stored[key(row, job, subject)] for subject in BIOMED_SUBJECTS] for job in JOBS]
                        for row in range(len(SETTINGS))])
    delays_ms = [slowest_delays_ms(setting, session_config) for setting in SETTINGS]
    write_results(results, delays_ms, session_config["max_latency_ms"])
    plot_accuracy(results)
    plot_delay(delays_ms, session_config["max_latency_ms"])
    plot_order_change(results, session_config, mu_latencies_ms())


if __name__ == "__main__":
    main()
