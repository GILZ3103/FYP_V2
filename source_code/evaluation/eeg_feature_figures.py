"""M4 result figures: EEG features (FBCSP and ERD).

Writes source_code/evaluation/results/04_eeg_features/figures/*.png. Figures 1, 2, 3 and 6 (right) read the tables of
the existing summary.md files, so no number is typed by hand and no slow check is run again; figures 4, 5 and 6 (left)
are computed here. Run eeg_feature_checks first. Development check: proves the code, not the method.

Run from the repository root:  .venv/Scripts/python.exe -m source_code.evaluation.eeg_feature_figures
"""

import hashlib
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np

from source_code.common.config_loader import load_session_config
from source_code.common.sliding_windows import window_sample_count
from source_code.datasets.biomed_spc_loader import CUE_DURATION_S, load_biomed_spc_run
from source_code.datasets.simulator.simulate_session import simulate_session
from source_code.datasets.simulator.simulator_config import load_simulator_config
from source_code.eeg.erd.erd_band_power import compute_erd_band_power, compute_erd_ratio
from source_code.eeg.fbcsp.csp_spatial_filters import compute_window_covariances, fit_csp_filters
from source_code.eeg.fbcsp.filter_bank import apply_filter_bank
from source_code.eeg.prefilter.eeg_prefilter import prefilter_eeg_windows
from source_code.evaluation.eeg_feature_checks import (
    BIOMED_MAX_WORKERS, MAX_WORKERS, RESULTS_FOLDER, SIMULATED_PERSON_SEEDS, cue_windows, run_people,
)
from source_code.evaluation.fbcsp_parameter_sweep import load_runs
from source_code.evaluation.prefilter_checks import BIOMED_SUBJECTS, BLUE, GRID, INK, INK2, ORANGE, save_figure

FIGURES_FOLDER = RESULTS_FOLDER / "figures"
NOTE = "Development check, settings provisional (9 bands, 2 filters per end, 8 features)."

# Measuring choices for these figures only, not pipeline settings.
FIGURE_ORDER = 2                              # filter-bank order shown unless a figure says otherwise
MAP_RUNS = (1, 3, 5, 8)
MAP_BANDS_HZ = ((8, 12), (20, 24))
MAP_PERSON = "S01"                            # the first person, fixed in advance
CLASSES = ("flexion", "extension")
GRID_BAND_HZ = (12, 16)

plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": INK2,
                     "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False})


def parse_tables(text):
    """All markdown tables of a summary.md, each a list of {column name: cell text}."""
    tables, header = [], None
    for line in text.splitlines():
        if not line.startswith("|"):
            header = None
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if header is None:
            header = cells
            tables.append([])
        elif not all(set(cell) <= set("-:") for cell in cells):
            tables[-1].append(dict(zip(header, cells, strict=True)))
    return tables


def read_table(part_name, column_start):
    """The one table of <part>/summary.md with a column starting with column_start; fails loudly when missing."""
    path = RESULTS_FOLDER / part_name / "summary.md"
    found = [rows for rows in parse_tables(path.read_text(encoding="utf-8"))
             if rows and any(column.startswith(column_start) for column in rows[0])]
    if len(found) != 1:
        raise ValueError(f"{path}: expected one table with a column '{column_start}...', found {len(found)}")
    return found[0]


def column(row, column_start):
    return next(value for name, value in row.items() if name.startswith(column_start))


def people_rows(part_name, column_start):
    """{person: row} of the FIGURE_ORDER rows."""
    rows = {row["Person"]: row for row in read_table(part_name, column_start)
            if row["Bank order"] == str(FIGURE_ORDER) and not row["Person"].startswith("median")}
    if not rows:
        raise ValueError(f"{part_name}: no rows of bank order {FIGURE_ORDER}")
    return rows


def save(fig, file_name, note=NOTE):
    """Note at 9 pt (save_figure writes its own at 7 pt, so it gets an empty one)."""
    fig.text(0.01, -0.01, note, fontsize=9, color=INK2, va="top")
    save_figure(fig, FIGURES_FOLDER / file_name, "")


# ── figures 1, 2, 3: from the summary tables ──────────────────────────────────

def plot_accuracy():
    real = [float(row["Flexion vs extension (chance 50 %)"].rstrip("%"))
            for row in people_rows("biomed", "Flexion vs extension").values()]
    simulated = people_rows("simulator", "3 classes")
    simulated_two, simulated_three = (
        [float(column(row, start).rstrip("%")) for row in simulated.values()]
        for start in ("Flexion vs extension", "3 classes"))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True, width_ratios=(2, 1.2), layout="constrained")
    panels = [
        (axes[0], "Flexion vs extension (2 classes)", 50.0,
         [(f"{len(real)} real people\n(Biomed_SPC)", real, BLUE, "o"),
          (f"{len(simulated_two)} SIMULATED\npeople", simulated_two, ORANGE, "D")]),
        (axes[1], "Rest / flexion / extension (3 classes)", 100 / 3,
         [(f"{len(simulated_three)} SIMULATED\npeople", simulated_three, ORANGE, "D")]),
    ]
    for axis, title, guess, groups in panels:
        for x, (_, values, colour, marker) in enumerate(groups):
            axis.bar(x, np.mean(values), width=0.55, color=colour, alpha=0.25)
            axis.scatter(x + np.linspace(-0.2, 0.2, len(values)), values, color=colour, marker=marker, zorder=3)
            axis.text(x, 4, f"mean {np.mean(values):.1f} %", ha="center")
        axis.axhline(guess, color=INK, linestyle="--", linewidth=1)
        axis.text(1.0, guess + 1, f"guessing {guess:.1f} %", transform=axis.get_yaxis_transform(), ha="right",
                  va="bottom", fontsize=9)
        axis.set_xticks(range(len(groups)), [group[0] for group in groups])
        axis.set_xlim(-0.6, len(groups) - 0.4)
        axis.set_title(title)
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("Correct 0.5 s windows (%)")
    fig.suptitle(f"Try-out accuracy per person (LDA, splits by whole trials, filter order {FIGURE_ORDER})")
    save(fig, "1_accuracy_per_person.png")


def plot_selected_bands():
    session_config = load_session_config()
    band_names = [f"{low}-{high}" for low, high in session_config["fbcsp_bands_freq_hz"]]
    rows = people_rows("biomed", band_names[0])
    values = np.array([[float(row[band]) for band in band_names] for row in rows.values()])
    even = 8 / len(band_names)

    fig, axis = plt.subplots(figsize=(9, 5.4), layout="constrained")
    image = axis.imshow(values, cmap="Blues", vmin=0, vmax=values.max(), aspect="auto")
    for (row, col), value in np.ndenumerate(values):
        axis.text(col, row, f"{value:.1f}", ha="center", va="center",
                  color="white" if value > 0.6 * values.max() else INK)
    axis.grid(False)
    axis.set_xticks(range(len(band_names)), band_names)
    axis.set_yticks(range(len(rows)), list(rows))
    axis.set_xlabel("Band (Hz)")
    axis.set_ylabel("Real person (Biomed_SPC)")
    axis.set_title(f"Where the 8 selected features come from, flexion vs extension, filter order {FIGURE_ORDER}\n"
                   f"Mean count per band over 5 splits; an even spread would be {even:.1f} in every cell")
    bar = fig.colorbar(image, ax=axis, label="Selected features (of 8)")
    bar.ax.axhline(even, color=ORANGE, linewidth=2)
    bar.ax.text(-0.3, even, f"even {even:.1f}", transform=bar.ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=9, color=ORANGE)
    save(fig, "2_selected_bands.png")


def plot_delay():
    rows = read_table("delay", "System delay")
    limit_ms = load_session_config()["max_latency_ms"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True, layout="constrained")
    for axis, order in zip(axes, (4, 2)):
        order_rows = [row for row in rows if row["Bank order"] == str(order)]
        if not order_rows:
            raise ValueError(f"delay: no rows of bank order {order}")
        bands = [row["Band (Hz)"] for row in order_rows]
        for name, label, colour, marker in (("System delay", "no wrong decision", BLUE, "o"),
                                            ("With one wrong decision", "one wrong decision", ORANGE, "s")):
            values = [float(row[name].split("/")[1]) for row in order_rows]     # "centre / energy-weighted"
            axis.plot(bands, values, color=colour, marker=marker, label=label)
        axis.axhline(limit_ms, color=INK, linestyle="--", linewidth=1, label=f"limit {limit_ms} ms")
        axis.set_title(f"Filter-bank order {order}")
        axis.set_xlabel("Band (Hz)")
        axis.tick_params(axis="x", rotation=45)
        axis.grid(axis="y", color=GRID)
    axes[0].set_ylim(0, 700)
    axes[0].set_ylabel("System delay (ms)")
    axes[1].legend(loc="lower right", frameon=False)
    fig.suptitle("System delay per band against the limit (energy-weighted filter delay + 125 ms vote + "
                 "60 ms assumed for computing, wireless, screen)", fontsize=11)
    save(fig, "3_delay_vs_limit.png")


# ── figures 4, 5: CSP on two halves of the trials ─────────────────────────────

def map_config():
    return {**load_session_config(), "fbcsp_bands_freq_hz": [list(band) for band in MAP_BANDS_HZ]}


def half_covariances(subject):
    """Mean window covariance, (halves A/B, bands, flexion/extension, 16, 16), of one real person.

    Half A = trials with (trial_id // 2) % 2 == 0: whole flexion-extension pairs, so both halves hold both classes.
    """
    session_config = map_config()
    parts, first_trial_id = [], 0
    for run_index in MAP_RUNS:
        recording = load_biomed_spc_run(subject, session_config, run_index)
        if list(recording.eeg_channel_names) != list(session_config["eeg_channel_names"]):
            raise ValueError(f"{subject} run {run_index}: EEG sites differ from the config")
        trials = [(marker.time_s, marker.time_s + CUE_DURATION_S, marker.label) for marker in recording.markers
                  if marker.label in CLASSES]
        parts.append(cue_windows(recording.eeg_uv, recording.eeg_sampling_rate_hz, session_config, trials,
                                 first_trial_id))
        first_trial_id += len(trials)
    windows_uv, labels, trial_ids = (np.concatenate([part[index] for part in parts]) for index in range(3))
    half = (trial_ids // 2) % 2
    result = []
    for half_index in (0, 1):
        per_band = []
        for band in range(len(MAP_BANDS_HZ)):
            per_class = []
            for name in CLASSES:
                chosen = (half == half_index) & (labels == name)
                if not chosen.any():
                    raise ValueError(f"{subject}: half {half_index} has no {name} window")
                per_class.append(compute_window_covariances(windows_uv[chosen, band]).mean(axis=0))
            per_band.append(per_class)
        result.append(per_band)
    return subject, np.array(result)


def all_half_covariances():
    """{subject: half_covariances}; cached in the system temp folder (delete the file after a code change)."""
    key = hashlib.sha1(repr((map_config(), MAP_RUNS)).encode()).hexdigest()[:10]
    cache = Path(tempfile.gettempdir()) / f"m4_csp_half_covariances_{key}.npz"
    if not cache.exists():
        np.savez(cache, **run_people(half_covariances, BIOMED_SUBJECTS, MAX_WORKERS))
    with np.load(cache) as stored:
        return {subject: stored[subject] for subject in BIOMED_SUBJECTS}


def flexion_shares(fit_covariances, test_covariances):
    """lambda = flexion variance / (flexion + extension variance) of the first and the last CSP filter.

    Inputs: (2, n_channels, n_channels) mean covariances, flexion then extension. Filters are fitted on
    fit_covariances; lambda is measured on test_covariances. Output: (2,), first filter then last; 0.5 = no difference.
    """
    # → fit_csp_filters: source_code/eeg/fbcsp/csp_spatial_filters.py
    weights = fit_csp_filters(*fit_covariances, 2).weights[[0, -1]]
    flexion, extension = (np.einsum("fc,cd,fd->f", weights, covariance, weights) for covariance in test_covariances)
    return flexion / (flexion + extension)


def scalp_patterns(covariances):
    """Pattern (Sigma_flex + Sigma_ext) @ w of the first and the last filter, each scaled to max |1|."""
    weights = fit_csp_filters(*covariances, 2).weights[[0, -1]]
    patterns = weights @ covariances.sum(axis=0)
    return patterns / np.abs(patterns).max(axis=1, keepdims=True)


def plot_maps(covariances):
    session_config = load_session_config()
    info = mne.create_info(list(session_config["eeg_channel_names"]), 500.0, "eeg")
    info.set_montage("standard_1005")
    fig = plt.figure(figsize=(11, 7.4), layout="constrained")
    subfigures = fig.subfigures(len(MAP_BANDS_HZ), 3, width_ratios=(1, 1, 0.2))   # last column: colour bar
    correlations = []
    for band, (low, high) in enumerate(MAP_BANDS_HZ):
        half_a, half_b = (scalp_patterns(covariances[half][band]) for half in (0, 1))
        for end, end_name in enumerate(("First filter (strong in flexion)", "Last filter (strong in extension)")):
            correlation = np.corrcoef(half_a[end], half_b[end])[0, 1]
            flipped = half_b[end] * (-1 if correlation < 0 else 1)    # the sign of a pattern is arbitrary
            correlations.append(abs(correlation))
            subfigure = subfigures[band, end]
            subfigure.suptitle(f"{low}-{high} Hz, {end_name}\ncorrelation of half A and half B: "
                               f"{abs(correlation):.2f}", fontsize=10)
            axes = subfigure.subplots(1, 2)
            for axis, pattern, half_name in zip(axes, (half_a[end], flipped), ("half A", "half B")):
                image, _ = mne.viz.plot_topomap(pattern, info, axes=axis, show=False, vlim=(-1, 1), cmap="RdBu_r",
                                                names=info.ch_names, sensors="k,", contours=0,
                                                extrapolate="local")
                for text in axis.texts:
                    text.set_fontsize(9)
                axis.set_title(half_name, fontsize=10)
    subfigures[0, 2].colorbar(image, cax=subfigures[0, 2].subplots(), label="Scalp pattern (each map scaled to max |1|)")
    fig.suptitle(f"Does CSP learn the same map twice? One real person ({MAP_PERSON}, fixed in advance), runs "
                 f"{MAP_RUNS}, two halves of the trials")
    save(fig, "4_csp_maps_two_halves.png",
         NOTE + "\nOnly 16 sites over the motor area are measured; colour between them is interpolated. "
         "The sign of a map is arbitrary; half B is flipped to match half A.")
    return correlations


def plot_new_trials(all_covariances):
    """Figure 5; returns {(band, filter): (fitted per person, new trials per person)}."""
    values = {}
    fig, axes = plt.subplots(len(MAP_BANDS_HZ), 2, figsize=(11, 8), sharex=True, sharey=True, layout="constrained")
    for band, (low, high) in enumerate(MAP_BANDS_HZ):
        shares = np.array([[flexion_shares(cov[0][band], cov[half][band]) for half in (0, 1)]
                           for cov in all_covariances.values()])        # (people, fitted/new, first/last)
        for end, end_name in enumerate(("first filter (strong in flexion)", "last filter (strong in extension)")):
            fitted, new = shares[:, 0, end], shares[:, 1, end]
            values[(f"{low}-{high}", end)] = (fitted, new)
            axis, rows = axes[band, end], np.arange(len(fitted))
            axis.hlines(rows, fitted, new, color=INK2, linewidth=1)
            axis.scatter(fitted, rows, facecolor="white", edgecolor=BLUE, linewidth=1.8, zorder=3,
                         label="fitted trials (half A)")
            axis.scatter(new, rows, color=ORANGE, zorder=3, label="new trials (half B)")
            axis.axvline(0.5, color=INK, linestyle="--", linewidth=1, label="0.5 = no difference")
            axis.set_title(f"{low}-{high} Hz, {end_name}\nmean: fitted {fitted.mean():.2f}, new {new.mean():.2f}")
            axis.set_yticks(rows, list(all_covariances))
            axis.grid(axis="x", color=GRID)
    axes[0, 0].invert_yaxis()
    for axis in axes[-1]:
        axis.set_xlabel("Flexion share of the filter's variance\nflexion / (flexion + extension)")
    axes[0, 0].legend(loc="upper left", fontsize=9, frameon=False)
    fig.suptitle(f"Does the CSP difference hold on new trials? {len(all_covariances)} real people (Biomed_SPC), runs "
                 f"{MAP_RUNS}, filters fitted on half A")
    save(fig, "5_csp_difference_on_new_trials.png")
    return values


# ── figure 6: ERD (simulated) and blink leftover ──────────────────────────────

def simulated_erd(seed):
    """ERD ratio at C3 of one simulated person against the calibration rests: (flexion, extension).

    Same calibration block and trials as simulated_person() of eeg_feature_checks.py; causal pre-filter, 1 s windows
    wholly inside a rest or a cue.
    """
    session_config = load_session_config()
    recording = simulate_session(session_config, load_simulator_config(), seed)
    labels = [marker.label for marker in recording.markers]
    first_marker, set_marker = labels.index("calibration_start") + 1, labels.index("set_start")
    calibration = recording.markers[first_marker:set_marker + 1]
    if any(marker.label != "rest" for marker in calibration[:-1:2]):
        raise ValueError(f"SIM-{seed}: calibration markers are not rest-cue pairs")
    eeg_uv = recording.eeg_uv[:, :round(recording.markers[set_marker].time_s * recording.eeg_sampling_rate_hz)]
    clean = prefilter_eeg_windows(eeg_uv, recording.eeg_sampling_rate_hz, session_config, "erd")
    power_uv2 = compute_erd_band_power(clean.windows_uv, session_config)
    ends_s = clean.window_end_times_s
    starts_s = ends_s - session_config["fatigue_window_length_s"]
    inside = {name: np.zeros(len(ends_s), dtype=bool) for name in ("rest", *CLASSES)}
    for marker, following in zip(calibration[:-1], calibration[1:]):
        inside[marker.label] |= (starts_s >= marker.time_s - 1e-9) & (ends_s <= following.time_s + 1e-9)
    return recording.participant_code, [float(compute_erd_ratio(power_uv2[inside[name]].mean(),
                                                                power_uv2[inside["rest"]])) for name in CLASSES]


def plot_erd_and_blink(erd):
    session_config = load_session_config()
    blink_rows = read_table("blink", "Site")
    sites = [row["Site"] for row in blink_rows]
    leftover = [100 * float(next(value for name, value in row.items() if "(verdict)" in name)) for row in blink_rows]
    limit = 100 * session_config["blink_leak_max_ratio"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), width_ratios=(1, 1.5), layout="constrained")
    positions = np.arange(len(erd))
    for offset, index, colour in ((-0.19, 0, BLUE), (0.19, 1, ORANGE)):
        change = [-100 * ratios[index] for ratios in erd.values()]      # the ERD ratio is positive for a DROP
        bars = axes[0].bar(positions + offset, change, width=0.36, color=colour, label=CLASSES[index])
        axes[0].bar_label(bars, fmt="%+.0f", fontsize=9, padding=2)
    axes[0].axhline(0, color=INK, linewidth=1)
    axes[0].margins(y=0.2)
    axes[0].set_xticks(positions, list(erd))
    axes[0].set_ylabel("Power change against rest (%)\nbelow 0 = power drop (ERD)")
    axes[0].set_title("SIMULATED people: C3 power, 8-30 Hz,\nduring calibration cues")
    axes[0].legend(frameon=False, ncols=2)

    axes[1].bar(sites, leftover, color=BLUE)
    axes[1].axhline(limit, color=INK, linestyle="--", linewidth=1)
    axes[1].text(len(sites) - 0.5, limit + 0.15, f"limit {limit:.0f} %", ha="right", va="bottom")
    for x, value in enumerate(leftover):
        axes[1].text(x, value + 0.15, f"{value:.1f}", ha="center", va="bottom", fontsize=9)
    axes[1].set_ylim(0, limit * 1.15)
    axes[1].tick_params(axis="x", rotation=90)
    axes[1].set_ylabel("Blink left over (% of the blink at the eye)")
    axes[1].set_title("REAL people (Biomed_SPC): blink leftover per electrode,\nmedian over people, causal pre-filter")
    save(fig, "6_erd_and_blink.png")


# ── figure 7: where the brain is active (ERD per electrode) ───────────────────

def movement_drop(subject):
    """(subject, (2, 16)): % the 12-16 Hz strength of every site drops below the fixation baseline, flexion and extension."""
    session_config = {**load_session_config(), "fbcsp_bands_freq_hz": [list(GRID_BAND_HZ)], "fbcsp_filter_order": FIGURE_ORDER}
    rate_hz = session_config["eeg_sampling_rate_hz"]
    length = window_sample_count(session_config["eeg_window_length_s"], rate_hz)
    strengths = {"fixation": [], "flexion": [], "extension": []}
    # → load_runs: source_code/evaluation/fbcsp_parameter_sweep.py
    for eeg_uv, raw_rate_hz, referenced_uv, trials in load_runs(subject, session_config):
        ends = prefilter_eeg_windows(eeg_uv, raw_rate_hz, session_config, "decoder").window_end_sample_indices
        band_uv = apply_filter_bank(referenced_uv, session_config)[0][0]
        for start_s, end_s, label in trials:      # the start is left out: filter delay and reaction time
            first = round((start_s + (0.5 if label == "fixation" else 1.0)) * rate_hz)
            kept = ends[(ends - length >= first) & (ends <= round(end_s * rate_hz))]
            if len(kept):
                strengths[label].append(np.mean([band_uv[:, end - length:end].var(axis=-1) for end in kept], axis=0))
    baseline, flexion, extension = (np.mean(strengths[label], axis=0) for label in ("fixation", *CLASSES))
    return subject, 100 * (1 - np.stack([flexion, extension]) / baseline)


def plot_activity_grid(drops):
    """Square grid, one cell per electrode: flexion, extension and their difference, average over people."""
    flexion, extension = drops.mean(axis=0)
    names, rows, columns = load_session_config()["eeg_channel_names"], ("FC", "C", "CP"), "531z246"
    colours = plt.get_cmap("RdYlBu_r").copy()
    colours.set_bad("#e6e6e6")
    fig, axes = plt.subplots(3, 1, figsize=(11, 14.5), layout="constrained")
    for axis, values, title in zip(axes, (flexion, extension, np.abs(flexion - extension)),
                                   ("Elbow flexion", "Elbow extension", "Difference between flexion and extension")):
        grid = np.full((len(rows), len(columns)), np.nan)
        for name, value in zip(names, values):
            grid[rows.index(name[:-1]), columns.index(name[-1])] = value
        image = axis.imshow(grid, cmap=colours, vmin=0, vmax=40)
        for (row, column_idx), value in np.ndenumerate(grid):
            empty = np.isnan(value)
            axis.text(column_idx, row, "no\nelectrode" if empty else f"{rows[row]}{columns[column_idx]}\n{value:.0f}%",
                      ha="center", va="center", fontsize=10 if empty else 15, fontweight="normal" if empty else "bold",
                      color="#777777" if empty else "white" if value > 33 or value < 5 else INK)
        axis.set_xticks([1, 3, 5], ["LEFT side of the head", "MIDDLE", "RIGHT side of the head"], fontsize=13)
        axis.set_yticks(range(3), ["Front\n(FC)", "Centre\n(C)", "Back\n(CP)"], fontsize=13)
        axis.tick_params(length=0)
        axis.grid(False)
        axis.spines[:].set_visible(False)
        axis.set_title(title, fontsize=17, fontweight="bold", loc="left")
    fig.colorbar(image, ax=axes, shrink=0.5).set_label("Brain activity (% the rhythm drops below baseline)\nblue = little, red = strong", fontsize=13)
    fig.suptitle(f"Brain activity during movement: real EEG of {len(drops)} people, {GRID_BAND_HZ[0]}\u2013{GRID_BAND_HZ[1]} Hz", fontsize=18)
    save_figure(fig, FIGURES_FOLDER / "7_brain_activity_grid.png", "")
    return flexion, extension


def main():
    """Draw all figures and print the numbers of figures 4, 5 and 6."""
    FIGURES_FOLDER.mkdir(parents=True, exist_ok=True)
    plot_accuracy()
    plot_selected_bands()
    plot_delay()
    covariances = all_half_covariances()
    print("figure 4 correlations (band then first/last):", np.round(plot_maps(covariances[MAP_PERSON]), 2))
    for (band, end), (fitted, new) in plot_new_trials(covariances).items():
        print(f"figure 5 {band} Hz {('first', 'last')[end]}: fitted {np.round(fitted, 2)} mean {fitted.mean():.3f}; "
              f"new {np.round(new, 2)} mean {new.mean():.3f}")
    erd = run_people(simulated_erd, SIMULATED_PERSON_SEEDS, BIOMED_MAX_WORKERS)
    print("figure 6 ERD ratio (flexion, extension):", {name: np.round(ratios, 3).tolist() for name, ratios in erd.items()})
    plot_erd_and_blink(erd)
    drops = run_people(movement_drop, list(BIOMED_SUBJECTS), BIOMED_MAX_WORKERS)
    print("figure 7 drop (flexion, extension):", np.round(plot_activity_grid(np.stack(list(drops.values()))), 0).tolist())


if __name__ == "__main__":
    main()
