"""M2 Evaluate: pre-filter checks on public and simulated data (Flows 7.3 and 7.5; REQ-M2-09, REQ-M2-10).

Writes source_code/evaluation/results/02_prefilter/<source>/: PNG figures, summary.md, config_used.yaml.
Development check: proves the code, not the method.

Run from the repository root:  .venv/Scripts/python.exe -m source_code.evaluation.prefilter_checks [public] [simulator] [blink]
No name runs all three; the parts are independent, so they can run at the same time.
"""

import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, correlate, find_peaks, hilbert, sosfiltfilt, welch

from source_code.common.bandpass_filter import bandpass_filter_zero_phase
from source_code.common.config_loader import DEFAULT_SESSION_CONFIG_PATH, load_session_config
from source_code.common.sliding_windows import cut_sliding_windows
from source_code.datasets.biomed_spc_loader import (
    BICEPS_GRID_COLUMN_NAMES, BIOMED_SPC_EEG_SAMPLING_RATE_HZ, BIOMED_SPC_EMG_SAMPLING_RATE_HZ, CLASS_MARKER_LABELS,
    CUE_DURATION_S, DEFAULT_BIOMED_SPC_ROOT, _read_columns, load_biomed_spc_run,
)
from source_code.datasets.kueper_loader import load_kueper_subject
from source_code.datasets.simulator.simulate_session import simulate_session
from source_code.datasets.simulator.simulator_config import load_simulator_config
from source_code.eeg.prefilter.artefact_flags import flag_eeg_artefact_windows
from source_code.eeg.prefilter.eeg_prefilter import (
    EEG_WINDOW_KEYS, filter_eeg_chunk, filter_eeg_recording, prefilter_eeg_windows,
)
from source_code.emg.prefilter.emg_prefilter import (
    EMG_WINDOW_KEYS, filter_emg_chunk, filter_emg_recording, prefilter_emg_windows,
)

RESULTS_FOLDER = Path(__file__).resolve().parent / "results" / "02_prefilter"
NOTE = "Development check, public data: proves the code, not the method."
SIMULATED_NOTE = "Development check, SIMULATED data: proves the code, not the method."
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"  # same palette as the M1 figures

# Measuring choices for the heartbeat figure only, not pipeline settings.
SPIKE_MIN_DEPTH = 1000.0        # file units below the median
SPIKE_MIN_SEPARATION_S = 0.35
SPIKE_HALF_WIDTH_S = 0.05
ZOOM_WINDOW_S = (-1.0, 4.0)     # around the first flexion cue

# Measuring choices for the C3 transition figures only, not pipeline settings.
BIOMED_SUBJECTS = [f"S{subject_number:02d}" for subject_number in range(1, 10)]
BIOMED_RUNS_WITHOUT_SMR = (1, 3, 5, 8, 10, 12, 14, 15)
TRANSITION_WINDOW_S = (-4.0, 3.0)      # rest / pause, then 2 s fixation, then the 3 s cue
BASELINE_WINDOW_S = (-1.5, -0.25)      # inside the fixation
MOVEMENT_WINDOW_S = (0.5, 2.5)         # inside the cue
RHYTHM_BANDS_HZ = {"mu 8-12 Hz": (8, 12), "beta 16-24 Hz": (16, 24)}
POWER_SMOOTHING_S = 0.5

# Measuring choices for the simulator check (REQ-M2-09), not pipeline settings.
MAINS_AMPLITUDE_UV = 20.0
EXTRA_SIMULATED_PEOPLE_SEEDS = (1, 2, 3, 4)   # each seed is a different simulated person (A27, A28)
PHASE_EDGE_MARGIN_S = 0.25             # a window counts as flexion when its middle is this far inside the phase

# Measuring choices for the blink check (REQ-M2-10); the agreed ones are the blink_* keys in session.yaml.
BLINK_WIDTH_RANGE_S = (0.05, 0.5)      # at half height
LEAK_WINDOW_S = (-0.2, 0.3)            # around the blink peak
MIN_BLINKS_PER_SUBJECT = 20
BLINK_CLASS_NAMES = ("rest", "fixation", "flexion", "extension")
CUE_BINS_S = np.arange(-2.0, 5.01, 0.25)

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
})


def filter_label(signal_name, session_config):
    """Name every cleaning step of the "EEG" or "EMG" chain, with the numbers from the config, for figure labels."""
    band_low_hz, band_high_hz = session_config[f"{signal_name.lower()}_bandpass_freq_hz"]
    label = f"{session_config['notch_freq_hz']} Hz notch + {band_low_hz}-{band_high_hz} Hz band-pass"
    return label + " + average reference" if signal_name == "EEG" else label


def save_figure(fig, file_path, note=NOTE):
    """Add the development-check note, save fig as file_path and close it."""
    fig.text(0.01, 0.0, note, fontsize=7, color=INK2, va="top")
    fig.savefig(file_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_whole_run(recording, session_config, emg_unit, title, file_path, note=NOTE):
    """Raw (left) vs pre-filtered (right) over the whole run for the ERD site and every EMG channel.

    Output: list of (channel, unit, raw mean, raw SD, filtered mean, filtered SD).
    """
    # Step 1: filter with the real pipeline chains.
    erd_name = session_config["erd_channel_name"]
    erd_row = recording.eeg_channel_names.index(erd_name)
    _, eeg_filtered_uv = filter_eeg_recording(recording.eeg_uv, recording.eeg_sampling_rate_hz, session_config, filter_mode="zero_phase")
    emg_filtered = filter_emg_recording(recording.emg_uv, recording.emg_sampling_rate_hz, session_config)
    channel_rows = [(erd_name, "EEG", "µV", recording.eeg_uv[erd_row], recording.eeg_sampling_rate_hz,
                     eeg_filtered_uv[erd_row], session_config["eeg_sampling_rate_hz"], INK)]
    for name, raw, filtered, color in zip(recording.emg_channel_names, recording.emg_uv, emg_filtered, (BLUE, ORANGE)):
        rate_hz = recording.emg_sampling_rate_hz
        channel_rows.append((name, "EMG", emg_unit, raw, rate_hz, filtered, rate_hz, color))

    # Step 2: one row per channel; each panel has its own scale because the offsets differ by thousands.
    fig, axes = plt.subplots(len(channel_rows), 2, figsize=(12, 2.5 * len(channel_rows)), sharex=True)
    numbers = []
    for (raw_ax, filtered_ax), channel_row in zip(axes, channel_rows):
        name, signal_name, unit, raw, raw_rate_hz, filtered, filtered_rate_hz, color = channel_row
        for ax, values, rate_hz, state in ((raw_ax, raw, raw_rate_hz, "raw, no filter"),
                                           (filtered_ax, filtered, filtered_rate_hz,
                                            f"after {filter_label(signal_name, session_config)}")):
            ax.plot(np.arange(values.size) / rate_hz, values, color=color, linewidth=0.5)
            ax.set_title(f"{name} ({signal_name}), {state}\nmean {values.mean():,.1f}, SD {values.std():,.1f} {unit}", loc="left")
            ax.set_ylabel(unit)
        numbers.append((name, unit, raw.mean(), raw.std(), filtered.mean(), filtered.std()))
    for ax in axes[-1]:
        ax.set_xlabel("time (s)")
    fig.suptitle(title)
    fig.tight_layout()
    save_figure(fig, file_path, note)
    return numbers


def spike_share(emg_values, spike_samples, half_width_samples):
    """Return (share of signal energy, share of time) that falls within half_width_samples of a spike."""
    near_spike = np.zeros(emg_values.size, dtype=bool)
    for spike_sample in spike_samples:
        near_spike[max(0, spike_sample - half_width_samples):spike_sample + half_width_samples] = True
    return (emg_values[near_spike] ** 2).sum() / (emg_values ** 2).sum(), near_spike.mean()


def plot_heartbeat(recording, session_config, subject, run_index, file_path):
    """Biceps around the first flexion cue: raw, after the EMG filters, and half grid minus half grid.

    The third panel is a proposal, not part of the pipeline. Output: list of summary lines.
    """
    # Step 1: spikes = deep negative peaks in the raw grid mean.
    rate_hz = recording.emg_sampling_rate_hz
    raw = recording.emg_uv[0]
    spike_samples, _ = find_peaks(np.median(raw) - raw, height=SPIKE_MIN_DEPTH,
                                  distance=round(SPIKE_MIN_SEPARATION_S * rate_hz))
    median_interval_s = np.median(np.diff(spike_samples)) / rate_hz

    # Step 2: EMG filters on the grid mean, and on the difference of the two grid halves.
    filtered = filter_emg_recording(recording.emg_uv, rate_hz, session_config)[0]
    grid_columns, _, _ = _read_columns(
        DEFAULT_BIOMED_SPC_ROOT / subject / f"{subject}_EMG_{run_index:02d}.csv", BICEPS_GRID_COLUMN_NAMES, False
    )
    grid = grid_columns["signal"].T[:, -raw.size:]   # the loader crops the lead-in from the start
    half_count = len(grid) // 2
    half_difference = (grid[:half_count].mean(axis=0) - grid[half_count:].mean(axis=0))[None, :]
    difference_filtered = filter_emg_recording(half_difference, rate_hz, session_config)[0]

    # Step 3: share of energy near the spikes; equal to the share of time when the spikes are gone.
    half_width_samples = round(SPIKE_HALF_WIDTH_S * rate_hz)
    energy_share, time_share = spike_share(filtered, spike_samples, half_width_samples)
    difference_share, _ = spike_share(difference_filtered, spike_samples, half_width_samples)

    # Step 4: three stacked panels, spikes marked.
    cue_s = next(marker.time_s for marker in recording.markers if marker.label == "flexion")
    first_sample, last_sample = (round((cue_s + offset_s) * rate_hz) for offset_s in ZOOM_WINDOW_S)
    time_from_cue_s = np.arange(first_sample, last_sample) / rate_hz - cue_s
    shown_spikes = spike_samples[(spike_samples >= first_sample) & (spike_samples < last_sample)]
    emg_label = filter_label("EMG", session_config)
    panels = (
        (raw, "1. Raw biceps EMG (mean of 32 electrodes)"),
        (filtered, f"2. After {emg_label}: spikes are {time_share:.0%} of the time but {energy_share:.0%} of the energy"),
        (difference_filtered, f"3. Proposal: half the grid minus the other half, then {emg_label}: "
                              f"spike times hold {difference_share:.0%} of the energy"),
    )
    fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
    for ax, (values, panel_title) in zip(axes, panels):
        ax.plot(time_from_cue_s, values[first_sample:last_sample], color=BLUE, linewidth=0.7)
        ax.plot(shown_spikes / rate_hz - cue_s, values[shown_spikes], "v", color=ORANGE, markersize=8,
                markeredgecolor="white", label="spike")
        ax.axvline(0.0, color=INK, linestyle="--", linewidth=1.0)
        ax.set_title(panel_title, loc="left")
        ax.set_ylabel("file units")
    axes[0].legend(loc="upper right", frameon=False)
    axes[-1].set_xlabel("time from the flexion cue (s); dashed line = cue")
    fig.suptitle(f"Biceps EMG, Biomed_SPC {subject} run {run_index:02d}: heartbeat-like spikes every {median_interval_s:.2f} s (median)")
    fig.tight_layout()
    save_figure(fig, file_path)
    return [f"Heartbeat-like spikes: {spike_samples.size}, median interval {median_interval_s:.2f} s.",
            f"After {emg_label} they are {time_share:.0%} of the time but {energy_share:.0%} of the energy.",
            f"With half grid minus half grid (proposal, not in the pipeline): {difference_share:.0%} of the energy."]


def heartbeat_table_by_subject(session_config, run_index=1):
    """Grid mean vs half grid minus half grid for all 9 subjects: markdown table lines.

    Beat share = energy within SPIKE_HALF_WIDTH_S of a beat during fixation; contrast = flexion RMS / fixation RMS.
    """
    rate_hz = BIOMED_SPC_EMG_SAMPLING_RATE_HZ
    lines = ["", "| Subject | Beat interval (s) | Time near beats | Energy near beats: mean | Energy near beats: difference "
             "| Flexion / fixation RMS: mean | Flexion / fixation RMS: difference |", "|---|---|---|---|---|---|---|"]
    for subject in BIOMED_SUBJECTS:
        # Step 1: read the grid, find beats on its raw mean (either polarity, half of the usual peak height).
        columns, _, _ = _read_columns(DEFAULT_BIOMED_SPC_ROOT / subject / f"{subject}_EMG_{run_index:02d}.csv",
                                      BICEPS_GRID_COLUMN_NAMES, False)
        grid, class_values = columns["signal"].T, columns["class"]
        raw_mean = grid.mean(axis=0) - np.median(grid.mean(axis=0))
        fixation = class_values == 0
        upright = raw_mean if np.percentile(raw_mean, 99.9) > -np.percentile(raw_mean, 0.1) else -raw_mean
        beat_samples, _ = find_peaks(upright, height=0.5 * np.percentile(upright[fixation], 99.8),
                                     distance=round(SPIKE_MIN_SEPARATION_S * rate_hz))
        near_beat = np.zeros(raw_mean.size, dtype=bool)
        for beat_sample in beat_samples:
            half_width_samples = round(SPIKE_HALF_WIDTH_S * rate_hz)
            near_beat[max(0, beat_sample - half_width_samples):beat_sample + half_width_samples] = True

        # Step 2: compare the two ways of making one biceps channel.
        half_count = len(grid) // 2
        candidates = np.stack([grid.mean(axis=0), grid[:half_count].mean(axis=0) - grid[half_count:].mean(axis=0)])
        energy = filter_emg_recording(candidates, rate_hz, session_config) ** 2
        beat_share = energy[:, fixation & near_beat].sum(axis=1) / energy[:, fixation].sum(axis=1)
        contrast = np.sqrt(energy[:, class_values == 1].mean(axis=1) / energy[:, fixation].mean(axis=1))
        lines.append(f"| {subject} | {np.median(np.diff(beat_samples)) / rate_hz:.2f} | {near_beat[fixation].mean():.0%} "
                     f"| {beat_share[0]:.0%} | {beat_share[1]:.0%} | {contrast[0]:.1f} | {contrast[1]:.1f} |")
    return lines + [""]


def plot_c3_transition(recording, session_config, title, file_path):
    """C3 going into the first flexion and first extension: raw, the slow part removed, and the part kept."""
    # Step 1: raw C3, its content below the band-pass (display only) and the real pipeline output.
    erd_row = recording.eeg_channel_names.index(session_config["erd_channel_name"])
    raw_rate_hz, filtered_rate_hz = recording.eeg_sampling_rate_hz, session_config["eeg_sampling_rate_hz"]
    raw_uv = recording.eeg_uv[erd_row]
    low_edge_hz = session_config["eeg_bandpass_freq_hz"][0]
    slow_uv = sosfiltfilt(butter(session_config["filter_order"], low_edge_hz, "lowpass", fs=raw_rate_hz, output="sos"),
                          raw_uv)
    filtered_uv = filter_eeg_recording(recording.eeg_uv, raw_rate_hz, session_config, filter_mode="zero_phase")[1][erd_row]
    panels = ((raw_uv, raw_rate_hz, "1. Raw C3 EEG (only the constant offset subtracted)"),
              (slow_uv, raw_rate_hz, f"2. Removed: the slow part below {low_edge_hz} Hz"),
              (filtered_uv, filtered_rate_hz, f"3. Kept: C3 after {filter_label('EEG', session_config)}"))

    # Step 2: one column per movement; shading shows what the participant was told to do.
    fig, axes = plt.subplots(3, 2, figsize=(13, 7), sharex=True, sharey="row")
    for column, (movement, color) in enumerate((("flexion", BLUE), ("extension", ORANGE))):
        cue_s = next(marker.time_s for marker in recording.markers if marker.label == movement)
        for row, (values, rate_hz, panel_title) in enumerate(panels):
            ax = axes[row, column]
            first_sample, last_sample = (round((cue_s + offset_s) * rate_hz) for offset_s in TRANSITION_WINDOW_S)
            shown = values[first_sample:last_sample]
            ax.plot(np.arange(shown.size) / rate_hz + TRANSITION_WINDOW_S[0], shown - (np.median(shown) if row < 2 else 0),
                    color=INK, linewidth=0.7)
            ax.axvspan(0.0, TRANSITION_WINDOW_S[1], color=color, alpha=0.12, linewidth=0)
            ax.axvline(-2.0, color=INK2, linestyle=":", linewidth=1.0)
            ax.axvline(0.0, color=INK, linestyle="--", linewidth=1.0)
            ax.set_title(panel_title, loc="left")
            ax.set_ylabel("µV")
        before_text = "rest" if column == 0 else "pause between trials"
        for x_position, text in ((-3.0, before_text), (-1.0, "fixation"), (1.5, movement)):
            axes[0, column].text(x_position, 0.93, text, transform=axes[0, column].get_xaxis_transform(), ha="center",
                                 color=INK, bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 1.5})
        axes[2, column].set_xlabel("time from the cue (s)")
    fig.suptitle(title)
    fig.tight_layout()
    save_figure(fig, file_path)


def plot_c3_power_change(session_config, file_path):
    """C3 mu and beta power around the cue, all 9 subjects, raw vs after the EEG filters (does ERD survive?).

    Output: markdown lines with the median power change over subjects.
    """
    # Step 1: trial-averaged power curves per subject, movement, band and signal state.
    erd_row = session_config["eeg_channel_names"].index(session_config["erd_channel_name"])
    curves = {}
    for subject in BIOMED_SUBJECTS:
        epochs = {}
        for run_index in BIOMED_RUNS_WITHOUT_SMR:
            columns, _, _ = _read_columns(DEFAULT_BIOMED_SPC_ROOT / subject / f"{subject}_EEG_{run_index:02d}.csv",
                                          session_config["eeg_channel_names"], False)
            eeg_uv, class_values = columns["signal"].T, columns["class"]
            filtered_uv = filter_eeg_recording(eeg_uv, BIOMED_SPC_EEG_SAMPLING_RATE_HZ, session_config, filter_mode="zero_phase")[1]
            cue_rows = np.flatnonzero(np.diff(class_values)) + 1
            for state, c3_uv, rate_hz in (("raw", eeg_uv[erd_row], BIOMED_SPC_EEG_SAMPLING_RATE_HZ),
                                          ("filtered", filtered_uv[erd_row], session_config["eeg_sampling_rate_hz"])):
                for band_name, band_hz in RHYTHM_BANDS_HZ.items():
                    sos = butter(session_config["filter_order"], band_hz, "bandpass", fs=rate_hz, output="sos")
                    power = np.abs(hilbert(sosfiltfilt(sos, c3_uv - c3_uv.mean()))) ** 2
                    for cue_row in cue_rows[np.isin(class_values[cue_rows], (1, 2))]:
                        cue_sample = round(cue_row / BIOMED_SPC_EEG_SAMPLING_RATE_HZ * rate_hz)
                        first_sample = cue_sample + round(-2.0 * rate_hz)
                        epoch = power[first_sample:cue_sample + round(3.0 * rate_hz)]
                        if first_sample >= 0 and epoch.size == round(5.0 * rate_hz):
                            step = round(rate_hz / BIOMED_SPC_EEG_SAMPLING_RATE_HZ)
                            key = (CLASS_MARKER_LABELS[class_values[cue_row]], band_name, state)
                            epochs.setdefault(key, []).append(epoch[::step])
        for key, epoch_list in epochs.items():
            curves.setdefault(key, []).append(np.mean(epoch_list, axis=0))

    # Step 2: percent change from the fixation, per subject; then the median over subjects.
    time_s = np.arange(round(5.0 * BIOMED_SPC_EEG_SAMPLING_RATE_HZ)) / BIOMED_SPC_EEG_SAMPLING_RATE_HZ - 2.0
    in_baseline = (time_s >= BASELINE_WINDOW_S[0]) & (time_s < BASELINE_WINDOW_S[1])
    in_movement = (time_s >= MOVEMENT_WINDOW_S[0]) & (time_s < MOVEMENT_WINDOW_S[1])
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, sharey=True)
    eeg_label = filter_label("EEG", session_config)
    lines = ["", f"| Movement | Rhythm | C3 power change, raw | after {eeg_label} | Subjects with a drop after the filter |",
             "|---|---|---|---|---|"]
    for row, band_name in enumerate(RHYTHM_BANDS_HZ):
        for column, movement in enumerate(("flexion", "extension")):
            ax, medians, drop_counts = axes[row, column], {}, {}
            for state, color in (("raw", INK2), ("filtered", BLUE)):
                power = np.array(curves[(movement, band_name, state)])
                baseline = power[:, in_baseline].mean(axis=1, keepdims=True)
                change = 100 * (power / baseline - 1)
                per_subject = change[:, in_movement].mean(axis=1)
                medians[state], drop_counts[state] = np.median(per_subject), (per_subject < 0).sum()
                smooth = uniform_filter1d(np.median(change, axis=0), round(POWER_SMOOTHING_S * BIOMED_SPC_EEG_SAMPLING_RATE_HZ))
                ax.plot(time_s, smooth, color=color, linewidth=2.0,
                        label=f"after {eeg_label}" if state == "filtered" else "raw, no filter")
            ax.axhline(0.0, color=INK2, linewidth=0.8)
            ax.axvline(0.0, color=INK, linestyle="--", linewidth=1.0)
            ax.axvspan(*MOVEMENT_WINDOW_S, color=GRID, alpha=0.5, linewidth=0)
            ax.set_title(f"{movement}, {band_name}: raw {medians['raw']:+.0f} %, after filter "
                         f"{medians['filtered']:+.0f} %", loc="left")
            ax.set_ylabel("C3 power change (%)")
            lines.append(f"| {movement} | {band_name} | {medians['raw']:+.0f} % | {medians['filtered']:+.0f} % "
                         f"| {drop_counts['filtered']} of {len(BIOMED_SUBJECTS)} |")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(1.0, 0.0), ncols=2, frameon=False)
    for ax in axes[1]:
        ax.set_xlabel("time from the cue (s); shaded = measured window")
    fig.suptitle("EEG power at C3 from fixation into movement: median of 9 Biomed_SPC subjects")
    fig.tight_layout()
    save_figure(fig, file_path)
    return lines + [""]


def write_summary(folder, title, recording, session_config, numbers, figure_names, extra_lines=(), table_lines=(),
                  note=NOTE):
    """Write summary.md (offsets before / after, dropped EEG windows, figures) and copy the config used."""
    flags = prefilter_eeg_windows(recording.eeg_uv, recording.eeg_sampling_rate_hz, session_config,
                                  filter_mode="zero_phase").artefact_flags
    lines = [f"# Before and after filtering: {title}", "", f"{note} Made by [prefilter_checks.py](../../../prefilter_checks.py).", "",
             f"Filters used: EEG = {filter_label('EEG', session_config)}; EMG = {filter_label('EMG', session_config)}.", "",
             "| Channel | Unit | Raw mean | Raw SD | Filtered mean | Filtered SD |", "|---|---|---|---|---|---|"]
    lines += [f"| {name} | {unit} | {raw_mean:,.1f} | {raw_sd:,.1f} | {mean:,.2f} | {sd:,.1f} |"
              for name, unit, raw_mean, raw_sd, mean, sd in numbers]
    lines += ["", f"- EEG windows dropped by the artefact flags: {flags.window_is_flagged.sum()} of "
                  f"{flags.window_is_flagged.size}."]
    lines += [f"- {line}" for line in extra_lines]
    lines += list(table_lines)
    lines += ["", "Figures: " + ", ".join(f"[{name}]({name})" for name in figure_names) + "; "
              "settings: [config_used.yaml](config_used.yaml)."]
    (folder / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    shutil.copyfile(DEFAULT_SESSION_CONFIG_PATH, folder / "config_used.yaml")


def band_power(values, rate_hz, band_hz):
    """Mean Welch power density of a 1-D signal inside band_hz (2 s segments), in unit²/Hz."""
    frequencies_hz, density = welch(values, rate_hz, nperseg=round(2 * rate_hz))
    return density[(frequencies_hz >= band_hz[0]) & (frequencies_hz <= band_hz[1])].mean()


def mains_leftover_db(mains_freq_hz, session_config):
    """How much of a pure mains sine is left after each chain, in dB (REQ-M2-09; A38).

    Output: dict "EEG offline" / "EEG live" / "EMG offline" / "EMG live" -> dB, floored at -100.
    """
    # Step 1: 30 s of a 20 µV sine; on one EEG channel only, because CAR would cancel a shared one.
    leftover_db = {}
    for signal_name, channel_count, rate_hz, offline, live in (
        ("EEG", len(session_config["eeg_channel_names"]), session_config["eeg_sampling_rate_hz"],
         lambda *args: filter_eeg_recording(*args, filter_mode="zero_phase")[1], filter_eeg_chunk),
        ("EMG", 1, session_config["emg_sampling_rate_hz"], filter_emg_recording, filter_emg_chunk),
    ):
        signal_uv = np.zeros((channel_count, round(30 * rate_hz)))
        signal_uv[0] = MAINS_AMPLITUDE_UV * np.sin(2 * np.pi * mains_freq_hz * np.arange(signal_uv.shape[1]) / rate_hz)

        # Step 2: compare RMS in the middle 10 s, away from the filter start-up.
        middle = slice(round(10 * rate_hz), round(20 * rate_hz))
        for path_name, filtered_uv in (("offline", offline(signal_uv, rate_hz, session_config)),
                                       ("live", live(signal_uv, rate_hz, session_config)[0])):
            ratio = filtered_uv[0, middle].std() / signal_uv[0, middle].std()
            leftover_db[f"{signal_name} {path_name}"] = 20 * np.log10(max(ratio, 1e-5))
    return leftover_db


def median_frequency_by_level(recording, session_config):
    """Biceps median frequency (Hz) of the 1 s flexion windows before and after the filter, per true fatigue level.

    Output: list of (level name, window count, MDF before, MDF after). Report only (A27).
    """
    # Step 1: the same 1 s windows from the raw and the filtered biceps.
    rate_hz = recording.emg_sampling_rate_hz
    after = prefilter_emg_windows(recording.emg_uv, rate_hz, session_config, "fatigue")
    before_uv = cut_sliding_windows(recording.emg_uv, rate_hz, session_config["fatigue_window_length_s"],
                                    session_config["fatigue_step_s"]).windows_uv[:, 0]

    # Flexion windows come from the markers: no µV limit fits every person, and there are bursts at rest too.
    middle_times_s = after.window_end_times_s - session_config["fatigue_window_length_s"] / 2
    phases = [marker for marker in recording.markers if marker.label in ("rest", "flexion", "extension")]
    phase_ends_s = [marker.time_s for marker in phases[1:]] + [np.inf]
    is_flexion = np.zeros(middle_times_s.size, dtype=bool)
    for phase, end_s in zip(phases, phase_ends_s):
        if phase.label == "flexion":
            is_flexion |= (middle_times_s >= phase.time_s + PHASE_EDGE_MARGIN_S) & (middle_times_s <= end_s - PHASE_EDGE_MARGIN_S)

    # Step 2: median frequency = the frequency that splits the power in half.
    def median_frequency_hz(windows_uv):
        frequencies_hz, density = welch(windows_uv, rate_hz, nperseg=session_config["welch_segment_length_samples"])
        cumulative = np.cumsum(density, axis=1)
        return frequencies_hz[(cumulative >= cumulative[:, -1:] / 2).argmax(axis=1)]

    # Step 3: group by the known fatigue in the middle of each window.
    fatigue = np.interp(middle_times_s, recording.fatigue_time_s, recording.fatigue_true)
    levels = np.digitize(fatigue, [session_config["level_cutoff_low"], session_config["level_cutoff_high"]])
    rows = []
    for level_index, level_name in enumerate(("low", "moderate", "high")):
        chosen = is_flexion & (levels == level_index)
        if chosen.any():
            rows.append((level_name, chosen.sum(), median_frequency_hz(before_uv[chosen]).mean(),
                         median_frequency_hz(after.windows_uv[chosen, 0]).mean()))
    return rows


def simulator_numbers(recording, session_config):
    """All REQ-M2-09 numbers of one simulated recording, as a dict (keys used by run_simulator_check)."""
    # Step 1: offline chains; windows for both EEG and both EMG purposes.
    eeg_rate_hz, emg_rate_hz = recording.eeg_sampling_rate_hz, recording.emg_sampling_rate_hz
    bandpassed_uv, referenced_uv = filter_eeg_recording(recording.eeg_uv, eeg_rate_hz, session_config, filter_mode="zero_phase")
    emg_filtered_uv = filter_emg_recording(recording.emg_uv, emg_rate_hz, session_config)
    flagged, window_count, expected_window_count, pair_differences_s = {}, {}, {}, []
    for eeg_purpose, emg_purpose in (("decoder", "decoder"), ("erd", "fatigue")):
        eeg_flags = prefilter_eeg_windows(recording.eeg_uv, eeg_rate_hz, session_config, eeg_purpose,
                                          filter_mode="zero_phase").artefact_flags
        flagged[eeg_purpose] = int(eeg_flags.window_is_flagged.sum())
        end_samples = {}
        for signal_name, first_channel_uv, rate_hz, (length_key, step_key) in (
            (f"EEG {eeg_purpose}", referenced_uv[:1], eeg_rate_hz, EEG_WINDOW_KEYS[eeg_purpose]),
            (f"EMG {emg_purpose}", emg_filtered_uv[:1], emg_rate_hz, EMG_WINDOW_KEYS[emg_purpose]),
        ):
            length_s, step_s = session_config[length_key], session_config[step_key]
            windows = cut_sliding_windows(first_channel_uv, rate_hz, length_s, step_s)
            window_count[signal_name] = len(windows.windows_uv)
            duration_s = first_channel_uv.shape[1] / rate_hz
            expected_window_count[signal_name] = int(duration_s / step_s + 1e-9) - round(length_s / step_s) + 1
            end_samples[signal_name] = dict(zip(windows.window_end_times_s, windows.window_end_sample_indices / rate_hz))
        eeg_ends, emg_ends = end_samples.values()
        pair_differences_s += [abs(eeg_ends[end_s] - emg_ends[end_s]) for end_s in eeg_ends.keys() & emg_ends.keys()]

    # Step 2: what each band keeps or loses, in dB.
    erd_row = recording.eeg_channel_names.index(session_config["erd_channel_name"])

    def change_db(before, after, rate_hz, band_hz):
        return 10 * np.log10(band_power(after, rate_hz, band_hz) / band_power(before, rate_hz, band_hz))

    c3_pair = recording.eeg_uv[erd_row], bandpassed_uv[erd_row], eeg_rate_hz
    biceps_pair = recording.emg_uv[0], emg_filtered_uv[0], emg_rate_hz

    # Step 3: delay of the live (causal) chain against the offline one, over the first minute.
    delay_ms = {}
    for signal_name, raw_uv, offline_uv, live_chain, row, rate_hz in (
        ("EEG", recording.eeg_uv, referenced_uv, filter_eeg_chunk, erd_row, eeg_rate_hz),
        ("EMG", recording.emg_uv, emg_filtered_uv, filter_emg_chunk, 0, emg_rate_hz),
    ):
        sample_count = min(raw_uv.shape[1], round(60 * rate_hz))
        live_uv = live_chain(raw_uv[:, :sample_count], rate_hz, session_config)[0][row]
        # Envelopes, not waves: a steady 10 Hz wave lines up with itself and would hide the delay.
        live_envelope, offline_envelope = (np.abs(hilbert(values)) for values in (live_uv, offline_uv[row, :sample_count]))
        overlap = correlate(live_envelope - live_envelope.mean(), offline_envelope - offline_envelope.mean(), method="fft")
        delay_ms[signal_name] = 1000 * (overlap.argmax() - (sample_count - 1)) / rate_hz

    def mean_site_correlation(eeg_uv):
        return np.corrcoef(eeg_uv)[np.triu_indices(len(eeg_uv), 1)].mean()

    return {
        "site_correlation": (mean_site_correlation(bandpassed_uv), mean_site_correlation(referenced_uv)),
        "flagged": flagged, "window_count": window_count, "expected_window_count": expected_window_count,
        "max_pair_difference_ms": 1000 * max(pair_differences_s),
        "max_channel_mean_uv": np.abs(referenced_uv.mean(axis=0)).max(),
        "eeg_sd_uv": referenced_uv.std(axis=1), "largest_eeg_uv": np.abs(referenced_uv).max(),
        "eeg_mu_change_db": change_db(*c3_pair, (8, 12)), "eeg_slow_change_db": change_db(*c3_pair, (0.5, 2)),
        "eeg_fast_change_db": change_db(*c3_pair, (45, 100)),
        "emg_100hz_change_db": change_db(*biceps_pair, (90, 110)), "delay_ms": delay_ms,
    }


def plot_simulator_spectrum(recording, session_config, file_path):
    """Power spectrum of C3, biceps and triceps before and after the filter, with a known mains sine added."""
    # Step 1: the simulator has no mains line, so add one; phase differs per EEG channel so CAR cannot hide it.
    erd_row = recording.eeg_channel_names.index(session_config["erd_channel_name"])

    def add_mains(signal_uv, rate_hz):
        phases = np.linspace(0, 2 * np.pi, len(signal_uv), endpoint=False)[:, None]
        time_s = np.arange(signal_uv.shape[1]) / rate_hz
        return signal_uv + MAINS_AMPLITUDE_UV * np.sin(2 * np.pi * session_config["notch_freq_hz"] * time_s + phases)

    eeg_uv = add_mains(recording.eeg_uv, recording.eeg_sampling_rate_hz)
    emg_uv = add_mains(recording.emg_uv, recording.emg_sampling_rate_hz)
    eeg_after_uv = filter_eeg_recording(eeg_uv, recording.eeg_sampling_rate_hz, session_config, filter_mode="zero_phase")[1]
    emg_after_uv = filter_emg_recording(emg_uv, recording.emg_sampling_rate_hz, session_config)
    panels = [("C3", eeg_uv[erd_row], eeg_after_uv[erd_row], recording.eeg_sampling_rate_hz,
               session_config["eeg_bandpass_freq_hz"])]
    panels += [(name, before_uv, after_uv, recording.emg_sampling_rate_hz, session_config["emg_bandpass_freq_hz"])
               for name, before_uv, after_uv in zip(recording.emg_channel_names, emg_uv, emg_after_uv)]

    # Step 2: one panel per channel; the shaded band is what the filter should keep.
    fig, axes = plt.subplots(1, len(panels), figsize=(13, 4))
    for ax, (name, before_uv, after_uv, rate_hz, band_hz) in zip(axes, panels):
        for values, color, label in ((before_uv, INK2, "before"), (after_uv, BLUE, "after filtering")):
            frequencies_hz, density = welch(values, rate_hz, nperseg=round(2 * rate_hz))
            ax.semilogy(frequencies_hz[1:], density[1:], color=color, linewidth=1.2, label=label)
        ax.axvspan(*band_hz, color=GRID, alpha=0.5, linewidth=0)
        ax.set_xlim(0, min(rate_hz / 2, 1.5 * band_hz[1]))
        ax.set_ylim(bottom=1e-6)
        ax.set_title(f"{name} ({'EEG' if name == session_config['erd_channel_name'] else 'EMG'}): after {filter_label('EEG' if name == session_config['erd_channel_name'] else 'EMG', session_config)}", loc="left", fontsize=8)
        ax.set_xlabel("frequency (Hz); shaded = band kept")
    axes[0].set_ylabel("power density (µV²/Hz)")
    axes[1].legend(frameon=False, loc="upper right")
    fig.suptitle(f"Simulator with a {MAINS_AMPLITUDE_UV:.0f} µV, {session_config['notch_freq_hz']} Hz mains line added")
    fig.tight_layout()
    save_figure(fig, file_path, SIMULATED_NOTE)


def run_simulator_check(session_config):
    """REQ-M2-09: one full simulated session through both chains; figures and summary.md."""
    # Step 1: simulate, measure, draw.
    folder = RESULTS_FOLDER / "simulator"
    folder.mkdir(parents=True, exist_ok=True)
    recording = simulate_session(session_config, load_simulator_config())
    numbers = simulator_numbers(recording, session_config)
    people = [(recording, numbers)]
    for seed in EXTRA_SIMULATED_PEOPLE_SEEDS:
        other_recording = simulate_session(session_config, load_simulator_config(), seed)
        people.append((other_recording, simulator_numbers(other_recording, session_config)))
    channel_numbers = plot_whole_run(recording, session_config, "µV", "Simulated session: before and after filtering",
                                     folder / "before_after_whole_run.png", SIMULATED_NOTE)
    plot_simulator_spectrum(recording, session_config, folder / "spectrum_before_after.png")

    # Step 2: numbers as summary lines.
    exact_db, drifted_db = (mains_leftover_db(freq_hz, session_config) for freq_hz in (50.0, 49.9))
    sd_uv = numbers["eeg_sd_uv"]
    lines = [
        "50 Hz left (limit -30 dB): " + ", ".join(f"{name} {value:.0f} dB" for name, value in exact_db.items())
        + " (-100 = nothing measurable).",
        "If the mains drifts to 49.9 Hz: " + ", ".join(f"{name} {value:.1f} dB" for name, value in drifted_db.items()) + ".",
        f"Kept: C3 8-12 Hz {numbers['eeg_mu_change_db']:+.2f} dB, biceps 90-110 Hz {numbers['emg_100hz_change_db']:+.2f} dB "
        "(limit ±1 dB).",
        f"Removed at C3: below 2 Hz {numbers['eeg_slow_change_db']:.0f} dB, above 45 Hz {numbers['eeg_fast_change_db']:.0f} dB.",
        f"Live chain is later than offline by {numbers['delay_ms']['EEG']:.0f} ms (EEG) and "
        f"{numbers['delay_ms']['EMG']:.0f} ms (EMG).",
        f"Re-reference: largest mean over channels {numbers['max_channel_mean_uv']:.1e} µV (should be 0).",
        f"EEG SD per site after the filter: {sd_uv.min():.1f} to {sd_uv.max():.1f} µV (must be 1-100 µV, A34); "
        f"largest value {numbers['largest_eeg_uv']:.0f} µV (artefact limit {session_config['eeg_artefact_amplitude_uv']} µV).",
        f"Mean correlation between the 16 sites: {numbers['site_correlation'][0]:.2f} before the average reference, "
        f"{numbers['site_correlation'][1]:.2f} after.",
        f"Windows flagged: decoder {numbers['flagged']['decoder']}, ERD {numbers['flagged']['erd']}.",
        "Window counts (measured / formula): " + ", ".join(
            f"{name} {count} / {numbers['expected_window_count'][name]}" for name, count in numbers["window_count"].items()) + ".",
        f"Largest EEG-EMG window end difference: {numbers['max_pair_difference_ms']:.1f} ms (limit 1 ms).",
    ]
    table = ["", "| Simulated person | Largest EEG (µV) | Decoder windows flagged | EEG SD per site (µV) | C3 8-12 Hz kept (dB) "
             "| Biceps 90-110 Hz kept (dB) | Biceps median frequency, low fatigue: before / after (Hz) | high fatigue: before / after (Hz) |",
             "|---|---|---|---|---|---|---|---|"]
    for person, result in people:
        frequencies = {level: f"{before_hz:.1f} / {after_hz:.1f}" for level, _, before_hz, after_hz
                       in median_frequency_by_level(person, session_config)}
        table.append(f"| {person.participant_code} | {result['largest_eeg_uv']:.0f} | {result['flagged']['decoder']} of "
                     f"{result['window_count']['EEG decoder']} | {result['eeg_sd_uv'].min():.1f}-{result['eeg_sd_uv'].max():.1f} "
                     f"| {result['eeg_mu_change_db']:+.2f} | {result['emg_100hz_change_db']:+.2f} "
                     f"| {frequencies.get('low', '-')} | {frequencies.get('high', '-')} |")
    write_summary(folder, "simulated session (REQ-M2-09)", recording, session_config, channel_numbers,
                  ["before_after_whole_run.png", "spectrum_before_after.png"], lines, table, SIMULATED_NOTE)


def detect_blinks(eye_uv, sampling_rate_hz, session_config):
    """Find blinks in one vertical eye signal (blinks point up).

    Output: (eye signal in the blink band in µV, blink peak sample indices). Assumptions: A40.
    """
    # ASSUMPTION A40 → Documentation/ASSUMPTIONS.md#a40
    # Step 1: keep the blink band.
    eye_filtered_uv = bandpass_filter_zero_phase(
        np.asarray(eye_uv)[None, :], sampling_rate_hz, session_config["blink_eog_band_freq_hz"], session_config["filter_order"]
    )[0]

    # Step 2: peaks far above the usual level (robust SD = 1.4826 × MAD), as wide as a blink.
    centre_uv = np.median(eye_filtered_uv)
    robust_sd_uv = 1.4826 * np.median(np.abs(eye_filtered_uv - centre_uv))
    blink_samples, _ = find_peaks(
        eye_filtered_uv, height=centre_uv + session_config["blink_peak_mad_multiplier"] * robust_sd_uv,
        distance=round(session_config["blink_min_separation_s"] * sampling_rate_hz),
        width=tuple(width_s * sampling_rate_hz for width_s in BLINK_WIDTH_RANGE_S),
    )
    return eye_filtered_uv, blink_samples


def cut_epochs(signal_uv, sampling_rate_hz, event_times_s, epoch_s):
    """Cut (n_channels, n_samples) around each event; events too close to an edge are skipped.

    Output: (n_events, n_channels, n_epoch_samples).
    """
    offsets = np.arange(round(epoch_s[0] * sampling_rate_hz), round(epoch_s[1] * sampling_rate_hz))
    centres = np.round(np.asarray(event_times_s) * sampling_rate_hz).astype(int)
    centres = centres[(centres + offsets[0] >= 0) & (centres + offsets[-1] < signal_uv.shape[1])]
    return signal_uv[:, centres[:, None] + offsets].transpose(1, 0, 2)


def blink_leak_ratio(eeg_epochs_uv, eye_epochs_uv, epoch_s, leak_window_s=LEAK_WINDOW_S):
    """Leftover blink per site: peak of the average EEG epoch over the peak of the average eye epoch.

    Inputs: eeg_epochs_uv (events, sites, samples); eye_epochs_uv (events, 1, samples); epoch_s (start, end).
    Output: ratio per site. The EEG peak is searched in leak_window_s around the blink.
    """
    average_uv = eeg_epochs_uv.mean(axis=0)
    time_s = epoch_s[0] + np.arange(average_uv.shape[1]) * (epoch_s[1] - epoch_s[0]) / average_uv.shape[1]
    in_window = (time_s >= leak_window_s[0]) & (time_s <= leak_window_s[1])
    return np.abs(average_uv[:, in_window]).max(axis=1) / np.abs(eye_epochs_uv.mean(axis=0)).max()


def measure_subject_blinks(subject, session_config, random_generator, filter_mode="zero_phase",
                           leak_window_s=LEAK_WINDOW_S):
    """All blink numbers of one Biomed_SPC subject over BIOMED_RUNS_WITHOUT_SMR, read straight from the CSV files.

    Output: dict with averages (µV), ratio and null ratio per site, blink counts, seconds per class, flag counts.
    """
    epoch_s, eeg_rate_hz = session_config["blink_epoch_s"], BIOMED_SPC_EEG_SAMPLING_RATE_HZ
    target_rate_hz = session_config["eeg_sampling_rate_hz"]
    epochs, site_sds_uv = {"eye": [], "raw": [], "after": [], "null": []}, []
    seconds, blinks = dict.fromkeys(BLINK_CLASS_NAMES, 0.0), dict.fromkeys(BLINK_CLASS_NAMES, 0)
    cue_offsets_s, cue_counts = {"flexion": [], "extension": []}, {"flexion": 0, "extension": 0}
    blink_windows = flagged_blink_windows = 0
    for run_index in BIOMED_RUNS_WITHOUT_SMR:
        # Step 1: 16 sites and the vertical eye pair (EOG1 above, EOG2 below: they mirror each other in all 9 subjects).
        columns, _, _ = _read_columns(DEFAULT_BIOMED_SPC_ROOT / subject / f"{subject}_EEG_{run_index:02d}.csv",
                                      [*session_config["eeg_channel_names"], "EOG1", "EOG2"], False)
        signal_uv, class_values = columns["signal"].T, columns["class"]
        eeg_uv = signal_uv[:16]
        eye_uv, blink_samples = detect_blinks(signal_uv[16] - signal_uv[17], eeg_rate_hz, session_config)
        blink_times_s = blink_samples / eeg_rate_hz

        # Step 2: epochs around blinks, and around as many random moments without a blink (null control).
        bandpassed_uv, referenced_uv = filter_eeg_recording(eeg_uv, eeg_rate_hz, session_config, filter_mode=filter_mode)
        candidates_s = random_generator.uniform(1.0, eye_uv.size / eeg_rate_hz - 1.0, 20 * blink_samples.size + 20)
        is_free = (np.abs(candidates_s[:, None] - blink_times_s[None, :]) > 2 * epoch_s[1]).all(axis=1)
        site_sds_uv.append(referenced_uv.std(axis=1))
        epochs["eye"].append(cut_epochs(eye_uv[None, :], eeg_rate_hz, blink_times_s, epoch_s))
        epochs["raw"].append(cut_epochs(eeg_uv, eeg_rate_hz, blink_times_s, epoch_s))
        epochs["after"].append(cut_epochs(referenced_uv, target_rate_hz, blink_times_s, epoch_s))
        epochs["null"].append(cut_epochs(referenced_uv, target_rate_hz, candidates_s[is_free][:blink_samples.size], epoch_s))

        # Step 3: does the 100 µV / flat rule catch the decoder windows that hold a blink?
        length_s, step_s = (session_config[key] for key in EEG_WINDOW_KEYS["decoder"])
        windows = [cut_sliding_windows(values, target_rate_hz, length_s, step_s) for values in (bandpassed_uv, referenced_uv)]
        is_flagged = flag_eeg_artefact_windows(windows[0].windows_uv, windows[1].windows_uv, session_config).window_is_flagged
        ends_s = windows[0].window_end_times_s[:, None]
        holds_blink = ((blink_times_s >= ends_s - length_s) & (blink_times_s < ends_s)).any(axis=1)
        blink_windows += holds_blink.sum()
        flagged_blink_windows += (holds_blink & is_flagged).sum()

        # Step 4: blinks per class: lead-in rest, fixation, and the 3 s cue (without the pause after it).
        starts = np.concatenate([[0], np.flatnonzero(np.diff(class_values)) + 1])
        for start, end in zip(starts, np.append(starts[1:], class_values.size)):
            class_name = CLASS_MARKER_LABELS.get(int(class_values[start]), "rest")
            if class_name == "rest" and start > 0:
                continue
            start_s, end_s = start / eeg_rate_hz, end / eeg_rate_hz
            if class_name in cue_counts:
                end_s = min(end_s, start_s + CUE_DURATION_S)
                cue_counts[class_name] += 1
                cue_offsets_s[class_name] += list(blink_times_s - start_s)
            seconds[class_name] += end_s - start_s
            blinks[class_name] += ((blink_times_s >= start_s) & (blink_times_s < end_s)).sum()

    # Step 5: averages and ratios over all runs of this subject.
    joined = {name: np.concatenate(parts) for name, parts in epochs.items()}
    raw_average_uv = joined["raw"].mean(axis=0)
    baseline_samples = round((-0.3 - epoch_s[0]) * eeg_rate_hz)
    return {
        "site_sd_uv": np.median(site_sds_uv, axis=0),
        "blink_count": len(joined["eye"]), "eye": joined["eye"].mean(axis=0)[0],
        "raw": raw_average_uv - raw_average_uv[:, :baseline_samples].mean(axis=1, keepdims=True),
        "after": joined["after"].mean(axis=0),
        "ratio": blink_leak_ratio(joined["after"], joined["eye"], epoch_s, leak_window_s),
        "null_ratio": blink_leak_ratio(joined["null"], joined["eye"], epoch_s, leak_window_s),
        "rate_per_min": {name: 60 * blinks[name] / seconds[name] for name in BLINK_CLASS_NAMES},
        "blink_windows": blink_windows, "flagged_blink_windows": flagged_blink_windows,
        "cue_rate_per_min": {name: 60 * np.histogram(offsets, CUE_BINS_S)[0] / (cue_counts[name] * np.diff(CUE_BINS_S))
                             for name, offsets in cue_offsets_s.items()},
    }


def plot_blink_figures(results, session_config, folder):
    """Three blink figures: average blink, leftover ratio per site, blink rate around the cue."""
    # Step 1: average blink at the eye, at the 16 sites before, and after the filter.
    names, epoch_s = session_config["eeg_channel_names"], session_config["blink_epoch_s"]
    ratios = np.array([result["ratio"] for result in results.values()])
    worst_site = int(np.median(ratios, axis=0).argmax())
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    averages = {key: np.mean([result[key] for result in results.values()], axis=0) for key in ("eye", "raw", "after")}
    limit_uv = 1.1 * np.abs(averages["raw"]).max()
    for ax, key, title in zip(axes, ("eye", "raw", "after"),
                              ("1. Eye signal (EOG1 - EOG2, 1-10 Hz)", "2. The 16 EEG sites, raw", f"3. The 16 sites after {filter_label('EEG', session_config)}")):
        curves = np.atleast_2d(averages[key])
        time_s = np.linspace(*epoch_s, curves.shape[1], endpoint=False)
        ax.plot(time_s, curves.T, color=INK if key == "eye" else INK2, linewidth=1.8 if key == "eye" else 0.8,
                alpha=1.0 if key == "eye" else 0.6)
        if key != "eye":
            ax.plot(time_s, curves[worst_site], color=ORANGE, linewidth=2.0, label=f"{names[worst_site]} (largest leftover)")
            ax.set_ylim(-limit_uv, limit_uv)
            ax.legend(frameon=False, loc="lower left")
        ax.set_title(title, loc="left", fontsize=8)
        ax.set_xlabel("time from the blink peak (s)")
    axes[0].set_ylabel("µV")
    fig.suptitle(f"Average blink in the eye signal and the EEG, mean of {len(results)} Biomed_SPC subjects")
    fig.tight_layout()
    save_figure(fig, folder / "blink_locked_average.png")

    # Step 2: leftover ratio per site: one dot per subject, median, chance level, pass mark.
    fig, ax = plt.subplots(figsize=(11, 4.5))
    positions = np.arange(len(names))
    ax.plot(np.tile(positions, len(ratios)), ratios.ravel(), "o", color=INK2, alpha=0.45, markersize=5, label="one subject")
    ax.plot(positions, np.median(ratios, axis=0), "o", color=BLUE, markersize=9, markeredgecolor="white", label="median")
    ax.plot(positions, np.median([result["null_ratio"] for result in results.values()], axis=0), "_", color=INK,
            markersize=14, label="median at random moments without a blink")
    ax.axhline(session_config["blink_leak_max_ratio"], color=ORANGE, linestyle="--", linewidth=1.5, label="pass mark")
    ax.set_xticks(positions, names)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("leftover blink / blink at the eye")
    fig.suptitle(f"Leftover blink per EEG site after {filter_label('EEG', session_config)}")
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncols=4)
    fig.tight_layout()
    save_figure(fig, folder / "leftover_per_site.png")

    # Step 3: blink rate around the cue.
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for movement, color in (("flexion", BLUE), ("extension", ORANGE)):
        ax.stairs(np.mean([result["cue_rate_per_min"][movement] for result in results.values()], axis=0), CUE_BINS_S,
                  color=color, linewidth=2.0, label=movement)
    ax.axvline(0.0, color=INK, linestyle="--", linewidth=1.0)
    for x_position, text in ((-1.0, "fixation"), (1.5, "movement cue"), (4.0, "pause")):
        ax.text(x_position, 0.96, text, transform=ax.get_xaxis_transform(), ha="center", va="top", color=INK2)
    ax.axvline(CUE_DURATION_S, color=INK2, linestyle=":", linewidth=1.0)
    ax.set_ylim(bottom=0)
    ax.margins(y=0.15)
    ax.set_xlabel("time from the cue (s)")
    ax.set_ylabel("blinks per minute")
    ax.set_title(f"When do people blink? Mean of {len(results)} subjects", loc="left")
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncols=2)
    fig.tight_layout()
    save_figure(fig, folder / "blinks_around_cue.png")


def run_blink_check(session_config):
    """REQ-M2-10: blink leftover at the 16 sites on Biomed_SPC; figures, summary.md, config_used.yaml."""
    # Step 1: measure every subject; too few blinks means no verdict for that subject.
    folder = RESULTS_FOLDER / "blink_leak"
    folder.mkdir(parents=True, exist_ok=True)
    random_generator = np.random.default_rng(0)
    all_results = {subject: measure_subject_blinks(subject, session_config, random_generator) for subject in BIOMED_SUBJECTS}
    results = {subject: result for subject, result in all_results.items() if result["blink_count"] >= MIN_BLINKS_PER_SUBJECT}
    plot_blink_figures(results, session_config, folder)

    # Step 2: verdict = median over subjects at every site against the pass mark (D7).
    names, pass_mark = session_config["eeg_channel_names"], session_config["blink_leak_max_ratio"]
    medians = np.median([result["ratio"] for result in results.values()], axis=0)
    null_medians = np.median([result["null_ratio"] for result in results.values()], axis=0)
    leftovers_uv = np.median([result["ratio"] * np.abs(result["eye"]).max() for result in results.values()], axis=0)
    site_sds_uv = np.median([result["site_sd_uv"] for result in results.values()], axis=0)
    failed = [name for name, ratio in zip(names, medians) if ratio > pass_mark]
    blink_windows = sum(result["blink_windows"] for result in results.values())
    flagged_windows = sum(result["flagged_blink_windows"] for result in results.values())
    lines = ["# Blink check: Biomed_SPC (REQ-M2-10)", "",
             f"{NOTE} Made by [prefilter_checks.py](../../../prefilter_checks.py); runs {BIOMED_RUNS_WITHOUT_SMR}.", "",
             f"Filters used: EEG = {filter_label('EEG', session_config)}.", "",
             f"**Verdict: {'FAIL at ' + ', '.join(failed) if failed else 'PASS'}** (pass mark: leftover ≤ {pass_mark:.2f} of the "
             "blink at the eye, median over subjects, at every site).", "",
             "| Site | Leftover ratio (median) | Leftover (µV) | Usual EEG, SD (µV) | Highest subject | Random moments |",
             "|---|---|---|---|---|---|"]
    for row, name in enumerate(names):
        highest = max(results, key=lambda subject: results[subject]["ratio"][row])
        lines.append(f"| {name} | {medians[row]:.3f} | {leftovers_uv[row]:.1f} | {site_sds_uv[row]:.1f} | {results[highest]['ratio'][row]:.3f} ({highest}) "
                     f"| {null_medians[row]:.3f} |")
    lines += ["", "| Subject | Blinks | Blink at the eye (µV) | Highest site ratio | Rest /min | Fixation /min | Flexion /min | Extension /min |",
              "|---|---|---|---|---|---|---|---|"]
    for subject, result in all_results.items():
        rates = " | ".join(f"{result['rate_per_min'][name]:.0f}" for name in BLINK_CLASS_NAMES)
        lines.append(f"| {subject}{'' if subject in results else ' (too few, not used)'} | {result['blink_count']} "
                     f"| {np.abs(result['eye']).max():.0f} | {result['ratio'].max():.3f} ({names[result['ratio'].argmax()]}) | {rates} |")
    larger = [name for name, leftover_uv, sd_uv in zip(names, leftovers_uv, site_sds_uv) if leftover_uv > sd_uv]
    lines += ["", f"- Sites where the average leftover blink is larger than the usual EEG (1 SD): {', '.join(larger) or 'none'}.",
              f"- Decoder windows with a blink that the artefact flags drop: {flagged_windows} of {blink_windows}.",
              "- Eye signal: EOG1 - EOG2. The README does not name the positions; the two mirror each other in all 9 subjects, "
              "as electrodes above and below one eye do.", "",
              "Figures: " + ", ".join(f"[{name}]({name})" for name in
                                      ("blink_locked_average.png", "leftover_per_site.png", "blinks_around_cue.png"))
              + "; settings: [config_used.yaml](config_used.yaml)."]
    (folder / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    shutil.copyfile(DEFAULT_SESSION_CONFIG_PATH, folder / "config_used.yaml")


def run_public_check(session_config):
    """Both public datasets' figures and summaries (same runs as the M1 report)."""
    # Step 1: Biomed_SPC S01 run 01.
    folder = RESULTS_FOLDER / "biomed_spc"
    folder.mkdir(parents=True, exist_ok=True)
    recording = load_biomed_spc_run("S01", session_config, 1)
    numbers = plot_whole_run(recording, session_config, "file units",
                             "Biomed_SPC S01 run 01: before and after filtering", folder / "before_after_whole_run.png")
    heartbeat_lines = plot_heartbeat(recording, session_config, "S01", 1, folder / "heartbeat_in_biceps.png")
    plot_c3_transition(recording, session_config, "EEG at C3 going into a movement, Biomed_SPC S01 run 01",
                       folder / "c3_transition_into_movement.png")
    power_lines = plot_c3_power_change(session_config, folder / "c3_power_change_9_subjects.png")
    write_summary(folder, "Biomed_SPC S01 run 01", recording, session_config, numbers,
                  ["before_after_whole_run.png", "heartbeat_in_biceps.png", "c3_transition_into_movement.png",
                   "c3_power_change_9_subjects.png"],
                  heartbeat_lines, heartbeat_table_by_subject(session_config) + power_lines)

    # Step 2: Kueper AA56D multi_set1.
    folder = RESULTS_FOLDER / "kueper"
    folder.mkdir(parents=True, exist_ok=True)
    recording = load_kueper_subject("AA56D", session_config, "multi_set1")
    numbers = plot_whole_run(recording, session_config, "µV",
                             "Kueper AA56D multi_set1: before and after filtering", folder / "before_after_whole_run.png")
    write_summary(folder, "Kueper AA56D multi_set1", recording, session_config, numbers, ["before_after_whole_run.png"])


def main(part_names):
    """Run the named checks (all when none is named)."""
    checks = {"public": run_public_check, "simulator": run_simulator_check, "blink": run_blink_check}
    session_config = load_session_config()
    for part_name in part_names or checks:
        checks[part_name](session_config)


if __name__ == "__main__":
    main(sys.argv[1:])
