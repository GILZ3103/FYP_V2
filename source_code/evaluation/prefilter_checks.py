"""M2 Evaluate: before / after pre-filter figures and numbers on the two public datasets (Flows 7.3 and 7.5).

Writes source_code/evaluation/results/02_prefilter/<source>/: PNG figures, summary.md, config_used.yaml.
Development check: proves the code, not the method.

Run from the repository root:  .venv/Scripts/python.exe -m source_code.evaluation.prefilter_checks
"""

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks

from source_code.common.config_loader import DEFAULT_SESSION_CONFIG_PATH, load_session_config
from source_code.datasets.biomed_spc_loader import (
    BICEPS_GRID_COLUMN_NAMES, DEFAULT_BIOMED_SPC_ROOT, _read_columns, load_biomed_spc_run,
)
from source_code.datasets.kueper_loader import load_kueper_subject
from source_code.eeg.prefilter.eeg_prefilter import filter_eeg_recording, prefilter_eeg_windows
from source_code.emg.prefilter.emg_prefilter import filter_emg_recording

RESULTS_FOLDER = Path(__file__).resolve().parent / "results" / "02_prefilter"
NOTE = "Development check, public data: proves the code, not the method."
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"  # same palette as the M1 figures

# Measuring choices for the heartbeat figure only, not pipeline settings.
SPIKE_MIN_DEPTH = 1000.0        # file units below the median
SPIKE_MIN_SEPARATION_S = 0.35
SPIKE_HALF_WIDTH_S = 0.05
ZOOM_WINDOW_S = (-1.0, 4.0)     # around the first flexion cue

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
})


def save_figure(fig, file_path):
    """Add the development-check note, save fig as file_path and close it."""
    fig.text(0.01, 0.0, NOTE, fontsize=7, color=INK2, va="top")
    fig.savefig(file_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_whole_run(recording, session_config, emg_unit, title, file_path):
    """Raw (left) vs pre-filtered (right) over the whole run for the ERD site and every EMG channel.

    Output: list of (channel, unit, raw mean, raw SD, filtered mean, filtered SD).
    """
    # Step 1: filter with the real M2 chains.
    erd_name = session_config["erd_channel_name"]
    erd_row = recording.eeg_channel_names.index(erd_name)
    _, eeg_filtered_uv = filter_eeg_recording(recording.eeg_uv, recording.eeg_sampling_rate_hz, session_config)
    emg_filtered = filter_emg_recording(recording.emg_uv, recording.emg_sampling_rate_hz, session_config)
    channel_rows = [(erd_name, "µV", recording.eeg_uv[erd_row], recording.eeg_sampling_rate_hz,
                     eeg_filtered_uv[erd_row], session_config["eeg_sampling_rate_hz"], INK)]
    for name, raw, filtered, color in zip(recording.emg_channel_names, recording.emg_uv, emg_filtered, (BLUE, ORANGE)):
        rate_hz = recording.emg_sampling_rate_hz
        channel_rows.append((name, emg_unit, raw, rate_hz, filtered, rate_hz, color))

    # Step 2: one row per channel; each panel has its own scale because the offsets differ by thousands.
    fig, axes = plt.subplots(len(channel_rows), 2, figsize=(12, 2.2 * len(channel_rows)), sharex=True)
    numbers = []
    for (raw_ax, filtered_ax), (name, unit, raw, raw_rate_hz, filtered, filtered_rate_hz, color) in zip(axes, channel_rows):
        for ax, values, rate_hz, state in ((raw_ax, raw, raw_rate_hz, "raw"),
                                           (filtered_ax, filtered, filtered_rate_hz, "after M2 filter")):
            ax.plot(np.arange(values.size) / rate_hz, values, color=color, linewidth=0.5)
            ax.set_title(f"{name}, {state}: mean {values.mean():,.1f}, SD {values.std():,.1f} {unit}", loc="left")
            ax.set_ylabel(unit)
        numbers.append((name, unit, raw.mean(), raw.std(), filtered.mean(), filtered.std()))
    for ax in axes[-1]:
        ax.set_xlabel("time (s)")
    fig.suptitle(title)
    fig.tight_layout()
    save_figure(fig, file_path)
    return numbers


def spike_share(emg_values, spike_samples, half_width_samples):
    """Return (share of signal energy, share of time) that falls within half_width_samples of a spike."""
    near_spike = np.zeros(emg_values.size, dtype=bool)
    for spike_sample in spike_samples:
        near_spike[max(0, spike_sample - half_width_samples):spike_sample + half_width_samples] = True
    return (emg_values[near_spike] ** 2).sum() / (emg_values ** 2).sum(), near_spike.mean()


def plot_heartbeat(recording, session_config, subject, run_index, file_path):
    """Biceps around the first flexion cue: raw, after the M2 filter, and half grid minus half grid.

    The third panel is a proposal, not part of the pipeline. Output: list of summary lines.
    """
    # Step 1: spikes = deep negative peaks in the raw grid mean.
    rate_hz = recording.emg_sampling_rate_hz
    raw = recording.emg_uv[0]
    spike_samples, _ = find_peaks(np.median(raw) - raw, height=SPIKE_MIN_DEPTH,
                                  distance=round(SPIKE_MIN_SEPARATION_S * rate_hz))
    median_interval_s = np.median(np.diff(spike_samples)) / rate_hz

    # Step 2: M2 filter on the grid mean, and on the difference of the two grid halves.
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
    panels = (
        (raw, "1. Raw biceps (mean of 32 electrodes)"),
        (filtered, f"2. After the M2 filter: spikes are {time_share:.0%} of the time but {energy_share:.0%} of the energy"),
        (difference_filtered, "3. Proposal: half the grid minus the other half, then the M2 filter: "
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
    fig.suptitle(f"Biomed_SPC {subject} run {run_index:02d}: spikes every {median_interval_s:.2f} s (median)")
    fig.tight_layout()
    save_figure(fig, file_path)
    return [f"Heartbeat-like spikes: {spike_samples.size}, median interval {median_interval_s:.2f} s.",
            f"After the M2 filter they are {time_share:.0%} of the time but {energy_share:.0%} of the energy.",
            f"With half grid minus half grid (proposal, not in the pipeline): {difference_share:.0%} of the energy."]


def write_summary(folder, title, recording, session_config, numbers, figure_names, extra_lines=()):
    """Write summary.md (offsets before / after, dropped EEG windows, figures) and copy the config used."""
    flags = prefilter_eeg_windows(recording.eeg_uv, recording.eeg_sampling_rate_hz, session_config).artefact_flags
    lines = [f"# M2 pre-filter: {title}", "", f"{NOTE} Made by [prefilter_checks.py](../../../prefilter_checks.py).", "",
             "| Channel | Unit | Raw mean | Raw SD | Filtered mean | Filtered SD |", "|---|---|---|---|---|---|"]
    lines += [f"| {name} | {unit} | {raw_mean:,.1f} | {raw_sd:,.1f} | {mean:,.2f} | {sd:,.1f} |"
              for name, unit, raw_mean, raw_sd, mean, sd in numbers]
    lines += ["", f"- EEG windows dropped by the artefact flags: {flags.window_is_flagged.sum()} of "
                  f"{flags.window_is_flagged.size}."]
    lines += [f"- {line}" for line in extra_lines]
    lines += ["", "Figures: " + ", ".join(f"[{name}]({name})" for name in figure_names) + "; "
              "settings: [config_used.yaml](config_used.yaml)."]
    (folder / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    shutil.copyfile(DEFAULT_SESSION_CONFIG_PATH, folder / "config_used.yaml")


def main():
    """Make both datasets' figures and summaries (same runs as the M1 report)."""
    session_config = load_session_config()

    # Step 1: Biomed_SPC S01 run 01.
    folder = RESULTS_FOLDER / "biomed_spc"
    folder.mkdir(parents=True, exist_ok=True)
    recording = load_biomed_spc_run("S01", session_config, 1)
    numbers = plot_whole_run(recording, session_config, "file units",
                             "Biomed_SPC S01 run 01: before and after the M2 filter", folder / "before_after_whole_run.png")
    heartbeat_lines = plot_heartbeat(recording, session_config, "S01", 1, folder / "heartbeat_in_biceps.png")
    write_summary(folder, "Biomed_SPC S01 run 01", recording, session_config, numbers,
                  ["before_after_whole_run.png", "heartbeat_in_biceps.png"], heartbeat_lines)

    # Step 2: Kueper AA56D multi_set1.
    folder = RESULTS_FOLDER / "kueper"
    folder.mkdir(parents=True, exist_ok=True)
    recording = load_kueper_subject("AA56D", session_config, "multi_set1")
    numbers = plot_whole_run(recording, session_config, "µV",
                             "Kueper AA56D multi_set1: before and after the M2 filter", folder / "before_after_whole_run.png")
    write_summary(folder, "Kueper AA56D multi_set1", recording, session_config, numbers, ["before_after_whole_run.png"])


if __name__ == "__main__":
    main()
