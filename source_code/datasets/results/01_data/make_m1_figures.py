"""M1 Evaluate phase: development-check figures and numbers for the data layer (REQ-M1-01 to -09).

Writes, for each data source, <this folder>/<source>/: PNG figures, summary.md (target, measured value,
verdict per acceptance criterion) and config_used.yaml.
    simulator   one simulated session (default seed), plus an LSL replay of a 120 s slice
    kueper      subject AA56D, run multi_set1
    biomed_spc  subject S01, run 01, plus an LSL replay of a 60 s slice (250 / 2000 Hz streams)
Signals are raw (no filtering: that is M2). Everything is labelled "development check": it proves the code,
not the method. Display windows (epoch, reference, movement) are plotting choices, not pipeline settings.

Run from the repository root:  .venv/Scripts/python.exe source_code/datasets/results/01_data/make_m1_figures.py
Takes about 5 minutes (the two LSL replays run at real speed).
"""

import sys
import tempfile
import threading
import uuid
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPOSITORY_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mne  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy import signal, stats  # noqa: E402
from scipy.interpolate import griddata  # noqa: E402
from scipy.ndimage import uniform_filter1d  # noqa: E402

from source_code.acquisition.file_replay import receive_replayed_session, replay_session_recording  # noqa: E402
from source_code.common.config_loader import DEFAULT_SESSION_CONFIG_PATH, load_session_config  # noqa: E402
from source_code.datasets.biomed_spc_loader import DEFAULT_BIOMED_SPC_ROOT, load_biomed_spc_run  # noqa: E402
from source_code.datasets.kueper_loader import DEFAULT_KUEPER_ROOT, _find_run_files, load_kueper_subject  # noqa: E402
from source_code.datasets.session_recording import (  # noqa: E402
    Marker, SessionRecording, load_session_recording, save_session_recording,
)
from source_code.datasets.simulator.fatigue_curve import (  # noqa: E402
    borg_rating_from_fatigue, simulate_fatigue_curve,
)
from source_code.datasets.simulator.simulate_session import build_protocol_timeline, simulate_session  # noqa: E402
from source_code.datasets.simulator.simulator_config import (  # noqa: E402
    DEFAULT_SIMULATOR_CONFIG_PATH, load_simulator_config,
)

RESULTS_FOLDER = Path(__file__).resolve().parent
KUEPER_SUBJECT, KUEPER_RUN = "AA56D", "multi_set1"
BIOMED_SUBJECT, BIOMED_RUN = "S01", 1
SIMULATOR_REPLAY_SLICE_S = (85.0, 205.0)      # end of baseline rest + ~20 calibration trials
BIOMED_REPLAY_LENGTH_S = 60.0                 # starts 5 s before the first flexion cue

# Display choices for ERD plots (seconds around a cue), not pipeline settings.
EPOCH_WINDOW_S = (-2.0, 4.0)
REFERENCE_WINDOW_S = (-1.5, -0.25)
MOVEMENT_WINDOW_S = (0.5, 2.5)
TF_PADDING_S = 1.0
TF_FREQS_HZ = np.arange(4.0, 41.0, 1.0)
MU_BAND_HZ = (8.0, 12.0)
BETA_BAND_HZ = (13.0, 30.0)
MU_BETA_BAND_HZ = (8.0, 30.0)
NEIGHBOUR_SITES = (("C3", "C1"), ("C1", "Cz"), ("Cz", "C2"), ("C2", "C4"), ("FC3", "C3"), ("C3", "CP3"), ("C5", "C3"))
POWER_SMOOTHING_S = 0.25

# Palette (dataviz reference instance, light mode): categorical slots 1-3, inks, status, ramps.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
GOOD, CRITICAL = "#0aac23", "#dc3c3d"
COLOR_BY_LABEL = {"flexion": BLUE, "extension": ORANGE, "rest": AQUA, "biceps": BLUE, "triceps": ORANGE}
DIVERGING = LinearSegmentedColormap.from_list("erd", ["#0e3d7e", BLUE, "#efefef", "#ec4647", "#9b1c1d"])
SEQUENTIAL = LinearSegmentedColormap.from_list("power", ["#f4f8fe", "#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"])

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.2, "figure.dpi": 130,
})


# ── shared helpers ─────────────────────────────────────────────────────────────────────────────────────
def save_figure(fig, folder, file_name, note):
    """Save fig as folder/file_name with the development-check note at the bottom; return the file name."""
    fig.text(0.01, 0.002, note, fontsize=7, color=INK2, ha="left", va="bottom")
    fig.savefig(folder / file_name, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return file_name


def marker_times(recording, label, start_s=0.0, end_s=np.inf):
    """Times (s) of the markers called label in [start_s, end_s)."""
    return np.array([m.time_s for m in recording.markers if m.label == label and start_s <= m.time_s < end_s])


def band_power(signal_uv, sampling_rate_hz, band_hz, filter_order):
    """Instantaneous band power (µV²): zero-phase Butterworth band-pass, Hilbert envelope squared, smoothed."""
    sos = signal.butter(filter_order, band_hz, btype="bandpass", fs=sampling_rate_hz, output="sos")
    power = np.abs(signal.hilbert(signal.sosfiltfilt(sos, signal_uv, axis=-1), axis=-1)) ** 2
    return uniform_filter1d(power, max(1, round(POWER_SMOOTHING_S * sampling_rate_hz)), axis=-1)


def cut_epochs(signal_uv, sampling_rate_hz, cue_times_s, window_s):
    """(epochs x channels x samples, time axis) around each cue; cues too close to an edge are skipped."""
    first_offset, last_offset = round(window_s[0] * sampling_rate_hz), round(window_s[1] * sampling_rate_hz)
    cue_samples = [round(t * sampling_rate_hz) for t in cue_times_s]
    kept = [s for s in cue_samples if s + first_offset >= 0 and s + last_offset <= signal_uv.shape[-1]]
    epochs = np.stack([signal_uv[..., s + first_offset:s + last_offset] for s in kept])
    return epochs, np.arange(first_offset, last_offset) / sampling_rate_hz


def erd_percent(power_epochs, time_axis_s, reference_window_s=REFERENCE_WINDOW_S):
    """Trial-averaged power change (%) from the mean of the reference window; negative = ERD."""
    mean_power = power_epochs.mean(axis=0)
    reference_mask = (time_axis_s >= reference_window_s[0]) & (time_axis_s < reference_window_s[1])
    reference_power = mean_power[..., reference_mask].mean(axis=-1, keepdims=True)
    return 100.0 * (mean_power - reference_power) / reference_power


def window_mean(curve, time_axis_s, window_s):
    """Mean of curve over window_s on time_axis_s (last axis)."""
    mask = (time_axis_s >= window_s[0]) & (time_axis_s < window_s[1])
    return curve[..., mask].mean(axis=-1)


def time_frequency_erd(eeg_uv, sampling_rate_hz, cue_times_s):
    """Morlet power (channels x freqs x time) around the cues as % change from the reference window."""
    padded_window_s = (EPOCH_WINDOW_S[0] - TF_PADDING_S, EPOCH_WINDOW_S[1] + TF_PADDING_S)
    epochs, time_axis_s = cut_epochs(eeg_uv, sampling_rate_hz, cue_times_s, padded_window_s)
    power = mne.time_frequency.tfr_array_morlet(epochs, sampling_rate_hz, TF_FREQS_HZ, n_cycles=TF_FREQS_HZ / 2.0,
                                                output="avg_power", verbose="error")
    keep = (time_axis_s >= EPOCH_WINDOW_S[0]) & (time_axis_s < EPOCH_WINDOW_S[1])
    power, time_axis_s = power[..., keep], time_axis_s[keep]
    return erd_percent(power[np.newaxis], time_axis_s), time_axis_s


def emg_spectrum_and_mdf(segment_uv, sampling_rate_hz, session_config):
    """Welch spectrum of one EMG segment and its median frequency inside the EMG band (config)."""
    nperseg = min(session_config["welch_segment_length_samples"], segment_uv.size)
    freqs_hz, psd = signal.welch(segment_uv - segment_uv.mean(), sampling_rate_hz, nperseg=nperseg)
    low_hz, high_hz = session_config["emg_bandpass_freq_hz"]
    band = (freqs_hz >= low_hz) & (freqs_hz <= high_hz)
    cumulative = np.cumsum(psd[band])
    return freqs_hz, psd, float(freqs_hz[band][np.searchsorted(cumulative, cumulative[-1] / 2.0)])


def eeg_info(channel_names, sampling_rate_hz):
    """MNE info with the standard 10-05 positions, for scalp maps."""
    info = mne.create_info(list(channel_names), sampling_rate_hz, "eeg")
    info.set_montage("colin27_1005", match_case=False)
    return info


def head_positions_2d(channel_names, sampling_rate_hz):
    """2-D scalp positions (unit box centred on 0) from MNE's EEG layout."""
    layout = mne.channels.make_eeg_layout(eeg_info(channel_names, sampling_rate_hz))
    centres = layout.pos[:, :2] + layout.pos[:, 2:] / 2.0
    return (centres - 0.5) * 2.0


def slice_recording(recording, start_s, end_s):
    """SessionRecording holding [start_s, end_s) of recording; markers shifted to the slice start."""
    eeg_rate, emg_rate = recording.eeg_sampling_rate_hz, recording.emg_sampling_rate_hz
    return SessionRecording(
        eeg_uv=recording.eeg_uv[:, round(start_s * eeg_rate):round(end_s * eeg_rate)], eeg_sampling_rate_hz=eeg_rate,
        eeg_channel_names=recording.eeg_channel_names,
        emg_uv=recording.emg_uv[:, round(start_s * emg_rate):round(end_s * emg_rate)], emg_sampling_rate_hz=emg_rate,
        emg_channel_names=recording.emg_channel_names,
        markers=[Marker(m.time_s - start_s, m.label) for m in recording.markers if start_s <= m.time_s < end_s],
        source=recording.source, participant_code=recording.participant_code,
        missing_eeg_channel_names=recording.missing_eeg_channel_names,
    )


def replay_and_measure(recording, session_config):
    """Replay recording through LSL (real speed) and receive it; return the offsets and equality checks."""
    prefix = "fyp_eval_" + uuid.uuid4().hex[:8]
    replay_thread = threading.Thread(target=replay_session_recording, args=(recording, session_config, prefix),
                                     kwargs={"consumer_wait_timeout_s": 10.0}, daemon=True)
    replay_thread.start()
    received = receive_replayed_session(prefix, session_config, recording.duration_s, resolve_timeout_s=10.0)
    replay_thread.join(timeout=recording.duration_s + 30.0)
    stored_times = np.array([m.time_s for m in recording.markers])
    received_times = np.array([m.time_s for m in received.markers])
    labels_equal = [m.label for m in received.markers] == [m.label for m in recording.markers]
    offsets = {}
    if labels_equal:
        for name, rate in (("EEG", recording.eeg_sampling_rate_hz), ("EMG", recording.emg_sampling_rate_hz)):
            offsets[name] = np.round(received_times * rate).astype(int) - np.round(stored_times * rate).astype(int)
    return {
        "received": received, "labels_equal": labels_equal, "offsets": offsets,
        "marker_count": len(recording.markers),
        "eeg_equal": np.array_equal(received.eeg_uv, recording.eeg_uv),
        "emg_equal": np.array_equal(received.emg_uv, recording.emg_uv),
    }


def verdict(passed):
    """'met' / 'NOT met'."""
    return "met" if passed else "NOT met"


def write_summary(folder, title, intro_lines, criteria_rows, figure_rows, passed_on_lines):
    """Write folder/summary.md: what came in, what was done, criteria table, figures, what is passed on."""
    lines = [f"# {title}", "", "**Development check** (proves the code, not the method). Generated by "
             "[make_m1_figures.py](../make_m1_figures.py); config values in [config_used.yaml](config_used.yaml).", ""]
    lines += intro_lines + ["", "## Acceptance criteria", "", "| Requirement | Criterion | Measured | Verdict |",
                            "|---|---|---|---|"]
    lines += [f"| {req} | {criterion} | {measured} | {result} |" for req, criterion, measured, result in criteria_rows]
    lines += ["", "## Figures", "", "| Figure | What it shows |", "|---|---|"]
    lines += [f"| [{name}]({name}) | {caption} |" for name, caption in figure_rows]
    lines += ["", "## Passed on", ""] + passed_on_lines + [""]
    (folder / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def write_config_used(folder, config_paths):
    """Copy the config files used into folder/config_used.yaml, plus the display windows of this script."""
    parts = []
    for config_path in config_paths:
        parts += [f"# ── {config_path.relative_to(REPOSITORY_ROOT).as_posix()} ──", config_path.read_text(encoding="utf-8")]
    parts += ["# ── make_m1_figures.py display choices (plots only, not pipeline settings) ──",
              f"epoch_window_s: {list(EPOCH_WINDOW_S)}", f"reference_window_s: {list(REFERENCE_WINDOW_S)}",
              f"movement_window_s: {list(MOVEMENT_WINDOW_S)}", f"mu_band_hz: {list(MU_BAND_HZ)}",
              f"beta_band_hz: {list(BETA_BAND_HZ)}", f"power_smoothing_s: {POWER_SMOOTHING_S}", ""]
    (folder / "config_used.yaml").write_text("\n".join(parts), encoding="utf-8")


# ── figures used by more than one source ───────────────────────────────────────────────────────────────
def plot_trial_snapshot(recording, session_config, cue_times_s, eeg_rows, title, note, folder, file_name):
    """S2 / D2: one flexion and one extension trial: EEG rows and EMG, cue lines, sliding windows, peaks."""
    emg_names = recording.emg_channel_names
    row_count = len(eeg_rows) + len(emg_names) + 1
    fig, axes = plt.subplots(row_count, 2, figsize=(12, 1.25 * row_count + 1), sharex="col",
                             gridspec_kw={"height_ratios": [1] * (row_count - 1) + [0.7]})
    for column, (movement, cue_s) in enumerate(cue_times_s.items()):
        start_s, end_s = cue_s - 1.0, cue_s + 4.0
        eeg_idx = slice(round(start_s * recording.eeg_sampling_rate_hz), round(end_s * recording.eeg_sampling_rate_hz))
        emg_idx = slice(round(start_s * recording.emg_sampling_rate_hz), round(end_s * recording.emg_sampling_rate_hz))
        eeg_t = np.arange(eeg_idx.start, eeg_idx.stop) / recording.eeg_sampling_rate_hz - cue_s
        emg_t = np.arange(emg_idx.start, emg_idx.stop) / recording.emg_sampling_rate_hz - cue_s
        # EEG rows; C3 gets the deepest-ERD dot.
        for row, channel_name in enumerate(eeg_rows):
            ax = axes[row, column]
            trace = recording.eeg_uv[recording.eeg_channel_names.index(channel_name), eeg_idx]
            trace = trace - trace.mean()   # display only: raw files can carry a large DC offset
            ax.plot(eeg_t, trace, color=INK, linewidth=0.7)
            ax.set_ylabel(f"{channel_name}\nµV (mean off)")
            if channel_name == session_config["erd_channel_name"]:
                mu_power = band_power(recording.eeg_uv[recording.eeg_channel_names.index(channel_name)],
                                      recording.eeg_sampling_rate_hz, MU_BAND_HZ, session_config["filter_order"])[eeg_idx]
                reference = mu_power[(eeg_t >= -1.0) & (eeg_t < 0)].mean()
                drop_percent = 100.0 * (mu_power - reference) / reference
                after_cue = eeg_t >= 0
                deepest = np.flatnonzero(after_cue)[np.argmin(drop_percent[after_cue])]
                ax.plot(eeg_t[deepest], trace[deepest], "o", color=AQUA, markersize=8, markeredgecolor="white")
                ax.text(0.01, 0.97, f"dot = deepest mu ERD after the cue: {drop_percent[deepest]:.0f} % "
                        "(vs the 1 s before it)", transform=ax.transAxes, fontsize=7.5, color=INK, va="top",
                        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8})
        # EMG rows with the envelope peak.
        for offset, emg_name in enumerate(emg_names):
            ax = axes[len(eeg_rows) + offset, column]
            trace = recording.emg_uv[offset, emg_idx]
            ax.plot(emg_t, trace, color=COLOR_BY_LABEL.get(emg_name, BLUE), linewidth=0.5)
            envelope = np.sqrt(uniform_filter1d((trace - trace.mean()) ** 2,
                                                round(session_config["emg_window_length_s"] * recording.emg_sampling_rate_hz)))
            peak = int(np.argmax(envelope))
            ax.plot(emg_t, envelope, color=INK, linewidth=1.0)
            ax.plot(emg_t[peak], envelope[peak], "o", color=INK, markersize=8, markeredgecolor="white")
            ax.annotate(f"peak RMS {envelope[peak]:.0f}", (emg_t[peak], envelope[peak]), textcoords="offset points",
                        xytext=(6, 4), fontsize=8, color=INK)
            ax.set_ylabel(f"{emg_name}\n{'file units' if recording.source == 'biomed_spc' else 'µV'}")
        # Bottom row: the sliding windows from config, stacked; the window around the EMG peak outlined.
        ax = axes[-1, column]
        step_s = session_config["activity_step_s"]
        rows = ((session_config["eeg_window_length_s"], step_s, 2),
                (session_config["emg_window_length_s"], step_s, 1),
                (session_config["fatigue_window_length_s"], session_config["fatigue_step_s"], 0))
        peak_t = emg_t[peak]
        for length_s, window_step_s, y in rows:
            for window_start in np.arange(-1.0, 4.0 - length_s + 1e-9, window_step_s):
                ax.add_patch(plt.Rectangle((window_start, y + 0.1), length_s, 0.8, color=BLUE, alpha=0.08, linewidth=0))
            peak_start = np.round((peak_t + 1.0 - length_s / 2) / window_step_s) * window_step_s - 1.0
            ax.add_patch(plt.Rectangle((peak_start, y + 0.1), length_s, 0.8, fill=False, edgecolor=INK, linewidth=1.2))
        ax.set_yticks([0.5, 1.5, 2.5], ["fatigue 1.0/0.5 s", "EMG 0.25/0.125 s", "EEG 0.5/0.125 s"], fontsize=7)
        ax.set_ylim(0, 3)
        ax.grid(False)
        ax.set_xlabel("time from cue (s)")
        # Cue and other markers on every row.
        for marker in recording.markers:
            relative_s = marker.time_s - cue_s
            if -1.0 <= relative_s <= 4.0 and not marker.label.startswith("borg"):
                for row in range(row_count - 1):
                    axes[row, column].axvline(relative_s, color=COLOR_BY_LABEL.get(marker.label, INK2),
                                              linewidth=1.0, linestyle="--")
                axes[0, column].annotate(marker.label, (relative_s, 1.0), xycoords=("data", "axes fraction"),
                                         fontsize=7, color=INK2, rotation=90, va="bottom")
        axes[0, column].set_title(f"{movement} trial (cue at {cue_s:.1f} s)", pad=34)
    fig.suptitle(title, y=1.0)
    fig.tight_layout()
    return save_figure(fig, folder, file_name, note)


def plot_channel_check(recording, title, note, folder, file_name, target_channel_names):
    """D1: the target sites on a head outline; green = found in the file, red = missing."""
    positions = head_positions_2d(target_channel_names, recording.eeg_sampling_rate_hz)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.add_patch(plt.Circle((0, 0), 1.0, fill=False, edgecolor=INK2, linewidth=1.2))
    ax.plot([-0.1, 0, 0.1], [0.99, 1.1, 0.99], color=INK2, linewidth=1.2)
    for (x, y), name in zip(positions, target_channel_names):
        found = name in recording.eeg_channel_names
        ax.plot(x, y, "o", markersize=18, color=GOOD if found else CRITICAL, markeredgecolor="white")
        ax.annotate(name, (x, y), ha="center", va="center", fontsize=6.5, color="white", fontweight="bold")
    found_count = sum(name in recording.eeg_channel_names for name in target_channel_names)
    ax.set_title(f"{title}\n{found_count} of {len(target_channel_names)} target sites found "
                 f"(green = found, red = missing)", fontsize=9)
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    ax.set_aspect("equal")
    ax.axis("off")
    return save_figure(fig, folder, file_name, note)


def plot_counts(counts, expected_text, title, note, folder, file_name):
    """D3: how many markers of each label the loader produced."""
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    labels = list(counts)
    bars = ax.bar(labels, [counts[label] for label in labels], color=[COLOR_BY_LABEL.get(l, INK2) for l in labels],
                  width=0.6)
    ax.bar_label(bars, padding=2, color=INK)
    ax.set_ylabel("count")
    ax.set_title(f"{title}\n{expected_text}", fontsize=9)
    ax.grid(axis="x", visible=False)
    return save_figure(fig, folder, file_name, note)


def plot_before_after(pairs, title, note, folder, file_name):
    """D4: original file values vs the same channel inside SessionRecording, with max |difference|."""
    fig, axes = plt.subplots(len(pairs), 1, figsize=(10, 2.3 * len(pairs)))
    for ax, (label, unit, rate_hz, original, loaded) in zip(np.atleast_1d(axes), pairs):
        time_s = np.arange(original.size) / rate_hz
        ax.plot(time_s, original, color=INK2, linewidth=3.0, label="original file")
        ax.plot(time_s, loaded, color=BLUE, linewidth=1.0, label="inside SessionRecording")
        ax.set_title(f"{label}: max |difference| = {np.max(np.abs(original - loaded)):.3g} {unit} "
                     f"over {original.size} samples at {rate_hz:g} Hz", fontsize=9)
        ax.set_ylabel(unit)
        ax.legend(loc="upper right", fontsize=7, frameon=False)
    np.atleast_1d(axes)[-1].set_xlabel("time from the first loaded sample (s)")
    fig.suptitle(title)
    fig.tight_layout()
    return save_figure(fig, folder, file_name, note)


def plot_emg_spectrogram(emg_uv, rate_hz, start_s, end_s, session_config, title, note, folder, file_name,
                         set_spans_s=()):
    """H1: EMG spectrogram (20-450 Hz, dB) over a block with its median frequency in active columns."""
    segment = emg_uv[round(start_s * rate_hz):round(end_s * rate_hz)]
    freqs_hz, times_s, power = signal.spectrogram(segment - segment.mean(), rate_hz, nperseg=256, noverlap=128)
    low_hz, high_hz = session_config["emg_bandpass_freq_hz"]
    band = (freqs_hz >= low_hz) & (freqs_hz <= high_hz)
    power_db = 10 * np.log10(power[band] + 1e-12)
    cumulative = np.cumsum(power[band], axis=0)
    mdf_hz = freqs_hz[band][np.argmax(cumulative >= cumulative[-1] / 2.0, axis=0)]
    fig, ax = plt.subplots(figsize=(11, 3.8))
    minutes = (times_s + start_s) / 60
    mesh = ax.pcolormesh(minutes, freqs_hz[band], power_db, cmap=SEQUENTIAL, shading="auto",
                         vmin=np.percentile(power_db, 5), vmax=np.percentile(power_db, 99.5))
    active = power[band].sum(axis=0) > np.percentile(power[band].sum(axis=0), 60)
    ax.plot(minutes[active], mdf_hz[active], ".", color=ORANGE, markersize=2.5, label="median frequency (active columns)")
    for span_start, span_end in set_spans_s:
        ax.axvspan(span_start / 60, span_end / 60, ymin=0.97, ymax=1.0, color=INK2)
    fig.colorbar(mesh, ax=ax, label="power (dB)")
    ax.set_xlabel("time (min)")
    ax.set_ylabel("frequency (Hz)")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=7, frameon=False)
    ax.grid(False)
    return save_figure(fig, folder, file_name, note)


def plot_c3_tf_map(tf_erd, time_axis_s, channel_index, title, note, folder, file_name, reference_text):
    """H2: C3 time-frequency map (% change from the reference window); blue = ERD."""
    fig, ax = plt.subplots(figsize=(8, 4))
    limit = np.percentile(np.abs(tf_erd[channel_index]), 98)
    mesh = ax.pcolormesh(time_axis_s, TF_FREQS_HZ, tf_erd[channel_index], cmap=DIVERGING, vmin=-limit, vmax=limit,
                         shading="auto")
    ax.axvline(0, color=INK, linewidth=1.0, linestyle="--")
    for band, name in ((MU_BAND_HZ, "mu"), (BETA_BAND_HZ, "beta")):
        ax.annotate(name, (time_axis_s[0], np.mean(band)), xytext=(4, 0), textcoords="offset points", fontsize=7,
                    color=INK, va="center")
        for edge in band:
            ax.axhline(edge, color=INK2, linewidth=0.5, linestyle=":")
    fig.colorbar(mesh, ax=ax, label="power change from reference (%)")
    ax.set_xlabel("time from flexion cue (s)")
    ax.set_ylabel("frequency (Hz)")
    ax.set_title(f"{title}\nreference: {reference_text}", fontsize=9)
    ax.grid(False)
    return save_figure(fig, folder, file_name, note)


def plot_channel_time_maps(erd_by_movement, time_axis_s, channel_names, title, note, folder, file_name):
    """H3: channels x time ERD (8-30 Hz power change, %), flexion and extension side by side."""
    fig, axes = plt.subplots(1, len(erd_by_movement), figsize=(12, 4.6), sharey=True)
    limit = max(np.percentile(np.abs(erd), 98) for erd in erd_by_movement.values())
    for ax, (movement, erd) in zip(np.atleast_1d(axes), erd_by_movement.items()):
        mesh = ax.pcolormesh(time_axis_s, np.arange(len(channel_names)), erd, cmap=DIVERGING, vmin=-limit,
                             vmax=limit, shading="nearest")
        ax.axvline(0, color=INK, linewidth=1.0, linestyle="--")
        ax.set_yticks(np.arange(len(channel_names)), channel_names, fontsize=7)
        ax.set_xlabel(f"time from {movement} cue (s)")
        ax.set_title(movement)
        ax.grid(False)
    np.atleast_1d(axes)[0].invert_yaxis()
    fig.colorbar(mesh, ax=axes, label="8-30 Hz power change (%)")
    fig.suptitle(title)
    return save_figure(fig, folder, file_name, note)


def mu_beta_channel_erd(recording, session_config, cue_times_by_movement):
    """Per movement: channels x time ERD (%) of 8-30 Hz power, and the time axis."""
    power = band_power(recording.eeg_uv, recording.eeg_sampling_rate_hz, MU_BETA_BAND_HZ, session_config["filter_order"])
    erd_by_movement = {}
    for movement, cue_times_s in cue_times_by_movement.items():
        epochs, time_axis_s = cut_epochs(power, recording.eeg_sampling_rate_hz, cue_times_s, EPOCH_WINDOW_S)
        erd_by_movement[movement] = erd_percent(epochs, time_axis_s)
    return erd_by_movement, time_axis_s


# ── simulator ──────────────────────────────────────────────────────────────────────────────────────────
def evaluate_simulator(session_config, simulator_config):
    """Simulate one session, measure REQ-M1-01..05, 08, 09 and write the simulator folder."""
    folder = RESULTS_FOLDER / "simulator"
    folder.mkdir(parents=True, exist_ok=True)
    note = "Development check, simulated data: proves the code, not the method."
    recording = simulate_session(session_config, simulator_config)
    eeg_rate, emg_rate = recording.eeg_sampling_rate_hz, recording.emg_sampling_rate_hz

    def fatigue_at(time_s):
        return np.interp(time_s, recording.fatigue_time_s, recording.fatigue_true)

    criteria, figures = [], []

    # Step 1: REQ-M1-01: save -> load round trip.
    with tempfile.TemporaryDirectory() as temporary_folder:
        file_path = Path(temporary_folder) / "simulated.npz"
        save_session_recording(recording, file_path)
        loaded = load_session_recording(file_path)
    round_trip_equal = (np.array_equal(loaded.eeg_uv, recording.eeg_uv) and np.array_equal(loaded.emg_uv, recording.emg_uv)
                        and loaded.markers == recording.markers
                        and np.array_equal(loaded.fatigue_true, recording.fatigue_true)
                        and loaded.eeg_channel_names == recording.eeg_channel_names
                        and loaded.emg_channel_names == recording.emg_channel_names
                        and (loaded.eeg_sampling_rate_hz, loaded.emg_sampling_rate_hz) == (eeg_rate, emg_rate))
    criteria.append(("REQ-M1-01", "save → load gives identical arrays, names, rates, markers, F",
                     f"identical: {round_trip_equal} ({recording.eeg_uv.shape[1]} EEG + {recording.emg_uv.shape[1]} "
                     f"EMG samples, {len(recording.markers)} markers)", verdict(round_trip_equal)))

    # Step 2: REQ-M1-02: stored F = fatigue_curve output; rises in sets, set-end F climbs, falls in recovery.
    phases, _ = build_protocol_timeline(session_config, simulator_config,
                                        np.random.default_rng(simulator_config["simulator_random_seed"]))
    curve_equal = np.array_equal(simulate_fatigue_curve(phases, recording.fatigue_time_s, simulator_config),
                                 recording.fatigue_true)
    first_recovery_s = marker_times(recording, "recovery_rest_start")[0]
    set_starts = marker_times(recording, "set_start", end_s=first_recovery_s)
    set_ends = marker_times(recording, "set_end", end_s=first_recovery_s + 1e-9)
    f_start, f_end = fatigue_at(set_starts), fatigue_at(set_ends)
    recovery_starts = marker_times(recording, "recovery_rest_start")
    recovery_ends = marker_times(recording, "recovery_test_start")
    rises_in_sets = bool(np.all(f_end > f_start))
    climbs = bool(np.all(np.diff(f_end) > 0))
    falls = bool(np.all(fatigue_at(recovery_ends) < fatigue_at(recovery_starts)))
    in_range = bool(recording.fatigue_true.min() >= 0 and recording.fatigue_true.max() <= 1)
    criteria.append(("REQ-M1-02", "stored F = fatigue_curve exactly; F rises in each set, set-end F climbs, "
                     "falls in recovery; range 0–1",
                     f"exact: {curve_equal}; rises in {int(np.sum(f_end > f_start))}/{f_end.size} sets; set-end F "
                     f"{', '.join(f'{v:.2f}' for v in f_end)}; F before / after each recovery rest "
                     f"{', '.join(f'{a:.2f}→{b:.2f}' for a, b in zip(fatigue_at(recovery_starts), fatigue_at(recovery_ends)))}; "
                     f"range {recording.fatigue_true.min():.2f}–{recording.fatigue_true.max():.2f}",
                     verdict(curve_equal and rises_in_sets and climbs and falls and in_range)))

    # Step 3: REQ-M1-03: per-repetition biceps MDF / RMS in the fatigue block vs F.
    biceps = recording.emg_uv[recording.emg_channel_names.index("biceps")]
    flexion_times = marker_times(recording, "flexion", set_starts[0], set_ends[-1])
    phase_samples = round(simulator_config["flexion_phase_duration_s"] * emg_rate)
    repetitions = [biceps[round(t * emg_rate):round(t * emg_rate) + phase_samples] for t in flexion_times]
    spectra = [emg_spectrum_and_mdf(segment, emg_rate, session_config) for segment in repetitions]
    mdf_hz = np.array([s[2] for s in spectra])
    rms_uv = np.array([np.sqrt(np.mean((seg - seg.mean()) ** 2)) for seg in repetitions])
    rep_fatigue = fatigue_at(flexion_times + simulator_config["flexion_phase_duration_s"] / 2)
    rho_mdf = stats.spearmanr(mdf_hz, rep_fatigue).statistic
    rho_rms = stats.spearmanr(rms_uv, rep_fatigue).statistic
    reps_per_set = session_config["fatigue_set_repetition_count"]
    # The same person and random draws without fatigue: the difference is the fatigue effect alone.
    rested = simulate_session(session_config, dict(simulator_config, mdf_drop_fraction=0.0, rms_rise_fraction=0.0))
    rested_biceps = rested.emg_uv[rested.emg_channel_names.index("biceps")]
    rested_repetitions = [rested_biceps[round(t * emg_rate):round(t * emg_rate) + phase_samples] for t in flexion_times]
    per_set = lambda values: np.asarray(values).reshape(-1, reps_per_set).mean(axis=1)  # noqa: E731
    mdf_factor = per_set(mdf_hz) / per_set([emg_spectrum_and_mdf(seg, emg_rate, session_config)[2] for seg in rested_repetitions])
    rms_factor = per_set(rms_uv) / per_set([np.sqrt(np.mean((seg - seg.mean()) ** 2)) for seg in rested_repetitions])
    last_fatigue = per_set(rep_fatigue)[-1]
    expected_mdf = 1 - simulator_config["mdf_drop_fraction"] * last_fatigue
    expected_rms = 1 + simulator_config["rms_rise_fraction"] * last_fatigue
    rho_set_mdf = stats.spearmanr(per_set(mdf_hz), per_set(rep_fatigue)).statistic
    rho_set_rms = stats.spearmanr(per_set(rms_uv), per_set(rep_fatigue)).statistic
    criteria.append(("REQ-M1-03 (revised)", "against the same session without fatigue, MDF and RMS of the last set change by the "
                     "factors set in simulator.yaml (± 0.1); EMG at 1000 Hz",
                     f"last set, F = {last_fatigue:.2f}: MDF × {mdf_factor[-1]:.2f} (set: {expected_mdf:.2f}), RMS × "
                     f"{rms_factor[-1]:.2f} (set: {expected_rms:.2f}). As a decoder would see it: ρ with F per repetition MDF "
                     f"{rho_mdf:.2f}, RMS {rho_rms:.2f}; per set MDF {rho_set_mdf:.2f}, RMS {rho_set_rms:.2f}; MDF "
                     f"{per_set(mdf_hz)[0]:.1f} → {per_set(mdf_hz)[-1]:.1f} Hz, RMS {per_set(rms_uv)[0]:.1f} → "
                     f"{per_set(rms_uv)[-1]:.1f} µV; EMG {emg_rate:g} Hz",
                     verdict(abs(mdf_factor[-1] - expected_mdf) < 0.1 and abs(rms_factor[-1] - expected_rms) < 0.1
                             and emg_rate == 1000)))

    # Step 4: REQ-M1-04: channel order, rate, C3 ERD in calibration, flexion vs extension pattern.
    calibration_start = marker_times(recording, "calibration_start")[0]
    cues = {movement: marker_times(recording, movement, calibration_start, set_starts[0])
            for movement in ("flexion", "extension")}
    c3_index = recording.eeg_channel_names.index(session_config["erd_channel_name"])
    erd_curves = {}
    for band_name, band_hz in (("mu", MU_BAND_HZ), ("beta", BETA_BAND_HZ)):
        power = band_power(recording.eeg_uv, eeg_rate, band_hz, session_config["filter_order"])
        for movement, cue_times_s in cues.items():
            epochs, time_axis_s = cut_epochs(power, eeg_rate, cue_times_s, EPOCH_WINDOW_S)
            erd_curves[(band_name, movement)] = erd_percent(epochs, time_axis_s)
    c3_mu = window_mean(erd_curves[("mu", "flexion")][c3_index], time_axis_s, MOVEMENT_WINDOW_S)
    c3_beta = window_mean(erd_curves[("beta", "flexion")][c3_index], time_axis_s, MOVEMENT_WINDOW_S)
    spatial = {movement: window_mean(erd_curves[("mu", movement)], time_axis_s, MOVEMENT_WINDOW_S) for movement in cues}
    pattern_r = float(np.corrcoef(spatial["flexion"], spatial["extension"])[0, 1])
    # ERD deepening with F: C3 mu power during flexion phases of each set vs the baseline rest.
    mu_power = band_power(recording.eeg_uv[c3_index], eeg_rate, MU_BAND_HZ, session_config["filter_order"])
    baseline_power = mu_power[round(10 * eeg_rate):round((calibration_start - 5) * eeg_rate)].mean()
    set_erd = []
    for set_start_s, set_end_s in zip(set_starts, set_ends):
        samples = np.concatenate([np.arange(round((t + 0.25) * eeg_rate), round((t + 0.75) * eeg_rate))
                                  for t in marker_times(recording, "flexion", set_start_s, set_end_s)])
        set_erd.append(100 * (mu_power[samples].mean() - baseline_power) / baseline_power)
    channels_ok = recording.eeg_channel_names == list(session_config["eeg_channel_names"]) and eeg_rate == 500
    sos = signal.butter(session_config["filter_order"], (4, 40), btype="bandpass", fs=eeg_rate, output="sos")
    site_correlation = np.corrcoef(signal.sosfiltfilt(sos, recording.eeg_uv, axis=-1))
    site_index = recording.eeg_channel_names.index
    neighbour_r = float(np.median([site_correlation[site_index(a), site_index(b)] for a, b in NEIGHBOUR_SITES]))
    criteria.append(("REQ-M1-04 (revised)", "16 channels in config order at 500 Hz; neighbouring sites share signal (r > 0.8, real "
                     "0.89–0.96); drop and people compared with real EEG in simulator_check/project_simulator/",
                     f"order/rate ok: {channels_ok}; C3 mu {c3_mu:.0f} %, beta {c3_beta:.0f} % "
                     f"({cues['flexion'].size} calibration flexion cues); pattern r = {pattern_r:.2f}; C3 mu change in "
                     f"fatigue sets {set_erd[0]:.0f} % (set 1) → {set_erd[-1]:.0f} % (set {len(set_erd)}); this is one simulated "
                     f"person, others differ; neighbouring sites r = {neighbour_r:.2f}",
                     verdict(channels_ok and neighbour_r > 0.8)))

    # Step 5: REQ-M1-05: labels (cues, set start / end, Borg derived from F with the config rule).
    calibration_counts = {label: marker_times(recording, label, calibration_start, set_starts[0]).size
                          for label in ("rest", "flexion", "extension")}
    borg_markers = [m for m in recording.markers if m.label.startswith("borg:")]
    borg_ratings = [int(m.label.split(":")[1]) for m in borg_markers]
    borg_from_f = [borg_rating_from_fatigue(fatigue_at(m.time_s), session_config) for m in borg_markers]
    stop_rating = session_config["borg_stop_rating"]
    stop_ok = borg_ratings[-1] >= stop_rating and all(r < stop_rating for r in borg_ratings[:-1])
    labels_ok = (len(set_starts) == len(set_ends) == len(borg_ratings) and borg_ratings == borg_from_f and stop_ok
                 and marker_times(recording, "set_start").size == marker_times(recording, "set_end").size)
    criteria.append(("REQ-M1-05", "markers for rest / flexion / extension cues, set start / end, Borg per set "
                     "derived from F (config rule); block stops at borg_stop_rating",
                     f"calibration markers rest {calibration_counts['rest']} (inter-trial rests + rest cues), flexion "
                     f"{calibration_counts['flexion']}, extension {calibration_counts['extension']}; {len(set_starts)} "
                     f"fatigue sets + {recovery_ends.size} recovery tests; Borg {borg_ratings} = rule from F: "
                     f"{borg_ratings == borg_from_f}; stops at {stop_rating}: {stop_ok}", verdict(labels_ok)))

    # Step 6: REQ-M1-08 / -09: LSL replay of a slice (section 14 check).
    replay_slice = slice_recording(recording, *SIMULATOR_REPLAY_SLICE_S)
    replay = replay_and_measure(replay_slice, session_config)
    max_offsets = {name: int(np.max(np.abs(values))) for name, values in replay["offsets"].items()}
    replay_ok = (replay["labels_equal"] and replay["eeg_equal"] and replay["emg_equal"]
                 and max(max_offsets.values(), default=99) <= 1)
    criteria.append(("REQ-M1-08 / -09", "replay: same samples and markers; each marker on the right sample "
                     "within 1 sample (section 14)",
                     f"{replay['marker_count']} markers over {replay_slice.duration_s:.0f} s; samples identical: EEG "
                     f"{replay['eeg_equal']}, EMG {replay['emg_equal']}; labels identical: {replay['labels_equal']}; max "
                     f"offset EEG {max_offsets.get('EEG')} sample, EMG {max_offsets.get('EMG')} sample",
                     verdict(replay_ok)))

    # Step 7: figures.
    figures.append((plot_s1_timeline(recording, session_config, set_starts, set_ends, borg_markers, folder, note),
                    "S1: true F over the whole session with protocol phases; Borg per set with the stop line"))
    first_calibration = {movement: cue_times[0] for movement, cue_times in cues.items()}
    figures.append((plot_trial_snapshot(recording, session_config, first_calibration, ["C3", "Cz", "C4"],
                                        "S2: one calibration flexion and extension trial (raw)", note, folder,
                                        "S2_raw_trial_snapshot.png"),
                    "S2: C3 / Cz / C4 and EMG around one flexion and one extension cue; sliding windows from config, "
                    "window around the EMG peak outlined, deepest C3 mu ERD marked"))
    figures.append((plot_s3_spectra(spectra, reps_per_set, session_config, folder, note),
                    "S3: biceps spectrum, first vs last fatigue set, MDF marked"))
    figures.append((plot_s4_trend(mdf_hz, rms_uv, rep_fatigue, rho_mdf, rho_rms, folder, note),
                    "S4: MDF, RMS and true F per repetition"))
    figures.append((plot_s5_erd(erd_curves, time_axis_s, c3_index, set_erd, folder, note),
                    "S5: C3 mu / beta power change around calibration flexion cues; C3 mu change per fatigue set"))
    figures.append((plot_s6_scalp(spatial, recording, pattern_r, folder, note),
                    "S6: mu ERD scalp maps, flexion vs extension"))
    figures.append((plot_s7_replay(replay_slice, replay, folder, note),
                    "S7: replay marker offsets and replayed vs original signal"))
    figures.append((plot_emg_spectrogram(biceps, emg_rate, set_starts[0] - 5, set_ends[-1] + 5, session_config,
                                         "H1: biceps spectrogram over the fatigue block (bars at top = sets)", note,
                                         folder, "H1_emg_spectrogram.png", set_spans_s=list(zip(set_starts, set_ends))),
                    "H1: biceps spectrogram, fatigue block; the bright band drifts down as F rises"))
    tf_erd, tf_time_s = time_frequency_erd(recording.eeg_uv, eeg_rate, cues["flexion"])
    figures.append((plot_c3_tf_map(tf_erd, tf_time_s, c3_index, "H2: C3 time-frequency map, calibration flexion cues",
                                   note, folder, "H2_c3_time_frequency.png", "rest before each cue (-1.5 to -0.25 s)"),
                    "H2: C3 time-frequency power change; blue patch in mu/beta during movement"))
    channel_erd, channel_time_s = mu_beta_channel_erd(recording, session_config, cues)
    figures.append((plot_channel_time_maps(channel_erd, channel_time_s, recording.eeg_channel_names,
                                           "H3: 8-30 Hz power change per site (calibration cues)", note, folder,
                                           "H3_channel_time_erd.png"),
                    "H3: which sites drop and when, flexion vs extension"))
    figures.append((plot_3d_spectrum(spectra, folder, note), "3D-a: biceps spectrum surface over repetitions"))
    figures.append((plot_3d_scalp(spatial, recording, folder, note), "3D-b: mu ERD scalp surface, flexion vs extension"))
    figures.append((plot_3d_tf(tf_erd[c3_index], tf_time_s, folder, note), "3D-c: C3 time-frequency surface"))

    # Step 8: summary and config.
    write_summary(folder, "M1 data layer: simulator", [
        f"**Input:** `simulate_session` (default seed {simulator_config['simulator_random_seed']}), "
        f"{recording.duration_s:.1f} s, EEG {len(recording.eeg_channel_names)} × {eeg_rate:g} Hz, EMG "
        f"{len(recording.emg_channel_names)} × {emg_rate:g} Hz, {len(recording.markers)} markers.",
        "",
        "**What this stage did:** built the section-11 protocol (baseline rest, "
        f"{session_config['calibration_trial_count']} calibration cues, fatigue sets of "
        f"{session_config['fatigue_set_repetition_count']} repetitions until Borg ≥ {stop_rating}, recovery rests "
        f"{session_config['recovery_rest_durations_min']} min with test sets) and stored the known F(t). The replay "
        f"check streamed the {SIMULATOR_REPLAY_SLICE_S[0]:.0f}–{SIMULATOR_REPLAY_SLICE_S[1]:.0f} s slice through LSL "
        "at real speed.",
    ], criteria, figures, ["`SessionRecording` (EEG, EMG, markers, true F) → M2 pre-filter "
                           "(`source_code/eeg/prefilter/`, `source_code/emg/prefilter/`); true F → M6 evaluation."])
    write_config_used(folder, [DEFAULT_SESSION_CONFIG_PATH, DEFAULT_SIMULATOR_CONFIG_PATH])
    return criteria


def plot_s1_timeline(recording, session_config, set_starts, set_ends, borg_markers, folder, note):
    """S1: true F over time with protocol phases; Borg per set in its own panel (one axis each)."""
    fig, (ax_f, ax_borg) = plt.subplots(2, 1, figsize=(12, 5.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    minutes = recording.fatigue_time_s / 60
    calibration_start = marker_times(recording, "calibration_start")[0]
    recovery_starts = marker_times(recording, "recovery_rest_start")
    recovery_ends = marker_times(recording, "recovery_test_start")
    spans = [(0, calibration_start, INK2), (calibration_start, set_starts[0], AQUA)]
    spans += [(s, e, ORANGE) for s, e in zip(set_starts, set_ends)]
    spans += [(s, e, BLUE) for s, e in zip(recovery_starts, recovery_ends)]
    for start_s, end_s, color in spans:
        ax_f.axvspan(start_s / 60, end_s / 60, color=color, alpha=0.12, linewidth=0)
    for label, x_s in (("baseline rest", calibration_start / 2), ("calibration", (calibration_start + set_starts[0]) / 2),
                       ("fatigue sets", (set_starts[0] + set_ends[-1]) / 2),
                       ("recovery rests + test sets", (recovery_starts[0] + recording.duration_s) / 2)):
        ax_f.annotate(label, (x_s / 60, 0.96), ha="center", fontsize=8, color=INK2)
    ax_f.plot(minutes, recording.fatigue_true, color=INK, linewidth=2.0)
    for cutoff_key in ("level_cutoff_low", "level_cutoff_high"):
        ax_f.axhline(session_config[cutoff_key], color=INK2, linewidth=0.8, linestyle=":")
        ax_f.annotate(f"level cut-off {session_config[cutoff_key]}", (0.2, session_config[cutoff_key]),
                      xytext=(0, 3), textcoords="offset points", fontsize=7, color=INK2)
    ax_f.set_ylabel("true fatigue F (0–1)")
    ax_f.set_ylim(0, 1.02)
    ax_f.set_title("S1: session timeline and the known fatigue curve")
    borg_times = np.array([m.time_s for m in borg_markers]) / 60
    borg_values = [int(m.label.split(":")[1]) for m in borg_markers]
    ax_borg.plot(borg_times, borg_values, "o", color=ORANGE, markersize=8, markeredgecolor="white")
    for t, v in zip(borg_times, borg_values):
        ax_borg.annotate(str(v), (t, v), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8, color=INK)
    ax_borg.axhline(session_config["borg_stop_rating"], color=CRITICAL, linewidth=1.0, linestyle="--")
    ax_borg.annotate(f"stop at Borg {session_config['borg_stop_rating']}", (0.2, session_config["borg_stop_rating"]),
                     xytext=(0, 3), textcoords="offset points", fontsize=7, color=INK2)
    ax_borg.set_ylim(0, 10.8)
    ax_borg.set_ylabel("Borg CR-10")
    ax_borg.set_xlabel("time (min)")
    fig.tight_layout()
    return save_figure(fig, folder, "S1_timeline_fatigue_borg.png", note)


def plot_s3_spectra(spectra, reps_per_set, session_config, folder, note):
    """S3: biceps spectrum of the first vs the last fatigue set (mean over its repetitions), MDF marked."""
    fig, ax = plt.subplots(figsize=(8, 4))
    low_hz, high_hz = session_config["emg_bandpass_freq_hz"]
    for name, chunk, color in (("first set", spectra[:reps_per_set], BLUE), ("last set", spectra[-reps_per_set:], ORANGE)):
        freqs_hz = chunk[0][0]
        mean_psd = np.mean([s[1] for s in chunk], axis=0)
        mdf = np.mean([s[2] for s in chunk])
        band = (freqs_hz >= low_hz) & (freqs_hz <= high_hz)
        ax.plot(freqs_hz[band], mean_psd[band], color=color, linewidth=2.0, label=f"{name} (MDF {mdf:.0f} Hz)")
        ax.axvline(mdf, color=color, linewidth=1.0, linestyle="--")
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("power (µV²/Hz)")
    ax.set_title("S3: biceps spectrum, fresh vs tired (flexion phases)")
    ax.legend(frameon=False)
    fig.tight_layout()
    return save_figure(fig, folder, "S3_emg_spectrum_fresh_vs_tired.png", note)


def plot_s4_trend(mdf_hz, rms_uv, rep_fatigue, rho_mdf, rho_rms, folder, note):
    """S4: MDF, RMS and true F per repetition, three panels on a shared repetition axis."""
    repetition = np.arange(1, mdf_hz.size + 1)
    fig, axes = plt.subplots(3, 1, figsize=(10, 6.5), sharex=True)
    for ax, values, label, color, title in (
            (axes[0], mdf_hz, "MDF (Hz)", BLUE, f"median frequency: Spearman ρ with F = {rho_mdf:.3f}"),
            (axes[1], rms_uv, "RMS (µV)", ORANGE, f"RMS: Spearman ρ with F = {rho_rms:.3f}"),
            (axes[2], rep_fatigue, "true F", INK, "true fatigue F at each repetition")):
        ax.plot(repetition, values, "o-", color=color, markersize=4, linewidth=1.0, markeredgecolor="white")
        ax.set_ylabel(label)
        ax.set_title(title, fontsize=9, loc="left")
    axes[-1].set_xlabel("flexion repetition in the fatigue block")
    fig.suptitle("S4: EMG fatigue trend per repetition (biceps)")
    fig.tight_layout()
    return save_figure(fig, folder, "S4_emg_fatigue_trend.png", note)


def plot_s5_erd(erd_curves, time_axis_s, c3_index, set_erd, folder, note):
    """S5: C3 mu and beta power change around flexion cues with the 30 % line; C3 mu change per fatigue set."""
    fig, (ax_time, ax_sets) = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [2, 1]})
    for (band_name, band_hz), color in (((("mu"), MU_BAND_HZ), BLUE), ((("beta"), BETA_BAND_HZ), ORANGE)):
        ax_time.plot(time_axis_s, erd_curves[(band_name, "flexion")][c3_index], color=color, linewidth=2.0,
                     label=f"{band_name} ({band_hz[0]:g}–{band_hz[1]:g} Hz)")
    ax_time.axhline(-30, color=CRITICAL, linewidth=1.0, linestyle="--")
    ax_time.annotate("30 % below rest", (time_axis_s[0], -30), xytext=(2, -10), textcoords="offset points", fontsize=7,
                     color=INK2)
    ax_time.axvline(0, color=INK, linewidth=1.0, linestyle="--")
    ax_time.axvspan(*MOVEMENT_WINDOW_S, color=INK2, alpha=0.08, linewidth=0)
    ax_time.set_xlabel("time from flexion cue (s)")
    ax_time.set_ylabel("C3 power change from rest (%)")
    ax_time.set_title("C3 power around calibration flexion cues (shaded = measured window)", fontsize=9)
    ax_time.legend(frameon=False)
    bars = ax_sets.bar(np.arange(1, len(set_erd) + 1), set_erd, color=BLUE, width=0.6)
    ax_sets.bar_label(bars, fmt="%.0f", padding=2, fontsize=7, color=INK)
    ax_sets.set_xlabel("fatigue set")
    ax_sets.set_ylabel("C3 mu change vs baseline rest (%)")
    ax_sets.set_title("C3 mu per fatigue set (one person)", fontsize=9)
    ax_sets.grid(axis="x", visible=False)
    fig.suptitle("S5: C3 ERD time course")
    fig.tight_layout()
    return save_figure(fig, folder, "S5_c3_erd_time_course.png", note)


def plot_s6_scalp(spatial, recording, pattern_r, folder, note):
    """S6: mu ERD (%) at the 16 sites as scalp maps, flexion vs extension."""
    info = eeg_info(recording.eeg_channel_names, recording.eeg_sampling_rate_hz)
    limit = max(np.abs(values).max() for values in spatial.values())
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4))
    for ax, (movement, values) in zip(axes, spatial.items()):
        image, _ = mne.viz.plot_topomap(values, info, axes=ax, cmap=DIVERGING, vlim=(-limit, limit), show=False,
                                        names=recording.eeg_channel_names, contours=4, extrapolate="local")
        ax.set_title(movement)
    fig.colorbar(image, ax=axes, label="mu power change during movement (%)", shrink=0.8)
    fig.suptitle(f"S6: mu ERD scalp maps (pattern correlation r = {pattern_r:.2f})")
    return save_figure(fig, folder, "S6_erd_scalp_maps.png", note)


def plot_s7_replay(replay_slice, replay, folder, note):
    """S7: histogram of marker offsets (samples) after LSL replay; original vs replayed C3 for 2 s."""
    fig, (ax_hist, ax_signal) = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [1, 2]})
    bins = np.arange(-2.5, 3.5, 1.0)
    for (name, offsets), color in zip(replay["offsets"].items(), (BLUE, ORANGE)):
        ax_hist.hist(offsets, bins=bins, color=color, alpha=0.6, label=f"{name} (n = {offsets.size})", rwidth=0.8)
    for limit in (-1, 1):
        ax_hist.axvline(limit, color=CRITICAL, linestyle="--", linewidth=1.0)
    ax_hist.set_xlabel("marker offset after replay (samples)")
    ax_hist.set_ylabel("markers")
    ax_hist.set_title("limit ±1 sample (dashed)", fontsize=9)
    ax_hist.legend(frameon=False, fontsize=7)
    rate = replay_slice.eeg_sampling_rate_hz
    c3 = replay_slice.eeg_channel_names.index("C3")
    span = slice(round(10 * rate), round(12 * rate))
    time_s = np.arange(span.start, span.stop) / rate
    ax_signal.plot(time_s, replay_slice.eeg_uv[c3, span], color=INK2, linewidth=3.0, label="original")
    ax_signal.plot(time_s, replay["received"].eeg_uv[c3, span], color=BLUE, linewidth=1.0, label="after LSL replay")
    ax_signal.set_xlabel("time in replayed slice (s)")
    ax_signal.set_ylabel("C3 (µV)")
    ax_signal.set_title(f"C3 at {rate:g} Hz: replayed samples identical = {replay['eeg_equal']}", fontsize=9)
    ax_signal.legend(frameon=False, fontsize=7)
    fig.suptitle("S7: replay timing")
    fig.tight_layout()
    return save_figure(fig, folder, "S7_replay_timing.png", note)


def plot_3d_spectrum(spectra, folder, note):
    """3D-a: biceps spectrum surface: frequency x repetition x power, two viewing angles."""
    freqs_hz = spectra[0][0]
    band = (freqs_hz >= 20) & (freqs_hz <= 300)
    power = np.array([s[1][band] for s in spectra])
    freq_grid, rep_grid = np.meshgrid(freqs_hz[band], np.arange(1, len(spectra) + 1))
    fig = plt.figure(figsize=(13, 5))
    for index, (elevation, azimuth) in enumerate(((30, -60), (20, -120))):
        ax = fig.add_subplot(1, 2, index + 1, projection="3d")
        ax.plot_surface(freq_grid, rep_grid, power, cmap=SEQUENTIAL, linewidth=0, antialiased=True)
        ax.view_init(elevation, azimuth)
        ax.set_xlabel("frequency (Hz)")
        ax.set_ylabel("repetition")
        ax.set_zlabel("power (µV²/Hz)")
    fig.suptitle("3D-a: biceps spectrum surface (the ridge moves to lower frequency and grows with fatigue)")
    return save_figure(fig, folder, "3D_a_emg_spectrum_surface.png", note)


def plot_3d_scalp(spatial, recording, folder, note):
    """3D-b: mu ERD interpolated over the sites, height and colour = ERD %, flexion vs extension."""
    positions = head_positions_2d(recording.eeg_channel_names, recording.eeg_sampling_rate_hz)
    grid_x, grid_y = np.meshgrid(np.linspace(positions[:, 0].min(), positions[:, 0].max(), 60),
                                 np.linspace(positions[:, 1].min(), positions[:, 1].max(), 60))
    limit = max(np.abs(values).max() for values in spatial.values())
    fig = plt.figure(figsize=(13, 5))
    for index, (movement, values) in enumerate(spatial.items()):
        surface = griddata(positions, values, (grid_x, grid_y), method="cubic")
        ax = fig.add_subplot(1, 2, index + 1, projection="3d")
        ax.plot_surface(grid_x, grid_y, surface, cmap=DIVERGING, vmin=-limit, vmax=limit, linewidth=0)
        ax.scatter(positions[:, 0], positions[:, 1], values, color=INK, s=8)
        for (x, y), value, name in zip(positions, values, recording.eeg_channel_names):
            ax.text(x, y, value, name, fontsize=6, color=INK)
        ax.view_init(35, -70)
        ax.set_zlim(-limit, limit)
        ax.set_xlabel("left ← → right")
        ax.set_ylabel("back ← → front")
        ax.set_zlabel("mu change (%)")
        ax.set_title(movement)
    fig.suptitle("3D-b: scalp ERD surface over the 16 sites (dip = ERD)")
    return save_figure(fig, folder, "3D_b_scalp_erd_surface.png", note)


def plot_3d_tf(c3_tf_erd, time_axis_s, folder, note):
    """3D-c: C3 time-frequency power change as a surface, two viewing angles."""
    time_grid, freq_grid = np.meshgrid(time_axis_s[::5], TF_FREQS_HZ)
    values = c3_tf_erd[:, ::5]
    limit = np.percentile(np.abs(values), 98)
    fig = plt.figure(figsize=(13, 5))
    for index, (elevation, azimuth) in enumerate(((30, -60), (15, -20))):
        ax = fig.add_subplot(1, 2, index + 1, projection="3d")
        ax.plot_surface(time_grid, freq_grid, values, cmap=DIVERGING, vmin=-limit, vmax=limit, linewidth=0)
        ax.view_init(elevation, azimuth)
        ax.set_xlabel("time from cue (s)")
        ax.set_ylabel("frequency (Hz)")
        ax.set_zlabel("power change (%)")
    fig.suptitle("3D-c: C3 time-frequency surface (dip = ERD)")
    return save_figure(fig, folder, "3D_c_c3_time_frequency_surface.png", note)


# ── public datasets ────────────────────────────────────────────────────────────────────────────────────
def evaluate_dataset(recording, session_config, source_label, criteria, before_after_pairs, counts_expected_text,
                     reference_text, replay=None, replay_slice=None):
    """Write the D1-D4 and H1-H3 figures (and S7 when a replay ran) and the summary for one public recording."""
    folder = RESULTS_FOLDER / recording.source
    folder.mkdir(parents=True, exist_ok=True)
    note = f"Development check, public data ({source_label}): proves the loader, not the method. Raw, unfiltered."
    cues = {movement: marker_times(recording, movement) for movement in ("flexion", "extension")}
    figures = [(plot_channel_check(recording, f"D1: channel check, {source_label}", note, folder,
                                   "D1_channel_check.png", list(session_config["eeg_channel_names"])),
                "D1: the 16 target sites, found (green) or missing (red)")]
    snapshot_cues = {movement: times[times > 10.0][0] for movement, times in cues.items()}
    figures.append((plot_trial_snapshot(recording, session_config, snapshot_cues, ["C3"],
                                        f"D2: one flexion and one extension trial, {source_label}", note, folder,
                                        "D2_labelled_trial_snapshot.png"),
                    "D2: C3 and EMG around one flexion and one extension cue with the translated markers"))
    counts = {}
    for marker in recording.markers:
        counts[marker.label] = counts.get(marker.label, 0) + 1
    figures.append((plot_counts(counts, counts_expected_text, f"D3: markers produced by the loader, {source_label}",
                                note, folder, "D3_marker_counts.png"), "D3: marker counts per label"))
    figures.append((plot_before_after(before_after_pairs, f"D4: original file vs SessionRecording, {source_label}",
                                      note, folder, "D4_before_after_loading.png"),
                    "D4: one EEG and one EMG channel from the file vs inside SessionRecording"))
    figures.append((plot_emg_spectrogram(recording.emg_uv[0], recording.emg_sampling_rate_hz, 0.0,
                                         recording.emg_uv.shape[1] / recording.emg_sampling_rate_hz, session_config,
                                         f"H1: biceps spectrogram over the run, {source_label}", note, folder,
                                         "H1_emg_spectrogram.png"),
                    "H1: biceps spectrogram over the whole run"))
    c3_index = recording.eeg_channel_names.index(session_config["erd_channel_name"])
    tf_erd, tf_time_s = time_frequency_erd(recording.eeg_uv, recording.eeg_sampling_rate_hz, cues["flexion"])
    figures.append((plot_c3_tf_map(tf_erd, tf_time_s, c3_index, f"H2: C3 time-frequency map, {source_label} flexion cues",
                                   note, folder, "H2_c3_time_frequency.png", reference_text),
                    "H2: C3 time-frequency power change around flexion cues"))
    channel_erd, channel_time_s = mu_beta_channel_erd(recording, session_config, cues)
    figures.append((plot_channel_time_maps(channel_erd, channel_time_s, recording.eeg_channel_names,
                                           f"H3: 8-30 Hz power change per site, {source_label}", note, folder,
                                           "H3_channel_time_erd.png"),
                    "H3: per-site power change, flexion vs extension"))
    if replay is not None:
        figures.append((plot_s7_replay(replay_slice, replay, folder, note),
                        "S7: replay marker offsets at this dataset's native rates"))
    c3_change = window_mean(channel_erd["flexion"][c3_index], channel_time_s, MOVEMENT_WINDOW_S)
    intro = [f"**Input:** {source_label}; {recording.duration_s:.1f} s, EEG {len(recording.eeg_channel_names)} sites at "
             f"{recording.eeg_sampling_rate_hz:g} Hz, EMG {recording.emg_channel_names} at "
             f"{recording.emg_sampling_rate_hz:g} Hz, {len(recording.markers)} markers.",
             "",
             f"**Display only, not a result:** C3 8–30 Hz change {MOVEMENT_WINDOW_S[0]:g}–{MOVEMENT_WINDOW_S[1]:g} s after "
             f"flexion cues = {c3_change:.0f} % vs {reference_text} (raw data, no filtering or artefact removal)."]
    write_summary(folder, f"M1 data layer: {source_label}", intro, criteria, figures,
                  ["`SessionRecording` → M2 pre-filter; M5 uses these trials for its development checks."])
    write_config_used(folder, [DEFAULT_SESSION_CONFIG_PATH])


def evaluate_kueper(session_config):
    """Kueper AA56D multi_set1: REQ-M1-06 checks, D4 pairs read straight from the files."""
    recording = load_kueper_subject(KUEPER_SUBJECT, session_config, KUEPER_RUN)
    counts = {label: marker_times(recording, label).size for label in ("flexion", "extension", "error")}
    names_ok = recording.eeg_channel_names == list(session_config["eeg_channel_names"])
    vocabulary_ok = {m.label for m in recording.markers} <= {"flexion", "extension", "error"}
    criteria = [("REQ-M1-06", "16 sites by name in config order (error if missing); biceps + triceps EMG at 1000 Hz; "
                 "S64 → flexion, S32 → extension, S96 → error",
                 f"sites in config order: {names_ok}; EMG {recording.emg_channel_names} at "
                 f"{recording.emg_sampling_rate_hz:g} Hz; markers flexion {counts['flexion']}, extension "
                 f"{counts['extension']}, error {counts['error']} (dataset: 15 + 15 per run); no other labels: "
                 f"{vocabulary_ok}",
                 verdict(names_ok and recording.emg_sampling_rate_hz == 1000
                         and recording.emg_channel_names == ["biceps", "triceps"] and vocabulary_ok
                         and counts["flexion"] == 15 and counts["extension"] == 15))]
    # D4: the same channels read straight from the files (MNE for the BrainVision EEG, numpy for the EMG text).
    header_path, emg_path = _find_run_files(DEFAULT_KUEPER_ROOT, KUEPER_SUBJECT, KUEPER_RUN)
    raw = mne.io.read_raw_brainvision(header_path, preload=False, verbose="error")
    sync_onset_s = [a["onset"] for a in raw.annotations if a["description"] == "Stimulus/S  1"][0]
    first_sample = round(sync_onset_s * raw.info["sfreq"])
    file_c3_name = [name for name in raw.ch_names if name.upper() == "C3"][0]
    c3_file = raw.get_data(picks=[file_c3_name], start=first_sample, stop=first_sample + 1000)[0] * 1e6
    biceps_file = np.loadtxt(emg_path, usecols=(0,), max_rows=2000) * 1e6
    c3_index = recording.eeg_channel_names.index("C3")
    pairs = [(f"C3 (file channel '{file_c3_name}', from the first S 1 trigger)", "µV", raw.info["sfreq"], c3_file,
              recording.eeg_uv[c3_index, :1000]),
             ("biceps (EMG file column 1, volts × 1e6)", "µV", 1000.0, biceps_file, recording.emg_uv[0, :2000])]
    d4_diff = max(np.max(np.abs(a - b)) for _, _, _, a, b in pairs)
    criteria.append(("REQ-M1-09 (loader part)", "loader changes no sample (file vs SessionRecording)",
                     f"max |difference| {d4_diff:.3g} µV over 1000 EEG + 2000 EMG samples", verdict(d4_diff == 0)))
    evaluate_dataset(recording, session_config, f"Kueper {KUEPER_SUBJECT} {KUEPER_RUN}", criteria, pairs,
                     "dataset description: 15 flexions + 15 extensions per run", "pre-cue window (-1.5 to -0.25 s)")
    return criteria


def evaluate_biomed(session_config):
    """Biomed_SPC S01 run 01: REQ-M1-07 checks, D4 pairs from the csv, LSL replay at 250 / 2000 Hz."""
    recording = load_biomed_spc_run(BIOMED_SUBJECT, session_config, BIOMED_RUN)
    counts = {label: marker_times(recording, label).size
              for label in ("rest", "fixation", "flexion", "extension", "pause_noise")}
    expected_order = [n for n in session_config["eeg_channel_names"] if n not in recording.missing_eeg_channel_names]
    names_ok = recording.eeg_channel_names == expected_order
    lead_in_s = marker_times(recording, "fixation")[0] if counts["fixation"] else float("nan")
    labels_ok = (counts["rest"] == 1 and counts["flexion"] > 0 and counts["extension"] > 0
                 and counts["pause_noise"] <= counts["flexion"] + counts["extension"])
    eeg_sd_uv = float(np.median(recording.eeg_uv.std(axis=1)))
    criteria = [("REQ-M1-07", "sites by name (config order); 32-electrode biceps grid averaged to 1 channel; no "
                 "triceps; flexion / extension labelled; rest = lead-in only, fixation and pause flagged "
                 "(Sponsor decision, step a)",
                 f"{len(recording.eeg_channel_names)} of 16 sites, config order: {names_ok}, missing "
                 f"{recording.missing_eeg_channel_names or 'none'}; EMG {recording.emg_channel_names} at "
                 f"{recording.emg_sampling_rate_hz:g} Hz; rest {counts['rest']} (lead-in {lead_in_s:.1f} s), fixation "
                 f"{counts['fixation']}, flexion {counts['flexion']}, extension {counts['extension']}, pause_noise "
                 f"{counts['pause_noise']}; EEG median SD {eeg_sd_uv:.1f} µV",
                 verdict(names_ok and recording.emg_channel_names == ["biceps"] and labels_ok))]
    # D4: the same channels straight from the csv files, located by exact match of the first loaded samples.
    subject_folder = DEFAULT_BIOMED_SPC_ROOT / BIOMED_SUBJECT
    eeg_path = subject_folder / f"{BIOMED_SUBJECT}_EEG_{BIOMED_RUN:02d}.csv"
    emg_path = subject_folder / f"{BIOMED_SUBJECT}_EMG_{BIOMED_RUN:02d}.csv"
    with eeg_path.open(encoding="utf-8") as eeg_file:
        eeg_header = eeg_file.readline().strip().split(",")
    with emg_path.open(encoding="utf-8") as emg_file:
        emg_header = emg_file.readline().strip().split(",")
    c3_file_all = np.loadtxt(eeg_path, delimiter=",", skiprows=1, usecols=[eeg_header.index("C3")])
    grid_columns = [emg_header.index(f"EMG{i}") for i in range(1, 33)]
    biceps_file_all = np.loadtxt(emg_path, delimiter=",", skiprows=1, usecols=grid_columns).mean(axis=1)
    c3_index = recording.eeg_channel_names.index("C3")
    c3_start = _locate(c3_file_all, recording.eeg_uv[c3_index, :50])
    biceps_start = _locate(biceps_file_all, recording.emg_uv[0, :50])
    pairs = [("C3 (csv column 'C3', µV per the data dictionary)", "µV", 250.0, c3_file_all[c3_start:c3_start + 500],
              recording.eeg_uv[c3_index, :500]),
             ("biceps (mean of csv columns EMG1-32)", "file units", 2000.0,
              biceps_file_all[biceps_start:biceps_start + 4000], recording.emg_uv[0, :4000])]
    d4_diff = max(np.max(np.abs(a - b)) for _, _, _, a, b in pairs)
    criteria.append(("REQ-M1-09 (loader part)", "loader changes no sample (file vs SessionRecording)",
                     f"max |difference| {d4_diff:.3g} over 500 EEG + 4000 EMG samples (first loaded row = file row "
                     f"{c3_start} EEG / {biceps_start} EMG: the alignment crop)", verdict(d4_diff == 0)))
    # Replay at the dataset's native rates (250 / 2000 Hz).
    slice_start = float(np.floor(marker_times(recording, "flexion")[0] - 5.0))
    replay_slice = slice_recording(recording, slice_start, slice_start + BIOMED_REPLAY_LENGTH_S)
    replay = replay_and_measure(replay_slice, session_config)
    max_offsets = {name: int(np.max(np.abs(values))) for name, values in replay["offsets"].items()}
    replay_ok = (replay["labels_equal"] and replay["eeg_equal"] and replay["emg_equal"]
                 and max(max_offsets.values(), default=99) <= 1)
    criteria.append(("REQ-M1-08 / -09", "replay at native 250 / 2000 Hz: same samples, markers within 1 sample",
                     f"{replay['marker_count']} markers over {BIOMED_REPLAY_LENGTH_S:.0f} s; samples identical: EEG "
                     f"{replay['eeg_equal']}, EMG {replay['emg_equal']}; labels identical: {replay['labels_equal']}; "
                     f"max offset EEG {max_offsets.get('EEG')}, EMG {max_offsets.get('EMG')} sample", verdict(replay_ok)))
    evaluate_dataset(recording, session_config, f"Biomed_SPC {BIOMED_SUBJECT} run {BIOMED_RUN:02d}", criteria, pairs,
                     "1 rest marker = the lead-in (Sponsor decision); fixation and pause_noise are not rest",
                     "the 2 s fixation before the cue (-1.5 to -0.25 s; display only, not used as rest)",
                     replay=replay, replay_slice=replay_slice)
    return criteria


def _locate(full_signal, first_samples):
    """Index where first_samples starts inside full_signal (exact match)."""
    for start in np.flatnonzero(full_signal == first_samples[0]):
        if np.array_equal(full_signal[start:start + first_samples.size], first_samples):
            return int(start)
    raise ValueError("loaded samples not found in the file")


def main():
    """Run the three evaluations and print every criterion with its verdict."""
    sys.stdout.reconfigure(encoding="utf-8")
    session_config = load_session_config()
    simulator_config = load_simulator_config()
    all_criteria = [("simulator", row) for row in evaluate_simulator(session_config, simulator_config)]
    all_criteria += [("kueper", row) for row in evaluate_kueper(session_config)]
    all_criteria += [("biomed_spc", row) for row in evaluate_biomed(session_config)]
    for source, (requirement, _criterion, measured, result) in all_criteria:
        print(f"[{result:7}] {source:10} {requirement}: {measured}")


if __name__ == "__main__":
    main()
