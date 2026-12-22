"""RECORD (2026-12-22): checks the OLD simulator; check out commit 6287f87 to rerun.

Development check: does the simulator behave like the real recordings? Same measurement on both.

Run: .venv/Scripts/python.exe source_code/datasets/results/01_data/simulator_check/check_simulator_vs_real.py
Reads the simulator (config defaults), Biomed_SPC (runs without SMR modulation) and Kueper (first 3 runs per subject).
Writes PNGs and summary.txt beside this file. Changes no project code or settings.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[4]))
from source_code.common.config_loader import load_session_config  # noqa: E402
from source_code.datasets.biomed_spc_loader import load_biomed_spc_run  # noqa: E402
from source_code.datasets.kueper_loader import DEFAULT_KUEPER_ROOT, list_kueper_runs, load_kueper_subject  # noqa: E402
from source_code.datasets.simulator.simulate_session import simulate_session  # noqa: E402
from source_code.datasets.simulator.simulator_config import load_simulator_config  # noqa: E402

BANDS_HZ = {"mu": (8, 12), "beta": (16, 24)}
PRE_S, POST_S = 1.75, 4.5                       # epoch around the cue
BASELINE_S, MOVE_S = (-1.5, -0.25), (0.5, 2.5)  # before the cue / during the 3 s cue
COLOURS = {"flexion": "#257de0", "extension": "#f47230"}
NO_SMR_RUNS = (1, 3, 5, 8, 10, 12, 14, 15)


def bandpass(signal, band_hz, fs_hz):
    return sosfiltfilt(butter(4, band_hz, btype="bandpass", fs=fs_hz, output="sos"), signal, axis=-1)


def cue_times(recording, label, duration_s=3.0):
    """Cues of `label` lasting `duration_s` (simulator: calibration trials only, where F = 0)."""
    markers = recording.markers
    return [m.time_s for i, m in enumerate(markers[:-1])
            if m.label == label and abs(markers[i + 1].time_s - m.time_s - duration_s) < 0.1]


def power_epochs(recording, label, band_hz):
    """List of sites x time band power, one per trial (common average reference, Hilbert)."""
    fs_hz = recording.eeg_sampling_rate_hz
    eeg_uv = recording.eeg_uv - recording.eeg_uv.mean(axis=1, keepdims=True)
    eeg_uv = eeg_uv - eeg_uv.mean(axis=0, keepdims=True)
    power = np.abs(hilbert(bandpass(eeg_uv, band_hz, fs_hz), axis=-1)) ** 2
    pre, post = round(PRE_S * fs_hz), round(POST_S * fs_hz)
    starts = [round(t * fs_hz) for t in cue_times(recording, label)]
    return [power[:, s - pre:s + post] for s in starts if s >= pre and s + post <= power.shape[1]]


def erd_percent(epochs, fs_hz):
    """sites x time % change; mean power over trials, against the baseline of that mean."""
    mean_power = np.mean(epochs, axis=0)
    t = np.arange(mean_power.shape[1]) / fs_hz - PRE_S
    baseline = mean_power[:, (t >= BASELINE_S[0]) & (t < BASELINE_S[1])].mean(axis=1, keepdims=True)
    return t, 100 * (mean_power / baseline - 1)


def smooth(x, fs_hz, width_s=0.25):
    n = round(width_s * fs_hz)
    return np.convolve(x, np.ones(n) / n, mode="same")


def neighbour_correlation(recording):
    """Median correlation (4-40 Hz, before re-referencing) of adjacent sites: volume conduction."""
    names = recording.eeg_channel_names
    x = bandpass(recording.eeg_uv - recording.eeg_uv.mean(axis=1, keepdims=True), (4, 40),
                 recording.eeg_sampling_rate_hz)
    r = np.corrcoef(x)
    pairs = [("C3", "C1"), ("C1", "Cz"), ("Cz", "C2"), ("C2", "C4"), ("FC3", "C3"), ("C3", "CP3"), ("C5", "C3")]
    return float(np.median([r[names.index(a), names.index(b)] for a, b in pairs if a in names and b in names]))


def trial_rms(recording, label):
    """trials x (biceps, triceps) RMS from each `label` marker to the next marker, 20-450 Hz."""
    fs_hz = recording.emg_sampling_rate_hz
    emg_uv = bandpass(recording.emg_uv, (20, 450), fs_hz)
    rows = [recording.emg_channel_names.index(c) for c in ("biceps", "triceps")]
    out = []
    for i, m in enumerate(recording.markers[:-1]):
        if m.label == label:
            segment = emg_uv[rows, round(m.time_s * fs_hz):round(recording.markers[i + 1].time_s * fs_hz)]
            out.append(np.sqrt(np.mean(segment ** 2, axis=1)))
    return np.array(out).reshape(-1, 2)


def plot_all_sites(name, title, mu_curves, t, sites, fs_hz):
    rows, cols = {"FC": 0, "C": 1, "CP": 2}, {c: i for i, c in enumerate("531z246")}
    figure, axes = plt.subplots(3, 7, figsize=(17, 7), sharex=True, sharey=True)
    used = {s: axes[rows[s[:-1]], cols[s[-1]]] for s in sites}
    for axis in axes.flat:
        axis.set_visible(axis in used.values())
    for site, axis in used.items():
        for label, colour in COLOURS.items():
            axis.plot(t, smooth(mu_curves[label][sites.index(site)], fs_hz), color=colour, lw=2, label=label)
        axis.axhline(0, color="#666666", lw=0.8)
        axis.axvline(0, color="#191919", lw=0.8, ls="--")
        axis.axvline(3, color="#191919", lw=0.8, ls=":")
        axis.set_title(site, fontsize=10)
        axis.set(xlim=(-1.5, 4.2), ylim=(-100, 100))
        axis.tick_params(labelbottom=True, labelleft=True, labelsize=8)
        axis.spines[["top", "right"]].set_visible(False)
    used["Cz"].legend(frameon=False, fontsize=8)
    figure.suptitle(f"Mu (8-12 Hz) power at every site, trial average ({title})\n"
                    "dashed = cue, dotted = cue end; below 0 = the EEG drop (ERD)", fontsize=12)
    figure.supxlabel("time from cue (s)")
    figure.supylabel("mu power change (%)")
    figure.tight_layout()
    figure.savefig(HERE / f"E1_all_sites_mu_{name}.png", dpi=110)
    plt.close(figure)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    session = load_session_config()
    lines = []

    def say(text):
        print(text, flush=True)
        lines.append(text)

    # Step 1: simulator EEG.
    sim = simulate_session(session, load_simulator_config())
    names, fs_sim = sim.eeg_channel_names, sim.eeg_sampling_rate_hz
    keys = [(band, label) for band in BANDS_HZ for label in COLOURS]
    sim_erd = {}
    for band, label in keys:
        epochs = power_epochs(sim, label, BANDS_HZ[band])
        t_sim, sim_erd[band, label] = erd_percent(epochs, fs_sim)
        say(f"simulator {band} {label}: {len(epochs)} trials")

    # Step 2: real EEG, one curve per subject, then the median over subjects.
    per_subject, correlations = {key: [] for key in keys}, []
    for subject in [f"S0{i}" for i in range(1, 10)]:
        pooled = {key: [] for key in keys}
        for run in NO_SMR_RUNS:
            try:
                recording = load_biomed_spc_run(subject, session, run)
            except (ValueError, FileNotFoundError) as error:
                say(f"SKIPPED Biomed_SPC {subject} run {run}: {error}")
                continue
            names_real, fs_real = recording.eeg_channel_names, recording.eeg_sampling_rate_hz
            correlations.append(neighbour_correlation(recording))
            for band, label in keys:
                pooled[band, label] += power_epochs(recording, label, BANDS_HZ[band])
        for key, epochs in pooled.items():
            totals = np.array([e.mean() for e in epochs])
            kept = [e for e, total in zip(epochs, totals) if total < 5 * np.median(totals)]   # drop artefact trials
            t_real, curve = erd_percent(kept, fs_real)
            per_subject[key].append(curve)
        say(f"Biomed_SPC {subject}: {len(epochs)} extension trials, {len(kept)} kept (beta)")
    real_erd = {key: np.median(curves, axis=0) for key, curves in per_subject.items()}

    # Step 3: numbers side by side.
    move_sim = (t_sim >= MOVE_S[0]) & (t_sim < MOVE_S[1])
    move_real = (t_real >= MOVE_S[0]) & (t_real < MOVE_S[1])
    for key in keys:
        subject_c3 = [c[names_real.index("C3"), move_real].mean() for c in per_subject[key]]
        say(f"C3 {key[0]} {key[1]}: simulator {sim_erd[key][names.index('C3'), move_sim].mean():.0f} % | Biomed_SPC "
            f"median {np.median(subject_c3):.0f} %, per subject {np.round(subject_c3).astype(int).tolist()}")
    say(f"adjacent-site correlation 4-40 Hz: simulator {neighbour_correlation(sim):.2f} | "
        f"Biomed_SPC median {np.median(correlations):.2f}")
    for name, erd, sites, mask in (("simulator", sim_erd, names, move_sim),
                                   ("Biomed_SPC", real_erd, names_real, move_real)):
        for band in BANDS_HZ:
            by_label = {label: erd[band, label][:, mask].mean(axis=1) for label in COLOURS}
            say(f"{name} {band}: mean |flexion - extension| over sites = "
                f"{np.mean(np.abs(by_label['flexion'] - by_label['extension'])):.0f} points")
            for label, values in by_label.items():
                say(f"   {label:9s} " + " ".join(f"{s}:{v:.0f}" for s, v in zip(sites, values)))
    plot_all_sites("simulator", "simulator, calibration trials", {k: sim_erd["mu", k] for k in COLOURS},
                   t_sim, names, fs_sim)
    plot_all_sites("biomed_spc", "real: Biomed_SPC, median of 9 subjects", {k: real_erd["mu", k] for k in COLOURS},
                   t_real, names_real, fs_real)

    # Step 4: EMG, simulator against Kueper (the only real set with both muscles).
    say("EMG RMS 20-450 Hz, median over trials, biceps / triceps (uV)")
    emg = {"simulator": {label: np.median(trial_rms(sim, label), axis=0) for label in COLOURS}}
    for subject in sorted(p.name for p in (DEFAULT_KUEPER_ROOT / "EMG").iterdir() if p.is_dir()):
        pooled = {label: [] for label in COLOURS}
        for run in list_kueper_runs(subject)[:3]:
            try:
                recording = load_kueper_subject(subject, session, run)
            except (ValueError, FileNotFoundError) as error:
                say(f"SKIPPED Kueper {subject} {run}: {error}")
                continue
            for label in COLOURS:
                pooled[label].append(trial_rms(recording, label))
        if pooled["flexion"]:
            emg[subject] = {label: np.median(np.vstack(v), axis=0) for label, v in pooled.items()}
    for name, values in emg.items():
        f, e = values["flexion"], values["extension"]
        say(f"{name:10s} flexion {f[0]:6.1f} / {f[1]:6.1f}   extension {e[0]:6.1f} / {e[1]:6.1f}   "
            f"triceps flexion:extension {100 * f[1] / e[1]:.0f} %, biceps extension:flexion {100 * e[0] / f[0]:.0f} %")
    (HERE / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
