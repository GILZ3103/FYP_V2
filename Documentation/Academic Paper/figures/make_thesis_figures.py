"""Figures 4.1 to 4.9 of the thesis, made from the pipeline's own functions. No number is typed by hand.

Run from the repository root:
    .venv/Scripts/python.exe "Documentation/Academic Paper/figures/make_thesis_figures.py" signals c3 blink simulator draw
Each measuring part saves its numbers in figures/data/; "draw" only reads those files. Parts can run at the same time.
The live (past samples only) filters are used everywhere, as in the running system; the M2 report used offline ones.
"""

import json
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = HERE / "data"
SIMULATOR_CHECK = ROOT / "source_code/datasets/results/01_data/simulator_check"
sys.path[:0] = [str(ROOT), str(SIMULATOR_CHECK)]
import source_code.evaluation.prefilter_checks as checks  # noqa: E402
from source_code.common.config_loader import load_session_config  # noqa: E402
from source_code.datasets.simulator.simulate_session import simulate_session  # noqa: E402
from source_code.datasets.simulator.simulator_config import load_simulator_config  # noqa: E402
from source_code.eeg.prefilter import eeg_prefilter  # noqa: E402
from source_code.emg.prefilter.emg_prefilter import filter_emg_chunk  # noqa: E402

SETTLING_S = eeg_prefilter.FILTER_SETTLING_DISCARD_S
BLINK_EPOCH_S, BLINK_SEARCH_S = [-0.5, 1.0], (-0.2, 0.8)      # as in the M4 blink check: live filters delay the leftover
SIMULATOR_WORKERS = 2                                         # more would not fit in memory
SCORE_PANELS = ("mu drop in flexion", "mu drop in extension", "movement vs rest", "flexion vs extension",
                "biceps median frequency", "biceps in extension")
INK, GREY, BAND, BLUE, ORANGE = "#1a1a1a", "#6b6b6b", "#d9d9d9", "#2a78d6", "#eb6834"
WIDTH_IN = 5.78                                               # text width of the UKM page


# ── Measuring ─────────────────────────────────────────────────────────────────
def use_live_filters():
    """Make every function of prefilter_checks.py use the live filters instead of the offline ones."""
    def eeg(*args, filter_mode=None):
        return eeg_prefilter.filter_eeg_recording(*args, filter_mode="causal")

    def windows(*args, filter_mode=None):
        return eeg_prefilter.prefilter_eeg_windows(*args, filter_mode="causal")

    checks.filter_eeg_recording, checks.prefilter_eeg_windows = eeg, windows
    checks.filter_emg_recording = lambda *args: filter_emg_chunk(*args)[0]


def spectrum(values, rate_hz):
    settled = values[round(SETTLING_S * rate_hz):]
    return np.array(welch(settled, rate_hz, nperseg=round(2 * rate_hz)))


def measure_signals(config):
    """Simulated session (timeline, spectra, filter numbers) and Biomed_SPC S01 run 01 (before and after)."""
    session = simulate_session(config, load_simulator_config())
    borg = [(m.time_s, int(m.label.split(":")[1])) for m in session.markers if m.label.startswith("borg")]
    out = {"fatigue_time_s": session.fatigue_time_s[::50], "fatigue": session.fatigue_true[::50], "borg": np.array(borg)}
    for label in ("calibration_start", "set_start", "set_end", "recovery_rest_start", "recovery_test_start"):
        out[label] = np.array([m.time_s for m in session.markers if m.label.split(":")[0] == label])
    c3 = config["eeg_channel_names"].index("C3")

    def add_mains(signal_uv, rate_hz):
        phases = np.linspace(0, 2 * np.pi, len(signal_uv), endpoint=False)[:, None]
        time_s = np.arange(signal_uv.shape[1]) / rate_hz
        return signal_uv + checks.MAINS_AMPLITUDE_UV * np.sin(2 * np.pi * config["notch_freq_hz"] * time_s + phases)

    eeg_uv, emg_uv = add_mains(session.eeg_uv, 500), add_mains(session.emg_uv, 1000)
    out["c3_before"], out["c3_after"] = spectrum(eeg_uv[c3], 500), spectrum(checks.filter_eeg_recording(eeg_uv, 500, config)[1][c3], 500)
    out["biceps_before"], out["biceps_after"] = spectrum(emg_uv[0], 1000), spectrum(checks.filter_emg_recording(emg_uv, 1000, config)[0], 1000)

    run = checks.load_biomed_spc_run("S01", config, 1)
    raw_c3, raw_biceps = run.eeg_uv[c3], run.emg_uv[0]
    clean_c3 = checks.filter_eeg_recording(run.eeg_uv, 250, config)[1][c3]
    clean_biceps = checks.filter_emg_recording(run.emg_uv, 2000, config)[0]
    out |= {"run_raw_c3": raw_c3, "run_clean_c3": clean_c3, "run_raw_biceps": raw_biceps, "run_clean_biceps": clean_biceps}
    np.savez_compressed(DATA / "signals.npz", **out)

    numbers = checks.simulator_numbers(session, config)
    lines = [f"{name}: {value}" for name, value in numbers.items() if name != "delay_ms"]
    lines += [f"mains left at {hz} Hz, dB: {checks.mains_leftover_db(hz, config)}" for hz in (50.0, 49.9)]
    lines += [f"{name} S01 run 01 after {SETTLING_S} s: mean {v[round(SETTLING_S * r):].mean():.1f}, SD {v[round(SETTLING_S * r):].std():.2f}"
              for name, v, r in (("raw C3", raw_c3, 250), ("clean C3", clean_c3, 500), ("raw biceps", raw_biceps, 2000),
                                 ("clean biceps", clean_biceps, 2000))]
    return lines + checks.heartbeat_table_by_subject(config)


def measure_c3(config):
    """C3 power around the cue: the curves of plot_c3_power_change, taken from its axes before it saves them."""
    curves = {}

    def keep_lines(figure, *_):
        for panel, axis in enumerate(figure.axes):
            long_lines = [line for line in axis.lines if len(line.get_xdata()) > 100]
            for state, line in zip(("raw", "clean"), long_lines, strict=True):
                curves[f"{panel}_{state}"] = np.array(line.get_data(), float)

    checks.save_figure = keep_lines
    lines = checks.plot_c3_power_change(config, None)
    np.savez_compressed(DATA / "c3.npz", **curves)
    return lines


def measure_blinks(config):
    """Average blink and leftover per site, 9 people, same settings as the M4 blink check."""
    config = {**config, "blink_epoch_s": BLINK_EPOCH_S}
    people = [checks.measure_subject_blinks(subject, config, np.random.default_rng([0, index]), filter_mode="causal",
                                            leak_window_s=BLINK_SEARCH_S)
              for index, subject in enumerate(checks.BIOMED_SUBJECTS)]
    out = {key: np.array([person[key] for person in people]) for key in ("eye", "raw", "after", "ratio", "null_ratio", "site_sd_uv")}
    np.savez_compressed(DATA / "blink.npz", **out)
    leftover_uv = np.median(out["ratio"] * np.abs(out["eye"]).max(axis=1)[:, None], axis=0)
    usual_uv = np.median(out["site_sd_uv"], axis=0)
    lines = [f"{name}: ratio {ratio:.3f}, highest person {top:.3f}, leftover {uv:.1f} uV, usual SD {sd:.1f} uV" for name, ratio, top, uv, sd
             in zip(config["eeg_channel_names"], np.median(out["ratio"], axis=0), out["ratio"].max(axis=0), leftover_uv, usual_uv)]
    return lines + [f"blinks {sum(p['blink_count'] for p in people)}; windows with a blink that the flags drop: "
                    f"{sum(p['flagged_blink_windows'] for p in people)} of {sum(p['blink_windows'] for p in people)}"]


def measure_simulator(_):
    """Simulated against real unseen people: same people, seeds and functions as check_project_simulator.py."""
    import check_project_simulator as project
    trial, lines, out, scores = project.trial, [], {}, []
    with ProcessPoolExecutor(SIMULATOR_WORKERS) as pool, tempfile.TemporaryDirectory() as folder:
        people = trial.measured_once(pool, trial.real_person, sum(trial.GROUPS, ()))
        kueper = trial.measured_once(pool, trial.kueper_person, sum(trial.KUEPER_GROUPS, ()))
        names = people["S01"]["names"]
        for test in (0, 1):
            model_file = Path(folder) / f"half_{test}.npz"
            project.save_simulator_model(project.fit_simulator_model(
                {s: people[s] for s in trial.GROUPS[test]}, {s: kueper[s] for s in trial.KUEPER_GROUPS[test]},
                project.load_simulator_config()), model_file)
            jobs = [(5000 + 100 * test + i, str(model_file), names) for i in range(project.PEOPLE_PER_TEST)]
            groups = {"real": [people[s] for s in trial.GROUPS[1 - test]], "new": list(pool.map(project.measured_person, jobs))}
            result, envelopes = trial.compare(groups, [kueper[s] for s in trial.KUEPER_GROUPS[1 - test]],
                                              [people[s] for s in trial.GROUPS[test]], names, lines.append)
            scores.append({name.split("\n")[0]: {k: list(map(float, v)) for k, v in by_key.items()} for name, by_key in result.items()})
            if test == 0:
                out |= {f"mu_{key}": 100 * (np.array([trial.smooth(p["ratio"]["mu", "flexion"]) for p in members]) - 1)
                        for key, members in groups.items()}
                out |= {f"emg_{key}_{muscle}_{label}": np.array(curves) for (key, muscle, label), curves in envelopes.items()}
    np.savez_compressed(DATA / "simulator.npz", time_s=trial.T, emg_time_s=trial.T_ENV, names=np.array(names),
                        scores=json.dumps(scores), **out)
    stored = (SIMULATOR_CHECK / "project_simulator/summary.txt").read_text(encoding="utf-8").splitlines()
    missing = [line for line in lines if line not in stored]
    return [f"lines identical to project_simulator/summary.txt: {len(lines) - len(missing)} of {len(lines)}"] + missing


# ── Drawing ───────────────────────────────────────────────────────────────────
def save(figure, number, name):
    figure.savefig(HERE / f"Figure_4_{number}_{name}.png", dpi=300)
    plt.close(figure)


def cue_lines(axis):
    axis.axvline(0, color=INK, lw=0.8, ls="--")
    axis.axvline(3, color=INK, lw=0.8, ls=":")


def draw_timeline(d, config):
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(WIDTH_IN, 3.9), sharex=True, height_ratios=(2, 1), layout="constrained")
    minutes, end = d["fatigue_time_s"] / 60, d["fatigue_time_s"][-1]
    sets = d["set_start"][: len(d["borg"])], d["set_end"][: len(d["borg"])]
    spans = [(0, d["calibration_start"][0], "#e4e4e4"), (d["calibration_start"][0], sets[0][0], "#d5efe6")]
    spans += [(a, b, "#fbdccd") for a, b in zip(*sets)] + [(a, b, "#d6e5f7") for a, b in zip(d["recovery_rest_start"], d["recovery_test_start"])]
    for a, b, colour in spans:
        top.axvspan(a / 60, b / 60, color=colour, lw=0)
    for text, middle in (("rest", d["calibration_start"][0] / 2), ("calibration", (d["calibration_start"][0] + sets[0][0]) / 2),
                         ("fatigue sets", (sets[0][0] + sets[1][-1]) / 2), ("recovery", (sets[1][-1] + end) / 2)):
        top.text(middle / 60, 1.03, text, ha="center", va="bottom", transform=top.get_xaxis_transform())
    top.plot(minutes, d["fatigue"], color=INK, lw=1.8)
    for key, text in (("level_cutoff_low", "low / moderate"), ("level_cutoff_high", "moderate / high")):
        top.axhline(config[key], color=GREY, lw=0.8, ls=":")
        top.text(0.15, config[key] + 0.015, text, color=GREY, va="bottom")
    top.set(ylabel="Fatigue (0–1)", ylim=(0, 1))
    bottom.plot(d["borg"][:, 0] / 60, d["borg"][:, 1], "o", color=ORANGE, ms=6, mec="white")
    bottom.axhline(config["borg_stop_rating"], color=INK, lw=0.9, ls="--")
    bottom.text(0.15, config["borg_stop_rating"] + 0.2, f"stop at {config['borg_stop_rating']}", va="bottom")
    bottom.set(ylabel="Borg rating", ylim=(0, 10.9), xlabel="Time (min)", xlim=(0, end / 60), yticks=(0, 5, 10))
    save(figure, 1, "fatigue_timeline")


def draw_sites(d):
    rows, columns = {"FC": 0, "C": 1, "CP": 2}, {c: i for i, c in enumerate("531z246")}
    figure, axes = plt.subplots(3, 7, figsize=(WIDTH_IN, 4.5), sharex=True, sharey=True, layout="constrained")
    for axis in axes.flat:
        axis.axis("off")
    for i, site in enumerate(d["names"]):
        axis, real = axes[rows[site[:-1]], columns[site[-1]]], d["mu_real"][:, i]
        axis.axis("on")
        axis.fill_between(d["time_s"], real.min(0), real.max(0), color=BAND, lw=0, label="real, range of 4 people")
        axis.plot(d["time_s"], np.median(real, 0), color=INK, lw=1.3, label="real, median")
        axis.plot(d["time_s"], np.median(d["mu_new"][:, i], 0), color=BLUE, lw=1.3, label="simulated, median of 32 people")
        axis.axhline(0, color=GREY, lw=0.5)
        cue_lines(axis)
        axis.set_title(site, pad=3)
        axis.set(xlim=(-1.5, 4.5), ylim=(-100, 100), xticks=(0, 3), yticks=(-100, 0, 100))
        axis.tick_params(labelbottom=site.startswith("CP") or site in ("C5", "C6"), labelleft=site in ("FC3", "C5", "CP3"))
    figure.legend(*axis.get_legend_handles_labels(), loc="outside upper center", ncols=3, frameon=False, columnspacing=1, handlelength=1.4)
    figure.supxlabel("Time from the cue (s)", fontsize=10)
    figure.supylabel("Change in mu power (%)", fontsize=10)
    save(figure, 2, "simulated_eeg_16_sites")


def draw_muscles(d):
    figure, axes = plt.subplots(2, 2, figsize=(WIDTH_IN, 4.6), sharex=True, sharey=True, layout="constrained")
    for axis, (muscle, label) in zip(axes.flat, [(m, l) for m in ("biceps", "triceps") for l in ("flexion", "extension")]):
        real, new = (d[f"emg_{key}_{muscle}_{label}"] for key in ("real", "new"))
        axis.fill_between(d["emg_time_s"], real.min(0), real.max(0), color=BAND, lw=0, label="real, range of 4 people")
        axis.plot(d["emg_time_s"], np.median(real, 0), color=INK, lw=1.6, label="real, median")
        axis.plot(d["emg_time_s"], np.median(new, 0), color=BLUE, lw=1.6, label="simulated, median of 32 people")
        cue_lines(axis)
        axis.set_yscale("log")
        axis.set_title(f"{muscle.capitalize()}, {label}", loc="left")
        axis.set(xlim=(-1.5, 4.5), ylim=(0.3, 20))
        axis.set_yticks([0.5, 1, 2, 5, 10], ["0.5", "1", "2", "5", "10"])
        axis.minorticks_off()
    figure.legend(*axis.get_legend_handles_labels(), loc="outside upper center", ncols=3, frameon=False, columnspacing=1, handlelength=1.4)
    figure.supxlabel("Time from the cue (s)", fontsize=10)
    figure.supylabel("EMG level (times the level before the cue)", fontsize=10)
    save(figure, 3, "simulated_emg")


def draw_scores(d):
    tests = json.loads(str(d["scores"]))
    titles = ("Mu change,\nflexion (%)", "Mu change,\nextension (%)", "Movement against\nrest, accuracy (%)",
              "Flexion against\nextension, accuracy (%)", "Biceps median\nfrequency (Hz)", "Biceps in extension\n(% of flexion)")
    figure, axes = plt.subplots(2, 3, figsize=(WIDTH_IN, 4.8), layout="constrained")
    for axis, name, title in zip(axes.flat, SCORE_PANELS, titles):
        for x, (test, key, colour) in zip((0, 1, 2.6, 3.6), [(t, k, c) for t in (0, 1) for k, c in (("real", INK), ("new", BLUE))]):
            v = np.array(tests[test][name][key])
            axis.scatter(x + np.linspace(-0.25, 0.25, len(v)), v, color=colour, s=22 if key == "real" else 8, ec="white", lw=0.4,
                         label=("real people" if key == "real" else "simulated people") if test == 0 else None)
            axis.hlines(np.median(v), x - 0.4, x + 0.4, color=colour, lw=2)
        if "accuracy" in title:
            axis.axhline(50, color=GREY, lw=0.8, ls=":")
        axis.set_xticks([0.5, 3.1], ["test 1", "test 2"])
        axis.set_title(title, loc="left")
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=2, frameon=False)
    save(figure, 4, "simulator_scores")


def draw_spectrum(d, config):
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH_IN, 2.9), layout="constrained")
    for axis, name, title, band, limit in ((axes[0], "c3", "EEG, C3", config["eeg_bandpass_freq_hz"], 60),
                                           (axes[1], "biceps", "EMG, biceps", config["emg_bandpass_freq_hz"], 500)):
        axis.axvspan(*band, color="#ececec", lw=0)
        axis.semilogy(d[f"{name}_before"][0][1:], d[f"{name}_before"][1][1:], color=GREY, lw=1.6, label="before")
        axis.semilogy(d[f"{name}_after"][0][1:], d[f"{name}_after"][1][1:], color=BLUE, lw=1.2, label="after")
        axis.set(xlim=(0, limit), ylim=(1e-6, 1e3), xlabel="Frequency (Hz)")
        axis.set_title(title, loc="left")
    axes[0].set_ylabel("Power density (µV²/Hz)")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=2, frameon=False)
    save(figure, 5, "spectrum")


def draw_before_after(d):
    figure, axes = plt.subplots(2, 2, figsize=(WIDTH_IN, 3.9), sharex=True, layout="constrained")
    for axis, key, rate_hz, title, unit, colour in (
            (axes[0, 0], "run_raw_c3", 250, "EEG at C3, before", "µV", INK), (axes[0, 1], "run_clean_c3", 500, "EEG at C3, after", "µV", INK),
            (axes[1, 0], "run_raw_biceps", 2000, "Biceps EMG, before", "Recorded units", BLUE),
            (axes[1, 1], "run_clean_biceps", 2000, "Biceps EMG, after", "Recorded units", BLUE)):
        first = round(SETTLING_S * rate_hz)
        axis.plot(np.arange(first, d[key].size) / rate_hz, d[key][first:], color=colour, lw=0.3)
        axis.set_title(title, loc="left")
        axis.set_ylabel(unit)
    for axis in axes[1]:
        axis.set_xlabel("Time (s)")
    save(figure, 6, "before_after_real_recording")


def draw_blink(d, config):
    worst = int(np.median(d["ratio"], 0).argmax())
    figure, axes = plt.subplots(1, 3, figsize=(WIDTH_IN, 2.7), layout="constrained")
    limit = 1.1 * np.abs(d["raw"].mean(0)).max()
    for axis, key, title in zip(axes, ("eye", "raw", "after"), ("(a) Eye signal", "(b) EEG, before", "(c) EEG, after")):
        curves = np.atleast_2d(d[key].mean(0))
        time_s = np.linspace(*BLINK_EPOCH_S, curves.shape[1], endpoint=False)
        axis.plot(time_s, curves.T, color=INK if key == "eye" else GREY, lw=1.5 if key == "eye" else 0.6)
        if key != "eye":
            axis.plot(time_s, curves[worst], color=ORANGE, lw=1.6)
            axis.set_ylim(-limit, limit)
            axis.text(0.97, 0.05, config["eeg_channel_names"][worst] + " in orange", ha="right", transform=axis.transAxes)
        axis.set_title(title, loc="left")
        axis.set(xlim=(-0.5, 0.75), xticks=(-0.5, 0, 0.5))
    axes[0].set_ylabel("Amplitude (µV)")
    figure.supxlabel("Time from the blink peak (s)", fontsize=10)
    save(figure, 7, "average_blink")

    figure, axis = plt.subplots(figsize=(WIDTH_IN, 3.1), layout="constrained")
    sites = np.arange(16)
    axis.plot(np.tile(sites, len(d["ratio"])), d["ratio"].ravel(), "o", color=GREY, alpha=0.5, ms=3.5, mew=0, label="one person")
    axis.plot(sites, np.median(d["ratio"], 0), "o", color=BLUE, ms=7, mec="white", label="median")
    axis.axhline(config["blink_leak_max_ratio"], color=INK, ls="--", lw=1, label="limit")
    axis.set_xticks(sites, config["eeg_channel_names"], rotation=90)
    axis.set(ylim=(0, 0.11), ylabel="Leftover blink ÷ blink at the eye")
    figure.legend(*axis.get_legend_handles_labels(), loc="outside upper center", ncols=3, frameon=False)
    save(figure, 8, "leftover_blink_per_site")


def draw_c3(d):
    figure, axes = plt.subplots(2, 2, figsize=(WIDTH_IN, 4.4), sharex=True, sharey=True, layout="constrained")
    titles = ("Mu, flexion", "Mu, extension", "Beta, flexion", "Beta, extension")
    for panel, (axis, title) in enumerate(zip(axes.flat, titles)):
        axis.axvspan(*checks.MOVEMENT_WINDOW_S, color="#ececec", lw=0)
        axis.plot(*d[f"{panel}_raw"], color=GREY, lw=1.6, label="before filtering")
        axis.plot(*d[f"{panel}_clean"], color=BLUE, lw=1.6, label="after filtering")
        axis.axhline(0, color=INK, lw=0.6)
        axis.axvline(0, color=INK, lw=0.8, ls="--")
        axis.set_title(title, loc="left")
        axis.set(xlim=(-2, 3))
    figure.legend(*axis.get_legend_handles_labels(), loc="outside upper center", ncols=2, frameon=False)
    figure.supxlabel("Time from the cue (s)", fontsize=10)
    figure.supylabel("Change in power at C3 (%)", fontsize=10)
    save(figure, 9, "c3_power_change")


def draw(config):
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10, "legend.fontsize": 10,
                         "xtick.labelsize": 10, "ytick.labelsize": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "mathtext.fontset": "stix", "agg.path.chunksize": 20000})
    signals, blink, simulator = (np.load(DATA / f"{name}.npz") for name in ("signals", "blink", "simulator"))
    draw_timeline(signals, config)
    draw_sites(simulator)
    draw_muscles(simulator)
    draw_scores(simulator)
    draw_spectrum(signals, config)
    draw_before_after(signals)
    draw_blink(blink, config)
    draw_c3(np.load(DATA / "c3.npz"))


def main(parts):
    sys.stdout.reconfigure(encoding="utf-8")
    DATA.mkdir(exist_ok=True)
    config = load_session_config()
    use_live_filters()
    measure = {"signals": measure_signals, "c3": measure_c3, "blink": measure_blinks, "simulator": measure_simulator}
    for part in parts:
        if part == "draw":
            draw(config)
        else:
            lines = measure[part](config)
            (DATA / f"{part}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            print(f"== {part}", *lines, sep="\n")


if __name__ == "__main__":
    main(sys.argv[1:] or ["signals", "c3", "blink", "simulator", "draw"])
