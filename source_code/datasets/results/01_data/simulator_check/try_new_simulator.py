"""FROZEN TRIAL (2026-12-22): a simulator fitted to real people, compared with the old simulator and unseen real people.

The method now lives in source_code/datasets/simulator/; check_project_simulator.py tests that code with the measuring
and plotting functions below. "Current"/"old" here = the simulator of commit 6287f87; check out that commit to rerun main().

Run: .venv/Scripts/python.exe source_code/datasets/results/01_data/simulator_check/try_new_simulator.py
The project simulator and its settings are not touched. Writes N*.png and summary_new_simulator.txt beside this file.

Fair test, both ways: test 1 fits on group 1 and is compared with group 2; test 2 swaps them.
  EEG and biceps pulses: Biomed_SPC (runs without SMR modulation).
  Triceps pulses, biceps level in uV and both spectra: Kueper (standing, arm in an orthosis; the only real triceps).
"""

import hashlib
import inspect
import pickle
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import eigh
from scipy.signal import butter, filtfilt, find_peaks, hilbert, iirnotch, sosfiltfilt, welch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[4]))
from source_code.common.config_loader import load_session_config  # noqa: E402
from source_code.datasets.biomed_spc_loader import load_biomed_spc_run  # noqa: E402
from source_code.datasets.kueper_loader import list_kueper_runs, load_kueper_subject  # noqa: E402
from source_code.datasets.simulator.eeg_simulator import simulate_eeg  # noqa: E402
from source_code.datasets.simulator.emg_simulator import simulate_emg  # noqa: E402
from source_code.datasets.simulator.fatigue_curve import ProtocolPhase  # noqa: E402
from source_code.datasets.simulator.simulator_config import load_simulator_config  # noqa: E402

CACHE = Path(tempfile.gettempdir()) / "fyp_simulator_check"
GROUPS = ("S01", "S03", "S05", "S07", "S09"), ("S02", "S04", "S06", "S08")
KUEPER_GROUPS = ("AA56D", "AJ05D", "AW59D", "BS34D"), ("AC17D", "AQ59D", "AY63D", "BY74D")
NO_SMR_RUNS = (1, 3, 5, 8, 10, 12, 14, 15)
LABELS = ("flexion", "extension")
BANDS_HZ = {"mu": (8, 12), "beta": (16, 24)}
SHAPED_BANDS_HZ = {"mu": (7, 13), "beta": (14, 30)}   # what the new simulator scales during movement
FS, FS_EMG = 250, 1000
PRE, POST = 1.5, 4.5                                  # epoch around the cue, s
T = np.arange(round((PRE + POST) * FS)) / FS - PRE
T_ENV = np.arange(round((PRE + POST) * 20)) / 20 - PRE   # 50 ms EMG envelope
BASE, MOVE = (T < -0.25), (T >= 0.5) & (T < 2.5)
BIN = 50                                              # samples per 0.2 s step of the rhythm level
OLD_PEOPLE, SIM_PEOPLE, SIM_TRIALS = 8, 32, 104       # people differ so much that the median of 8 is mostly luck
INK, OLD, NEW = "#191919", "#f47230", "#257de0"


# ── Shared measurements (identical for real, current and new) ────────────────────────────────────────
def bandpass(x, band_hz, fs):
    return sosfiltfilt(butter(4, band_hz, btype="bandpass", fs=fs, output="sos"), x, axis=-1)


def cut(x, cues, fs):
    """Epochs from PRE before to POST after each cue; cues too close to an end are left out."""
    n_pre, n = round(PRE * fs), round((PRE + POST) * fs)
    starts = [round(t * fs) - n_pre for t in cues]
    return [x[..., s:s + n] for s in starts if s >= 0 and s + n <= x.shape[-1]]


def envelope(emg_uv, fs):
    """50 ms EMG envelope (median of |x|, scaled to match the RMS of noise)."""
    x, n = np.abs(bandpass(emg_uv, (20, 450), fs)), round(fs * 0.05)
    return np.median(x[:len(x) // n * n].reshape(-1, n), axis=1) * 1.4826


def heartbeats_s(emg_uv, fs):
    """Times of heartbeat spikes in the EMG: 8-30 Hz peaks above 5 x the median, at least 0.45 s apart."""
    x, n = np.abs(bandpass(emg_uv, (8, 30), fs)), round(0.02 * fs)
    x = np.convolve(x, np.ones(n) / n, mode="same")
    return find_peaks(x, height=5 * np.median(x), distance=round(0.45 * fs))[0] / fs


def bridge_heartbeats(env, beats_s):
    """Replace about 0.1 s each side of every heartbeat by a straight line (log level). Simulated EMG has no heartbeat,
    but gets the same treatment at 75 beats a minute, so both are measured alike."""
    centres = (np.arange(len(env)) + 0.5) / 20
    keep = np.min(np.abs(centres[:, None] - np.asarray(beats_s)[None]), axis=1) > 0.08 if len(beats_s) else np.ones(len(env), bool)
    return np.exp(np.interp(centres, centres[keep], np.log(env[keep])))


def measure_eeg(recordings):
    """One person's EEG numbers; trials above 5 x the median power are dropped as artefacts.

    ratio[band, label]: sites x time, power of the trial mean / its own baseline (1 = no change).
    logs[band, label]: trials x sites x 0.2 s steps, log power of single trials.
    spread[band]: SD over trials of log epoch power (median site). example[label]: one 4-40 Hz trial.
    """
    pooled, raw_r, car_r = defaultdict(list), [], []
    for eeg_uv, cues in recordings:
        centred = eeg_uv - eeg_uv.mean(axis=1, keepdims=True)
        car = centred - centred.mean(axis=0)
        wide = bandpass(car, (4, 40), FS).astype("f4")
        raw_r.append(np.corrcoef(bandpass(centred, (4, 40), FS)))
        car_r.append(np.corrcoef(wide))
        power = {b: (np.abs(hilbert(bandpass(car, hz, FS), axis=-1)) ** 2).astype("f4") for b, hz in BANDS_HZ.items()}
        for label in LABELS:
            pooled["wide", label] += cut(wide, cues[label], FS)
            for band in BANDS_HZ:
                pooled[band, label] += cut(power[band], cues[label], FS)
    epochs, ratio, spread, logs = {}, {}, defaultdict(list), {}
    for label in LABELS:
        level = np.array([e.var() for e in pooled["wide", label]])
        kept = level < 5 * np.median(level)
        epochs[label] = np.array(pooled["wide", label])[kept]
        for band in BANDS_HZ:
            trials = np.array(pooled[band, label])[kept]
            logs[band, label] = np.log(trials.reshape(len(trials), 16, -1, BIN).mean(axis=3))
            mean_power = trials.mean(axis=0)
            ratio[band, label] = mean_power / mean_power[:, BASE].mean(axis=1, keepdims=True)
            spread[band].append(np.median(np.log(trials.mean(axis=2)).std(axis=0)))
    before, after = (np.concatenate([epochs[l][:, :, w] for l in LABELS]) for w in (T < -0.25, (T >= 1) & (T < 2.25)))
    return dict(example={l: epochs[l][3] for l in LABELS}, ratio=ratio, logs=logs, spread={b: np.mean(v) for b, v in spread.items()},
                move_vs_rest=csp_accuracy(before, after),
                flexion_vs_extension=csp_accuracy(*(epochs[l][:, :, MOVE] for l in LABELS)),
                raw_r=np.median(raw_r, axis=0), car_r=np.median(car_r, axis=0))


def smooth(x, width_s=0.3):
    n = round(width_s * FS)
    padded = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(n, n)], mode="edge")
    return np.apply_along_axis(lambda r: np.convolve(r, np.ones(n) / n, mode="same"), -1, padded)[..., n:-n]


def csp_accuracy(class_a, class_b):
    """Within-person 5-fold accuracy, 8-30 Hz CSP (3 pairs) + LDA. 50 % = chance."""
    n = min(len(class_a), len(class_b))
    # 15 of 16 sites: with the average reference the last one is minus the sum of the others.
    x = bandpass(np.concatenate([class_a[:n], class_b[:n]])[:, :15].astype(float), (8, 30), FS)
    y = np.repeat([0, 1], n)
    cov = np.array([e @ e.T / np.trace(e @ e.T) for e in x])
    hits = []
    for train, test in StratifiedKFold(5).split(x, y):   # no shuffle: test trials are a separate stretch of time
        a, b = (cov[train][y[train] == k].mean(axis=0) for k in (0, 1))
        _, w = eigh(a, a + b)
        w = w[:, [0, 1, 2, -3, -2, -1]]
        f = np.log(np.einsum("ik,nij,jk->nk", w, cov, w))
        hits.append(np.mean(LinearDiscriminantAnalysis().fit(f[train], y[train]).predict(f[test]) == y[test]))
    return 100 * np.mean(hits)


def pulses(trials):
    """Median over single trials of (peak / resting level, width of the main pulse in s, number of pulses).

    trials: trials x 50 ms envelope. A pulse is a stretch above half of the trial's own peak height, 0-4 s after the cue.
    """
    out = []
    for trial in trials:
        level = np.convolve(np.pad(trial, 1, mode="edge"), np.ones(3) / 3, mode="valid") / np.median(trial[T_ENV < -0.25])
        level = level[(T_ENV >= 0) & (T_ENV < 4)]
        edges = np.diff(np.r_[0, (level > 1 + (level.max() - 1) / 2).astype(int), 0])
        starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        if level.max() <= 1:            # the muscle never rose above rest in this trial
            out.append((level.max(), 0, 0))
            continue
        main = np.searchsorted(starts, level.argmax(), side="right") - 1
        out.append((level.max(), (ends[main] - starts[main]) * 0.05, len(starts)))
    return np.median(out, axis=0)


def median_frequency(x, fs):
    f, p = welch(x, fs, nperseg=fs // 2)
    keep = (f >= 20) & (f <= 450)
    c = np.cumsum(p[keep])
    return f[keep][np.searchsorted(c, c[-1] / 2)]


# ── Real recordings (cached: the CSVs are slow to parse) ─────────────────────────────────────────────
def cache_one(job):
    kind, subject, run = job
    path = CACHE / f"{kind}_{subject}_{run}.pkl"
    if path.exists():
        return None
    try:
        load = {"biomed": load_biomed_spc_run, "kueper": load_kueper_subject}[kind]
        r = load(subject, load_session_config(), run)
    except (ValueError, FileNotFoundError) as error:
        return f"SKIPPED {job}: {error}"
    d = dict(emg=r.emg_uv.astype("f4"), fs_emg=r.emg_sampling_rate_hz, markers=[tuple(m) for m in r.markers])
    if kind == "biomed":
        d.update(eeg=r.eeg_uv, fs_eeg=r.eeg_sampling_rate_hz, names=r.eeg_channel_names)
    path.write_bytes(pickle.dumps(d))
    return None


def load_cached(kind, subject):
    return [pickle.loads(p.read_bytes()) for p in sorted(CACHE.glob(f"{kind}_{subject}_*.pkl"))]


def cues_of(markers):
    return {label: [t for t, name in markers if name == label] for label in LABELS}


def kueper_person(subject):
    """Per-movement RMS (biceps, triceps), quiet level, spectrum and median frequency; mains notched out."""
    rms, spectra, mdf, trials = defaultdict(list), [], [], defaultdict(list)
    for d in load_cached("kueper", subject):
        x = d["emg"].astype(float)
        for hz in range(50, 500, 50):
            x = filtfilt(*iirnotch(hz, 30, FS_EMG), x, axis=-1)
        x = bandpass(x, (20, 450), FS_EMG)
        for muscle, row in zip(("biceps", "triceps"), x):
            env = envelope(row, FS_EMG)
            for label, times in cues_of(d["markers"]).items():
                trials[muscle, label] += cut(env, times, 20)
        spectra.append(welch(x, FS_EMG, nperseg=500)[1])
        mdf.append([median_frequency(row, FS_EMG) for row in x])
        for (t, label), (t_next, _) in zip(d["markers"][:-1], d["markers"][1:]):
            if label in LABELS:
                rms[label].append(np.sqrt((x[:, round(t * FS_EMG):round(t_next * FS_EMG)] ** 2).mean(axis=1)))
    return dict(rms={k: np.median(v, axis=0) for k, v in rms.items()}, trials={k: np.array(v) for k, v in trials.items()},
                spectrum=np.mean(spectra, axis=0), mdf=np.mean(mdf, axis=0))


# ── New simulator: fit ───────────────────────────────────────────────────────────────────────────────
def cross_spectrum(x, n=2 * FS):
    """Frequency (0.5 Hz steps) x site x site cross-spectrum, 2 s Hann windows, artefact windows dropped."""
    s = x[:, :x.shape[1] // n * n].reshape(len(x), -1, n).transpose(1, 0, 2)
    f = np.fft.rfft(s * np.hanning(n), axis=2)
    level = (np.abs(f[:, :, 2:]) ** 2).sum(axis=(1, 2))
    f = f[level < 5 * np.median(level)]
    return 2 * np.einsum("kaf,kbf->fab", f, f.conj()) / (len(f) * FS * (np.hanning(n) ** 2).sum())


def person_spectrum(recordings):
    """Mean cross-spectrum of the 16 average-referenced sites + their shared signal."""
    highpass, per_run = butter(2, 1, btype="highpass", fs=FS, output="sos"), []
    for eeg_uv, _ in recordings:
        x = sosfiltfilt(highpass, eeg_uv - eeg_uv.mean(axis=1, keepdims=True), axis=-1)
        shared = x.mean(axis=0, keepdims=True)
        per_run.append(cross_spectrum(np.vstack([x - shared, shared])))
    return np.mean(per_run, axis=0)


def real_person(subject):
    """All measurements of one Biomed_SPC person."""
    runs = load_cached("biomed", subject)
    recordings = [(d["eeg"], cues_of(d["markers"])) for d in runs]
    person = measure_eeg(recordings)
    beats = [heartbeats_s(d["emg"][0].astype(float), 2000) for d in runs]
    envs = [bridge_heartbeats(envelope(d["emg"][0].astype(float), 2000), b) for d, b in zip(runs, beats)]
    filtered = bandpass(runs[0]["emg"].astype(float), (20, 450), 2000)
    time_s = np.arange(filtered.shape[1]) / 2000
    muscle_only = filtered[0].copy()
    for beat in beats[0]:
        muscle_only[np.abs(time_s - beat) < 0.09] = np.nan
    person.update(names=runs[0]["names"], spectrum=person_spectrum(recordings),
                  biceps={l: np.vstack([cut(e, cues[l], 20) for e, (_, cues) in zip(envs, recordings)]) for l in LABELS},
                  example_emg={l: cut(filtered, recordings[0][1][l], 2000)[3] for l in LABELS},
                  more_emg={l: cut(np.vstack([filtered[0], muscle_only]), recordings[0][1][l], 2000)[3:6] for l in LABELS})
    return person


def simulated_person(job):
    """One simulated person, measured exactly like a real one. job = (key, seed, model, emg_model, names)."""
    key, seed, model, emg_model, names = job
    rng = np.random.default_rng(100 + seed)
    phases, cues, duration_s = protocol(rng)
    if key == "old":
        config = load_simulator_config()
        eeg_uv = simulate_eeg(phases, round(duration_s * FS), FS, names, config, rng)
        emg_uv = simulate_emg(phases, round(duration_s * FS_EMG), FS_EMG, config, rng)
    else:
        eeg_uv, emg_uv = new_eeg(model, cues, duration_s, rng), new_emg(emg_model, cues, duration_s, rng)
    return measure_simulated(eeg_uv, emg_uv, cues, duration_s)


def measure_simulated(eeg_uv, emg_uv, cues, duration_s):
    """All measurements of one simulated person."""
    person = measure_eeg([(eeg_uv, cues)])
    filtered, env = bandpass(emg_uv, (20, 450), FS_EMG), [envelope(row, FS_EMG) for row in emg_uv]
    env[0] = bridge_heartbeats(env[0], np.arange(0.4, duration_s, 0.8))
    trials = {l: cut(filtered, cues[l], FS_EMG) for l in LABELS}
    in_cue = {l: np.array([x[:, 1500:4500] for x in trials[l]]) for l in LABELS}
    person.update(rms={l: np.median(np.sqrt((x ** 2).mean(axis=2)), axis=0) for l, x in in_cue.items()},
                  mdf=median_frequency(in_cue["flexion"][:, 0].ravel(), FS_EMG),
                  biceps={l: np.array(cut(env[0], cues[l], 20)) for l in LABELS},
                  triceps={l: np.array(cut(env[1], cues[l], 20)) for l in LABELS},
                  example_emg={l: trials[l][3] for l in LABELS}, more_emg={l: [x[[0, 0]] for x in trials[l][3:6]] for l in LABELS})
    return person


def trial_covariance(persons, band):
    """Across trials: how the log rhythm level varies together over sites (16 x 16) and over time (30 x 30)."""
    rest = np.concatenate([p["logs"][band, l] - p["logs"][band, l].mean(axis=0) for p in persons for l in LABELS])
    return (np.einsum("nat,nbt->ab", rest, rest) / (len(rest) * rest.shape[2]),
            np.einsum("nas,nat->st", rest, rest) / (len(rest) * rest.shape[1]))


def reliable_site_difference(person, band):
    """Flexion minus extension per site (0.5-2.5 s, beyond an equal shift of all sites), shrunk to the share that is
    larger than trial-to-trial chance: 0 when the difference could be noise alone. Returns (difference, share)."""
    trials = [person["logs"][band, l][:, :, 10:20].mean(axis=2) for l in LABELS]
    trials = [x - x.mean(axis=1, keepdims=True) for x in trials]
    difference = trials[0].mean(axis=0) - trials[1].mean(axis=0)
    chance = np.mean([x.var(axis=0, ddof=1) / len(x) for x in trials]) * 2
    share = max(0.0, 1 - chance / np.mean(difference ** 2))
    return share * difference, share


def fit_eeg(persons, plain=None):
    """The new EEG from real single trials. plain = simulated people without any level changes: noise alone also makes
    the measured level vary, and that part is taken out here, or it would be added twice."""
    model = dict(spectra=np.array([p["spectrum"] for p in persons]), mean={}, root={})
    near = lambda x: np.apply_along_axis(lambda row: np.convolve(np.pad(row, 1, mode="edge"), np.ones(3) / 3, mode="valid"), -1, x)  # noqa: E731
    root = lambda c: (lambda v, w: w * np.sqrt(np.clip(v, 0, None)))(*np.linalg.eigh(c))  # noqa: E731
    for band in BANDS_HZ:
        curves = near(np.array([[p["logs"][band, l].mean(axis=0) for l in LABELS] for p in persons]))   # person, label, site, time
        curves -= curves[..., :6].mean(axis=(1, 3), keepdims=True)              # zero = that person's level before the cue
        shared = curves.mean(axis=1)                                            # site pattern: the same for both movements
        moving = np.interp(np.arange(30), [6, 9, 21, 24], [0, 1, 1, 0])        # about 0 to 3 s
        site_part = np.array([reliable_site_difference(p, band)[0] for p in persons])[:, :, None] * moving / 2
        for i, label in enumerate(LABELS):
            model["mean"][band, label] = (shared + (curves[:, i] - shared).mean(axis=1, keepdims=True)
                                          + (site_part if label == "flexion" else -site_part))
        if plain is None:
            model["root"][band] = np.zeros((16, 16)), np.zeros((30, 30)), np.zeros(len(persons))
            continue
        sites, times = (a - b for a, b in zip(trial_covariance(persons, band), trial_covariance(plain, band)))
        size = np.mean([np.diag(sites).mean(), np.diag(times).mean()])
        noise = np.diag(trial_covariance(plain, band)[0]).mean()
        own = np.array([np.diag(trial_covariance([p], band)[0]).mean() for p in persons])   # each person's own variability
        own = np.sqrt(np.clip(own - noise, 0, None) / size)
        model["root"][band] = root(sites) / size ** 0.25, root(times) / size ** 0.25, own
    if plain is None:
        model["mean"] = {key: 0 * value for key, value in model["mean"].items()}
    return model


def coloured_noise(spectra, n, rng):
    """One unit-RMS noise row per spectrum (2 Hz steps)."""
    f = np.fft.rfftfreq(n, 1 / FS_EMG)
    amplitude = np.array([np.sqrt(np.interp(f, np.arange(251) * 2.0, p)) for p in spectra])
    noise = np.fft.irfft(amplitude * np.exp(2j * np.pi * rng.random(amplitude.shape)), n)
    return noise / noise.std(axis=1, keepdims=True)


def fit_emg(biomed, kueper):
    """How the log muscle level moves in real single trials: each person's mean curve + the trial-to-trial covariance."""
    spectra = np.array([p["spectrum"] for p in kueper])
    # Noise alone makes the measured level jitter; take that part out, or it would be added twice.
    steady = envelope(coloured_noise(spectra.mean(axis=0)[:1], 1200 * FS_EMG, np.random.default_rng(0))[0], FS_EMG)
    jitter = {"triceps": np.cov(np.log(steady).reshape(-1, len(T_ENV)).T)}
    steady = bridge_heartbeats(steady, np.arange(0.4, 1200, 0.8))
    jitter["biceps"] = np.cov(np.log(steady).reshape(-1, len(T_ENV)).T)
    model = dict(mean={}, root={}, spectra=spectra,
                 biceps_level=np.log([p["rms"]["flexion"][0] for p in kueper]))
    for label in LABELS:
        for muscle, members in (("biceps", [p["biceps"] for p in biomed]), ("triceps", [p["trials"] for p in kueper])):
            logs = [np.log(m[label] if muscle == "biceps" else m["triceps", label]) for m in members]
            # Biceps relative to that person's rest before flexion (Biomed_SPC units are unknown); triceps in uV.
            zero = [np.log(m["flexion"][:, T_ENV < -0.25]).mean() if muscle == "biceps" else 0 for m in members]
            model["mean"][muscle, label] = np.array([x.mean(axis=0) - z for x, z in zip(logs, zero)])
            spread = np.cov(np.vstack([x - x.mean(axis=0) for x in logs]).T) - jitter[muscle]
            values, vectors = np.linalg.eigh(spread)
            model["root"][muscle, label] = vectors * np.sqrt(np.clip(values, 0, None))
    return model


# ── New simulator: generate ──────────────────────────────────────────────────────────────────────────
def protocol(rng):
    """Biomed_SPC timing: 2 s fixation, 3 s cue, 1-2 s pause; movements alternate; no fatigue."""
    phases, cues, t = [], {label: [] for label in LABELS}, 0.0
    for i in range(SIM_TRIALS):
        label, rest = LABELS[i % 2], 2.0 + (rng.uniform(1, 2) if i else 0)
        phases += [ProtocolPhase(t, rest, "rest", False), ProtocolPhase(t + rest, 3.0, label, False)]
        cues[label].append(t + rest)
        t += rest + 3.0
    phases.append(ProtocolPhase(t, 6.0, "rest", False))
    return phases, cues, t + 6.0


def blend(count, rng):
    """Weights of one simulated person: a random mix of two real people."""
    weights, share = np.zeros(count), rng.random()
    weights[rng.choice(count, 2, replace=False)] = share, 1 - share
    return weights


def widen(weights):
    """Mixing two people shrinks the differences between people. This puts them back, so that simulated people differ
    as much as new real people would. Only the group size sets the amount; nothing here is tuned to the scores.
    A mix keeps 2/3 - 1/n of the variance around the group mean; a new real person has 1 + 1/n."""
    n = len(weights)
    return 1 / n + np.sqrt((1 + 1 / n) / (2 / 3 - 1 / n)) * (weights - 1 / n)


def new_eeg(model, cues, duration_s, rng):
    """16 sites x samples, uV."""
    n = round(duration_s * FS)
    # Step 1: this person's spectrum and site mixing.
    person = blend(len(model["spectra"]), rng)
    wide = widen(person)                 # for log levels only: a power spectrum must stay positive, so it keeps the plain mix
    spectrum = np.tensordot(person, model["spectra"], axes=1)
    values, vectors = np.linalg.eigh(spectrum)
    root = vectors * np.sqrt(np.clip(values, 0, None))[:, None, :]
    # Step 2: noise with exactly that cross-spectrum, so neighbouring sites share signal as in real people.
    f = np.fft.rfftfreq(n, 1 / FS)
    nearest = np.clip(np.round(f * 2).astype(int), 0, len(root) - 1)
    z = (rng.standard_normal((len(f), 17)) + 1j * rng.standard_normal((len(f), 17))) / np.sqrt(2)
    noise = np.einsum("fab,fb->fa", root[nearest], z) * np.sqrt(n * FS / 2)
    noise[f < 1] = 0
    # Step 3: the mu and beta level follows this person's mean course plus new random single-trial changes.
    centres = (np.arange(n // BIN) + 0.5) * BIN / FS
    out, untouched = np.zeros((17, n)), np.ones(len(f), bool)
    for band, (low, high) in SHAPED_BANDS_HZ.items():
        in_band = (f >= low) & (f < high)
        untouched &= ~in_band
        track, (sites, times, own) = np.full((16, len(centres)), np.nan), model["root"][band]
        for label in LABELS:
            mean = np.tensordot(wide, model["mean"][band, label], axes=1)
            for t in cues[label]:
                first = round((t - PRE) * FS / BIN)
                track[:, first:first + 30] = mean + max(wide @ own, 0) * sites @ rng.standard_normal((16, 30)) @ times.T
        known = np.isfinite(track[0])
        gain = np.exp([np.interp(np.arange(n) / FS, centres[known], row[known]) for row in track])
        gain /= gain.mean(axis=1, keepdims=True)                 # the average power stays the measured one
        gain = np.sqrt(np.vstack([gain, gain.mean(axis=0)]))
        out += np.fft.irfft((noise * in_band[:, None]).T, n) * gain
    out += np.fft.irfft((noise * untouched[:, None]).T, n)
    return out[:16] + out[16]            # site part + shared (reference) part


def new_emg(model, cues, duration_s, rng):
    """Biceps, triceps x samples, uV: noise whose level follows new random pulses with real single-trial statistics."""
    n = round(duration_s * FS_EMG)
    # Step 1: this person = a random blend of two real people from each dataset.
    biomed, kueper = blend(len(model["mean"]["biceps", "flexion"]), rng), blend(len(model["spectra"]), rng)
    # Step 2: the log level of every trial, joined by straight lines between trials.
    log_level, centres = [], (np.arange(round(duration_s * 20)) + 0.5) / 20
    for muscle, weights in (("biceps", widen(biomed)), ("triceps", widen(kueper))):
        track = np.full(len(centres), np.nan)
        for label in LABELS:
            mean, root = weights @ model["mean"][muscle, label], model["root"][muscle, label]
            for t in cues[label]:
                start = round(t * 20) - round(PRE * 20)
                track[start:start + len(T_ENV)] = mean + root @ rng.standard_normal(len(T_ENV))
        known = np.isfinite(track)
        log_level.append(np.interp(centres, centres[known], track[known]))
    # Step 3: biceps to uV, so that its level during flexion is a real Kueper level.
    flexion = [np.log(np.mean(np.exp(2 * log_level[0][round(t * 20):round((t + 3) * 20)]))) for t in cues["flexion"]]
    log_level[0] += widen(kueper) @ model["biceps_level"] - 0.5 * np.median(flexion)
    time_s = np.arange(n) / FS_EMG
    gain = np.exp([np.interp(time_s, centres, row) for row in log_level])
    return coloured_noise(np.tensordot(kueper, model["spectra"], axes=1), n, rng) * gain


# ── Figures ──────────────────────────────────────────────────────────────────────────────────────────
def finish(axis):
    axis.axvline(0, color=INK, lw=0.8, ls="--")
    axis.axvline(3, color=INK, lw=0.8, ls=":")
    axis.spines[["top", "right"]].set_visible(False)


def plot_one_trial(label, trials, names):
    """N1: one trial, all 16 electrodes and the muscles; the same scale for all three sources."""
    figure, axes = plt.subplots(2, 3, figsize=(17, 12), sharex=True, height_ratios=(5, 1.5))
    for column, (title, colour, eeg_uv, emg) in enumerate(trials):
        top, bottom = axes[:, column]
        for i in range(16):
            top.plot(T, eeg_uv[i] - 30 * i, color=colour, lw=0.7)
        top.set_yticks([-30 * i for i in range(16)], names)
        top.set(title=title, ylim=(-474, 30))
        emg = emg / np.abs(emg).max()        # one scale for both muscles, so an idle muscle looks idle
        for m, trace in enumerate(emg):
            bottom.plot(np.linspace(-PRE, POST, emg.shape[1]), trace - 2.2 * m, color=colour, lw=0.4)
        if len(emg) == 1:
            bottom.text(1.5, -2.2, "triceps: not recorded in Biomed_SPC", ha="center", va="center", color="#666666")
        bottom.set_yticks([0, -2.2], ["biceps", "triceps"])
        bottom.set(ylim=(-3.4, 1.2), xlabel="time from cue (s)")
        finish(top)
        finish(bottom)
    figure.suptitle(f"N1: one {label} trial, all 16 electrodes (4-40 Hz, average reference, 30 uV between lines)\n"
                    "Muscles scaled to each trial's own maximum. Dashed = cue, dotted = cue end. "
                    "One trial is noisy; N2 shows the averages", fontsize=12)
    figure.tight_layout()
    figure.savefig(HERE / f"N1_one_trial_all_electrodes_{label}.png", dpi=100)
    plt.close(figure)


def plot_sites(band, label, groups, names, suffix):
    """N2: trial averages at every electrode."""
    rows, cols = {"FC": 0, "C": 1, "CP": 2}, {c: i for i, c in enumerate("531z246")}
    figure, axes = plt.subplots(3, 7, figsize=(18, 8), sharex=True, sharey=True)
    used = {s: axes[rows[s[:-1]], cols[s[-1]]] for s in names}
    for axis in axes.flat:
        axis.set_visible(axis in used.values())
    curves = {k: 100 * (np.array([smooth(p["ratio"][band, label]) for p in v]) - 1) for k, v in groups.items()}
    for i, (site, axis) in enumerate(used.items()):
        real = curves["real"][:, i]
        axis.fill_between(T, real.min(axis=0), real.max(axis=0), color="#d9d9d9", lw=0, label="real: range, unseen people")
        for key, colour, text in (("real", INK, "real: median"), ("old", OLD, "old simulator"),
                                  ("new", NEW, "new simulator")):
            if key not in curves:
                continue
            axis.plot(T, np.median(curves[key][:, i], axis=0), color=colour, lw=2, label=text)
        axis.axhline(0, color="#666666", lw=0.7)
        axis.set_title(site, fontsize=11)
        axis.set(xlim=(-1.5, 4.5), ylim=(-100, 100))
        axis.tick_params(labelbottom=True, labelleft=True, labelsize=8)
        finish(axis)
    figure.legend(*used["Cz"].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.005, 0.93), frameon=False)
    figure.suptitle(f"N2: {band} power during {label}, all 16 electrodes, trial averages (below 0 = the EEG drop)", fontsize=13)
    figure.supxlabel("time from cue (s)")
    figure.supylabel("power change from before the cue (%)")
    figure.tight_layout()
    figure.savefig(HERE / f"N2_all_electrodes_{band}_{label}{suffix}.png", dpi=100)
    plt.close(figure)


def plot_emg(envelopes, groups, suffix):
    """N3: top, three single biceps trials; bottom, median level over trials for each muscle and movement."""
    figure, axes = plt.subplots(2, 4, figsize=(19, 10))
    for axis, (key, label, colour, text) in zip(axes[0], (("real", "flexion", INK, "REAL"), ("new", "flexion", NEW, "NEW"),
                                                          ("real", "extension", INK, "REAL"), ("new", "extension", NEW, "NEW"))):
        for i, trace in enumerate(groups[key][0]["more_emg"][label]):
            size, t = np.nanmax(np.abs(trace[1])), np.linspace(-PRE, POST, trace.shape[1])
            if key == "real":
                axis.plot(t, np.clip(trace[0] / size, -1, 1) - 2.2 * i, color="#c4c4c4", lw=0.4)
            axis.plot(t, trace[1] / size - 2.2 * i, color=colour, lw=0.4)
        axis.set_yticks([0, -2.2, -4.4], ["trial 1", "trial 2", "trial 3"])
        axis.set(title=f"{text}: biceps, single {label} trials" + ("\n(grey = heartbeat, not muscle)" if key == "real" else "\n"),
                 xlabel="time from cue (s)")
        finish(axis)
    for axis, (muscle, label) in zip(axes[1], [(m, l) for m in ("biceps", "triceps") for l in LABELS]):
        for key, colour, text in (("real", INK, "real, unseen people"), ("old", OLD, "old simulator"), ("new", NEW, "new simulator")):
            if key not in groups:
                continue
            curves = np.array(envelopes[key, muscle, label])
            axis.plot(T_ENV, curves.T, color=colour, lw=0.5, alpha=0.35)
            axis.plot(T_ENV, np.median(curves, axis=0), color=colour, lw=2.5, label=text)
        axis.set_yscale("log")
        axis.set(title=f"{muscle} in {label}, median trial\n(real = {'Biomed_SPC' if muscle == 'biceps' else 'Kueper, orthosis'})",
                 xlabel="time from cue (s)", ylim=(0.3, 60))
        axis.set_yticks([0.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"])
        axis.minorticks_off()
        finish(axis)
    axes[1, 0].set_ylabel("times the level before the cue (log scale)")
    axes[1, 0].legend(frameon=False, fontsize=9, loc="upper left")
    figure.suptitle("N3: muscle signals. Top: single trials, each scaled to its own maximum. Bottom: thin = one person, thick = median", fontsize=13)
    figure.tight_layout()
    figure.savefig(HERE / f"N3_muscles{suffix}.png", dpi=100)
    plt.close(figure)


def plot_scores(tests):
    """N4: one panel per number, one dot per person. tests = the scores of test 1 and test 2."""
    figure, axes = plt.subplots(4, 5, figsize=(18, 16.5))
    columns = [(0, "real", INK), (0, "new", NEW), (1, "real", INK), (1, "new", NEW), (0, "old", OLD)]
    for axis, name in zip(axes.flat, tests[0]):
        for x, (test, key, colour) in zip((0, 1, 2.6, 3.6, 5.2), columns):
            if key not in tests[test][name]:
                continue
            v = np.array(tests[test][name][key])
            axis.scatter(x + np.linspace(-0.2, 0.2, len(v)), v, color=colour, s=30 if len(v) < 10 else 14, edgecolor="white", linewidth=0.5)
            axis.hlines(np.median(v), x - 0.35, x + 0.35, color=colour, lw=2.5)
        axis.set_xticks([0, 1, 2.6, 3.6, 5.2], ["real", "new", "real", "new", "current"], fontsize=9)
        axis.set_xlabel("test 1            test 2                   ", fontsize=9)
        axis.set_title(name, fontsize=10)
        axis.spines[["top", "right"]].set_visible(False)
    for axis in axes.flat[len(tests[0]):]:
        axis.set_visible(False)
    figure.suptitle("N4: one dot = one person, line = median. In each test, blue should sit where black sits.\n"
                    "'new' was fitted on the other half of the real people, never on the ones beside it", fontsize=12)
    figure.tight_layout(rect=(0, 0, 1, 0.985))
    figure.savefig(HERE / "N4_scores.png", dpi=90)
    plt.close(figure)


def measured_once(pool, function, subjects):
    """Real measurements, kept in the cache until any of the measuring code changes."""
    code = "".join(inspect.getsource(f) for f in (bandpass, cut, envelope, heartbeats_s, bridge_heartbeats, measure_eeg, csp_accuracy,
                                                  cross_spectrum, person_spectrum, median_frequency, real_person, kueper_person))
    path = CACHE / f"measured_{function.__name__}_{hashlib.md5(code.encode()).hexdigest()[:10]}.pkl"
    if not path.exists():
        path.write_bytes(pickle.dumps(dict(zip(subjects, pool.map(function, subjects)))))
    return pickle.loads(path.read_bytes())


def compare(groups, kueper_real, fitted, names, say):
    """All numbers for one test. groups: real (unseen), old, new. Returns the scores and the muscle curves."""
    # Reference for the errors below: how well does one real group predict the other?
    for band in BANDS_HZ:
        for label in LABELS:
            fit_map, unseen_map = (np.median([100 * (p["ratio"][band, label][:, MOVE].mean(axis=1) - 1) for p in g], axis=0)
                                   for g in (fitted, groups["real"]))
            say(f"reference, real fit people against real unseen people: {band} {label} {np.mean(np.abs(fit_map - unseen_map)):.0f} points")
    envelopes, shares, mdf, level, pulse = (defaultdict(list) for _ in range(5))
    for key, members in groups.items():
        for person in members:
            for l in LABELS:
                e = np.median(person["biceps"][l], axis=0)
                envelopes[key, "biceps", l].append(e / e[T_ENV < -0.25].mean())
            pulse[key].append(pulses(person["biceps"]["flexion"]))
        for person in (kueper_real if key == "real" else members):
            for l in LABELS:
                e = np.median(person["trials"]["triceps", l] if key == "real" else person["triceps"][l], axis=0)
                envelopes[key, "triceps", l].append(e / e[T_ENV < -0.25].mean())
            r = person["rms"]
            shares[key].append((100 * r["flexion"][1] / r["extension"][1], 100 * r["extension"][0] / r["flexion"][0]))
            level[key].append(r["flexion"][0])
            mdf[key].append(np.atleast_1d(person["mdf"])[0])

    # Step 4: numbers, same functions for all three.
    pairs = [("C3", "C1"), ("C1", "Cz"), ("Cz", "C2"), ("C2", "C4"), ("FC3", "C3"), ("C3", "CP3"), ("C5", "C3")]
    pick = tuple(np.array([[names.index(a), names.index(b)] for a, b in pairs]).T)
    upper = np.triu_indices(16, 1)
    maps = {(k, b, l): np.array([100 * (p["ratio"][b, l][:, MOVE].mean(axis=1) - 1) for p in v])
            for k, v in groups.items() for b in BANDS_HZ for l in LABELS}
    real_r = np.median([p["car_r"] for p in groups["real"]], axis=0)[upper]
    scores = defaultdict(dict)
    for key, members in groups.items():
        for band in BANDS_HZ:
            for label in LABELS:
                m = maps[key, band, label]
                scores[f"{band} drop in {label}\n(mean of 16 sites, %)"][key] = m.mean(axis=1)
                error = np.mean(np.abs(np.median(m, axis=0) - np.median(maps["real", band, label], axis=0)))
                say(f"{key} {band} {label}: error per site against unseen people {error:.0f} points | "
                    + " ".join(f"{n}:{v:.0f}" for n, v in zip(names, np.median(m, axis=0))))
        site_r = np.median([p["car_r"] for p in members], axis=0)[upper]
        say(f"{key}: map of site-to-site correlation against unseen people r = {np.corrcoef(site_r, real_r)[0, 1]:.2f}")
        for label in LABELS:
            scores[f"beta rebound after {label}\n(3.25-4.25 s, %)"][key] = [
                100 * (p["ratio"]["beta", label][:, (T >= 3.25) & (T < 4.25)].mean() - 1) for p in members]
            scores[f"mu drop at C3 in {label}\n(%)"][key] = maps[key, "mu", label][:, names.index("C3")]
        scores["neighbouring sites:\ncorrelation"][key] = [np.median(p["raw_r"][pick]) for p in members]
        scores["trial-to-trial spread\n(mu, SD of log power)"][key] = [p["spread"]["mu"] for p in members]
        scores["movement vs rest\n(EEG accuracy, %)"][key] = [p["move_vs_rest"] for p in members]
        scores["flexion vs extension\n(EEG accuracy, %)"][key] = [p["flexion_vs_extension"] for p in members]
    scores["biceps level in flexion\n(uV; real = Kueper)"] = dict(level)
    scores["biceps median frequency\n(Hz; real = Kueper)"] = dict(mdf)
    for i, name in enumerate(("biceps pulse height\n(x resting level, single trials)", "biceps pulse width\n(s, single trials)",
                              "biceps pulses per flexion\n(single trials)")):
        scores[name] = {key: [p[i] for p in v] for key, v in pulse.items()}
    for i, name in enumerate(("triceps in flexion\n(% of extension; real = Kueper)", "biceps in extension\n(% of flexion; real = Kueper)")):
        scores[name] = {key: [p[i] for p in v] for key, v in shares.items()}
    for name, by_key in scores.items():
        say(name.replace("\n", " ") + ": " + " | ".join(
            f"{k} {np.median(v):.2f} [{np.min(v):.2f}, {np.max(v):.2f}]" for k, v in by_key.items()))
    late = (T >= 3.25) & (T < 4.25)
    for key in groups:
        say(f"{key}: opposite muscle, triceps in flexion / biceps in extension (%): {np.round(np.median(shares[key], axis=0))}")
        for l in LABELS:
            e = np.median(envelopes[key, "biceps", l], axis=0)
            say(f"   biceps in {l}: peak {e.max():.1f} x at {T_ENV[e.argmax()]:.2f} s; first 0.25 s {e[30:35].mean():.1f} x; 3-4 s {e[90:110].mean():.1f} x")
            for band in BANDS_HZ:
                curve = np.median([p["ratio"][band, l].mean(axis=0) for p in groups[key]], axis=0)
                say(f"   {band} after {l} (3.25-4.25 s): {100 * (curve[late].mean() - 1):.0f} %")
    return scores, envelopes


def check_widen():
    """Simulated people must differ as much as new real people: variance (1 + 1/n) x the group's own variance."""
    rng, group = np.random.default_rng(0), np.array([-2.0, 0.5, 1.0, 3.0, 4.0])
    people = [widen(blend(5, rng)) @ group for _ in range(20000)]
    assert abs(np.mean(people) - group.mean()) < 0.1 and abs(np.var(people) / (1.2 * group.var(ddof=1)) - 1) < 0.05


def main():
    check_widen()
    sys.stdout.reconfigure(encoding="utf-8")
    lines = []

    def say(text):
        print(text, flush=True)
        lines.append(text)

    # Step 1: real recordings.
    CACHE.mkdir(exist_ok=True)
    jobs = [("biomed", s, r) for s in sum(GROUPS, ()) for r in NO_SMR_RUNS]
    jobs += [("kueper", s, r) for s in sum(KUEPER_GROUPS, ()) for r in list_kueper_runs(s)[:3]]
    jobs = [j for j in jobs if not (CACHE / "{}_{}_{}.pkl".format(*j)).exists()]
    if jobs:
        with ProcessPoolExecutor(min(4, len(jobs))) as pool:
            for message in filter(None, pool.map(cache_one, jobs)):
                say(message)
    tests = []
    with ProcessPoolExecutor(4) as pool:
        people = measured_once(pool, real_person, sum(GROUPS, ()))
        kueper = measured_once(pool, kueper_person, sum(KUEPER_GROUPS, ()))
        names = people["S01"]["names"]
        old = list(pool.map(simulated_person, [("old", i, None, None, names) for i in range(OLD_PEOPLE)]))
        for test in (0, 1):
            say(f"===== TEST {test + 1}: fitted on {GROUPS[test]}, compared with {GROUPS[1 - test]}")
            fitted, real = ([people[s] for s in GROUPS[g]] for g in (test, 1 - test))
            kueper_fitted, kueper_real = ([kueper[s] for s in KUEPER_GROUPS[g]] for g in (test, 1 - test))
            emg_model = fit_emg(fitted, kueper_fitted)
            plain = list(pool.map(simulated_person, [("new", 900 + i, fit_eeg(fitted), emg_model, names) for i in range(4)]))
            model = fit_eeg(fitted, plain)
            for band in BANDS_HZ:
                say(f"{band}: share of the flexion-extension site difference that is not chance, per fitted person: "
                    f"{[round(float(reliable_site_difference(p, band)[1]), 2) for p in fitted]}")
            new = list(pool.map(simulated_person, [("new", 50 * test + i, model, emg_model, names) for i in range(SIM_PEOPLE)]))
            groups = {"real": real, "old": old, "new": new}
            scores, envelopes = compare(groups, kueper_real, fitted, names, say)
            tests.append(scores)
            suffix = "_test2" if test else ""
            for label in LABELS:
                if not test:
                    plot_one_trial(label, [(title, colour, groups[k][0]["example"][label], groups[k][0]["example_emg"][label])
                                           for k, title, colour in (("real", "REAL (Biomed_SPC S02)", INK), ("old", "CURRENT simulator", OLD),
                                                                    ("new", "NEW trial version", NEW))], names)
                for band in BANDS_HZ:
                    plot_sites(band, label, groups, names, suffix)
            plot_emg(envelopes, groups, suffix)
    plot_scores(tests)
    say("===== BOTH TESTS TOGETHER: median [lowest, highest]")
    for name in tests[0]:
        both = {k: np.concatenate([tests[0][name][k], tests[1][name][k]]) if k != "old" else tests[0][name][k] for k in ("real", "old", "new")}
        say(name.replace("\n", " ") + ": " + " | ".join(f"{k} {np.median(v):.2f} [{np.min(v):.2f}, {np.max(v):.2f}]" for k, v in both.items()))
    say("===== DIFFERENCES BETWEEN PEOPLE: standard deviation within a test, both tests combined")
    for name in tests[0]:
        say(name.replace("\n", " ") + ": " + " | ".join(
            f"{k} {np.sqrt(np.mean([np.var(t[name][k], ddof=1) for t in tests])):.2f}" for k in ("real", "old", "new")))
    (HERE / "summary_new_simulator.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
