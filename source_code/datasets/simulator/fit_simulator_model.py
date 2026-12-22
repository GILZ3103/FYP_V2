"""Fit the simulator to real people and write config/simulator_model.npz (MASTERPLAN section 5, dataset 1).

Run from the repository root (needs the public data in recordings/; a few minutes):
    .venv/Scripts/python.exe -m source_code.datasets.simulator.fit_simulator_model
    ... --exclude S01 --output some_other_file.npz      # leave out people that a model will be tested on

EEG and biceps pulses: Biomed_SPC, runs without SMR modulation. Triceps pulses, biceps size in µV and muscle spectra:
Kueper. RULE: never test a model on a person the simulator was fitted to; refit with --exclude first.
Only statistics are stored, never raw signals.

ASSUMPTION A27 → Documentation/ASSUMPTIONS.md#a27
ASSUMPTION A28 → Documentation/ASSUMPTIONS.md#a28
"""

import argparse
import tempfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks, hilbert, iirnotch, sosfiltfilt, welch

from source_code.common.config_loader import REPOSITORY_ROOT, load_session_config
from source_code.datasets.biomed_spc_loader import load_biomed_spc_run
from source_code.datasets.kueper_loader import list_kueper_runs, load_kueper_subject
from source_code.datasets.simulator.eeg_simulator import LEVEL_BIN_S, simulate_eeg
from source_code.datasets.simulator.emg_simulator import LEVEL_BIN_S as EMG_LEVEL_BIN_S
from source_code.datasets.simulator.fatigue_curve import ProtocolPhase
from source_code.datasets.simulator.simulator_config import load_simulator_config
from source_code.datasets.simulator.simulator_model import EPOCH_AFTER_S, EPOCH_BEFORE_S, EPOCH_CUE_S, MOVEMENT_LABELS

BIOMED_PEOPLE = tuple(f"S{number:02d}" for number in range(1, 10))
BIOMED_RUNS_WITHOUT_SMR = (1, 3, 5, 8, 10, 12, 14, 15)
KUEPER_PEOPLE = ("AA56D", "AC17D", "AJ05D", "AQ59D", "AW59D", "AY63D", "BS34D", "BY74D")
KUEPER_RUN_COUNT = 3
MEASURED_BANDS_HZ = {"mu": (8, 12), "beta": (16, 24)}
EEG_RATE_HZ, BIOMED_EMG_RATE_HZ, KUEPER_EMG_RATE_HZ = 250, 2000, 1000
EPOCH_S = EPOCH_BEFORE_S + EPOCH_CUE_S + EPOCH_AFTER_S
EEG_BIN_SAMPLES = round(LEVEL_BIN_S * EEG_RATE_HZ)
REST_EMG_BINS = 25                      # 1.5 to 0.25 s before the cue
ARTEFACT_POWER_FACTOR = 5               # epochs or windows above 5 x the median power are dropped
STEADY_PEOPLE, STEADY_TRIALS = 4, 104   # simulated people without level changes: what noise alone does to the level
WORKERS = 4                             # each worker holds one person's recordings; more would not fit in 8 GB


# ── Measuring real people ─────────────────────────────────────────────────────────────────────────────
def bandpass(signal, band_hz, rate_hz):
    """Zero-phase Butterworth band-pass along the last axis."""
    return sosfiltfilt(butter(4, band_hz, btype="bandpass", fs=rate_hz, output="sos"), signal, axis=-1)


def cut_epochs(signal, cue_times_s, rate_hz):
    """List of epochs around the cues (last axis = time); cues too close to an end are left out."""
    before, length = round(EPOCH_BEFORE_S * rate_hz), round(EPOCH_S * rate_hz)
    starts = [round(cue_s * rate_hz) - before for cue_s in cue_times_s]
    return [signal[..., start:start + length] for start in starts if start >= 0 and start + length <= signal.shape[-1]]


def cues_by_movement(markers):
    """{"flexion": [times], "extension": [times]} from a recording's markers."""
    return {label: [marker.time_s for marker in markers if marker.label == label] for label in MOVEMENT_LABELS}


def rhythm_log_levels(recordings):
    """{(band, movement): trials x 16 x 30 log power in 0.2 s steps} of (eeg_uv, cues) recordings, common average."""
    pooled = defaultdict(list)
    for eeg_uv, cues in recordings:
        referenced = eeg_uv - eeg_uv.mean(axis=1, keepdims=True)
        referenced = referenced - referenced.mean(axis=0)
        signals = {"wide": bandpass(referenced, (4, 40), EEG_RATE_HZ)}
        for band_name, band_hz in MEASURED_BANDS_HZ.items():
            signals[band_name] = np.abs(hilbert(bandpass(referenced, band_hz, EEG_RATE_HZ), axis=-1)) ** 2
        for label in MOVEMENT_LABELS:
            for name, signal in signals.items():
                pooled[name, label] += cut_epochs(signal.astype("f4"), cues[label], EEG_RATE_HZ)
    levels = {}
    for label in MOVEMENT_LABELS:
        epoch_power = np.array([epoch.var() for epoch in pooled["wide", label]])
        is_clean = epoch_power < ARTEFACT_POWER_FACTOR * np.median(epoch_power)
        for band_name in MEASURED_BANDS_HZ:
            power = np.array(pooled[band_name, label])[is_clean]
            levels[band_name, label] = np.log(power.reshape(len(power), 16, -1, EEG_BIN_SAMPLES).mean(axis=3))
    return levels


def mean_cross_spectrum(recordings):
    """Frequency (0.5 Hz steps) x 17 x 17 cross-spectrum: 16 average-referenced sites + their shared signal, µV²/Hz."""
    highpass, window_length = butter(2, 1, btype="highpass", fs=EEG_RATE_HZ, output="sos"), 2 * EEG_RATE_HZ
    taper, per_run = np.hanning(window_length), []
    for eeg_uv, _ in recordings:
        signal = sosfiltfilt(highpass, eeg_uv - eeg_uv.mean(axis=1, keepdims=True), axis=-1)
        shared = signal.mean(axis=0, keepdims=True)
        rows = np.vstack([signal - shared, shared])
        windows = rows[:, :rows.shape[1] // window_length * window_length].reshape(17, -1, window_length)
        spectra = np.fft.rfft(windows.transpose(1, 0, 2) * taper, axis=2)
        power = (np.abs(spectra[:, :, 2:]) ** 2).sum(axis=(1, 2))
        spectra = spectra[power < ARTEFACT_POWER_FACTOR * np.median(power)]
        per_run.append(2 * np.einsum("kaf,kbf->fab", spectra, spectra.conj())
                       / (len(spectra) * EEG_RATE_HZ * (taper ** 2).sum()))
    return np.mean(per_run, axis=0)


def emg_envelope(emg_uv, rate_hz):
    """Muscle level in 0.05 s steps: median of |EMG|, scaled to equal the RMS of noise."""
    rectified, bin_samples = np.abs(bandpass(emg_uv, (20, 450), rate_hz)), round(rate_hz * EMG_LEVEL_BIN_S)
    usable = rectified[:len(rectified) // bin_samples * bin_samples]
    return np.median(usable.reshape(-1, bin_samples), axis=1) * 1.4826


def heartbeat_times_s(emg_uv, rate_hz):
    """Times of heartbeat spikes: 8-30 Hz peaks above 5 x the median, at least 0.45 s apart (A41)."""
    size, smoothing = np.abs(bandpass(emg_uv, (8, 30), rate_hz)), round(0.02 * rate_hz)
    size = np.convolve(size, np.ones(smoothing) / smoothing, mode="same")
    return find_peaks(size, height=5 * np.median(size), distance=round(0.45 * rate_hz))[0] / rate_hz


def bridge_heartbeats(level, beat_times_s):
    """Replace about 0.1 s each side of every heartbeat by a straight line (log level)."""
    if not len(beat_times_s):
        return level
    centre_s = (np.arange(len(level)) + 0.5) * EMG_LEVEL_BIN_S
    is_kept = np.min(np.abs(centre_s[:, None] - np.asarray(beat_times_s)[None]), axis=1) > 0.08
    return np.exp(np.interp(centre_s, centre_s[is_kept], np.log(level[is_kept])))


def measure_biomed_person(person):
    """{"names", "spectrum", "logs", "biceps"} of one Biomed_SPC person (biceps: movement -> trials x 120 levels)."""
    session_config, recordings, biceps = load_session_config(), [], {label: [] for label in MOVEMENT_LABELS}
    for run in BIOMED_RUNS_WITHOUT_SMR:
        recording = load_biomed_spc_run(person, session_config, run)
        cues = cues_by_movement(recording.markers)
        recordings.append((recording.eeg_uv, cues))
        emg = recording.emg_uv[0].astype(float)
        level = bridge_heartbeats(emg_envelope(emg, BIOMED_EMG_RATE_HZ), heartbeat_times_s(emg, BIOMED_EMG_RATE_HZ))
        for label in MOVEMENT_LABELS:
            biceps[label] += cut_epochs(level, cues[label], 1 / EMG_LEVEL_BIN_S)
    return dict(names=list(recording.eeg_channel_names), spectrum=mean_cross_spectrum(recordings),
                logs=rhythm_log_levels(recordings), biceps={label: np.array(epochs) for label, epochs in biceps.items()})


def measure_kueper_person(person):
    """{"rms", "trials", "spectrum"} of one Kueper person: RMS per movement (biceps, triceps), levels, spectra."""
    session_config, rms, trials, spectra = load_session_config(), defaultdict(list), defaultdict(list), []
    for run in list_kueper_runs(person)[:KUEPER_RUN_COUNT]:
        try:
            recording = load_kueper_subject(person, session_config, run)
        except ValueError as error:            # A30: runs that cannot be aligned are rejected by the loader
            print(f"skipped {person} {run}: {error}")
            continue
        emg_uv = recording.emg_uv.astype(float)
        for mains_hz in range(50, 500, 50):
            emg_uv = filtfilt(*iirnotch(mains_hz, 30, KUEPER_EMG_RATE_HZ), emg_uv, axis=-1)
        emg_uv = bandpass(emg_uv, (20, 450), KUEPER_EMG_RATE_HZ)
        for muscle, row in zip(("biceps", "triceps"), emg_uv):
            level = emg_envelope(row, KUEPER_EMG_RATE_HZ)
            for label, cue_times_s in cues_by_movement(recording.markers).items():
                trials[muscle, label] += cut_epochs(level, cue_times_s, 1 / EMG_LEVEL_BIN_S)
        spectra.append(welch(emg_uv, KUEPER_EMG_RATE_HZ, nperseg=500)[1])
        for marker, next_marker in zip(recording.markers[:-1], recording.markers[1:]):
            if marker.label in MOVEMENT_LABELS:
                part = slice(round(marker.time_s * KUEPER_EMG_RATE_HZ), round(next_marker.time_s * KUEPER_EMG_RATE_HZ))
                rms[marker.label].append(np.sqrt((emg_uv[:, part] ** 2).mean(axis=1)))
    return dict(rms={label: np.median(values, axis=0) for label, values in rms.items()},
                trials={key: np.array(epochs) for key, epochs in trials.items()}, spectrum=np.mean(spectra, axis=0))


# ── Fitting ───────────────────────────────────────────────────────────────────────────────────────────
def fit_simulator_model(biomed: Mapping[str, dict], kueper: Mapping[str, dict],
                        simulator_config: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Return every array of the simulator model.

    Inputs:
        biomed, kueper: person code -> output of measure_biomed_person / measure_kueper_person.
        simulator_config: dict from config/simulator.yaml (its simulator_model_file is not read).
    Output: name -> array, ready for np.savez (load_simulator_model gives the same dict back).
    Assumptions: A27, A28, A30, A31.
    """
    people = list(biomed.values())
    model = {
        "biomed_people": np.array(list(biomed)), "kueper_people": np.array(list(kueper)),
        "eeg_site_names": np.array(people[0]["names"]), "eeg_frequency_step_hz": np.array(0.5),
        "eeg_cross_spectra": np.array([person["spectrum"] for person in people]).astype("complex64"),
        **_fit_emg(people, list(kueper.values())),
    }
    # Step 1: mean curves; level changes of 0 for now.
    for band_name in MEASURED_BANDS_HZ:
        for label, curves in _mean_rhythm_curves(people, band_name).items():
            model[f"eeg_mean_{band_name}_{label}"] = curves
    # Step 2: noise alone also makes the measured level vary; measure how much, or it would be added twice.
    steady_model = dict(model)
    for band_name in MEASURED_BANDS_HZ:
        for label in MOVEMENT_LABELS:
            steady_model[f"eeg_mean_{band_name}_{label}"] = np.zeros((len(people), 16, 30))
        steady_model |= {f"eeg_site_root_{band_name}": np.zeros((16, 16)), f"eeg_time_root_{band_name}": np.zeros((30, 30)),
                         f"eeg_own_size_{band_name}": np.zeros(len(people))}
    steady_people = _steady_people(steady_model, simulator_config)
    # Step 3: trial-to-trial changes = what real people show minus what noise alone gives.
    for band_name in MEASURED_BANDS_HZ:
        (site_real, time_real), (site_steady, time_steady) = (
            _trial_covariance(group, band_name) for group in (people, steady_people))
        site_change, time_change = site_real - site_steady, time_real - time_steady
        size = np.mean([np.diag(site_change).mean(), np.diag(time_change).mean()])
        own_variance = np.array([np.diag(_trial_covariance([person], band_name)[0]).mean() for person in people])
        model[f"eeg_site_root_{band_name}"] = _matrix_root(site_change) / size ** 0.25
        model[f"eeg_time_root_{band_name}"] = _matrix_root(time_change) / size ** 0.25
        model[f"eeg_own_size_{band_name}"] = np.sqrt(np.clip(own_variance - np.diag(site_steady).mean(), 0, None) / size)
    return model


def _mean_rhythm_curves(people, band_name):
    """{movement: people x 16 x 30 mean log level}, 0 = the person's level before the cue.

    Both movements share one site pattern plus an equal shift of all sites; the flexion-extension difference between
    sites is kept only as far as it is larger than trial-to-trial chance (about half the people: not at all; A20).
    """
    curves = np.array([[person["logs"][band_name, label].mean(axis=0) for label in MOVEMENT_LABELS] for person in people])
    padded = np.pad(curves, [(0, 0)] * 3 + [(1, 1)], mode="edge")
    curves = (padded[..., :-2] + padded[..., 1:-1] + padded[..., 2:]) / 3
    curves -= curves[..., :6].mean(axis=(1, 3), keepdims=True)
    shared = curves.mean(axis=1)
    while_moving = np.interp(np.arange(30), [6, 9, 21, 24], [0, 1, 1, 0])
    half_difference = np.array([_reliable_site_difference(p, band_name) for p in people])[:, :, None] * while_moving / 2
    return {label: shared + (curves[:, idx] - shared).mean(axis=1, keepdims=True) + sign * half_difference
            for idx, (label, sign) in enumerate(zip(MOVEMENT_LABELS, (1, -1)))}


def _reliable_site_difference(person, band_name):
    """Flexion minus extension per site (0.5-2.5 s), shrunk to the share that is larger than chance."""
    trials = [person["logs"][band_name, label][:, :, 10:20].mean(axis=2) for label in MOVEMENT_LABELS]
    trials = [values - values.mean(axis=1, keepdims=True) for values in trials]
    difference = trials[0].mean(axis=0) - trials[1].mean(axis=0)
    chance = 2 * np.mean([values.var(axis=0, ddof=1) / len(values) for values in trials])
    return max(0.0, 1 - chance / np.mean(difference ** 2)) * difference


def _trial_covariance(people, band_name):
    """How the log level varies together across trials: over sites (16 x 16) and over time (30 x 30)."""
    changes = np.concatenate([person["logs"][band_name, label] - person["logs"][band_name, label].mean(axis=0)
                              for person in people for label in MOVEMENT_LABELS])
    return (np.einsum("nat,nbt->ab", changes, changes) / (len(changes) * changes.shape[2]),
            np.einsum("nas,nat->st", changes, changes) / (len(changes) * changes.shape[1]))


def _matrix_root(covariance):
    """Root R with R @ R.T = covariance (negative eigenvalues, which are estimation noise, set to 0)."""
    values, vectors = np.linalg.eigh(covariance)
    return vectors * np.sqrt(np.clip(values, 0, None))


def biomed_like_protocol(random_generator, trial_count=STEADY_TRIALS):
    """(phases, cues by movement, duration s) with Biomed_SPC timing: 2 s fixation, 3 s cue, 1-2 s pause; no load."""
    phases, cues, time_s = [], {label: [] for label in MOVEMENT_LABELS}, 0.0
    for trial_idx in range(trial_count):
        label, rest_s = MOVEMENT_LABELS[trial_idx % 2], 2.0 + (random_generator.uniform(1, 2) if trial_idx else 0)
        phases += [ProtocolPhase(time_s, rest_s, "rest", False), ProtocolPhase(time_s + rest_s, 3.0, label, False)]
        cues[label].append(time_s + rest_s)
        time_s += rest_s + 3.0
    phases.append(ProtocolPhase(time_s, 6.0, "rest", False))
    return phases, cues, time_s + 6.0


def _steady_people(steady_model, simulator_config):
    """[{"logs"}] of simulated people whose rhythm level never changes."""
    people = []
    with tempfile.TemporaryDirectory() as folder:
        model_file = Path(folder) / "steady_model.npz"
        np.savez(model_file, **steady_model)
        config = dict(simulator_config, simulator_model_file=str(model_file))
        for seed in range(STEADY_PEOPLE):
            random_generator = np.random.default_rng(1000 + seed)
            phases, cues, duration_s = biomed_like_protocol(random_generator)
            eeg_uv = simulate_eeg(phases, round(duration_s * EEG_RATE_HZ), EEG_RATE_HZ,
                                  steady_model["eeg_site_names"].tolist(), config, random_generator)
            people.append({"logs": rhythm_log_levels([(eeg_uv, cues)])})
    return people


def _fit_emg(biomed_people, kueper_people):
    """The emg_* arrays: per person mean log level curves, trial-to-trial roots, spectra and biceps size."""
    # Step 1: jitter of the measured level when the muscle is steady (noise only).
    spectra = np.array([person["spectrum"] for person in kueper_people])
    sample_count, random_generator = 1200 * KUEPER_EMG_RATE_HZ, np.random.default_rng(0)
    amplitude = np.sqrt(np.interp(np.fft.rfftfreq(sample_count, 1 / KUEPER_EMG_RATE_HZ), np.arange(251) * 2.0,
                                  spectra.mean(axis=0)[0]))
    noise = np.fft.irfft(amplitude * np.exp(2j * np.pi * random_generator.random(amplitude.size)), sample_count)
    steady = emg_envelope(noise / noise.std(), KUEPER_EMG_RATE_HZ)
    epoch_bins = round(EPOCH_S / EMG_LEVEL_BIN_S)
    jitter = {"triceps": np.cov(np.log(steady).reshape(-1, epoch_bins).T),
              "biceps": np.cov(np.log(bridge_heartbeats(steady, np.arange(0.4, 1200, 0.8))).reshape(-1, epoch_bins).T)}

    # Step 2: mean curve per person and pooled trial-to-trial covariance, jitter taken out.
    arrays = {"emg_spectra": spectra,
              "emg_biceps_log_level_uv": np.log([person["rms"]["flexion"][0] for person in kueper_people])}
    for label in MOVEMENT_LABELS:
        logs_by_muscle = {"biceps": [np.log(person["biceps"][label]) for person in biomed_people],
                          "triceps": [np.log(person["trials"]["triceps", label]) for person in kueper_people]}
        # Biceps relative to that person's rest before flexion (units unknown, A31); triceps in µV.
        zeros = {"biceps": [np.log(person["biceps"]["flexion"][:, :REST_EMG_BINS]).mean() for person in biomed_people],
                 "triceps": [0.0] * len(kueper_people)}
        for muscle, logs in logs_by_muscle.items():
            changes = np.vstack([trials - trials.mean(axis=0) for trials in logs])
            arrays[f"emg_mean_{muscle}_{label}"] = np.array(
                [trials.mean(axis=0) - zero for trials, zero in zip(logs, zeros[muscle])])
            arrays[f"emg_root_{muscle}_{label}"] = _matrix_root(np.cov(changes.T) - jitter[muscle])
    return arrays


def save_simulator_model(model: Mapping[str, np.ndarray], output_path: Path) -> None:
    """Write the model; decimals are cut to float32 (about 5 MB instead of 10)."""
    np.savez_compressed(output_path, **{name: values.astype("f4") if values.dtype == np.float64 else values
                                        for name, values in model.items()})


def main(arguments: Sequence[str] | None = None) -> None:
    """Command line: measure everybody except --exclude, fit, write --output."""
    simulator_config = load_simulator_config()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--exclude", nargs="*", default=[], help="person codes to leave out")
    parser.add_argument("--output", type=Path, default=REPOSITORY_ROOT / simulator_config["simulator_model_file"])
    options = parser.parse_args(arguments)
    unknown = set(options.exclude) - set(BIOMED_PEOPLE + KUEPER_PEOPLE)
    if unknown:
        parser.error(f"unknown person codes: {sorted(unknown)}")
    biomed_codes, kueper_codes = ([code for code in codes if code not in options.exclude]
                                  for codes in (BIOMED_PEOPLE, KUEPER_PEOPLE))
    with ProcessPoolExecutor(WORKERS) as pool:
        biomed = dict(zip(biomed_codes, pool.map(measure_biomed_person, biomed_codes)))
        kueper = dict(zip(kueper_codes, pool.map(measure_kueper_person, kueper_codes)))
    save_simulator_model(fit_simulator_model(biomed, kueper, simulator_config), options.output)
    print(f"wrote {options.output}: fitted on {biomed_codes} and {kueper_codes}")


if __name__ == "__main__":
    main()
