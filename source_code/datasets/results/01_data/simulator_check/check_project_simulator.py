"""Compare the PROJECT simulator (source_code/datasets/simulator/) with real people it was not fitted to, both ways.

Run: .venv/Scripts/python.exe source_code/datasets/results/01_data/simulator_check/check_project_simulator.py
Same measurements, groups and figures as the frozen trial try_new_simulator.py; writes to project_simulator/.
No fatigue here: the public data has none.
"""

import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[4])]
import try_new_simulator as trial  # noqa: E402
from source_code.datasets.simulator.eeg_simulator import simulate_eeg  # noqa: E402
from source_code.datasets.simulator.emg_simulator import simulate_emg  # noqa: E402
from source_code.datasets.simulator.fit_simulator_model import (  # noqa: E402
    biomed_like_protocol, fit_simulator_model, save_simulator_model,
)
from source_code.datasets.simulator.simulator_config import load_simulator_config  # noqa: E402

PEOPLE_PER_TEST = 32


def measured_person(job):
    """One simulated person of the project simulator, measured like a real one. job = (seed, model file, site names)."""
    seed, model_file, names = job
    rng = np.random.default_rng(seed)
    config = dict(load_simulator_config(), simulator_model_file=model_file)
    phases, cues, duration_s = biomed_like_protocol(rng)
    emg_uv = simulate_emg(phases, round(duration_s * trial.FS_EMG), trial.FS_EMG, config, rng)
    eeg_uv = simulate_eeg(phases, round(duration_s * trial.FS), trial.FS, names, config, rng)
    return trial.measure_simulated(eeg_uv, emg_uv, cues, duration_s)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    trial.HERE = HERE / "project_simulator"
    trial.HERE.mkdir(exist_ok=True)
    lines, tests = [], []

    def say(text):
        print(text, flush=True)
        lines.append(text)

    with ProcessPoolExecutor(4) as pool, tempfile.TemporaryDirectory() as folder:
        people = trial.measured_once(pool, trial.real_person, sum(trial.GROUPS, ()))
        kueper = trial.measured_once(pool, trial.kueper_person, sum(trial.KUEPER_GROUPS, ()))
        names = people["S01"]["names"]
        for test in (0, 1):
            say(f"===== TEST {test + 1}: fitted on {trial.GROUPS[test]}, compared with {trial.GROUPS[1 - test]}")
            model_file = Path(folder) / f"half_{test}.npz"
            save_simulator_model(fit_simulator_model({s: people[s] for s in trial.GROUPS[test]},
                                                     {s: kueper[s] for s in trial.KUEPER_GROUPS[test]},
                                                     load_simulator_config()), model_file)
            jobs = [(5000 + 100 * test + i, str(model_file), names) for i in range(PEOPLE_PER_TEST)]
            groups = {"real": [people[s] for s in trial.GROUPS[1 - test]], "new": list(pool.map(measured_person, jobs))}
            scores, envelopes = trial.compare(groups, [kueper[s] for s in trial.KUEPER_GROUPS[1 - test]],
                                              [people[s] for s in trial.GROUPS[test]], names, say)
            tests.append(scores)
            for label in trial.LABELS:
                for band in trial.BANDS_HZ:
                    trial.plot_sites(band, label, groups, names, "_test2" if test else "")
            trial.plot_emg(envelopes, groups, "_test2" if test else "")
    trial.plot_scores(tests)
    say("===== BOTH TESTS TOGETHER: median [lowest, highest], SD between people within a test")
    for name in tests[0]:
        parts = []
        for key in ("real", "new"):
            values = np.concatenate([test[name][key] for test in tests])
            spread = np.sqrt(np.mean([np.var(test[name][key], ddof=1) for test in tests]))
            parts.append(f"{key} {np.median(values):.2f} [{values.min():.2f}, {values.max():.2f}] SD {spread:.2f}")
        say(name.replace("\n", " ") + ": " + " | ".join(parts))
    (trial.HERE / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
