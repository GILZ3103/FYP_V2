"""Repository layout and git-ignore tests (REQ-M0-04, REQ-M0-05, REQ-M0-06).

MASTERPLAN section 12 folder layout; raw recordings never committed.
"""

import importlib
import subprocess
import tomllib
from pathlib import Path

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]

# MASTERPLAN section 12: every source_code/ sub-package.
SECTION_12_SOURCE_PACKAGES = (
    "common",
    "acquisition",
    "datasets",
    "datasets/simulator",
    "eeg",
    "eeg/prefilter",
    "eeg/fbcsp",
    "eeg/erd",
    "eeg/classifier",
    "emg",
    "emg/prefilter",
    "emg/activity_features",
    "emg/fatigue_features",
    "emg/classifier",
    "fatigue",
    "fusion",
    "coupling",
    "evaluation",
    "twin",
    "report",
)


def run_git_check_ignore(relative_path):
    """Return the exit code of `git check-ignore --no-index -q relative_path` (0 = ignored, 1 = tracked)."""
    completed_process = subprocess.run(
        ["git", "check-ignore", "--no-index", "-q", relative_path],
        cwd=REPOSITORY_ROOT,
        capture_output=True,
    )
    return completed_process.returncode


# REQ-M0-05: .gitignore excludes raw data, the virtual environment and caches.

@pytest.mark.parametrize(
    "relative_path",
    [
        "recordings/P01/x.xdf",
        ".venv/Scripts/python.exe",
        "source_code/common/__pycache__/config_loader.cpython-312.pyc",
        ".pytest_cache/v/cache/nodeids",
        ".ruff_cache/x",
        "Documentation/x.xdf",
        "source_code/eeg/prefilter/results/01_notch_filter/simulator/filtered_signal.npy",
        "source_code/fatigue/results/07_knn_fatigue_score/simulator/model.pkl",
        ".env",
        ".env.local",
    ],
)
def test_gitignore_excludes_path(relative_path):
    """REQ-M0-05: `git check-ignore` on relative_path returns 0 (ignored)."""
    assert run_git_check_ignore(relative_path) == 0


@pytest.mark.parametrize(
    "relative_path",
    [
        "config/session.yaml",
        "source_code/common/config_loader.py",
        "source_code/eeg/prefilter/results/01_notch_filter/simulator/summary.md",
        "source_code/eeg/prefilter/results/01_notch_filter/simulator/before_after_spectrum.png",
        "recordings/.gitkeep",
        "MASTERPLAN.md",
    ],
)
def test_gitignore_keeps_path_tracked(relative_path):
    """REQ-M0-05: `git check-ignore` on relative_path returns 1 (not ignored)."""
    assert run_git_check_ignore(relative_path) == 1


# REQ-M0-06: pytest runs from the repository root.

def test_pytest_configuration_runs_from_repo_root():
    """REQ-M0-06: pyproject.toml sets testpaths ["tests"] and puts "." on pythonpath."""
    with open(REPOSITORY_ROOT / "pyproject.toml", "rb") as pyproject_file:
        pytest_options = tomllib.load(pyproject_file)["tool"]["pytest"]["ini_options"]
    assert pytest_options["testpaths"] == ["tests"]
    assert "." in pytest_options["pythonpath"]


# REQ-M0-04: section 12 folder skeleton; tests/ mirrors source_code/.

@pytest.mark.parametrize("package_path", SECTION_12_SOURCE_PACKAGES)
def test_source_folder_is_a_package(package_path):
    """REQ-M0-04: source_code/<package_path>/__init__.py exists and the package imports."""
    assert (REPOSITORY_ROOT / "source_code" / package_path / "__init__.py").is_file()
    importlib.import_module("source_code." + package_path.replace("/", "."))


@pytest.mark.parametrize("package_path", SECTION_12_SOURCE_PACKAGES)
def test_tests_folder_mirrors_source_package(package_path):
    """REQ-M0-04: tests/<package_path>/__init__.py exists."""
    assert (REPOSITORY_ROOT / "tests" / package_path / "__init__.py").is_file()


def test_top_level_folders_exist():
    """REQ-M0-04: config/, apps/, recordings/, source_code/, tests/ exist; source_code/ and tests/ are packages."""
    for folder_name in ("config", "apps", "recordings", "source_code", "tests"):
        assert (REPOSITORY_ROOT / folder_name).is_dir(), folder_name
    assert (REPOSITORY_ROOT / "source_code" / "__init__.py").is_file()
    assert (REPOSITORY_ROOT / "tests" / "__init__.py").is_file()
