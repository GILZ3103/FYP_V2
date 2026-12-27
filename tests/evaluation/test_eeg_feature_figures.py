"""Tests of the M4 figure helpers: summary table parser and CSP flexion share (synthetic input only)."""

import numpy as np
import pytest

from source_code.evaluation.eeg_feature_figures import flexion_shares, parse_tables


def test_parse_tables():
    text = "text\n\n| Person | Bank order |\n|---|---|\n| S01 | 4 |\n\n| Site | Ratio |\n|---|---|\n| C3 | 0.003 |\n"
    assert parse_tables(text) == [[{"Person": "S01", "Bank order": "4"}], [{"Site": "C3", "Ratio": "0.003"}]]


def test_flexion_shares():
    flexion, extension = np.diag([4.0, 1.0, 1.0, 1.0]), np.diag([1.0, 1.0, 1.0, 4.0])
    fitted = np.array([flexion, extension])
    assert flexion_shares(fitted, fitted) == pytest.approx([0.8, 0.2])
    assert flexion_shares(fitted, np.array([np.eye(4), np.eye(4)])) == pytest.approx([0.5, 0.5])
