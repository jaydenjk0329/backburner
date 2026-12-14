"""Tests for backburner.reporting (notebook result files)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from backburner import reporting


@pytest.fixture(autouse=True)
def _isolated_results_dir(tmp_path, monkeypatch) -> None:
    """Point the results folder at a temp dir so tests never touch the repo."""
    monkeypatch.setattr(reporting, "results_dir", lambda: tmp_path)


def test_roundtrip_and_numpy_scalars(tmp_path) -> None:
    records = [
        {"model": "Linear regression", "mae": np.float64(70.5), "n": np.int64(15000)},
        {"model": "Baseline", "mae": 82.25, "n": 15000},
    ]
    path = reporting.save_records("01_demo", records)
    assert path == tmp_path / "01_demo.json"
    loaded = reporting.load_records("01_demo")
    assert loaded == [
        {"model": "Linear regression", "mae": 70.5, "n": 15000},
        {"model": "Baseline", "mae": 82.25, "n": 15000},
    ]
    assert isinstance(loaded[0]["n"], int)
    assert path.read_text(encoding="utf-8").endswith("\n")


def test_non_finite_numbers_become_null(tmp_path) -> None:
    reporting.save_records(
        "nan_case", [{"a": float("nan"), "b": float("inf"), "c": None}]
    )
    raw = json.loads((tmp_path / "nan_case.json").read_text(encoding="utf-8"))
    assert raw == [{"a": None, "b": None, "c": None}]


@pytest.mark.parametrize("name", ["", "../escape", "has space", "a/b"])
def test_invalid_names(name) -> None:
    with pytest.raises(ValueError, match="Invalid results name"):
        reporting.save_records(name, [{"a": 1}])


def test_invalid_records() -> None:
    with pytest.raises(ValueError, match="empty"):
        reporting.save_records("x", [])
    with pytest.raises(ValueError, match="same keys"):
        reporting.save_records("x", [{"a": 1}, {"b": 2}])
    with pytest.raises(TypeError, match="must be a dict"):
        reporting.save_records("x", [("a", 1)])
    with pytest.raises(TypeError, match="unsupported type"):
        reporting.save_records("x", [{"a": [1, 2]}])


def test_missing_file_points_to_the_build_command() -> None:
    with pytest.raises(FileNotFoundError, match="build_notebooks"):
        reporting.load_records("never_written")
