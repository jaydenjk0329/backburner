"""Tests for the backburner CLI."""

from __future__ import annotations

import subprocess
import sys

import pytest

from backburner.cli import main


def test_main_help_exits_zero() -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0


def test_triage_help_exits_zero() -> None:
    with pytest.raises(SystemExit) as exc:
        main(["triage", "--help"])
    assert exc.value.code == 0


def test_eval_help_exits_zero() -> None:
    with pytest.raises(SystemExit) as exc:
        main(["eval", "--help"])
    assert exc.value.code == 0


def test_triage_runs_on_subsample() -> None:
    code = main(["triage", "--top-n", "5", "--max-train", "400", "--max-test", "150"])
    assert code == 0


def test_console_script_help() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "backburner.cli", "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "triage" in result.stdout
    assert "eval" in result.stdout
    assert "serve" in result.stdout


def test_serve_help_exits_zero() -> None:
    with pytest.raises(SystemExit) as exc:
        main(["serve", "--help"])
    assert exc.value.code == 0
