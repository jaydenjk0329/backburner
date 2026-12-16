"""Tests for the backburner CLI."""

from __future__ import annotations

import json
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


def test_eval_json_exit_code_reflects_ranking(capsys) -> None:
    code = main(
        [
            "eval",
            "--json",
            "--no-notebook-reference",
            "--max-train",
            "400",
            "--max-test",
            "150",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["notebook_reference"] is None
    assert payload["n_test"] == 150
    assert code == (0 if payload["ship_decision"]["ranking_useful"] else 1)


@pytest.mark.parametrize(
    ("command", "flag"), [("triage", "--top-n"), ("eval", "--max-test")]
)
def test_invalid_cli_size_returns_failure_without_traceback(
    command, flag, capsys
) -> None:
    assert main([command, flag, "0"]) == 2
    error = capsys.readouterr().err
    assert "failed" in error and "Traceback" not in error
