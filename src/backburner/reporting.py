"""Save each notebook's headline numbers as a small JSON file.

Notebooks write result rows with :func:`save_records`. Later notebooks and
the offline report read those files. Set `BACKBURNER_RESULTS_DIR` to isolate
a reproduction run from the checked-in evidence.
"""

from __future__ import annotations

import json
import math
import numbers
import os
from pathlib import Path
from typing import Any

from backburner.datasets import data_dir

__all__ = ["load_records", "results_dir", "save_records"]


def results_dir() -> Path:
    """Return the results directory selected for this run.

    Returns
    -------
    pathlib.Path
        The ``BACKBURNER_RESULTS_DIR`` override, or ``examples/results``
        beside the data directory. Missing folders are created on save.
    """
    override = os.environ.get("BACKBURNER_RESULTS_DIR")
    if override:
        return Path(override)
    return data_dir().parent / "examples" / "results"


def _results_path(name: str) -> Path:
    if (
        not isinstance(name, str)
        or not name
        or not all(ch.isalnum() or ch in "-_" for ch in name)
    ):
        raise ValueError(
            f"Invalid results name {name!r}. Use letters, digits, '-' and '_'."
        )
    return results_dir() / f"{name}.json"


def _clean(value: Any, key: str) -> Any:
    """Convert one value to a JSON-safe primitive or raise."""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        number = float(value)
        return number if math.isfinite(number) else None
    raise TypeError(
        f"Field {key!r} has unsupported type {type(value).__name__}; records "
        "must hold only strings, numbers, booleans or None."
    )


def save_records(name: str, records: list[dict[str, Any]]) -> Path:
    """Write a list of flat result records to ``examples/results/<name>.json``.

    Parameters
    ----------
    name : str
        File stem, for example ``"01_fare_linear_regression"``. Letters,
        digits, ``-`` and ``_`` only.
    records : list of dict
        One flat dictionary per result row. Every record must have the same
        keys. Values must be strings, numbers, booleans or ``None``;
        non-finite numbers are stored as ``null``.

    Returns
    -------
    pathlib.Path
        The file written.

    Raises
    ------
    ValueError
        If the name is invalid, ``records`` is empty, or keys differ.
    TypeError
        If a record is not a dict or holds a nested or unsupported value.
    """
    path = _results_path(name)
    cleaned = _validate_records(records)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(cleaned, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return path


def _validate_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not isinstance(records, list):
        raise TypeError("Records must be a list of dictionaries.")
    if not records:
        raise ValueError("records is empty.")
    cleaned = []
    keys: list[str] | None = None
    for record in records:
        if not isinstance(record, dict):
            raise TypeError("Each record must be a dict.")
        if not record or not all(isinstance(key, str) for key in record):
            raise ValueError("Each record needs at least one field and string keys.")
        if keys is None:
            keys = list(record)
        elif list(record) != keys:
            raise ValueError("All records must have the same keys in the same order.")
        cleaned.append({key: _clean(value, key) for key, value in record.items()})
    return cleaned


def load_records(name: str) -> list[dict[str, Any]]:
    """Read records previously written by :func:`save_records`.

    Parameters
    ----------
    name : str
        File stem used when saving.

    Returns
    -------
    list of dict

    Raises
    ------
    FileNotFoundError
        If no such results file exists (run the notebook that writes it).
    ValueError
        If the name, file contents or field names are invalid.
    TypeError
        If the file is not a list of flat records.
    """
    path = _results_path(name)
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Execute the notebook that produces it "
            "(uv run python scripts/build_notebooks.py)."
        )
    return _validate_records(json.loads(path.read_text(encoding="utf-8")))
