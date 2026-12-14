"""Save each notebook's headline numbers as a small JSON file.

The notebooks write their final test-set results with :func:`save_records`.
The README results table and the last notebook read those files with
:func:`load_records`, so every place that quotes a number quotes the same
measured value instead of a hand-copied one.
"""

from __future__ import annotations

import json
import math
import numbers
from pathlib import Path
from typing import Any

from backburner.datasets import data_dir

__all__ = ["load_records", "results_dir", "save_records"]


def results_dir() -> Path:
    """Return ``examples/results`` in the repository, creating it if needed."""
    path = data_dir().parent / "examples" / "results"
    path.mkdir(parents=True, exist_ok=True)
    return path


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
    if not name or not all(ch.isalnum() or ch in "-_" for ch in name):
        raise ValueError(
            f"Invalid results name {name!r}; use letters, digits, '-' and '_'."
        )
    if not records:
        raise ValueError("records is empty.")
    cleaned = []
    keys: list[str] | None = None
    for record in records:
        if not isinstance(record, dict):
            raise TypeError("Each record must be a dict.")
        if keys is None:
            keys = list(record)
        elif list(record) != keys:
            raise ValueError("All records must have the same keys in the same order.")
        cleaned.append({key: _clean(value, key) for key, value in record.items()})
    path = results_dir() / f"{name}.json"
    path.write_text(json.dumps(cleaned, indent=2) + "\n", encoding="utf-8")
    return path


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
    """
    path = results_dir() / f"{name}.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Execute the notebook that produces it "
            "(uv run python scripts/build_notebooks.py)."
        )
    return json.loads(path.read_text(encoding="utf-8"))
