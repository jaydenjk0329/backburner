"""Locate the processed data files without hard-coding machine paths."""

from __future__ import annotations

import os
from pathlib import Path

__all__ = ["data_dir", "processed_path"]

_ENV_VAR = "BACKBURNER_DATA_DIR"


def data_dir() -> Path:
    """Return the repository's ``data`` directory.

    Resolution order:

    1. the ``BACKBURNER_DATA_DIR`` environment variable, if set;
    2. the nearest ``data/processed`` directory found by walking up from the
       current working directory (works from the repo root, ``examples/``
       and ``tests/``);
    3. the ``data`` directory next to ``src/`` in a source checkout.

    Returns
    -------
    pathlib.Path

    Raises
    ------
    FileNotFoundError
        If no data directory can be found.
    """
    override = os.environ.get(_ENV_VAR)
    if override:
        path = Path(override)
        if not path.is_dir():
            raise FileNotFoundError(f"{_ENV_VAR}={override!r} is not a directory.")
        return path
    here = Path.cwd().resolve()
    for folder in (here, *here.parents):
        if (folder / "data" / "processed").is_dir():
            return folder / "data"
    checkout = Path(__file__).resolve().parents[3] / "data"
    if (checkout / "processed").is_dir():
        return checkout
    raise FileNotFoundError(
        "Could not find the data directory. Run from inside the repository or "
        f"set {_ENV_VAR} to the folder that contains 'processed/'."
    )


def processed_path(filename: str) -> Path:
    """Return the path of a file under ``data/processed``.

    Parameters
    ----------
    filename : str
        File name, for example ``"flight_route_day.parquet"``.

    Returns
    -------
    pathlib.Path

    Raises
    ------
    FileNotFoundError
        If the file does not exist, with a pointer to the rebuild
        instructions.
    """
    path = data_dir() / "processed" / filename
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. See data/README.md for how to rebuild the "
            "processed tables from the public sources."
        )
    return path
