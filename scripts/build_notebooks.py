"""Convert the notebook sources to executed ``.ipynb`` files.

Each notebook is authored as a plain Python file in jupytext "percent"
format under ``examples/_src/``. Plain text keeps diffs reviewable. This
script turns a source into ``examples/<name>.ipynb`` and executes it from a
clean kernel so the committed notebook always shows outputs that the current
package actually produced.

Usage
-----
    uv run python scripts/build_notebooks.py            # all notebooks
    uv run python scripts/build_notebooks.py 01 03      # by name prefix
    uv run python scripts/build_notebooks.py --no-execute
"""

from __future__ import annotations

import argparse
import hashlib
import os
import time
from pathlib import Path

import jupytext
from nbclient import NotebookClient

REPO = Path(__file__).resolve().parents[1]
SOURCES = REPO / "examples" / "_src"
OUTPUT = REPO / "examples"


def build(source: Path, execute: bool, timeout: int) -> Path:
    """Convert one percent-format source to a notebook, optionally executing it."""
    notebook = jupytext.read(source)
    notebook.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    notebook.metadata.pop("jupytext", None)
    # Stable cell ids and no per-cell timestamps keep rebuild diffs readable.
    for index, cell in enumerate(notebook.cells):
        key = f"{source.stem}:{index}".encode()
        cell.id = hashlib.sha256(key).hexdigest()[:12]
    if execute:
        # Some machines export MPLBACKEND=Agg, which the kernel would inherit
        # and which silently suppresses inline figures.
        os.environ.pop("MPLBACKEND", None)
        client = NotebookClient(
            notebook,
            timeout=timeout,
            record_timing=False,
            kernel_name="python3",
            resources={"metadata": {"path": str(OUTPUT)}},
        )
        client.execute()
    target = OUTPUT / f"{source.stem}.ipynb"
    jupytext.write(notebook, target, fmt="ipynb")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("prefixes", nargs="*", help="Name prefixes, e.g. 01 03.")
    parser.add_argument("--no-execute", action="store_true")
    parser.add_argument("--timeout", type=int, default=1800, help="Seconds per cell.")
    args = parser.parse_args()

    sources = sorted(SOURCES.glob("*.py"))
    if args.prefixes:
        sources = [s for s in sources if s.name.startswith(tuple(args.prefixes))]
    if not sources:
        raise SystemExit("No notebook sources matched.")
    for source in sources:
        start = time.perf_counter()
        target = build(source, execute=not args.no_execute, timeout=args.timeout)
        elapsed = time.perf_counter() - start
        print(f"{target.relative_to(REPO)}  ({elapsed:.1f}s)")


if __name__ == "__main__":
    main()
