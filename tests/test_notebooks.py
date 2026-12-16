"""Checks on the example notebooks.

These tests do not replace the package tests: they only make sure that every
notebook is a complete, reproducible case study. Fast structural checks run
in the default test session. Executing every notebook from a clean kernel is
slow, so that test carries the ``notebooks`` marker and runs with
``pytest -m notebooks``.
"""

from __future__ import annotations

import ast
import json
import math
import re
import shutil
from pathlib import Path

import jupytext
import nbformat
import pytest
from nbclient import NotebookClient

REPO = Path(__file__).resolve().parents[1]
EXAMPLES = REPO / "examples"
SOURCES = sorted((EXAMPLES / "_src").glob("*.py"))
IDS = [source.stem for source in SOURCES]

# Level-2 headings every notebook needs, in order (see docs/NOTEBOOK_GUIDE.md).
REQUIRED_SECTIONS = [
    (1, r"question"),
    (2, r"data"),
    (3, r"explor"),
    (4, r"method"),
    (5, r"split"),
    (6, r"model"),
    (7, r"evaluat"),
    (8, r"limit|failure"),
    (9, r"decide"),
]
MACHINE_PATHS = re.compile(r"/home/\w|/Users/\w|/jfs/|/tmp/\w|[A-Za-z]:\\\\")


def _executed(source: Path) -> nbformat.NotebookNode:
    path = EXAMPLES / f"{source.stem}.ipynb"
    assert path.is_file(), (
        f"{path.name} is missing; run `uv run python scripts/build_notebooks.py`."
    )
    return nbformat.read(path, as_version=4)


def _cells(notebook: nbformat.NotebookNode, kind: str) -> list[str]:
    return [cell.source for cell in notebook.cells if cell.cell_type == kind]


REQUIRED_MODELS = {
    "01": {"LinearRegression"},
    "02": {
        "KNeighborsRegressor",
        "DecisionTreeRegressor",
        "RandomForestRegressor",
        "GradientBoostingRegressor",
    },
    "03": {"LogisticRegression"},
    "04": {
        "DecisionTreeClassifier",
        "RandomForestClassifier",
        "AdaBoostClassifier",
        "GradientBoostingClassifier",
    },
    "05": {"MLPClassifier", "MLPRegressor"},
    "06": {"PCA", "KNeighborsClassifier"},
    "07": {"KMeans", "DBSCAN"},
    "08": {"LogisticRegression"},
}


def test_complete_notebook_index() -> None:
    assert [source.stem[:2] for source in SOURCES] == list(REQUIRED_MODELS)
    assert sorted(p.stem for p in EXAMPLES.glob("*.ipynb")) == IDS
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    for name in IDS:
        assert f"(examples/{name}.ipynb)" in readme


@pytest.mark.parametrize("source", SOURCES, ids=IDS)
def test_required_estimators_are_imported_and_used(source: Path) -> None:
    tree = ast.parse(source.read_text(encoding="utf-8"))
    imported = {
        item.name: item.asname or item.name
        for statement in ast.walk(tree)
        if isinstance(statement, ast.ImportFrom)
        and (statement.module or "").startswith("backburner.")
        for item in statement.names
    }
    called = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    for estimator in REQUIRED_MODELS[source.stem[:2]]:
        assert estimator in imported and imported[estimator] in called, estimator


@pytest.mark.parametrize("source", SOURCES, ids=IDS)
def test_notebook_is_valid_and_matches_its_source(source: Path) -> None:
    notebook = _executed(source)
    nbformat.validate(notebook)
    from_source = jupytext.read(source)
    built = [(c.cell_type, c.source) for c in notebook.cells]
    expected = [(c.cell_type, c.source) for c in from_source.cells]
    assert built == expected, (
        f"{source.stem}.ipynb is out of date with its source; rebuild it with "
        f"`uv run python scripts/build_notebooks.py {source.stem[:2]}`."
    )


@pytest.mark.parametrize("source", SOURCES, ids=IDS)
def test_notebook_has_the_required_sections_in_order(source: Path) -> None:
    notebook = _executed(source)
    last = notebook.cells[-1]
    assert last.cell_type == "markdown" and "## 9." in last.source, (
        "End with the answer to the applied question, after all result tables."
    )
    markdown = "\n".join(_cells(notebook, "markdown"))
    headings = re.findall(r"^## (\d+)\. (.+)$", markdown, flags=re.MULTILINE)
    numbers = [int(number) for number, _ in headings]
    assert numbers == sorted(numbers), f"Sections out of order: {numbers}"
    titles = {int(number): title.lower() for number, title in headings}
    for number, pattern in REQUIRED_SECTIONS:
        assert number in titles, f"Missing section '## {number}.'"
        assert re.search(pattern, titles[number]), (
            f"Section {number} is titled {titles[number]!r}; expected it to "
            f"match /{pattern}/."
        )
    assert markdown.lstrip().startswith("# "), "The notebook needs a title."


@pytest.mark.parametrize("source", SOURCES, ids=IDS)
def test_notebook_uses_the_package_and_defines_no_models(source: Path) -> None:
    code_cells = _cells(_executed(source), "code")
    code = "\n".join(code_cells)
    assert re.search(r"^from backburner[.\w]* import ", code, flags=re.MULTILINE)
    assert "%matplotlib inline" in code_cells[0]
    # Estimators live in src/, never in a notebook.
    assert not re.search(r"^\s*class \w+", code, flags=re.MULTILINE), (
        "Notebooks must not define classes; move the code into src/backburner."
    )
    assert not re.search(r"def (fit|predict|transform)\(", code)
    # A trusted library may appear only in a cell labeled as a reference check.
    for cell in code_cells:
        if re.search(r"^\s*(from|import) sklearn", cell, flags=re.MULTILINE):
            assert re.search(r"reference", cell, flags=re.IGNORECASE), (
                "scikit-learn is imported in a cell that is not labeled as a "
                "reference comparison."
            )


@pytest.mark.parametrize("source", SOURCES, ids=IDS)
def test_notebook_was_executed_cleanly_with_figures(source: Path) -> None:
    notebook = _executed(source)
    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    counts = [cell.execution_count for cell in code_cells]
    assert counts == list(range(1, len(code_cells) + 1)), (
        "Cells were not executed top to bottom from a clean kernel."
    )
    n_images = 0
    for cell in code_cells:
        for output in cell.get("outputs", []):
            assert output.output_type != "error", f"Stored error: {output.get('ename')}"
            if output.output_type == "stream" and output.name == "stderr":
                assert "Traceback" not in output.text
            n_images += "image/png" in output.get("data", {})
    assert n_images >= 3, f"Only {n_images} figure(s) rendered; expected at least 3."


@pytest.mark.parametrize("source", SOURCES, ids=IDS)
def test_notebook_has_no_machine_specific_paths_or_secrets(source: Path) -> None:
    text = (EXAMPLES / f"{source.stem}.ipynb").read_text(encoding="utf-8")
    match = MACHINE_PATHS.search(text)
    assert match is None, f"Machine-specific path in notebook: {match.group(0)!r}"
    assert not re.search(r"(api[_-]?key|secret|token)\s*=\s*['\"]\w+", text, re.I)


@pytest.mark.notebooks
@pytest.mark.parametrize("source", SOURCES, ids=IDS)
def test_notebook_executes_from_a_clean_kernel(
    source: Path, tmp_path: Path, monkeypatch
) -> None:
    # Run the actual submission. Isolate outputs and supply only the upstream
    # tables needed for the two cross-notebook comparisons.
    number = source.stem[:2]
    results = EXAMPLES / "results"
    for dependency in {"02": ["01_fare_models"], "08": ["03_wait_models"]}.get(
        number, []
    ):
        shutil.copy(results / f"{dependency}.json", tmp_path)
    (target,) = results.glob(f"{number}_*.json")
    monkeypatch.setenv("BACKBURNER_RESULTS_DIR", str(tmp_path))
    monkeypatch.delenv("MPLBACKEND", raising=False)
    notebook = _executed(source)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    client = NotebookClient(
        notebook,
        timeout=1800,
        kernel_name="python3",
        resources={"metadata": {"path": str(EXAMPLES)}},
    )
    client.execute()
    images = sum(
        "image/png" in output.get("data", {})
        for cell in notebook.cells
        if cell.cell_type == "code"
        for output in cell.get("outputs", [])
    )
    assert images >= 3
    fresh = json.loads((tmp_path / target.name).read_text(encoding="utf-8"))
    stored = json.loads(target.read_text(encoding="utf-8"))
    for actual, expected in zip(fresh, stored, strict=True):
        assert actual.keys() == expected.keys()
        for field, value in expected.items():
            if isinstance(value, float):
                assert math.isfinite(actual[field]), (source, field)
                # Reproduce the fixed numerical benchmarks. Tree ties, PCA
                # bases and stochastic optimizers can vary by BLAS backend.
                model = expected.get("model", "")
                stable = model.startswith(("Baseline:", "Always ")) or model in {
                    "Linear regression",
                    "Logistic regression",
                }
                if stable or expected.get("task", "").startswith("flight ranking"):
                    assert actual[field] == pytest.approx(value, abs=1e-6), (
                        source,
                        model,
                        field,
                    )
            elif field not in {"params", "n_clusters"}:
                assert actual[field] == value, (source, field)
