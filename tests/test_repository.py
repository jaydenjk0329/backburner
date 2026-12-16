"""Cross-check the public repository, package boundary and reported results."""

from __future__ import annotations

import ast
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest

from backburner.reporting import load_records

ROOT = Path(__file__).resolve().parents[1]


def test_estimators_do_not_import_reference_libraries() -> None:
    """Check Python imports, including aliases and multiline statements."""
    for path in (ROOT / "src").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imports = set()
        for statement in ast.walk(tree):
            if isinstance(statement, ast.Import):
                imports.update(module.name.split(".")[0] for module in statement.names)
            elif isinstance(statement, ast.ImportFrom) and statement.module:
                imports.add(statement.module.split(".")[0])
        assert not imports.intersection({"sklearn", "scipy"}), path


def test_documentation_links_resolve_in_a_clone() -> None:
    guides = [*ROOT.glob("*.md"), *ROOT.glob("docs/*.md"), ROOT / "data/README.md"]
    for path in guides:
        links = re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8"))
        for link in links:
            url = urlsplit(link)
            if not url.scheme and url.path:
                target = (path.parent / unquote(url.path)).resolve()
                assert target.is_relative_to(ROOT) and target.exists(), (path, link)


def test_same_frozen_estimators_give_same_baseline_in_each_case_study() -> None:
    def linear(stem: str) -> dict:
        return next(
            row
            for row in load_records(stem)
            if row["model"] == "Linear regression"
            and row["features"] == "ticket + market"
        )

    first = linear("01_fare_models")
    second = linear("02_fare_models")
    for metric in ("n_test", "mae", "rmse", "r2"):
        assert second[metric] == pytest.approx(first[metric])

    def logistic(stem: str) -> dict:
        return next(
            row for row in load_records(stem) if row["model"] == "Logistic regression"
        )

    reference = logistic("03_wait_models")
    for stem in ("04_wait_models", "05_wait_models"):
        comparison = logistic(stem)
        for key in (
            "n_test",
            "roc_auc",
            "log_loss",
            "threshold",
            "mean_saving_vs_book_now",
            "saving_ci_low",
            "saving_ci_high",
        ):
            assert comparison[key] == pytest.approx(reference[key]), (stem, key)
