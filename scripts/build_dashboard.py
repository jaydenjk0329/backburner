"""Refresh the offline report from the eight saved notebook tables."""

from __future__ import annotations

import argparse
import json
import re
from html import escape
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
REPORT = EXAMPLES / "product_dashboard.html"
RESULTS = EXAMPLES / "results"
Row = dict[str, Any]


def money(amount: float, digits: int = 2) -> str:
    """Display a signed amount, with a proper minus sign before the currency."""
    return ("−" if amount < 0 else "") + f"${abs(amount):.{digits}f}"


def table(headers: list[str], rows: list[list[str]]) -> str:
    """Build a responsive table with row and column headers."""
    columns = "".join(f'<th scope="col">{escape(label)}</th>' for label in headers)
    lines = [
        '<div class="scroll"><table>',
        f"<thead><tr>{columns}</tr></thead><tbody>",
    ]
    for label, *cells in rows:
        values = "".join(f"<td>{escape(value)}</td>" for value in cells)
        lines.append(f'<tr><th scope="row">{escape(label)}</th>{values}</tr>')
    lines.append("</tbody></table></div>")
    return "\n".join(lines)


def ranking_chart(backlog: list[Row]) -> str:
    """Draw comparable bars and report the paired interval in percentage points."""
    by_model = {r["model"]: r for r in backlog}
    lines = ['<div class="figure">']
    for name in (
        "Rise probability",
        "Soonest departure first",
        "Random order (expected)",
    ):
        value = by_model[name]["value"]
        lines.append(
            f'<div class="row"><span>{escape(name)}</span><b>{value:.1%}</b>'
            f'<div class="track"><i class="fill" style="width:{value:.3%}">'
            "</i></div></div>"
        )
    gap = next(r for r in backlog if r["task"] == "flight ranking difference")
    low, high = gap["ci_low"], gap["ci_high"]
    lines.append(
        f"</div><p>Difference from earliest departure "
        f"<b>{100 * gap['value']:+.2f} percentage points</b> "
        f"(paired 95% interval {100 * low:+.2f} to {100 * high:+.2f}).</p>"
    )
    if low <= 0 <= high:
        lines.append(
            '<p class="note">The interval includes zero. Sorting by date '
            "remains a credible choice.</p>"
        )
    return "\n".join(lines)


def report_blocks() -> dict[str, str]:
    """Read the published outputs and prepare each named section of the report."""
    files = sorted(RESULTS.glob("[0-9][0-9]_*.json"))
    if [path.name[:2] for path in files] != [f"{i:02}" for i in range(1, 9)]:
        raise ValueError("Expected exactly one results file for each notebook.")
    data = [json.loads(path.read_text(encoding="utf-8")) for path in files]
    linear, prices, logit, trees, network, pages, groups, backlog = data
    booking = {r["model"]: r for r in trees if r["threshold"] is not None}
    booking.pop("Baseline: training base rate")
    logistic = next(r for r in logit if r["model"] == "Logistic regression")
    booking[logistic["model"]] = logistic
    booking["Neural network"] = next(
        r for r in network if r["model"] == "Neural network"
    )
    saving = (
        f'<span class="big">{money(logistic["mean_saving_vs_book_now"])}</span>'
        "<b>Mean saving per search</b>"
        f"<p>The logistic rule used a threshold of {logistic['threshold']:.2f} "
        f"on {logistic['n_test']:,} September searches. The 95% interval "
        f"ranges from {money(logistic['saving_ci_low'])} to "
        f"{money(logistic['saving_ci_high'])}.</p>"
    )
    booking_table = table(
        ["Rule", "ROC AUC", "Threshold", "Mean saving", "95% interval"],
        [
            [
                name,
                f"{r['roc_auc']:.3f}",
                f"{r['threshold']:.2f}",
                money(r["mean_saving_vs_book_now"], 3),
                f"{money(r['saving_ci_low'])} to {money(r['saving_ci_high'])}",
            ]
            for name, r in booking.items()
        ],
    )
    ticket = next(r for r in linear if r["features"] == "ticket only")
    fares = table(
        ["Method", "MAE", "RMSE"],
        [
            [
                "Linear · ticket only"
                if r is ticket
                else "Previous trip median"
                if r["features"] == "market"
                else r["model"],
                f"{r['mae']:.2f}",
                f"{r['rmse']:.2f}",
            ]
            for r in [ticket, *prices]
            if r is ticket or r["features"] != "ticket only"
        ],
    )
    types = table(
        ["Method", "Accuracy", "Macro-F1"],
        [[r["model"], f"{r['accuracy']:.1%}", f"{r['macro_f1']:.3f}"] for r in pages],
    )
    policy = next(
        r
        for r in backlog
        if r["task"] == "page bucket"
        and r["ci_low"] is not None
        and r["model"] == "Logistic regression on TF-IDF"
    )
    types += (
        f"<p>On {policy['n_test']} test pages the priority rule "
        f"agreed with the same rule applied to labeled types {policy['value']:.1%} "
        f"of the time (95% CI {policy['ci_low']:.1%}–{policy['ci_high']:.1%}).</p>"
    )
    news = table(
        ["Sample and method", "Headlines", "Clusters", "Noise", "ARI"],
        [
            [
                f"{r['params'].split(' (')[0].title()} · {r['method']}",
                f"{r['n_points']:,}",
                str(r["n_clusters"]),
                "—" if r["noise_share"] is None else f"{r['noise_share']:.1%}",
                f"{r['adjusted_rand_vs_story']:.3f}",
            ]
            for r in groups
        ],
    )
    links = " ".join(
        f'<a href="results/{escape(p.name)}">{p.name[:2]}</a>' for p in files
    )
    return {
        "ranking": ranking_chart(backlog),
        "saving": saving,
        "booking": booking_table,
        "fares": fares,
        "pages": types,
        "news": news,
        "sources": f'<p class="line">Notebook data {links}</p>',
    }


def render(template: str) -> str:
    """Replace only the marked result blocks so the layout stays editable."""
    for key, body in report_blocks().items():
        marker = rf"(<!-- begin {key} -->).*?(<!-- end {key} -->)"
        template, count = re.subn(
            marker,
            lambda m, body=body: f"{m[1]}\n{body}\n{m[2]}",
            template,
            flags=re.DOTALL,
        )
        if count != 1:
            raise ValueError(f"Expected one report block for {key!r}.")
    return template


def main() -> None:
    """Update the offline HTML or verify it in CI without changing files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    current = REPORT.read_text(encoding="utf-8")
    updated = render(current)
    if args.check and updated != current:
        raise SystemExit("Report is stale. Run python scripts/build_dashboard.py")
    if not args.check:
        REPORT.write_text(updated, encoding="utf-8")
    print(f"{REPORT.relative_to(ROOT)} matches all eight notebook result tables.")


if __name__ == "__main__":
    main()
