"""Command-line interface for Backburner triage and product eval."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from backburner.evals.fare_rise import format_eval_summary, run_fare_rise_eval
from backburner.product.triage import format_triage_summary, run_triage
from backburner.web.server import serve as serve_web
from backburner.web.session import DEFAULT_MAX_EVAL_ROWS, DEFAULT_MAX_TRAIN_ROWS

__all__ = ["main"]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="backburner",
        description=("Backburner triage — rank what to act on now vs what can wait."),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    triage = sub.add_parser(
        "triage",
        help="Fit fare-rise logistic regression and show a top-N triage table.",
    )
    triage.add_argument(
        "--top-n",
        type=int,
        default=15,
        help="Number of test trips to print (default: 15).",
    )
    triage.add_argument(
        "--max-train",
        type=int,
        default=None,
        help="Cap training rows (default: loader default 40,000).",
    )
    triage.add_argument(
        "--max-test",
        type=int,
        default=None,
        help="Cap validation and test rows (default: 15,000 each).",
    )

    eval_cmd = sub.add_parser(
        "eval",
        help="Evaluate the ranking and booking rule on historical searches.",
    )
    eval_cmd.add_argument(
        "--max-train",
        type=int,
        default=None,
        help="Cap training rows for a faster eval.",
    )
    eval_cmd.add_argument(
        "--max-test",
        type=int,
        default=None,
        help="Cap validation and test rows for a faster eval.",
    )
    eval_cmd.add_argument(
        "--json", action="store_true", help="Print only machine-readable JSON."
    )
    eval_cmd.add_argument(
        "--no-notebook-reference",
        action="store_true",
        help="Do not load examples/results/03_wait_models.json.",
    )

    serve_cmd = sub.add_parser(
        "serve",
        help="Start the local Backburner web UI (stdlib HTTP server).",
    )
    serve_cmd.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind address (default: 127.0.0.1).",
    )
    serve_cmd.add_argument(
        "--port",
        type=int,
        default=8765,
        help="TCP port (default: 8765).",
    )
    serve_cmd.add_argument(
        "--max-train",
        type=int,
        default=None,
        help=(
            "Cap training rows for the fare-rise model "
            f"(default: web session {DEFAULT_MAX_TRAIN_ROWS:,})."
        ),
    )
    serve_cmd.add_argument(
        "--max-test",
        type=int,
        default=None,
        help=(
            "Cap validation and test rows for the fare-rise model "
            f"(default: web session {DEFAULT_MAX_EVAL_ROWS:,})."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for ``uv run backburner``.

    Parameters
    ----------
    argv : sequence of str or None
        Command-line arguments (defaults to ``sys.argv[1:]``).

    Returns
    -------
    int
        0 on success, 1 for a ranking below either margin, 2 on run failure.
    """
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "triage":
        triage_kwargs: dict[str, int] = {}
        if args.max_train is not None:
            triage_kwargs["max_train_rows"] = args.max_train
        if args.max_test is not None:
            triage_kwargs["max_eval_rows"] = args.max_test
        try:
            report = run_triage(top_n=args.top_n, **triage_kwargs)
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"triage failed: {exc}", file=sys.stderr)
            return 2
        print(format_triage_summary(report))
        return 0

    if args.command == "eval":
        eval_kwargs: dict[str, int | str | None] = {}
        if args.max_train is not None:
            eval_kwargs["max_train_rows"] = args.max_train
        if args.max_test is not None:
            eval_kwargs["max_eval_rows"] = args.max_test
        if args.no_notebook_reference:
            eval_kwargs["results_stem"] = None
        try:
            report = run_fare_rise_eval(**eval_kwargs)
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"eval failed: {exc}", file=sys.stderr)
            return 2
        if args.json:
            print(
                json.dumps(
                    report.to_json_dict(), indent=2, sort_keys=True, allow_nan=False
                )
            )
        else:
            print(format_eval_summary(report))
        return 0 if report.ship_decision.ranking_useful else 1  # 2 only on run failure

    if args.command == "serve":
        serve_web(
            host=args.host,
            port=args.port,
            max_train_rows=args.max_train,
            max_eval_rows=args.max_test,
        )
        return 0

    parser.error(f"unknown command {args.command!r}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
