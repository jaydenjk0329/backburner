"""Product evaluation entry points."""

from backburner.evals.criteria import (
    RANDOM_ATTENTION_BASELINE,
    RANKING_KEEP_ABOVE_RANDOM_MARGIN,
    RANKING_KEEP_MARGIN_VS_SOONEST,
    ShipDecision,
    decide_ship,
)
from backburner.evals.fare_rise import (
    FareRiseEvalReport,
    format_eval_summary,
    run_fare_rise_eval,
)

__all__ = [
    "RANDOM_ATTENTION_BASELINE",
    "RANKING_KEEP_ABOVE_RANDOM_MARGIN",
    "RANKING_KEEP_MARGIN_VS_SOONEST",
    "FareRiseEvalReport",
    "ShipDecision",
    "decide_ship",
    "format_eval_summary",
    "run_fare_rise_eval",
]
