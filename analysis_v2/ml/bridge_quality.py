"""Bridge legacy ML factor screening to the unified quality gate."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from analysis_v2.evaluation.statistics.quality_gate import QualityGate

logger = logging.getLogger(__name__)


def _panel(df: pd.DataFrame, value: str, date_col: str) -> pd.DataFrame:
    symbol_col = "instrument" if "instrument" in df.columns else "symbol"
    if symbol_col not in df.columns:
        raise ValueError("bridge input requires instrument or symbol column")
    return df.pivot_table(index=date_col, columns=symbol_col, values=value).sort_index()


def screen_factors_with_quality_gate(
    df: pd.DataFrame,
    factor_names: list[str],
    label_col: str = "label",
    date_col: str = "trade_date",
    min_score: float = 40.0,
    min_status: str = "WARNING",
    verbose: bool = False,
) -> tuple[list[str], list[str], dict[str, Any]]:
    """Screen long-format factors and return accepted/negative/result maps."""
    if label_col not in df.columns or date_col not in df.columns:
        raise ValueError(f"missing required columns: {date_col}, {label_col}")
    gate = QualityGate()
    rank = {"PASSED": 2, "WARNING": 1, "FAILED": 0}
    minimum = rank.get(min_status.upper(), 0)
    good: list[str] = []
    negative: list[str] = []
    results: dict[str, Any] = {}
    returns = _panel(df, label_col, date_col)
    for name in factor_names:
        if name not in df.columns:
            continue
        factor = _panel(df, name, date_col)
        if len(factor) < 10 or factor.shape[1] < 2:
            continue
        try:
            result = gate.validate_factor(factor, returns, factor_name=name)
        except (TypeError, ValueError, KeyError) as exc:
            logger.debug("quality gate skipped %s: %s", name, exc)
            continue
        results[name] = result
        if rank.get(result.status, -1) >= minimum and result.score >= min_score:
            good.append(name)
            if result.ic_analysis.ic_mean < 0:
                negative.append(name)
        if verbose:
            logger.info(
                "%s score=%.2f status=%s", name, result.score, result.status
            )
    return good, negative, results


def cache_factor_quality_gate(
    df: pd.DataFrame,
    factor_names: list[str],
    output_path: str | None = None,
    **kwargs: Any,
) -> str:
    """Run the gate and persist a compact, serializable result table."""
    good, negative, results = screen_factors_with_quality_gate(
        df, factor_names, **kwargs
    )
    rows = []
    for name, result in results.items():
        ic = result.ic_analysis
        group = result.group_analysis
        rows.append(
            {
                "factor": name,
                "score": result.score,
                "status": result.status,
                "ic_mean": ic.ic_mean,
                "ic_ir": ic.ic_ir,
                "spread_return": group.spread_return,
                "is_negative": name in negative,
                "accepted": name in good,
            }
        )
    path = Path(output_path or "data_cache/temp/ml/factor_quality_gate.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path)


__all__ = ["cache_factor_quality_gate", "screen_factors_with_quality_gate"]
