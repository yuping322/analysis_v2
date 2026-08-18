"""Compatibility bridge from the canonical ML data path to legacy CSV consumers.

The bridge is intentionally thin.  It uses :class:`FactorCache` and the
canonical forward-label builder; it does not call data-source adapters or
walk parquet partitions directly.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from analysis_v2.core.factor_cache import FactorCache
from analysis_v2.ml.contracts import LabelSpec
from analysis_v2.ml.labels import build_forward_labels

logger = logging.getLogger(__name__)


def export_factors_to_csv(
    symbols: list[str],
    factor_names: list[str],
    start_date: str,
    end_date: str,
    output_dir: str = "data_cache/ml_data/factors",
) -> list[str]:
    """Export cached factor panels in the legacy ``trade_date/instrument`` CSV format."""
    if not symbols or not factor_names:
        msg = "symbols and factor_names must not be empty"
        raise ValueError(msg)
    cache = FactorCache()
    factors = cache.get_many(
        factor_names,
        start_date,
        end_date,
        ffill_days=0,
        return_format="dict",
    )
    missing = [
        name for name in factor_names if name not in factors or factors[name].empty
    ]
    if missing:
        raise ValueError(f"missing factors: {missing}")

    market = cache.load_market_panel(
        start_date,
        end_date,
        columns=["close", "volume"],
        min_symbols=0,
    )
    close = market.get("close", pd.DataFrame()).reindex(columns=symbols)
    volume = market.get("volume", pd.DataFrame()).reindex(columns=symbols)
    common_dates = pd.DatetimeIndex(close.index)
    for panel in factors.values():
        common_dates = common_dates.intersection(pd.DatetimeIndex(panel.index))
    common_dates = common_dates.sort_values()
    if common_dates.empty:
        return []

    rows: list[pd.DataFrame] = []
    for dt in common_dates:
        values = {
            name: factors[name].reindex(index=[dt], columns=symbols).iloc[0]
            for name in factor_names
        }
        frame = pd.DataFrame(values, index=pd.Index(symbols, name="instrument"))
        frame["trade_date"] = dt
        frame["close"] = close.reindex(index=[dt], columns=symbols).iloc[0]
        frame["volume"] = volume.reindex(index=[dt], columns=symbols).iloc[0]
        rows.append(frame.reset_index())
    output = pd.concat(rows, ignore_index=True)
    output = output.sort_values(["trade_date", "instrument"])

    # Use the same observed trading-date convention as the mainline labels.
    label_spec = LabelSpec(
        horizon=1,
        execution_delay=0,
        transform="raw",
        clip_quantiles=None,
    )
    labels, _, _ = build_forward_labels(close, label_spec)
    # pandas 3.0 移除 stack(dropna=)；新实现默认保留 NaN，语义等价
    label_long = labels.stack().rename("future_return_1d")
    label_long.index.names = ["trade_date", "instrument"]
    output = output.merge(
        label_long.reset_index(), on=["trade_date", "instrument"], how="left"
    )
    output["label"] = output.groupby("trade_date")["future_return_1d"].transform(
        lambda values: values.rank(pct=True) - 0.5
    )
    output["is_suspended"] = output["volume"].isna().astype(int)
    output["is_st"] = 0
    output["risk_flag"] = output["is_suspended"]

    required = [
        "trade_date",
        "instrument",
        "close",
        "volume",
        "is_suspended",
        "is_st",
        "risk_flag",
        "future_return_1d",
        "label",
    ]
    output = output[required + factor_names]
    root = Path(output_dir)
    generated: list[str] = []
    for dt, group in output.groupby(pd.to_datetime(output["trade_date"]).dt.date):
        date_dir = root / str(dt.year)
        date_dir.mkdir(parents=True, exist_ok=True)
        path = date_dir / f"factors_{dt:%Y%m%d}.csv"
        group.to_csv(path, index=False)
        generated.append(str(path))
    logger.info("Exported %d factor files to %s", len(generated), root)
    return generated


__all__ = ["export_factors_to_csv"]
