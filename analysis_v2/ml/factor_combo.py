"""
ML Factor Combination — LightGBM for factor ensemble prediction.

Provides shared utilities for:
- Loading composite data from factor research pipeline
- Computing rank IC metrics
- Building factor panels for ML input
- Linear composite baselines (EW, ICIR-weighted)

Usage:
    from analysis_v2.ml.factor_combo import (
        load_data,
        compute_rank_ic_metrics,
        linear_composite,
        build_prediction_panel,
        build_features,
    )
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.core.ic_core import cross_sectional_ic

logger = logging.getLogger(__name__)


def load_data(
    data_path: str,
) -> tuple[pd.DataFrame, dict, list[str], pd.DataFrame, dict[str, pd.DataFrame]]:
    """Load composite_data.pkl produced by cluster_and_composite.py.

    Returns:
        (df, weights, selected, rets, zscore_panels)
    """
    # 安全：data_path 必须是项目内预计算文件，非用户输入
    resolved = Path(data_path).resolve()
    allowed = ["data_cache", "tmp", "output"]
    if not any(p in resolved.parts for p in allowed):
        raise ValueError(f"Unsafe pickle path: {data_path}")
    data = pickle.load(open(str(resolved), "rb"))
    zscore_panels = data["zscore_panels"]
    weights = data["weights"]
    selected = data["selected"]
    rets = data["rets"]

    ranked = {}
    for name in selected:
        ranked[name] = zscore_panels[name].rank(axis=1, pct=True)

    X = pd.DataFrame(index=zscore_panels[selected[0]].stack().index)
    X.index.names = ["date", "symbol"]

    for name in selected:
        X[name] = ranked[name].stack()

    y_panel = rets.rank(axis=1, pct=True) - 0.5
    y_series = y_panel.stack()
    y_series.name = "target"

    df = X.join(y_series).dropna()
    df = df.sort_index(level="date")

    return df, weights, selected, rets, zscore_panels


def compute_rank_ic_metrics(
    panel: pd.DataFrame,
    returns: pd.DataFrame,
    min_dates: int = 10,
) -> dict[str, Any] | None:
    """Compute rank IC metrics for a factor/composite panel.

    IC 计算委托给 evaluation/ic_core.cross_sectional_ic。

    Returns dict with ic_mean, ic_ir, ic_pos_ratio, spread_t_stat, etc.
    """
    common_d = panel.index.intersection(returns.index)
    common_s = panel.columns.intersection(returns.columns)
    p = panel.loc[common_d, common_s]
    r = returns.loc[common_d, common_s]

    if len(p) < min_dates or p.shape[1] < 30:
        return None

    rank_ic = cross_sectional_ic(p, r, method="rank")

    if len(rank_ic.dropna()) < min_dates:
        return None

    ic_mean = float(rank_ic.dropna().mean())
    ic_std = float(rank_ic.dropna().std(ddof=1))
    ic_ir_val = ic_mean / ic_std if ic_std > 1e-10 else 0.0
    ic_pos = float((rank_ic.dropna() > 0).mean())

    q = p.rank(axis=1, pct=True)
    q1 = q.apply(lambda x: x <= 0.2).astype(float).replace(0, np.nan)
    q5 = q.apply(lambda x: x > 0.8).astype(float).replace(0, np.nan)
    q1r = (r * q1).sum(axis=1) / q1.sum(axis=1)
    q5r = (r * q5).sum(axis=1) / q5.sum(axis=1)
    spread = (q5r - q1r).dropna()
    spr_mean = float(spread.mean())
    spr_se = spread.std(ddof=1) / np.sqrt(len(spread)) if len(spread) > 1 else 1.0
    spr_t = float(spr_mean / spr_se) if spr_se > 1e-10 else 0.0

    return {
        "ic_mean": round(ic_mean, 6),
        "ic_std": round(ic_std, 6),
        "ic_ir": round(ic_ir_val, 6),
        "ic_pos_ratio": round(ic_pos, 4),
        "spread_t_stat": round(spr_t, 4),
        "daily_ic": [float(v) for v in rank_ic.dropna().values],
        "n_dates": len(rank_ic.dropna()),
        "n_stocks": p.shape[1],
    }


def linear_composite(
    zscore_panels: dict[str, pd.DataFrame],
    factor_names: list[str],
    weights: dict[str, dict[str, float]],
    scheme: str = "ew",
) -> pd.DataFrame:
    """Build a linear-weighted composite from z-score panels."""
    ws = [weights[n][scheme] for n in factor_names]
    total_w = sum(ws)
    result = None
    for name, w in zip(factor_names, ws, strict=False):
        z = zscore_panels[name] * w
        result = z.copy() if result is None else result + z
    return result / total_w


def build_prediction_panel(
    model,
    X_df: pd.DataFrame,
    feature_cols: list[str],
) -> pd.DataFrame:
    """Convert ML model predictions to a date x symbol panel."""
    predictions = model.predict(X_df[feature_cols].values)
    panel_df = X_df[["date", "symbol"]].copy()
    panel_df["pred"] = predictions
    return panel_df.pivot_table(index="date", columns="symbol", values="pred")


def build_features(
    zscore_panels: dict[str, pd.DataFrame],
    selected: list[str],
    dates: list[str],
    symbols: list[str],
) -> pd.DataFrame:
    """Build feature matrix from z-score panels for a date/symbol subset."""
    ranked = {}
    for name in selected:
        ranked[name] = zscore_panels[name].rank(axis=1, pct=True)

    panels = []
    for name in selected:
        s = ranked[name].stack()
        s.name = name
        panels.append(s)
    X = pd.concat(panels, axis=1)
    X = X.loc[X.index.get_level_values("date").isin(dates)]
    return X.loc[X.index.get_level_values("symbol").isin(symbols)]
