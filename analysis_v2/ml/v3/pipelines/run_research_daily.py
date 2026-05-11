"""端到端离线研究 pipeline（轻量版，保持向后兼容）。"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import pandas as pd

from analysis_v2.ml.v3.backtest.engine_daily import run_daily_backtest
from analysis_v2.ml.v3.common.config import DEFAULT_DAILY_CONFIG, DailyConfig
from analysis_v2.ml.v3.common.schema import validate_required_columns
from analysis_v2.ml.v3.ml.model_inference import score_cross_section
from analysis_v2.ml.v3.portfolio.optimizer import build_long_only_portfolio
from analysis_v2.ml.v3.rules.rule_diagnostics import build_rule_report
from analysis_v2.ml.v3.rules.rule_registry import apply_all_rules


def run_research_daily(
    df: pd.DataFrame,
    feature_cols: list[str],
    config: DailyConfig | None = None,
    model: Any | None = None,
) -> dict[str, Any]:
    """天级研究 pipeline（轻量版）。

    参数
    ----
    df : pd.DataFrame
        含所有必需字段的日频面板数据。
    feature_cols : list[str]
        特征列名列表。
    config : DailyConfig | None
        策略配置，None 使用默认配置。
    model : Any | None
        已训练的 ML 模型，None 时用等权打分基线。

    返回
    ----
    dict
        含 config / score / rule / weights / performance / rule_report 的结果。
    """
    cfg = config or DEFAULT_DAILY_CONFIG
    validate_required_columns(df.columns)

    score_df = score_cross_section(df=df, feature_cols=feature_cols, model=model)
    rule_df = apply_all_rules(df)
    weights = build_long_only_portfolio(
        score_df=score_df,
        rule_df=rule_df,
        top_k=cfg.top_k,
        max_weight=cfg.max_position_weight,
    )
    perf = run_daily_backtest(
        weights=weights,
        market=df,
        transaction_cost_bps=cfg.transaction_cost_bps,
    )
    rule_report = build_rule_report(
        df=df,
        rules=rule_df,
        score_df=score_df,
        budget=cfg.rule_budget_max_block_rate,
    )

    return {
        "config": asdict(cfg),
        "score": score_df,
        "rule": rule_df,
        "weights": weights,
        "performance": perf,
        "rule_report": rule_report,
    }
