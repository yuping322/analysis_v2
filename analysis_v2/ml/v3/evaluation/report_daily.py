"""评估报告生成：整合所有评估指标，输出结构化报告。"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from analysis_v2.ml.v3.evaluation.attribution import (
    attribute_rule_alpha_loss,
)
from analysis_v2.ml.v3.evaluation.metrics_daily import (
    compute_all_metrics,
    compute_ic_series,
)
from analysis_v2.ml.v3.evaluation.stability import (
    compute_stability_score,
    rolling_metrics,
    year_by_year_analysis,
)

logger = logging.getLogger(__name__)


def generate_daily_report(
    performance: pd.DataFrame,
    score_df: pd.DataFrame,
    rule_df: pd.DataFrame,
    weights: pd.DataFrame,
    market_df: pd.DataFrame,
    config: dict | None = None,
    benchmark_returns: pd.Series | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """生成完整的天级策略评估报告。

    参数
    ----
    performance : pd.DataFrame
        含 trade_date / gross_return / net_return / turnover / cost 的回测结果。
    score_df : pd.DataFrame
        含 trade_date / instrument / ml_score 的打分数据。
    rule_df : pd.DataFrame
        含 trade_date / instrument / pass_flag / reject_reason 的规则结果。
    weights : pd.DataFrame
        含 trade_date / instrument / weight 的权重数据。
    market_df : pd.DataFrame
        含 trade_date / instrument / future_return_1d 的市场数据。
    config : dict | None
        策略配置参数。
    benchmark_returns : pd.Series | None
        基准日收益率序列。
    output_path : str | Path | None
        报告保存路径（.json），None 不保存。

    返回
    ----
    dict
        完整评估报告。
    """
    report: dict[str, Any] = {
        "config": config or {},
        "summary": {},
        "performance": {},
        "ic_analysis": {},
        "rule_analysis": {},
        "stability": {},
        "year_by_year": [],
    }

    # ── 收益指标 ──────────────────────────────────────────────────────────────
    if "net_return" in performance.columns and len(performance) > 0:
        net_returns = performance.set_index("trade_date")["net_return"]
        gross_returns = performance.set_index("trade_date").get(
            "gross_return", net_returns
        )

        report["performance"]["net"] = compute_all_metrics(
            net_returns, benchmark_returns
        )
        report["performance"]["gross"] = compute_all_metrics(
            gross_returns, benchmark_returns
        )

        # 换手率统计
        if "turnover" in performance.columns:
            report["performance"]["avg_daily_turnover"] = float(
                performance["turnover"].mean()
            )
            report["performance"]["avg_daily_cost"] = float(
                performance.get("cost", pd.Series([0])).mean()
            )

        # 摘要
        net_metrics = report["performance"]["net"]
        report["summary"] = {
            "ann_return": net_metrics.get("ann_return"),
            "sharpe": net_metrics.get("sharpe"),
            "sortino": net_metrics.get("sortino"),
            "max_drawdown": net_metrics.get("max_drawdown"),
            "calmar": net_metrics.get("calmar"),
            "win_rate": net_metrics.get("win_rate"),
            "n_days": net_metrics.get("n_days"),
        }

        # 稳定性分析
        rolling_df = rolling_metrics(net_returns, window="QE")
        report["stability"]["quarterly"] = rolling_df.to_dict(orient="records")
        report["stability"]["score"] = compute_stability_score(rolling_df)

        # 逐年分析
        yby = year_by_year_analysis(net_returns, benchmark_returns)
        report["year_by_year"] = yby.to_dict(orient="records")

    # ── IC 分析 ───────────────────────────────────────────────────────────────
    try:
        ic_series = compute_ic_series(score_df, market_df)
        if len(ic_series) > 0:
            report["ic_analysis"] = {
                "mean_ic": float(ic_series.mean()),
                "std_ic": float(ic_series.std()),
                "icir": float(ic_series.mean() / ic_series.std())
                if ic_series.std() > 0
                else 0.0,
                "positive_ic_rate": float((ic_series > 0).mean()),
                "n_dates": len(ic_series),
            }
    except Exception as e:
        logger.warning("IC 计算失败：%s", e)
        report["ic_analysis"] = {"error": str(e)}

    # ── 规则分析 ──────────────────────────────────────────────────────────────
    try:
        rule_attribution = attribute_rule_alpha_loss(market_df, rule_df, score_df)
        report["rule_analysis"] = rule_attribution
    except Exception as e:
        logger.warning("规则归因失败：%s", e)
        report["rule_analysis"] = {"error": str(e)}

    # ── 保存报告 ──────────────────────────────────────────────────────────────
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False, default=str)
        logger.info("评估报告已保存：%s", output_path)

    return report


def print_report_summary(report: dict[str, Any]) -> None:
    """打印报告摘要到终端。"""
    sep = "=" * 60
    print(f"\n{sep}")
    print("  策略评估报告摘要")
    print(sep)

    summary = report.get("summary", {})
    if summary:
        print("\n【收益风险指标】")
        print(f"  年化收益率:  {summary.get('ann_return', 0):.2%}")
        print(f"  Sharpe 比率: {summary.get('sharpe', 0):.3f}")
        print(f"  Sortino 比率:{summary.get('sortino', 0):.3f}")
        print(f"  最大回撤:    {summary.get('max_drawdown', 0):.2%}")
        print(f"  Calmar 比率: {summary.get('calmar', 0):.3f}")
        print(f"  日胜率:      {summary.get('win_rate', 0):.1%}")
        print(f"  回测天数:    {summary.get('n_days', 0)}")

    ic = report.get("ic_analysis", {})
    if ic and "mean_ic" in ic:
        print("\n【IC 分析】")
        print(f"  均值 IC:     {ic.get('mean_ic', 0):.4f}")
        print(f"  IC IR:       {ic.get('icir', 0):.4f}")
        print(f"  IC 正比率:   {ic.get('positive_ic_rate', 0):.1%}")

    rule = report.get("rule_analysis", {})
    if rule and "block_rate" in rule:
        print("\n【规则分析】")
        print(f"  总拦截率:    {rule.get('block_rate', 0):.1%}")
        print(f"  Alpha 损耗:  {rule.get('alpha_loss', 0):.4f}")

    stab = report.get("stability", {}).get("score", {})
    if stab and "stability_score" in stab:
        print("\n【稳定性】")
        print(f"  稳定性评分:  {stab.get('stability_score', 0):.4f}")
        print(f"  正收益期比:  {stab.get('consistency', 0):.1%}")

    print(f"\n{sep}\n")
