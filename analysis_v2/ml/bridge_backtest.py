"""ml → backtesting 分析桥接

将 V3 日频回测的结果转换为 backtesting 模块分析工具可消费的格式。

用法:
    from analysis_v2.ml.bridge_backtest import compute_advanced_analytics

    result = run_backtest_daily(...)
    analytics = compute_advanced_analytics(
        performance=result["performance"],
        benchmark_returns=benchmark,
        weights=result["weights"],
        trades=result.get("trade_log", None),
    )
    print(analytics["significance"]["sharpe_ci"])
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _v3_performance_to_returns(performance: pd.DataFrame) -> pd.Series:
    """从 V3 回测 performance DataFrame 提取净收益序列。

    V3 performance 格式:
        trade_date, gross_return, turnover, cost, net_return
    """
    if "net_return" in performance.columns:
        ret = performance.set_index("trade_date")["net_return"]
    elif "gross_return" in performance.columns:
        ret = performance.set_index("trade_date")["gross_return"]
    else:
        raise ValueError("performance 缺少 net_return 或 gross_return 列")
    return ret.sort_index()


def compute_significance_analysis(
    performance: pd.DataFrame,
    benchmark_returns: pd.Series | None = None,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
) -> dict:
    """计算策略收益的统计显著性分析。

    使用 backtesting/statistical_tests 的 bootstrap 和 t-test。

    Args:
        performance: V3 回测 performance DataFrame
        benchmark_returns: 基准收益（以 trade_date 为索引）
        n_bootstrap: bootstrap 样本数
        confidence_level: 置信水平

    Returns:
        dict: sharpe_ci, ann_return_ci, t_stat, p_value
    """
    from analysis_v2.backtesting.statistical_tests import (
        bootstrap_sharpe_ci,
        bootstrap_annual_return_ci,
        t_test_against_benchmark,
    )

    returns = _v3_performance_to_returns(performance)
    if len(returns) < 10:
        return {"error": "收益序列太短"}

    result: dict[str, Any] = {}

    # Bootstrap CI for Sharpe ratio
    try:
        sharpe_ci = bootstrap_sharpe_ci(
            returns=returns.values,
            n_samples=n_bootstrap,
            confidence_level=confidence_level,
        )
        result["sharpe_ci"] = {
            "lower": sharpe_ci[0],
            "upper": sharpe_ci[1],
            "confidence_level": confidence_level,
        }
    except Exception as e:
        logger.warning("Bootstrap Sharpe CI 失败: %s", e)

    # Bootstrap CI for annual return
    try:
        ret_ci = bootstrap_annual_return_ci(
            returns=returns.values,
            n_samples=n_bootstrap,
            confidence_level=confidence_level,
        )
        result["annual_return_ci"] = {
            "lower": ret_ci[0],
            "upper": ret_ci[1],
            "confidence_level": confidence_level,
        }
    except Exception as e:
        logger.warning("Bootstrap Return CI 失败: %s", e)

    # T-test against benchmark
    if benchmark_returns is not None:
        try:
            # 对齐日期
            aligned = pd.concat(
                [returns, benchmark_returns], axis=1, join="inner"
            )
            aligned.columns = ["strategy", "benchmark"]
            t_result = t_test_against_benchmark(
                strategy_returns=aligned["strategy"].values,
                benchmark_returns=aligned["benchmark"].values,
            )
            result["t_test"] = {
                "t_statistic": t_result[0],
                "p_value": t_result[1],
            }
        except Exception as e:
            logger.warning("T-test 失败: %s", e)

    return result


def compute_monte_carlo_var(
    performance: pd.DataFrame,
    weights: pd.DataFrame | None = None,
    n_simulations: int = 10000,
    confidence: float = 0.95,
) -> dict:
    """计算 Monte Carlo VaR / CVaR。

    Args:
        performance: V3 回测 performance DataFrame
        weights: 可选，权重用于边际风险分解
        n_simulations: 模拟次数
        confidence: 置信水平

    Returns:
        dict: VaR, CVaR
    """
    from analysis_v2.backtesting.risk_decomp import monte_carlo_var

    returns = _v3_performance_to_returns(performance)
    if len(returns) < 20:
        return {"error": "收益序列太短"}

    try:
        weights_dict: dict[str, float] = {}
        if weights is not None and not weights.empty:
            # 取最后一期权重
            last_date = weights["trade_date"].max()
            last_w = weights[weights["trade_date"] == last_date]
            if len(last_w) > 0:
                weights_dict = dict(
                    zip(last_w["instrument"], last_w["weight"])
                )

        var, cvar = monte_carlo_var(
            weights=weights_dict if weights_dict else None,
            returns=returns if weights_dict else returns,
            n_simulations=n_simulations,
            confidence=confidence,
        )
        return {
            "VaR": var,
            "CVaR": cvar,
            "confidence": confidence,
            "n_simulations": n_simulations,
        }
    except Exception as e:
        logger.warning("Monte Carlo VaR 失败: %s", e)
        return {"error": str(e)}


def compute_trade_analysis(
    trade_log: list[dict] | pd.DataFrame | None,
) -> dict:
    """对 V3 交易记录做 round-trip 分析。

    使用 backtesting/trade_analyzer。

    Args:
        trade_log: 交易记录列表，每项含 action / instrument / price / qty / date

    Returns:
        dict: 交易分析统计
    """
    if trade_log is None:
        return {"error": "无交易记录"}

    from analysis_v2.backtesting.trade_analyzer import (
        rebuild_round_trips,
        analyze_trades,
    )
    from analysis_v2.backtesting.types import TradeRecord

    # 如果是 DataFrame，转为 dict 列表
    if isinstance(trade_log, pd.DataFrame):
        if "trade_date" in trade_log.columns:
            trade_log = trade_log.rename(
                columns={"trade_date": "date", "instrument": "code"}
            ).to_dict("records")
        else:
            trade_log = trade_log.to_dict("records")

    # 转为 TradeRecord
    trade_records = []
    for t in trade_log:
        try:
            trade_records.append(
                TradeRecord(
                    date=str(t.get("date", t.get("trade_date", ""))),
                    code=str(t.get("code", t.get("instrument", ""))),
                    action=str(t.get("action", "BUY")).upper(),
                    size=float(t.get("size", t.get("qty", t.get("shares", 0)))),
                    price=float(t.get("price", 0)),
                    value=float(t.get("value", 0)),
                )
            )
        except Exception as e:
            logger.debug("跳过无效交易: %s", e)

    if len(trade_records) < 2:
        return {"error": "交易记录不足"}

    try:
        round_trips = rebuild_round_trips(trade_records)
        analysis = analyze_trades(trade_records, round_trips)
        return analysis
    except Exception as e:
        logger.warning("交易分析失败: %s", e)
        return {"error": str(e)}


def compute_advanced_analytics(
    performance: pd.DataFrame,
    benchmark_returns: pd.Series | None = None,
    weights: pd.DataFrame | None = None,
    trade_log: list[dict] | pd.DataFrame | None = None,
    verbose: bool = False,
) -> dict:
    """一站式计算 V3 回测的高级分析指标。

    包括: 统计显著性、Monte Carlo VaR、交易分析。
    作为 V3 evaluation/report_daily 的补充分析层。

    Args:
        performance: V3 回测 performance DataFrame
        benchmark_returns: 基准日收益
        weights: 日频权重 DataFrame
        trade_log: 交易记录
        verbose: 是否打印汇总

    Returns:
        dict: 包含 significance, mc_var, trade_analysis
    """
    result: dict[str, Any] = {}

    # 1. 统计显著性
    result["significance"] = compute_significance_analysis(
        performance, benchmark_returns
    )

    # 2. Monte Carlo VaR
    result["monte_carlo_var"] = compute_monte_carlo_var(
        performance, weights
    )

    # 3. 交易分析
    result["trade_analysis"] = compute_trade_analysis(trade_log)

    if verbose:
        sig = result.get("significance", {})
        var = result.get("monte_carlo_var", {})
        trade = result.get("trade_analysis", {})
        print("\n===== 高级分析结果 =====")
        if "sharpe_ci" in sig:
            ci = sig["sharpe_ci"]
            print(f"Sharpe 95% CI: [{ci['lower']:.3f}, {ci['upper']:.3f}]")
        if "VaR" in var:
            print(f"Monte Carlo VaR(95%): {var['VaR']:.4f}")
        if isinstance(trade, dict) and "win_rate" in trade:
            print(f"交易胜率: {trade['win_rate']:.1%}")
            print(f"平均持有: {trade.get('avg_holding_days', 'N/A')} 天")
        print("=========================\n")

    return result


def export_v3_to_markdown(
    v3_result: dict,
    output_path: str | None = None,
    benchmark_returns: pd.Series | None = None,
    advanced_analytics: dict | None = None,
) -> str:
    """将 V3 完整回测结果导出为 Markdown 报告。

    整合 V3 自有的 evaluation_report 和 bridge 的高级分析。

    Args:
        v3_result: run_backtest_daily() 的返回值
        output_path: 输出路径，None 返回字符串
        benchmark_returns: 基准收益
        advanced_analytics: 可选，预先计算的高级分析结果

    Returns:
        str: Markdown 字符串
    """
    from datetime import datetime

    eval_report = v3_result.get("evaluation_report", {})
    cfg = v3_result.get("config", {})
    perf = v3_result.get("performance", pd.DataFrame())
    rule_report = v3_result.get("rule_report", {})

    if advanced_analytics is None:
        advanced_analytics = compute_advanced_analytics(
            performance=perf,
            benchmark_returns=benchmark_returns,
        )

    md_lines = [
        f"# V3 策略回测报告",
        f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"",
        f"## 基础指标",
        f"",
        f"| 指标 | 值 |",
        f"|---|---|",
    ]

    # 基础指标
    for key in ["ann_return", "sharpe", "sortino", "max_drawdown",
                "calmar", "win_rate", "information_ratio"]:
        val = eval_report.get("metrics", {}).get(key, eval_report.get(key, "N/A"))
        md_lines.append(f"| {key} | {val} |")

    # 统计显著性
    sig = advanced_analytics.get("significance", {})
    if "sharpe_ci" in sig:
        ci = sig["sharpe_ci"]
        md_lines += [
            f"",
            f"## 统计显著性",
            f"",
            f"- Sharpe 95% CI: [{ci['lower']:.4f}, {ci['upper']:.4f}]",
        ]
    if "t_test" in sig:
        md_lines.append(f"- T-test p-value: {sig['t_test']['p_value']:.4f}")

    # Monte Carlo VaR
    var = advanced_analytics.get("monte_carlo_var", {})
    if "VaR" in var:
        md_lines += [
            f"",
            f"## 风险分析",
            f"",
            f"- Monte Carlo VaR(95%): {var['VaR']:.4f}",
            f"- CVaR(95%): {var['CVaR']:.4f}",
        ]

    # 规则诊断
    ic_impact = rule_report.get("ic_impact", {})
    if ic_impact:
        md_lines += [
            f"",
            f"## 规则诊断",
            f"",
            f"- ML-only IC: {ic_impact.get('ic_ml_only', 'N/A'):.4f}",
            f"- ML+Rule IC: {ic_impact.get('ic_ml_rule', 'N/A'):.4f}",
            f"- IC 变化: {ic_impact.get('ic_diff', 'N/A'):.4f}",
            f"- 规则改善 IC: {ic_impact.get('rule_improves_ic', 'N/A')}",
        ]

    result = "\n".join(md_lines)

    if output_path:
        from pathlib import Path
        Path(output_path).write_text(result, encoding="utf-8")
        logger.info("Markdown 报告已保存: %s", output_path)

    return result
