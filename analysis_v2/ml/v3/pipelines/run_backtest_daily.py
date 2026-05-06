"""天级回测流程：端到端回测 pipeline，支持 ML 模型 + 完整评估报告。

用法：
    from analysis_v2.ml.v3.pipelines.run_backtest_daily import run_backtest_daily

    result = run_backtest_daily(
        df=panel_df,
        feature_cols=["feat_mom_1m", "feat_roe", ...],
        config=DailyConfig(top_k=50, ...),
        model=trained_model,           # 可选，None 时用等权打分
        output_dir="data_cache/ml/output/v3/backtest",
    )
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from analysis_v2.ml.v3.backtest.engine_daily import run_daily_backtest
from analysis_v2.ml.v3.common.config import DailyConfig, DEFAULT_DAILY_CONFIG
from analysis_v2.ml.v3.common.schema import validate_required_columns
from analysis_v2.ml.v3.evaluation.metrics_daily import compute_all_metrics, compute_ic_series
from analysis_v2.ml.v3.evaluation.report_daily import generate_daily_report, print_report_summary
from analysis_v2.ml.v3.evaluation.stability import year_by_year_analysis
from analysis_v2.ml.v3.ml.model_inference import score_cross_section
from analysis_v2.ml.v3.portfolio.optimizer import build_long_only_portfolio
from analysis_v2.ml.v3.portfolio.rebalance import apply_min_holding_period, generate_rebalance_plan
from analysis_v2.ml.v3.rules.rule_diagnostics import build_rule_report, compute_rule_ic_impact
from analysis_v2.ml.v3.rules.rule_registry import apply_all_rules
from analysis_v2.ml.v3.signals.signal_builder import smooth_signal_ema, apply_holding_decay

logger = logging.getLogger(__name__)


def select_oos_model(model_dir: Path, backtest_start: str) -> Path:
    """选择 train_end 严格早于 backtest_start 的最新模型（OOS 模型选择）。
    
    参数
    ----
    model_dir : Path
        模型目录路径
    backtest_start : str
        回测开始日期（YYYY-MM-DD 或 YYYYMMDD 格式）
    
    返回
    ----
    Path
        满足 OOS 条件的最新模型文件路径
    
    异常
    ----
    FileNotFoundError
        当没有满足 OOS 条件的模型时抛出，并提供训练建议
    
    示例
    ----
    >>> model_path = select_oos_model(Path("data_cache/ml/output/v3/models"), "2025-01-01")
    >>> # 返回 train_end < 2025-01-01 的最新模型
    """
    start_dt = pd.Timestamp(backtest_start)
    candidates = []
    
    # 扫描所有模型文件
    for pkl in sorted(model_dir.glob("model_*.pkl")):
        json_path = pkl.with_suffix(".json")
        if json_path.exists():
            try:
                with open(json_path) as f:
                    meta = json.load(f)
                train_end = pd.Timestamp(meta["train_end"])
                
                # 只选择 train_end 严格早于 backtest_start 的模型
                if train_end < start_dt:
                    candidates.append((train_end, pkl))
                    logger.debug(
                        f"找到 OOS 模型: {pkl.name}, train_end={train_end.date()}"
                    )
                else:
                    logger.debug(
                        f"跳过非 OOS 模型: {pkl.name}, train_end={train_end.date()} "
                        f">= backtest_start={start_dt.date()}"
                    )
            except (json.JSONDecodeError, KeyError) as e:
                logger.warning(f"无法解析模型元数据 {json_path}: {e}")
                continue
    
    if not candidates:
        # 提供有用的错误信息和训练建议
        raise FileNotFoundError(
            f"无满足 OOS 条件的模型（train_end < {backtest_start}）\n"
            f"模型目录: {model_dir}\n"
            f"请先运行训练命令生成满足条件的模型：\n"
            f"  python3 v3/ml/train_daily_model.py --train-end <早于 {backtest_start} 的日期>\n"
            f"例如：\n"
            f"  python3 v3/ml/train_daily_model.py --train-end {(start_dt - pd.Timedelta(days=1)).strftime('%Y-%m-%d')}"
        )
    
    # 返回 train_end 最新的模型
    latest_train_end, latest_model = max(candidates, key=lambda x: x[0])
    logger.info(
        f"选择 OOS 模型: {latest_model.name}, train_end={latest_train_end.date()}, "
        f"backtest_start={start_dt.date()}"
    )
    
    return latest_model


def run_backtest_daily(
    df: pd.DataFrame,
    feature_cols: list[str],
    config: DailyConfig | None = None,
    model: Any | None = None,
    benchmark_returns: pd.Series | None = None,
    output_dir: str | Path | None = None,
    run_id: str | None = None,
    enable_advanced_analytics: bool = False,
) -> dict[str, Any]:
    """天级回测 pipeline。

    参数
    ----
    df : pd.DataFrame
        含所有必需字段的日频面板数据（已完成数据清洗）。
    feature_cols : list[str]
        特征列名列表。
    config : DailyConfig | None
        策略配置，None 使用默认配置。
    model : Any | None
        已训练的 ML 模型（sklearn 兼容），None 时用等权打分。
    benchmark_returns : pd.Series | None
        基准日收益率序列（以 trade_date 为索引）。
    output_dir : str | Path | None
        输出目录，None 不保存文件。
    run_id : str | None
        运行 ID，None 时自动生成。
    enable_advanced_analytics : bool
        是否启用 backtesting 高级分析（显著性、VaR、交易分析）。

    返回
    ----
    dict
        含 config / score / rule / weights / performance / rule_report /
        evaluation_report / ic_series 的完整回测结果。
    """
    import time
    start_time = time.time()

    cfg = config or DEFAULT_DAILY_CONFIG
    validate_required_columns(df.columns)

    if run_id is None:
        from datetime import datetime
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    logger.info("开始回测 run_id=%s，数据 shape=%s", run_id, df.shape)

    # ── Step 1: ML 打分 ───────────────────────────────────────────────────────
    score_df = score_cross_section(df=df, feature_cols=feature_cols, model=model)
    logger.info("ML 打分完成，shape=%s", score_df.shape)

    # ── Step 1.5: 信号平滑（EMA）──────────────────────────────────────────────
    score_df = smooth_signal_ema(
        score_df, 
        halflife=cfg.ema_halflife, 
        score_col="ml_score"
    )
    smoothed_col = "ml_score_smoothed"
    logger.info("EMA 信号平滑完成，halflife=%d", cfg.ema_halflife)

    # ── Step 2: 规则过滤 ──────────────────────────────────────────────────────
    rule_df = apply_all_rules(df)
    logger.info("规则过滤完成，shape=%s", rule_df.shape)

    # ── Step 2.5: 逐日循环，维护真实持仓状态 ───────────────────────────────────
    from analysis_v2.ml.v3.portfolio.position_manager import PositionManager, apply_position_constraints
    
    position_manager = PositionManager()
    all_weights = []

    sorted_dates = sorted(score_df["trade_date"].unique())
    logger.info("开始逐日循环，共 %d 个交易日", len(sorted_dates))

    for date in sorted_dates:
        # 获取当日数据
        day_score = score_df[score_df["trade_date"] == date].copy()
        day_rule = rule_df[rule_df["trade_date"] == date].copy()

        # 2.5.1: 持仓衰减
        current_holdings = set(position_manager.get_current_weights()["instrument"])
        day_score = apply_holding_decay(
            day_score,
            current_holdings,
            decay_factor=cfg.holding_decay_factor,
            score_col=smoothed_col,
        )

        # 2.5.2: 组合构建
        day_weights = build_long_only_portfolio(
            score_df=day_score,
            rule_df=day_rule,
            top_k=cfg.top_k,
            max_weight=cfg.max_position_weight,
            score_col=smoothed_col,
        )

        # 2.5.3: 应用持仓约束（最小持有期 + 换手上限）
        constrained_weights = apply_position_constraints(
            target_weights=day_weights,
            position_manager=position_manager,
            min_holding_days=cfg.min_holding_days,
            turnover_cap=cfg.turnover_cap_daily,
            trade_date=date,
        )

        # 2.5.4: 更新持仓状态
        position_manager.update_positions(date, constrained_weights)
        
        # 2.5.5: 记录执行权重
        exec_weights = constrained_weights.copy()
        exec_weights["trade_date"] = date
        all_weights.append(exec_weights)

    # 拼接所有日期的权重
    weights = pd.concat(all_weights, ignore_index=True)
    logger.info("逐日循环完成，组合构建完成，shape=%s", weights.shape)
    
    # 保存持仓状态（用于调试）
    if output_dir:
        output_dir_path = Path(output_dir)
        output_dir_path.mkdir(parents=True, exist_ok=True)
        position_manager.save_state(str(output_dir_path / f"position_state_{run_id}.json"))

    # ── Step 4: 回测 ──────────────────────────────────────────────────────────
    performance = run_daily_backtest(
        weights=weights,
        market=df,
        transaction_cost_bps=cfg.transaction_cost_bps,
        execution_lag_days=cfg.execution_lag_days,
    )
    logger.info("回测完成，shape=%s", performance.shape)

    # ── Step 5: 规则诊断 ──────────────────────────────────────────────────────
    rule_report = build_rule_report(
        df=df,
        rules=rule_df,
        score_df=score_df,
        budget=cfg.rule_budget_max_block_rate,
    )

    # ML-only vs ML+Rule IC 对比
    ic_impact = compute_rule_ic_impact(df, rule_df, score_df)
    rule_report["ic_impact"] = ic_impact

    # ── Step 6: IC 序列 ───────────────────────────────────────────────────────
    try:
        ic_series = compute_ic_series(score_df, df)
    except Exception as e:
        logger.warning("IC 计算失败：%s", e)
        ic_series = pd.Series(dtype=float)

    # ── Step 6.5: 高级分析（可选的 backtesting 桥接）──────────────────────────
    advanced_analytics = None
    if enable_advanced_analytics:
        try:
            from analysis_v2.ml.bridge_backtest import compute_advanced_analytics
            advanced_analytics = compute_advanced_analytics(
                performance=performance,
                benchmark_returns=benchmark_returns,
                weights=weights,
                verbose=True,
            )
            logger.info("高级分析完成")
        except Exception as e:
            logger.warning("高级分析失败: %s", e)

    # ── Step 7: 评估报告 ──────────────────────────────────────────────────────
    report_path = None
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        report_path = output_dir / f"report_{run_id}.json"

    evaluation_report = generate_daily_report(
        performance=performance,
        score_df=score_df,
        rule_df=rule_df,
        weights=weights,
        market_df=df,
        config=asdict(cfg),
        benchmark_returns=benchmark_returns,
        output_path=report_path,
    )

    elapsed = time.time() - start_time
    logger.info("回测完成，耗时=%.1fs，run_id=%s", elapsed, run_id)

    result = {
        "run_id": run_id,
        "config": asdict(cfg),
        "score": score_df,
        "rule": rule_df,
        "weights": weights,
        "performance": performance,
        "rule_report": rule_report,
        "evaluation_report": evaluation_report,
        "ic_series": ic_series,
        "advanced_analytics": advanced_analytics,
        "elapsed_seconds": elapsed,
    }

    # 打印摘要
    print_report_summary(evaluation_report)

    return result
