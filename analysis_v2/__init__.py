"""
analysis_v2 - 独立的技术分析、因子计算、信号检测和风控模块

设计原则:
- 核心计算逻辑与数据获取解耦
- 通过 DataSource 接口抽象，支持数据源替换
- 纯函数易于测试

使用示例:
    # 获取数据（数据源已在导入时自动初始化，可通过 config.py 配置）
    from analysis_v2 import get_stock_daily
    df = get_stock_daily("000001.SZ", count=100)

    # 计算指标
    from analysis_v2 import ma, rsi, macd
    ma5 = ma(df["close"], 5)

    # 因子计算（选股）
    from analysis_v2 import FactorAPI
    api = FactorAPI()
    result = api.query().securities("000001.SZ").factors("pe_ratio", "rsi_14").run()

    # 信号检测（择时）
    from analysis_v2 import SignalDetector
    detector = SignalDetector()
    signals = detector.detect("ma_cross", "000001.SZ")

    # 风控指标
    from analysis_v2 import compute_volatility_summary, compute_drawdown, kelly_criterion
    vol = compute_volatility_summary("000001.SZ")
"""

from __future__ import annotations

import importlib

__version__ = "2.0.0"

# All public API is lazy-loaded via __getattr__.
# Only __version__ is defined eagerly to avoid importing pandas, numpy, talib,
# scipy, matplotlib, vectorbt, DEAP, etc. on startup.

# Map each public name -> (module_name, try_wrap)
# If try_wrap is True, the import is wrapped in try/except ImportError (returns None on failure)
_ATTR_MAP: dict[str, tuple[str, bool]] = {
    # ── data ──
    "get_stock_daily": (".data", False),
    "get_valuation": (".data", False),
    "get_index_valuation": (".data", False),
    "get_financial": (".data", False),
    "get_finance_indicators": (".data", False),
    "get_index_daily": (".data", False),
    "get_index_components": (".data", False),
    "get_market_spot": (".data", False),
    "get_trading_calendar": (".data", False),
    "get_stock_info": (".data", False),
    "get_money_flow": (".data", False),
    "get_north_money": (".data", False),
    "get_margin_trading": (".data", False),
    # ── indicators ──
    "indicators": (".indicators", False),
    "ma": (".indicators", False),
    "ema": (".indicators", False),
    "macd": (".indicators", False),
    "boll": (".indicators", False),
    "rsi": (".indicators", False),
    "kdj": (".indicators", False),
    "atr": (".indicators", False),
    "volatility": (".indicators", False),
    "obv": (".indicators", False),
    "mfi": (".indicators", False),
    "cross_up": (".indicators", False),
    "cross_down": (".indicators", False),
    "bias": (".indicators", False),
    "roc": (".indicators", False),
    "momentum": (".indicators", False),
    "adx": (".indicators", False),
    # ── factors ──
    "FactorAPI": (".factors", False),
    "FactorRegistry": (".factors", False),
    # ── signals ──
    "SignalDetector": (".signals", False),
    "SignalRegistry": (".signals", False),
    # ── evaluation ──
    "Evaluator": (".evaluation", False),
    "EvaluationResult": (".evaluation", False),
    "UnifiedEvaluator": (".evaluation", False),
    "FactorSpec": (".evaluation", False),
    "FactorCertificate": (".evaluation", False),
    "UnifiedConfig": (".evaluation", False),
    "QualityGate": (".evaluation", False),
    "FDRController": (".evaluation", False),
    "OverfittingDetector": (".evaluation", False),
    "FactorMonitor": (".evaluation", False),
    "FactorScorer": (".evaluation", False),
    "FactorSelector": (".evaluation", False),
    "create_tear_sheet": (".evaluation", False),
    "create_summary_table": (".evaluation", False),
    "ic_half_life": (".evaluation", False),
    "quantize_factor": (".evaluation", False),
    "align_panels": (".evaluation", False),
    # ── evaluation.temporal_scoring ──
    "TemporalScoreConfig": (".evaluation.temporal_scoring", False),
    "FactorScore": (".evaluation.temporal_scoring", False),
    "CompositeScoreResult": (".evaluation.temporal_scoring", False),
    "percentile_normalize": (".evaluation.temporal_scoring", False),
    "zscore_normalize": (".evaluation.temporal_scoring", False),
    "compute_temporal_score": (".evaluation.temporal_scoring", False),
    # ── backtesting (optional: vectorbt) ──
    "single_factor_backtest": (".backtesting", True),
    "multi_factor_backtest": (".backtesting", True),
    "compare_strategies": (".backtesting", True),
    "strategies_to_dataframe": (".backtesting", True),
    "run_batch_backtest": (".backtesting", True),
    "BatchResult": (".backtesting", True),
    "BacktestMetrics": (".backtesting", True),
    "BacktestResult": (".backtesting", True),
    "PeriodBreakdown": (".backtesting", True),
    "RollingMetrics": (".backtesting", True),
    "calculate_metrics": (".backtesting", True),
    "calculate_period_breakdown": (".backtesting", True),
    "calculate_rolling_metrics": (".backtesting", True),
    "RoundTrip": (".backtesting", True),
    "TradeAnalysisResult": (".backtesting", True),
    "rebuild_round_trips": (".backtesting", True),
    "analyze_trades": (".backtesting", True),
    "SignificanceResult": (".backtesting", True),
    "bootstrap_sharpe_ci": (".backtesting", True),
    "bootstrap_annual_return_ci": (".backtesting", True),
    "calculate_significance": (".backtesting", True),
    "sensitivity_analysis": (".backtesting", True),
    "BacktestValidator": (".backtesting", True),
    "ValidationError": (".backtesting", True),
    "PositionAnalysisResult": (".backtesting", True),
    "analyze_positions_from_trades": (".backtesting", True),
    "compute_holdings_snapshot": (".backtesting", True),
    "SignalLoader": (".backtesting", True),
    "SignalLoaderWithFilter": (".backtesting", True),
    "daily_hold_backtest": (".backtesting", True),
    "EqualWeightAllocator": (".backtesting", True),
    "BacktestFramework": (".backtesting", True),
    # ── portfolio/risk (via backtesting) ──
    "compute_volatility_summary": (".backtesting", True),
    "compute_drawdown": (".backtesting", True),
    "kelly_criterion": (".backtesting", True),
    "calculate_industry_exposure": (".backtesting", True),
    "calculate_factor_exposure": (".backtesting", True),
    "optimize_weights": (".backtesting", True),
    "calculate_concentration": (".backtesting", True),
    "calculate_shannon_entropy": (".backtesting", True),
    "calculate_gini_coefficient": (".backtesting", True),
    "calculate_industry_rotation": (".backtesting", True),
    "calculate_diversification_metrics": (".backtesting", True),
    "StructureEvolution": (".backtesting", True),
    "calculate_hhi_time_series": (".backtesting", True),
    "calculate_structure_evolution": (".backtesting", True),
    "OptimizationConstraints": (".backtesting", True),
    "OptimizationResult": (".backtesting", True),
    "mean_variance_optimization": (".backtesting", True),
    "risk_parity_optimization": (".backtesting", True),
    "black_litterman_optimization": (".backtesting", True),
    "compute_efficient_frontier": (".backtesting", True),
    "RebalancingConfig": (".backtesting", True),
    "RebalancingTrade": (".backtesting", True),
    "RebalancingResult": (".backtesting", True),
    "calculate_rebalancing_trades": (".backtesting", True),
    "apply_rebalancing_schedule": (".backtesting", True),
    "threshold_rebalance": (".backtesting", True),
    "RiskDecomposition": (".backtesting", True),
    "StressTestResult": (".backtesting", True),
    "decompose_risk": (".backtesting", True),
    "factor_risk_decomposition": (".backtesting", True),
    "run_stress_test": (".backtesting", True),
    "monte_carlo_var": (".backtesting", True),
    "equal_weights": (".backtesting", True),
    "normalize_weight_scores": (".backtesting", True),
    "inverse_volatility_weights": (".backtesting", True),
    "inverse_covariance_weights": (".backtesting", True),
    # ── mining (optional: DEAP) ──
    "GeneticMiner": (".mining", True),
    "RobustGeneticMiner": (".mining", True),
    "FactorGenerator": (".mining", True),
    "mine_and_evaluate": (".mining", True),
    "mine_with_fdr": (".mining", True),
    "run_mining_pipeline": (".mining", True),
    "search_and_promote": (".mining", True),
    "ChampionRegistry": (".mining", True),
    "ChampionFactor": (".mining", True),
    "detect_regime": (".mining", True),
    "evaluate_ic": (".mining", True),
    "discover_recent_factors": (".mining", True),
    "dedup_by_correlation": (".mining", True),
    "evaluate_mined_factors": (".mining", True),
    "WalkForwardEvalResult": (".mining", True),
    "build_factor_panel": (".mining", True),
    # ── core.types ──
    "MiningResult": (".core.types", False),
    # ── expression compiler ──
    "compile_formula": (".factors.expression.compiler", False),
    "validate_formula": (".factors.expression.compiler", False),
    "get_available_functions": (".factors.expression.compiler", False),
    "compute_formula": (".factors.expression.compute", False),
    # ── ml v2 ──
    "WeakFactorPipelineV2": (".ml.v2.pipeline", False),
    "PipelineConfig": (".ml.v2.pipeline", False),
    # ── backtesting strategies ──
    "BaseStrategy": (".backtesting.strategies", True),
    "EqualWeightStrategy": (".backtesting.strategies", True),
    "MarketCapWeightStrategy": (".backtesting.strategies", True),
    "MomentumStrategy": (".backtesting.strategies", True),
    "MeanReversionStrategy": (".backtesting.strategies", True),
    "MultiFactorLayeredStrategy": (".backtesting.strategies", True),
    "RegimeAwareStrategy": (".backtesting.strategies", True),
    "SignalTimingStrategy": (".backtesting.strategies", True),
    "TopKRankStrategy": (".backtesting.strategies", True),
    "StrategyRegistry": (".backtesting.strategies", True),
    "StrategyMetadata": (".backtesting.strategies", True),
    "FactorProfile": (".backtesting.strategies", True),
    "ProfileManager": (".backtesting.strategies", True),
    "profile_to_strategy": (".backtesting.strategies", True),
    # ── strategy parameter search ──
    "SearchConfig": (".backtesting.search_strategy", True),
    "SearchResult": (".backtesting.search_strategy", True),
    "random_search": (".backtesting.search_strategy", True),
    "forward_selection": (".backtesting.search_strategy", True),
    "enumerate_templates": (".backtesting.search_strategy", True),
    # ── visualization ──
    "plot_ic_timeseries": (".visualization", False),
    "plot_ic_decay": (".visualization", False),
    "plot_group_returns": (".visualization", False),
    "plot_correlation_heatmap": (".visualization", False),
    "plot_factor_radar": (".visualization", False),
    "plot_equity_curve": (".visualization", False),
    "plot_rolling_metrics": (".visualization", False),
    "plot_ic_distribution": (".visualization", False),
    "plot_equity_curves_multi": (".visualization", False),
    "plot_cumulative_returns_comparison": (".visualization", False),
    "plot_holdings_count": (".visualization", False),
    "plot_monthly_distribution": (".visualization", False),
    "plot_metrics_comparison_bar": (".visualization", False),
    "plot_drawdown_curve": (".visualization", False),
    "plot_monthly_returns_bar": (".visualization", False),
    "FactorTearSheet": (".visualization", False),
    "generate_mining_report": (".visualization", False),
    "generate_comparison_report": (".visualization", False),
    "generate_full_report": (".visualization", False),
    "MarkdownReportGenerator": (".visualization", False),
    "HTMLReporter": (".visualization", False),
    "ExcelReporter": (".visualization", False),
}

_CACHE: dict[str, object] = {}

__all__ = list(_ATTR_MAP.keys()) + ["__version__"]


def __getattr__(name: str):
    if name in _CACHE:
        result = _CACHE[name]
        if result is _MISSING:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
        return result

    entry = _ATTR_MAP.get(name)
    if entry is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    mod_name, try_wrap = entry
    try:
        mod = importlib.import_module(mod_name, __package__)
        result = getattr(mod, name)
    except ImportError:
        if try_wrap:
            _CACHE[name] = _MISSING
            raise AttributeError(
                f"module {__name__!r} has no attribute {name!r} "
                f"(optional dependency not installed for {mod_name})"
            )
        raise
    except AttributeError:
        _CACHE[name] = _MISSING
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r} (not found in {mod_name})"
        )

    _CACHE[name] = result
    return result


_MISSING = object()
