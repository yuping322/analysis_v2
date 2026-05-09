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

# 便捷数据获取
from .data import (
    get_stock_daily,
    get_valuation,
    get_index_valuation,
    get_financial,
    get_finance_indicators,
    get_index_daily,
    get_index_components,
    get_market_spot,
    get_trading_calendar,
    get_stock_info,
    get_money_flow,
    get_north_money,
    get_margin_trading,
)

# 指标计算模块
from . import indicators

# 常用指标函数
from .indicators import (
    ma,
    ema,
    macd,
    boll,
    rsi,
    kdj,
    atr,
    volatility,
    obv,
    mfi,
    cross_up,
    cross_down,
    bias,
    roc,
    momentum,
    adx,
)

# 因子计算（选股）
from .factors import FactorAPI

# 信号检测（择时）
from .signals import SignalDetector

# 风控指标 & 组合分析（懒加载，避免 vectorbt 依赖缺失）
_BT_FUNCS = {
    'compute_volatility_summary', 'compute_drawdown', 'kelly_criterion',
    'calculate_industry_exposure', 'calculate_factor_exposure',
    'optimize_weights', 'calculate_concentration',
    'calculate_shannon_entropy', 'calculate_gini_coefficient',
    'calculate_industry_rotation', 'calculate_diversification_metrics',
    'StructureEvolution', 'calculate_hhi_time_series', 'calculate_structure_evolution',
    'OptimizationConstraints', 'OptimizationResult',
    'mean_variance_optimization', 'risk_parity_optimization',
    'black_litterman_optimization', 'compute_efficient_frontier',
    'RebalancingConfig', 'RebalancingTrade', 'RebalancingResult',
}
def __getattr__(name):
    if name in _BT_FUNCS:
        import importlib
        m = importlib.import_module('.backtesting', __package__)
        return getattr(m, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__version__ = "2.0.0"

# 因子评估与分析
from . import evaluation
from .evaluation import (
    Evaluator,
    EvaluationResult,
    QualityGate,
    FDRController,
    OverfittingDetector,
    FactorMonitor,
    FactorRegistry,
    FactorScorer,
    FactorSelector,
    create_tear_sheet,
    create_summary_table,
    ic_half_life,
    quantize_factor,
)

# 时序评分
from .evaluation.temporal_scoring import (
    TemporalScoreConfig, FactorScore, CompositeScoreResult,
    percentile_normalize, zscore_normalize, compute_temporal_score,
)

# 回测引擎 (可选依赖: vectorbt)
try:
    from .backtesting import (
        single_factor_backtest, multi_factor_backtest, compare_strategies,
        strategies_to_dataframe, run_batch_backtest, BatchResult,
        BacktestMetrics, BacktestResult, PeriodBreakdown, RollingMetrics,
        calculate_metrics, calculate_period_breakdown, calculate_rolling_metrics,
        RoundTrip, TradeAnalysisResult, rebuild_round_trips, analyze_trades,
        SignificanceResult, bootstrap_sharpe_ci, bootstrap_annual_return_ci,
        calculate_significance, sensitivity_analysis,
        BacktestValidator, ValidationError,
        PositionAnalysisResult, analyze_positions_from_trades, compute_holdings_snapshot,
        SignalLoader, SignalLoaderWithFilter,
        daily_hold_backtest, EqualWeightAllocator,
        BacktestFramework,
    )
except ImportError:
    pass

# MiningResult (from core.types, formerly types_integration)
from .core.types import MiningResult

# 因子挖掘 (可选依赖: DEAP)
try:
    from .mining import (
        GeneticMiner, RobustGeneticMiner, FactorGenerator,
        mine_and_evaluate, mine_with_fdr,
        run_mining_pipeline, search_and_promote,
        ChampionRegistry, ChampionFactor,
        detect_regime, evaluate_ic, discover_recent_factors, dedup_by_correlation,
        evaluate_mined_factors, WalkForwardEvalResult,
        build_factor_panel,
    )
except ImportError:
    pass

# 通达信公式编译器 (已合并到 expression/)
from .factors.expression.compiler import compile_formula, validate_formula, get_available_functions
from .factors.expression.compute import compute_formula

# 组合分析（已合并到 backtesting/，懒加载）
# 函数在 __getattr__ 中处理

# 策略系统（已并入 mining/strategies/）
from .mining import (
    BaseStrategy, EqualWeightStrategy, MarketCapWeightStrategy,
    MomentumStrategy, MeanReversionStrategy,
    MultiFactorLayeredStrategy, RegimeAwareStrategy, SignalTimingStrategy, TopKRankStrategy,
    StrategyRegistry, StrategyMetadata,
    FactorProfile, ProfileManager, profile_to_strategy,
    SearchConfig, SearchResult, random_search, forward_selection, enumerate_templates,
)

# 可视化 (含 Markdown 报告生成，原 reporting/)
from .visualization import (
    plot_ic_timeseries, plot_ic_decay, plot_group_returns,
    plot_correlation_heatmap, plot_factor_radar, plot_equity_curve,
    plot_rolling_metrics, plot_ic_distribution,
    plot_equity_curves_multi, plot_cumulative_returns_comparison,
    plot_holdings_count, plot_monthly_distribution,
    plot_metrics_comparison_bar, plot_drawdown_curve, plot_monthly_returns_bar,
    FactorTearSheet, generate_mining_report, generate_comparison_report, generate_full_report,
    MarkdownReportGenerator, HTMLReporter, ExcelReporter,
)

__all__ = [
    # 数据获取
    "get_stock_daily",
    "get_valuation",
    "get_index_valuation",
    "get_financial",
    "get_finance_indicators",
    "get_index_daily",
    "get_index_components",
    "get_market_spot",
    "get_trading_calendar",
    "get_stock_info",
    "get_money_flow",
    "get_north_money",
    "get_margin_trading",
    # 指标模块
    "indicators",
    # 常用指标
    "ma", "ema", "macd", "boll", "rsi", "kdj", "atr", "volatility",
    "obv", "mfi", "cross_up", "cross_down", "bias", "roc", "momentum", "adx",
    # 因子计算
    "FactorAPI",
    # 信号检测
    "SignalDetector",
    # 风控指标
    "compute_volatility_summary", "compute_drawdown", "kelly_criterion",
    # 因子评估与分析
    "Evaluator", "EvaluationResult", "FactorScorer", "FactorSelector",
    "QualityGate", "FactorMonitor", "FDRController", "OverfittingDetector",
    "FactorRegistry", "create_tear_sheet", "create_summary_table",
    "ic_half_life", "align_panels",
    # 时序评分
    "TemporalScoreConfig", "FactorScore", "CompositeScoreResult",
    "percentile_normalize", "zscore_normalize", "compute_temporal_score",
    # 回测引擎 (可选)
    "single_factor_backtest", "multi_factor_backtest", "compare_strategies",
    "strategies_to_dataframe", "run_batch_backtest", "BatchResult",
    "BacktestMetrics", "BacktestResult", "PeriodBreakdown", "RollingMetrics",
    "calculate_metrics", "calculate_period_breakdown", "calculate_rolling_metrics",
    "RoundTrip", "TradeAnalysisResult", "rebuild_round_trips", "analyze_trades",
    "SignificanceResult", "bootstrap_sharpe_ci", "bootstrap_annual_return_ci",
    "calculate_significance", "sensitivity_analysis",
    "BacktestValidator", "ValidationError",
    "PositionAnalysisResult", "analyze_positions_from_trades", "compute_holdings_snapshot",
    "SignalLoader", "SignalLoaderWithFilter",
    "daily_hold_backtest", "EqualWeightAllocator",
    "BacktestFramework",
    # 因子挖掘 (可选)
    "GeneticMiner", "RobustGeneticMiner", "FactorGenerator",
    "mine_and_evaluate", "mine_with_fdr",
    "run_mining_pipeline", "search_and_promote",
    "ChampionRegistry", "ChampionFactor",
    "detect_regime", "evaluate_ic", "discover_recent_factors", "dedup_by_correlation",
    "evaluate_mined_factors", "WalkForwardEvalResult",
    "build_factor_panel",
    "MiningResult",
    # 公式编译器
    "compile_formula", "validate_formula", "get_available_functions", "compute_formula",
    # 组合分析
    "calculate_industry_exposure", "calculate_factor_exposure", "optimize_weights",
    "calculate_concentration", "calculate_shannon_entropy", "calculate_gini_coefficient",
    "calculate_industry_rotation", "calculate_diversification_metrics",
    "StructureEvolution", "calculate_hhi_time_series", "calculate_structure_evolution",
    "OptimizationConstraints", "OptimizationResult",
    "mean_variance_optimization", "risk_parity_optimization",
    "black_litterman_optimization", "compute_efficient_frontier",
    "RebalancingConfig", "RebalancingTrade", "RebalancingResult",
    "calculate_rebalancing_trades", "apply_rebalancing_schedule", "threshold_rebalance",
    "RiskDecomposition", "StressTestResult",
    "decompose_risk", "factor_risk_decomposition", "run_stress_test", "monte_carlo_var",
    "equal_weights", "normalize_weight_scores", "inverse_volatility_weights", "inverse_covariance_weights",
    # 策略系统
    "BaseStrategy", "EqualWeightStrategy", "MarketCapWeightStrategy",
    "MomentumStrategy", "MeanReversionStrategy",
    "MultiFactorLayeredStrategy", "RegimeAwareStrategy", "SignalTimingStrategy", "TopKRankStrategy",
    "StrategyRegistry", "StrategyMetadata",
    "SearchConfig", "SearchResult", "random_search", "forward_selection", "enumerate_templates",
    "FactorProfile", "ProfileManager", "profile_to_strategy",
    # 可视化
    "plot_ic_timeseries", "plot_ic_decay", "plot_group_returns",
    "plot_correlation_heatmap", "plot_factor_radar", "plot_equity_curve",
    "plot_rolling_metrics", "plot_ic_distribution",
    "plot_equity_curves_multi", "plot_cumulative_returns_comparison",
    "plot_holdings_count", "plot_monthly_distribution",
    "plot_metrics_comparison_bar", "plot_drawdown_curve", "plot_monthly_returns_bar",
    "FactorTearSheet", "generate_mining_report", "generate_comparison_report", "generate_full_report",
    "MarkdownReportGenerator", "HTMLReporter", "ExcelReporter",
]
