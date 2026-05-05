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

# 风控指标
from .risk import (
    compute_volatility_summary,
    compute_drawdown,
    kelly_criterion,
)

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

# 回测引擎 (可选依赖: vectorbt)
try:
    from .backtesting import (
        single_factor_backtest, multi_factor_backtest, compare_strategies,
        BacktestMetrics, BacktestResult,
    )
except ImportError:
    pass

# 因子挖掘 (可选依赖: DEAP)
try:
    from .mining import GeneticMiner, mine_and_evaluate, mine_with_fdr
except ImportError:
    pass

# 因子生成器
from .generation import FactorGenerator

# 通达信公式编译器
from .formula.compiler import compile_formula, validate_formula, get_available_functions
from .formula.compute import compute_formula

# 组合分析
from .portfolio import (
    calculate_industry_exposure, calculate_factor_exposure,
    optimize_weights, calculate_concentration,
)

# 策略系统
from .strategies import (
    BaseStrategy, EqualWeightStrategy, MarketCapWeightStrategy,
    MomentumStrategy, MeanReversionStrategy,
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
    "ma",
    "ema",
    "macd",
    "boll",
    "rsi",
    "kdj",
    "atr",
    "volatility",
    "obv",
    "mfi",
    "cross_up",
    "cross_down",
    "bias",
    "roc",
    "momentum",
    "adx",
    # 因子计算
    "FactorAPI",
    # 信号检测
    "SignalDetector",
    # 风控指标
    "compute_volatility_summary",
    "compute_drawdown",
    "kelly_criterion",
    # 因子评估与分析
    "Evaluator",
    "EvaluationResult",
    "FactorScorer",
    "FactorSelector",
    "QualityGate",
    "FactorMonitor",
    "FDRController",
    "OverfittingDetector",
    "FactorRegistry",
    "create_tear_sheet",
    "create_summary_table",
    "ic_half_life",
    "align_panels",
    # 回测引擎 (可选)
    "single_factor_backtest",
    "multi_factor_backtest",
    "compare_strategies",
    "BacktestMetrics",
    "BacktestResult",
    # 因子挖掘 (可选)
    "GeneticMiner",
    "mine_and_evaluate",
    "mine_with_fdr",
    # 因子生成
    "FactorGenerator",
    # 公式编译器
    "compile_formula",
    "validate_formula",
    "get_available_functions",
    "compute_formula",
    # 组合分析
    "calculate_industry_exposure",
    "calculate_factor_exposure",
    "optimize_weights",
    "calculate_concentration",
    # 策略系统
    "BaseStrategy",
    "EqualWeightStrategy",
    "MarketCapWeightStrategy",
    "MomentumStrategy",
    "MeanReversionStrategy",
]
