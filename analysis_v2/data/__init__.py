"""
Data 模块 - 数据适配层与便捷获取函数

数据源在导入时自动初始化，可通过 core.config.DEFAULT_DATA_SOURCE 配置。

使用方式:
    from analysis_v2.data import get_stock_daily, get_valuation
    df = get_stock_daily("000001.SZ", count=100)
"""

from __future__ import annotations

# py_mini_racer Python 3.12+ ARM macOS 兼容性修复
# 上游 issue: dlsym mr_eval_context symbol not found
import logging
import threading
import warnings

warnings.filterwarnings("ignore", category=UserWarning, module="py_mini_racer")
warnings.filterwarnings("ignore", message=".*pkg_resources.*deprecated.*")

logger = logging.getLogger(__name__)
try:
    import py_mini_racer

    try:
        _orig_MiniRacer = py_mini_racer.MiniRacer
    except AttributeError:
        # MiniRacer C extension failed to load (ARM macOS dlsym issue)
        # Create a stub class so akshare's air_zhenqi import doesn't fail
        _orig_MiniRacer = None

    class _SafeMiniRacer:
        def __init__(self, *args, **kwargs):
            self._impl = None
            if _orig_MiniRacer is not None:
                try:
                    self._impl = _orig_MiniRacer(*args, **kwargs)
                except AttributeError:
                    logger.debug(
                        "py_mini_racer.MiniRacer() failed (dlsym), using stub",
                        exc_info=True,
                    )

        def eval(self, *args, **kwargs):
            if self._impl is None:
                return None
            try:
                return self._impl.eval(*args, **kwargs)
            except AttributeError:
                return None

        def call(self, *args, **kwargs):
            if self._impl is None:
                return None
            try:
                return self._impl.call(*args, **kwargs)
            except AttributeError:
                return None

        def __del__(self):
            if self._impl is not None and _orig_MiniRacer is not None:
                try:
                    _orig_MiniRacer.__del__(self._impl)
                except Exception:
                    pass

    py_mini_racer.MiniRacer = _SafeMiniRacer
except ImportError:
    pass

# 抽象数据源接口
# DataSourceContext 已从 abstract_data_source 导入
from .abstract_data_source import (
    AbstractDataSource,
    AdjustType,
    AuxiliaryMixin,
    ConceptMixin,
    CorporateEventMixin,
    DataSourceContext,
    FinancialMixin,
    FinancialTable,
    FundMixin,
    IndexIndustryMixin,
    IndustryLevel,
    MacroMixin,
    # 类别 Mixin - 部分实现用
    MarketDataMixin,
    MinuteFreq,
    MoneyFlowMixin,
    NewsMixin,
    RealTimeMixin,
    ReportPeriod,
    ShareholderMixin,
    TradingEventMixin,
    ValuationMixin,
)

# Module-level alias so `from ..data import get_data_source` works
get_data_source = DataSourceContext.get_data_source

# Provider 方法发现（用于 CLI 命令展示）
from .provider_registry import discover_methods

# 数据源适配器 - 懒加载（避免 akshare/py_mini_racer 在 ARM macOS 崩溃）
# 实际 import 由 __getattr__ 或 _ensure_initialized 按需触发
from .storage import (
    StorageDataSource,  # 唯一非懒加载的（纯 parquet 读取，无 akshare 依赖）
)

# JoinQuant 适配器（如果 jqdatasdk/jqdata 可用）
try:
    from .joinquant_adapter import JoinQuantDataSource
except ImportError:
    JoinQuantDataSource = None  # type: ignore

# JoinQuant CLI 适配器（通过 JS CLI 调用 Notebook）
try:
    from .joinquant_cli_adapter import JoinQuantCLIAdapter
except ImportError:
    JoinQuantCLIAdapter = None  # type: ignore

# Lixinger / BigQuant / Mootdx / THSQuant — 懒加载
LixingerDataSource = None
BigQuantDataSource = None
MootdxDataSource = None
THSQuantDataSource = None
NewsNowDataSource = None

# BigQuant 适配器（通过 CLI）
try:
    from .bigquant_data_adapter import BigQuantDataSource
except ImportError:
    BigQuantDataSource = None  # type: ignore

# 理杏仁适配器（如果存在）
try:
    from .lixinger_adapter import LixingerDataSource
except ImportError:
    LixingerDataSource = None  # type: ignore

# THSQuant 适配器
try:
    from .thsquant_adapter import THSQuantDataSource
except ImportError:
    THSQuantDataSource = None  # type: ignore

# Mootdx 通达信实时数据源适配器
try:
    from .mootdx_adapter import MootdxDataSource
except ImportError:
    MootdxDataSource = None  # type: ignore

# RiceQuant 适配器（通过 JS CLI 调用 Notebook）
# from .ricequant_adapter import RiceQuantDataSource

# 数据源适配器（懒加载 - 避免导入 akshare 触发 py_mini_racer dlsym 崩溃）
_ADAPTER_CLASSES = {
    "AKShareDataSource": "akshare_adapter",
    "EastMoneyDataSource": "eastmoney_adapter",
    "BaoStockDataSource": "baostock_adapter",
    "TushareDataSource": "tushare_adapter",
    "EFinanceDataSource": "efinance_adapter",
    "NewsNowDataSource": "newsnow_adapter",
}

# 自动初始化数据源（延迟到首次调用 API 时执行）
_initialized = False
_init_lock = threading.Lock()


def _ensure_initialized() -> None:
    global _initialized
    if _initialized or DataSourceContext.is_initialized():
        return
    with _init_lock:
        if _initialized or DataSourceContext.is_initialized():
            _initialized = True
            return

        from ..core.config import DEFAULT_DATA_SOURCE

        def _init_and_register(name: str, ds_instance) -> None:
            DataSourceContext.set_data_source(ds_instance)

        if DEFAULT_DATA_SOURCE == "akshare":
            from .akshare_adapter import AKShareDataSource

            _init_and_register("akshare", AKShareDataSource())
        elif DEFAULT_DATA_SOURCE == "eastmoney":
            from .eastmoney_adapter import EastMoneyDataSource

            _init_and_register("eastmoney", EastMoneyDataSource())
        elif DEFAULT_DATA_SOURCE == "baostock":
            from .baostock_adapter import BaoStockDataSource

            _init_and_register("baostock", BaoStockDataSource())
        elif DEFAULT_DATA_SOURCE == "tushare":
            from .tushare_adapter import TushareDataSource

            _init_and_register("tushare", TushareDataSource())
        elif DEFAULT_DATA_SOURCE == "efinance":
            from .efinance_adapter import EFinanceDataSource

            _init_and_register("efinance", EFinanceDataSource())
        elif DEFAULT_DATA_SOURCE == "lixinger" and LixingerDataSource is not None:
            _init_and_register("lixinger", LixingerDataSource())
        elif DEFAULT_DATA_SOURCE == "jk2bt":
            from .jk2bt_data_adapter import Jk2btDataAdapter

            _init_and_register("jk2bt", Jk2btDataAdapter())
        elif DEFAULT_DATA_SOURCE == "joinquant" and JoinQuantDataSource is not None:
            _init_and_register("joinquant", JoinQuantDataSource())
        elif DEFAULT_DATA_SOURCE == "joinquant_cli" and JoinQuantCLIAdapter is not None:
            _init_and_register("joinquant_cli", JoinQuantCLIAdapter())
        elif DEFAULT_DATA_SOURCE == "bigquant" and BigQuantDataSource is not None:
            _init_and_register("bigquant", BigQuantDataSource())
        elif DEFAULT_DATA_SOURCE == "thsquant" and THSQuantDataSource is not None:
            _init_and_register("thsquant", THSQuantDataSource())
        elif DEFAULT_DATA_SOURCE == "mootdx" and MootdxDataSource is not None:
            from ..core.config import MOOTDX_BESTIP, MOOTDX_TIMEOUT

            _init_and_register(
                "mootdx", MootdxDataSource(bestip=MOOTDX_BESTIP, timeout=MOOTDX_TIMEOUT)
            )
        elif DEFAULT_DATA_SOURCE == "newsnow":
            _init_and_register("newsnow", NewsNowDataSource())
        elif DEFAULT_DATA_SOURCE == "storage":
            from ..core.schemas import TABLES
            from .storage import StorageDataSource

            _init_and_register("storage", StorageDataSource(table_registry=TABLES))
        elif DEFAULT_DATA_SOURCE == "session":
            from datetime import date

            from ..core.config import LOOKBACK_DAYS
            from ..core.schemas import TABLES
            from ..core.symbols import _read_all_symbols_txt
            from .session_cache import SessionDataSource
            from .storage import StorageDataSource

            base_ds = StorageDataSource(table_registry=TABLES)
            symbols = _read_all_symbols_txt()
            end_date = date.today().strftime("%Y-%m-%d")
            _init_and_register(
                "session",
                SessionDataSource(
                    base_ds, symbols, end_date, max_daily_count=LOOKBACK_DAYS
                ),
            )
        elif DEFAULT_DATA_SOURCE == "auto":
            try:
                from .router import AutoDataSource

                _init_and_register("auto", AutoDataSource())
            except Exception as e:
                logger.debug("AutoDataSource not available: %s", e)

        _initialized = True


# 暴露的便捷 API 方法（懒加载绑定到当前数据源）
_API_METHODS = [
    "is_available",
    "get_stock_daily",
    "get_stock_minute",
    "get_call_auction",
    "get_valuation",
    "get_index_valuation",
    "get_financial",
    "get_finance_indicators",
    "get_dividend",
    "get_index_daily",
    "get_index_components",
    "get_industry_daily",
    "get_industry_list",
    "get_industry_classification",
    "get_bond_yield",
    "get_market_spot",
    "get_money_flow",
    "get_north_money",
    "get_north_money_holdings",
    "get_sector_fund_flow",
    "get_analyst_forecast",
    "get_trading_calendar",
    "get_stock_info",
    "get_ah_premium",
    "get_margin_trading",
    "get_limit_list",
    "get_shareholder_data",
    "get_macro_indicator",
    "get_dragon_tiger_list",
    "get_dragon_tiger_summary",
    "get_limit_up_pool",
    "get_limit_down_pool",
    "get_limit_stats",
    "get_block_deal",
    "get_block_deal_summary",
    "get_equity_pledge",
    "get_restricted_release",
    "get_goodwill_data",
    "get_repurchase_data",
    "get_performance_forecast",
    "get_performance_express",
    "get_institutional_research",
    "get_concept_list",
    "get_concept_constituents",
    "get_sector_fund_flow",
    "get_stock_hk_daily",
    "get_stock_industry",
    "get_name_history",
    "get_st_stocks",
    "get_etf_list",
    "get_etf_hist",
    "get_fund_nav",
    "get_convert_bond_list",
    "get_convert_bond_hist",
    "get_fund_portfolio",
    "get_lof_list",
    "get_cpi_data",
    "get_ppi_data",
    "get_pmi_index",
    "get_m2_supply",
    "get_gdp",
    "get_gold_price",
    "get_crude_oil",
    "get_commodity_futures_daily",
    "get_shibor_rate",
    "get_social_financing",
    "get_foreign_trade",
    "get_currency_exchange_rate",
    "get_macro_series",
    "get_top_shareholders",
    "get_top10_float_shareholders",
    "get_institution_holdings",
    "get_shareholder_changes",
    "get_news_data",
    "get_news_sources",
    "get_index_spot",
    "get_index_minute",
    "get_index_weight",
    "get_dividend_plan",
    "get_peer_comparison",
    "get_management_holdings",
    "get_share_structure",
    "get_new_high_low_stat",
    "get_below_net_asset_stat",
    "get_market_anomalies",
    "get_esg_rating",
    "get_stock_comment",
    "get_technical_ranking",
    "get_stock_news",
    "get_news_flash",
    "get_analyst_report",
    "get_insider_trade",
    "get_major_contract",
    "get_interactive_qa",
    "get_stock_hot_rank",
    "get_stock_announcement",
    "get_eco_calendar",
    "get_policy_news",
    "get_news_sentiment_daily",
    "get_realtime_news",
    "get_realtime_hot",
]


_GETTING_ATTR = False
_GETTING_ATTR_LOCK = threading.Lock()


def __getattr__(name: str):
    """Lazy binding: route API calls + lazy adapter imports."""
    global _GETTING_ATTR
    if name in _API_METHODS:
        with _GETTING_ATTR_LOCK:
            if _GETTING_ATTR:
                raise AttributeError(
                    f"module '{__name__}' has no attribute '{name}' (recursive __getattr__ detected)"
                )
            _GETTING_ATTR = True
        try:
            _ensure_initialized()
            ds = DataSourceContext.get_data_source()
            if ds is not None and hasattr(ds, name):
                return getattr(ds, name)
        finally:
            with _GETTING_ATTR_LOCK:
                _GETTING_ATTR = False
        raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
    if name in _ADAPTER_CLASSES:
        import importlib

        module = importlib.import_module(f".{_ADAPTER_CLASSES[name]}", __package__)
        return getattr(module, name)
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


__all__ = [
    # 抽象接口
    "AbstractDataSource",
    "DataSourceContext",
    "FinancialTable",
    "ReportPeriod",
    "AdjustType",
    "MinuteFreq",
    "IndustryLevel",
    # 类别 Mixin
    "MarketDataMixin",
    "RealTimeMixin",
    "ValuationMixin",
    "FinancialMixin",
    "IndexIndustryMixin",
    "MacroMixin",
    "MoneyFlowMixin",
    "TradingEventMixin",
    "CorporateEventMixin",
    "ConceptMixin",
    "FundMixin",
    "ShareholderMixin",
    "AuxiliaryMixin",
    "NewsMixin",
    # Provider 方法发现
    "discover_methods",
    # 适配器（懒加载）
    "StorageDataSource",
    "AKShareDataSource",
    "EastMoneyDataSource",
    "BaoStockDataSource",
    "TushareDataSource",
    "EFinanceDataSource",
    "JoinQuantDataSource",
    "JoinQuantCLIAdapter",
    "RiceQuantDataSource",
    "BigQuantDataSource",
    "MootdxDataSource",
    "NewsNowDataSource",
    "LixingerDataSource",
    "THSQuantDataSource",
    "get_news_data",
    "get_news_sources",
] + _API_METHODS
