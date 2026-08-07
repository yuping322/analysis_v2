"""
Data 模块 - 数据适配层与便捷获取函数

数据源在导入时自动初始化，可通过 core.config.DEFAULT_DATA_SOURCE 配置。

使用方式:
    from analysis_v2.data import get_stock_daily, get_valuation
    df = get_stock_daily("000001.SZ", count=100)

P6-B3（2026-08-07）：`data_v2`（`domains/`/`sources/`/`mixin.py`/
`production.py`，唯一导出冻结公共 API：`DomainMixin`/`LiveSource`/`View`/
`build_production_view`/`build_view`）并入本包，`_v2` 后缀退役——迁移期间
用后缀区分新旧两条读路径，旧路径（`abstract_data_source.py` 的 15 个
Mixin + 10 个未迁移 adapter）仍在，跟新栈 `View` 共存于同一个
`analysis_v2.data` 命名空间下，不冲突（不同子模块，`__all__` 无重名）。
见 docs/design/data_v2_and_data_download_v2_20260803.md、
docs/plans/data_v2_migration_plan_20260803.md P6-B3 执行记录。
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

# data_v2 唯一导出冻结公共 API（P6-B3 并入，见上方模块 docstring）
from .mixin import DomainMixin, LiveSource, View, build_view
from .production import build_production_view

# Module-level alias so `from ..data import get_data_source` works
get_data_source = DataSourceContext.get_data_source

# Provider 方法发现（用于 CLI 命令展示）
from .provider_registry import discover_methods

# 数据源适配器 - 懒加载（避免 akshare/py_mini_racer 在 ARM macOS 崩溃）
# 实际 import 由 __getattr__ 或 _ensure_initialized 按需触发
#
# StorageDataSource（storage.py）已在 P6-B1（2026-08-07）删除——功能已被
# data_v2.View 取代，`_ADAPTER_CLASSES` 不再有它的懒加载条目。

# JoinQuant 适配器（如果 jqdatasdk/jqdata 可用）
try:
    from .joinquant_adapter import JoinQuantDataSource
except ImportError:
    JoinQuantDataSource = None  # type: ignore

# Lixinger / BigQuant / Mootdx — 懒加载
LixingerDataSource = None
BigQuantDataSource = None
MootdxDataSource = None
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

# Mootdx 通达信实时数据源适配器
try:
    from .mootdx_adapter import MootdxDataSource
except ImportError:
    MootdxDataSource = None  # type: ignore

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
        elif DEFAULT_DATA_SOURCE == "bigquant" and BigQuantDataSource is not None:
            _init_and_register("bigquant", BigQuantDataSource())
        elif DEFAULT_DATA_SOURCE == "mootdx" and MootdxDataSource is not None:
            from ..core.config import MOOTDX_BESTIP, MOOTDX_TIMEOUT

            _init_and_register(
                "mootdx", MootdxDataSource(bestip=MOOTDX_BESTIP, timeout=MOOTDX_TIMEOUT)
            )
        elif DEFAULT_DATA_SOURCE == "newsnow":
            _init_and_register("newsnow", NewsNowDataSource())
        # "storage"/"session"/"auto" 三个分支已在 P6-B1 深化（2026-08-07）
        # 删除——分别构造 storage.py::StorageDataSource（P6 计划删除的
        # 四个旧栈文件之一）、以 StorageDataSource 为 base_ds 的
        # session_cache.py::SessionDataSource、router.py::AutoDataSource
        # （同样计划删除）。三者都不再需要显式分支：`DataSourceContext.
        # get_data_source()`（`core/data_context.py`）本身已经内建等价的
        # View 版懒加载默认值——`_default_session_factory_impl` 用
        # `data_v2.build_production_view()` 当 `base_ds` 构造
        # `SessionDataSource`，跟这里删掉的 "session" 分支做的事完全一样，
        # 只是数据源从 `StorageDataSource` 换成 `View`（读同一批 parquet
        # 缓存，同一个 `data_cache/market_data` 目录，行为等价）。这里不再
        # 匹配任何分支时会直接跳过 if/elif 链、`_initialized` 照常置
        # True——不注册显式数据源，后续 `DataSourceContext.
        # get_data_source()` 走那条内建 View fallback，不是遗漏。
        # `DEFAULT_DATA_SOURCE` 默认值同步从 "storage" 改成 "view"（见
        # core/config.py），"view" 不匹配任何分支，就是这条自然 fallback
        # 的显式记号。

        _initialized = True


# 暴露的便捷 API 方法（懒加载绑定到当前数据源）。
#
# P6（2026-08-07）之前，这里是 `from . import router as _router` +
# `AutoRegistry.get().build().api_methods`——router.py 导入时会补上 7 个
# 没有 Mixin 归属的 legacy operation（get_dividend_plan 等），".build()"
# 再从全部已登记的 TableDef/OperationDef 派生出暴露方法集合。这个写法的
# 副作用是：只要 `import analysis_v2.data`（哪怕只想用一个不相关的符号），
# 就会把 router.py 整个 eager import 一遍——这是 router.py 能否删除的
# 第一道真实阻塞点（比任何单个模块对 router.py 的直接引用都根本），已在
# 迁移计划文档 P6 执行记录里记录。
#
# 现在直接从 schemas（零依赖契约层，不经过 AutoRegistry/router.py）派生：
# `_load_all_table_defs()`/`_load_all_operation_defs()` 是同一份
# TableDef/OperationDef 的唯一事实源，`api_expose` 字段的语义完全不变。
# 7 个没有 Mixin 归属的 legacy operation 名字直接写死在这里（不是"重新
# 发明一个新的登记系统"——这 7 个方法本来就不是从任何契约声明派生的，
# 见 `router.py::_LEGACY_OPERATIONS` 的注释：它们直接写在 AbstractDataSource
# 类体上，或者只在个别 adapter 上临时实现，从未进入过任何接口定义）。
from ..schemas import (
    _load_all_operation_defs as _load_ops,
)
from ..schemas import (
    _load_all_table_defs as _load_tables,
)
from ..schemas.base import resolve_route_method as _method_for_table

# router.py::_LEGACY_OPERATIONS 里没有 Mixin 归属、因此不在任何
# schemas/contracts/*.py OPERATIONS 声明里的方法名（get_stock_list 已在
# P6 期间补齐了真正的 OperationDef 声明，从这个列表移除，见 P6 执行记录）。
# 注意 get_fund_share 原声明 api_expose=False，不进 _API_METHODS——照抄这个
# 差异，不是遗漏。
_ORPHAN_LEGACY_API_METHODS = frozenset(
    {
        "get_dividend_plan",
        "get_stock_comment",
        "get_technical_ranking",
        "is_available",
        "get_sector_fund_flow",
        "get_stock_hk_daily",
    }
)


def _build_api_methods() -> list[str]:
    methods: set[str] = set(_ORPHAN_LEGACY_API_METHODS)
    for td in _load_tables():
        if td.api_expose:
            methods.add(_method_for_table(td))
            methods.update(td.aliases)
    for op in _load_ops():
        if op.api_expose:
            methods.add(op.method)
    return sorted(methods)


_API_METHODS = _build_api_methods()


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
    # data_v2 唯一导出冻结公共 API（P6-B3 并入）
    "DomainMixin",
    "LiveSource",
    "View",
    "build_production_view",
    "build_view",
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
    "AKShareDataSource",
    "EastMoneyDataSource",
    "BaoStockDataSource",
    "TushareDataSource",
    "EFinanceDataSource",
    "JoinQuantDataSource",
    "BigQuantDataSource",
    "MootdxDataSource",
    "NewsNowDataSource",
    "LixingerDataSource",
    "get_news_data",
    "get_news_sources",
] + _API_METHODS
