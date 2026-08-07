"""生产环境唯一装配入口：全部 TableDef + 全部 OperationDef + 全部
DomainMixin，`base_dir` 指向真实 `data_cache/market_data`——跟旧
`StorageDataSource` 默认 base_dir 是同一目录，读取的是同一批已落盘的
parquet 文件，不需要额外搬迁数据。

P5 读取切换用这个函数替代所有 `StorageDataSource()`/`AutoDataSource()`
的构造点，见 docs/plans/data_v2_migration_plan_20260803.md P5。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..core.config import MARKET_DATA_DIR
from .domains.auxiliary import AuxiliaryDataMixin
from .domains.concept import ConceptDataMixin
from .domains.corporate_event import CorporateEventDataMixin
from .domains.financial import FinancialDataMixin
from .domains.index_industry import IndexIndustryDataMixin
from .domains.macro import MacroDataMixin
from .domains.market import MarketDataMixin
from .domains.news_event import NewsEventDataMixin
from .domains.trading_event import TradingEventDataMixin
from .domains.unimplemented import UnimplementedDataMixin
from .domains.valuation import ValuationDataMixin
from .mixin import DomainMixin, View, build_view

if TYPE_CHECKING:
    from pathlib import Path

    from .mixin import LiveSource


class _NewStackLiveSource:
    """`mixin.py::LiveSource` 协议唯一的生产实现——纯转发给
    `data_v2/sources/live_operations.py::NewStackLiveOperations`。

    历史注记（P6-B1 深化，2026-08-07）：这个类曾经叫
    `_LegacyRouterLiveSource`，`call()` 里有一条 `from ..data.router import
    AutoDataSource` fallback——`NewStackLiveOperations` 当时只覆盖 7 个
    `OperationDef` 方法，剩下 `get_policy_news`/`get_realtime_news`/
    `resolve_symbol_themes` 3 个走这条 fallback 桥接旧栈。这 3 个已经在
    `NewStackLiveOperations` 里补齐（`get_policy_news` 走 Tushare
    `pro.npr()`；`get_realtime_news`/`resolve_symbol_themes` 直接构造
    `NewsSentimentPipeline`/`ThemeLocalProvider`，两者均已在 P6-A2/A4 确认
    对 `storage.py`/`router.py`/`_registry.py`/`data_download/fetcher.py`
    四个真正要删除的目标文件零依赖，绕开 `router.py::AutoDataSource` 直接
    调用不会重新引入被删除目标的依赖），10 个真正会走到 `LiveSource.call()`
    的 `OperationDef` 方法现在全部由 `NewStackLiveOperations` 覆盖，
    `from ..data.router import AutoDataSource` 这条 fallback 因此可以删除。

    保留这个薄转发层（而不是直接把 `NewStackLiveOperations()` 当
    `live_source` 传给 `build_view`）纯粹是为了不动 `build_production_view`
    的签名/装配逻辑——`live_source` 参数、`LiveSource` 协议本身不变。
    `NewStackLiveOperations` 现在对旧栈 `analysis_v2.data.news.*`/
    `analysis_v2.data.theme_provider` 有直接引用（供 `get_realtime_news`/
    `resolve_symbol_themes` 用），这两个引用点跟这个类一样都在
    `tests/test_architecture.py::ALLOWED_LEGACY_DATA_REFERENCE_FILES`
    白名单里——原因见 `sources/live_operations.py` 模块 docstring：两个
    子系统均已确认对四个删除目标零依赖，不是重新打散"旧栈依赖收敛在一处"
    的约束，是明确评估过的例外。
    """

    def call(self, method: str, *args: object, **kwargs: object) -> object:
        from .sources.live_operations import NewStackLiveOperations  # noqa: PLC0415

        return NewStackLiveOperations().call(method, *args, **kwargs)

ALL_MIXINS: tuple[type[DomainMixin], ...] = (
    MarketDataMixin,
    ValuationDataMixin,
    FinancialDataMixin,
    AuxiliaryDataMixin,
    IndexIndustryDataMixin,
    TradingEventDataMixin,
    MacroDataMixin,
    ConceptDataMixin,
    NewsEventDataMixin,
    CorporateEventDataMixin,
    UnimplementedDataMixin,
)


def build_production_view(
    base_dir: str | Path | None = None,
    live_source: LiveSource | None = None,
) -> View:
    """装配一个只读 View，带上全部 domain mixin 覆盖 + 全部 OperationDef
    （没有本地表意义、原样转发的方法，见 `mixin.py::_operation_live_reader`）。
    每次调用都新建一个 View/StoreManager，跟旧 `StorageDataSource()`/
    `AutoDataSource()` 的调用习惯一致。`base_dir` 默认指向真实生产
    `data_cache/market_data`（与旧 `StorageDataSource()` 默认 base_dir
    相同），显式传参用于兼容极少数调用方自定义目录的用法（如
    `factor_batch/data.py::init_data_source`）。`live_source` 默认是
    `_NewStackLiveSource()`（转发给 `NewStackLiveOperations`，见该类
    docstring）；测试或未来替换实现时可以显式传别的。
    """
    from ..schemas import (  # noqa: PLC0415
        _load_all_operation_defs,
        _load_all_table_defs,
    )

    return build_view(
        _load_all_table_defs(),
        base_dir=base_dir or MARKET_DATA_DIR,
        mixins=ALL_MIXINS,
        operation_defs=_load_all_operation_defs(),
        live_source=live_source or _NewStackLiveSource(),
    )
