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


def build_production_view(base_dir: str | Path | None = None) -> View:
    """装配一个只读 View，带上全部 domain mixin 覆盖 + 全部 OperationDef
    （没有本地表意义、原样转发的方法，见 `mixin.py::_operation_live_reader`）。
    每次调用都新建一个 View/StoreManager，跟旧 `StorageDataSource()`/
    `AutoDataSource()` 的调用习惯一致。`base_dir` 默认指向真实生产
    `data_cache/market_data`（与旧 `StorageDataSource()` 默认 base_dir
    相同），显式传参用于兼容极少数调用方自定义目录的用法（如
    `factor_batch/data.py::init_data_source`）。
    """
    from ..schemas import _load_all_operation_defs, _load_all_table_defs  # noqa: PLC0415

    return build_view(
        _load_all_table_defs(),
        base_dir=base_dir or MARKET_DATA_DIR,
        mixins=ALL_MIXINS,
        operation_defs=_load_all_operation_defs(),
    )
