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


class _LegacyRouterLiveSource:
    """P5→P6 过渡期的已知技术债，只应该活在这一个文件里：`OperationDef`
    方法（实时新闻/热度榜等，没有本地表意义）大部分的真实实现散落在
    旧栈 `data/{akshare,tushare}_adapter.py` 里、由 `AutoDataSource` 路由
    ——`data_v2/sources/` 还没有把这批实现全部重写一遍（工作量大，属于
    P4 遗留域迁移的一部分，不是 P5 本次范围）。

    9 个真正会走到这里的 `OperationDef` 方法里，7 个
    （`get_market_anomalies`/`get_new_high_low_stat`/`get_realtime_hot`/
    `get_block_trade`/`get_interactive_qa`/`get_esg_rating`/
    `get_stock_list`）已经有新栈实现（见
    `data_v2/sources/live_operations.py::NewStackLiveOperations`，直接调
    AKShare/Tushare 原始 SDK，不桥接旧栈 adapter 类）——这里先试新栈，
    支持就不碰 `AutoDataSource`；`get_esg_rating`/`get_stock_list` 是 P6
    期间新增的两个，同时修复了 `data_v2/domains/unimplemented.py` 里的
    两处错误分类（这两个方法此前被恒空壳/`NotImplementedError` 抢先命中，
    永远拿不到真实数据，见该文件 docstring 的更新说明）。不支持的方法
    （`get_policy_news`/`get_realtime_news`，旧栈里分别是多层 fallback/
    依赖 `NewsSentimentPipeline` 整套子系统，`resolve_symbol_themes` 本质
    不是网络操作、是历史遗留的错误分类）继续走旧栈桥接。

    这个类是 `mixin.py::LiveSource` 协议唯一的生产实现，把"data_v2 依赖
    旧栈路由"这件事收敛到一处、显式注入（`build_production_view` 里），
    不是散在 `View`/`mixin.py` 核心分发逻辑里的隐式 lazy import——将来
    再把剩下几个操作迁进 `data_v2/sources/` 后，只需要在
    `NewStackLiveOperations` 里加方法，不需要碰这个类、`View`、
    `mixin.py`。真要删掉 `router.py`/`AutoDataSource` 本身，阻塞面见
    `docs/plans/data_v2_migration_plan_20260803.md` P6 前置条件小节里的
    精确统计（不是这一个类能决定的）：直接构造
    `AutoDataSource()`/`StorageDataSource()` 的地方全仓库 80+ 处 / 58 文件，
    P5 期间"非旧栈生产代码、且必须先解决"的 4 处硬骨头，P6 期间已解决 3 处
    （`factors/esg.py`、`factors/smallcap_value.py`、`cli_commands/data.py::
    _cmd_refresh_symbols` 均已切到 `View`，见各自文件的 P6 执行说明）；
    剩 `data_download/compute_index_valuation.py::validate` 一处仍故意
    保留（本质是"拿本地结果跟独立重新拉取的参考值交叉验证"，切成只读
    `View` 会让对拍失去意义，见该文件说明）。真正大的是 import 面——引用
    `data.storage`/`data.router`/`data._registry`/`AutoRegistry` 的有
    217 处 / 121 文件，以 `scripts/` 和 `tests/` 为主。
    """

    def call(self, method: str, *args: object, **kwargs: object) -> object:
        from .sources.live_operations import NewStackLiveOperations  # noqa: PLC0415

        new_stack = NewStackLiveOperations()
        if new_stack.supports(method):
            return new_stack.call(method, *args, **kwargs)

        from ..data.router import AutoDataSource  # noqa: PLC0415

        return getattr(AutoDataSource(), method)(*args, **kwargs)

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
    `_LegacyRouterLiveSource()`（桥接旧栈 `AutoDataSource` 路由，见该类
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
        live_source=live_source or _LegacyRouterLiveSource(),
    )
