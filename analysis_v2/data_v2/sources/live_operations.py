"""`OperationDef`（没有本地表意义的方法）的新栈实现——实现
`data_v2.mixin.LiveSource` 协议，直接调用 AKShare/Tushare 原始 SDK，跟
`akshare.py::AKShareSinaSource`/`tushare.py::TushareSource` 一样不桥接
旧栈 adapter 类。

只实现真正简单、机械可搬的几个（单次 SDK 调用 + 最多一次改列名，没有
多源合并/复杂回退/依赖其它旧栈子系统）：`get_market_anomalies`/
`get_new_high_low_stat`/`get_realtime_hot`（AKShare）、`get_block_trade`
（Tushare）。`get_interactive_qa`/`get_policy_news`/`get_realtime_news`
没有实现——旧栈里这几个分别是"两个 AKShare 接口拼接+改列名"、"多层
fallback"、"依赖 NewsSentimentPipeline 整套子系统"，真要搬是不小的工作量，
如实标记为未做，不强行拼一个不完整的版本。`resolve_symbol_themes` 也没
实现——它在旧栈里根本不是网络操作（`ThemeLocalProvider` 读本地文件），
被声明成 `OperationDef` 是历史遗留，不属于这个文件要解决的问题。

见 docs/plans/data_v2_migration_plan_20260803.md P5 "C：真正删除 router.py
的隐式联网 fallback" 讨论——这个文件让 9 个原本 100% 依赖
`_LegacyRouterLiveSource`/`AutoDataSource` 的方法里，有 4 个不再需要那条
路径；`production.py::_LegacyRouterLiveSource` 仍然是其余 5 个方法唯一的
实现来源，删除 `router.py` 本身不在这个文件的范围内——引用
`data.storage`/`data.router`/`data._registry`/`AutoRegistry` 的地方全仓库
有 217 处 / 121 文件（以 `scripts/`、`tests/` 为主），不是 data_v2 一个包
能决定删不删的。精确统计见
`docs/plans/data_v2_migration_plan_20260803.md` P6 前置条件小节。
"""

from __future__ import annotations

from typing import Any

_SUPPORTED_METHODS = frozenset(
    {"get_market_anomalies", "get_new_high_low_stat", "get_realtime_hot", "get_block_trade"}
)


class NewStackLiveOperations:
    """`LiveSource` 协议的新栈实现，只覆盖 `_SUPPORTED_METHODS`。"""

    def supports(self, method: str) -> bool:
        return method in _SUPPORTED_METHODS

    def call(self, method: str, *args: Any, **kwargs: Any) -> Any:
        if method not in _SUPPORTED_METHODS:
            msg = f"NewStackLiveOperations 不支持 {method!r}"
            raise ValueError(msg)
        fn = getattr(self, f"_{method}")
        return fn(*args, **kwargs)

    def _get_market_anomalies(self) -> Any:
        import akshare as ak  # noqa: PLC0415
        import pandas as pd  # noqa: PLC0415

        df = ak.stock_changes_em()
        return df if df is not None and not df.empty else pd.DataFrame()

    def _get_new_high_low_stat(self) -> Any:
        import akshare as ak  # noqa: PLC0415
        import pandas as pd  # noqa: PLC0415

        df = ak.stock_a_high_low_statistics()
        return df if df is not None and not df.empty else pd.DataFrame()

    def _get_realtime_hot(self) -> Any:
        import akshare as ak  # noqa: PLC0415
        import pandas as pd  # noqa: PLC0415

        # 旧栈用固定 symbol="SZ000665" 取整体热度榜（接口本身要求传一个
        # 锚点股票代码，返回的是全市场排名，不是该股票专属数据），照抄。
        df = ak.stock_hot_rank_detail_realtime_em(symbol="SZ000665")
        if df is None or df.empty:
            return pd.DataFrame()
        col_map = {"时间": "date", "排名": "hot_rank"}
        return df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

    def _get_block_trade(self, date: str) -> Any:
        from .tushare import TushareSource  # noqa: PLC0415

        return TushareSource().fetch_block_trade(date)
