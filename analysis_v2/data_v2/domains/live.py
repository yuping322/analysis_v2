"""真正意义上"从来就不是本地表"的方法——不是"缓存缺数据兜底联网"（那条已被
用户否决），是这几个方法本身描述的就是实时内容（互动问答、快讯、热度排名、
政策新闻），没有任何 `TableDef` 能表达，旧栈里它们的唯一真实实现也是直接
发起网络请求，不缓存。

`View` 整体仍然是"构造零网络"——这里每个方法体内部才 lazy import + 构造
路由/实时数据源，`build_production_view()` 本身不联网、不因为装了这个
mixin 就变慢或需要凭证。

证据链（为什么这 7 个不是"没做完"而是"结构上就该转发"）：
- `get_news_data`：连旧栈里公认"只读本地、无网络兜底"的
  `StorageDataSource` 自己的手写方法体都是直接 `NewsNowDataSource().
  get_news_data(...)`——旧栈自己都没打算让它变成本地读。
- `get_interactive_qa`/`get_policy_news`/`get_realtime_hot`/
  `get_realtime_news`：`StorageDataSource` 从未覆盖过，落到
  `AbstractDataSource` 基类直接 `raise NotImplementedError`；真正能用的
  实现只在 `AutoDataSource`（路由到 akshare/tushare 对应 adapter）。
- `get_market_anomalies`/`get_new_high_low_stat`：旧栈设计上想走
  "snapshot 文件优先、AKShare 兜底"，但 snapshot 文件从未被任何管道写过
  （非"读缓存缺数据"，是"缓存这条路径压根没人生产"），实际生效的只有
  AKShare 这一条。

真实调用点（`factors/{llm_factors,news_factors,news_sentiment_factor}.py`、
`signals/{market_breadth,news_signals,llm_signals,events}.py`）都通过
`self.data_source.get_<name>(...)` 这个通用属性拿数据源——`self.data_source`
默认走 `DataSourceContext.get_data_source()`，P5 切换后这个全局默认值指向
`View`。如果 `View` 不接这 7 个方法，这些因子/信号在没有显式注入
`AutoDataSource` 时会从"能跑（可能报 NotImplementedError 或拿到实时数据，
取决于当时的默认源）"变成"必定 AttributeError"，是真实回归，不是可以
不管的边缘情况。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..mixin import DomainMixin

if TYPE_CHECKING:
    import pandas as pd


def _auto_data_source() -> Any:
    from ...data.router import AutoDataSource  # noqa: PLC0415

    return AutoDataSource()


class LiveDataMixin(DomainMixin):
    """7 个没有本地表、旧栈里就是直接联网的方法，逐个转发。"""

    def get_news_data(
        self: Any, source_id: str = "wallstreetcn-quick", limit: int = 50
    ) -> pd.DataFrame:
        import pandas as pd  # noqa: PLC0415

        try:
            from ...data.newsnow_adapter import NewsNowDataSource  # noqa: PLC0415

            df = NewsNowDataSource().get_news_data(source_id, limit=limit)
            return df if df is not None else pd.DataFrame()
        except Exception:
            return pd.DataFrame()

    def get_interactive_qa(
        self: Any, symbol: str, limit: int = 100
    ) -> pd.DataFrame:
        return _auto_data_source().get_interactive_qa(symbol, limit=limit)

    def get_policy_news(
        self: Any, start_date: str | None = None, end_date: str | None = None
    ) -> pd.DataFrame:
        return _auto_data_source().get_policy_news(
            start_date=start_date, end_date=end_date
        )

    def get_realtime_hot(self: Any) -> pd.DataFrame:
        return _auto_data_source().get_realtime_hot()

    def get_realtime_news(
        self: Any, sources: list[str] | None = None, limit_per_source: int = 20
    ) -> pd.DataFrame:
        return _auto_data_source().get_realtime_news(
            sources=sources, limit_per_source=limit_per_source
        )

    def get_market_anomalies(self: Any) -> pd.DataFrame:
        return _auto_data_source().get_market_anomalies()

    def get_new_high_low_stat(self: Any) -> pd.DataFrame:
        return _auto_data_source().get_new_high_low_stat()
