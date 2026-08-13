"""`OperationDef`（没有本地表意义的方法）的新栈实现——实现
`data_v2.mixin.LiveSource` 协议，直接调用 AKShare/Tushare 原始 SDK，跟
`akshare.py::AKShareSinaSource`/`tushare.py::TushareSource` 一样不桥接
旧栈 adapter 类。

实现真正简单、机械可搬的几个（单次或两次 SDK 调用 + 改列名，没有多层
fallback/依赖其它旧栈子系统）：`get_market_anomalies`/
`get_new_high_low_stat`/`get_realtime_hot`（AKShare）、`get_block_trade`
（Tushare）、`get_interactive_qa`（AKShare，两个接口 concat）、
`get_esg_rating`（AKShare，5 个新浪 ESG 源按 source 参数分发）、
`get_stock_list`（Tushare，`pro.stock_basic(list_status="L")`）。symbol
归一化用 `core.field_mapping.normalize_symbol`（Layer 0，零 legacy 依赖），
不是旧栈 `AKShareDataSource._normalize_symbol`——两者对 6 位数字代码/
带交易所后缀代码的处理逻辑等价，行为不变。

`get_esg_rating` 是 P6 硬骨头之一（`factors/esg.py`）的真正替代方案，也是
一处顺带修复的 bug：`data/domains/unimplemented.py` 此前把它错误分类
成"旧栈从没实现过"而给了个恒空壳（`UnimplementedDataMixin.get_esg_rating
= _empty`），因为 mixin 查找先于 `OperationDef` 分发，这个壳子会抢先命中、
让 `View().get_esg_rating(...)` 永远返回空——但 `AutoDataSource().
get_esg_rating()` 其实是 `akshare_adapter.py::AKShareDataSource.
get_esg_rating` 的真实网络实现。已在 `unimplemented.py` 移除该壳子，
现在走这里的新栈实现（不支持时仍可回退 `_LegacyRouterLiveSource` →
`AutoDataSource`，但新栈已覆盖全部 5 个源，不会触发回退）。

**P6-B1 深化（2026-08-07）补齐最后 3 个：** `get_policy_news`（Tushare
`pro.npr()`，见 `TushareSource.fetch_policy_news`——旧栈 akshare 侧的
`stock_news_main_cx` 按 tag 过滤只是 tushare 不可用时的兜底，tushare 才是
主源，只搬主源不搬兜底）、`get_realtime_news`（直接构造
`analysis_v2.data.news.news_sentiment_pipeline.NewsSentimentPipeline`
调 `fetch_and_link()`）、`resolve_symbol_themes`（直接构造
`analysis_v2.data.theme_provider.ThemeLocalProvider` 调
`resolve_symbol_themes(symbol)`——这个方法在旧栈里根本不是网络操作，
`ThemeLocalProvider` 纯读本地 parquet/JSON 文件，被声明成 `OperationDef`
是历史遗留；而且旧栈里从来没有任何 adapter 真正覆盖过
`AbstractDataSource.resolve_symbol_themes`——`ThemeMixin` 的默认实现只是
warn+返回 `[]`，`ThemeLocalProvider` 从未接进 `AutoDataSource` 路由，
`_LegacyRouterLiveSource` 走旧路径时这个方法其实一直返回空列表；这里改成
直接调 `ThemeLocalProvider` 是真正修复，不只是路径迁移）。

`NewsSentimentPipeline`/`ThemeLocalProvider` 所在的 `data/news/`、
`data/theme_provider.py` 已经在 P6-A2/A4 核实过对
`storage.py`/`router.py`/`_registry.py` 的 `AutoRegistry` 派生逻辑/
`data_download/fetcher.py`（四个真正要删除的目标）**零依赖**——
`NewsSentimentPipeline` 只依赖同包内 `entity_linking`/`sentiment_scorer`
和 `data/newsnow_adapter.py`（2026-08-13 起该文件对旧栈零依赖：对
`abstract_data_source.py::NewsMixin` 的继承随该文件删除而去掉，模块级
`SOURCE_SPEC = SourceSpec(...)` 声明也随 `_registry.py` 删除——那个声明
的唯一读者 `AutoRegistry.register_source()` 早在 P6-B1 就没了，此后只写
不读）；`ThemeLocalProvider` 只依赖
`core/config.py`，零 legacy 依赖。所以这里直接 import 它们，不经过
`router.py::AutoDataSource`，不会重新引入对四个目标文件的依赖——已加进
`tests/test_architecture.py::ALLOWED_LEGACY_DATA_REFERENCE_FILES`（跟
`production.py` 一样，允许在 `data` 包内桥接这两个确认零依赖的旧栈
子系统，不是放开口子）。

至此 10 个真正会走到 `LiveSource.call()` 的 `OperationDef` 方法
（`get_market_anomalies`/`get_new_high_low_stat`/`get_realtime_hot`/
`get_block_trade`/`get_interactive_qa`/`get_esg_rating`/`get_stock_list`/
`get_policy_news`/`get_realtime_news`/`resolve_symbol_themes`）全部有
新栈实现，`production.py::_LegacyRouterLiveSource` 不再需要
`from ..data.router import AutoDataSource` 这条 fallback——见该文件改动。
"""

from __future__ import annotations

from typing import Any

_SUPPORTED_METHODS = frozenset(
    {
        "get_market_anomalies",
        "get_new_high_low_stat",
        "get_realtime_hot",
        "get_block_trade",
        "get_interactive_qa",
        "get_esg_rating",
        "get_stock_list",
        "get_policy_news",
        "get_realtime_news",
        "resolve_symbol_themes",
    }
)

_ESG_SOURCE_FUNC = {
    "sina": "stock_esg_rate_sina",
    "msci": "stock_esg_msci_sina",
    "rft": "stock_esg_rft_sina",
    "zd": "stock_esg_zd_sina",
    "hz": "stock_esg_hz_sina",
}

# 列名归一化：跟旧栈 akshare_adapter.py::AKShareDataSource._ESG_COL_MAP 完全
# 一致——未在受限网络环境下逐一核对5个ESG源的真实返回列，只重命名存在的列，
# 未命中时保留原始列名，不会因归一化而丢数据。
_ESG_COL_MAP = {
    "股票代码": "symbol",
    "证券代码": "symbol",
    "代码": "symbol",
    "股票简称": "name",
    "证券简称": "name",
    "名称": "name",
    "简称": "name",
    "ESG评级": "esg_rating",
    "评级": "esg_rating",
    "总评级": "esg_rating",
    "ESG得分": "esg_score",
    "ESG综合得分": "esg_score",
    "综合得分": "esg_score",
    "总分": "esg_score",
    "得分": "esg_score",
    "环境": "env_score",
    "环境得分": "env_score",
    "E": "env_score",
    "社会": "social_score",
    "社会得分": "social_score",
    "S": "social_score",
    "治理": "gov_score",
    "治理得分": "gov_score",
    "G": "gov_score",
}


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

    def _get_interactive_qa(self, symbol: str, limit: int = 100) -> Any:
        import akshare as ak  # noqa: PLC0415
        import pandas as pd  # noqa: PLC0415

        from analysis_v2.core.field_mapping import normalize_symbol  # noqa: PLC0415

        # akshare 互动易接口要求 6 位纯数字代码，去掉 normalize_symbol 返回的
        # 交易所后缀（跟旧栈 AKShareDataSource._normalize_symbol 行为等价）。
        sym = normalize_symbol(symbol).split(".")[0]
        frames = []
        try:
            df_irm = ak.stock_irm_cninfo(symbol=sym)
            if df_irm is not None and not df_irm.empty:
                df_irm = df_irm.rename(
                    columns={
                        "问题": "question",
                        "回答内容": "answer",
                        "提问时间": "q_date",
                        "股票代码": "symbol",
                    }
                )
                df_irm["source"] = "irm"
                frames.append(df_irm)
        except Exception:  # noqa: S110
            pass
        try:
            df_sse = ak.stock_sns_sseinfo(symbol=sym)
            if df_sse is not None and not df_sse.empty:
                df_sse = df_sse.rename(
                    columns={
                        "问题": "question",
                        "回答": "answer",
                        "问题时间": "q_date",
                        "股票代码": "symbol",
                    }
                )
                df_sse["source"] = "sse"
                frames.append(df_sse)
        except Exception:  # noqa: S110
            pass
        if not frames:
            return pd.DataFrame()
        result = pd.concat(frames, ignore_index=True)
        result["q_date"] = pd.to_datetime(result["q_date"], errors="coerce").dt.normalize()
        result = result.dropna(subset=["question"])
        return result.head(limit)

    def _get_esg_rating(self, source: str = "sina", date: str | None = None) -> Any:
        import akshare as ak  # noqa: PLC0415
        import pandas as pd  # noqa: PLC0415

        from analysis_v2.core.field_mapping import normalize_symbol  # noqa: PLC0415

        func_name = _ESG_SOURCE_FUNC.get(source)
        if func_name is None:
            return pd.DataFrame()
        func = getattr(ak, func_name, None)
        if func is None:
            return pd.DataFrame()
        df = func()
        if df is None or df.empty:
            return pd.DataFrame()
        df = df.rename(columns={k: v for k, v in _ESG_COL_MAP.items() if k in df.columns})
        if "symbol" in df.columns:
            df["symbol"] = df["symbol"].apply(
                lambda s: normalize_symbol(str(s)).split(".")[0] if s else s
            )
        df["source"] = source
        df["fetch_date"] = date or pd.Timestamp.today().strftime("%Y-%m-%d")
        return df

    def _get_stock_list(self) -> Any:
        from .tushare import TushareSource  # noqa: PLC0415

        return TushareSource().fetch_stock_list()

    def _get_policy_news(
        self, start_date: str | None = None, end_date: str | None = None
    ) -> Any:
        from .tushare import TushareSource  # noqa: PLC0415

        return TushareSource().fetch_policy_news(start_date=start_date, end_date=end_date)

    def _get_realtime_news(
        self, sources: list[str] | None = None, limit_per_source: int = 20
    ) -> Any:
        import pandas as pd  # noqa: PLC0415

        from analysis_v2.data.news.news_sentiment_pipeline import (  # noqa: PLC0415
            NewsSentimentPipeline,
        )

        # `sources` 跟旧栈一样未被 NewsSentimentPipeline 使用（固定拉取
        # self.finance_sources 里的金融源列表），保留形参只为跟 OperationDef
        # 签名一致。
        del sources
        try:
            pipeline = NewsSentimentPipeline()
        except ImportError:
            return pd.DataFrame()
        df = pipeline.fetch_and_link(limit_per_source=limit_per_source)
        return df if df is not None else pd.DataFrame()

    def _resolve_symbol_themes(self, symbol: str) -> Any:
        from analysis_v2.data.theme_provider import ThemeLocalProvider  # noqa: PLC0415

        return ThemeLocalProvider().resolve_symbol_themes(symbol)
