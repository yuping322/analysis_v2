"""MockDataSource 的独立基类——从已删除的 abstract_data_source.py 抽出。

只包含 mock_adapter 实际继承而未覆盖的成员（8 个 helper + 若干未实现的
可选接口默认值），逐字从原 `AbstractDataSource` 抽取，行为完全一致。

背景：旧栈 `abstract_data_source.py`（2822 行、17 个 Mixin 的巨类）随
业务 adapter 全部退役而删除。它最后的两个使用者是 `mock_adapter`（测试
夹具）和 `newsnow_adapter`（新闻聚合），都不是行情源。与其为这两个留着
整个巨类，不如各自带上真正用到的那一小部分。

不要给这个类加新方法——它是历史包袱的最小残留，不是新的扩展点。
"""

from __future__ import annotations

from typing import Any, Literal

import pandas as pd

from ..core.date_utils import tushare_date
from ..core.types import (  # noqa: F401 - 子类签名里会用到
    AdjustType,
    FinancialTable,
    IndustryLevel,
    MinuteFreq,
    ReportPeriod,
)
from ._error import log_api_error


class MockSourceBase:
    """`MockDataSource` 唯一的基类。"""

    def _empty_df(self) -> pd.DataFrame:
        return pd.DataFrame()

    def _normalize_date(self, date: str | None) -> str | None:
        """标准化日期格式：YYYY-MM-DD -> YYYYMMDD"""
        if date is None:
            return None
        if hasattr(date, "strftime"):
            return date.strftime("%Y%m%d")
        return tushare_date(date)

    def _normalize_df_columns(
        self, df: pd.DataFrame, col_map: dict[str, str]
    ) -> pd.DataFrame:
        """标准化 DataFrame 列名"""
        if df is None or df.empty:
            return pd.DataFrame()
        return df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

    def _normalize_symbol(self, symbol: str | None) -> str | None:
        """把任意常见 symbol 形态归一为本源 native 形态（6 位纯数字代码）。

        处理的入参形态（依赖 core.field_mapping.normalize_symbol）：
        - 000001 / 000001.SZ / 000001.XSHE / sz000001 / sh.600000 / 600000.XSHG 等
        - canonical 化后剥交易所后缀，返回 6 位纯数字（akshare/eastmoney/efinance 等
          原生接口要求形态）。

        重写此方法的子类（TushareDataSource/BaoStockDataSource/MootdxDataSource）
        直接做 canonical→native，不依赖此默认实现。
        """
        if symbol is None:
            return None
        # 短路：纯数字 6 位直接返回，避免 normalize_symbol 推断交易所的额外开销
        if symbol.isdigit() and len(symbol) == 6:
            return symbol
        # 已带 .XXXX 后缀但不是 canonical 形态（如 000001.XSHE），先 canonical 化
        # canonical 形态 000001.SZ 走 normalize_symbol 后再剥后缀
        from ..core.field_mapping import normalize_symbol

        try:
            canonical = normalize_symbol(symbol)
        except ValueError:
            # 非已知形态（如指数代码 sh000001 / SZ399001），fallback 到原语义
            if "." in symbol:
                return symbol.split(".", maxsplit=1)[0]
            return symbol
        # canonical 形态 000001.SZ -> 000001
        return canonical.split(".", maxsplit=1)[0]

    def _require_available(self):
        """检查数据源是否可用，不可用则抛出异常

        `is_available` / `get_financial`（见 `get_financial_batch`）由子类
        `MockDataSource` 提供。原 `AbstractDataSource` 是从 Mixin 继承到这些
        签名的，Mixin 体系退役后本基类不再声明它们——保持"只放子类没覆写的
        成员"这一原则，不为了让 mypy 闭嘴而把子类已实现的方法再抄一份 stub。
        """
        if not self.is_available():  # type: ignore[attr-defined]
            msg = f"{type(self).__name__} 数据源未初始化。"
            from analysis_v2.core.exceptions import DataSourceUnavailableError

            raise DataSourceUnavailableError(msg)

    def _safe_call(
        self,
        action: str,
        fn,
        *args,
        default_ret=None,
        level: Literal["error", "warning"] = "error",
        **kwargs,
    ):
        """执行 API 调用并用统一方式处理错误。

        注意:
        - API 的 'default' 关键字参数会被 _safe_call 的 default_ret 截获，
          应通过位置参数传递。
        - 后处理逻辑（_set_datetime_index 等）不在此方法内包装，
          调用方需自行处理那些错误（属于代码 bug 而非 API 错误）。
        """
        try:
            result = fn(*args, **kwargs)
            if result is None:
                return default_ret if default_ret is not None else pd.DataFrame()
            if isinstance(result, pd.DataFrame) and result.empty:
                return result
            return result
        except Exception as e:
            log_api_error(action, e, level=level)
            return default_ret if default_ret is not None else pd.DataFrame()

    def _set_datetime_index(
        self, df: pd.DataFrame, date_col: str = "date"
    ) -> pd.DataFrame:
        """将指定日期列设为 DatetimeIndex（含 UTC 时区安全处理）"""
        if df is None or df.empty:
            return pd.DataFrame()
        df = df.copy()
        if date_col in df.columns:
            df[date_col] = pd.to_datetime(df[date_col], utc=True).dt.tz_localize(None)
            df = df.set_index(date_col)
        df.index = pd.DatetimeIndex(df.index)
        return df.sort_index()

    def _to_numeric_cols(self, df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
        """将指定列转换为数值类型"""
        for col in cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        return df

    # `DataSeriesMeta` 原是 `abstract_data_source.py` 内部定义的 frozen
    # dataclass，随该文件一起删除。全仓库零消费者，且下面两个方法都是
    # `raise NotImplementedError` 的空壳（MockDataSource 没有覆写），把它
    # 单独搬过来只是换个地方放死代码。标注退化成 `Any`，如实反映"这两个
    # 方法没有实现，也没有可校验的返回契约"。
    def describe_series(self, series_id: str) -> Any:
        """查询单条数据序列的元信息

        Args:
            series_id: 序列ID，格式如 "stock_daily:000001.XSHE:qfq"

        Returns:
            DataSeriesMeta
        """
        raise NotImplementedError

    def get_adj_factor(
        self,
        symbol: str,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """获取复权因子（可选实现）

        Args:
            symbol: 股票代码
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            DataFrame，index 为 DatetimeIndex，列包括:
                - adj_factor: 复权因子
        """
        raise NotImplementedError

    def get_analyst_report(
        self,
        symbol: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        limit: int = 100,
    ) -> pd.DataFrame:
        """获取券商研究报告

        Args:
            symbol: 股票代码 (None 表示全市场)
            start_date: 开始日期
            end_date: 结束日期
            limit: 返回条数上限

        Returns:
            DataFrame 列: symbol, pub_date, title, author, broker, rating, target_price, url
        """
        raise NotImplementedError

    def get_audit_opinion(
        self,
        symbol: str,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """获取财务审计意见（可选实现）

        Args:
            symbol: 股票代码
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            DataFrame 列: report_date, auditor, opinion_type
        """
        raise NotImplementedError

    def get_balance_detailed(
        self, symbol: str, period: ReportPeriod = "quarterly"
    ) -> pd.DataFrame:
        """获取详细资产负债表（可选实现）"""
        raise NotImplementedError

    def get_block_trade(self, date: str) -> pd.DataFrame:
        """大宗交易明细（按日期，每条交易一行）。

        默认未实现；已有 adapter 可 override。AutoDataSource 通过 __getattr__ 委托。
        """
        raise NotImplementedError

    def get_cashflow_detailed(
        self, symbol: str, period: ReportPeriod = "quarterly"
    ) -> pd.DataFrame:
        """获取详细现金流量表（可选实现）"""
        raise NotImplementedError

    def get_commodity_futures_daily(
        self,
        symbol: str,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """获取国内商品期货日线数据（可选实现）"""
        raise NotImplementedError

    def get_concept_sentiment(
        self,
        concept: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """获取概念级新闻情感聚合数据

        Args:
            concept: 概念代码 (None 表示全概念)
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            DataFrame 列: concept, date, mention_count, heat_ratio,
                related_stocks, stock_count, sentiment_mean
        """
        raise NotImplementedError

    def get_daily_basic(
        self,
        symbol: str,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """获取每日基础指标（可选实现）"""
        raise NotImplementedError

    def get_disclosure_date(
        self,
        symbol: str,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """获取财报预约披露日期（可选实现）

        Args:
            symbol: 股票代码
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            DataFrame 列: report_date, disclosure_date, actual_date, report_type
        """
        raise NotImplementedError

    def get_dividend_detail(
        self, symbol: str, start_date: str | None = None, end_date: str | None = None
    ) -> pd.DataFrame:
        """获取分红送转明细（可选实现）"""
        raise NotImplementedError

    def get_eco_calendar(
        self, date: str | None = None, country: str | None = None
    ) -> pd.DataFrame:
        """获取全球经济日历

        Args:
            date: 日期 (None 表示全部)
            country: 国家 (None 表示全部)

        Returns:
            DataFrame 列: date, country, event, value, pre_value, fore_value, importance
        """
        raise NotImplementedError

    def get_fina_indicator(
        self, symbol: str, start_date: str | None = None, end_date: str | None = None
    ) -> pd.DataFrame:
        """获取财务指标补充数据（可选实现）"""
        raise NotImplementedError

    def get_financial_batch(
        self,
        symbols: list[str],
        table: FinancialTable,
        period: ReportPeriod = "quarterly",
    ) -> dict[str, pd.DataFrame]:
        """批量获取多只股票的财务报表数据（默认实现：逐 symbol 调用 get_financial）。

        Args:
            symbols: 股票代码列表
            table: 报表类型
            period: 报告周期

        Returns:
            dict[str, pd.DataFrame]，key 为股票代码，value 为对应 DataFrame。
        """
        result = {}
        for sym in symbols:
            df = self.get_financial(sym, table=table, period=period)  # type: ignore[attr-defined]
            if not df.empty:
                result[sym] = df
        return result

    def get_fund_share(
        self, symbol: str, start_date: str | None = None, end_date: str | None = None
    ) -> pd.DataFrame:
        """ETF/基金份额变化（申赎流的数据源）。

        Returns:
            DataFrame，列含 date / fd_share（份额）/ fund_type / _source。
            无数据时返回空 DataFrame。

        Note:
            该方法此前只在 tushare_adapter 与 router 三张表里存在、抽象层没有
            声明（见 docs/plans/data_layer_workplan_20260729.md 附录 B.4）。
            尚无对应 CacheTable —— 注册 schema + 接入 sync 是 Phase 3.1。
        """
        raise NotImplementedError

    def get_income_detailed(
        self, symbol: str, period: ReportPeriod = "quarterly"
    ) -> pd.DataFrame:
        """获取详细利润表（可选实现）"""
        raise NotImplementedError

    def get_index_daily_basic(
        self,
        index_symbol: str,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """获取指数每日基础指标（可选实现）"""
        raise NotImplementedError

    def get_index_implied_vol(
        self,
        index: str = "300etf",
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """获取期权隐含波动率指数（QVIX系列，可选实现，默认返回空表）"""
        return pd.DataFrame()

    def get_index_minute(
        self,
        symbol: str,
        freq: MinuteFreq = "5min",
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """获取指数分时行情数据（可选实现）

        Args:
            symbol: 指数代码，如 "000001"
            freq: 分钟频率，"1min"|"5min"|"15min"|"30min"|"60min"
            start_date: 开始时间，格式 "YYYY-MM-DD HH:MM:SS"
            end_date: 结束时间，格式 "YYYY-MM-DD HH:MM:SS"

        Returns:
            DataFrame，index 为时间戳，列包括:
                - open: 开盘价
                - high: 最高价
                - low: 最低价
                - close: 收盘价
                - volume: 成交量
                - amount: 成交额
                - avg_price: 均价
        """
        raise NotImplementedError

    def get_index_monthly(
        self,
        symbol: str,
        start_date: str | None = None,
        end_date: str | None = None,
        count: int | None = None,
    ) -> pd.DataFrame:
        """获取指数月线行情数据（可选实现）"""
        raise NotImplementedError

    def get_index_spot(
        self,
        symbol: str | None = None,
    ) -> pd.DataFrame:
        """获取指数实时行情数据（可选实现）

        Args:
            symbol: 指数类别，如 "上证系列指数"。为 None 时返回所有指数

        Returns:
            DataFrame，index 为代码，列包括:
                - name: 名称
                - close: 最新价
                - change: 涨跌额
                - change_pct: 涨跌幅
                - open: 今开
                - high: 最高
                - low: 最低
                - prev_close: 昨收
                - volume: 成交量
                - amount: 成交额
        """
        raise NotImplementedError

    def get_index_weekly(
        self,
        symbol: str,
        start_date: str | None = None,
        end_date: str | None = None,
        count: int | None = None,
    ) -> pd.DataFrame:
        """获取指数周线行情数据（可选实现）"""
        raise NotImplementedError

    def get_index_weight(
        self,
        index_symbol: str,
        date: str,
    ) -> pd.DataFrame:
        """获取指数成分权重（可选实现）

        Args:
            index_symbol: 指数代码，如 "000300.XSHG"
            date: 查询日期，格式 "YYYY-MM-DD"

        Returns:
            DataFrame 列: symbol, weight
        """
        raise NotImplementedError

    def get_industry_news_sentiment(
        self,
        industry: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """获取行业级新闻情感聚合数据

        Args:
            industry: 申万一级行业名称 (None 表示全行业)
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            DataFrame 列: industry, date, stock_count, coverage_ratio,
                sentiment_mean, sentiment_std, news_volume_total,
                positive_ratio, sentiment_zscore_mean, top_stocks, bottom_stocks
        """
        raise NotImplementedError

    def get_insider_trade(
        self,
        symbol: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """获取内部交易数据（董监高增减持）

        Args:
            symbol: 股票代码
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            DataFrame 列: symbol, trade_date, trader_name, relation, change_shares, change_price, hold_shares_after, change_type
        """
        raise NotImplementedError

    def get_interactive_qa(self, symbol: str, limit: int = 100) -> pd.DataFrame:
        """获取互动问答数据

        Args:
            symbol: 股票代码
            limit: 返回条数上限

        Returns:
            DataFrame 列: symbol, q_date, question, answer, source
        """
        raise NotImplementedError

    def get_limit_price(
        self,
        symbol: str,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """获取个股涨跌停价格（可选实现）"""
        raise NotImplementedError

    def get_major_contract(
        self, start_date: str | None = None, end_date: str | None = None
    ) -> pd.DataFrame:
        """获取重大合同数据

        Args:
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            DataFrame 列: symbol, announce_date, contract_type, contract_name, contract_amount, revenue_ratio, counterpart
        """
        raise NotImplementedError

    def get_news_data(self, source_id: str, limit: int = 50) -> pd.DataFrame:
        """获取指定新闻源的最新条目

        Args:
            source_id: 新闻源 ID（zhihu / weibo / wallstreetcn-quick ...）
            limit: 返回条数上限

        Returns:
            DataFrame 列: id, title, url, mobile_url, pub_date, extra
        """
        return pd.DataFrame(
            columns=["id", "title", "url", "mobile_url", "pub_date", "extra"]
        )

    def get_news_flash(
        self,
        start_date: str | None = None,
        end_date: str | None = None,
        sources: list[str] | None = None,
    ) -> pd.DataFrame:
        """获取全市场新闻快讯

        Args:
            start_date: 开始时间
            end_date: 结束时间
            sources: 新闻来源列表

        Returns:
            DataFrame 列: pub_date, pub_time, title, content, source, source_id
        """
        raise NotImplementedError

    def get_news_sentiment_daily(
        self,
        symbol: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """获取日频新闻情感聚合数据

        Args:
            symbol: 股票代码 (None 表示全市场)
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            DataFrame 列: symbol, date, sentiment_mean, sentiment_std, news_volume, positive_ratio, sentiment_zscore, source_count
        """
        raise NotImplementedError

    def get_news_sources(self) -> pd.DataFrame:
        """获取可用新闻源列表

        Returns:
            DataFrame 列: source_id, name, column, type, interval, home, title, desc
        """
        return pd.DataFrame(
            columns=[
                "source_id",
                "name",
                "category",
                "type",
                "interval",
                "home",
                "title",
                "desc",
            ]
        )

    def get_pledge_detail(
        self, symbol: str, start_date: str | None = None, end_date: str | None = None
    ) -> pd.DataFrame:
        """获取股权质押明细（可选实现）"""
        raise NotImplementedError

    def get_policy_news(
        self, start_date: str | None = None, end_date: str | None = None
    ) -> pd.DataFrame:
        """获取政策法规新闻

        Args:
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            DataFrame 列: pub_date, org, title, ptype, url
        """
        raise NotImplementedError

    def get_realtime_hot(self) -> pd.DataFrame:
        """获取实时热度排名（不缓存）

        Returns:
            DataFrame 列: symbol, name, rank, hot_score, change_pct
        """
        raise NotImplementedError

    def get_realtime_news(
        self, sources: list[str] | None = None, limit_per_source: int = 20
    ) -> pd.DataFrame:
        """获取实时新闻（从 NewsNow 等源，不缓存）

        Args:
            sources: 新闻源 ID 列表 (None 表示全部金融源)
            limit_per_source: 每个源最大条数

        Returns:
            DataFrame 列: id, title, url, pub_date, source_id
        """
        raise NotImplementedError

    def get_revenue_composition(
        self,
        symbol: str,
        report_date: str | None = None,
    ) -> pd.DataFrame:
        """获取主营业务构成（可选实现）

        按产品/行业/地区拆分的收入构成。

        Args:
            symbol: 股票代码
            report_date: 报告期，如 "2024-12-31"

        Returns:
            DataFrame 列: report_date, segment_type, segment_name,
                          revenue, revenue_ratio, cost, profit, profit_ratio
        """
        raise NotImplementedError

    def get_stock_announcement(
        self,
        symbol: str | None = None,
        category: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        limit: int = 500,
    ) -> pd.DataFrame:
        """获取上市公司公告

        Args:
            symbol: 股票代码 (None 表示全市场)
            category: 公告分类 (None 表示全部)
            start_date: 开始日期
            end_date: 结束日期
            limit: 返回条数上限

        Returns:
            DataFrame 列: symbol, announce_date, title, category, url
        """
        raise NotImplementedError

    def get_stock_list(self) -> list[str]:
        """全市场上市股票代码列表（标准化格式，如 000001.SZ）。

        Note:
            与 get_fund_share 同因：此前只在 tushare_adapter 与 router 里存在、
            抽象层没有声明。见 docs/plans/data_layer_workplan_20260729.md 附录 B.4。
        """
        raise NotImplementedError

    def get_stock_monthly(
        self,
        symbol: str | list[str],
        start_date: str | None = None,
        end_date: str | None = None,
        count: int | None = None,
        adjust: AdjustType = "qfq",
    ) -> pd.DataFrame | dict[str, pd.DataFrame]:
        """获取个股月线行情数据（可选实现）"""
        raise NotImplementedError

    def get_stock_news(
        self,
        symbol: str,
        start_date: str | None = None,
        end_date: str | None = None,
        limit: int = 100,
    ) -> pd.DataFrame:
        """获取个股新闻

        Args:
            symbol: 股票代码
            start_date: 开始日期
            end_date: 结束日期
            limit: 返回条数上限

        Returns:
            DataFrame 列: symbol, pub_date, title, content, url, source, source_id
        """
        raise NotImplementedError

    def get_stock_suspend(
        self,
        symbol: str | list[str],
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """获取个股停复牌信息（可选实现）"""
        raise NotImplementedError

    def get_stock_weekly(
        self,
        symbol: str | list[str],
        start_date: str | None = None,
        end_date: str | None = None,
        count: int | None = None,
        adjust: AdjustType = "qfq",
    ) -> pd.DataFrame | dict[str, pd.DataFrame]:
        """获取个股周线行情数据（可选实现）

        可由日线聚合得到，也可直接查询周线接口。

        Args:
            symbol: 股票代码，也支持 List[str] 批量查询
            start_date: 开始日期
            end_date: 结束日期
            count: 获取最近 count 周的数据
            adjust: 复权类型

        Returns:
            DataFrame，index 为 DatetimeIndex，列同 get_stock_daily
        """
        raise NotImplementedError

    def get_supported_markets(self) -> list[str]:
        """获取数据源支持的市场列表

        Returns:
            List[str]，如 ["A"] 表示A股市场，可扩展为 ["A", "HK", "US", "futures"]
        """
        return ["A"]

    def get_theme_basket(self, theme_name: str) -> pd.DataFrame:
        """获取主题成分股。子类可选覆盖。"""
        import warnings
        warnings.warn(f"{type(self).__name__} does not implement get_theme_basket")
        return pd.DataFrame()

    def get_theme_list(self) -> pd.DataFrame:
        """获取主题列表。子类可选覆盖。"""
        import warnings
        warnings.warn(f"{type(self).__name__} does not implement get_theme_list")
        return pd.DataFrame()

    def list_series(
        self,
        symbol: str,
        category: str | None = None,
    ) -> list[Any]:
        """列出指定品种可用的数据序列

        Args:
            symbol: 品种代码
            category: 按类别过滤，为 None 时返回全部

        Returns:
            List[DataSeriesMeta]，每条描述一个数据序列的元信息
        """
        raise NotImplementedError

    def resolve_symbol_themes(self, symbol: str) -> list[str]:
        """解析股票所属主题。子类可选覆盖。"""
        import warnings
        warnings.warn(f"{type(self).__name__} does not implement resolve_symbol_themes")
        return []
