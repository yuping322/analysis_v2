"""AKShareSinaSource：实现 data_download.DownloadSource 协议。

AKShare 本身是"腾讯/新浪/东方财富"等多个上游的聚合库，不是一个数据源。
旧 `akshare_adapter.py::get_stock_daily` 内部在三者之间静默 fallback、
精度不同（见该文件 `_daily_by_tencent`/`_daily_by_sina`/`_daily_by_em` 三个
方法的注释）。新栈按设计文档 §4、§7.1 的要求拆源：一个真实上游一个 Source，
切源是引擎的调度决策，不是 Source 内部行为。

本文件只实现新浪（sina）上游，`name = "akshare_sina"`。

环境约束（2026-08-04 真实验证）：这个沙箱的出口代理不放行东方财富的
`push2his.eastmoney.com`（`ProxyError`，连接被重置）；腾讯 `proxy.finance.qq.com`
和新浪的新浪财经接口都可正常访问。按 `/root/.ccr/README.md` 的指引，被拦截
的目的地不重试、不绕过——东财上游（`akshare_eastmoney.py`）留到网络策略
允许时再做。腾讯上游因为 `amount` 字段实际是用 volume×close 估算的（不是
真实成交额，见旧 adapter 注释），精度不如新浪，暂不实现——新浪一家的真实
数据已经过与 Tushare 独立验证完全一致（symbol/volume/amount 逐字段比对，见
docs/plans/data_v2_migration_plan_20260803.md P3 执行记录）。

新浪端点（`ak.stock_zh_a_daily`）不返回 pre_close/change/change_pct/
amplitude，也不需要任何单位换算（volume 已是股、amount 已是元、turnover
已是 0-1 的比率，均用真实数据反推验证）——缺的四列由
`schemas/contracts/market_data.py::stock_daily` 的
`transform=compute_missing_derived_fields` 统一补算，不在 Source 里做
（Source 不做派生列计算，见 §4）。

market 域以外的表（P4，2026-08-05）：`AKShareSinaSource.fetch()` 按表名
分发到 `_akshare_<domain>.py` 里的 `FETCHERS` 字典，每张表对应的真实上游
（新浪/同花顺/集思录/...）由该表自己的 `_source` 列记录，不是靠类名区分——
`name = "akshare_sina"` 这个类级属性目前没有被引擎读取（切源归引擎的调度
逻辑还没做，见 P3 执行记录），保留是因为多个域文件的注释里已经用
`AKShareSinaSource.fetch()` 指代这个统一分发入口，不重新命名类。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from analysis_v2.data._error import collect_per_symbol

from ...core.date_utils import tushare_date
from . import (
    _accepts_manager,
    _akshare_auxiliary,
    _akshare_concept,
    _akshare_corporate_event,
    _akshare_financial,
    _akshare_fund,
    _akshare_index_industry,
    _akshare_macro,
    _akshare_money_flow,
    _akshare_news_event,
    _akshare_shareholder,
    _akshare_trading_event,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd

_STOCK_DAILY_COLUMNS = [
    "symbol",
    "date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "turnover_rate",
    "adjust",
    "_source",
]

_DOMAIN_FETCHERS: dict[str, Any] = {}
for _module in (
    _akshare_auxiliary,
    _akshare_concept,
    _akshare_corporate_event,
    _akshare_financial,
    _akshare_fund,
    _akshare_index_industry,
    _akshare_macro,
    _akshare_money_flow,
    _akshare_news_event,
    _akshare_shareholder,
    _akshare_trading_event,
):
    _DOMAIN_FETCHERS.update(_module.FETCHERS)

_STOCK_DAILY_SPECIAL_TABLES = frozenset({"stock_daily"})


def supported_tables() -> frozenset[str]:
    """`AKShareSinaSource.fetch()` 能处理的表名集合（静态查询，不发起
    任何网络请求）——`_DOMAIN_FETCHERS` 字典驱动的表 + `fetch()` 里单独
    特判的 `stock_daily`。供 CLI/编排层判断"这张表该不该走这个 Source"，
    不用真的调一次 `fetch()` 抛 `ValueError` 来试探。
    """
    return frozenset(_DOMAIN_FETCHERS) | _STOCK_DAILY_SPECIAL_TABLES


def _split_symbol(symbol: str) -> tuple[str, str]:
    """ "000001.SZ" -> ("sz", "000001")；"600000.SH" -> ("sh", "600000")。"""
    code, _, exchange = symbol.partition(".")
    return exchange.lower(), code


class AKShareSinaSource:
    """`data_download.DownloadSource` 协议的 AKShare-新浪实现。"""

    name = "akshare_sina"

    def fetch(
        self,
        table: str,
        start: str | None,
        end: str | None,
        symbols: Sequence[str] | None,
        adjust: str | None = None,
        manager: Any = None,
    ) -> pd.DataFrame:
        if table == "stock_daily":
            return self._fetch_stock_daily(start, end, symbols, adjust)
        fetcher = _DOMAIN_FETCHERS.get(table)
        if fetcher is not None:
            # 少数 fetcher 需要读已落盘的上游表才知道该请求什么，按签名决定
            # 传不传 manager（见 sources/__init__.py::_accepts_manager）。
            if _accepts_manager(fetcher):
                return fetcher(self, start, end, symbols, adjust, manager=manager)
            return fetcher(self, start, end, symbols, adjust)
        raise ValueError(f"AKShareSinaSource 不支持表 {table!r}")

    def _fetch_stock_daily(
        self,
        start: str | None,
        end: str | None,
        symbols: Sequence[str] | None,
        adjust: str | None,
    ) -> pd.DataFrame:
        import akshare as ak
        import pandas as pd

        adj_map: dict[str | None, str] = {
            "qfq": "qfq",
            "hfq": "hfq",
            None: "",
            "none": "",
        }
        ak_adjust = adj_map.get(adjust, "")
        ts_start = tushare_date(start) if start else "19900101"
        ts_end = tushare_date(end) if end else "20500101"

        def _fetch_one(symbol: str) -> Any | None:
            exchange, code = _split_symbol(symbol)
            raw = ak.stock_zh_a_daily(
                symbol=f"{exchange}{code}",
                start_date=ts_start,
                end_date=ts_end,
                adjust=ak_adjust,
            )
            if raw is None or raw.empty:
                return None
            raw = raw.copy()
            raw["symbol"] = symbol
            return raw

        frames: list[Any] = collect_per_symbol(symbols, _fetch_one, table="stock_daily")
        if not frames:
            return pd.DataFrame(columns=_STOCK_DAILY_COLUMNS)

        df = pd.concat(frames, ignore_index=True)
        df = df.rename(columns={"turnover": "turnover_rate"})
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        df["adjust"] = adjust or "none"
        df["_source"] = "akshare_sina"
        return df[_STOCK_DAILY_COLUMNS]
