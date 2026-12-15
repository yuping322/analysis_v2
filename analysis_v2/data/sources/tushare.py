"""TushareSource：实现 data_download.DownloadSource 协议。

只做远程调用：调 SDK、字段重命名、单位换算。不读写 data_cache/，不做跨源
fallback，不做增量判断，不做派生列计算（那是 writer.py 的 transform 或
compute_missing_derived_fields 的职责）。

见 docs/design/data_v2_and_data_download_v2_20260803.md §4、§7.1。

实现范围（market 域，2026-08-04 用真实凭证逐张验证过，见
docs/plans/data_v2_migration_plan_20260803.md P2 执行记录）：

- stock_daily：raw OHLCV（`adjust="none"`），走 pro.daily()；`adjust="qfq"/"hfq"`
  走 pro_bar()（server 端复权）。amplitude/turnover_rate 这两列 pro.daily() 不
  返回，本轮不合并 daily_basic() 端点，留空（NA）——已知缺口，不是遗漏。
- adj_factor：复权因子，走 pro.adj_factor()。
- market_spot：走 pro.daily()（与 stock_daily 同一端点，无 symbol 过滤，
  全市场单日快照）。market_cap/circulating_market_cap/pe_ratio/pb_ratio 这
  四列 pro.daily() 不提供，需要另外合并 daily_basic()，本轮留空——已知缺口。
- stock_minute：走 pro.stk_mins()。vol/amount 经真实数据反推验证已经是
  股/元（不是 daily() 那种手/千元），不做单位换算。
- stock_weekly / stock_monthly：走 pro.weekly() / pro.monthly()，
  `adjust="none"`。vol/amount 同 stock_minute，无需换算。qfq/hfq 版本本轮
  未实现（可仿照 stock_daily 用 pro_bar(freq=W/M) 补，留给需要时再做）。

已知不支持：
- call_auction（集合竞价）：真实调用返回"抱歉，您没有接口(stk_auction)访问
  权限"——本 token 权限不含这个端点，不是代码问题。未实现。
- stk_limit_price / stock_suspend：现有任何 adapter（含 tushare）都没有实现
  （见 docs/reference/table_inventory.csv），本轮同样不实现。

market 域以外的表（P4，2026-08-05）：按表名分发到 `_tushare_<domain>.py`
里的 `FETCHERS` 字典（每个域一个文件，见各文件头注释里的验证范围/未验证
标注）。这里只做合并查找，不认识任何具体表名——新增表只改对应
`_tushare_<domain>.py`，本文件的 `_DOMAIN_FETCHERS` 合并逻辑零改动。
`manager`（部分表如 concept_member 需要读已落盘的上游表做跨表依赖）：
2026-08-12 起 `DownloadSource.fetch()` 协议已带上这个参数，由 engine.py
透传进来，按 fetcher 签名决定传不传（见 `sources/__init__.py::
_accepts_manager`）。此前它一直是 None，导致 concept_member 每次同步
静默写 0 行。
"""

from __future__ import annotations

import os
import threading
import time
from typing import TYPE_CHECKING, Any

from analysis_v2.data._error import collect_per_symbol

from ...core.date_utils import tushare_date
from . import (
    _accepts_manager,
    _tushare_auxiliary,
    _tushare_concept,
    _tushare_corporate_event,
    _tushare_financial,
    _tushare_fund,
    _tushare_index_industry,
    _tushare_macro,
    _tushare_money_flow,
    _tushare_news_event,
    _tushare_shareholder,
    _tushare_trading_event,
    _tushare_valuation,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd

_DOMAIN_FETCHERS: dict[str, Any] = {}
for _module in (
    _tushare_auxiliary,
    _tushare_concept,
    _tushare_corporate_event,
    _tushare_financial,
    _tushare_fund,
    _tushare_index_industry,
    _tushare_macro,
    _tushare_money_flow,
    _tushare_news_event,
    _tushare_shareholder,
    _tushare_trading_event,
    _tushare_valuation,
):
    _DOMAIN_FETCHERS.update(_module.FETCHERS)

# TushareSource.fetch() 里单独特判、不经过 _DOMAIN_FETCHERS 分发的表名。
_SPECIAL_CASED_TABLES = frozenset(
    {
        "stock_daily",
        "adj_factor",
        "market_spot",
        "stock_minute",
        "stock_weekly",
        "stock_monthly",
        "call_auction",
        "stk_limit_price",
        "stock_suspend",
    }
)


def supported_tables() -> frozenset[str]:
    """`TushareSource.fetch()` 能处理的表名集合（静态查询，不发起任何
    网络请求）——`_DOMAIN_FETCHERS` 字典驱动的表 + `fetch()` 里单独特判
    的 6 张 market 域表。供 CLI/编排层判断"这张表该不该走这个 Source"，
    不用真的调一次 `fetch()` 抛 `ValueError` 来试探。
    """
    return frozenset(_DOMAIN_FETCHERS) | _SPECIAL_CASED_TABLES


_STOCK_DAILY_COLUMNS = [
    "symbol",
    "date",
    "open",
    "high",
    "low",
    "close",
    "pre_close",
    "change",
    "change_pct",
    "volume",
    "amount",
    "adjust",
    "_source",
]
_ADJ_FACTOR_COLUMNS = ["symbol", "date", "adj_factor", "_source"]
_MARKET_SPOT_COLUMNS = [
    "symbol",
    "date",
    "close",
    "change_pct",
    "volume",
    "amount",
    "_source",
]
_STOCK_MINUTE_COLUMNS = [
    "symbol",
    "date",
    "time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "freq",
    "_source",
]
_STOCK_PERIOD_COLUMNS = [
    "symbol",
    "date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "adjust",
    "_source",
]

# ==================== 请求节流 ====================
#
# Tushare 对单 token 限"每分钟最多访问该接口 N 次"（常见档位 500）。旧栈
# `data_download/fetcher.py`（P6-B1 已删）有一个进程级、跨线程的最小请求
# 间隔控制（`_RATE_INTERVAL = 0.25` + `threading.Lock`），新引擎迁移时丢了
# ——`data_download/production.py` 只剩"失败之后退避重试"，没有任何主动
# 节流，而它默认按 `SyncSpec.workers`（多张表是 4）并发跑，撞限频只是时间
# 问题。这里把主动节流补回来，挂在 `pro` 代理上，所有端点调用统一过闸，
# 不需要每个 fetcher 自己记得调。
#
# 间隔可用 ANALYSIS_TUSHARE_MIN_INTERVAL 调整（秒）；设 0 关闭。
_RATE_INTERVAL = float(os.environ.get("ANALYSIS_TUSHARE_MIN_INTERVAL", "0.25"))
_rate_lock = threading.Lock()
_rate_last = 0.0


def _rate_limit() -> None:
    """跨线程请求频率限制，保证相邻两次 API 调用间隔不小于 _RATE_INTERVAL 秒。"""
    global _rate_last  # noqa: PLW0603 - 模块级节流状态，与旧栈 fetcher.py 同写法
    if _RATE_INTERVAL <= 0:
        return
    with _rate_lock:
        now = time.monotonic()
        wait = _RATE_INTERVAL - (now - _rate_last)
        if wait > 0:
            time.sleep(wait)
            _rate_last = time.monotonic()
        else:
            _rate_last = now


class _ThrottledPro:
    """`pro_api()` 的透明代理：每个端点方法调用前先过一次 `_rate_limit()`。

    fetcher 侧写法完全不变（还是 `pro.daily_basic(...)`），节流对它们透明。
    """

    def __init__(self, pro: Any) -> None:
        object.__setattr__(self, "_pro", pro)

    def __getattr__(self, name: str) -> Any:
        attr = getattr(object.__getattribute__(self, "_pro"), name)
        if not callable(attr):
            return attr

        def _throttled(*args: Any, **kwargs: Any) -> Any:
            _rate_limit()
            return attr(*args, **kwargs)

        return _throttled

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(object.__getattribute__(self, "_pro"), name, value)


class TushareSource:
    """`data_download.DownloadSource` 协议的 Tushare 实现。"""

    name = "tushare"

    def __init__(self, token: str | None = None) -> None:
        self._token = token or os.environ.get("ANALYSIS_TUSHARE_TOKEN") or os.environ.get("TUSHARE_TOKEN", "")
        self._pro: Any | None = None
        self._ts: Any | None = None

    def _ensure_pro(self) -> Any:
        if self._pro is not None:
            return self._pro
        if not self._token:
            msg = "ANALYSIS_TUSHARE_TOKEN 未设置，TushareSource 无法初始化"
            raise RuntimeError(
                msg
            )
        import tushare as ts

        ts.set_token(self._token)
        raw_pro = ts.pro_api(timeout=30)
        # SDK 硬编码走 http://api.waditu.com/dataapi；部分网络出口只放行 https，
        # 会被 403 静默吞成空 DataFrame。强制 https 是 http 的严格超集。
        raw_pro._DataApi__http_url = "https://api.waditu.com/dataapi"
        # 包一层节流代理：所有端点调用统一限速，见 _ThrottledPro 上方注释。
        self._pro = _ThrottledPro(raw_pro)
        self._ts = ts
        return self._pro

    def validate_token(self) -> None:
        """启动期探针：token 为空已经在 `_ensure_pro` 里 fail fast，但 token
        非空却失效/权限不足时，Tushare SDK 常见行为是不抛异常，静默返回
        0 行（实测确认）——`data sync` 会因此把一整批表都跑成"写入行数: 0"
        而不报错。这里用一次已知有交易日的历史日期范围探测 `trade_cal`，
        非空即视为 token 可用；调用方应在真正下载一堆表之前先跑这一步。
        """
        pro = self._ensure_pro()
        df = pro.trade_cal(exchange="SSE", start_date="20240102", end_date="20240105")
        if df is None or df.empty:
            msg = (
                "Tushare token 探针返回空结果（trade_cal 20240102~20240105 "
                "应该有交易日）——token 可能已失效或权限不足，请检查 "
                "ANALYSIS_TUSHARE_TOKEN"
            )
            raise RuntimeError(
                msg
            )

    def fetch(  # noqa: PLR0911
        self,
        table: str,
        start: str | None,
        end: str | None,
        symbols: Sequence[str] | None,
        adjust: str | None = None,
        manager: Any = None,
    ) -> pd.DataFrame:
        pro = self._ensure_pro()
        if table == "stock_daily":
            if adjust in ("qfq", "hfq"):
                return self._fetch_stock_daily_adjusted(start, end, symbols, adjust)
            return self._fetch_stock_daily(pro, start, end, symbols)
        if table == "adj_factor":
            return self._fetch_adj_factor(pro, start, end, symbols)
        if table == "market_spot":
            return self._fetch_market_spot(pro, start, end)
        if table == "stock_minute":
            return self._fetch_stock_minute(pro, start, end, symbols)
        if table == "stock_weekly":
            return self._fetch_stock_period(pro, "weekly", start, end, symbols)
        if table == "stock_monthly":
            return self._fetch_stock_period(pro, "monthly", start, end, symbols)
        if table == "call_auction":
            return self._fetch_call_auction(pro, start, end, symbols)
        if table == "stk_limit_price":
            return self._fetch_stk_limit_price(pro, start, end, symbols)
        if table == "stock_suspend":
            return self._fetch_stock_suspend(pro, start, end, symbols)
        fetcher = _DOMAIN_FETCHERS.get(table)
        if fetcher is not None:
            if _accepts_manager(fetcher):
                return fetcher(self, pro, start, end, symbols, adjust, manager=manager)
            return fetcher(self, pro, start, end, symbols, adjust)
        raise ValueError(f"TushareSource 不支持表 {table!r}")

    def _call_kwargs(
        self,
        start: str | None,
        end: str | None,
        symbols: Sequence[str] | None,
    ) -> dict[str, str]:
        ts_start = tushare_date(start) if start else None
        ts_end = tushare_date(end) if end else None
        kwargs: dict[str, str] = {}
        if symbols:
            kwargs["ts_code"] = ",".join(symbols)
        if ts_start and ts_start == ts_end:
            kwargs["trade_date"] = ts_start
        else:
            if ts_start:
                kwargs["start_date"] = ts_start
            if ts_end:
                kwargs["end_date"] = ts_end
        return kwargs

    def _fetch_stock_daily(
        self,
        pro: Any,
        start: str | None,
        end: str | None,
        symbols: Sequence[str] | None,
    ) -> pd.DataFrame:
        import pandas as pd

        raw = pro.daily(**self._call_kwargs(start, end, symbols))
        if raw is None or raw.empty:
            return pd.DataFrame(columns=_STOCK_DAILY_COLUMNS)
        df = raw.rename(
            columns={
                "ts_code": "symbol",
                "trade_date": "date",
                "vol": "volume",
                "pct_chg": "change_pct",
            }
        )
        df["date"] = pd.to_datetime(df["date"], format="%Y%m%d").dt.strftime("%Y-%m-%d")
        # Tushare daily() 的 vol 单位是手（100 股），amount 单位是千元；
        # 统一转换为股、元（与旧 tushare_adapter.py 的换算一致，双跑对拍验证过）。
        df["volume"] = df["volume"] * 100
        df["amount"] = df["amount"] * 1000
        df["adjust"] = "none"
        df["_source"] = "tushare"
        return df[_STOCK_DAILY_COLUMNS]

    def _fetch_stock_daily_adjusted(
        self,
        start: str | None,
        end: str | None,
        symbols: Sequence[str] | None,
        adjust: str,
    ) -> pd.DataFrame:
        """qfq/hfq 走 pro_bar（server 端复权）。pro_bar 一次只认一个 ts_code，
        多 symbol 时逐个请求——与旧 tushare_adapter.py 的 list 分支行为一致。
        """
        import pandas as pd

        pro = self._ensure_pro()
        ts: Any = self._ts
        ts_start = tushare_date(start) if start else None
        ts_end = tushare_date(end) if end else None

        def _fetch_one(symbol: str) -> Any | None:
            raw = ts.pro_bar(
                ts_code=symbol,
                api=pro,
                adj=adjust,
                start_date=ts_start,
                end_date=ts_end,
            )
            return raw if raw is not None and not raw.empty else None

        frames = collect_per_symbol(symbols, _fetch_one, table="stock_daily")
        if not frames:
            return pd.DataFrame(columns=_STOCK_DAILY_COLUMNS)
        df = pd.concat(frames, ignore_index=True).rename(
            columns={
                "ts_code": "symbol",
                "trade_date": "date",
                "vol": "volume",
                "pct_chg": "change_pct",
            }
        )
        df["date"] = pd.to_datetime(df["date"], format="%Y%m%d").dt.strftime("%Y-%m-%d")
        # pro_bar 走的是复权后价格序列，vol/amount 与 daily() 同一单位口径
        # （手/千元），同样需要换算——与 daily() 分支保持一致。
        df["volume"] = df["volume"] * 100
        df["amount"] = df["amount"] * 1000
        df["adjust"] = adjust
        df["_source"] = "tushare"
        return df[_STOCK_DAILY_COLUMNS]

    def _fetch_adj_factor(
        self,
        pro: Any,
        start: str | None,
        end: str | None,
        symbols: Sequence[str] | None,
    ) -> pd.DataFrame:
        import pandas as pd

        raw = pro.adj_factor(**self._call_kwargs(start, end, symbols))
        if raw is None or raw.empty:
            return pd.DataFrame(columns=_ADJ_FACTOR_COLUMNS)
        df = raw.rename(columns={"ts_code": "symbol", "trade_date": "date"})
        df["date"] = pd.to_datetime(df["date"], format="%Y%m%d").dt.strftime("%Y-%m-%d")
        df["_source"] = "tushare"
        return df[_ADJ_FACTOR_COLUMNS]

    def fetch_block_trade(self, date: str) -> pd.DataFrame:
        """大宗交易明细（按日期，每条交易一行）——供 `OperationDef`
        `get_block_trade` 用（不是 `TableDef` 表，走 `fetch()` 的 table
        分发形状对不上，单独给一个公开方法）。见
        `data/sources/live_operations.py::NewStackLiveOperations`。
        """
        import pandas as pd

        pro = self._ensure_pro()
        ts_date = date.replace("-", "")
        raw = pro.block_trade(start_date=ts_date, end_date=ts_date)
        return raw if raw is not None and not raw.empty else pd.DataFrame()

    def fetch_stock_list(self) -> list[str]:
        """全市场上市股票代码列表（list_status=L，格式 000001.SZ）——供
        `OperationDef` `get_stock_list` 用。跟旧栈
        `tushare_adapter.py::TushareDataSource.get_stock_list` 行为等价：
        同一个 `pro.stock_basic(list_status="L", fields="ts_code")` 端点。
        """
        pro = self._ensure_pro()
        df = pro.stock_basic(list_status="L", fields="ts_code")
        if df is None or df.empty:
            return []
        return sorted(c for c in df["ts_code"].dropna().unique() if c)

    def fetch_policy_news(
        self, start_date: str | None = None, end_date: str | None = None
    ) -> pd.DataFrame:
        """政策法规新闻——供 `OperationDef` `get_policy_news` 用。跟旧栈
        `tushare_adapter.py::TushareDataSource.get_policy_news` 行为等价：
        同一个 `pro.npr()` 端点，同样的列改名（pubtime→pub_date 等）。旧栈
        akshare 侧的 `stock_news_main_cx` 按 tag 过滤只是 tushare 不可用时
        的兜底，tushare 才是这张数据的主源，新栈只搬主源。

        `pro.npr()` 是付费权限接口，真实调用验证过当前 token 没有权限
        （"您没有接口(npr)访问权限"）——跟 `call_auction`（`stk_auction`）
        是同一类"代码没问题，token 权限不够"的已知限制，不在这里吞掉异常
        （新栈"只做远程调用，不做防御性 fallback"的既有约定，见模块
        docstring），由调用方按需处理。
        """
        import pandas as pd

        pro = self._ensure_pro()
        params: dict[str, str] = {}
        if start_date:
            params["start_date"] = start_date.replace("-", "")
        if end_date:
            params["end_date"] = end_date.replace("-", "")
        df = pro.npr(**params)
        if df is None or df.empty:
            return pd.DataFrame()
        col_map = {
            "pubtime": "pub_date",
            "title": "title",
            "url": "url",
            "puborg": "org",
            "ptype": "ptype",
        }
        df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
        if "pub_date" in df.columns:
            df["pub_date"] = pd.to_datetime(
                df["pub_date"], errors="coerce"
            ).dt.normalize()
        return df

    def _fetch_market_spot(
        self, pro: Any, start: str | None, end: str | None
    ) -> pd.DataFrame:
        """全市场单日快照，无 symbol 过滤——同 pro.daily() 端点，不同用法。"""
        import pandas as pd

        raw = pro.daily(**self._call_kwargs(start, end, symbols=None))
        if raw is None or raw.empty:
            return pd.DataFrame(columns=_MARKET_SPOT_COLUMNS)
        df = raw.rename(
            columns={
                "ts_code": "symbol",
                "trade_date": "date",
                "vol": "volume",
                "pct_chg": "change_pct",
            }
        )
        df["date"] = pd.to_datetime(df["date"], format="%Y%m%d").dt.strftime("%Y-%m-%d")
        df["volume"] = df["volume"] * 100
        df["amount"] = df["amount"] * 1000
        df["_source"] = "tushare"
        return df[_MARKET_SPOT_COLUMNS]

    def _fetch_stock_minute(
        self,
        pro: Any,
        start: str | None,
        end: str | None,
        symbols: Sequence[str] | None,
    ) -> pd.DataFrame:
        import pandas as pd

        if not symbols:
            return pd.DataFrame(columns=_STOCK_MINUTE_COLUMNS)
        ts_start = tushare_date(start) if start else None
        ts_end = tushare_date(end) if end else None

        def _fetch_one(symbol: str) -> Any | None:
            raw = pro.stk_mins(
                ts_code=symbol,
                start_date=f"{ts_start} 00:00:00" if ts_start else None,
                end_date=f"{ts_end} 23:59:59" if ts_end else None,
                freq="5min",
            )
            return raw if raw is not None and not raw.empty else None

        frames = collect_per_symbol(symbols, _fetch_one, table="stock_minute")
        if not frames:
            return pd.DataFrame(columns=_STOCK_MINUTE_COLUMNS)
        df = pd.concat(frames, ignore_index=True).rename(
            columns={"ts_code": "symbol", "vol": "volume"}
        )
        dt = pd.to_datetime(df["trade_time"])
        df["date"] = dt.dt.strftime("%Y-%m-%d")
        df["time"] = dt.dt.strftime("%H:%M:%S")
        df["freq"] = "5min"
        df["_source"] = "tushare"
        # stk_mins 的 vol/amount 经真实数据反推验证已经是股/元，不做单位换算
        # （与 daily() 端点不同口径——见文件头注释）。
        return df[_STOCK_MINUTE_COLUMNS]

    def _fetch_stock_period(
        self,
        pro: Any,
        period: str,
        start: str | None,
        end: str | None,
        symbols: Sequence[str] | None,
    ) -> pd.DataFrame:
        """周线/月线，未复权。qfq/hfq 未实现——可仿照 stock_daily 用
        pro_bar(freq=W/M) 补，本轮不需要就不做。"""
        import pandas as pd

        if not symbols:
            return pd.DataFrame(columns=_STOCK_PERIOD_COLUMNS)
        api = pro.weekly if period == "weekly" else pro.monthly
        ts_start = tushare_date(start) if start else None
        ts_end = tushare_date(end) if end else None

        def _fetch_one(symbol: str) -> Any | None:
            raw = api(ts_code=symbol, start_date=ts_start, end_date=ts_end)
            return raw if raw is not None and not raw.empty else None

        frames = collect_per_symbol(symbols, _fetch_one, table=f"stock_{period}")
        if not frames:
            return pd.DataFrame(columns=_STOCK_PERIOD_COLUMNS)
        df = pd.concat(frames, ignore_index=True).rename(
            columns={"ts_code": "symbol", "trade_date": "date", "vol": "volume"}
        )
        df["date"] = pd.to_datetime(df["date"], format="%Y%m%d").dt.strftime("%Y-%m-%d")
        df["adjust"] = "none"
        df["_source"] = "tushare"
        # weekly()/monthly() 的 vol/amount 经真实数据反推验证已经是股/元，
        # 不做单位换算（与 daily() 端点不同口径）。
        return df[_STOCK_PERIOD_COLUMNS]

    def _fetch_call_auction(
        self,
        pro: Any,
        start: str | None,
        end: str | None,
        symbols: Sequence[str] | None,
    ) -> pd.DataFrame:
        """开盘集合竞价数据，走 pro.stk_auction()。vol 原始单位已是股，无需换算。"""
        import pandas as pd

        cols = [
            "symbol",
            "date",
            "time",
            "price",
            "volume",
            "amount",
            "bid_volume",
            "ask_volume",
        ]
        raw = pro.stk_auction(**self._call_kwargs(start, end, symbols))
        if raw is None or raw.empty:
            return pd.DataFrame(columns=cols)
        df = raw.rename(
            columns={"ts_code": "symbol", "trade_date": "date", "vol": "volume"}
        )
        df["date"] = pd.to_datetime(df["date"], format="%Y%m%d").dt.strftime("%Y-%m-%d")
        df["time"] = "09:25:00"
        for c in ("bid_volume", "ask_volume"):
            if c not in df.columns:
                df[c] = pd.NA
        return df[cols]

    def _fetch_stk_limit_price(
        self,
        pro: Any,
        start: str | None,
        end: str | None,
        symbols: Sequence[str] | None,
    ) -> pd.DataFrame:
        """每日涨跌停价格，走 pro.stk_limit()。"""
        import pandas as pd

        cols = ["symbol", "date", "limit_up_price", "limit_down_price", "_source"]
        raw = pro.stk_limit(**self._call_kwargs(start, end, symbols))
        if raw is None or raw.empty:
            return pd.DataFrame(columns=cols)
        df = raw.rename(
            columns={
                "ts_code": "symbol",
                "trade_date": "date",
                "up_limit": "limit_up_price",
                "down_limit": "limit_down_price",
            }
        )
        df["date"] = pd.to_datetime(df["date"], format="%Y%m%d").dt.strftime("%Y-%m-%d")
        df["_source"] = "tushare"
        return df[cols]

    def _fetch_stock_suspend(
        self,
        pro: Any,
        start: str | None,
        end: str | None,
        symbols: Sequence[str] | None,
    ) -> pd.DataFrame:
        """每日停复牌信息，走 pro.suspend_d()。"""
        import pandas as pd

        cols = ["symbol", "date", "suspend_type", "reason", "resume_date"]
        raw = pro.suspend_d(**self._call_kwargs(start, end, symbols))
        if raw is None or raw.empty:
            return pd.DataFrame(columns=cols)
        df = raw.rename(columns={"ts_code": "symbol", "trade_date": "date"})
        df["date"] = pd.to_datetime(df["date"], format="%Y%m%d").dt.strftime("%Y-%m-%d")
        for c in ("reason", "resume_date"):
            if c not in df.columns:
                df[c] = pd.NA
        return df[cols]
