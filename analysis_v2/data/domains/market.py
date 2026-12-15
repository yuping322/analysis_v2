"""行情域的例外——默认编排覆盖不了的部分。

见 docs/design/data_v2_and_data_download_v2_20260803.md §2.2、§6.1。
`stock_daily` 的 schema/主键仍在 `schemas/contracts/market_data.py`（双跑期的
必要妥协，见设计文档 §2.2.1）；这里只放 `TableDef` 表达不了的取数编排。

P5 读取切换（2026-08-06）新增的读覆盖：`get_stock_daily`/`get_stock_minute`/
`get_market_spot`/`get_index_daily`/`get_etf_hist`/`get_index_spot`——大多是
旧 `data/storage.py` 里手写、custom_storage=True 的方法，逐个照抄语义搬过来
（不是重新设计），见 docs/plans/data_v2_migration_plan_20260803.md P5 执行
记录。`get_index_daily`/`get_etf_hist` 用 glob 直读分区文件而不走
`manager.read()`，是照抄旧实现的既有做法（原因见旧代码注释：parquet 分区
键列写入时已被剥离、需要按分区目录里的文件名/日期回填），不是本次引入的
新模式。`get_stock_minute` 例外——P5 当天曾经也是照抄旧 glob 实现，复核
发现那是把一个从未被写过的目录当成"本地缓存"，实际永远返回空、因子悄悄
拿到 NaN；已改成 `access="live_cached"` 驱动的本地优先/miss 写穿实现，
见该方法自己的 docstring。
"""

from __future__ import annotations

import glob as _glob
import os
from typing import TYPE_CHECKING, Any

from ...core.store.writer import write_table
from ..mixin import (
    DomainMixin,
    _default_reader,
    _etf_code_variants,
    _index_code_variants,
)

if TYPE_CHECKING:
    import pandas as pd

    from ...core.store.manager import StoreManager
    from ...data_download.context import FetchContext
    from ...data_download.source import DownloadSource
    from ...schemas.base import TableDef

_STOCK_DAILY_ADJUST_TYPES = ("none", "qfq", "hfq")


def _read_glob_series(
    base: str,
    start: str,
    end: str,
    code_col: str,
    codes: list[str],
    keep_cols: list[str] | None,
    count: int | None,
) -> pd.DataFrame:
    """`date=YYYY-MM-DD` 分区目录下按天读取单个 parquet 文件、按 code_col
    过滤拼接的公共逻辑，照抄旧 `storage.py::get_index_daily`/`get_etf_hist`。
    """
    import pandas as pd

    frames = []
    # 1) Coarse bucket parquet files directly under base (e.g. 2025.parquet, 2026.parquet)
    coarse_files = sorted(
        p for p in _glob.glob(os.path.join(base, "*.parquet")) if not p.endswith(".tmp")
    )
    start_year = start[:4] if len(start) >= 4 else ""
    end_year = end[:4] if len(end) >= 4 else ""
    for fp in coarse_files:
        stem = os.path.splitext(os.path.basename(fp))[0]
        if len(stem) == 4 and stem.isdigit():
            if (start_year and stem < start_year) or (end_year and stem > end_year):
                continue
        try:
            seg = pd.read_parquet(fp)
        except Exception:
            continue
        if seg.empty or "date" not in seg.columns:
            continue
        dt_series = pd.to_datetime(seg["date"], errors="coerce").dt.strftime("%Y-%m-%d")
        mask = (dt_series >= start) & (dt_series <= end)
        seg = seg.loc[mask].copy()
        if seg.empty:
            continue
        seg["date"] = dt_series.loc[mask]
        if keep_cols is not None:
            cols_to_keep = [c for c in keep_cols if c in seg.columns]
            if "date" not in cols_to_keep:
                cols_to_keep.append("date")
            seg = seg[cols_to_keep]
        if code_col not in seg.columns or seg[code_col].isna().all():
            for alt in ("ts_code", "symbol"):
                if alt in seg.columns and not seg[alt].isna().all():
                    seg[code_col] = seg[alt]
                    break
        if code_col not in seg.columns:
            continue
        matched = seg[seg[code_col].isin(codes)]
        if not matched.empty:
            frames.append(matched)

    # 2) Legacy Hive date=YYYY-MM-DD/*.parquet directories
    all_dirs = sorted(_glob.glob(os.path.join(base, "date=*")))
    prefix = "date="
    date_parts = [
        dn
        for d in all_dirs
        if len(dn := os.path.basename(d)[len(prefix) :]) == 10 and start <= dn <= end
    ]
    for dt_str in date_parts:
        part_dir = os.path.join(base, f"date={dt_str}")
        parq = sorted(_glob.glob(os.path.join(part_dir, "*.parquet")))
        if not parq:
            continue
        try:
            seg = pd.read_parquet(parq[0])
        except Exception:
            continue
        if keep_cols is not None:
            seg = seg[[c for c in keep_cols if c in seg.columns]]
        seg = seg.copy()
        seg["date"] = dt_str
        if code_col not in seg.columns or seg[code_col].isna().all():
            for alt in ("ts_code", "symbol"):
                if alt in seg.columns and not seg[alt].isna().all():
                    seg[code_col] = seg[alt]
                    break
        if code_col not in seg.columns:
            continue
        matched = seg[seg[code_col].isin(codes)]
        if not matched.empty:
            frames.append(matched)
    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates(subset="date", keep="last")
    if count and len(df) > count:
        df = df.tail(count)
    return df.set_index(pd.to_datetime(df["date"])).drop(columns=["date"])


class MarketDataMixin(DomainMixin):
    """行情域的例外。"""

    def get_stock_daily(
        self: Any,
        symbol: str | list[str] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        count: int | None = None,
        adjust: str = "qfq",
        **kwargs: Any,
    ) -> pd.DataFrame:
        """复权类型默认 qfq，对齐旧 `StorageDataSource.get_stock_daily`——
        通用 `_default_reader` 故意不对 `adjust` 做默认值（领域知识见
        mixin.py 里 `_default_reader` 的 docstring），这是这张表的领域覆盖。
        """
        from ...schemas.contracts.market_data import TABLES

        td = next(t for t in TABLES if t.name == "stock_daily")
        kwargs.setdefault("adjust", adjust)
        return _default_reader(td)(self, symbol, start_date, end_date, count, **kwargs)

    def get_stock_minute(
        self: Any, symbol: str, date: str, freq: str = "5min"
    ) -> pd.DataFrame:
        """5 分钟线——`stock_minute` 声明 `access="live_cached"`（见
        `schemas/contracts/market_data.py`）：本地有这个 (symbol, date, freq)
        分区就直接读；miss 就用 `data/sources/tushare.py::TushareSource`
        发起一次真实请求、写穿回本地存储、再读一遍。

        这里没有直接用通用的 `mixin.py::_live_cached_reader`（那个是标准
        `symbol/start_date/end_date` 三参形状），是因为 `get_stock_minute`
        历史上就是 `(symbol, date, freq)` 单点查询形状——真实调用点
        （`factors/intraday_*.py` 等）都这样调用，不是本次改动引入的
        非标准签名。跟通用 `_live_cached_reader` 共用同一套本地读/写穿
        原语（`self.manager.read`/`write_table`/`_fetch_live_raw`），
        只是入参形状不同，不重复发明"怎么判断本地有没有""怎么写穿"这套
        逻辑本身。

        P5 之前的实现是直接 glob 读 `daily/stock_minute/date=*/` 下的原始
        文件——但那个目录从来没有任何管道写过（`stock_minute` 的
        `sync=()`，压根不在批量下载计划里），实际上永远返回空，是一次
        静默回归（因子拿到空数据、算出全 NaN，不报错）。见
        docs/plans/data_v2_migration_plan_20260803.md P5 "日内数据" 讨论。
        """
        from ...schemas.contracts.market_data import TABLES
        from ..mixin import _fetch_live_raw, _symbol_variants

        td = next(t for t in TABLES if t.name == "stock_minute")
        where = {"symbol": _symbol_variants(symbol), "date": date, "freq": freq}
        df = self.manager.read(td.name, where=where)
        if not df.empty:
            return df.sort_values("time") if "time" in df.columns else df

        raw = _fetch_live_raw(td.name, date, date, [symbol])
        write_table(self.manager, td, raw)
        return self.manager.read(td.name, where=where)

    def get_market_spot(self: Any, date: str) -> pd.DataFrame:
        """全市场快照，market_spot 缺列时回退拼 stock_daily + stock_valuation，
        照抄旧 `storage.py::get_market_spot`。"""
        spot = self.manager.read(
            "market_spot",
            where={"date": date},
            columns=[
                "symbol",
                "date",
                "close",
                "change_pct",
                "volume",
                "amount",
                "market_cap",
                "circulating_market_cap",
                "pe_ratio",
                "pb_ratio",
                "turnover_rate",
            ],
        )
        if not spot.empty:
            return spot.drop_duplicates(subset="symbol", keep="last").set_index(
                "symbol"
            )

        daily = self.manager.read(
            "stock_daily",
            where={"date": date},
            columns=[
                "symbol",
                "date",
                "open",
                "close",
                "volume",
                "amount",
                "turnover_rate",
            ],
        )
        if daily.empty:
            return daily

        result = daily.drop_duplicates(subset="symbol", keep="last").set_index("symbol")
        result["change_pct"] = (
            (result["close"] - result["open"])
            / result["open"].replace(0, float("nan"))
            * 100
        ).fillna(0.0)

        val = self.manager.read(
            "stock_valuation",
            where={"date": date},
            columns=["symbol", "pe_ratio", "pb_ratio", "market_cap"],
        )
        if not val.empty:
            val_idx = val.drop_duplicates(subset="symbol", keep="last").set_index(
                "symbol"
            )
            for c in val_idx.columns:
                if c not in result.columns:
                    result[c] = val_idx[c]
        return result

    def get_index_daily(
        self: Any,
        symbol: str,
        start_date: str | None = None,
        end_date: str | None = None,
        count: int | None = None,
    ) -> pd.DataFrame:
        base = os.path.join(str(self.manager.base_dir), "daily", "index_daily")
        start = start_date or "1900-01-01"
        end = end_date or "2099-12-31"
        return _read_glob_series(
            base,
            start,
            end,
            "index_code",
            _index_code_variants(symbol),
            None,
            count,
        )

    def get_etf_hist(
        self: Any,
        symbol: str,
        start_date: str | None = None,
        end_date: str | None = None,
        count: int | None = None,
    ) -> pd.DataFrame:
        base = os.path.join(str(self.manager.base_dir), "daily", "etf_hist")
        start = start_date or "1900-01-01"
        end = end_date or "2099-12-31"
        return _read_glob_series(
            base,
            start,
            end,
            "etf_code",
            _etf_code_variants(symbol),
            ["etf_code", "open", "high", "low", "close", "volume", "amount"],
            count,
        )

    def get_index_spot(self: Any, symbol: str | None = None) -> pd.DataFrame:
        """指数实时快照——最新分区全量，不做类别过滤，照抄旧
        `storage.py::get_index_spot`（custom_storage=True 的原因见旧代码注释：
        symbol 语义是指数类别而非精确 index_code，不适合通用 entity 过滤）。
        """
        return self.manager.read("index_spot", order_by=["date DESC"])

    @staticmethod
    def fetch_stock_daily(
        source: DownloadSource, manager: StoreManager, ctx: FetchContext
    ) -> int:
        """三种复权都要——默认编排（单次 fetch + write）不够用。

        每种复权对 Source 发一次请求（qfq/hfq 走 pro_bar，见
        data/sources/tushare.py），分别写入同一张表（主键含 adjust，
        互不覆盖）。真实凭证验证：none/qfq 通过；hfq 与 qfq 走同一段代码、
        只有 adjust 字面量不同，未独立发起真实请求验证（当次会话撞上
        Tushare 账号 IP 配额），见
        docs/plans/data_v2_migration_plan_20260803.md P2 执行记录。
        """
        from ...schemas.contracts.market_data import TABLES

        td = next(t for t in TABLES if t.name == "stock_daily")
        total = 0
        for adjust in _STOCK_DAILY_ADJUST_TYPES:
            raw = source.fetch(
                "stock_daily", ctx.start, ctx.end, ctx.symbols, adjust=adjust
            )
            total += write_table(manager, td, raw)
        return total


def stock_daily_partition_complete(
    manager: StoreManager, td: TableDef, date: str
) -> bool:
    """`stock_daily` 专用的分区完整性判断，供
    `data_download.production.download_and_write_managed(...,
    is_complete=...)` 用。

    `fetch_stock_daily` 把三种复权分别写进同一个 date 分区（主键含
    `adjust`），`should_skip` 默认的"该分区有任意文件即完整"判断会在只有
    一种复权到位时就误判——这里改成真正检查 `adjust` 列的取值集合是否
    覆盖全部三种，不只是检查文件存在。只读 `adjust` 一列（不读整表），
    对应 `manager.read(..., columns=[...])` 的既有支持。
    """
    if not manager.has_partition(td.name, date):
        return False
    df = manager.read(td.name, where={"date": (date, date)}, columns=["adjust"])
    if df is None or df.empty or "adjust" not in df.columns:
        return False
    present = set(df["adjust"].dropna().unique())
    return present.issuperset(_STOCK_DAILY_ADJUST_TYPES)
