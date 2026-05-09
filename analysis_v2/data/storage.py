"""持久化数据读取器 — 从 Parquet 存储读取，实现 AbstractDataSource 接口

用法:
    from analysis_v2.data.storage import StorageDataSource
    from analysis_v2.data.abstract_data_source import DataSourceContext

    DataSourceContext.set_data_source(StorageDataSource())
"""

from __future__ import annotations

import glob
import logging
import os
from typing import Dict, List, Optional

import pandas as pd

from .abstract_data_source import (
    AbstractDataSource,
    AdjustType,
    FinancialTable,
    IndustryLevel,
    MinuteFreq,
    ReportPeriod,
)
from ..core.config import CACHE_DIR
from ..core.store import StoreManager

logger = logging.getLogger(__name__)


def _norm_symbol(sym: str) -> str:
    """Normalize symbol to 6-digit code."""
    if sym is None:
        return None
    return sym.split(".")[0].zfill(6) if "." in sym else sym.zfill(6)


def _symbol_where(sym: str) -> list[str] | None:
    """Build symbol WHERE values matching stored formats (with/without exchange suffix)."""
    if sym is None:
        return None
    norm = _norm_symbol(sym)
    return [sym, norm] if sym != norm else [norm]


def _add_symbol_where(where: dict, sym: str | None) -> dict:
    """Add symbol filter to where dict, skipping if sym is None."""
    if sym is None:
        return where
    sw = _symbol_where(sym)
    if sw:
        where["symbol"] = sw
    return where


def _set_date_index(df: pd.DataFrame, col: str = "date") -> pd.DataFrame:
    """Normalize to DatetimeIndex."""
    if df.empty or col not in df.columns:
        return df
    dedup_cols = [col]
    if "symbol" in df.columns:
        dedup_cols = ["symbol", col]
    if "adjust" in df.columns:
        dedup_cols.append("adjust")
    if "indicator" in df.columns:
        dedup_cols.append("indicator")
    if "index_code" in df.columns:
        dedup_cols.append("index_code")
    df = df.drop_duplicates(subset=dedup_cols, keep="last")
    return df.set_index(pd.to_datetime(df[col]))


class StorageDataSource(AbstractDataSource):
    def __init__(self, base_dir: str | None = None, table_registry=None):
        base_dir = base_dir or str(CACHE_DIR / "market_data")
        self._manager = StoreManager(base_dir, table_registry=table_registry)
        self._hot_update = False

    def set_hot_update(self, enabled: bool = True):
        self._hot_update = enabled
        self._manager._cache.ttl_seconds = 0 if enabled else 3600
        logger.info("Hot-update mode %s (cache TTL=%d)", "enabled" if enabled else "disabled", self._manager._cache.ttl_seconds)

    def _write_upsert(self, table_name: str, data: pd.DataFrame) -> None:
        if data is None or data.empty:
            return
        schema_def = self._manager._get_table_meta(table_name)
        if schema_def is None:
            logger.debug("No schema for table=%s, skipping write", table_name)
            return
        partition_col = schema_def.partition_by
        if partition_col is None:
            self._manager.upsert_write_meta(table_name, data)
        else:
            for pv in data[partition_col].unique():
                if pd.isna(pv):
                    continue
                try:
                    str_pv = pd.Timestamp(pv).strftime("%Y-%m-%d")
                except (ValueError, TypeError):
                    str_pv = str(pv)
                new_part = data[data[partition_col] == pv]
                self._manager.upsert_write(table_name, new_part, partition_value=str_pv)

    def _query(
        self,
        table: str,
        symbol: Optional[str] = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
        columns: Optional[List[str]] = None,
        order_by: Optional[List[str]] = None,
        limit: Optional[int] = None,
    ) -> pd.DataFrame:
        where = {}
        if symbol:
            where["symbol"] = _symbol_where(symbol)
        if start and end:
            where["date"] = (start, end)
        elif end:
            where["date"] = (None, end)
        elif start:
            where["date"] = (start, None)
        return self._manager.read(
            table, where=where, columns=columns, order_by=order_by, limit=limit,
        )

    def _stock_daily_base_dir(self) -> str:
        return str(self._manager.base_dir / "daily" / "stock_daily")

    def get_stock_daily(
        self,
        symbol: str | List[str],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        count: Optional[int] = None,
        adjust: AdjustType = "qfq",
    ) -> pd.DataFrame | Dict[str, pd.DataFrame]:
        single = isinstance(symbol, str)
        symbols = [symbol] if single else symbol

        base = self._stock_daily_base_dir()
        sym_col = "symbol"

        if count and not start_date:
            import datetime
            end_dt = datetime.datetime.strptime(end_date, "%Y-%m-%d") if end_date else datetime.date.today()
            start_dt = end_dt - datetime.timedelta(days=int(count * 1.5) + 30)
            start_date = start_dt.strftime("%Y-%m-%d")

        end = end_date or "2099-12-31"
        start = start_date or "1900-01-01"

        def _list_date_partitions() -> List[str]:
            """List all date= partitions sorted, filtered by date range."""
            all_dirs = sorted(glob.glob(os.path.join(base, "date=*")))
            out = []
            prefix = "date="
            for d in all_dirs:
                dn = os.path.basename(d)
                dt = dn[len(prefix):]
                if len(dt) == 10 and start <= dt <= end:
                    out.append(dt)
            return out

        date_parts = _list_date_partitions()
        if not date_parts:
            return pd.DataFrame()

        def _read_partition_frames(part_dir: str, dt: str, sym: str):
            parq = sorted(glob.glob(os.path.join(part_dir, "*.parquet")))
            if not parq:
                return []
            # Prefer data.parquet first, then data_*.parquet
            data_parquet = os.path.join(part_dir, "data.parquet")
            if data_parquet in parq:
                parq.sort(key=lambda p: (os.path.basename(p) != "data.parquet", p))
            required_cols = [sym_col, "date", "open", "high", "low", "close", "volume", "amount", "adjust"]
            norm = _norm_symbol(sym)
            segs = []
            for pf in parq:
                try:
                    seg = pd.read_parquet(pf, columns=required_cols)
                except (ValueError, KeyError, Exception):
                    try:
                        seg = pd.read_parquet(pf)
                    except Exception:
                        continue
                    if "date" not in seg.columns:
                        seg["date"] = pd.to_datetime(dt)
                m = (seg[sym_col] == norm) | (seg[sym_col] == sym)
                if not m.any():
                    continue
                if "adjust" in seg.columns:
                    if adjust and adjust.lower() == "none":
                        adj_m = seg["adjust"].astype(str).str.lower().isin(["none", "nan", ""])
                    else:
                        adj_m = seg["adjust"] == adjust
                    m = m & adj_m
                    if not m.any():
                        continue
                segs.append(seg[m])
            return segs

        def _one(sym):
            frames = []
            for dt in date_parts:
                part_dir = os.path.join(base, f"date={dt}")
                frames.extend(_read_partition_frames(part_dir, dt, sym))
            if not frames:
                return pd.DataFrame()
            df = pd.concat(frames, ignore_index=True)
            df["date"] = pd.to_datetime(df["date"])
            df = df.sort_values("date")
            if count and len(df) > count:
                df = df.tail(count)
            return _set_date_index(df)

        results = {s: _one(s) for s in symbols}
        return results if not single else results[symbols[0]]

    def get_stock_minute(
        self, symbol: str, date: str, freq: MinuteFreq = "5min"
    ) -> pd.DataFrame:
        raise NotImplementedError("Minute data not stored in market_data")

    def get_call_auction(self, symbol: str, date: str) -> pd.DataFrame:
        raise NotImplementedError("Call auction data not stored in market_data")

    def get_valuation(
        self, symbol: str | List[str], start_date: Optional[str] = None, end_date: Optional[str] = None
    ) -> pd.DataFrame | Dict[str, pd.DataFrame]:
        single = isinstance(symbol, str)
        symbols = [symbol] if single else symbol

        def _one(sym):
            where = _add_symbol_where({}, sym)
            if end_date:
                where["date"] = (None, end_date)
            df = self._manager.read(
                "stock_valuation", where=where, order_by=["date DESC"]
            )
            if df.empty:
                return df
            return (
                df.sort_values("date")
                .drop_duplicates(subset="date", keep="last")
                .set_index("date")
            )

        results = {s: _one(s) for s in symbols}
        return results if not single else results[symbols[0]]

    def get_index_valuation(
        self,
        index_symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        where = {"index_code": index_symbol}
        if end_date:
            where["date"] = (None, end_date)
        if start_date:
            where["date"] = (start_date, end_date) if end_date else (start_date, None)
        df = self._manager.read("index_valuation", where=where, order_by=["date DESC"])
        return _set_date_index(df)

    def get_financial(
        self, symbol: str, table: FinancialTable, period: ReportPeriod = "quarterly"
    ) -> pd.DataFrame:
        tbl_name = f"financial_{table}"
        where = _add_symbol_where({}, symbol)
        if period != "ttm":
            where["report_type"] = period
        df = self._manager.read(tbl_name, where=where, order_by=["report_date DESC"])
        if df.empty and period != "ttm":
            del where["report_type"]
            df = self._manager.read(tbl_name, where=where, order_by=["report_date DESC"])
        return _set_date_index(df, "report_date")

    def get_finance_indicators(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        where = _add_symbol_where({}, symbol)
        if end_date:
            where["report_date"] = (None, end_date)
        df = self._manager.read(
            "finance_indicators", where=where, order_by=["report_date DESC"]
        )
        return _set_date_index(df, "report_date")

    def get_dividend(self, symbol: str) -> pd.DataFrame:
        where = _add_symbol_where({}, symbol)
        df = self._manager.read("dividend", where=where, order_by=["ex_date DESC"])
        return _set_date_index(df, "ex_date")

    def get_index_daily(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        count: Optional[int] = None,
    ) -> pd.DataFrame:
        import datetime as dt
        index_codes = [symbol]
        if "." not in symbol:
            index_codes.append(f"{symbol}.SH")
            index_codes.append(f"{symbol}.SZ")

        if start_date is not None and not isinstance(start_date, str):
            start_date = pd.Timestamp(start_date).strftime("%Y-%m-%d")
        if end_date is not None and not isinstance(end_date, str):
            end_date = pd.Timestamp(end_date).strftime("%Y-%m-%d")

        base = str(self._manager.base_dir / "daily" / "index_daily")
        end = end_date or "2099-12-31"

        if count and not start_date:
            end_dt = dt.datetime.strptime(str(end_date), "%Y-%m-%d") if end_date else dt.date.today()
            start_dt = end_dt - dt.timedelta(days=int(count * 1.5) + 60)
            start = start_dt.strftime("%Y-%m-%d")
        else:
            start = start_date or "1900-01-01"

        start = str(start) if not isinstance(start, str) else start
        end = str(end) if not isinstance(end, str) else end

        all_dirs = sorted(glob.glob(os.path.join(base, "date=*")))
        date_parts = []
        prefix = "date="
        for d in all_dirs:
            dn = os.path.basename(d)
            dt_str = dn[len(prefix):]
            if len(dt_str) == 10 and start <= dt_str <= end:
                date_parts.append(dt_str)

        if not date_parts:
            return pd.DataFrame()

        for code in index_codes:
            frames = []
            for dt_str in date_parts:
                part_dir = os.path.join(base, f"date={dt_str}")
                parq = sorted(glob.glob(os.path.join(part_dir, "*.parquet")))
                if not parq:
                    continue
                seg = pd.read_parquet(parq[0], columns=["index_code", "date", "open", "high", "low", "close", "volume", "amount"])
                m = seg["index_code"] == code
                if not m.any():
                    continue
                frames.append(seg[m])
            if not frames:
                continue
            df = pd.concat(frames, ignore_index=True)
            df["date"] = pd.to_datetime(df["date"])
            df = df.sort_values("date").drop_duplicates(subset="date", keep="last")
            if count and len(df) > count:
                df = df.tail(count)
            df = df.set_index(pd.to_datetime(df["date"]))
            if "date" in df.columns:
                df = df.drop(columns=["date"])
            return df

        return pd.DataFrame()

    def get_index_components(self, index_symbol: str, date: str) -> List[str]:
        index_codes = [index_symbol]
        if "." not in index_symbol:
            index_codes.append(f"{index_symbol}.SH")
            index_codes.append(f"{index_symbol}.SZ")
        for code in index_codes:
            df = self._manager.read(
                "index_components", where={"index_code": code, "date": date}
            )
            if not df.empty:
                return df["symbol"].tolist()
        return []

    def get_industry_daily(
        self,
        industry_name: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        where = {"industry_name": industry_name}
        if end_date:
            where["date"] = (None, end_date)
        if start_date:
            where["date"] = (start_date, end_date) if end_date else (start_date, None)
        df = self._manager.read("industry_daily", where=where, order_by=["date DESC"])
        if not df.empty:
            df = df.sort_values("date").drop_duplicates(subset="date", keep="last")
            return df.set_index(pd.to_datetime(df["date"]))
        return df

    def get_industry_list(self, level: IndustryLevel = "sw_l1") -> List[str]:
        df = self._manager.read("industry")
        col = {
            "sw_l1": "industry_l1",
            "sw_l2": "industry_l2",
            "sw_l3": "industry_l3",
        }.get(level, "industry_l1")
        return df[col].unique().tolist() if not df.empty and col in df.columns else []

    def get_industry_classification(
        self, symbols: List[str], level: IndustryLevel = "sw_l1"
    ) -> pd.DataFrame:
        df = self._manager.read("industry")
        if df.empty:
            return df
        col = {
            "sw_l1": "industry_l1",
            "sw_l2": "industry_l2",
            "sw_l3": "industry_l3",
        }.get(level, "industry_l1")
        return (
            df[df["symbol"].isin(symbols)][["symbol", col]]
            .copy()
            .rename(columns={col: "industry"})
        )

    def get_bond_yield(
        self, start_date: Optional[str] = None, end_date: Optional[str] = None
    ) -> pd.DataFrame:
        where = {}
        if end_date:
            where["date"] = (None, end_date)
        df = self._manager.read("bond_yield", where=where, order_by=["date DESC"])
        return _set_date_index(df)

    def get_market_spot(self, date: str) -> pd.DataFrame:
        spot = self._manager.read(
            "market_spot",
            where={"date": date},
            columns=["symbol", "date", "close", "change_pct", "volume", "amount",
                     "market_cap", "circulating_market_cap", "pe_ratio", "pb_ratio", "turnover_rate"],
        )
        if not spot.empty:
            return spot.drop_duplicates(subset="symbol", keep="last").set_index("symbol")

        daily = self._manager.read(
            "stock_daily",
            where={"date": date},
            columns=["symbol", "date", "open", "close", "volume", "amount", "turnover_rate"],
        )
        if daily.empty:
            return pd.DataFrame()

        result = daily.drop_duplicates(subset="symbol", keep="last").set_index("symbol")
        result["change_pct"] = ((result["close"] - result["open"]) / result["open"].replace(0, float("nan")) * 100).fillna(0.0)

        val = self._manager.read(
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

    def get_money_flow(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        where = _add_symbol_where({}, symbol)
        if end_date:
            where["date"] = (None, end_date)
        if start_date:
            where["date"] = (start_date, end_date) if end_date else (start_date, None)
        df = self._manager.read("money_flow", where=where, order_by=["date DESC"])
        if df.empty:
            return df
        df = df.sort_values("date")
        return _set_date_index(df)

    def get_north_money(
        self, start_date: Optional[str] = None, end_date: Optional[str] = None
    ) -> pd.DataFrame:
        where = {}
        if end_date:
            where["date"] = (None, end_date)
        df = self._manager.read("north_money", where=where, order_by=["date DESC"])
        return _set_date_index(df)

    def get_north_money_holdings(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        where = _add_symbol_where({}, symbol)
        if end_date:
            where["date"] = (None, end_date)
        df = self._manager.read("north_holdings", where=where, order_by=["date DESC"])
        return _set_date_index(df)

    def get_analyst_forecast(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        where = _add_symbol_where({}, symbol)
        if end_date:
            where["report_date"] = (None, end_date)
        df = self._manager.read(
            "analyst_forecast", where=where, order_by=["report_date DESC"]
        )
        return _set_date_index(df, "report_date")

    def get_shareholder_data(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        where = _add_symbol_where({}, symbol)
        if end_date:
            where["report_date"] = (None, end_date)
        df = self._manager.read(
            "shareholder", where=where, order_by=["report_date DESC"]
        )
        return _set_date_index(df, "report_date")

    def get_macro_indicator(
        self,
        indicator_type: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        where = {"indicator": indicator_type}
        if end_date:
            where["date"] = (None, end_date)
        if start_date:
            where["date"] = (start_date, end_date) if end_date else (start_date, None)
        df = self._manager.read("macro_indicator", where=where, order_by=["date DESC"])
        return _set_date_index(df)

    def get_trading_calendar(
        self, start_date: Optional[str] = None, end_date: Optional[str] = None
    ) -> pd.DatetimeIndex:
        df = self._manager.read("trading_calendar")
        if df.empty:
            return pd.DatetimeIndex([])
        if start_date:
            df = df[df["date"] >= pd.Timestamp(start_date)]
        if end_date:
            df = df[df["date"] <= pd.Timestamp(end_date)]
        return pd.DatetimeIndex(df["date"])

    def get_stock_info(self, symbol: str) -> Dict:
        where = _add_symbol_where({}, symbol)
        df = self._manager.read("stock_info", where=where)
        if df.empty:
            return {}
        row = df.iloc[0]
        return {
            "name": row.get("name", ""),
            "industry": "",
            "list_date": row.get("list_date", None),
            "delist_date": None,
            "special_name": None,
        }

    def get_ah_premium(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        where = _add_symbol_where({}, symbol)
        if end_date:
            where["date"] = (None, end_date)
        if start_date:
            where["date"] = (start_date, end_date) if end_date else (start_date, None)
        df = self._manager.read("ah_premium", where=where, order_by=["date DESC"])
        return _set_date_index(df)

    def get_margin_trading(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        where = _add_symbol_where({}, symbol)
        if end_date:
            where["date"] = (None, end_date)
        if start_date:
            where["date"] = (start_date, end_date) if end_date else (start_date, None)
        df = self._manager.read("margin_trading", where=where, order_by=["date DESC"])
        return _set_date_index(df)

    def get_dragon_tiger_list(self, date: str) -> pd.DataFrame:
        return self._manager.read("dragon_tiger", where={"date": date})

    def get_dragon_tiger_summary(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        where = _add_symbol_where({}, symbol)
        if end_date:
            where["date"] = (None, end_date)
        if start_date:
            where["date"] = (start_date, end_date) if end_date else (start_date, None)
        return self._manager.read(
            "dragon_tiger_detail", where=where, order_by=["date DESC"]
        )

    def get_limit_list(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        where = _add_symbol_where({}, symbol)
        if end_date:
            where["date"] = (None, end_date)
        if start_date:
            where["date"] = (start_date, end_date) if end_date else (start_date, None)
        return self._manager.read("limit_data", where=where, order_by=["date DESC"])

    def get_limit_up_pool(self, date: str) -> pd.DataFrame:
        return self._manager.read("limit_data", where={"date": date, "limit_type": "up"})

    def get_limit_down_pool(self, date: str) -> pd.DataFrame:
        return self._manager.read("limit_data", where={"date": date, "limit_type": "down"})

    def get_limit_stats(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        where: dict = {}
        if end_date:
            where["date"] = (None, end_date)
        if start_date:
            where["date"] = (start_date, end_date) if end_date else (start_date, None)
        df = self._manager.read("limit_data", where=where)
        if df.empty:
            return df
        return (
            df.groupby(["date", "limit_type"])
            .size()
            .unstack(fill_value=0)
            .reset_index()
        )

    def get_block_deal(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        where = _add_symbol_where({}, symbol)
        if end_date:
            where["date"] = (None, end_date)
        if start_date:
            where["date"] = (start_date, end_date) if end_date else (start_date, None)
        return self._manager.read("block_trade", where=where, order_by=["date DESC"])

    def get_block_deal_summary(self, date: str) -> pd.DataFrame:
        return self._manager.read("block_trade", where={"date": date})

    def get_equity_pledge(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        where = _add_symbol_where({}, symbol)
        if end_date:
            where["announce_date"] = (None, end_date)
        if start_date:
            where["announce_date"] = (
                (start_date, end_date) if end_date else (start_date, None)
            )
        return self._manager.read(
            "equity_pledge", where=where, order_by=["announce_date DESC"]
        )

    def get_goodwill_data(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        where = _add_symbol_where({}, symbol)
        if end_date:
            where["report_date"] = (None, end_date)
        if start_date:
            where["report_date"] = (
                (start_date, end_date) if end_date else (start_date, None)
            )
        df = self._manager.read("goodwill", where=where, order_by=["report_date DESC"])
        return _set_date_index(df, "report_date")

    def get_repurchase_data(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        where = _add_symbol_where({}, symbol)
        if end_date:
            where["announce_date"] = (None, end_date)
        if start_date:
            where["announce_date"] = (
                (start_date, end_date) if end_date else (start_date, None)
            )
        return self._manager.read(
            "repurchase", where=where, order_by=["announce_date DESC"]
        )

    def get_performance_forecast(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        where = _add_symbol_where({}, symbol)
        if end_date:
            where["announce_date"] = (None, end_date)
        if start_date:
            where["announce_date"] = (
                (start_date, end_date) if end_date else (start_date, None)
            )
        return self._manager.read(
            "performance_forecast", where=where, order_by=["announce_date DESC"]
        )

    def get_performance_express(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        where = _add_symbol_where({}, symbol)
        if end_date:
            where["announce_date"] = (None, end_date)
        if start_date:
            where["announce_date"] = (
                (start_date, end_date) if end_date else (start_date, None)
            )
        return self._manager.read(
            "performance_express", where=where, order_by=["announce_date DESC"]
        )

    def get_institutional_research(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        where = _add_symbol_where({}, symbol)
        if end_date:
            where["survey_date"] = (None, end_date)
        if start_date:
            where["survey_date"] = (
                (start_date, end_date) if end_date else (start_date, None)
            )
        return self._manager.read(
            "institutional_research", where=where, order_by=["survey_date DESC"]
        )

    def get_restricted_release(
        self, symbol: Optional[str] = None, start_date: Optional[str] = None, end_date: Optional[str] = None
    ) -> pd.DataFrame:
        where: dict = {}
        if symbol:
            where["symbol"] = symbol
        if end_date:
            where["release_date"] = (None, end_date)
        if start_date:
            where["release_date"] = (
                (start_date, end_date) if end_date else (start_date, None)
            )
        return self._manager.read(
            "restricted_release", where=where, order_by=["release_date DESC"]
        )

    def get_concept_list(self) -> pd.DataFrame:
        return self._manager.read("concept_list")

    def get_concept_constituents(self, concept_code: str) -> pd.DataFrame:
        return self._manager.read(
            "concept_member", where={"concept_code": concept_code}
        )

    def get_stock_industry(self, symbol: str) -> Dict:
        where = _add_symbol_where({}, symbol)
        df = self._manager.read("industry", where=where)
        if df.empty:
            return {}
        row = df.iloc[0]
        return {
            "industry": row.get("industry_l1", ""),
            "industry_l2": row.get("industry_l2", ""),
            "industry_l3": row.get("industry_l3", ""),
        }

    def get_name_history(self, symbol: str) -> pd.DataFrame:
        where = _add_symbol_where({}, symbol)
        return self._manager.read(
            "name_history", where=where, order_by=["effective_date DESC"]
        )

    def get_top_shareholders(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        where = _add_symbol_where({}, symbol)
        if end_date:
            where["report_date"] = (None, end_date)
        if start_date:
            where["report_date"] = (
                (start_date, end_date) if end_date else (start_date, None)
            )
        df = self._manager.read(
            "top_shareholders", where=where, order_by=["report_date DESC"]
        )
        if not df.empty:
            df = df.drop_duplicates(
                subset=["symbol", "report_date", "rank"], keep="last"
            )
        return df

    def get_top10_float_shareholders(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        where = _add_symbol_where({}, symbol)
        if end_date:
            where["report_date"] = (None, end_date)
        if start_date:
            where["report_date"] = (
                (start_date, end_date) if end_date else (start_date, None)
            )
        df = self._manager.read(
            "top_shareholders", where=where, order_by=["report_date DESC"]
        )
        if not df.empty:
            df = df[df["rank"] <= 10]
        return df

    def get_institution_holdings(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        where = _add_symbol_where({}, symbol)
        if end_date:
            where["report_date"] = (None, end_date)
        if start_date:
            where["report_date"] = (
                (start_date, end_date) if end_date else (start_date, None)
            )
        return self._manager.read(
            "institution_holdings", where=where, order_by=["report_date DESC"]
        )

    def get_shareholder_changes(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        where = _add_symbol_where({}, symbol)
        if end_date:
            where["announce_date"] = (None, end_date)
        if start_date:
            where["announce_date"] = (
                (start_date, end_date) if end_date else (start_date, None)
            )
        return self._manager.read(
            "shareholder_changes", where=where, order_by=["announce_date DESC"]
        )

    def get_st_stocks(self) -> List[str]:
        df = self._manager.read("st_history")
        if df.empty:
            return []
        return df[df["is_st"]]["symbol"].unique().tolist()

    def get_etf_list(self) -> pd.DataFrame:
        raise NotImplementedError("ETF data not stored yet")

    def get_etf_hist(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        raise NotImplementedError("ETF data not stored yet")

    def get_fund_nav(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        raise NotImplementedError("Fund nav data not stored yet")

    def get_convert_bond_list(self) -> pd.DataFrame:
        raise NotImplementedError("Convertible bond data not stored yet")

    def get_convert_bond_hist(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        raise NotImplementedError("Convertible bond data not stored yet")

    def get_fund_portfolio(self, fund_code: str) -> pd.DataFrame:
        raise NotImplementedError("Fund portfolio data not stored yet")

    def get_lof_list(self) -> pd.DataFrame:
        raise NotImplementedError("LOF data not stored yet")

    def get_cpi_data(
        self, start_date: Optional[str] = None, end_date: Optional[str] = None
    ) -> pd.DataFrame:
        return self.get_macro_indicator("cpi", start_date, end_date)

    def get_ppi_data(
        self, start_date: Optional[str] = None, end_date: Optional[str] = None
    ) -> pd.DataFrame:
        return self.get_macro_indicator("ppi", start_date, end_date)

    def get_pmi_index(
        self, start_date: Optional[str] = None, end_date: Optional[str] = None
    ) -> pd.DataFrame:
        return self.get_macro_indicator("pmi", start_date, end_date)

    def get_m2_supply(
        self, start_date: Optional[str] = None, end_date: Optional[str] = None
    ) -> pd.DataFrame:
        return self.get_macro_indicator("m2", start_date, end_date)

    def get_gdp(
        self, start_date: Optional[str] = None, end_date: Optional[str] = None
    ) -> pd.DataFrame:
        return self.get_macro_indicator("gdp", start_date, end_date)

    def get_gold_price(
        self, start_date: Optional[str] = None, end_date: Optional[str] = None
    ) -> pd.DataFrame:
        return self.get_macro_indicator("gold", start_date, end_date)

    def get_crude_oil(
        self, start_date: Optional[str] = None, end_date: Optional[str] = None
    ) -> pd.DataFrame:
        return self.get_macro_indicator("crude_oil", start_date, end_date)

    def get_shibor_rate(
        self, start_date: Optional[str] = None, end_date: Optional[str] = None
    ) -> pd.DataFrame:
        return self.get_macro_indicator("shibor", start_date, end_date)

    def get_social_financing(
        self, start_date: Optional[str] = None, end_date: Optional[str] = None
    ) -> pd.DataFrame:
        return self.get_macro_indicator("social_financing", start_date, end_date)

    def get_foreign_trade(
        self, start_date: Optional[str] = None, end_date: Optional[str] = None
    ) -> pd.DataFrame:
        return self.get_macro_indicator("foreign_trade", start_date, end_date)

    def get_currency_exchange_rate(
        self, start_date: Optional[str] = None, end_date: Optional[str] = None
    ) -> pd.DataFrame:
        return self.get_macro_indicator("usd_cny", start_date, end_date)

    def get_macro_series(
        self,
        indicators: List[str],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        frames = []
        for ind in indicators:
            df = self.get_macro_indicator(ind, start_date, end_date)
            if not df.empty:
                df = df.rename(columns={"value": ind})
                frames.append(df[[ind]])
        if frames:
            result = pd.concat(frames, axis=1, join="outer")
            return result.sort_index()
        return pd.DataFrame()

    def is_available(self) -> bool:
        return True

    def get_below_net_asset_stat(self) -> pd.DataFrame:
        return pd.DataFrame()

    def get_dividend_plan(self, symbol=None, year=None) -> pd.DataFrame:
        return pd.DataFrame()

    def get_esg_rating(self, source: str = "sina") -> pd.DataFrame:
        return pd.DataFrame()

    def get_management_holdings(self, symbol) -> pd.DataFrame:
        return pd.DataFrame()

    def get_market_anomalies(self) -> pd.DataFrame:
        return pd.DataFrame()

    def get_new_high_low_stat(self) -> pd.DataFrame:
        return pd.DataFrame()

    def get_peer_comparison(self, symbol, comparison_type="growth") -> pd.DataFrame:
        return pd.DataFrame()

    def get_share_structure(self, symbol) -> pd.DataFrame:
        return pd.DataFrame()

    def get_stock_comment(self, symbol) -> pd.DataFrame:
        return pd.DataFrame()

    def get_stock_hot_rank(self) -> pd.DataFrame:
        return pd.DataFrame()

    def get_technical_ranking(self, symbol) -> pd.DataFrame:
        return pd.DataFrame()
