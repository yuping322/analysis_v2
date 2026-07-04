"""数据更新器：从 akshare / tushare 下载 A 股数据并写入 LevelDB。

闭源版从 http://gu.123128.xyz:2082 下载；开源复刻版使用公开数据源。
"""
from __future__ import annotations

import argparse
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from stockdb._core import DEFAULT_DB_PATH, normalize_code
from stockdb.storage import init

logger = logging.getLogger(__name__)


def _today_int() -> int:
    return int(datetime.now().strftime("%Y%m%d"))


def _int_to_str(date_int: int | str) -> str:
    s = str(date_int)
    if len(s) == 8:
        return f"{s[:4]}-{s[4:6]}-{s[6:]}"
    return s


def fetch_daily_akshare(
    symbol: str,
    start: int | str,
    end: int | str,
    adjust: str = "qfq",
) -> list[dict[str, Any]]:
    """使用 akshare 拉取日线。"""
    import akshare as ak

    df = ak.stock_zh_a_hist(
        symbol=normalize_code(symbol),
        period="daily",
        start_date=str(start).replace("-", ""),
        end_date=str(end).replace("-", ""),
        adjust=adjust,
    )
    if df is None or df.empty:
        return []

    column_map = {
        "日期": "date",
        "股票代码": "code",
        "开盘": "open",
        "收盘": "close",
        "最高": "high",
        "最低": "low",
        "成交量": "volume",
        "成交额": "amount",
        "振幅": "amplitude",
        "涨跌幅": "pct_chg",
        "涨跌额": "change",
        "换手率": "turnover",
    }
    df = df.rename(columns=column_map)
    df["date"] = df["date"].dt.strftime("%Y%m%d")
    df["code"] = df["code"].apply(normalize_code)

    fields = [
        "date",
        "code",
        "name",
        "open",
        "high",
        "low",
        "close",
        "pre_close",
        "volume",
        "amount",
        "amplitude",
        "pct_chg",
        "turnover",
        "vol_ratio",
        "total_share",
        "float_share",
        "total_mv",
        "float_mv",
        "pe_ttm",
        "pb",
        "is_st",
    ]
    return df[[c for c in fields if c in df.columns]].to_dict("records")


def fetch_minute_akshare(
    symbol: str, date: int | str, period: str = "1"
) -> list[dict[str, Any]]:
    """使用 akshare 拉取 1 分钟 K 线。"""
    import akshare as ak

    start = _int_to_str(date)
    df = ak.stock_zh_a_hist_min_em(
        symbol=normalize_code(symbol),
        start_date=start + " 09:30:00",
        end_date=start + " 15:00:00",
        period=period,
        adjust="qfq",
    )
    if df is None or df.empty:
        return []

    column_map = {
        "时间": "date",
        "股票代码": "code",
        "开盘": "open",
        "收盘": "close",
        "最高": "high",
        "最低": "low",
        "成交量": "volume",
        "成交额": "amount",
    }
    df = df.rename(columns=column_map)
    df["date"] = df["date"].dt.strftime("%Y%m%d%H%M%S")
    df["code"] = df["code"].apply(normalize_code)
    return df.to_dict("records")


def fetch_stock_list() -> dict[str, list[str]]:
    """获取全市场股票代码列表（沪深 + ETF）。"""
    import akshare as ak

    out: dict[str, list[str]] = {}
    try:
        df = ak.stock_zh_a_spot_em()
        codes = df["代码"].astype(str).tolist()
        out["0"] = [c for c in codes if c.startswith("0")]
        out["3"] = [c for c in codes if c.startswith("3")]
        out["6"] = [c for c in codes if c.startswith("6")]
        out["8"] = [c for c in codes if c.startswith("8")]
        out["4"] = [c for c in codes if c.startswith("4")]
    except Exception:
        logger.exception("failed to fetch stock list")

    try:
        df_etf = ak.fund_etf_spot_em()
        etf_codes = df_etf["代码"].astype(str).tolist()
        out["1"] = [c for c in etf_codes if c.startswith("1")]
        out["5"] = [c for c in etf_codes if c.startswith("5")]
        out["9"] = [c for c in etf_codes if c.startswith("9")]
    except Exception:
        logger.exception("failed to fetch etf list")

    return out


def compute_fq_factors(daily: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """根据日线 close / pre_close 计算累积复权因子。"""
    if not daily:
        return []
    sorted_data = sorted(daily, key=lambda x: x["date"])
    factors = []
    cum = 1.0
    for i, row in enumerate(sorted_data):
        if i == 0:
            factors.append({"date": row["date"], "code": row["code"], "cum": 1.0})
            continue
        prev_close = sorted_data[i - 1]["close"]
        if prev_close and row["pre_close"] != prev_close:
            ratio = row["pre_close"] / prev_close if prev_close else 1.0
            cum *= ratio
        factors.append({"date": row["date"], "code": row["code"], "cum": cum})
    return factors


class Updater:
    """数据更新器。"""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH):
        self.db = init(db_path)

    def update_codes(self) -> None:
        codes = fetch_stock_list()
        self.db.put("股票代码", codes)
        logger.info("updated stock codes: %d groups", len(codes))

    def update_daily(
        self,
        symbols: list[str],
        start: int | str,
        end: int | str,
        adjust: str = "qfq",
    ) -> None:
        for symbol in symbols:
            symbol = normalize_code(symbol)
            logger.info("updating daily %s %s~%s", symbol, start, end)
            records = fetch_daily_akshare(symbol, start, end, adjust)
            if not records:
                continue
            batch: dict[str, Any] = {}
            for r in records:
                key = f"日k:{r['code']}:{r['date']}"
                batch[key] = r
            self.db.put_many(batch)

            factors = compute_fq_factors(records)
            fq_batch = {
                f"复权:{f['code']}:{f['date']}": f for f in factors
            }
            self.db.put_many(fq_batch)

    def update_minute(
        self,
        symbols: list[str],
        date: int | str,
        period: str = "1",
    ) -> None:
        for symbol in symbols:
            symbol = normalize_code(symbol)
            logger.info("updating minute %s %s", symbol, date)
            records = fetch_minute_akshare(symbol, date, period)
            if not records:
                continue
            batch = {f"分钟k:{r['code']}:{r['date']}": r for r in records}
            self.db.put_many(batch)

    def update_all(
        self,
        symbols: list[str] | None = None,
        start: int | str | None = None,
        end: int | str | None = None,
    ) -> None:
        self.update_codes()
        if symbols is None:
            codes = self.db.get("股票代码") or {}
            symbols = []
            for grp in codes.values():
                symbols.extend(grp)
        if not symbols:
            logger.warning("no symbols to update")
            return
        start = start or "20200101"
        end = end or _today_int()
        self.update_daily(symbols, start, end)


def main() -> None:
    parser = argparse.ArgumentParser(description="StockDB 数据更新器")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="LevelDB 目录")
    parser.add_argument(
        "--symbols",
        help="逗号分隔的股票代码，默认更新全部",
    )
    parser.add_argument(
        "--start",
        default="20200101",
        help="开始日期 YYYYMMDD",
    )
    parser.add_argument(
        "--end",
        default=str(_today_int()),
        help="结束日期 YYYYMMDD",
    )
    parser.add_argument(
        "--minute",
        action="store_true",
        help="同时更新 1 分钟数据（仅 --symbols 指定代码）",
    )
    parser.add_argument(
        "--date",
        default=str(_today_int()),
        help="分钟数据日期 YYYYMMDD",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    updater = Updater(args.db)
    updater.update_codes()

    symbols = None
    if args.symbols:
        symbols = [s.strip() for s in args.symbols.split(",")]

    if args.minute and symbols:
        updater.update_minute(symbols, args.date)
    else:
        updater.update_all(symbols, args.start, args.end)


if __name__ == "__main__":
    main()
