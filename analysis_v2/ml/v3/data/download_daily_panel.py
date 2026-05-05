"""
v3 天级面板数据下载脚本

从 OSS 下载天级因子 CSV，与 DuckDB 行情合并，存为 parquet。

目录结构（与 v2 共用）：
    data/factors/{year}/factors_YYYYMMDD.parquet

每个 parquet 文件包含：
    - 因子列（来自 OSS）
    - 行情列：open/high/low/close/volume/amount/turnover/name（来自 DuckDB）
    - 衍生列：is_st/is_suspended/is_limit/risk_flag/future_return_1d

用法：
    cd autoresearch_ml_joinquant_factor_v2
    python3 v3/data/download_daily_panel.py --start 2024-01-01 --end 2026-04-21
    python3 v3/data/download_daily_panel.py --start 2024-01-01 --end 2024-12-31 --workers 4
    python3 v3/data/download_daily_panel.py --check          # 只检查已有文件
"""
from __future__ import annotations

import argparse
import io
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("download_daily_panel")

# ── 配置 ──────────────────────────────────────────────────────────────────────
DUCKDB_PATH  = "/Users/yuping/Downloads/git/timesfm-cn-forecast-clean/data/market.duckdb"
OSS_PREFIX   = "uploads/"
LOCAL_DIR    = "data_cache/ml_data/factors"   # 与 v2 共用


# ── 代码转换 ──────────────────────────────────────────────────────────────────

def jq_to_db(code: str) -> str:
    if "." not in code:
        return code
    c, ex = code.split(".", 1)
    return {"XSHG": f"sh{c}", "XSHE": f"sz{c}", "XBSE": f"bj{c}"}.get(ex, code)


# ── DuckDB 行情缓存（按日期批量读取，避免每天单独连接）────────────────────────

class MarketCache:
    """批量从 DuckDB 读取行情，缓存到内存，按日期查询。"""

    def __init__(self, start: str, end: str, duckdb_path: str = DUCKDB_PATH):
        import duckdb
        logger.info("从 DuckDB 加载行情：%s ~ %s", start, end)
        conn = duckdb.connect(duckdb_path, read_only=True)
        df = conn.execute(f"""
            SELECT date, symbol, name, open, high, low, close,
                   volume, amount, outstanding_share, turnover, adjust
            FROM daily_data
            WHERE date >= '{start}' AND date <= '{end}'
            ORDER BY date, symbol
        """).df()
        conn.close()

        df["date"] = pd.to_datetime(df["date"]).dt.date
        # 按日期分组存储
        self._cache: dict[str, pd.DataFrame] = {}
        for date, group in df.groupby("date"):
            self._cache[str(date)] = group.reset_index(drop=True)

        logger.info("行情缓存完成：%d 个交易日，%d 支股票",
                    len(self._cache), df["symbol"].nunique())

    def get(self, date_str: str) -> pd.DataFrame | None:
        """date_str: 'YYYY-MM-DD'"""
        return self._cache.get(date_str)

    @property
    def trading_dates(self) -> list[str]:
        return sorted(self._cache.keys())


# ── 单日处理 ──────────────────────────────────────────────────────────────────

def process_one_day(
    date_str: str,
    market_cache: MarketCache,
    bucket,
    out_dir: Path,
    overwrite: bool = False,
) -> tuple[str, str]:
    """
    下载单日因子 CSV，与行情合并，存为 parquet。

    返回 (date_str, status)，status: 'ok' | 'skip' | 'no_market' | 'no_oss' | 'error'
    """
    date_compact = date_str.replace("-", "")
    year = date_str[:4]
    out_path = out_dir / year / f"factors_{date_compact}.parquet"

    # 跳过已存在且非空的文件
    if not overwrite and out_path.exists() and out_path.stat().st_size > 1000:
        return date_str, "skip"

    # 1. 获取行情
    market_df = market_cache.get(date_str)
    if market_df is None or market_df.empty:
        return date_str, "no_market"

    # 2. 从 OSS 下载因子
    oss_path = f"{OSS_PREFIX}{year}/factors_{date_compact}_all.csv"
    try:
        obj = bucket.get_object(oss_path)
        factor_df = pd.read_csv(io.StringIO(obj.read().decode("utf-8")), low_memory=False)
    except Exception as e:
        logger.debug("OSS 下载失败 %s: %s", oss_path, e)
        return date_str, "no_oss"

    # 3. 标准化因子列名
    if "Unnamed: 0" in factor_df.columns:
        factor_df = factor_df.rename(columns={"Unnamed: 0": "instrument"})
    elif factor_df.columns[0] != "instrument":
        factor_df = factor_df.rename(columns={factor_df.columns[0]: "instrument"})

    # 去掉因子文件里的 date 列（用文件名日期）
    factor_df = factor_df.drop(columns=["date"], errors="ignore")

    # 4. 行情列名标准化，添加 instrument（聚宽格式）
    market_df = market_df.copy()
    market_df["instrument"] = market_df["symbol"].apply(
        lambda s: f"{s[2:]}.XSHG" if s.startswith("sh")
        else (f"{s[2:]}.XSHE" if s.startswith("sz")
              else (f"{s[2:]}.XBSE" if s.startswith("bj") else s))
    )

    # 5. 合并
    panel = factor_df.merge(
        market_df[["instrument", "name", "open", "high", "low", "close",
                   "volume", "amount", "turnover"]],
        on="instrument",
        how="left",
    )

    # 6. 衍生字段
    panel["trade_date"] = pd.Timestamp(date_str)
    panel["is_st"]        = panel["name"].str.contains("ST", na=False).astype("int8")
    panel["is_suspended"] = (panel["volume"].fillna(0) == 0).astype("int8")
def process_one_day(
    date_str: str,
    market_cache: MarketCache,
    bucket,
    out_dir: Path,
    overwrite: bool = False,
) -> tuple[str, str]:
    """
    下载单日因子 CSV，与 DuckDB 行情合并，存为 CSV（方便查看）。

    DuckDB 字段：open, high, low, close, volume, amount, outstanding_share, turnover, name, adjust
    OSS 因子字段：circulating_market_cap, market_cap, price_no_fq + 260 个因子列
    衍生字段：is_st, is_suspended, is_limit, risk_flag, future_return_1d

    返回 (date_str, status)，status: 'ok' | 'skip' | 'no_market' | 'no_oss' | 'error'
    """
    date_compact = date_str.replace("-", "")
    year = date_str[:4]
    out_path = out_dir / year / f"factors_{date_compact}.csv"

    # 跳过已存在且非空的文件
    if not overwrite and out_path.exists() and out_path.stat().st_size > 1000:
        return date_str, "skip"

    # 1. 获取行情
    market_df = market_cache.get(date_str)
    if market_df is None or market_df.empty:
        return date_str, "no_market"

    # 2. 从 OSS 下载因子
    oss_path = f"{OSS_PREFIX}{year}/factors_{date_compact}_all.csv"
    try:
        obj = bucket.get_object(oss_path)
        factor_df = pd.read_csv(io.StringIO(obj.read().decode("utf-8")), low_memory=False)
    except Exception as e:
        logger.debug("OSS 下载失败 %s: %s", oss_path, e)
        return date_str, "no_oss"

    # 3. 标准化因子列名
    if "Unnamed: 0" in factor_df.columns:
        factor_df = factor_df.rename(columns={"Unnamed: 0": "instrument"})
    elif factor_df.columns[0] != "instrument":
        factor_df = factor_df.rename(columns={factor_df.columns[0]: "instrument"})

    # 去掉因子文件里的 date 列（用文件名日期）
    factor_df = factor_df.drop(columns=["date"], errors="ignore")

    # 4. 行情：添加 instrument（聚宽格式），取 DuckDB 所有字段
    market_df = market_df.copy()
    market_df["instrument"] = market_df["symbol"].apply(
        lambda s: f"{s[2:]}.XSHG" if s.startswith("sh")
        else (f"{s[2:]}.XSHE" if s.startswith("sz")
              else (f"{s[2:]}.XBSE" if s.startswith("bj") else s))
    )

    # 5. 合并（因子文件为主，左连接 DuckDB 行情所有字段）
    market_cols = ["instrument", "name", "open", "high", "low", "close",
                   "volume", "amount", "outstanding_share", "turnover", "adjust"]
    panel = factor_df.merge(
        market_df[market_cols],
        on="instrument",
        how="left",
    )

    # 6. 衍生字段
    panel["trade_date"]   = date_str
    panel["is_st"]        = panel["name"].str.contains("ST", na=False).astype("int8")
    panel["is_suspended"] = (panel["volume"].fillna(0) == 0).astype("int8")
    panel["is_limit"]     = (
        (panel["high"] == panel["low"]) & (panel["is_suspended"] == 0)
    ).astype("int8")
    panel["risk_flag"]    = (
        (panel["is_st"] == 1) | (panel["is_suspended"] == 1) | (panel["is_limit"] == 1)
    ).astype("int8")
    panel["future_return_1d"] = np.nan  # 由 add_future_returns() 补充

    # 7. 列顺序：标识列在前，因子列在后
    id_cols = ["instrument", "trade_date", "name",
               "open", "high", "low", "close", "volume", "amount",
               "outstanding_share", "turnover", "adjust",
               "circulating_market_cap", "market_cap", "price_no_fq",
               "is_st", "is_suspended", "is_limit", "risk_flag", "future_return_1d"]
    id_cols_present  = [c for c in id_cols if c in panel.columns]
    factor_only_cols = [c for c in panel.columns if c not in id_cols]
    panel = panel[id_cols_present + factor_only_cols]

    # 8. 保存为 CSV（方便查看，正式版本换回 parquet）
    out_path.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(out_path, index=False, encoding="utf-8-sig")

    return date_str, "ok"


# ── 批量下载 ──────────────────────────────────────────────────────────────────

def download_range(
    start: str,
    end: str,
    workers: int = 4,
    overwrite: bool = False,
    out_dir: str = LOCAL_DIR,
) -> dict[str, int]:
    """批量下载指定日期范围的天级面板数据。"""
    from analysis_v2.ml.v3.common.oss_client import get_bucket
    
    oss_bucket = get_bucket()
    out_path = Path(out_dir)
    cache = MarketCache(start, end, DUCKDB_PATH)
    trading_dates = cache.trading_dates

    logger.info("待处理交易日：%d 天（%s ~ %s）", len(trading_dates), start, end)

    stats = {"ok": 0, "skip": 0, "no_market": 0, "no_oss": 0, "error": 0}
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(process_one_day, d, cache, oss_bucket, out_path, overwrite): d
            for d in trading_dates
        }
        for i, future in enumerate(as_completed(futures), 1):
            date_str = futures[future]
            try:
                _, status = future.result()
                stats[status] = stats.get(status, 0) + 1
            except Exception as e:
                logger.error("处理失败 %s: %s", date_str, e)
                stats["error"] += 1

            if i % 50 == 0 or i == len(trading_dates):
                elapsed = time.time() - t0
                rate = i / elapsed
                remaining = (len(trading_dates) - i) / rate if rate > 0 else 0
                logger.info(
                    "进度: %d/%d  ok=%d skip=%d no_oss=%d  %.1f天/s  剩余~%.0fs",
                    i, len(trading_dates),
                    stats["ok"], stats["skip"], stats["no_oss"],
                    rate, remaining,
                )

    logger.info("下载完成：%s  总耗时 %.1fs", stats, time.time() - t0)
    return stats


# ── 补充 future_return_1d（需要跨日数据）────────────────────────────────────

def add_future_returns(
    start: str,
    end: str,
    out_dir: str = LOCAL_DIR,
) -> None:
    """读取已下载的 CSV，补充 future_return_1d（T+1 收益）。"""
    out_path = Path(out_dir)
    start_c, end_c = start.replace("-", ""), end.replace("-", "")
    all_files = sorted(out_path.rglob("factors_*.csv"))
    all_files = [
        f for f in all_files
        if start_c <= f.stem.replace("factors_", "") <= end_c
        and f.stat().st_size > 1000
    ]

    if not all_files:
        logger.warning("未找到 CSV 文件")
        return

    logger.info("补充 future_return_1d：%d 个文件", len(all_files))

    # 只读 instrument + close + trade_date（节省内存）
    close_dfs = []
    for f in all_files:
        try:
            df = pd.read_csv(f, usecols=["trade_date", "instrument", "close"], low_memory=False)
            close_dfs.append(df)
        except Exception:
            pass

    if not close_dfs:
        return

    close_all = pd.concat(close_dfs, ignore_index=True)
    close_all["trade_date"] = pd.to_datetime(close_all["trade_date"])
    close_all = close_all.sort_values(["instrument", "trade_date"])

    close_all["future_return_1d"] = close_all.groupby("instrument")["close"].transform(
        lambda s: s.shift(-1) / s - 1
    )
    close_all.loc[close_all["future_return_1d"].abs() > 0.5, "future_return_1d"] = np.nan

    # (trade_date_str, instrument) → future_return_1d
    ret_map = {
        (str(r.trade_date.date()), r.instrument): r.future_return_1d
        for r in close_all.itertuples(index=False)
    }

    updated = 0
    for f in all_files:
        try:
            df = pd.read_csv(f, low_memory=False)
            df["future_return_1d"] = [
                ret_map.get((str(pd.Timestamp(td).date()), ins), np.nan)
                for td, ins in zip(df["trade_date"], df["instrument"])
            ]
            df.to_csv(f, index=False, encoding="utf-8-sig")
            updated += 1
        except Exception as e:
            logger.warning("更新失败 %s: %s", f, e)

    logger.info("future_return_1d 补充完成：%d 个文件", updated)


# ── 检查已有文件 ──────────────────────────────────────────────────────────────

def check_existing(out_dir: str = LOCAL_DIR) -> None:
    """统计已下载的文件情况。"""
    out_path = Path(out_dir)
    all_files = sorted(out_path.rglob("factors_*.csv"))
    valid = [f for f in all_files if f.stat().st_size > 1000]
    empty = [f for f in all_files if f.stat().st_size <= 1000]

    print(f"\n已下载文件统计（{out_dir}）：")
    print(f"  有效 CSV：{len(valid)}")
    print(f"  空文件：  {len(empty)}")

    if valid:
        dates = sorted(f.stem.replace("factors_", "") for f in valid)
        print(f"  日期范围：{dates[0]} ~ {dates[-1]}")
        from collections import Counter
        by_year = Counter(d[:4] for d in dates)
        for year, cnt in sorted(by_year.items()):
            print(f"    {year}: {cnt} 天")

    if empty:
        print(f"\n  空文件（前10）：{[f.name for f in empty[:10]]}")
        print("  提示：运行 --overwrite 重新下载")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="下载天级因子面板（OSS + DuckDB）")
    p.add_argument("--start",     default="2024-01-01", help="开始日期 YYYY-MM-DD")
    p.add_argument("--end",       default="2026-04-21", help="结束日期 YYYY-MM-DD")
    p.add_argument("--workers",   type=int, default=4,  help="并发下载线程数")
    p.add_argument("--overwrite", action="store_true",  help="覆盖已有文件")
    p.add_argument("--check",     action="store_true",  help="只检查已有文件，不下载")
    p.add_argument("--add-returns", action="store_true", help="只补充 future_return_1d")
    p.add_argument("--out",       default=LOCAL_DIR,    help="本地输出目录")
    args = p.parse_args()

    if args.check:
        check_existing(args.out)
        return

    if args.add_returns:
        add_future_returns(args.start, args.end, args.out)
        return

    print(f"\n天级面板下载")
    print(f"  日期范围：{args.start} ~ {args.end}")
    print(f"  并发线程：{args.workers}")
    print(f"  输出目录：{args.out}")
    print(f"  覆盖模式：{args.overwrite}")
    print()

    stats = download_range(
        start=args.start,
        end=args.end,
        workers=args.workers,
        overwrite=args.overwrite,
        out_dir=args.out,
    )

    print(f"\n下载结果：")
    print(f"  成功：{stats.get('ok', 0)}")
    print(f"  跳过：{stats.get('skip', 0)}")
    print(f"  无行情：{stats.get('no_market', 0)}")
    print(f"  无OSS：{stats.get('no_oss', 0)}")
    print(f"  错误：{stats.get('error', 0)}")

    if stats.get("ok", 0) > 0:
        print(f"\n补充 future_return_1d...")
        add_future_returns(args.start, args.end, args.out)

    check_existing(args.out)


if __name__ == "__main__":
    main()
