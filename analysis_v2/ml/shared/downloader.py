"""
v2/v3 共用 OSS 因子数据下载器

从 OSS 下载因子 CSV，用本地行情数据（替代 DuckDB）补充价格字段，
同时输出日级（v3）和周级（v2）格式。

用法：
    # 自动模式（推荐）：自动同步行情 + 补最近3个月因子
    python3 -m analysis_v2.ml.shared.downloader daily --all-market

    # 传统模式：指定起止日期
    python3 -m analysis_v2.ml.shared.downloader daily  2024-01-01 2024-12-31
    python3 -m analysis_v2.ml.shared.downloader weekly 2024-01-01 2026-04-30
    python3 -m analysis_v2.ml.shared.downloader daily  2024-01-01 2024-12-31 --overwrite
    python3 -m analysis_v2.ml.shared.downloader daily  2024-01-01 2026-12-31 \\
        --all-market
    python3 -m analysis_v2.ml.shared.downloader daily  2024-01-01 2026-12-31 \\
        --all-market --overwrite
"""

from __future__ import annotations

import logging
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from analysis_v2.core.config import CACHE_DIR, ALL_SYMBOLS_FILE
from analysis_v2.ml.v2.data_download.download_oss import download_file
from analysis_v2.ml.v3.data.local_market_store import LocalMarketStore
from analysis_v2.core.schemas.daily import STOCK_DAILY
from analysis_v2.core.store.normalize import normalize_for_storage

logger = logging.getLogger(__name__)

# ── 路径配置 ──────────────────────────────────────────────────────────────────

OSS_PREFIX = "uploads/"
OSS_PREFIX_ALL = "uploads_all/"
OUTPUT_DIR_DAILY = str(CACHE_DIR / "ml_data" / "factors")
OUTPUT_DIR_DAILY_ALL = str(CACHE_DIR / "ml_data" / "factors_all")
OUTPUT_DIR_WEEKLY = str(CACHE_DIR / "ml_data" / "factors_weekly")
OUTPUT_DIR_WEEKLY_ALL = str(CACHE_DIR / "ml_data" / "factors_weekly_all")
MARKET_DATA_DIR = str(CACHE_DIR / "market_data" / "daily" / "stock_daily")


# ── 日级下载 ──────────────────────────────────────────────────────────────────


def download_daily(
    start_date: str,
    end_date: str,
    overwrite: bool = False,
    oss_prefix: str = OSS_PREFIX,
    out_dir: str = OUTPUT_DIR_DAILY,
) -> dict[str, int]:
    """下载日级因子数据并补充行情。

    Args:
        start_date: 开始日期 YYYY-MM-DD
        end_date: 结束日期 YYYY-MM-DD
        overwrite: 是否覆盖已有文件
        oss_prefix: OSS 前缀
        out_dir: 本地输出目录

    Returns:
        统计 {ok, skip, no_oss, error}
    """
    logger.info("=" * 60)
    logger.info("下载日级因子数据: %s ~ %s", start_date, end_date)
    logger.info("输出目录: %s", out_dir)
    logger.info("=" * 60)

    # 加载本地行情
    logger.info("加载本地行情...")
    store = LocalMarketStore(start_date, end_date)
    logger.info("交易日: %d 天", len(store.trading_dates))

    out_path = Path(out_dir)
    stats = {"ok": 0, "skip": 0, "no_oss": 0, "error": 0}

    for date_str in store.trading_dates:
        dt = datetime.strptime(date_str, "%Y-%m-%d")
        year = str(dt.year)
        date_compact = dt.strftime("%Y%m%d")
        filename = f"factors_{date_compact}_all.csv"
        oss_path = f"{oss_prefix}{year}/{filename}"

        local_fp = out_path / year / f"factors_{date_compact}.csv"

        # 跳过已存在
        if not overwrite and local_fp.exists() and local_fp.stat().st_size > 1000:
            stats["skip"] += 1
            continue

        # 从 OSS 下载因子文件
        temp_path = out_path / "temp" / filename
        temp_path.parent.mkdir(parents=True, exist_ok=True)

        if not download_file(oss_path, str(temp_path)):
            stats["no_oss"] += 1
            logger.debug("  [%s] OSS 文件不存在: %s", date_str, oss_path)
            continue

        try:
            factor_df = pd.read_csv(temp_path)

            # 标准化列名
            if factor_df.columns[0] == "Unnamed: 0" or factor_df.columns[0] == "":
                factor_df = factor_df.rename(
                    columns={factor_df.columns[0]: "instrument"}
                )
            instrument_col = factor_df.columns[0]
            if instrument_col != "instrument":
                factor_df = factor_df.rename(columns={instrument_col: "instrument"})

            # 去掉文件内的 date 列
            factor_df = factor_df.drop(columns=["date"], errors="ignore")

            # 获取行情
            market_df = store.get(date_str)
            if market_df is None:
                logger.warning("  [%s] 本地无行情", date_str)
                stats["skip"] += 1
                temp_path.unlink()
                continue

            # 合并
            merge_cols = ["instrument"]
            market_cols = [
                c
                for c in [
                    "instrument",
                    "close",
                    "volume",
                    "open",
                    "high",
                    "low",
                    "amount",
                ]
                if c in market_df.columns
            ]
            panel = factor_df.merge(market_df[market_cols], on=merge_cols, how="left")

            # 衍生字段
            panel["trade_date"] = date_str
            panel["is_st"] = 0
            panel["is_suspended"] = (
                panel.get("volume", pd.Series(0)).fillna(0) == 0
            ).astype("int8")
            panel["is_limit"] = (
                (panel.get("high", 0) == panel.get("low", 0))
                & (panel["is_suspended"] == 0)
            ).astype("int8")
            panel["risk_flag"] = (
                (panel["is_st"] == 1)
                | (panel["is_suspended"] == 1)
                | (panel["is_limit"] == 1)
            ).astype("int8")
            panel["future_return_1d"] = None

            # 列排序
            id_cols = [
                "instrument",
                "trade_date",
                "close",
                "volume",
                "is_suspended",
                "is_st",
                "risk_flag",
                "future_return_1d",
            ]
            factor_cols_in = [
                c for c in panel.columns if c not in id_cols and c != "instrument"
            ]
            panel = panel[id_cols + factor_cols_in]

            # 保存
            local_fp.parent.mkdir(parents=True, exist_ok=True)
            panel.to_csv(local_fp, index=False)
            stats["ok"] += 1

            if stats["ok"] % 50 == 0:
                logger.info("  进度: %s, ok=%d", date_str, stats["ok"])

        except Exception as e:
            logger.error("  [%s] 处理失败: %s", date_str, e)
            stats["error"] += 1
        finally:
            if temp_path.exists():
                temp_path.unlink()

    # 补充 future_return_1d
    _add_future_returns(start_date, end_date, out_dir)

    logger.info("日级下载完成: %s", stats)
    return stats


# ── 周级下载 ──────────────────────────────────────────────────────────────────


def download_weekly(
    start_date: str,
    end_date: str,
    overwrite: bool = False,
    oss_prefix: str = OSS_PREFIX,
    out_dir: str = OUTPUT_DIR_WEEKLY,
) -> dict[str, int]:
    """下载周级因子数据并计算周收益率 pchg。

    每周一为因子日期，pchg = 下周最后交易日收盘 / 本周最后交易日收盘 - 1。

    Args:
        start_date: 开始日期 YYYY-MM-DD
        end_date: 结束日期 YYYY-MM-DD
        overwrite: 是否覆盖
        oss_prefix: OSS 前缀
        out_dir: 本地输出目录

    Returns:
        统计 {ok, skip, no_oss, error}
    """
    logger.info("=" * 60)
    logger.info("下载周级因子数据: %s ~ %s", start_date, end_date)
    logger.info("输出目录: %s", out_dir)
    logger.info("=" * 60)

    store = LocalMarketStore(start_date, end_date)
    logger.info("交易日: %d 天", len(store.trading_dates))

    out_path = Path(out_dir)

    # 找到第一个周一
    start_dt = datetime.strptime(start_date, "%Y-%m-%d")
    if start_dt.weekday() != 0:
        start_dt += timedelta(days=(7 - start_dt.weekday()) % 7)
    end_dt = datetime.strptime(end_date, "%Y-%m-%d")

    stats = {"ok": 0, "skip": 0, "no_oss": 0, "error": 0}
    current_monday = start_dt

    while current_monday <= end_dt:
        next_monday = current_monday + timedelta(days=7)
        monday_compact = current_monday.strftime("%Y%m%d")
        monday_dash = current_monday.strftime("%Y-%m-%d")
        year = str(current_monday.year)
        filename = f"factors_{monday_compact}_all.csv"
        oss_path = f"{oss_prefix}{year}/{filename}"

        local_fp = out_path / f"factors_{monday_compact}_all.csv"

        # 跳过已有
        if not overwrite and local_fp.exists() and local_fp.stat().st_size > 1000:
            stats["skip"] += 1
            current_monday = next_monday
            continue

        # 本周最后交易日
        last_this_week = store.get_last_trading_day(monday_dash)
        if not last_this_week:
            logger.debug("  [%s] 无本周交易日", monday_dash)
            stats["skip"] += 1
            current_monday = next_monday
            continue

        # 下周最后交易日
        next_monday_dash = next_monday.strftime("%Y-%m-%d")
        last_next_week = store.get_last_trading_day(next_monday_dash)
        if not last_next_week:
            logger.debug("  [%s] 无下周交易日", next_monday_dash)
            stats["skip"] += 1
            current_monday = next_monday
            continue

        # 下载 OSS
        temp_path = out_path / "temp" / filename
        temp_path.parent.mkdir(parents=True, exist_ok=True)

        if not download_file(oss_path, str(temp_path)):
            stats["no_oss"] += 1
            current_monday = next_monday
            continue

        try:
            df = pd.read_csv(temp_path)

            # 标准化列名（v2 期望 stock_id）
            if df.columns[0] == "Unnamed: 0" or df.columns[0] == "":
                df = df.rename(columns={df.columns[0]: "stock_id"})
            instrument_col = df.columns[0]
            if instrument_col != "stock_id":
                df = df.rename(columns={instrument_col: "stock_id"})

            df = df.drop(columns=["date"], errors="ignore")

            # 获取价格
            price_this = store.get_price_dict(last_this_week, symbol_format="jq")
            price_next = store.get_price_dict(last_next_week, symbol_format="jq")

            if price_this and price_next:
                df["close_this_week"] = df["stock_id"].apply(
                    lambda x: price_this.get(x, {}).get("close")
                )
                df["close_next_week"] = df["stock_id"].apply(
                    lambda x: price_next.get(x, {}).get("close")
                )

                def calc_pchg(row):
                    p1, p2 = row["close_this_week"], row["close_next_week"]
                    if p1 is None or p2 is None or p1 <= 0 or p2 <= 0:
                        return None
                    return (p2 / p1) - 1

                df["pchg"] = df.apply(calc_pchg, axis=1)

                # 行情字段
                df["stock_name"] = df["stock_id"].apply(
                    lambda x: price_this.get(x, {}).get("name")
                )
                for col in ["open", "high", "low", "close", "volume", "amount"]:
                    df[col] = df["stock_id"].apply(
                        lambda x, c=col: price_this.get(x, {}).get(c)
                    )

                df = df.drop(columns=["close_this_week", "close_next_week"])
                df["date"] = monday_dash

                # 列排序（v2 期望 stock_id 为首列）
                base_cols = [
                    "stock_id",
                    "stock_name",
                    "date",
                    "pchg",
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                    "amount",
                ]
                other_cols = [c for c in df.columns if c not in base_cols]
                df = df[base_cols + other_cols]

                out_path.mkdir(parents=True, exist_ok=True)
                df.to_csv(local_fp, index=False)

                valid_pchg = df["pchg"].notna().sum()
                logger.info(
                    "  [%s] ok, 股票=%d, pchg有效=%d", monday_dash, len(df), valid_pchg
                )
                stats["ok"] += 1
            else:
                logger.warning("  [%s] 无价格数据", monday_dash)
                stats["skip"] += 1

        except Exception as e:
            logger.error("  [%s] 处理失败: %s", monday_dash, e)
            stats["error"] += 1
        finally:
            if temp_path.exists():
                temp_path.unlink()

        current_monday = next_monday

    logger.info("周级下载完成: %s", stats)
    return stats


# ── 补充 future_return_1d ────────────────────────────────────────────────────


def _add_future_returns(start: str, end: str, out_dir: str) -> None:
    """对已下载的日级 CSV 补充 future_return_1d (T+1 收益)。"""
    out_path = Path(out_dir)
    start_c = start.replace("-", "")
    end_c = end.replace("-", "")
    files = sorted(out_path.rglob("factors_*.csv"))
    files = [
        f
        for f in files
        if start_c <= f.stem.replace("factors_", "") <= end_c
        and f.stat().st_size > 1000
    ]

    if not files:
        return

    logger.info("补充 future_return_1d: %d 个文件", len(files))

    close_data = []
    for f in files:
        try:
            df = pd.read_csv(
                f, usecols=["trade_date", "instrument", "close"], low_memory=False
            )
            close_data.append(df)
        except Exception:
            pass

    if not close_data:
        return

    close_all = pd.concat(close_data, ignore_index=True)
    close_all["trade_date"] = pd.to_datetime(close_all["trade_date"])
    close_all = close_all.sort_values(["instrument", "trade_date"])
    close_all["future_return_1d"] = close_all.groupby("instrument")["close"].transform(
        lambda s: s.shift(-1) / s - 1
    )
    close_all.loc[close_all["future_return_1d"].abs() > 0.5, "future_return_1d"] = None

    ret_map = {
        (str(r.trade_date.date()), r.instrument): r.future_return_1d
        for r in close_all.itertuples(index=False)
    }

    updated = 0
    for f in files:
        try:
            df = pd.read_csv(f, low_memory=False)
            df["future_return_1d"] = df.apply(
                lambda r: ret_map.get(
                    (str(pd.Timestamp(r["trade_date"]).date()), r["instrument"])
                ),
                axis=1,
            )
            df.to_csv(f, index=False)
            updated += 1
        except Exception as e:
            logger.warning("更新失败 %s: %s", f, e)

    logger.info("future_return_1d 补充完成: %d 个文件", updated)


# ── 自动检测日期范围 ──────────────────────────────────────────────────────────


def _auto_detect_range(out_dir: str) -> tuple[str, str]:
    """自动检测日期范围：从已有因子文件推算，至少覆盖最近90天。"""
    today = datetime.now().strftime("%Y-%m-%d")
    min_start = (datetime.now() - timedelta(days=90)).strftime("%Y-%m-%d")

    out_path = Path(out_dir)
    latest_dt: datetime | None = None
    for f in sorted(out_path.rglob("factors_*.csv")):
        if f.stat().st_size > 1000:
            date_str = f.stem.replace("factors_", "")
            try:
                dt = datetime.strptime(date_str, "%Y%m%d")
                if latest_dt is None or dt > latest_dt:
                    latest_dt = dt
            except ValueError:
                continue

    if latest_dt:
        next_day = latest_dt + timedelta(days=1)
        start = next_day.strftime("%Y-%m-%d")
        start = max(start, min_start)
    else:
        start = min_start

    return (start, today)


def _sync_stock_daily(start_date: str, end_date: str) -> None:
    """同步 stock_daily 行情数据（直接使用 akshare Tencent API，绕过 router）。"""
    start_dt = datetime.strptime(start_date, "%Y-%m-%d")
    end_dt = datetime.strptime(end_date, "%Y-%m-%d")

    # 检测需要同步的日期（跳过已有有效数据的日期）
    market_data_dir = Path(MARKET_DATA_DIR)
    dates_to_sync: list[str] = []
    d = start_dt
    while d <= end_dt:
        date_str = d.strftime("%Y-%m-%d")
        parquet_path = market_data_dir / f"date={date_str}" / "data.parquet"
        if parquet_path.exists():
            try:
                row_count = len(pd.read_parquet(parquet_path, columns=["symbol"]))
                if row_count >= 100:
                    logger.debug("  [%s] 已有有效行情 (%d 行), 跳过", date_str, row_count)
                    d += timedelta(days=1)
                    continue
            except Exception:
                pass
        dates_to_sync.append(date_str)
        d += timedelta(days=1)

    if not dates_to_sync:
        logger.info("所有日期已有有效行情数据, 跳过同步")
        return

    logger.info(
        "同步 stock_daily 行情: %s ~ %s (%d 天待同步)",
        dates_to_sync[0], dates_to_sync[-1], len(dates_to_sync),
    )

    # 快速探测：检查 Tencent 在待同步日期范围内是否有数据
    import akshare as ak
    test_df = ak.stock_zh_a_hist_tx(
        symbol="sz000001",
        start_date=dates_to_sync[0].replace("-", ""),
        end_date=dates_to_sync[-1].replace("-", ""),
        adjust="qfq",
    )
    if test_df is None or test_df.empty:
        logger.info("Tencent 在 %s~%s 范围内无数据, 跳过同步", dates_to_sync[0], dates_to_sync[-1])
        return
    # 确定实际有数据的日期
    available_dates: set[str] = set()
    for d_str in pd.to_datetime(test_df["date"]).dt.strftime("%Y-%m-%d"):
        available_dates.add(d_str)
    dates_to_sync = [d for d in dates_to_sync if d in available_dates]
    if not dates_to_sync:
        logger.info("待同步日期均无 Tencent 数据, 跳过同步")
        return
    logger.info("实际有数据的日期: %d 天", len(dates_to_sync))

    # 抑制 akshare tqdm 进度条
    import os
    os.environ["TQDM_DISABLE"] = "1"

    # 获取全市场 A 股列表
    from concurrent.futures import ThreadPoolExecutor, as_completed

    stock_list = ak.stock_info_a_code_name()  # DataFrame: code, name
    codes: list[tuple[str, str]] = []          # (code, market_prefix)
    for code in stock_list["code"].tolist():
        code_str = str(code).zfill(6)
        if code_str.startswith("6"):
            codes.append((code_str, "sh"))
        elif code_str.startswith(("0", "3")):
            codes.append((code_str, "sz"))
        else:
            logger.debug("  跳过不支持的市场: %s", code_str)
    logger.info(
        "全市场 A 股: %d 支 (SZ=%d, SH=%d, 跳过=%d)",
        len(stock_list), sum(1 for _, m in codes if m == "sz"),
        sum(1 for _, m in codes if m == "sh"),
        len(stock_list) - len(codes),
    )

    fetch_start = (start_dt - timedelta(days=5)).strftime("%Y%m%d")
    fetch_end = end_date.replace("-", "")

    def _fetch_one(code: str, market: str) -> pd.DataFrame | None:
        try:
            df = ak.stock_zh_a_hist_tx(
                symbol=f"{market}{code}",
                start_date=fetch_start,
                end_date=fetch_end,
                adjust="qfq",
            )
            if df is None or df.empty:
                return None
            df = df.rename(columns={"amount": "volume"})
            df["symbol"] = f"{code}.{market.upper()}"
            df["adjust"] = "qfq"
            return df
        except Exception:
            return None

    all_dfs: list[pd.DataFrame] = []
    with ThreadPoolExecutor(max_workers=30) as ex:
        fut_map = {ex.submit(_fetch_one, c, m): (c, m) for c, m in codes}
        for fut in as_completed(fut_map):
            result = fut.result()
            if result is not None:
                all_dfs.append(result)

    if not all_dfs:
        logger.error("所有股票 Tencent API 均失败")
        return

    combined = pd.concat(all_dfs, ignore_index=True)
    combined["date"] = pd.to_datetime(combined["date"])
    combined = combined.sort_values(["symbol", "date"])

    # 计算衍生字段
    combined["amount"] = (combined["volume"] * combined["close"]).round(2)
    combined["pre_close"] = combined.groupby("symbol")["close"].shift(1)
    combined["change"] = (combined["close"] - combined["pre_close"]).round(4)
    combined["pct_change"] = (combined["change"] / combined["pre_close"] * 100).round(4)

    cols = [
        "symbol", "date", "open", "high", "low", "close",
        "pre_close", "change", "pct_change", "volume", "amount", "adjust",
    ]

    written = 0
    for date_str in dates_to_sync:
        day_data = combined[combined["date"].dt.strftime("%Y-%m-%d") == date_str]
        if day_data.empty:
            logger.debug("  [%s] Tencent 无该日期数据, 跳过", date_str)
            continue

        out_dir = market_data_dir / f"date={date_str}"
        out_dir.mkdir(parents=True, exist_ok=True)
        normalize_for_storage(day_data[cols], schema=STOCK_DAILY.schema, preserve_extra=True).to_parquet(out_dir / "data.parquet", index=False)
        logger.info("  [%s] 写入 %d 行", date_str, len(day_data))
        written += 1

    logger.info("stock_daily 同步完成: %d 天", written)


# ── CLI ───────────────────────────────────────────────────────────────────────


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    overwrite = "--overwrite" in sys.argv
    all_market = "--all-market" in sys.argv

    if len(sys.argv) < 4:
        # 自动模式：不指定日期，自动推算 + 同步行情
        mode = sys.argv[1] if len(sys.argv) > 1 else "daily"
        out_dir = OUTPUT_DIR_DAILY_ALL if all_market else OUTPUT_DIR_DAILY
        oss_prefix = OSS_PREFIX_ALL if all_market else OSS_PREFIX

        logger.info("自动模式: 未指定日期范围，自动检测")
        start, end = _auto_detect_range(out_dir)
        logger.info("检测到日期范围: %s ~ %s", start, end)

        _sync_stock_daily(start, end)

        t0 = time.time()
        if mode == "daily":
            stats = download_daily(start, end, overwrite, oss_prefix=oss_prefix, out_dir=out_dir)
        elif mode == "weekly":
            stats = download_weekly(start, end, overwrite, oss_prefix=oss_prefix, out_dir=out_dir)
        else:
            print(f"未知模式: {mode}，可用: daily, weekly")
            return
    else:
        mode = sys.argv[1]
        start = sys.argv[2]
        end = sys.argv[3]

        t0 = time.time()
        if mode == "daily":
            if all_market:
                stats = download_daily(start, end, overwrite, oss_prefix=OSS_PREFIX_ALL, out_dir=OUTPUT_DIR_DAILY_ALL)
            else:
                stats = download_daily(start, end, overwrite)
        elif mode == "weekly":
            if all_market:
                stats = download_weekly(start, end, overwrite, oss_prefix=OSS_PREFIX_ALL, out_dir=OUTPUT_DIR_WEEKLY_ALL)
            else:
                stats = download_weekly(start, end, overwrite)
        else:
            print(f"未知模式: {mode}，可用: daily, weekly")
            return

    elapsed = time.time() - t0
    print(f"\n{'=' * 60}")
    print(f"下载完成: {stats}")
    print(f"耗时: {elapsed:.1f}s")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
