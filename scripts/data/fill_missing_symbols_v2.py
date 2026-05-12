#!/usr/bin/env python3
"""
补全 stock_daily 中缺失 symbol 的脚本 (v2 - Tencent API).

问题: Tushare Pro 免费版从 2025-12-15 起只返回约 900 个 symbol（中小盘），
      缺少约 3700 个沪深主板 symbol (600xxx.SH, 000xxx.SH)。

方案:
  1. 用 Tencent API (通过 akshare/腾讯证券) 获取缺失 symbol 的 OHLCV 数据
  2. Tencent API 在本网络环境下可用（EastMoney 被屏蔽）
  3. 单 symbol 获取整个日期范围的数据，避免逐日逐 symbol 的低效

注意: Tencent API 不返回 turnover_rate，只返回基础 OHLCV + volume + amount

用法:
    python scripts/data/fill_missing_symbols_v2.py --days 10
    python scripts/data/fill_missing_symbols_v2.py --start 2025-12-15 --end 2026-05-11
    python scripts/data/fill_missing_symbols_v2.py --dry-run
"""

import sys
import os
import argparse
import logging
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import pandas as pd
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("logs/fill_missing_symbols_v2.log"),
    ],
)
logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")

NORMAL_ROW_COUNT = 2000  # 如果行数低于此（Tushare 约900），需要补


def get_all_a_share_codes_from_partition(
    partition_dir: str, fallback_date: str = "2025-12-12"
) -> set[str]:
    """从已有完整数据的分区获取 A 股代码列表"""
    path = os.path.join(partition_dir, f"date={fallback_date}", "data.parquet")
    if os.path.exists(path):
        df = pd.read_parquet(path)
        codes = set(df["symbol"].tolist())
        logger.info(f"从 {fallback_date} 分区获取代码: {len(codes)} 只")
        return codes

    # 回退: 找该日期前的一个完整分区
    dates = sorted(
        [
            d.replace("date=", "")
            for d in os.listdir(partition_dir)
            if d.startswith("date=")
        ]
    )
    for dt in reversed(dates):
        if dt < fallback_date:
            path = os.path.join(partition_dir, f"date={dt}", "data.parquet")
            df = pd.read_parquet(path)
            if len(df) > 3000:
                codes = set(df["symbol"].tolist())
                logger.info(f"从 {dt} 分区获取代码: {len(codes)} 只")
                return codes
    return set()


def batch_fetch_tencent(
    symbols: list[str],
    start_date: str,
    end_date: str,
    adjust: str = "qfq",
    max_workers: int = 8,
    delay: float = 0.15,
) -> dict[str, pd.DataFrame]:
    """批量从 Tencent API 获取日线数据"""
    # 需先 import data 模块以修复 py_mini_racer
    import analysis_v2.data  # noqa: F401
    import akshare as ak

    results: dict[str, pd.DataFrame] = {}
    failed: list[str] = []

    def fetch_one(sym: str) -> tuple[str, pd.DataFrame | None]:
        """用 Tencent API 获取单只股票日线"""
        try:
            # 转换 symbol 格式: 600000.SH → sh600000
            code = sym.replace(".SH", "").replace(".SZ", "").replace(".BJ", "")
            prefix = {"6": "sh", "0": "sz", "3": "sz", "8": "bj"}.get(code[0], "sh")
            tx_symbol = f"{prefix}{code}"

            df = ak.stock_zh_a_hist_tx(
                symbol=tx_symbol,
                start_date=start_date,
                end_date=end_date,
                adjust=adjust,
            )
            if df is None or df.empty:
                return sym, None

            # Tencent API 返回:
            #   date, open, close, high, low, amount(实际是成交量, 手)
            # 需要: volume = amount（手）, amount = volume*100*close
            df["volume"] = pd.to_numeric(df["amount"], errors="coerce")
            df["amount"] = (df["amount"] * 100 * df["close"]).round(2)
            df["date"] = pd.to_datetime(df["date"])
            df.set_index("date", inplace=True)
            df.index.name = "date"
            df["adjust"] = adjust
            return sym, df
        except Exception as e:
            logger.debug(f"Tencent fetch failed for {sym}: {e}")
            return sym, None

    logger.info(
        f"开始从 Tencent 获取 {len(symbols)} 个 symbol 的数据 "
        f"({start_date} ~ {end_date})..."
    )

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        fut_to_sym = {pool.submit(fetch_one, sym): sym for sym in symbols}
        for fut in tqdm(
            as_completed(fut_to_sym), total=len(symbols), desc="Tencent 批量获取"
        ):
            sym, df = fut.result()
            if df is not None and not df.empty:
                results[sym] = df
            else:
                failed.append(sym)
            time.sleep(delay)  # 限速

    if failed:
        logger.warning(f"获取失败: {len(failed)}/{len(symbols)}: {failed[:5]}...")
    logger.info(f"成功获取 {len(results)}/{len(symbols)}")

    return results


def main():
    parser = argparse.ArgumentParser(description="补全 stock_daily 缺失 symbol")
    parser.add_argument("--date", type=str, help="指定单个日期 (YYYY-MM-DD)")
    parser.add_argument("--start", type=str, default="2025-12-15", help="起始日期")
    parser.add_argument("--end", type=str, help="结束日期，默认今天")
    parser.add_argument("--days", type=int, default=0, help="最近 N 个交易日")
    parser.add_argument(
        "--base-dir",
        type=str,
        default="/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/market_data",
    )
    parser.add_argument("--dry-run", action="store_true", help="仅检查")
    parser.add_argument("--max-workers", type=int, default=8, help="并行下载线程数")
    parser.add_argument("--delay", type=float, default=0.15, help="请求间隔(秒)")
    parser.add_argument(
        "--limit-symbols", type=int, default=0, help="限制最大 symbol 数(测试用)"
    )
    args = parser.parse_args()

    # 日期范围
    end_date = args.end or datetime.today().strftime("%Y-%m-%d")
    if args.date:
        start_date = args.date
        end_date = args.date
    elif args.days > 0:
        end_dt = pd.Timestamp(end_date)
        start_dt = end_dt - pd.Timedelta(days=args.days * 2)
        start_date = start_dt.strftime("%Y-%m-%d")
    else:
        start_date = args.start

    logger.info(f"日期范围: {start_date} ~ {end_date}")
    os.makedirs("logs", exist_ok=True)

    # 扫描现有分区，找出需要补的日期
    partition_dir = os.path.join(args.base_dir, "daily", "stock_daily")
    all_dates = sorted(
        [
            d.replace("date=", "")
            for d in os.listdir(partition_dir)
            if d.startswith("date=")
        ]
    )

    # 筛选日期范围
    range_dates = [d for d in all_dates if start_date <= d <= end_date]
    if not range_dates:
        logger.warning(f"日期范围 {start_date}~{end_date} 内无分区")
        return

    logger.info(f"扫描 {len(range_dates)} 个分区，按 {NORMAL_ROW_COUNT} 行阈值...")

    # 只有行数偏少的分区才需要处理
    low_dates = []
    for dt in range_dates:
        df = pd.read_parquet(f"{partition_dir}/date={dt}/data.parquet")
        if len(df) < NORMAL_ROW_COUNT:
            low_dates.append(dt)

    if not low_dates:
        logger.info("所有分区行数正常，无需补数据")
        return

    logger.info(f"需要补数据: {len(low_dates)} 个分区")
    for dt in low_dates[:10]:
        df = pd.read_parquet(f"{partition_dir}/date={dt}/data.parquet")
        logger.info(f"  {dt}: {len(df)} rows")
    if len(low_dates) > 10:
        logger.info(f"  ... 还有 {len(low_dates)-10} 个")

    # 从已有完整分区获取全市场 symbol
    all_codes = get_all_a_share_codes_from_partition(partition_dir)
    if not all_codes:
        logger.error("无法获取全市场代码，退出")
        return

    # 找出缺失 symbol
    sample_df = pd.read_parquet(f"{partition_dir}/date={low_dates[0]}/data.parquet")
    existing = set(sample_df["symbol"].tolist())
    # all_codes 来自分区数据，已有 .SH/.SZ/.BJ 后缀
    a_shares = {s for s in all_codes if s.endswith((".SH", ".SZ", ".BJ")) or s.endswith((".sh", ".sz", ".bj"))}
    missing = a_shares - existing
    missing_sorted = sorted(missing)

    if args.limit_symbols > 0:
        missing_sorted = missing_sorted[: args.limit_symbols]

    logger.info(
        f"已有 {len(existing)} 个 symbol, 需补 {len(missing_sorted)} 个 symbol"
    )

    if args.dry_run:
        logger.info(
            f"[dry-run] 需处理 {len(low_dates)} 个分区, "
            f"补 {len(missing_sorted)} 个 symbol"
        )
        print(f"\n预计操作:")
        print(f"  Tencent API 请求: ~{len(missing_sorted)} 次")
        print(f"  预计耗时: ~{len(missing_sorted) * args.delay // 60:.0f} 分钟")
        print(f"  写入行数: ~{len(missing_sorted) * len(low_dates)} 行")
        return

    # ===== 批量获取 Tencent 数据 =====
    logger.info("=== 阶段1: 从 Tencent API 批量获取缺失 symbol ===")
    tencent_data = batch_fetch_tencent(
        missing_sorted,
        start_date,
        end_date,
        max_workers=args.max_workers,
        delay=args.delay,
    )

    if not tencent_data:
        logger.error("Tencent API 未返回任何数据")
        return

    logger.info(f"Tencent API 返回 {len(tencent_data)} 个 symbol")

    # ===== 写入分区 =====
    logger.info("=== 阶段2: 合并数据到分区 ===")
    total_added = 0
    for dt in tqdm(low_dates, desc="写入分区"):
        part_path = f"{partition_dir}/date={dt}/data.parquet"
        df_existing = pd.read_parquet(part_path)

        # 收集该日期的新行
        new_rows = []
        for sym, df_sym in tencent_data.items():
            if not df_sym.empty and dt in df_sym.index:
                row = df_sym.loc[[dt]].copy()
                row["symbol"] = sym
                row["date"] = pd.Timestamp(dt)
                row = row.reset_index(drop=True)
                new_rows.append(row)

        if not new_rows:
            continue

        df_new = pd.concat(new_rows, ignore_index=True)

        # 合并必要列
        for col in ["turnover_rate", "change_pct", "change", "ampitude"]:
            if col not in df_new.columns:
                df_new[col] = None

        # 合并已有数据
        df_combined = pd.concat([df_existing, df_new], ignore_index=True)
        df_combined = df_combined.drop_duplicates(
            subset=["symbol", "date"], keep="first"
        )
        df_combined = df_combined.sort_values(["date", "symbol"]).reset_index(
            drop=True
        )

        # 写回
        df_combined.to_parquet(part_path, index=False)
        added = len(df_combined) - len(df_existing)
        total_added += added

        if added > 0:
            logger.info(f"  {dt}: {len(df_existing)} → {len(df_combined)} (+{added})")

    logger.info(f"\n=== 完成 ===")
    logger.info(f"处理 {len(low_dates)} 个分区, 新增 {total_added} 行")
    logger.info(f"Tencent API 返回 {len(tencent_data)}/{len(missing_sorted)} symbol")


if __name__ == "__main__":
    main()