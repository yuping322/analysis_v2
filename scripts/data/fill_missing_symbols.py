#!/usr/bin/env python3
"""
补全 stock_daily 中缺失 symbol 的脚本。

问题: Tushare 商业版从 2025-12-15 起只返回约900个symbol (中小盘)，
      缺少约3700个沪深主板/大盘 symbol (600xxx.SH, 000xxx.SH)。

方案: 用 AKShare (东方财富 API) 补全缺失的 symbol。

用法:
    # 补全最近10个交易日
    python scripts/data/fill_missing_symbols.py --days 10

    # 补全指定日期
    python scripts/data/fill_missing_symbols.py --date 2026-05-08

    # 补全日期范围
    python scripts/data/fill_missing_symbols.py --start 2025-12-15 --end 2026-05-08
"""

import sys
import os
import argparse
import logging
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import akshare as ak
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("logs/fill_missing_symbols.log"),
    ],
)
logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")


# 已有分区的 "正常" symbol 数量参考
NORMAL_ROW_COUNT = 4600  # Tushare 完整数据约 4600 行/天
THRESHOLD = 2500  # 行数低于此值认为 symbol 不完整

# AKShare 每分钟限速（约60个请求/分钟）
RATE_LIMIT_DELAY = 1.0  # 秒


def get_all_a_share_codes() -> set[str]:
    """获取全市场 A 股代码列表（沪/深/北）"""
    try:
        # 用 stock_info_a_code_name_em 获取全市场代码
        df = ak.stock_info_a_code_name_em()
        codes = set(df["code"].tolist())
        logger.info(f"全市场代码: {len(codes)} 只")
        return codes
    except Exception as e:
        logger.warning(f"获取全市场代码失败: {e}")
        # 回退：用固定规则生成
        codes = set()
        # 上海主板
        codes.update(f"6{i:05d}" for i in range(1, 1000))
        # 上海科创板
        codes.update(f"688{i:03d}" for i in range(1, 1000))
        # 深圳主板
        codes.update(f"00{i:04d}" for i in range(1, 1000))
        # 深圳创业板
        codes.update(f"30{i:04d}" for i in range(1, 1000))
        # 北交所
        codes.update(f"8{i:05d}" for i in range(1, 1000))
        logger.warning(f"使用规则生成代码: {len(codes)} 只")
        return codes


def fetch_stock_daily_akshare(symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    """用 AKShare 获取单只股票日线数据（带换手率）"""
    try:
        df = ak.stock_zh_a_hist(
            symbol=symbol,
            period="daily",
            start_date=start_date.replace("-", ""),
            end_date=end_date.replace("-", ""),
            adjust="qfq",
        )
        if df is None or df.empty:
            return pd.DataFrame()
        # 重命名列
        col_map = {
            "日期": "date",
            "股票代码": "symbol",
            "开盘": "open",
            "收盘": "close",
            "最高": "high",
            "最低": "low",
            "成交量": "volume",
            "成交额": "amount",
            "换手率": "turnover_rate",
            "涨跌幅": "change_pct",
            "涨跌额": "change",
        }
        df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
        # 设置日期索引
        df["date"] = pd.to_datetime(df["日期"])
        df = df.set_index("date")
        df.index.name = "date"
        return df
    except Exception as e:
        logger.debug(f"AKShare fetch failed for {symbol}: {e}")
        return pd.DataFrame()


def get_missing_symbols_for_date(date_str: str, base_dir: str) -> set[str]:
    """获取指定日期缺失的 symbol 集合"""
    partition_path = os.path.join(
        base_dir, "daily", "stock_daily", f"date={date_str}", "data.parquet"
    )
    if not os.path.exists(partition_path):
        return set()

    df = pd.read_parquet(partition_path)
    existing_symbols = set(df["symbol"].tolist())

    all_codes = get_all_a_share_codes()
    # 过滤：只保留 A 股代码
    a_shares = {
        s for s in all_codes
        if len(s) == 6
        and (s.startswith("6") or s.startswith(("0", "3")) or s.startswith("8"))
    }

    missing = a_shares - existing_symbols
    logger.info(
        f"{date_str}: 已有 {len(existing_symbols)} symbols, 全市场 {len(a_shares)} A股, 缺失 {len(missing)}"
    )
    return missing


def fill_partition(date_str: str, base_dir: str, dry_run: bool = False) -> dict:
    """补全单个分区的缺失 symbol"""
    partition_path = os.path.join(
        base_dir, "daily", "stock_daily", f"date={date_str}", "data.parquet"
    )
    if not os.path.exists(partition_path):
        return {"date": date_str, "status": "partition_not_found", "added": 0}

    df_existing = pd.read_parquet(partition_path)
    existing_symbols = set(df_existing["symbol"].tolist())
    all_codes = get_all_a_share_codes()

    a_shares = {
        s for s in all_codes
        if len(s) == 6
        and (s.startswith("6") or s.startswith(("0", "3")) or s.startswith("8"))
    }

    missing = a_shares - existing_symbols
    if not missing:
        return {"date": date_str, "status": "complete", "added": 0, "rows": len(df_existing)}

    if dry_run:
        logger.info(f"[dry-run] {date_str}: 需要补 {len(missing)} 个 symbol")
        return {"date": date_str, "status": "dry_run", "missing": len(missing), "added": 0}

    # 逐个获取缺失 symbol
    new_rows = []
    failed = []
    for symbol in tqdm(list(missing), desc=f"补 {date_str}", leave=False):
        df_sym = fetch_stock_daily_akshare(symbol, date_str, date_str)
        if not df_sym.empty:
            if "symbol" not in df_sym.columns:
                df_sym["symbol"] = symbol
            # 只保留 date_str 当天的数据
            df_sym = df_sym[df_sym.index.strftime("%Y-%m-%d") == date_str]
            if not df_sym.empty:
                df_sym["adjust"] = "qfq"
                df_sym["_source"] = None
                new_rows.append(df_sym.reset_index())
        time.sleep(RATE_LIMIT_DELAY)

    if not new_rows:
        return {"date": date_str, "status": "no_data", "added": 0, "failed": len(missing)}

    # 合并
    df_new = pd.concat(new_rows, ignore_index=True)
    df_combined = pd.concat([df_existing, df_new], ignore_index=True)
    # 去重（保留已有的 Tushare 数据）
    df_combined = df_combined.drop_duplicates(subset=["symbol", "date"], keep="first")
    # 按 symbol + date 排序
    df_combined = df_combined.sort_values(["date", "symbol"]).reset_index(drop=True)

    # 确保列顺序一致
    expected_cols = ["symbol", "date", "open", "high", "low", "close", "volume",
                     "amount", "turnover_rate", "adjust", "_source"]
    for col in expected_cols:
        if col not in df_combined.columns:
            df_combined[col] = None
    df_combined = df_combined[expected_cols]

    # 写回
    df_combined.to_parquet(partition_path, index=False)
    added = len(df_combined) - len(df_existing)

    return {
        "date": date_str,
        "status": "success",
        "added": added,
        "rows_before": len(df_existing),
        "rows_after": len(df_combined),
    }


def main():
    parser = argparse.ArgumentParser(description="补全 stock_daily 缺失 symbol")
    parser.add_argument("--date", type=str, help="指定单个日期 (YYYY-MM-DD)")
    parser.add_argument("--start", type=str, help="起始日期 (YYYY-MM-DD)")
    parser.add_argument("--end", type=str, help="结束日期 (YYYY-MM-DD)")
    parser.add_argument("--days", type=int, default=0, help="补最近 N 个交易日")
    parser.add_argument(
        "--base-dir",
        type=str,
        default="/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/market_data",
    )
    parser.add_argument("--dry-run", action="store_true", help="仅检查，不写入")
    parser.add_argument("--max-workers", type=int, default=4, help="并行下载线程数")
    args = parser.parse_args()

    # 确定要处理的日期
    dates = []
    if args.date:
        dates = [args.date]
    elif args.start and args.end:
        start = pd.to_datetime(args.start)
        end = pd.to_datetime(args.end)
        dates = pd.date_range(start, end, freq="D").strftime("%Y-%m-%d").tolist()
    elif args.days > 0:
        partition_dir = os.path.join(args.base_dir, "daily", "stock_daily")
        all_dates = sorted([d.replace("date=", "") for d in os.listdir(partition_dir) if d.startswith("date=")])
        dates = all_dates[-args.days:]
    else:
        logger.error("请指定 --date 或 --start/--end 或 --days")
        sys.exit(1)

    logger.info(f"将处理 {len(dates)} 个日期: {dates[0]} ~ {dates[-1]}")

    # 先预加载全市场代码
    logger.info("获取全市场股票代码...")
    all_codes = get_all_a_share_codes()
    logger.info(f"全市场共 {len(all_codes)} 只股票")

    results = []
    for date_str in dates:
        # 检查是否需要补全
        partition_path = os.path.join(
            args.base_dir, "daily", "stock_daily", f"date={date_str}", "data.parquet"
        )
        if not os.path.exists(partition_path):
            logger.warning(f"分区不存在: {date_str}")
            continue

        df = pd.read_parquet(partition_path)
        if len(df) >= NORMAL_ROW_COUNT:
            logger.info(f"{date_str}: {len(df)} 行，数据已完整，跳过")
            continue

        logger.info(f"{date_str}: {len(df)} 行 (< {NORMAL_ROW_COUNT})，需要补全...")
        result = fill_partition(date_str, args.base_dir, dry_run=args.dry_run)
        results.append(result)
        logger.info(f"  → {result}")

    # 汇总
    total_added = sum(r.get("added", 0) for r in results)
    logger.info(f"\n完成: 处理 {len(results)} 个分区，新增 {total_added} 行")
    for r in results:
        logger.info(f"  {r}")


if __name__ == "__main__":
    os.makedirs("logs", exist_ok=True)
    main()