#!/usr/bin/env uv run
"""
Rebuild stock_daily/ from OSS hangqing/daily_data CSV files.
OSS 文件格式: 一只股票一个 CSV, 包含所有历史日期.
直接按 symbol+date 分组写入 stock_daily/date=YYYY-MM-DD/data.parquet.

正确处理:
- OSS 数据单位: amount=元, volume=股 → 无需转换
- normalize_sym 正确: replace suffix, not entire string
- symbol 格式: sh600519 / sz000001 / bj430017 → 统一转换为 instrument
"""

import io
import logging
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import oss2
import pandas as pd

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# ── OSS ──────────────────────────────────────────────────────────────────────
OSS_AUTH = oss2.Auth("LTAI5tFiwjo85piXWPyzpLnM", "LYzMDOa1VxXmiZ7GGZo2mGjg6VSGgD")
OSS_BUCKET = oss2.Bucket(OSS_AUTH, "http://oss-cn-hangzhou.aliyuncs.com", "test123432")
OSS_PREFIX = "hangqing/daily_data/"  # verified prefix (not bare daily_data/)

# ── 路径 ──────────────────────────────────────────────────────────────────────
STOCK_DAILY = Path(
    "/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/market_data/daily/stock_daily"
)


# ── Symbol 标准化 ─────────────────────────────────────────────────────────────
def _symbol_to_instrument(sym: str) -> str:
    """symbol → instrument (joinquant 格式)."""
    sym = str(sym).strip().lower()
    # sh600519 / sz000001 / bj430017 → 600519.XSHG / 000001.XSHE / 430017.BJ
    if sym.startswith("sh"):
        return sym.replace("sh", "") + ".XSHG"
    if sym.startswith("sz"):
        return sym.replace("sz", "") + ".XSHE"
    if sym.startswith("bj"):
        return sym.replace("bj", "") + ".BJ"
    # 纯数字 (如 600519)
    n = sym.lstrip("0") or sym
    if len(n) == 6:
        if n[0] in ("0", "3"):
            return n + ".XSHE"
        if n[0] in ("4", "8", "9"):
            return n + ".BJ"
        if n[0] == "6":
            return n + ".XSHG"
    return sym


def _normalize_sym(sym: str) -> str:
    """去掉 sh/sz/bj 前缀, 返回纯数字代码."""
    sym = str(sym).strip().lower()
    for pre in ("sh", "sz", "bj", "xshg", "xshe"):
        sym = sym.removeprefix(pre)
    return sym.lstrip("0") or sym


# ── 解析单个 CSV ─────────────────────────────────────────────────────────────
RENAME = {
    "日期": "date",
    "date": "date",
    "code": "symbol",
    "symbol": "symbol",
    "open": "open",
    "high": "high",
    "low": "low",
    "close": "close",
    "volume": "volume",
    "amount": "amount",
    "outstanding_share": "float_share",
    "turnover": "turnover_rate",
}
KEEP = [
    "date",
    "symbol",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "turnover_rate",
    "float_share",
    "adjust",
    "pre_close",
    "change",
    "pct_chg",
]


def _parse_oss_csv(raw: bytes) -> pd.DataFrame | None:
    try:
        df = pd.read_csv(io.StringIO(raw.decode("utf-8", errors="ignore")))
        if df.empty or len(df) < 10:
            return None
        df = df.rename(columns={k: v for k, v in RENAME.items() if k in df.columns})
        df["date"] = pd.to_datetime(df["date"])
        df["symbol"] = df["symbol"].astype(str).str.strip()
        df["instrument"] = df["symbol"].apply(_symbol_to_instrument)
        for c in ("amount", "volume", "float_share"):
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        return df
    except Exception:
        return None


def _oss_get(key: str) -> bytes | None:
    try:
        return OSS_BUCKET.get_object(key).read()
    except Exception:
        return None


# ── 核心逻辑 ─────────────────────────────────────────────────────────────────
def rebuild(target_dates: list[str] | None = None, max_workers: int = 30):
    """
    下载所有 OSS 文件 → 按日期收集 → 批量写入 stock_daily/
    """
    # Step 1: 列出所有 key
    logger.info("列出 OSS 文件...")
    oss_keys = [
        obj.key
        for obj in oss2.ObjectIterator(OSS_BUCKET, prefix=OSS_PREFIX, max_keys=1000)
        if obj.key.endswith(".csv") and obj.size > 2000
    ]
    logger.info(f"OSS 文件总数: {len(oss_keys)}")

    # Step 2: 下载 + 解析, 按日期收集
    logger.info("下载所有文件...")
    date_rows: dict[str, list[dict]] = defaultdict(list)
    done = 0
    errors = 0
    t0 = time.time()

    def _download_and_parse(key: str) -> pd.DataFrame | None:
        raw = _oss_get(key)
        if raw is None:
            return None
        return _parse_oss_csv(raw)

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(_download_and_parse, k): k for k in oss_keys}
        for fut in as_completed(futures):
            df = fut.result()
            if df is not None:
                for _, row in df.iterrows():
                    d = row["date"].strftime("%Y-%m-%d")
                    if target_dates is None or d in set(target_dates):
                        date_rows[d].append(row.to_dict())
            else:
                errors += 1
            done += 1
            if done % 500 == 0:
                elapsed = time.time() - t0
                rate = done / elapsed if elapsed > 0 else 1
                eta = (len(oss_keys) - done) / rate
                logger.info(
                    f"  进度: {done}/{len(oss_keys)} ({done * 100 // len(oss_keys)}%) ETA={eta:.0f}s"
                )

    logger.info(
        f"下载完成: {done} 成功, {errors} 失败, 耗时 {time.time() - t0:.1f}s, 收集到 {len(date_rows)} 个交易日"
    )

    # Step 3: 写入 stock_daily/
    dates = sorted(date_rows.keys())
    written = 0
    for d in dates:
        rows = date_rows[d]
        if not rows:
            continue
        df_out = pd.DataFrame(rows)
        # 去重
        df_out = df_out.drop_duplicates(subset=["instrument", "date"], keep="last")
        # 保留列
        cols = [c for c in KEEP + ["instrument"] if c in df_out.columns]
        df_out = df_out[cols]
        # 排序
        df_out = df_out.sort_values("instrument").reset_index(drop=True)

        out_path = STOCK_DAILY / f"date={d}" / "data.parquet"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df_out.to_parquet(out_path, index=False)
        written += 1
        if written % 50 == 0:
            logger.info(f"  写入: {written}/{len(dates)}")

    logger.info(f"写入完成: {written}/{len(dates)} 个交易日")


def verify():
    """验证修复结果."""
    logger.info("\n验证 2024+ 日期:")
    import glob as _g

    broken = []
    good = []
    for dp in sorted(_g.glob(f"{STOCK_DAILY}/date=2024*")):
        d = dp.split("date=")[1]
        fp = dp + "/data.parquet"
        if os.path.exists(fp):
            df = pd.read_parquet(fp)
            if len(df) <= 100:
                broken.append(d)
            else:
                good.append(d)
    for dp in sorted(_g.glob(f"{STOCK_DAILY}/date=2025*")):
        d = dp.split("date=")[1]
        fp = dp + "/data.parquet"
        if os.path.exists(fp):
            df = pd.read_parquet(fp)
            if len(df) <= 100:
                broken.append(d)
            else:
                good.append(d)
    for dp in sorted(_g.glob(f"{STOCK_DAILY}/date=2026*")):
        d = dp.split("date=")[1]
        fp = dp + "/data.parquet"
        if os.path.exists(fp):
            df = pd.read_parquet(fp)
            if len(df) <= 100:
                broken.append(d)
            else:
                good.append(d)

    logger.info(f"2024+ 正常: {len(good)} | 损坏 (≤100行): {len(broken)}")
    if good:
        logger.info(f"正常示例: {good[:5]}")
        # 检查 ratio
        import random

        for d in random.sample(good, min(3, len(good))):
            fp = STOCK_DAILY / f"date={d}" / "data.parquet"
            df = pd.read_parquet(fp)
            r = (
                df["amount"].sum() / df["volume"].sum()
                if df["volume"].sum() > 0
                else float("nan")
            )
            logger.info(
                f"  {d}: rows={len(df)}, amt/vol={r:.4f}, first3={df[['instrument', 'close', 'volume', 'amount']].head(3).to_string()}"
            )
    if broken:
        logger.info(f"损坏示例: {broken[:10]}")


if __name__ == "__main__":
    import glob

    # 找出哪些 2024+ 日期是 broken
    broken_dates = []
    for dp in (
        sorted(glob.glob(f"{STOCK_DAILY}/date=2024*"))
        + sorted(glob.glob(f"{STOCK_DAILY}/date=2025*"))
        + sorted(glob.glob(f"{STOCK_DAILY}/date=2026*"))
    ):
        d = dp.split("date=")[1]
        fp = dp + "/data.parquet"
        if os.path.exists(fp):
            df = pd.read_parquet(fp)
            if len(df) <= 100:
                broken_dates.append(d)

    logger.info(f"需要重建: {len(broken_dates)} 个日期, 示例: {broken_dates[:5]}")

    if broken_dates:
        rebuild(target_dates=broken_dates, max_workers=30)
    else:
        logger.info("无需重建!")

    verify()
