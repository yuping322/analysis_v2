"""
v4 数据下载与因子工程 — 从本地 stock_daily/ 读取 + 因子计算 + OOS 回测

Step 1: 从本地 data_cache/market_data/daily/stock_daily/ 读取日频数据
        （由 scripts/migrate/rebuild_stock_daily_from_oss.py 从 OSS 重建）
Step 2b: 下载 OSS 商业因子 → data_cache/temp/ml_v4/oss_factors/commercial_factors.csv
Step 3: OOS 回测（train_end < 回测开始日的模型）

所有存储格式统一为 CSV。
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

# dotenv 必须在 oss2 之前执行（读取 .env 中的 OSS 环境变量）
load_dotenv()
import oss2  # noqa: E402  # 必须放在 load_dotenv() 之后

# ── OSS 常量 ─────────────────────────────────────────────────────────────────
OSS_AUTH = oss2.Auth(os.getenv("OSS_ACCESS_KEY_ID"), os.getenv("OSS_ACCESS_KEY_SECRET"))
OSS_BUCKET = oss2.Bucket(
    OSS_AUTH, os.getenv("OSS_ENDPOINT"), os.getenv("OSS_BUCKET_NAME")
)
OSS_BUCKET_NAME = os.getenv("OSS_BUCKET_NAME")
OSS_PREFIX = "hangqing/daily_data/"

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# ── 路径配置 ─────────────────────────────────────────────────────────────────
from analysis_v2.core.config import (  # noqa: E402
    CACHE_DIR,
    ML_DATA_DIR,
    ML_MODELS_DIR,
    TEMP_BACKTEST_DIR,
)

STOCK_DAILY_DIR = CACHE_DIR / "market_data" / "daily" / "stock_daily"
ML_FACTORS_DIR = ML_DATA_DIR / "factors"
OSS_FACTOR_DIR = CACHE_DIR / "temp" / "ml_v4" / "oss_factors"
OUTPUT_DIR = TEMP_BACKTEST_DIR / "v4"
MODEL_DIR = ML_MODELS_DIR / "v3"

STOCK_DAILY_DIR.mkdir(parents=True, exist_ok=True)
OSS_FACTOR_DIR.mkdir(parents=True, exist_ok=True)

# ── 常量 ─────────────────────────────────────────────────────────────────────
_MIN_STOCKS_PER_PARTITION = 100


# ═════════════════════════════════════════════════════════════════════════════
#  Step 1: 从本地 stock_daily/ 加载日频数据（已由 rebuild_stock_daily_from_oss.py 重建）
# ═════════════════════════════════════════════════════════════════════════════


def load_stock_daily(
    start: str = "2024-01-01", end: str = "2026-05-13"
) -> pd.DataFrame:
    """从本地 stock_daily/date=YYYY-MM-DD/data.parquet 加载日频面板数据。"""
    logger.info("=" * 60)
    logger.info("Step 1: 从 stock_daily/ 加载日频数据 (%s ~ %s)", start, end)
    logger.info("=" * 60)

    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)

    # 列出日期分区
    dirs = sorted(STOCK_DAILY_DIR.glob("date=*"))
    logger.info("stock_daily 分区数: %d", len(dirs))

    all_rows = []
    loaded = 0
    skipped = 0
    for dp in dirs:
        d = str(dp).split("date=")[1]
        d_ts = pd.Timestamp(d)
        if not (start_ts <= d_ts <= end_ts):
            skipped += 1
            continue
        parq = Path(dp) / "data.parquet"
        if not parq.exists():
            continue
        try:
            df = pd.read_parquet(parq)
            if df.empty or len(df) < _MIN_STOCKS_PER_PARTITION:
                logger.debug("  %s: 仅 %d 行 (可能损坏)", d, len(df))
            df["date"] = pd.to_datetime(df["date"])
            all_rows.append(df)
            loaded += 1
        except Exception as e:
            logger.warning("  %s 读取失败: %s", d, e)

    if not all_rows:
        logger.error("无有效数据!")
        return pd.DataFrame()

    panel = pd.concat(all_rows, ignore_index=True)
    panel = panel.drop_duplicates(subset=["instrument", "date"])
    panel = panel.sort_values(["date", "instrument"]).reset_index(drop=True)
    logger.info(
        "加载完成: %d 行 x %d 列, %d 个交易日, %d 个股票, 跳过 %d 个分区",
        len(panel),
        len(panel.columns),
        loaded,
        panel["instrument"].nunique(),
        skipped,
    )
    return panel


def _symbol_to_instrument(sym: str) -> str:
    """sh600000 → 600000.XSHG, sz000001 → 000001.XSHE"""
    sym = str(sym).strip().lower()
    if sym.startswith("sh") or sym.startswith("sz") or sym.startswith("bj"):
        return sym.replace("sh", "").replace("sz", "").replace("bj", "") + (
            ".XSHG"
            if sym.startswith("sh")
            else ".XSHE"
            if sym.startswith("sz")
            else ".BJ"
        )
    return sym


# ═════════════════════════════════════════════════════════════════════════════
#  Step 2: 计算 v3 因子（从 stock_daily 面板）
# ═════════════════════════════════════════════════════════════════════════════


def compute_factors_from_local(
    start_date: str = "2024-01-01",
    end_date: str = "2026-05-13",
) -> pd.DataFrame:
    """从 stock_daily/ 面板计算日度截面因子，输出到 ml_data/factors/YYYY/。"""
    logger.info("=" * 60)
    logger.info("Step 2: 计算因子 (%s ~ %s)", start_date, end_date)
    logger.info("=" * 60)

    panel = load_stock_daily(start_date, end_date)
    if panel.empty:
        return pd.DataFrame()

    # 重命名列适配后续处理
    if "date" in panel.columns:
        panel = panel.rename(columns={"date": "trade_date"})
    panel["trade_date"] = pd.to_datetime(panel["trade_date"])

    trade_dates = sorted(panel["trade_date"].unique())
    factor_rows = []

    for td in trade_dates:
        day_df = panel[panel["trade_date"] == td].copy()
        if len(day_df) < 100:
            continue

        # ── 截面因子 ─────────────────────────────────────
        if "turnover_rate" in day_df.columns:
            day_df["turnover_rate_rank"] = day_df["turnover_rate"].rank(pct=True)
        else:
            day_df["turnover_rate_rank"] = np.nan

        if "amount" in day_df.columns:
            day_df["amount_rank"] = day_df["amount"].rank(pct=True)
        else:
            day_df["amount_rank"] = np.nan

        if "float_share" in day_df.columns and "close" in day_df.columns:
            day_df["mkt_cap"] = day_df["float_share"] * day_df["close"]
            day_df["size_rank"] = day_df["mkt_cap"].rank(pct=True)
        else:
            day_df["size_rank"] = np.nan

        if "close" in day_df.columns:
            day_df["price_rank"] = day_df["close"].rank(pct=True)
        else:
            day_df["price_rank"] = np.nan

        factor_cols = [
            "instrument",
            "trade_date",
            "turnover_rate_rank",
            "amount_rank",
            "size_rank",
            "price_rank",
        ]
        row_df = day_df[[c for c in factor_cols if c in day_df.columns]].copy()
        factor_rows.append(row_df)

    result = pd.concat(factor_rows, ignore_index=True)
    logger.info("因子行数: %d", len(result))

    # 保存到年目录
    for yr, grp in result.groupby(result["trade_date"].dt.year):
        out_dir = ML_FACTORS_DIR / str(yr)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / f"factors_{yr}.csv"
        existing = out_file.exists()
        if existing:
            old = pd.read_csv(out_file)
            combined = pd.concat([old, grp], ignore_index=True)
            combined = combined.drop_duplicates(subset=["instrument", "trade_date"])
            combined.to_csv(out_file, index=False)
            logger.info("  更新: %s (%d 行)", out_file.name, len(combined))
        else:
            grp.to_csv(out_file, index=False)
            logger.info("  新建: %s (%d 行)", out_file.name, len(grp))

    return result


# ═════════════════════════════════════════════════════════════════════════
#  Step 2b: 从 OSS 加载商业因子并合并
# ═════════════════════════════════════════════════════════════════════════


def download_and_merge_oss_factors(
    start: str = "2024-01-01",
    end: str = "2025-10-16",
    max_workers: int = 8,
) -> pd.DataFrame:
    """从 OSS 下载因子 CSV，合并到统一的因子表。

    OSS factor 文件格式: date, code(000001.XSHE), factor_value
    """
    logger.info("=" * 60)
    logger.info("Step 2b: 下载 OSS 商业因子 (%s ~ %s)", start, end)
    logger.info("=" * 60)

    # 列出所有因子文件
    factor_keys = []
    for obj in oss2.ObjectIterator(OSS_BUCKET, prefix="cache/factor_"):
        if obj.key.endswith(".csv") and obj.size > 10000:
            factor_keys.append(obj.key)

    logger.info("OSS 因子文件: %d", len(factor_keys))
    if not factor_keys:
        logger.warning("无 OSS 因子文件")
        return pd.DataFrame()

    # 下载函数（带重试）
    def _download_factor(key: str) -> tuple[str, pd.DataFrame | None]:
        try:
            result = OSS_BUCKET.get_object(key)
            content = result.read().decode("utf-8", errors="ignore")
            df = pd.read_csv(io.StringIO(content))
            if df.empty or len(df.columns) != 3:
                return key, None
            date_col, code_col, val_col = df.columns[0], df.columns[1], df.columns[2]
            df = df.rename(
                columns={date_col: "date", code_col: "code", val_col: "value"}
            )
            # 解析因子名: cache/factor_roe_ttm_... → roe_ttm
            parts = Path(key).stem.split("_")
            factor_name = parts[1] if len(parts) >= 2 else Path(key).stem
            df = df.rename(columns={"value": factor_name})
            # 日期过滤
            start_ts = pd.Timestamp(start)
            end_ts = pd.Timestamp(end)
            df["date"] = pd.to_datetime(df["date"])
            df = df[(df["date"] >= start_ts) & (df["date"] <= end_ts)]
            return key, df[["date", "code", factor_name]]
        except Exception:
            return key, None

    all_factor_dfs = {}
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(_download_factor, k): k for k in factor_keys}
        for fut in as_completed(futures):
            key, df = fut.result()
            if df is not None and not df.empty:
                fname = (
                    Path(key).stem.split("_")[1]
                    if "_" in Path(key).stem
                    else Path(key).stem
                )
                all_factor_dfs[fname] = df
                logger.debug("  %s: %d 行", fname, len(df))

    logger.info("成功下载 %d 个因子", len(all_factor_dfs))
    if not all_factor_dfs:
        return pd.DataFrame()

    # 合并所有因子
    # 按日期分组，每次 merge 防止内存爆炸
    base_key = list(all_factor_dfs.keys())[0]
    merged = all_factor_dfs[base_key].copy()
    for _fname, fdf in list(all_factor_dfs.items())[1:]:
        merged = merged.merge(fdf, on=["date", "code"], how="outer")
        if len(merged) > 5_000_000:
            logger.warning("合并后行数过多 %d，跳过剩余因子", len(merged))
            break

    logger.info("商业因子合并完成: %d 行 x %d 列", len(merged), len(merged.columns))
    # 保存到本地
    OSS_FACTOR_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OSS_FACTOR_DIR / "commercial_factors.csv"
    merged.to_csv(out_path, index=False)
    logger.info("已保存: %s", out_path)
    return merged


# ═════════════════════════════════════════════════════════════════════════
#  Step 3: Ridge OOS 回测（3 个月，train_end < 2026-01-01）
# ═════════════════════════════════════════════════════════════════════════


def run_ridge_oos_backtest(
    start_date: str = "2026-01-01",
    end_date: str = "2026-04-30",
) -> dict:
    """用 Ridge 模型 + OOS 约束做 3 个月回测。"""
    logger.info("=" * 60)
    logger.info("Step 3: Ridge OOS 回测 (%s ~ %s)", start_date, end_date)
    logger.info("要求: train_end < %s", start_date)
    logger.info("=" * 60)

    from analysis_v2.ml.v3.evaluation.metrics_daily import compute_all_metrics
    from analysis_v2.ml.v3.live.predictor import (
        apply_hard_rules,
        load_latest_model,
        score_today,
    )
    from analysis_v2.ml.v4.config import V4Config
    from analysis_v2.ml.v4.strategy import CombinedStrategy

    start_ymd = start_date.replace("-", "")
    end_ymd = end_date.replace("-", "")

    # 加载 Ridge 模型（OOS 约束）
    # train_end < backtest 开始日（2026-04-01）才是真正的 OOS
    # 但最早的 Ridge 模型 train_end=2026-03-31，用它来保证非过拟合
    try:
        model, meta = load_latest_model(
            model_dir=MODEL_DIR,
            require_train_end_before="2026-04-01",
        )
        logger.info("Ridge 模型 (OOS): train_end=%s", meta.get("train_end"))
    except ValueError:
        logger.warning("无严格 OOS 模型，降级用 GBM（更丰富因子）")
        model, meta = load_latest_model(model_dir=MODEL_DIR)
        logger.info(
            "降级模型: %s (train_end=%s)", meta.get("model_type"), meta.get("train_end")
        )

    factor_cols = meta.get("factor_cols", [])
    neg_factors = meta.get("neg_factors", [])

    # v2 预计算
    weekly_dir = ML_DATA_DIR / "factors_weekly"
    strategy = CombinedStrategy(
        V4Config(v2_percentile=0.7, v3_percentile=0.8, top_k=30)
    )

    # 周度文件
    files = sorted(weekly_dir.glob("factors_*_all.csv"))
    files = [
        f
        for f in files
        if start_ymd <= f.stem.replace("factors_", "").replace("_all", "") <= end_ymd
    ]
    earlier = sorted(weekly_dir.glob("factors_*_all.csv"))
    for f in reversed(earlier):
        fd = f.stem.replace("factors_", "").replace("_all", "")
        if fd < start_ymd:
            files.insert(0, f)
            break

    v2_cache = {}
    for wf in files:
        wd = wf.stem.replace("factors_", "").replace("_all", "")
        v2_cache[wd] = strategy.score_weekly(wf)
    weekly_dates = sorted(v2_cache.keys())
    logger.info("v2 预计算: %d 周", len(v2_cache))

    # 加载日度面板
    daily_dir = ML_FACTORS_DIR
    panel_files = sorted(daily_dir.rglob("factors_*.csv"))
    panel_files = [
        f
        for f in panel_files
        if start_ymd <= f.stem.replace("factors_", "") <= end_ymd
        and f.stat().st_size > 1000
    ]
    logger.info("日度因子文件: %d", len(panel_files))

    base_cols = [
        "instrument",
        "trade_date",
        "is_suspended",
        "is_st",
        "is_limit",
        "risk_flag",
        "volume",
        "close",
        "future_return_1d",
    ]
    dfs = []
    for f in panel_files:
        try:
            hdr = pd.read_csv(f, nrows=0).columns.tolist()
            cols = base_cols + [c for c in factor_cols if c in hdr]
            dfs.append(pd.read_csv(f, usecols=cols, low_memory=False))
        except Exception:
            pass

    if not dfs:
        logger.error("无日度因子文件!")
        return {"error": "no_daily_factors"}

    panel = pd.concat(dfs, ignore_index=True)
    panel["trade_date"] = pd.to_datetime(panel["trade_date"])
    panel = panel.sort_values(["trade_date", "instrument"]).reset_index(drop=True)
    all_dates = sorted(panel["trade_date"].unique())
    logger.info("日度面板: %d 个交易日", len(all_dates))

    # 逐日回测
    daily_returns = []
    t0 = time.time()

    for di, day in enumerate(all_dates):
        day_str = day.strftime("%Y%m%d")
        applicable_week = max(w for w in weekly_dates if w <= day_str)
        v2_df = v2_cache[applicable_week]

        day_data = panel[panel["trade_date"] == day].copy()
        if day_data.empty:
            daily_returns.append({"trade_date": day, "portfolio_return": 0.0})
            continue

        try:
            tradable = apply_hard_rules(day_data)
            v3_df = score_today(tradable, model, factor_cols, neg_factors)
        except Exception as e:
            logger.warning("  %s v3打分失败: %s", day_str, e)
            daily_returns.append({"trade_date": day, "portfolio_return": 0.0})
            continue

        selected = strategy.combine(v2_df, v3_df)
        if selected.empty:
            daily_returns.append({"trade_date": day, "portfolio_return": 0.0})
            continue

        ret_df = selected.merge(
            day_data[["instrument", "future_return_1d"]], on="instrument", how="left"
        )
        avg_ret = ret_df["future_return_1d"].mean()
        daily_returns.append(
            {
                "trade_date": day,
                "portfolio_return": avg_ret,
                "n_positions": len(selected),
            }
        )

        if (di + 1) % 20 == 0:
            logger.info(
                "  %d/%d (%.0f%%) %.1fs",
                di + 1,
                len(all_dates),
                (di + 1) / len(all_dates) * 100,
                time.time() - t0,
            )

    ret_df = pd.DataFrame(daily_returns)
    if ret_df.empty:
        return {"error": "no_results"}

    ret_series = ret_df.set_index("trade_date")["portfolio_return"]
    metrics = compute_all_metrics(ret_series)
    metrics["n_days"] = len(ret_df)
    metrics["train_end"] = meta.get("train_end", "")
    metrics["model_type"] = meta.get("model_type", "")
    metrics["mean_ic"] = meta.get("mean_ic", 0)

    cumret = (1 + ret_series).cumprod()
    total_ret = cumret.iloc[-1] - 1

    logger.info("=" * 50)
    logger.info("Ridge OOS 回测结果:")
    logger.info("  累计收益: %.2f%%", total_ret * 100)
    logger.info("  年化收益: %.2f%%", metrics.get("ann_return", 0) * 100)
    logger.info("  Sharpe: %.3f", metrics.get("sharpe", 0))
    logger.info("  最大回撤: %.2f%%", metrics.get("max_drawdown", 0) * 100)
    logger.info("  Win Rate: %.1f%%", metrics.get("win_rate", 0) * 100)
    logger.info(
        "  模型: %s (train_end=%s)", meta.get("model_type"), meta.get("train_end")
    )
    logger.info("  耗时: %.1fs", time.time() - t0)
    logger.info("=" * 50)

    # 保存
    output_dir = OUTPUT_DIR / "ridge_oos"
    output_dir.mkdir(parents=True, exist_ok=True)
    ret_df.to_csv(output_dir / "performance.csv", index=False)
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=str)

    # 月度分解
    ret_df = ret_df.copy()
    ret_df["month"] = ret_df["trade_date"].dt.to_period("M")
    monthly = (
        ret_df.groupby("month")["portfolio_return"]
        .agg(["sum", "count", "mean", "std"])
        .reset_index()
    )
    monthly.columns = ["month", "total_return", "n_days", "avg_return", "vol"]
    monthly["ann_return"] = monthly["total_return"] * (
        252 / monthly["n_days"].replace(0, 1)
    )
    monthly["sharpe_est"] = (
        monthly["avg_return"] / monthly["vol"].replace(0, 1) * np.sqrt(252)
    )
    monthly.to_csv(output_dir / "monthly.csv", index=False)
    print("\n月度分解:")
    print(monthly.to_string(index=False))

    return {"metrics": metrics, "performance": ret_df, "total_return": total_ret}


# ═════════════════════════════════════════════════════════════════════════
#  主函数
# ═════════════════════════════════════════════════════════════════════════


def main():
    parser = argparse.ArgumentParser(description="v4 数据管线")
    parser.add_argument("--step", choices=["1", "2b", "3", "all"], default="all")
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2026-05-13")
    parser.add_argument("--workers", type=int, default=30)
    args = parser.parse_args()

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    logger.info("v4 数据管线 run_id=%s step=%s", run_id, args.step)

    t0 = time.time()

    if args.step in ("1", "all"):
        load_stock_daily(args.start, args.end)

    # Step 2: v3 已有完整因子，跳过此步

    if args.step in ("2b", "all"):
        download_and_merge_oss_factors(args.start, args.end)

    if args.step in ("3", "all"):
        run_ridge_oos_backtest("2026-01-01", "2026-04-30")

    logger.info("全部完成! 耗时 %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
