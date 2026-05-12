"""
v4 历史回测 — v2(周级) + v3(天级) 联合择时

加载历史周度/天度因子, 逐日模拟联合策略, 输出绩效指标。

用法::

    python -m analysis_v2.ml.v4.backtest --start 2024-01-01 --end 2026-04-30
    python -m analysis_v2.ml.v4.backtest --v2-percentile 0.7 --v3-percentile 0.8 --top-k 30
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.core.config import CACHE_DIR, PROJECT_ROOT, TRADING_DAYS_PER_YEAR
from analysis_v2.ml.v4.config import V4Config, DEFAULT_V4_CONFIG
from analysis_v2.ml.v4.strategy import CombinedStrategy

# v3 评估指标
from analysis_v2.ml.v3.evaluation.metrics_daily import compute_all_metrics

# v3 规则过滤 & 打分
from analysis_v2.ml.v3.live.predictor import (
    apply_hard_rules as _v3_apply_hard_rules,
    score_today as _v3_score_today,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ── 默认路径 ────────────────────────────────────────────────────────────
DEFAULT_WEEKLY_DIR = (
    Path(__file__).parent.parent / "data" / "weekly_factors"
).resolve()
DEFAULT_DAILY_DIR = CACHE_DIR / "ml_data" / "factors"
DEFAULT_MODEL_DIR = CACHE_DIR / "ml_models" / "v3"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output" / "v4" / "backtest"


# ═════════════════════════════════════════════════════════════════════════
#  数据加载
# ═════════════════════════════════════════════════════════════════════════


def _find_weekly_files(
    weekly_dir: Path, start_ymd: str, end_ymd: str
) -> list[Path]:
    """按日期范围查找周度因子文件。"""
    files = sorted(weekly_dir.glob("factors_*_all.csv"))
    result = []
    for f in files:
        date_str = f.stem.replace("factors_", "").replace("_all", "")
        if start_ymd <= date_str <= end_ymd:
            result.append(f)
    return result


def _load_daily_panel(
    daily_dir: Path,
    start_ymd: str,
    end_ymd: str,
    factor_cols: list[str] | None = None,
) -> pd.DataFrame:
    """加载天度因子面板。"""
    files = sorted(daily_dir.rglob("factors_*.csv"))
    files = [
        f
        for f in files
        if start_ymd <= f.stem.replace("factors_", "") <= end_ymd
        and f.stat().st_size > 1000
    ]
    if not files:
        raise FileNotFoundError(
            f"无天度因子文件: {daily_dir} ({start_ymd} ~ {end_ymd})"
        )

    logger.info("加载天度面板: %d 个文件 (%s ~ %s)", len(files), files[0].stem, files[-1].stem)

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
    for f in files:
        try:
            header = pd.read_csv(f, nrows=0).columns.tolist()
            load_cols = base_cols + (
                [c for c in factor_cols if c in header] if factor_cols else []
            )
            df = pd.read_csv(f, usecols=load_cols, low_memory=False)
            dfs.append(df)
        except Exception as e:
            logger.warning("跳过 %s: %s", f.name, e)

    panel = pd.concat(dfs, ignore_index=True)
    panel["trade_date"] = pd.to_datetime(panel["trade_date"])
    panel = panel.sort_values(["trade_date", "instrument"]).reset_index(drop=True)
    logger.info(
        "面板 shape=%s, 交易日=%d, 股票=%d",
        panel.shape,
        panel["trade_date"].nunique(),
        panel["instrument"].nunique(),
    )
    return panel


# ═════════════════════════════════════════════════════════════════════════
#  核心回测
# ═════════════════════════════════════════════════════════════════════════


def run_backtest(
    config: V4Config,
    start_date: str,
    end_date: str,
    weekly_dir: Path,
    daily_dir: Path,
    model_dir: Path,
) -> dict:
    """运行 v4 历史回测。

    Returns
    -------
    dict: {
        "config": {...},
        "performance": pd.DataFrame,
        "metrics": {...},
        "daily_positions": pd.DataFrame,
        "summary": {...}
    }
    """
    start_ymd = start_date.replace("-", "")
    end_ymd = end_date.replace("-", "")

    # ── 1. 加载 v3 模型（默认使用最新; 可指定 --model-train-end-before 做 OOS） ─
    from analysis_v2.ml.v3.live.predictor import load_latest_model

    logger.info("加载 v3 模型 (from %s) …", model_dir)
    if model_dir and str(model_dir) != "None":
        model, meta = load_latest_model(model_dir=model_dir)
    else:
        model, meta = load_latest_model()
    factor_cols = meta.get("factor_cols", [])
    neg_factors = meta.get("neg_factors", [])
    if pd.Timestamp(meta.get("train_end", "2000-01-01")) >= pd.Timestamp(start_date):
        logger.warning(
            "模型 train_end(%s) >= 回测起始(%s), 存在未来信息泄漏风险!",
            meta.get("train_end", "?"), start_date,
        )
    logger.info(
        "v3 模型: type=%s, train_end=%s, factors=%d, mean_ic=%.4f",
        meta.get("model_type", "?"),
        meta.get("train_end", "?"),
        len(factor_cols),
        meta.get("mean_ic", 0),
    )

    # ── 2. 加载天度面板 ────────────────────────────────────────────────
    panel = _load_daily_panel(daily_dir, start_ymd, end_ymd, factor_cols)
    all_trade_dates = sorted(panel["trade_date"].unique())

    # ── 3. 预计算 v2 周度打分 ──────────────────────────────────────────
    strategy = CombinedStrategy(config)
    weekly_files = _find_weekly_files(weekly_dir, start_ymd, end_ymd)
    # 额外加载一个最接近 start 之前的周, 用于覆盖 start 附近的交易日
    earlier_files = sorted(weekly_dir.glob("factors_*_all.csv"))
    for f in reversed(earlier_files):
        fd = f.stem.replace("factors_", "").replace("_all", "")
        if fd < start_ymd:
            weekly_files.insert(0, f)
            break

    v2_cache: dict[str, pd.DataFrame] = {}  # {weekly_date_str: v2_df}
    for wf in weekly_files:
        wd = wf.stem.replace("factors_", "").replace("_all", "")
        logger.info("预计算 v2: %s (%s)", wf.name, wd)
        v2_cache[wd] = strategy.score_weekly(wf)

    weekly_dates_sorted = sorted(v2_cache.keys())
    logger.info("周度日期范围: %s ~ %s (%d 周)", weekly_dates_sorted[0], weekly_dates_sorted[-1], len(weekly_dates_sorted))

    # ── 4. 逐日回测 ────────────────────────────────────────────────────
    daily_positions = []
    daily_returns = []

    t0 = time.time()

    # 用于周转率: 记录上一天的持仓
    prev_holdings: set[str] = set()

    for day_idx, day in enumerate(all_trade_dates):
        day_str = day.strftime("%Y%m%d")

        # 4a. 找到适用的周度 v2 分
        applicable_week = max(w for w in weekly_dates_sorted if w <= day_str)
        v2_df = v2_cache[applicable_week]

        # 4b. 取当日天度数据
        day_data = panel[panel["trade_date"] == day].copy()
        if day_data.empty:
            continue

        # 4c. v3 打分
        try:
            tradable_df = _v3_apply_hard_rules(day_data)
            v3_df = _v3_score_today(tradable_df, model, factor_cols, neg_factors)
        except Exception as e:
            logger.warning("  %s v3 打分失败: %s", day_str, e)
            continue

        # 4d. 合并
        selected = strategy.combine(v2_df, v3_df)
        if selected.empty:
            # 空仓
            daily_positions.append(
                {"trade_date": day, "n_positions": 0, "instruments": ""}
            )
            daily_returns.append(
                {"trade_date": day, "portfolio_return": 0.0}
            )
            prev_holdings = set()
            continue

        # 4e. 记录持仓
        instruments = selected["instrument"].tolist()
        current_holdings = set(instruments)

        # 周转率: 新入池中不在上一期持仓中的比例
        new_entries = current_holdings - prev_holdings
        turnover = len(new_entries) / len(current_holdings) if current_holdings else 0

        daily_positions.append(
            {
                "trade_date": day,
                "n_positions": len(instruments),
                "instruments": ",".join(sorted(instruments)),
                "turnover": turnover,
                "applicable_week": applicable_week,
            }
        )

        # 4f. 计算组合收益 (future_return_1d 代表 T→T+1 收益)
        selected_with_ret = selected.merge(
            day_data[["instrument", "future_return_1d"]],
            on="instrument",
            how="left",
        )
        avg_return = selected_with_ret["future_return_1d"].mean()
        daily_returns.append(
            {"trade_date": day, "portfolio_return": avg_return}
        )

        prev_holdings = current_holdings

        if (day_idx + 1) % 60 == 0:
            elapsed = time.time() - t0
            logger.info(
                "  回测进度: %d/%d 日 (%.1f%%) 耗时 %.1fs",
                day_idx + 1,
                len(all_trade_dates),
                (day_idx + 1) / len(all_trade_dates) * 100,
                elapsed,
            )

    logger.info("回测完成: %d 个交易日, 耗时 %.1fs", len(daily_returns), time.time() - t0)

    # ── 5. 绩效分析 ────────────────────────────────────────────────────
    ret_df = pd.DataFrame(daily_returns)
    pos_df = pd.DataFrame(daily_positions)

    if ret_df.empty:
        logger.warning("无回测结果!")
        return {"config": asdict(config), "error": "无回测结果"}

    ret_series = ret_df.set_index("trade_date")["portfolio_return"]

    # 使用 v3 评估指标
    metrics = compute_all_metrics(ret_series)
    logger.info(
        "绩效: 年化=%.2f%%, Sharpe=%.2f, 最大回撤=%.2f%%, 正收益率=%.1f%%",
        metrics.get("ann_return", 0) * 100,
        metrics.get("sharpe", 0),
        metrics.get("max_drawdown", 0) * 100,
        metrics.get("win_rate", 0) * 100,
    )

    avg_pos = pos_df["n_positions"].mean()
    avg_turnover = pos_df["turnover"].mean() if "turnover" in pos_df.columns else 0
    logger.info("平均持仓: %.1f 支, 日均周转率: %.1f%%", avg_pos, avg_turnover * 100)

    # ── 6. 汇总 ────────────────────────────────────────────────────────
    summary = {
        "run_id": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "config": asdict(config),
        "date_range": {"start": start_date, "end": end_date},
        "metrics": metrics,
        "avg_positions": float(avg_pos),
        "avg_turnover": float(avg_turnover),
        "v3_model": {
            "type": meta.get("model_type", ""),
            "train_end": meta.get("train_end", ""),
            "mean_ic": meta.get("mean_ic", 0),
        },
        "n_trade_days": len(ret_df),
        "n_weekly_files": len(weekly_files),
    }

    return {
        "config": config,
        "performance": ret_df,
        "metrics": metrics,
        "daily_positions": pos_df,
        "summary": summary,
    }


# ── CLI ───────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="v4 联合策略回测: v2(周级) + v3(天级) 双阈值选股"
    )
    parser.add_argument("--start", default="2025-01-01", help="回测起始日期")
    parser.add_argument("--end", default="2026-04-30", help="回测结束日期")
    parser.add_argument("--v2-percentile", type=float, default=0.7)
    parser.add_argument("--v3-percentile", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=30)
    parser.add_argument("--weighting", choices=["equal", "score_weighted"], default="equal")
    parser.add_argument("--weekly-dir", type=str, default=str(DEFAULT_WEEKLY_DIR))
    parser.add_argument("--daily-dir", type=str, default=str(DEFAULT_DAILY_DIR))
    parser.add_argument("--model-dir", type=str, default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    args = parser.parse_args()

    config = V4Config(
        v2_percentile=args.v2_percentile,
        v3_percentile=args.v3_percentile,
        top_k=args.top_k,
        weighting=args.weighting,
    )

    logger.info("=" * 60)
    logger.info("v4 回测: %s ~ %s", args.start, args.end)
    logger.info("v2_percentile=%.2f, v3_percentile=%.2f, top_k=%d", config.v2_percentile, config.v3_percentile, config.top_k)
    logger.info("=" * 60)

    result = run_backtest(
        config=config,
        start_date=args.start,
        end_date=args.end,
        weekly_dir=Path(args.weekly_dir),
        daily_dir=Path(args.daily_dir),
        model_dir=Path(args.model_dir),
    )

    # 保存
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = result["summary"]["run_id"]

    if "error" not in result:
        result["performance"].to_csv(
            output_dir / f"v4_performance_{run_id}.csv", index=False
        )
        result["daily_positions"].to_csv(
            output_dir / f"v4_positions_{run_id}.csv", index=False
        )

    summary_path = output_dir / f"v4_summary_{run_id}.json"
    with open(summary_path, "w") as f:
        json.dump(result["summary"], f, indent=2, ensure_ascii=False, default=str)

    logger.info("回测结果已保存: %s", output_dir)


if __name__ == "__main__":
    main()
