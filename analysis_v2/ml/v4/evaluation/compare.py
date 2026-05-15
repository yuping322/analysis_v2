"""
v2 / v3 / v4 对比评估

在相同回测区间分别跑三种策略, 输出对比表。

用法::

    python -m analysis_v2.ml.v4.evaluation.compare \\
        --start 2024-01-01 --end 2026-04-30
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import pandas as pd

from analysis_v2.core.config import PROJECT_ROOT
from analysis_v2.ml.v3.evaluation.metrics_daily import compute_all_metrics
from analysis_v2.ml.v3.live.predictor import (
    apply_hard_rules as _v3_hard_rules,
)

# v3
from analysis_v2.ml.v3.live.predictor import (
    load_latest_model as _v3_load_model,
)
from analysis_v2.ml.v3.live.predictor import (
    score_today as _v3_score,
)
from analysis_v2.ml.v4.backtest import (
    DEFAULT_DAILY_DIR,
    DEFAULT_MODEL_DIR,
    DEFAULT_WEEKLY_DIR,
    _find_weekly_files,
    _load_daily_panel,
)
from analysis_v2.ml.v4.config import V4Config
from analysis_v2.ml.v4.strategy import CombinedStrategy

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

OUTPUT_DIR = PROJECT_ROOT / "output" / "v4" / "comparison"


def run_v3_baseline(
    panel: pd.DataFrame,
    model,
    meta: dict,
    factor_cols: list[str],
    neg_factors: list[str],
    top_k: int = 50,
) -> pd.Series:
    """v3-only 基准: 每日按 ml_score 选 top_k, 等权收益。"""
    trade_dates = sorted(panel["trade_date"].unique())
    returns = []

    for day in trade_dates:
        day_data = panel[panel["trade_date"] == day].copy()
        try:
            tradable = _v3_hard_rules(day_data)
            scores = _v3_score(tradable, model, factor_cols, neg_factors)
        except Exception:
            returns.append({"trade_date": day, "return": 0.0})
            continue

        selected = scores.nlargest(top_k, "ml_score")["instrument"].tolist()
        ret = day_data[day_data["instrument"].isin(selected)]["future_return_1d"].mean()
        returns.append({"trade_date": day, "return": ret if pd.notna(ret) else 0.0})

    return pd.DataFrame(returns).set_index("trade_date")["return"]


def run_v2_baseline(
    panel: pd.DataFrame,
    weekly_dir: Path,
    start_ymd: str,
    end_ymd: str,
    top_k: int = 50,
) -> pd.Series:
    """v2-only 基准: 每日按 v2 预测选 top_k, 等权收益。"""
    strategy = CombinedStrategy(V4Config(v2_percentile=0.0, v3_percentile=0.0, top_k=top_k))
    weekly_files = _find_weekly_files(weekly_dir, start_ymd, end_ymd)

    v2_cache = {}
    for wf in weekly_files:
        wd = wf.stem.replace("factors_", "").replace("_all", "")
        v2_cache[wd] = strategy.score_weekly(wf)

    weekly_dates = sorted(v2_cache.keys())
    trade_dates = sorted(panel["trade_date"].unique())

    returns = []
    for day in trade_dates:
        day_str = day.strftime("%Y%m%d")
        applicable = max(w for w in weekly_dates if w <= day_str)
        v2_df = v2_cache[applicable]

        selected = v2_df.nlargest(top_k, "v2_prediction")["instrument"].tolist()
        ret = panel[(panel["trade_date"] == day) & (panel["instrument"].isin(selected))][
            "future_return_1d"
        ].mean()
        returns.append({"trade_date": day, "return": ret if pd.notna(ret) else 0.0})

    return pd.DataFrame(returns).set_index("trade_date")["return"]


def run_v4_strategy(
    panel: pd.DataFrame,
    config: V4Config,
    weekly_dir: Path,
    start_ymd: str,
    end_ymd: str,
    model,
    meta: dict,
) -> pd.Series:
    """v4 联合策略。"""
    strategy = CombinedStrategy(config)
    weekly_files = _find_weekly_files(weekly_dir, start_ymd, end_ymd)

    v2_cache = {}
    for wf in weekly_files:
        wd = wf.stem.replace("factors_", "").replace("_all", "")
        v2_cache[wd] = strategy.score_weekly(wf)

    weekly_dates = sorted(v2_cache.keys())
    factor_cols, neg_factors = meta["factor_cols"], meta.get("neg_factors", [])
    trade_dates = sorted(panel["trade_date"].unique())

    returns = []
    for day in trade_dates:
        day_str = day.strftime("%Y%m%d")
        applicable = max(w for w in weekly_dates if w <= day_str)
        v2_df = v2_cache[applicable]

        day_data = panel[panel["trade_date"] == day].copy()
        try:
            tradable = _v3_hard_rules(day_data)
            v3_df = _v3_score(tradable, model, factor_cols, neg_factors)
        except Exception:
            returns.append({"trade_date": day, "return": 0.0})
            continue

        selected = strategy.combine(v2_df, v3_df)
        if selected.empty:
            returns.append({"trade_date": day, "return": 0.0})
            continue

        insts = selected["instrument"].tolist()
        ret = day_data[day_data["instrument"].isin(insts)]["future_return_1d"].mean()
        returns.append({"trade_date": day, "return": ret if pd.notna(ret) else 0.0})

    return pd.DataFrame(returns).set_index("trade_date")["return"]


def main():
    parser = argparse.ArgumentParser(description="v2 / v3 / v4 对比评估")
    parser.add_argument("--start", default="2025-01-01")
    parser.add_argument("--end", default="2026-04-30")
    parser.add_argument("--v2-percentile", type=float, default=0.7)
    parser.add_argument("--v3-percentile", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=30)
    args = parser.parse_args()

    start_ymd = args.start.replace("-", "")
    end_ymd = args.end.replace("-", "")

    # 加载模型
    model, meta = _v3_load_model(
        model_dir=DEFAULT_MODEL_DIR,
        require_train_end_before=pd.Timestamp(args.start),
    )
    factor_cols = meta["factor_cols"]
    neg_factors = meta.get("neg_factors", [])

    # 加载面板
    panel = _load_daily_panel(DEFAULT_DAILY_DIR, start_ymd, end_ymd, factor_cols)

    config = V4Config(
        v2_percentile=args.v2_percentile,
        v3_percentile=args.v3_percentile,
        top_k=args.top_k,
    )

    logger.info("运行 v3-only 基准 …")
    t0 = time.time()
    v3_ret = run_v3_baseline(panel, model, meta, factor_cols, neg_factors, top_k=args.top_k)
    logger.info("  done (%.1fs)", time.time() - t0)

    logger.info("运行 v2-only 基准 …")
    t0 = time.time()
    v2_ret = run_v2_baseline(
        panel, DEFAULT_WEEKLY_DIR, start_ymd, end_ymd, top_k=args.top_k
    )
    logger.info("  done (%.1fs)", time.time() - t0)

    logger.info("运行 v4 联合策略 …")
    t0 = time.time()
    v4_ret = run_v4_strategy(
        panel, config, DEFAULT_WEEKLY_DIR, start_ymd, end_ymd, model, meta
    )
    logger.info("  done (%.1fs)", time.time() - t0)

    # 对比表
    results = {}
    for name, series in [("v2_only", v2_ret), ("v3_only", v3_ret), ("v4_combined", v4_ret)]:
        metrics = compute_all_metrics(series)
        results[name] = {
            "ann_return": metrics.get("ann_return", 0),
            "sharpe": metrics.get("sharpe", 0),
            "max_drawdown": metrics.get("max_drawdown", 0),
            "volatility": metrics.get("volatility", 0),
            "win_rate": metrics.get("win_rate", 0),
            "calmar": metrics.get("calmar", 0),
            "n_days": len(series),
        }

    # 打印
    sep = "=" * 80
    print(f"\n{sep}")
    print(f"  策略对比: v2-only vs v3-only vs v4 联合  ({args.start} ~ {args.end})")
    print(sep)
    print(f"{'指标':<20} {'v2-only':>12} {'v3-only':>12} {'v4 联合':>12}")
    print("-" * 60)
    for metric in ["ann_return", "sharpe", "max_drawdown", "volatility", "win_rate", "calmar", "n_days"]:
        vals = []
        for name in ["v2_only", "v3_only", "v4_combined"]:
            v = results[name][metric]
            if metric in ("ann_return", "max_drawdown", "volatility"):
                vals.append(f"{v * 100:>10.2f}%")
            elif metric == "win_rate":
                vals.append(f"{v * 100:>10.1f}%")
            elif metric == "n_days":
                vals.append(f"{int(v):>10d}")
            else:
                vals.append(f"{v:>10.4f}")
        print(f"{metric:<20} {vals[0]} {vals[1]} {vals[2]}")
    print(sep)

    # 保存
    out_dir = Path(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")

    comparison_df = pd.DataFrame(results).T
    comparison_df.to_csv(out_dir / f"comparison_{run_id}.csv")

    v3_ret.to_frame("return").to_csv(out_dir / f"v3_returns_{run_id}.csv")
    v2_ret.to_frame("return").to_csv(out_dir / f"v2_returns_{run_id}.csv")
    v4_ret.to_frame("return").to_csv(out_dir / f"v4_returns_{run_id}.csv")

    logger.info("对比结果已保存: %s", out_dir)


if __name__ == "__main__":
    main()
