"""
v4 综合分析脚本

1. OOS 回测 — 用训练截止日之前的模型，消除 look-ahead bias
2. 参数敏感性 — v2_percentile × v3_percentile × top_k 网格搜索
3. v2-only / v3-only / v4 对比

用法::

    python -m analysis_v2.ml.v4.full_analysis
    python -m analysis_v2.ml.v4.full_analysis --start 2026-01-01 --end 2026-04-30
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import pandas as pd

from analysis_v2.core.config import CACHE_DIR, PROJECT_ROOT
from analysis_v2.ml.v3.evaluation.metrics_daily import compute_all_metrics
from analysis_v2.ml.v4.config import V4Config
from analysis_v2.ml.v4.strategy import CombinedStrategy

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ── 路径 ─────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
PROJECT_ROOT_DIR = BASE_DIR.parent.parent.parent
DEFAULT_WEEKLY_DIR = BASE_DIR.parent / "data" / "weekly_factors"
DEFAULT_DAILY_DIR = CACHE_DIR / "ml_data" / "factors"
DEFAULT_MODEL_DIR = CACHE_DIR / "ml_models" / "v3"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output" / "v4" / "full_analysis"


# ═════════════════════════════════════════════════════════════════════════════
#  数据加载（与 backtest.py 相同）
# ═════════════════════════════════════════════════════════════════════════════


def _find_weekly_files(
    weekly_dir: Path, start_ymd: str, end_ymd: str
) -> list[Path]:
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
    base_cols = [
        "instrument", "trade_date", "is_suspended", "is_st", "is_limit",
        "risk_flag", "volume", "close", "future_return_1d",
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
        except Exception:
            pass
    panel = pd.concat(dfs, ignore_index=True)
    panel["trade_date"] = pd.to_datetime(panel["trade_date"])
    panel = panel.sort_values(["trade_date", "instrument"]).reset_index(drop=True)
    return panel


# ═════════════════════════════════════════════════════════════════════════════
#  回测引擎（支持指定模型）
# ═════════════════════════════════════════════════════════════════════════════

def run_backtest_engine(
    config: V4Config,
    start_date: str,
    end_date: str,
    weekly_dir: Path,
    daily_dir: Path,
    model_dir: Path,
    require_train_end_before: str | None = None,
    label: str = "v4",
) -> dict:
    """通用回测引擎，支持 OOS 约束。"""
    from analysis_v2.ml.v3.live.predictor import (
        apply_hard_rules as _v3_apply_hard_rules,
    )
    from analysis_v2.ml.v3.live.predictor import load_latest_model
    from analysis_v2.ml.v3.live.predictor import (
        score_today as _v3_score_today,
    )

    start_ymd = start_date.replace("-", "")
    end_ymd = end_date.replace("-", "")

    # 加载模型
    if require_train_end_before:
        model, meta = load_latest_model(
            model_dir=model_dir,
            require_train_end_before=require_train_end_before,
        )
        logger.info(
            "[%s] OOS 模型: train_end=%s (要求 < %s)",
            label, meta.get("train_end", "?"), require_train_end_before,
        )
    else:
        model, meta = load_latest_model(model_dir=model_dir)
        logger.info(
            "[%s] 最新模型: %s (train_end=%s)",
            label, meta.get("model_type", "?"), meta.get("train_end", "?"),
        )

    factor_cols = meta.get("factor_cols", [])
    neg_factors = meta.get("neg_factors", [])

    # 检查 look-ahead
    train_end = pd.Timestamp(meta.get("train_end", "2000-01-01"))
    if train_end >= pd.Timestamp(start_date):
        logger.warning(
            "[%s] 模型 train_end(%s) >= 回测起始(%s), 存在 look-ahead bias!",
            label, meta.get("train_end", "?"), start_date,
        )

    panel = _load_daily_panel(daily_dir, start_ymd, end_ymd, factor_cols)
    all_trade_dates = sorted(panel["trade_date"].unique())

    # 预计算 v2
    strategy = CombinedStrategy(config)
    weekly_files = _find_weekly_files(weekly_dir, start_ymd, end_ymd)
    # 补充 start 之前最近的周
    earlier_files = sorted(weekly_dir.glob("factors_*_all.csv"))
    for f in reversed(earlier_files):
        fd = f.stem.replace("factors_", "").replace("_all", "")
        if fd < start_ymd:
            weekly_files.insert(0, f)
            break

    v2_cache: dict[str, pd.DataFrame] = {}
    for wf in weekly_files:
        wd = wf.stem.replace("factors_", "").replace("_all", "")
        v2_cache[wd] = strategy.score_weekly(wf)

    weekly_dates_sorted = sorted(v2_cache.keys())

    daily_returns = []
    prev_holdings: set = set()
    t0 = time.time()

    for day_idx, day in enumerate(all_trade_dates):
        day_str = day.strftime("%Y%m%d")
        applicable_week = max(w for w in weekly_dates_sorted if w <= day_str)
        v2_df = v2_cache[applicable_week]

        day_data = panel[panel["trade_date"] == day].copy()
        if day_data.empty:
            continue

        try:
            tradable_df = _v3_apply_hard_rules(day_data)
            v3_df = _v3_score_today(tradable_df, model, factor_cols, neg_factors)
        except Exception as e:
            logger.warning("[%s] %s v3打分失败: %s", label, day_str, e)
            continue

        selected = strategy.combine(v2_df, v3_df)
        if selected.empty:
            daily_returns.append({"trade_date": day, "portfolio_return": 0.0})
            prev_holdings = set()
            continue

        selected_with_ret = selected.merge(
            day_data[["instrument", "future_return_1d"]],
            on="instrument", how="left",
        )
        avg_return = selected_with_ret["future_return_1d"].mean()
        daily_returns.append({"trade_date": day, "portfolio_return": avg_return})
        prev_holdings = set(selected["instrument"].tolist())

        if (day_idx + 1) % 60 == 0:
            logger.info(
                "  [%s] %d/%d 日 (%.0f%%) %.1fs",
                label, day_idx + 1, len(all_trade_dates),
                (day_idx + 1) / len(all_trade_dates) * 100,
                time.time() - t0,
            )

    ret_df = pd.DataFrame(daily_returns)
    if ret_df.empty:
        return {"label": label, "error": "无结果", "config": asdict(config)}

    ret_series = ret_df.set_index("trade_date")["portfolio_return"]
    metrics = compute_all_metrics(ret_series)
    metrics["n_days"] = len(ret_df)
    metrics["train_end"] = meta.get("train_end", "")
    metrics["model_type"] = meta.get("model_type", "")
    metrics["mean_ic"] = meta.get("mean_ic", 0)

    logger.info(
        "[%s] 完成: 年化=%.2f%%, Sharpe=%.2f, 最大回撤=%.2f%%, 交易天数=%d, 耗时=%.1fs",
        label,
        metrics.get("ann_return", 0) * 100,
        metrics.get("sharpe", 0),
        metrics.get("max_drawdown", 0) * 100,
        len(ret_df),
        time.time() - t0,
    )

    return {
        "label": label,
        "config": asdict(config),
        "metrics": metrics,
        "performance": ret_df,
        "train_end": meta.get("train_end", ""),
        "model_type": meta.get("model_type", ""),
    }


# ═════════════════════════════════════════════════════════════════════════════
#  v2-only 回测（只用周级因子打分，不做天级 ML）
# ═════════════════════════════════════════════════════════════════════════════

def run_v2_only_backtest(
    config: V4Config,
    start_date: str,
    end_date: str,
    weekly_dir: Path,
    daily_dir: Path,
    label: str = "v2_only",
) -> dict:
    """v2-only 回测：只用周级因子，不做天级 ML。"""
    start_ymd = start_date.replace("-", "")
    end_ymd = end_date.replace("-", "")

    strategy = CombinedStrategy(config)
    weekly_files = _find_weekly_files(weekly_dir, start_ymd, end_ymd)
    earlier_files = sorted(weekly_dir.glob("factors_*_all.csv"))
    for f in reversed(earlier_files):
        fd = f.stem.replace("factors_", "").replace("_all", "")
        if fd < start_ymd:
            weekly_files.insert(0, f)
            break

    v2_cache: dict[str, pd.DataFrame] = {}
    for wf in weekly_files:
        wd = wf.stem.replace("factors_", "").replace("_all", "")
        v2_df = strategy.score_weekly(wf)
        # v2-only: 直接按 v2_pct_rank 取 top_k
        v2_df["combined_score"] = v2_df["v2_pct_rank"]
        top_n = min(config.top_k, len(v2_df))
        v2_df = v2_df.nlargest(top_n, "combined_score").copy()
        v2_df["weight"] = 1.0 / len(v2_df) if len(v2_df) > 0 else 0
        v2_cache[wd] = v2_df

    weekly_dates_sorted = sorted(v2_cache.keys())

    panel = _load_daily_panel(daily_dir, start_ymd, end_ymd)
    all_trade_dates = sorted(panel["trade_date"].unique())

    daily_returns = []
    prev_holdings: set = set()
    t0 = time.time()

    for day_idx, day in enumerate(all_trade_dates):
        day_str = day.strftime("%Y%m%d")
        applicable_week = max(w for w in weekly_dates_sorted if w <= day_str)
        v2_df = v2_cache[applicable_week]

        day_data = panel[panel["trade_date"] == day].copy()
        if day_data.empty:
            continue

        if v2_df.empty:
            daily_returns.append({"trade_date": day, "portfolio_return": 0.0})
            prev_holdings = set()
            continue

        selected_with_ret = v2_df.merge(
            day_data[["instrument", "future_return_1d"]],
            on="instrument", how="left",
        )
        avg_return = selected_with_ret["future_return_1d"].mean()
        daily_returns.append({"trade_date": day, "portfolio_return": avg_return})
        prev_holdings = set(v2_df["instrument"].tolist())

    ret_df = pd.DataFrame(daily_returns)
    if ret_df.empty:
        return {"label": label, "error": "无结果", "config": asdict(config)}

    ret_series = ret_df.set_index("trade_date")["portfolio_return"]
    metrics = compute_all_metrics(ret_series)
    metrics["n_days"] = len(ret_df)

    logger.info(
        "[%s] 完成: 年化=%.2f%%, Sharpe=%.2f, 最大回撤=%.2f%%",
        label,
        metrics.get("ann_return", 0) * 100,
        metrics.get("sharpe", 0),
        metrics.get("max_drawdown", 0) * 100,
    )

    return {
        "label": label,
        "config": asdict(config),
        "metrics": metrics,
        "performance": ret_df,
    }


# ═════════════════════════════════════════════════════════════════════════════
#  v3-only 回测（只用天级 ML，不做周级过滤）
# ═════════════════════════════════════════════════════════════════════════════

def run_v3_only_backtest(
    config: V4Config,
    start_date: str,
    end_date: str,
    daily_dir: Path,
    model_dir: Path,
    require_train_end_before: str | None = None,
    label: str = "v3_only",
) -> dict:
    """v3-only 回测：只用天级 ML，不做周级过滤。"""
    from analysis_v2.ml.v3.live.predictor import (
        apply_hard_rules as _v3_apply_hard_rules,
    )
    from analysis_v2.ml.v3.live.predictor import load_latest_model
    from analysis_v2.ml.v3.live.predictor import (
        score_today as _v3_score_today,
    )

    start_ymd = start_date.replace("-", "")
    end_ymd = end_date.replace("-", "")

    if require_train_end_before:
        model, meta = load_latest_model(
            model_dir=model_dir,
            require_train_end_before=require_train_end_before,
        )
    else:
        model, meta = load_latest_model(model_dir=model_dir)

    factor_cols = meta.get("factor_cols", [])
    neg_factors = meta.get("neg_factors", [])

    panel = _load_daily_panel(daily_dir, start_ymd, end_ymd, factor_cols)
    all_trade_dates = sorted(panel["trade_date"].unique())

    daily_returns = []
    t0 = time.time()

    for day_idx, day in enumerate(all_trade_dates):
        day_data = panel[panel["trade_date"] == day].copy()
        if day_data.empty:
            continue

        try:
            tradable_df = _v3_apply_hard_rules(day_data)
            v3_df = _v3_score_today(tradable_df, model, factor_cols, neg_factors)
        except Exception:
            daily_returns.append({"trade_date": day, "portfolio_return": 0.0})
            continue

        if v3_df.empty:
            daily_returns.append({"trade_date": day, "portfolio_return": 0.0})
            continue

        # v3-only: 按 score_pct 取 top_k
        top_n = min(config.top_k, len(v3_df))
        top = v3_df.nlargest(top_n, "score_pct").copy()
        top["weight"] = 1.0 / len(top)

        selected_with_ret = top.merge(
            day_data[["instrument", "future_return_1d"]],
            on="instrument", how="left",
        )
        avg_return = selected_with_ret["future_return_1d"].mean()
        daily_returns.append({"trade_date": day, "portfolio_return": avg_return})

    ret_df = pd.DataFrame(daily_returns)
    if ret_df.empty:
        return {"label": label, "error": "无结果", "config": asdict(config)}

    ret_series = ret_df.set_index("trade_date")["portfolio_return"]
    metrics = compute_all_metrics(ret_series)
    metrics["n_days"] = len(ret_df)
    metrics["train_end"] = meta.get("train_end", "")
    metrics["model_type"] = meta.get("model_type", "")

    logger.info(
        "[%s] 完成: 年化=%.2f%%, Sharpe=%.2f, 最大回撤=%.2f%%",
        label,
        metrics.get("ann_return", 0) * 100,
        metrics.get("sharpe", 0),
        metrics.get("max_drawdown", 0) * 100,
    )

    return {
        "label": label,
        "config": asdict(config),
        "metrics": metrics,
        "performance": ret_df,
        "train_end": meta.get("train_end", ""),
        "model_type": meta.get("model_type", ""),
    }


# ═════════════════════════════════════════════════════════════════════════════
#  1. OOS 回测
# ═════════════════════════════════════════════════════════════════════════════

def run_oos_analysis(
    start_date: str,
    end_date: str,
    weekly_dir: Path,
    daily_dir: Path,
    model_dir: Path,
    output_dir: Path,
) -> pd.DataFrame:
    """任务1: OOS 回测 — 用训练截止日之前的模型。"""
    logger.info("=" * 70)
    logger.info("任务1: OOS 回测 (回测区间: %s ~ %s)", start_date, end_date)
    logger.info("使用 train_end < %s 的模型，避免 look-ahead bias", start_date)
    logger.info("=" * 70)

    config = V4Config(v2_percentile=0.7, v3_percentile=0.8, top_k=30)

    try:
        result = run_backtest_engine(
            config=config,
            start_date=start_date,
            end_date=end_date,
            weekly_dir=weekly_dir,
            daily_dir=daily_dir,
            model_dir=model_dir,
            require_train_end_before=start_date,
            label="v4_OOS",
        )
        has_result = "error" not in result
    except ValueError as e:
        logger.error("OOS 回测失败: %s", e)
        has_result = False

    if not has_result:
        logger.warning("OOS 回测无合法模型，降级使用最新模型（结果仅供参考）")
        result = run_backtest_engine(
            config=config,
            start_date=start_date,
            end_date=end_date,
            weekly_dir=weekly_dir,
            daily_dir=daily_dir,
            model_dir=model_dir,
            require_train_end_before=None,
            label="v4_latest",
        )
        has_result = "error" not in result

    if has_result:
        ret_df = result.get("performance", pd.DataFrame())
        if not ret_df.empty:
            cumret = (1 + ret_df.set_index("trade_date")["portfolio_return"]).cumprod()
            logger.info("OOS 累计收益: %.2f%%", (cumret.iloc[-1] - 1) * 100)

    # 保存
    if has_result:
        result["performance"].to_csv(
            output_dir / "oos_performance.csv", index=False
        )
        with open(output_dir / "oos_metrics.json", "w") as f:
            json.dump(result["metrics"], f, indent=2, default=str)

    return pd.DataFrame([result["metrics"]]) if has_result else pd.DataFrame()


# ═════════════════════════════════════════════════════════════════════════════
#  2. 参数敏感性分析
# ═════════════════════════════════════════════════════════════════════════════

def run_sensitivity_analysis(
    start_date: str,
    end_date: str,
    weekly_dir: Path,
    daily_dir: Path,
    model_dir: Path,
    output_dir: Path,
) -> pd.DataFrame:
    """任务2: 参数敏感性 — v2_percentile × v3_percentile × top_k 网格搜索。"""
    logger.info("=" * 70)
    logger.info("任务2: 参数敏感性分析")
    logger.info("=" * 70)

    v2_ps = [0.6, 0.7, 0.8, 0.9]
    v3_ps = [0.7, 0.8, 0.9]
    top_ks = [20, 30, 50]

    results = []
    total = len(v2_ps) * len(v3_ps) * len(top_ks)
    done = 0

    for vp, v3p, tk in itertools.product(v2_ps, v3_ps, top_ks):
        done += 1
        config = V4Config(v2_percentile=vp, v3_percentile=v3p, top_k=tk)
        label = f"v4_v2p{vp}_v3p{v3p}_k{tk}"

        try:
            r = run_backtest_engine(
                config=config,
                start_date=start_date,
                end_date=end_date,
                weekly_dir=weekly_dir,
                daily_dir=daily_dir,
                model_dir=model_dir,
                require_train_end_before=start_date,
                label=label,
            )
        except ValueError:
            # 无 OOS 模型，降级用最新模型
            logger.info("[%s] 无 OOS 模型，降级使用最新模型", label)
            r = run_backtest_engine(
                config=config,
                start_date=start_date,
                end_date=end_date,
                weekly_dir=weekly_dir,
                daily_dir=daily_dir,
                model_dir=model_dir,
                require_train_end_before=None,
                label=label,
            )
        except Exception as e:
            logger.warning("[%s] 失败: %s", label, e)
            continue

        if "error" in r:
            continue

        m = r["metrics"]
        row = {
            "v2_percentile": vp,
            "v3_percentile": v3p,
            "top_k": tk,
            "ann_return_pct": round(m.get("ann_return", 0) * 100, 2),
            "sharpe": round(m.get("sharpe", 0), 3),
            "max_drawdown_pct": round(m.get("max_drawdown", 0) * 100, 2),
            "ann_vol_pct": round(m.get("ann_vol", 0) * 100, 2),
            "win_rate_pct": round(m.get("win_rate", 0) * 100, 1),
            "calmar": round(m.get("calmar", 0), 2),
            "n_days": m.get("n_days", 0),
            "sortino": round(m.get("sortino", 0), 2),
            "train_end": m.get("train_end", ""),
        }
        results.append(row)
        logger.info(
            "[%d/%d] v2p=%.1f v3p=%.1f k=%d → 年化=%.1f%% Sharpe=%.2f",
            done, total, vp, v3p, tk, row["ann_return_pct"], row["sharpe"],
        )

    df = pd.DataFrame(results)
    if not df.empty:
        df = df.sort_values("sharpe", ascending=False).reset_index(drop=True)
        df.to_csv(output_dir / "sensitivity_results.csv", index=False)
        logger.info("\n参数敏感性结果（按 Sharpe 排序）:\n%s", df.to_string(index=False))
    else:
        logger.warning("参数敏感性分析无有效结果")
    return df


# ═════════════════════════════════════════════════════════════════════════════
#  3. v2 / v3 / v4 对比
# ═════════════════════════════════════════════════════════════════════════════

def run_comparison(
    start_date: str,
    end_date: str,
    weekly_dir: Path,
    daily_dir: Path,
    model_dir: Path,
    output_dir: Path,
) -> pd.DataFrame:
    """任务3: v2-only / v3-only / v4 对比（相同回测区间 + OOS 模型）。"""
    logger.info("=" * 70)
    logger.info("任务3: v2-only / v3-only / v4 对比 (%s ~ %s)", start_date, end_date)
    logger.info("=" * 70)

    base_config = V4Config(v2_percentile=0.7, v3_percentile=0.8, top_k=30)
    results = []

    # v2-only
    logger.info("\n--- v2-only ---")
    r2 = run_v2_only_backtest(
        config=base_config,
        start_date=start_date,
        end_date=end_date,
        weekly_dir=weekly_dir,
        daily_dir=daily_dir,
        label="v2_only",
    )
    if "error" not in r2:
        m = r2["metrics"]
        results.append({
            "strategy": "v2_only (周级因子)",
            "v2_percentile": 0.7, "v3_percentile": "-", "top_k": 30,
            "ann_return_pct": round(m.get("ann_return", 0) * 100, 2),
            "sharpe": round(m.get("sharpe", 0), 3),
            "max_drawdown_pct": round(m.get("max_drawdown", 0) * 100, 2),
            "ann_vol_pct": round(m.get("ann_vol", 0) * 100, 2),
            "win_rate_pct": round(m.get("win_rate", 0) * 100, 1),
            "calmar": round(m.get("calmar", 0), 2),
            "sortino": round(m.get("sortino", 0), 2),
            "n_days": m.get("n_days", 0),
            "train_end": "N/A",
            "model_type": "N/A",
        })

    # v3-only
    logger.info("\n--- v3-only ---")
    try:
        r3 = run_v3_only_backtest(
            config=base_config,
            start_date=start_date,
            end_date=end_date,
            daily_dir=daily_dir,
            model_dir=model_dir,
            require_train_end_before=start_date,
            label="v3_only",
        )
    except ValueError:
        logger.warning("v3-only 无 OOS 模型，降级")
        r3 = run_v3_only_backtest(
            config=base_config,
            start_date=start_date,
            end_date=end_date,
            daily_dir=daily_dir,
            model_dir=model_dir,
            require_train_end_before=None,
            label="v3_only_latest",
        )

    if "error" not in r3:
        m = r3["metrics"]
        results.append({
            "strategy": "v3_only (天级ML)",
            "v2_percentile": "-", "v3_percentile": 0.8, "top_k": 30,
            "ann_return_pct": round(m.get("ann_return", 0) * 100, 2),
            "sharpe": round(m.get("sharpe", 0), 3),
            "max_drawdown_pct": round(m.get("max_drawdown", 0) * 100, 2),
            "ann_vol_pct": round(m.get("ann_vol", 0) * 100, 2),
            "win_rate_pct": round(m.get("win_rate", 0) * 100, 1),
            "calmar": round(m.get("calmar", 0), 2),
            "sortino": round(m.get("sortino", 0), 2),
            "n_days": m.get("n_days", 0),
            "train_end": m.get("train_end", ""),
            "model_type": m.get("model_type", ""),
        })

    # v4-combined
    logger.info("\n--- v4_combined (OOS) ---")
    try:
        r4 = run_backtest_engine(
            config=base_config,
            start_date=start_date,
            end_date=end_date,
            weekly_dir=weekly_dir,
            daily_dir=daily_dir,
            model_dir=model_dir,
            require_train_end_before=start_date,
            label="v4_combined",
        )
    except ValueError:
        logger.warning("v4-combined 无 OOS 模型，降级")
        r4 = run_backtest_engine(
            config=base_config,
            start_date=start_date,
            end_date=end_date,
            weekly_dir=weekly_dir,
            daily_dir=daily_dir,
            model_dir=model_dir,
            require_train_end_before=None,
            label="v4_combined_latest",
        )

    if "error" not in r4:
        m = r4["metrics"]
        results.append({
            "strategy": "v4_combined (周+天联合)",
            "v2_percentile": 0.7, "v3_percentile": 0.8, "top_k": 30,
            "ann_return_pct": round(m.get("ann_return", 0) * 100, 2),
            "sharpe": round(m.get("sharpe", 0), 3),
            "max_drawdown_pct": round(m.get("max_drawdown", 0) * 100, 2),
            "ann_vol_pct": round(m.get("ann_vol", 0) * 100, 2),
            "win_rate_pct": round(m.get("win_rate", 0) * 100, 1),
            "calmar": round(m.get("calmar", 0), 2),
            "sortino": round(m.get("sortino", 0), 2),
            "n_days": m.get("n_days", 0),
            "train_end": m.get("train_end", ""),
            "model_type": m.get("model_type", ""),
        })

    # 累计收益曲线对比
    if results:
        comp_df = pd.DataFrame(results)
        comp_df.to_csv(output_dir / "comparison_results.csv", index=False)
        print("\n" + "=" * 80)
        print("v2-only / v3-only / v4 对比结果")
        print("=" * 80)
        print(comp_df.to_string(index=False))

        # 保存各策略日收益用于后续画图
        for name, res in [("v2_only", r2), ("v3_only", r3), ("v4_combined", r4)]:
            if "error" not in res and "performance" in res:
                res["performance"].to_csv(
                    output_dir / f"perf_{name}.csv", index=False
                )
    else:
        comp_df = pd.DataFrame()

    return comp_df


# ═════════════════════════════════════════════════════════════════════════════
#  主函数
# ═════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="v4 综合分析")
    parser.add_argument("--start", default="2026-01-01")
    parser.add_argument("--end", default="2026-04-30")
    parser.add_argument("--weekly-dir", default=str(DEFAULT_WEEKLY_DIR))
    parser.add_argument("--daily-dir", default=str(DEFAULT_DAILY_DIR))
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    logger.info("=" * 70)
    logger.info("v4 综合分析  run_id=%s", run_id)
    logger.info("回测区间: %s ~ %s", args.start, args.end)
    logger.info("输出目录: %s", output_dir)
    logger.info("=" * 70)

    t_start = time.time()

    # 任务1: OOS 回测
    oos_df = run_oos_analysis(
        start_date=args.start,
        end_date=args.end,
        weekly_dir=Path(args.weekly_dir),
        daily_dir=Path(args.daily_dir),
        model_dir=Path(args.model_dir),
        output_dir=output_dir,
    )

    # 任务2: 参数敏感性
    sens_df = run_sensitivity_analysis(
        start_date=args.start,
        end_date=args.end,
        weekly_dir=Path(args.weekly_dir),
        daily_dir=Path(args.daily_dir),
        model_dir=Path(args.model_dir),
        output_dir=output_dir,
    )

    # 任务3: v2/v3/v4 对比
    comp_df = run_comparison(
        start_date=args.start,
        end_date=args.end,
        weekly_dir=Path(args.weekly_dir),
        daily_dir=Path(args.daily_dir),
        model_dir=Path(args.model_dir),
        output_dir=output_dir,
    )

    elapsed = time.time() - t_start
    logger.info("=" * 70)
    logger.info("全部完成! 耗时 %.1fs", elapsed)
    logger.info("结果: %s", output_dir)
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
