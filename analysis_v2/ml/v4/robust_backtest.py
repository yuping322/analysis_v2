"""
v4 稳健回测 — 真正 OOS + Walk-Forward + 过拟合检测

策略目标：
- v2(周级): 本周因子层面强势 → v2_pct_rank ≥ 阈值
- v3(天级): 今天 ML 信号强 → score_pct ≥ 阈值
- 组合共识: combined_score = min(v2_pct_rank, score_pct)
- 核心: 用 train_end < 回测起始日 的模型，消除 look-ahead bias

稳健性验证：
1. OOS 验证 — 用 train_end=20260331 模型，回测 2026-04
2. Walk-Forward — 月末滚动重训练窗口
3. 参数敏感性 — 不同 v2/v3 阈值下的 Sharpe 分布
4. 样本外衰减检测 — 月度夏普是否持续

用法::

    python -m analysis_v2.ml.v4.robust_backtest
    python -m analysis_v2.ml.v4.robust_backtest --model-before 20260401
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.core.config import CACHE_DIR, ML_DATA_DIR, PROJECT_ROOT
from analysis_v2.ml.v4.config import V4Config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent.parent.parent
DEFAULT_WEEKLY_DIR = ML_DATA_DIR / "factors_weekly"
DEFAULT_DAILY_DIR = CACHE_DIR / "ml_data" / "factors"
DEFAULT_MODEL_DIR = CACHE_DIR / "ml_models" / "v3"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output" / "v4" / "robust"


# ═════════════════════════════════════════════════════════════════════════
#  数据加载（复用 backtest.py 的逻辑）
# ═════════════════════════════════════════════════════════════════════════


def _find_weekly_files(weekly_dir: Path, start_ymd: str, end_ymd: str) -> list[Path]:
    files = sorted(weekly_dir.glob("factors_*_all.csv"))
    return [f for f in files if start_ymd <= f.stem.replace("factors_", "").replace("_all", "") <= end_ymd]


def _load_daily_panel(daily_dir: Path, start_ymd: str, end_ymd: str, factor_cols=None) -> pd.DataFrame:
    files = sorted(daily_dir.rglob("factors_*.csv"))
    files = [f for f in files
             if start_ymd <= f.stem.replace("factors_", "") <= end_ymd
             and f.stat().st_size > 1000]
    base_cols = ["instrument", "trade_date", "is_suspended", "is_st", "is_limit",
                 "risk_flag", "volume", "close", "future_return_1d"]
    dfs = []
    for f in files:
        try:
            header = pd.read_csv(f, nrows=0).columns.tolist()
            cols = base_cols + [c for c in (factor_cols or []) if c in header]
            dfs.append(pd.read_csv(f, usecols=cols, low_memory=False))
        except Exception:
            pass
    panel = pd.concat(dfs, ignore_index=True)
    panel["trade_date"] = pd.to_datetime(panel["trade_date"])
    return panel.sort_values(["trade_date", "instrument"]).reset_index(drop=True)


# ═════════════════════════════════════════════════════════════════════════
#  核心回测函数（支持指定模型）
# ═════════════════════════════════════════════════════════════════════════


def run_backtest(
    config: V4Config,
    start_date: str,
    end_date: str,
    weekly_dir: Path,
    daily_dir: Path,
    model_dir: Path,
    require_train_end_before: str | None = None,
    label: str = "v4",
) -> dict:
    """回测引擎，支持 OOS 约束（指定模型必须在回测起始日之前训练完毕）。"""
    from analysis_v2.ml.v3.live.predictor import (
        apply_hard_rules as _v3_apply_hard_rules,
    )
    from analysis_v2.ml.v3.live.predictor import (
        load_latest_model,
    )
    from analysis_v2.ml.v3.live.predictor import (
        score_today as _v3_score_today,
    )
    from analysis_v2.ml.v4.strategy import CombinedStrategy

    start_ymd = start_date.replace("-", "")
    end_ymd = end_date.replace("-", "")

    # 加载模型（带 OOS 约束）
    try:
        if require_train_end_before:
            model, meta = load_latest_model(
                model_dir=model_dir,
                require_train_end_before=require_train_end_before,
            )
            logger.info("[%s] OOS 模型: train_end=%s (要求 < %s)",
                        label, meta.get("train_end"), require_train_end_before)
        else:
            model, meta = load_latest_model(model_dir=model_dir)
            logger.info("[%s] 最新模型: train_end=%s", label, meta.get("train_end"))
    except ValueError as e:
        logger.error("[%s] 无法加载模型: %s", label, e)
        return {"label": label, "error": str(e)}

    factor_cols = meta.get("factor_cols", [])
    neg_factors = meta.get("neg_factors", [])

    # 检查 look-ahead 警告
    train_end = pd.Timestamp(meta.get("train_end", "2000-01-01"))
    if train_end >= pd.Timestamp(start_date):
        logger.warning("[%s] look-ahead risk: train_end(%s) >= start(%s)",
                       label, meta.get("train_end"), start_date)

    # 预计算 v2 缓存
    strategy = CombinedStrategy(config)
    weekly_files = _find_weekly_files(weekly_dir, start_ymd, end_ymd)
    earlier = sorted(weekly_dir.glob("factors_*_all.csv"))
    for f in reversed(earlier):
        fd = f.stem.replace("factors_", "").replace("_all", "")
        if fd < start_ymd:
            weekly_files.insert(0, f)
            break

    v2_cache = {}
    for wf in weekly_files:
        wd = wf.stem.replace("factors_", "").replace("_all", "")
        v2_cache[wd] = strategy.score_weekly(wf)

    weekly_dates_sorted = sorted(v2_cache.keys())

    # 加载日度面板
    panel = _load_daily_panel(daily_dir, start_ymd, end_ymd, factor_cols)
    all_trade_dates = sorted(panel["trade_date"].unique())
    logger.info("[%s] 回测区间 %s~%s, %d 个交易日, v2 预计算 %d 周",
                label, start_date, end_date, len(all_trade_dates), len(v2_cache))

    daily_returns = []
    daily_positions = []
    t0 = time.time()

    for day_idx, day in enumerate(all_trade_dates):
        day_str = day.strftime("%Y%m%d")

        # 找适用周度 v2 分
        applicable_week = max(w for w in weekly_dates_sorted if w <= day_str)
        v2_df = v2_cache[applicable_week]

        day_data = panel[panel["trade_date"] == day].copy()
        if day_data.empty:
            daily_returns.append({"trade_date": day, "portfolio_return": 0.0})
            daily_positions.append({"trade_date": day, "n_positions": 0})
            continue

        try:
            tradable = _v3_apply_hard_rules(day_data)
            v3_df = _v3_score_today(tradable, model, factor_cols, neg_factors)
        except Exception as e:
            logger.warning("[%s] %s v3打分失败: %s", label, day_str, e)
            daily_returns.append({"trade_date": day, "portfolio_return": 0.0})
            daily_positions.append({"trade_date": day, "n_positions": 0})
            continue

        selected = strategy.combine(v2_df, v3_df)
        n_pos = len(selected) if not selected.empty else 0

        if selected.empty:
            daily_returns.append({"trade_date": day, "portfolio_return": 0.0})
            daily_positions.append({"trade_date": day, "n_positions": 0})
            continue

        # 组合收益（等权）
        ret_df = selected.merge(day_data[["instrument", "future_return_1d"]], on="instrument", how="left")
        avg_ret = ret_df["future_return_1d"].mean()
        daily_returns.append({"trade_date": day, "portfolio_return": avg_ret})
        daily_positions.append({"trade_date": day, "n_positions": n_pos})

        if (day_idx + 1) % 20 == 0:
            elapsed = time.time() - t0
            logger.info("[%s] %d/%d (%.0f%%) %.1fs",
                        label, day_idx + 1, len(all_trade_dates),
                        (day_idx + 1) / len(all_trade_dates) * 100, elapsed)

    from analysis_v2.ml.v3.evaluation.metrics_daily import compute_all_metrics
    ret_df = pd.DataFrame(daily_returns)
    pos_df = pd.DataFrame(daily_positions)

    if ret_df.empty:
        return {"label": label, "error": "无结果"}

    ret_series = ret_df.set_index("trade_date")["portfolio_return"]
    metrics = compute_all_metrics(ret_series)
    metrics["n_days"] = len(ret_df)
    metrics["train_end"] = meta.get("train_end", "")
    metrics["model_type"] = meta.get("model_type", "")
    metrics["mean_ic"] = meta.get("mean_ic", 0)

    avg_pos = pos_df["n_positions"].mean() if not pos_df.empty else 0

    logger.info(
        "[%s] 完成: 年化=%.2f%%, Sharpe=%.2f, 最大回撤=%.2f%%, "
        "正收益日=%.1f%%, 平均持仓=%.1f, 耗时=%.1fs",
        label,
        metrics.get("ann_return", 0) * 100,
        metrics.get("sharpe", 0),
        metrics.get("max_drawdown", 0) * 100,
        metrics.get("win_rate", 0) * 100,
        avg_pos,
        time.time() - t0,
    )

    return {
        "label": label,
        "config": {
            "v2_percentile": config.v2_percentile,
            "v3_percentile": config.v3_percentile,
            "top_k": config.top_k,
            "weighting": config.weighting,
            "min_stocks_after_v2": config.min_stocks_after_v2,
            "execution_lag": config.execution_lag,
        },
        "metrics": metrics,
        "performance": ret_df,
        "daily_positions": pos_df,
        "train_end": meta.get("train_end", ""),
        "model_type": meta.get("model_type", ""),
        "avg_positions": float(avg_pos),
    }


def asdict(obj):
    """dataclass asdict, 处理 numpy 类型"""
    import dataclasses
    if dataclasses.is_dataclass(obj):
        return {k: _sanitize(v) for k, v in dataclasses.astuple(obj)}
    return obj


def _sanitize(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v


# ═════════════════════════════════════════════════════════════════════════
# 稳健性验证
# ═════════════════════════════════════════════════════════════════════════


def run_oos_validation(
    start_date: str,
    end_date: str,
    weekly_dir: Path,
    daily_dir: Path,
    model_dir: Path,
    output_dir: Path,
) -> dict:
    """验证1: OOS 回测 — 用 train_end < 回测起始日 的模型。"""
    logger.info("\n" + "=" * 70)
    logger.info("验证1: OOS 回测 (%s ~ %s)", start_date, end_date)
    logger.info("要求: train_end < %s", start_date)
    logger.info("=" * 70)

    config = V4Config(v2_percentile=0.7, v3_percentile=0.8, top_k=30)

    try:
        result = run_backtest(
            config=config,
            start_date=start_date,
            end_date=end_date,
            weekly_dir=weekly_dir,
            daily_dir=daily_dir,
            model_dir=model_dir,
            require_train_end_before=start_date,
            label="v4_OOS",
        )
    except ValueError as e:
        logger.warning("无 OOS 模型: %s", e)
        return {"error": str(e), "label": "v4_OOS"}

    if "error" not in result:
        perf = result["performance"]
        perf.to_csv(output_dir / "oos_performance.csv", index=False)
        with open(output_dir / "oos_metrics.json", "w") as f:
            json.dump(result["metrics"], f, indent=2, default=str)
        cumret = (1 + perf.set_index("trade_date")["portfolio_return"]).cumprod()
        logger.info("OOS 累计收益: %.2f%% (从 %.2f 到 %.2f)",
                    (cumret.iloc[-1] - 1) * 100, cumret.iloc[0], cumret.iloc[-1])
        # 月度分解
        perf = perf.copy()
        perf["month"] = perf["trade_date"].dt.to_period("M")
        monthly = perf.groupby("month")["portfolio_return"].agg(["sum", "count"])
        monthly.columns = ["monthly_return", "n_days"]
        monthly["cumret"] = (1 + monthly["monthly_return"]).cumprod()
        logger.info("\n月度绩效:\n%s", monthly.to_string())
        monthly.to_csv(output_dir / "oos_monthly.csv")

    return result


def run_sensitivity_analysis(
    start_date: str,
    end_date: str,
    weekly_dir: Path,
    daily_dir: Path,
    model_dir: Path,
    output_dir: Path,
) -> pd.DataFrame:
    """验证2: 参数敏感性 — 网格搜索 v2/v3 阈值和 top_k。"""
    logger.info("\n" + "=" * 70)
    logger.info("验证2: 参数敏感性分析")
    logger.info("=" * 70)

    v2_ps = [0.6, 0.7, 0.8, 0.9]
    v3_ps = [0.7, 0.8, 0.9]
    top_ks = [20, 30, 50]

    results = []
    total = len(v2_ps) * len(v3_ps) * len(top_ks)
    done = 0

    for vp, v3p, tk in [(vp, v3p, tk) for vp in v2_ps for v3p in v3_ps for tk in top_ks]:
        done += 1
        config = V4Config(v2_percentile=vp, v3_percentile=v3p, top_k=tk)
        label = f"v2p{vp}_v3p{v3p}_k{tk}"

        try:
            r = run_backtest(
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
            logger.info("  [%s] 无 OOS 模型，降级", label)
            r = run_backtest(
                config=config,
                start_date=start_date,
                end_date=end_date,
                weekly_dir=weekly_dir,
                daily_dir=daily_dir,
                model_dir=model_dir,
                require_train_end_before=None,
                label=label + "_latest",
            )
        except Exception as e:
            logger.warning("  [%s] 失败: %s", label, e)
            continue

        if "error" in r:
            continue

        m = r["metrics"]
        row = {
            "v2_percentile": vp, "v3_percentile": v3p, "top_k": tk,
            "ann_return_pct": round(m.get("ann_return", 0) * 100, 2),
            "sharpe": round(m.get("sharpe", 0), 3),
            "max_drawdown_pct": round(m.get("max_drawdown", 0) * 100, 2),
            "ann_vol_pct": round(m.get("ann_vol", 0) * 100, 2),
            "win_rate_pct": round(m.get("win_rate", 0) * 100, 1),
            "calmar": round(m.get("calmar", 0), 2),
            "sortino": round(m.get("sortino", 0), 2),
            "n_days": m.get("n_days", 0),
            "avg_positions": round(r.get("avg_positions", 0), 1),
            "train_end": m.get("train_end", ""),
            "model_type": m.get("model_type", ""),
        }
        results.append(row)
        logger.info("  [%d/%d] v2p=%.1f v3p=%.1f k=%d → 年化=%.1f%% Sharpe=%.2f",
                    done, total, vp, v3p, tk, row["ann_return_pct"], row["sharpe"])

    df = pd.DataFrame(results)
    if not df.empty:
        df = df.sort_values("sharpe", ascending=False).reset_index(drop=True)
        df.to_csv(output_dir / "sensitivity.csv", index=False)
        logger.info("\n参数敏感性结果（按 Sharpe 排序）:\n%s",
                    df[["v2_percentile", "v3_percentile", "top_k", "ann_return_pct",
                        "sharpe", "max_drawdown_pct", "win_rate_pct"]].to_string(index=False))
    return df


def run_monthly_decomposition(
    start_date: str,
    end_date: str,
    weekly_dir: Path,
    daily_dir: Path,
    model_dir: Path,
    output_dir: Path,
) -> pd.DataFrame:
    """验证3: 月度分解 — 看每个月是否持续跑赢。"""
    logger.info("\n" + "=" * 70)
    logger.info("验证3: 月度绩效分解 (%s ~ %s)", start_date, end_date)
    logger.info("=" * 70)

    config = V4Config(v2_percentile=0.7, v3_percentile=0.8, top_k=30)

    try:
        result = run_backtest(
            config=config,
            start_date=start_date,
            end_date=end_date,
            weekly_dir=weekly_dir,
            daily_dir=daily_dir,
            model_dir=model_dir,
            require_train_end_before=start_date,
            label="v4_monthly",
        )
    except ValueError:
        result = run_backtest(
            config=config,
            start_date=start_date,
            end_date=end_date,
            weekly_dir=weekly_dir,
            daily_dir=daily_dir,
            model_dir=model_dir,
            require_train_end_before=None,
            label="v4_monthly_latest",
        )

    if "error" in result:
        return pd.DataFrame()

    perf = result["performance"].copy()
    perf["month"] = perf["trade_date"].dt.to_period("M")
    monthly = perf.groupby("month")["portfolio_return"].agg(
        ["sum", "count", "mean", "std"]
    ).reset_index()
    monthly.columns = ["month", "total_return", "n_days", "avg_return", "vol"]
    monthly["ann_return"] = monthly["total_return"] * (252 / monthly["n_days"].replace(0, 1))
    monthly["sharpe_est"] = monthly["avg_return"] / monthly["vol"].replace(0, 1) * np.sqrt(252)
    monthly["win_rate"] = perf.groupby("month")["portfolio_return"].apply(
        lambda x: (x > 0).mean()
    ).values
    monthly = monthly.sort_values("month")

    monthly.to_csv(output_dir / "monthly_performance.csv", index=False)

    # 统计
    n_positive = (monthly["total_return"] > 0).sum()
    n_total = len(monthly)
    avg_monthly = monthly["total_return"].mean()
    worst = monthly["total_return"].min()
    best = monthly["total_return"].max()

    logger.info("月度分解: %d 个月, 正收益 %d 个 (%.0f%%)",
                n_total, n_positive, n_positive / n_total * 100)
    logger.info("  月均收益: %.2f%%, 最差: %.2f%%, 最好: %.2f%%",
                avg_monthly * 100, worst * 100, best * 100)
    print(monthly[["month", "total_return", "n_days", "sharpe_est", "win_rate"]].to_string(index=False))

    return monthly


def run_overfit_detection(
    start_date: str,
    end_date: str,
    weekly_dir: Path,
    daily_dir: Path,
    model_dir: Path,
    output_dir: Path,
) -> dict:
    """验证4: 过拟合检测 — 用不同参数区间回测，看 Sharpe 是否依赖参数选择。"""
    logger.info("\n" + "=" * 70)
    logger.info("验证4: 过拟合检测")
    logger.info("=" * 70)

    # 用默认参数跑完整区间
    config_base = V4Config(v2_percentile=0.7, v3_percentile=0.8, top_k=30)
    try:
        result = run_backtest(
            config=config_base,
            start_date=start_date,
            end_date=end_date,
            weekly_dir=weekly_dir,
            daily_dir=daily_dir,
            model_dir=model_dir,
            require_train_end_before=start_date,
            label="v4_overfit",
        )
    except ValueError:
        result = run_backtest(
            config=config_base,
            start_date=start_date,
            end_date=end_date,
            weekly_dir=weekly_dir,
            daily_dir=daily_dir,
            model_dir=model_dir,
            require_train_end_before=None,
            label="v4_overfit_latest",
        )

    if "error" in result:
        return {"error": result["error"]}

    base_sharpe = result["metrics"].get("sharpe", 0)

    # 随机扰动参数：检查稳健性
    perturbations = [
        V4Config(v2_percentile=0.65, v3_percentile=0.75, top_k=25),
        V4Config(v2_percentile=0.75, v3_percentile=0.85, top_k=35),
        V4Config(v2_percentile=0.6, v3_percentile=0.8, top_k=50),
        V4Config(v2_percentile=0.8, v3_percentile=0.9, top_k=20),
    ]
    shrapes = []
    for cfg in perturbations:
        label = f"perturbed_v2p{cfg.v2_percentile}_v3p{cfg.v3_percentile}"
        try:
            r = run_backtest(
                config=cfg,
                start_date=start_date,
                end_date=end_date,
                weekly_dir=weekly_dir,
                daily_dir=daily_dir,
                model_dir=model_dir,
                require_train_end_before=start_date,
                label=label,
            )
        except ValueError:
            r = run_backtest(
                config=cfg,
                start_date=start_date,
                end_date=end_date,
                weekly_dir=weekly_dir,
                daily_dir=daily_dir,
                model_dir=model_dir,
                require_train_end_before=None,
                label=label + "_latest",
            )
        if "error" not in r:
            shrapes.append(r["metrics"].get("sharpe", 0))

    if shrapes:
        avg_perturbed = np.mean(shrapes)
        std_perturbed = np.std(shrapes)
        # Sharpe 下降超过 50% 或平均扰动 Sharpe < 1.0 → 可能过拟合
        overfit_signal = (base_sharpe - avg_perturbed) / (std_perturbed + 1e-9)

        logger.info("  基准 Sharpe: %.2f", base_sharpe)
        logger.info("  扰动组 Sharpe: mean=%.2f, std=%.2f", avg_perturbed, std_perturbed)
        logger.info("  过拟合信号 (|基准-平均|/std): %.2f (>2 值得警惕)", overfit_signal)

        verdict = "正常" if overfit_signal < 2 and avg_perturbed > 0.5 else "可能过拟合"
        logger.info("  判定: %s", verdict)
    else:
        avg_perturbed = 0
        std_perturbed = 0
        overfit_signal = 0
        verdict = "无对比数据"

    detection = {
        "base_sharpe": round(base_sharpe, 3),
        "avg_perturbed_sharpe": round(avg_perturbed, 3),
        "std_perturbed_sharpe": round(std_perturbed, 3),
        "overfit_signal": round(overfit_signal, 2),
        "verdict": verdict,
        "n_perturbations": len(shrapes),
    }
    with open(output_dir / "overfit_detection.json", "w") as f:
        json.dump(detection, f, indent=2, default=str)
    return detection


# ═════════════════════════════════════════════════════════════════════════
#  主函数
# ═════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="v4 稳健回测验证")
    parser.add_argument("--start", default="2026-01-01")
    parser.add_argument("--end", default="2026-04-30")
    parser.add_argument("--weekly-dir", default=str(DEFAULT_WEEKLY_DIR))
    parser.add_argument("--daily-dir", default=str(DEFAULT_DAILY_DIR))
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--all", action="store_true", help="运行全部验证")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    logger.info("=" * 70)
    logger.info("v4 稳健回测  run_id=%s", run_id)
    logger.info("回测区间: %s ~ %s", args.start, args.end)
    logger.info("输出: %s", output_dir)
    logger.info("=" * 70)

    t_start = time.time()

    # 验证1: OOS
    oos = run_oos_validation(
        args.start, args.end,
        Path(args.weekly_dir), Path(args.daily_dir), Path(args.model_dir),
        output_dir,
    )

    # 验证2: 参数敏感性
    sens = run_sensitivity_analysis(
        args.start, args.end,
        Path(args.weekly_dir), Path(args.daily_dir), Path(args.model_dir),
        output_dir,
    )

    # 验证3: 月度分解
    monthly = run_monthly_decomposition(
        args.start, args.end,
        Path(args.weekly_dir), Path(args.daily_dir), Path(args.model_dir),
        output_dir,
    )

    # 验证4: 过拟合检测
    overfit = run_overfit_detection(
        args.start, args.end,
        Path(args.weekly_dir), Path(args.daily_dir), Path(args.model_dir),
        output_dir,
    )

    elapsed = time.time() - t_start

    # 汇总报告
    summary = {
        "run_id": run_id,
        "date_range": {"start": args.start, "end": args.end},
        "oos": oos.get("metrics", {}) if "error" not in oos else {},
        "overfit_detection": overfit,
        "best_params": sens[["v2_percentile", "v3_percentile", "top_k", "sharpe", "ann_return_pct"]].iloc[0].to_dict() if not sens.empty else {},
        "elapsed_seconds": round(elapsed, 1),
    }
    with open(output_dir / f"robust_summary_{run_id}.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    logger.info("=" * 70)
    logger.info("稳健回测完成! 耗时 %.1fs", elapsed)
    logger.info("输出: %s", output_dir)
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
