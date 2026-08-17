"""Strategy Fusion Backtest v2 — 正交 alpha 源融合策略回测

三方案流水线：
  F1: P6 + P11 双层正交合成 (低风险)
  F2: P6 + C7_Adaptive + P7 三层 regime (中风险)
  F3: ML Stacking 元学习器 (5 基 + LightGBM, high risk)

用法:
  uv run python3 scripts/strategy_fusion_backtest_v2.py --f1
  uv run python3 scripts/strategy_fusion_backtest_v2.py --f2
  uv run python3 scripts/strategy_fusion_backtest_v2.py --f3
  uv run python3 scripts/strategy_fusion_backtest_v2.py --all
  uv run python3 scripts/strategy_fusion_backtest_v2.py --all --pool csi800 --period 2018-2025

输出: data_cache/temp/research/strategy_fusion_{timestamp}.json
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# ── 池定义 ──────────────────────────────────────────────────────────────

POOLS = {
    "full": ("全A股", None),
    "csi800": ("中证800", "csi800"),
    "csi1000": ("中证1000", "csi1000"),
}
PERIODS = {
    "2018-2025": ("2018-01-01", "2025-12-31"),
    "2020-2025": ("2020-01-01", "2025-12-31"),
    "2023-2026": ("2023-01-01", "2026-06-30"),
}

# ── 因子权重定义 ───────────────────────────────────────────────────────

# P6 第二工资 V1: 4 个稳定因子
P6_WEIGHTS = {
    "prod_low_close_var": 0.30,
    "prod_low_volume_var": 0.25,
    "prod_low_turnover_20d": 0.25,
    "prod_close_rank_std": 0.20,
}

# P11 分红低波正交: 6 因子等权 (cfp 缓存缺失)
P11_WEIGHTS = {
    "f_score": 1 / 6,
    "bps": 1 / 6,
    "tata": 1 / 6,
    "gs_ret_std_20": 1 / 6,
    "beta_raw": 1 / 6,
    "liquidity_amihud": 1 / 6,
}

# C7 五因子 等权
C7_WEIGHTS = {
    "corr_c10_amt20": 0.25,
    "dim_quality": 0.25,
    "val_pb_amt_corr": 0.25,
    "xa_qvix500_mom10_amt_corr": 0.25,
}


# ── 辅助函数 ────────────────────────────────────────────────────────────


def load_panels(
    cache: FactorCache, factor_names: list[str], start: str, end: str
) -> dict[str, pd.DataFrame]:
    """加载因子面板，过滤空面板."""
    raw = cache.get_many(factor_names, start, end)
    if isinstance(raw, dict):
        return {
            k: v
            for k, v in raw.items()
            if isinstance(v, (pd.DataFrame, pd.Series))
            and not (isinstance(v, pd.DataFrame) and v.empty)
        }
    return raw


def build_composite_score(
    factors: dict[str, pd.DataFrame], weights: dict[str, float]
) -> pd.DataFrame:
    """横截面 rank 标准化 → 加权合成."""
    first = next((v for v in factors.values()), None)
    if first is None:
        return pd.DataFrame()
    score = pd.DataFrame(0.0, index=first.index, columns=first.columns).astype(float)
    for fname, w in weights.items():
        if fname not in factors:
            continue
        f = factors[fname].astype(float)
        rank = f.rank(axis=1, pct=True).fillna(0.5)
        score += (rank - 0.5) * w
    return score


def topk_returns(
    score: pd.DataFrame,
    returns: pd.DataFrame,
    top_k: int = 30,
    rebalance_days: int = 20,
) -> pd.Series:
    """模拟 Top-K 等权调仓."""
    dates = sorted(score.index.intersection(returns.index))
    if not dates:
        return pd.Series(dtype=float)

    daily_ret: dict[pd.Timestamp, float] = {}
    rebalance_dates = set(dates[::rebalance_days])
    current_holdings: list[Any] = []

    for dt in dates:
        dt = pd.Timestamp(dt)
        if dt in rebalance_dates:
            s = score.loc[dt].dropna().astype(float)
            current_holdings = s.nlargest(top_k).index.tolist()
        if current_holdings:
            valid = [c for c in current_holdings if c in returns.columns]
            if valid:
                r = returns.loc[dt, valid].values
                daily_ret[dt] = float(np.nanmean(r))
            else:
                daily_ret[dt] = 0.0
        else:
            daily_ret[dt] = 0.0

    return pd.Series(daily_ret, name="ret")


def compute_metrics(returns: pd.Series, name: str) -> dict[str, float]:
    """计算标准绩效指标."""
    ret = returns.dropna()
    if len(ret) < 20:
        return {
            "name": name,
            "total_return": 0.0,
            "sharpe": 0.0,
            "error": f"insufficient data: {len(ret)}",
        }

    total_ret = float((1 + ret).prod() - 1)
    n_years = len(ret) / 252
    ann_ret = float((1 + total_ret) ** (1 / n_years) - 1) if n_years > 0 else 0.0
    ann_vol = float(ret.std() * np.sqrt(252))
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0

    cum = (1 + ret).cumprod()
    roll_max = cum.cummax()
    dd = (cum - roll_max) / roll_max
    mdd = float(dd.min())
    calmar = ann_ret / abs(mdd) if mdd < 0 else 0.0

    win_rate = float((ret > 0).mean())
    downside = ret[ret < 0].std() * np.sqrt(252)
    sortino = ann_ret / downside if downside > 0 else 0.0

    return {
        "name": name,
        "total_return": round(total_ret, 4),
        "annual_return": round(ann_ret, 4),
        "annual_vol": round(ann_vol, 4),
        "sharpe": round(sharpe, 3),
        "max_drawdown": round(mdd, 4),
        "win_rate": round(win_rate, 4),
        "calmar": round(calmar, 3),
        "sortino": round(sortino, 3),
        "n_dates": len(ret),
    }


# ── F1: P6 + P11 双层正交 ────────────────────────────────────────────


def run_f1(pool: str, period: str) -> dict[str, Any]:
    """F1: P6 + P11 双层正交合成."""
    start, end = PERIODS[period]
    from analysis_v2.core import FactorCache

    cache = FactorCache()
    ohlcv = cache.load_market_panel(start, end)
    close = ohlcv["close"]
    ret = close.pct_change().astype(float)

    # 加载因子
    p6_f = load_panels(cache, list(P6_WEIGHTS.keys()), start, end)
    p11_f = load_panels(cache, list(P11_WEIGHTS.keys()), start, end)

    # P6 composite (baseline reference)
    p6_score = build_composite_score(p6_f, P6_WEIGHTS)
    p6_ret = topk_returns(p6_score, ret, top_k=30, rebalance_days=20)
    p6_m = compute_metrics(p6_ret, "P6_SecondSalaryV1")

    # P11 composite
    p11_score = build_composite_score(p11_f, P11_WEIGHTS)
    # 对齐到 p6 索引的列
    common_cols = list(set(p11_score.columns) & set(p6_score.columns))
    common_idx = p11_score.index.intersection(p6_score.index)
    p11_ret = topk_returns(p11_score, ret, top_k=20, rebalance_days=20)
    p11_m = compute_metrics(p11_ret, "P11_DividendLowVol")

    # F1 orthogonal: 50% P6 rank + 50% P11 rank
    f1_score = pd.DataFrame(index=p6_score.index, columns=p6_score.columns, dtype=float)
    for dt in f1_score.index:
        if dt in p6_score.index and dt in p11_score.index:
            r6 = p6_score.loc[dt].rank(pct=True).fillna(0.5)
            r11 = p11_score.loc[dt].reindex(p6_score.columns).rank(pct=True).fillna(0.5)
            f1_score.loc[dt] = (r6.values * 0.5 + r11.values * 0.5 - 0.5).flatten()
    f1_ret = topk_returns(f1_score, ret, top_k=50, rebalance_days=20)
    f1_m = compute_metrics(f1_ret, "F1_Orthogonal_P6_P11")

    # F1 enhanced: 60% P6 + 40% P11, fewer stocks
    f1e_score = pd.DataFrame(
        index=p6_score.index, columns=p6_score.columns, dtype=float
    )
    for dt in f1e_score.index:
        if dt in p6_score.index and dt in p11_score.index:
            r6 = p6_score.loc[dt].rank(pct=True).fillna(0.5)
            r11 = p11_score.loc[dt].reindex(p6_score.columns).rank(pct=True).fillna(0.5)
            f1e_score.loc[dt] = (r6.values * 0.6 + r11.values * 0.4 - 0.5).flatten()
    f1e_ret = topk_returns(f1e_score, ret, top_k=40, rebalance_days=20)
    f1e_m = compute_metrics(f1e_ret, "F1_Enhanced_P6_60_P11_40")

    logger.info("F1 结果:")
    for m in [p6_m, p11_m, f1_m, f1e_m]:
        e = m.get("error", "")
        logger.info(
            "  %s: Sharpe=%.3f  Ann=%.2f%%  MDD=%.1f%%%s",
            m["name"],
            m["sharpe"],
            m["annual_return"] * 100,
            m["max_drawdown"] * 100,
            f"  [{e}]" if e else "",
        )

    return {
        "p6_baseline": p6_m,
        "p11_baseline": p11_m,
        "f1_orthogonal_50_50_top50": f1_m,
        "f1_enhanced_60_40_top40": f1e_m,
    }


# ── F2: P6 + C7_Adaptive + P7 三层 regime ──────────────────────────


def run_f2(pool: str, period: str) -> dict[str, Any]:
    """F2: P6 + C7_Adaptive + P7 三层 regime 切换组合."""
    start, end = PERIODS[period]
    from analysis_v2.ml.platform.components.strategy.c7 import (
        build_adaptive_composite_from_panels,
        compute_regime_series,
    )

    from analysis_v2.core import FactorCache

    cache = FactorCache()
    ohlcv = cache.load_market_panel(start, end)
    close = ohlcv["close"].astype(float)
    ret = close.pct_change().astype(float)

    # P6
    p6_f = load_panels(cache, list(P6_WEIGHTS.keys()), start, end)
    p6_score = build_composite_score(p6_f, P6_WEIGHTS)

    # C7 panels
    c7_f = load_panels(cache, list(C7_WEIGHTS.keys()), start, end)
    c7_score_ew = build_composite_score(c7_f, C7_WEIGHTS)
    c7_ret = topk_returns(c7_score_ew, ret, top_k=30, rebalance_days=20)
    c7_ew_m = compute_metrics(c7_ret, "C7_FourFactor_EW")

    # C7 adaptive (regime-aware)
    benchmark = close.median(axis=1)
    dates = pd.DatetimeIndex(close.index)
    regime_series = compute_regime_series(benchmark, dates)
    logger.info("F2: Regime分布=%s", regime_series.value_counts().to_dict())

    c7_ada_score = build_adaptive_composite_from_panels(
        regime_series=regime_series,
        factor_panels=c7_f,
        close_panel=close,
    )
    c7_ada_ret = topk_returns(c7_ada_score, ret, top_k=30, rebalance_days=5)
    c7_ada_m = compute_metrics(c7_ada_ret, "C7_Adaptive")

    # P7 size
    p7_raw = cache.get("prod_market_cap_inv", start, end)
    p7_ret = topk_returns(p7_raw, ret, top_k=10, rebalance_days=5)
    p7_m = compute_metrics(p7_ret, "P7_SizePremium")

    # F2: regime 切换组合
    #  normal:    50% P6 + 30% C7_Adaptive + 20% P7
    #  BEAR:      70% P6 + 30% P7 (defensive)
    #  QUIET_UP:  40% P6 + 60% C7 (aggressive)
    f2_score = pd.DataFrame(0.5, index=close.index, columns=close.columns, dtype=float)
    for dt in f2_score.index:
        regime = regime_series.get(dt, "QUIET_NORMAL")
        w_p6, w_c7, w_p7 = 0.5, 0.3, 0.2
        if regime == "BEAR":
            w_p6, w_c7, w_p7 = 0.7, 0.0, 0.3
        elif regime == "QUIET_UP":
            w_p6, w_c7, w_p7 = 0.4, 0.6, 0.0

        score = pd.Series(0.0, index=f2_score.columns, dtype=float)
        if dt in p6_score.index:
            r6 = p6_score.loc[dt].rank(pct=True).fillna(0.5)
            score += (r6 - 0.5) * w_p6
        if dt in c7_ada_score.index:
            r7 = c7_ada_score.loc[dt].rank(pct=True).fillna(0.5)
            score += (r7 - 0.5) * w_c7
        if dt in p7_raw.index:
            rp = p7_raw.loc[dt].rank(pct=True).fillna(0.5)
            score += (rp - 0.5) * w_p7
        f2_score.loc[dt] = score

    f2_ret = topk_returns(f2_score, ret, top_k=40, rebalance_days=5)
    f2_m = compute_metrics(f2_ret, "F2_Regime_P6_C7_P7")

    logger.info("F2 结果:")
    for m in [p6_score, c7_ew_m, c7_ada_m, p7_m, f2_m]:
        if isinstance(m, dict):
            e = m.get("error", "")
            logger.info(
                "  %s: Sharpe=%.3f  Ann=%.2f%%  MDD=%.1f%%%s",
                m["name"],
                m["sharpe"],
                m["annual_return"] * 100,
                m["max_drawdown"] * 100,
                f"  [{e}]" if e else "",
            )

    return {
        "p6_baseline_v2": p6_score,
        "c7_ew": c7_ew_m,
        "c7_adaptive": c7_ada_m,
        "p7_size": p7_m,
        "f2_regime_fusion": f2_m,
    }


# ── F3: ML Stacking ──────────────────────────────────────────────────


def run_f3(pool: str, period: str) -> dict[str, Any]:
    """F3: 5 基学习器 + LightGBM 元模型."""
    start, end = PERIODS[period]
    from analysis_v2.core import FactorCache

    cache = FactorCache()
    ohlcv = cache.load_market_panel(start, end)
    close = ohlcv["close"].astype(float)
    ret = close.pct_change().astype(float)
    fwd_5d = ret.rolling(5).sum().shift(-4).astype(float)

    # 5 个 alpha 源 composite scores
    p6_f = load_panels(cache, list(P6_WEIGHTS.keys()), start, end)
    p6_score = build_composite_score(p6_f, P6_WEIGHTS)

    p11_f = load_panels(cache, list(P11_WEIGHTS.keys()), start, end)
    p11_score = build_composite_score(p11_f, P11_WEIGHTS)

    c7_f = load_panels(cache, list(C7_WEIGHTS.keys()), start, end)
    c7_score = build_composite_score(c7_f, C7_WEIGHTS)

    s1_raw = cache.get("yoy_eps_q", start, end)

    p7_raw = cache.get("prod_market_cap_inv", start, end)

    # 对齐
    scores_map = {
        "p6": p6_score,
        "p11": p11_score,
        "c7": c7_score,
    }
    common_dates = sorted(
        set.intersection(
            *[set(v.index) for v in scores_map.values()],
            set(s1_raw.index)
            if isinstance(s1_raw, pd.DataFrame)
            else set(s1_raw.index if isinstance(s1_raw, pd.Series) else []),
            set(p7_raw.index)
            if isinstance(p7_raw, pd.DataFrame)
            else set(p7_raw.index if isinstance(p7_raw, pd.Series) else []),
        )
    )
    common_dates = [d for d in common_dates if d in fwd_5d.index]

    if len(common_dates) < 100:
        logger.warning("F3: 仅 %d 共享日期, 跳过ML", len(common_dates))
        return {"error": f"insufficient dates: {len(common_dates)}"}

    # 构建特征: 每天的横截面 rank
    all_symbols = sorted(
        set.intersection(
            *[set(v.columns) for v in scores_map.values()],
            set(s1_raw.columns) if isinstance(s1_raw, pd.DataFrame) else set(),
            set(p7_raw.columns) if isinstance(p7_raw, pd.DataFrame) else set(),
        )
    )
    logger.info("F3: %d 共享日期 × %d 股票", len(common_dates), len(all_symbols))

    # 采样构建: 每日期每 stock 一行
    rows = []
    for dt in common_dates[:200]:  # Limit for speed; use first 200 dates
        syms = all_symbols
        features = {
            "p6": p6_score.loc[dt].reindex(syms).rank(pct=True).fillna(0.5),
            "p11": p11_score.loc[dt].reindex(syms).rank(pct=True).fillna(0.5),
            "c7": c7_score.loc[dt].reindex(syms).rank(pct=True).fillna(0.5),
            "s1": s1_raw.loc[dt].reindex(syms).rank(pct=True).fillna(0.5),
            "p7": p7_raw.loc[dt].reindex(syms).rank(pct=True).fillna(0.5),
        }
        label = fwd_5d.loc[dt].reindex(syms).rank(pct=True).fillna(0.5)
        df = pd.DataFrame({k: v.values for k, v in features.items()})
        df["label"] = label.values
        df["date"] = dt
        df["symbol"] = syms
        rows.append(df)
        if len(rows) * len(syms) > 1000000:
            break  # cap total rows

    data = pd.concat(rows, ignore_index=True).dropna(subset=["label"])
    logger.info("F3: 矩阵 shape=%s", data.shape)

    if len(data) < 10000:
        logger.warning("F3: 样本不足, 跳过ML")
        return {"error": f"insufficient samples: {len(data)}"}

    # Train/Test split (50/50 temporal)
    dates_sorted = sorted(common_dates[:200])
    split = len(dates_sorted) // 2
    train_dates = set(dates_sorted[:split])
    test_dates = set(dates_sorted[split:])

    train = data[data["date"].isin(train_dates)]
    test = data[data["date"].isin(test_dates)]

    feat_cols = ["p6", "p11", "c7", "s1", "p7"]

    import lightgbm as lgb

    model = lgb.LGBMRegressor(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        num_leaves=16,
        min_child_samples=20,
        reg_alpha=0.1,
        reg_lambda=0.1,
        random_state=42,
        verbose=-1,
    )
    model.fit(train[feat_cols], train["label"])
    test["pred"] = model.predict(test[feat_cols])

    # Portfolio simulation: top 40 by pred rank per date, rebalance 20d
    test["pred_rank"] = test.groupby("date")["pred"].rank(pct=True, ascending=True)
    test_dates_sorted = sorted(test["date"].unique())
    rebal_set = set(test_dates_sorted[::20])
    test = test.reset_index(drop=True)

    daily_rets = {}
    for dt in test_dates_sorted:
        day_data = test[test["date"] == dt]
        if dt in rebal_set:
            top = day_data.nlargest(40, "pred_rank")
        else:
            top = day_data[day_data["pred_rank"] >= 0.8]
        syms = top["symbol"].tolist()
        if syms and dt in ret.index:
            valid = [s for s in syms if s in ret.columns]
            if valid:
                daily_rets[dt] = ret.loc[dt, valid].mean()
            else:
                daily_rets[dt] = 0.0
        else:
            daily_rets[dt] = 0.0

    f3_ret = pd.Series(daily_rets).dropna()
    f3_m = compute_metrics(f3_ret, "F3_ML_Stacking")

    importances = dict(zip(feat_cols, model.feature_importances_, strict=False))
    logger.info("F3 特征重要性: %s", importances)

    # 基学习器单独绩效
    base_rets = {
        "P6": compute_metrics(topk_returns(p6_score, ret, 30, 20), "P6"),
        "P11": compute_metrics(
            topk_returns(p11_score.reindex_like(p6_score).fillna(0.5), ret, 20, 20),
            "P11",
        ),
        "C7": compute_metrics(topk_returns(c7_score, ret, 30, 20), "C7"),
        "S1_Yoy": compute_metrics(topk_returns(s1_raw, ret, 30, 20), "S1_Yoy"),
        "P7_Size": compute_metrics(topk_returns(p7_raw, ret, 10, 5), "P7_Size"),
    }

    logger.info("F3 结果:")
    for k, v in base_rets.items():
        e = v.get("error", "")
        logger.info(
            "  %s: Sharpe=%.3f  Ann=%.2f%%%s",
            k,
            v["sharpe"],
            v["annual_return"] * 100,
            f" [{e}]" if e else "",
        )
    e = f3_m.get("error", "")
    logger.info(
        "  F3_ML: Sharpe=%.3f  Ann=%.2f%%  fi=%s%s",
        f3_m["sharpe"],
        f3_m["annual_return"] * 100,
        importances,
        f" [{e}]" if e else "",
    )

    return {
        "baselines": base_rets,
        "f3_ml_stacking": f3_m,
        "feature_importance": importances,
    }


# ── CLI ─────────────────────────────────────────────────────────────────


def save_results(results: dict, prefix: str):
    out_dir = Path("data_cache/temp/research")
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    rpath = out_dir / f"{prefix}_{ts}.json"
    with open(rpath, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info("结果保存至 %s", rpath)


def main():
    parser = argparse.ArgumentParser(description="Strategy Fusion Backtest v2")
    parser.add_argument("--f1", action="store_true", help="F1: P6+P11 正交合成")
    parser.add_argument("--f2", action="store_true", help="F2: P6+C7+P7 regime组合")
    parser.add_argument("--f3", action="store_true", help="F3: ML Stacking")
    parser.add_argument("--all", action="store_true", help="全部方案")
    parser.add_argument("--pool", default="full", choices=list(POOLS.keys()))
    parser.add_argument("--period", default="2018-2025", choices=list(PERIODS.keys()))
    args = parser.parse_args()

    if not any([args.f1, args.f2, args.f3, args.all]):
        args.all = True

    results: dict[str, Any] = {
        "pool": args.pool,
        "period": args.period,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    if args.f1 or args.all:
        logger.info("=" * 60)
        logger.info("F1: P6+P11 双层正交合成")
        logger.info("=" * 60)
        results["f1"] = run_f1(args.pool, args.period)

    if args.f2 or args.all:
        logger.info("=" * 60)
        logger.info("F2: P6+C7+P7 三层 regime")
        logger.info("=" * 60)
        results["f2"] = run_f2(args.pool, args.period)

    if args.f3 or args.all:
        logger.info("=" * 60)
        logger.info("F3: ML Stacking 元学习器")
        logger.info("=" * 60)
        results["f3"] = run_f3(args.pool, args.period)

    save_results(results, "strategy_fusion")
    logger.info("全部完成.")


if __name__ == "__main__":
    main()
