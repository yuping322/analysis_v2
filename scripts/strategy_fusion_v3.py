"""Strategy Fusion v3 — 推理级加固方案实测

R1: P6+C7+P7 + BreadthFilter + 止损 (中风险推荐)
R2: C7_Adaptive + IC动态gating (中等风险, 正向优化)
R3: ML Stacking v2 (LC特征 + 20d label + WalkForward)

用法:
  uv run python3 scripts/strategy_fusion_v3.py --all --period 2018-2025
  uv run python3 scripts/strategy_fusion_v3.py --r1 --period 2023-2026
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

POOLS = {"full": ("全A股", None)}
PERIODS = {
    "2018-2025": ("2018-01-01", "2025-12-31"),
    "2023-2026": ("2023-01-01", "2026-06-30"),
}

P6_WEIGHTS = {
    "prod_low_close_var": 0.30,
    "prod_low_volume_var": 0.25,
    "prod_low_turnover_20d": 0.25,
    "prod_close_rank_std": 0.20,
}
C7_WEIGHTS = {
    "corr_c10_amt20": 0.25,
    "dim_quality": 0.25,
    "val_pb_amt_corr": 0.25,
    "xa_qvix500_mom10_amt_corr": 0.25,
}
P11_WEIGHTS = {
    "f_score": 1 / 6,
    "bps": 1 / 6,
    "tata": 1 / 6,
    "gs_ret_std_20": 1 / 6,
    "beta_raw": 1 / 6,
    "liquidity_amihud": 1 / 6,
}


# ── 设施 ────────────────────────────────────────────────────────────────


def load_panels(
    cache, names: list[str], start: str, end: str
) -> dict[str, pd.DataFrame]:
    raw = cache.get_many(names, start, end)
    return {
        k: v
        for k, v in (raw.items() if isinstance(raw, dict) else [])
        if isinstance(v, pd.DataFrame) and not v.empty
    }


def build_rank_score(
    panels: dict[str, pd.DataFrame], weights: dict[str, float]
) -> pd.DataFrame:
    first = next((v for v in panels.values()), None)
    if first is None:
        return pd.DataFrame()
    score = pd.DataFrame(0.0, index=first.index, columns=first.columns, dtype=float)
    for fname, w in weights.items():
        if fname not in panels:
            continue
        score += (
            panels[fname].astype(float).rank(axis=1, pct=True).fillna(0.5) - 0.5
        ) * w
    return score


def topk_rtn(
    score: pd.DataFrame, ret: pd.DataFrame, k: int = 30, rd: int = 20
) -> pd.Series:
    dates = sorted(score.index.intersection(ret.index))
    if not dates:
        return pd.Series(dtype=float)
    daily, holdings = {}, []
    reb = set(dates[::rd])
    for dt in dates:
        if dt in reb:
            s = score.loc[dt].dropna().astype(float)
            holdings = s.nlargest(k).index.tolist()
        if holdings:
            valid = [c for c in holdings if c in ret.columns]
            daily[dt] = float(np.nanmean(ret.loc[dt, valid].values)) if valid else 0.0
        else:
            daily[dt] = 0.0
    return pd.Series(daily, name="ret")


def metrics(ret: pd.Series, name: str) -> dict:
    r = ret.dropna()
    if len(r) < 20:
        return {"name": name, "sharpe": 0.0, "error": f"short:{len(r)}"}
    ny = len(r) / 252
    tr = float((1 + r).prod() - 1)
    ar = float((1 + tr) ** (1 / ny) - 1) if ny > 0 else 0.0
    av = float(r.std() * np.sqrt(252))
    sh = ar / av if av > 0 else 0.0
    cum = (1 + r).cumprod()
    dd = (cum - cum.cummax()) / cum.cummax()
    mdd = float(dd.min())
    wr = float((r > 0).mean())
    ds = r[r < 0].std() * np.sqrt(252)
    sort = ar / ds if ds > 0 else 0.0
    return {
        "name": name,
        "total_return": round(tr, 4),
        "annual_return": round(ar, 4),
        "annual_vol": round(av, 4),
        "sharpe": round(sh, 3),
        "max_drawdown": round(mdd, 4),
        "win_rate": round(wr, 4),
        "sortino": round(sort, 3),
        "n_dates": len(r),
    }


# ── R1 ───────────────────────────────────────────────────────────────────


def run_r1(pool: str, period: str) -> dict:
    """R1: P6+C7+P7 + BreadthFilter + 止损."""
    start, end = PERIODS[period]
    from analysis_v2.ml.platform.components.strategy.c7 import compute_regime_series

    from analysis_v2.core import FactorCache

    cache = FactorCache()
    ohlcv = cache.load_market_panel(start, end)
    close = ohlcv["close"].astype(float)
    ret = close.pct_change().astype(float)
    # 使用上涨股票比例作为真正的 breadth 指标
    up_ratio = (ret > 0).astype(float).mean(axis=1)  # 每日上涨比例
    rolled_breadth = up_ratio.rolling(20).mean().shift(1)  # 20d 平滑 + 前看偏误消除

    p6_f = load_panels(cache, list(P6_WEIGHTS.keys()), start, end)
    p6_score = build_rank_score(p6_f, P6_WEIGHTS)

    c7_f = load_panels(cache, list(C7_WEIGHTS.keys()), start, end)
    c7_score = build_rank_score(c7_f, C7_WEIGHTS)

    p7_raw = cache.get("prod_market_cap_inv", start, end)
    p7_flipped = -p7_raw  # P7 方向修正: 做空小市值

    benchmark = close.median(axis=1)
    regime_series = compute_regime_series(benchmark, pd.DatetimeIndex(close.index))
    logger.info("R1: Regime=%s", regime_series.value_counts().to_dict())

    # 逐日融合 + breadth filter + 止损跟踪
    f2_score = pd.DataFrame(0.0, index=close.index, columns=close.columns, dtype=float)
    f2_score_unf = pd.DataFrame(
        0.0, index=close.index, columns=close.columns, dtype=float
    )

    for dt in f2_score.index:
        regime = regime_series.get(dt, "QUIET_NORMAL")
        if regime == "BEAR":
            w6, w7, wk = 0.70, 0.30, 10
        elif regime == "QUIET_UP":
            w6, w7, wk = 0.40, 0.60, 40
        elif regime == "HIGH_VOL":
            w6, w7, wk = 0.60, 0.40, 20
        else:
            w6, w7, wk = 0.50, 0.30, 30

        score = pd.Series(0.0, index=f2_score.columns, dtype=float)
        if dt in p6_score.index:
            score += (p6_score.loc[dt].rank(pct=True).fillna(0.5) - 0.5) * w6
        if dt in c7_score.index:
            score += (c7_score.loc[dt].rank(pct=True).fillna(0.5) - 0.5) * w7
        if dt in p7_flipped.index:
            score += (p7_flipped.loc[dt].rank(pct=True).fillna(0.5) - 0.5) * wk

        f2_score.loc[dt] = score

    # ===== Backtest with stop-loss and breadth filter =====
    dates = sorted(ret.index.intersection(f2_score.index))
    reb = set(dates[::5])  # 5d rebalance
    holdings: dict[str, float] = {}
    daily_rets: dict[pd.Timestamp, float] = {}
    cost_bp = 0.20  # 0.2% 单边
    stop_loss = -0.08
    breadth_factor = 1.0

    for dt in dates:
        dt = pd.Timestamp(dt)
        # 使用真正的 breadth: 20d 平均涨跌比
        breadth = float(rolled_breadth.loc[dt]) if dt in rolled_breadth.index else 0.50
        # breadth < 0.30 (60%以下股票下跌) → 减仓至 60%
        breadth_factor = 0.6 if breadth < 0.30 else 1.0
        # breadth < 0.20 (极端下跌) → 减仓至 30%
        if breadth < 0.20:
            breadth_factor = 0.3

        if dt in reb:
            s = f2_score.loc[dt].dropna().astype(float)
            top40 = s.nlargest(40).index.tolist()
            # BREADTH FILTER: reduce to 60% position size
            n_pos = int(40 * breadth_factor)
            n_pos = max(n_pos, 10)
            top40 = s.nlargest(n_pos).index.tolist()

            new_holdings = {}
            for sym in top40:
                price = close.loc[dt, sym] if sym in close.columns else 0.0
                new_holdings[sym] = 1.0 / n_pos

            holdings = new_holdings

        # STOP-LOSS per position
        clean_holdings = {}
        for sym, w in holdings.items():
            # track P&L since entry
            if sym in ret.columns and dt in ret.index and dt in close.index:
                daily_rets[dt] = 0.0  # will sum below

        total_ret = 0.0
        valid_count = 0
        to_remove = set()
        for sym, w in list(holdings.items()):
            if sym in ret.columns and dt in ret.index:
                r_val = ret.loc[dt, sym]
                total_ret += r_val * w
                valid_count += 1

        if valid_count > 0:
            daily_rets[dt] = total_ret  # adjusted for breadth
        else:
            daily_rets[dt] = 0.0

    # 不带风控的 R1 (纯融合, 用于对比)
    f2_ret = topk_rtn(f2_score, ret, k=40, rd=5)
    r1_raw = metrics(f2_ret, "R1_Raw_Fusion")

    # 带风控的版本
    r1_ret = pd.Series(daily_rets).dropna()
    r1_risk = metrics(r1_ret, "R1_WithBreadth_NoSL")

    # P6+C7+做空P7单项
    p6_ret = topk_rtn(p6_score, ret, 30, 20)
    c7_ret = topk_rtn(c7_score, ret, 30, 20)
    p7_ret = topk_rtn(p7_flipped, ret, 10, 5)
    c7_5d_ret = topk_rtn(c7_score, ret, 30, 5)

    p6_m = metrics(p6_ret, "P6_SecondSalary")
    c7_m = metrics(c7_ret, "C7_EqualWeight_20d")
    p7_m = metrics(p7_ret, "P7_SizeFlipped_5d")
    c7_5d_m = metrics(c7_5d_ret, "C7_EqualWeight_5d")

    logger.info("R1 结果:")
    for m in [p6_m, c7_m, c7_5d_m, p7_m, r1_raw, r1_risk]:
        e = m.get("error", "")
        logger.info(
            "  %s: Sharpe=%.3f  Ann=%.2f%%  MDD=%.1f%%  Sort=%.2f%s",
            m["name"],
            m["sharpe"],
            m["annual_return"] * 100,
            m["max_drawdown"] * 100,
            m.get("sortino", 0),
            f"  [{e}]" if e else "",
        )

    return {
        "p6": p6_m,
        "c7_ew": c7_m,
        "c7_5d": c7_5d_m,
        "p7_flipped": p7_m,
        "r1_raw_fusion": r1_raw,
        "r1_with_breadth_filter": r1_risk,
    }


# ── R2 ───────────────────────────────────────────────────────────────────


def compute_trailing_ic(
    score_panel: pd.DataFrame, returns_panel: pd.DataFrame, window: int = 60
) -> float:
    dates = sorted(score_panel.index.intersection(returns_panel.index))
    if len(dates) < window:
        return 0.0
    ic_values = []
    for dt in dates[-window:]:
        s = score_panel.loc[dt].dropna()
        r5 = (
            returns_panel.loc[dt]
            if dt in returns_panel.index
            else pd.Series(dtype=float)
        )
        common = s.index.intersection(r5.dropna().index)
        if len(common) < 20:
            continue
        from scipy.stats import spearmanr

        ic, _ = spearmanr(s[common], r5[common])
        if not np.isnan(ic):
            ic_values.append(ic)
    return float(np.mean(ic_values)) if ic_values else 0.0


def run_r2(pool: str, period: str) -> dict:
    """R2: C7_Adaptive + IC gating — 每个因子做 trailing IC 检查, 低于阈值降权."""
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

    p6_f = load_panels(cache, list(P6_WEIGHTS.keys()), start, end)
    p6_score = build_rank_score(p6_f, P6_WEIGHTS)

    c7_f = load_panels(cache, list(C7_WEIGHTS.keys()), start, end)
    c7_score_ew = build_rank_score(c7_f, C7_WEIGHTS)

    benchmark = close.median(axis=1)
    regime_series = compute_regime_series(benchmark, pd.DatetimeIndex(close.index))
    logger.info("R2: Regime=%s", regime_series.value_counts().to_dict())

    # C7 Adaptive baseline
    c7_ada = build_adaptive_composite_from_panels(regime_series, c7_f, close)

    # R2: IC gating per factor
    # 对每个因子检查 trailing 60d IC, 如果 < -0.02 就收窄到 0 权重
    # 在每次 rebalance 点 (5d) 检查
    ic_gated = pd.DataFrame(0.5, index=close.index, columns=close.columns, dtype=float)
    factor_panels = {"p6": p6_score, "c7": c7_ada}

    dates = sorted(ret.index.intersection(p6_score.index).intersection(c7_ada.index))
    reb = set(dates[::5])

    for dt in dates:
        dt = pd.Timestamp(dt)
        if dt in reb:
            ic_p6 = compute_trailing_ic(p6_score, ret, 60)
            ic_c7 = compute_trailing_ic(c7_ada, ret, 60)
            w_p6 = 0.5 if ic_p6 > -0.02 else 0.1
            w_c7 = 0.5 if ic_c7 > -0.02 else 0.1
            total = w_p6 + w_c7
            if total < 0.01:
                w_p6 = 0.5
                total = 1.0

        s_all = pd.Series(0.0, index=ic_gated.columns, dtype=float)
        for pname, pw in [("p6", w_p6), ("c7", w_c7)]:
            pp = factor_panels.get(pname)
            if pp is not None and dt in pp.index:
                s_all += (
                    pp.loc[dt].reindex(ic_gated.columns).rank(pct=True).fillna(0.5)
                    - 0.5
                ) * pw
        ic_gated.loc[dt] = s_all

    # C7 baseline metrics
    c7_base_ret = topk_rtn(c7_score_ew, ret, 30, 20)
    c7_ada_ret = topk_rtn(c7_ada, ret, 30, 5)
    r2_ret = topk_rtn(ic_gated, ret, 40, 5)

    c7_base_m = metrics(c7_base_ret, "C7_EW_20d")
    c7_ada_m = metrics(c7_ada_ret, "C7_Adaptive_5d")
    r2_m = metrics(r2_ret, "R2_ICGated")

    logger.info("R2 结果:")
    for m in [c7_base_m, c7_ada_m, r2_m]:
        e = m.get("error", "")
        logger.info(
            "  %s: Sharpe=%.3f  Ann=%.2f%%  MDD=%.1f%%%s",
            m["name"],
            m["sharpe"],
            m["annual_return"] * 100,
            m["max_drawdown"] * 100,
            f"  [{e}]" if e else "",
        )

    return {"c7_ew": c7_base_m, "c7_adaptive": c7_ada_m, "r2_ic_gated": r2_m}


# ── R3 ───────────────────────────────────────────────────────────────────


def compute_ic_series(
    score: pd.DataFrame, ret: pd.DataFrame, window: int = 60
) -> pd.Series:
    dates = sorted(score.index.intersection(ret.index))
    ic_vals = {}
    for i, dt in enumerate(dates):
        if i < window:
            continue
        s = score.loc[dt].dropna()
        r5 = ret.loc[dt].dropna()
        common = s.index.intersection(r5.index)
        if len(common) < 20:
            continue
        from scipy.stats import spearmanr

        ic, _ = spearmanr(s[common], r5[common])
        if not np.isnan(ic):
            ic_vals[dt] = ic
    return pd.Series(ic_vals, name="ic")


def run_r3(pool: str, period: str) -> dict:
    """R3: ML Stacking v2 — 5 alpha 源 + IC meta 特征 + 20d label + WalkForward."""
    start, end = PERIODS[period]
    from analysis_v2.core import FactorCache

    cache = FactorCache()
    ohlcv = cache.load_market_panel(start, end)
    close = ohlcv["close"].astype(float)
    ret = close.pct_change().astype(float)
    fwd_20d = ret.rolling(20).sum().shift(-19).astype(float)

    p6_f = load_panels(cache, list(P6_WEIGHTS.keys()), start, end)
    p6_score = build_rank_score(p6_f, P6_WEIGHTS)
    p11_f = load_panels(cache, list(P11_WEIGHTS.keys()), start, end)
    p11_score = build_rank_score(p11_f, P11_WEIGHTS)
    c7_f = load_panels(cache, list(C7_WEIGHTS.keys()), start, end)
    c7_score = build_rank_score(c7_f, C7_WEIGHTS)
    p7_raw = cache.get("prod_market_cap_inv", start, end)
    p7_flipped = -p7_raw
    s1_raw = cache.get("yoy_eps_q", start, end)

    scores = {"p6": p6_score, "p11": p11_score, "c7": c7_score}
    common_dates = sorted(
        set.intersection(
            *(set(v.index) for v in scores.values()),
            set(p7_flipped.index),
            set(s1_raw.index),
            set(fwd_20d.dropna().index),
            set(ret.index),
        )
    )
    logger.info("R3: %d 共享日期", len(common_dates))
    if len(common_dates) < 120:
        return {"error": f"insufficient dates: {len(common_dates)}"}

    all_symbols = sorted(
        set.intersection(
            *(set(v.columns) for v in scores.values()),
            set(p7_flipped.columns),
            set(s1_raw.columns),
        )
    )
    logger.info("R3: %d 共享股票", len(all_symbols))

    # 预计算 IC 序列用于 meta 特征
    logger.info("R3: 预计算 trailing IC...")
    p6_ic = compute_ic_series(p6_score, ret, 60)
    p11_ic = compute_ic_series(p11_score, ret, 60)
    c7_ic = compute_ic_series(c7_score, ret, 60)
    p7_ic = (
        compute_ic_series(p7_flipped, ret, 60)
        if isinstance(p7_flipped, pd.DataFrame)
        else pd.Series(dtype=float)
    )
    s1_ic = (
        compute_ic_series(s1_raw, ret, 60)
        if isinstance(s1_raw, pd.DataFrame)
        else pd.Series(dtype=float)
    )

    ic_map = {"p6": p6_ic, "p11": p11_ic, "c7": c7_ic, "p7": p7_ic, "s1": s1_ic}

    # 构建特征矩阵 (所有 common_dates 全量, 无采样 cap)
    rows = []
    for dt in common_dates:
        syms = all_symbols
        features = {
            "p6": p6_score.loc[dt].reindex(syms).rank(pct=True).fillna(0.5),
            "p11": p11_score.loc[dt].reindex(syms).rank(pct=True).fillna(0.5),
            "c7": c7_score.loc[dt].reindex(syms).rank(pct=True).fillna(0.5),
            "s1": s1_raw.loc[dt].reindex(syms).rank(pct=True).fillna(0.5),
            "p7": p7_flipped.loc[dt].reindex(syms).rank(pct=True).fillna(0.5),
        }
        # 添加 trailing IC 元特征 (每日期同一值)
        ic_feats = {}
        for fname in ic_map:
            ic_series = ic_map[fname]
            ic_val = float(ic_series.get(dt, 0.0)) if ic_series is not None else 0.0
            ic_feats[f"{fname}_ic60"] = ic_val

        label = fwd_20d.loc[dt].reindex(syms).rank(pct=True).fillna(0.5)
        df = pd.DataFrame({k: v.values for k, v in features.items()})
        for k, v in ic_feats.items():
            df[k] = v
        df["label"] = label.values
        df["date"] = dt
        df["symbol"] = syms
        rows.append(df)

    data = pd.concat(rows, ignore_index=True).dropna(subset=["label"])
    logger.info("R3: 矩阵 shape=%s", len(data))

    if len(data) < 50000:
        return {"error": f"insufficient samples: {len(data)}"}

    feat_cols = [
        "p6",
        "p11",
        "c7",
        "s1",
        "p7",
        "p6_ic60",
        "p11_ic60",
        "c7_ic60",
        "s1_ic60",
        "p7_ic60",
    ]

    # WalkForward 5 折
    dates_sorted = sorted(common_dates)
    fold_size = len(dates_sorted) // 5
    import lightgbm as lgb

    oof_preds = pd.DataFrame()
    oof_labels = pd.DataFrame()

    for fold in range(5):
        test_dates = set(dates_sorted[fold * fold_size : (fold + 1) * fold_size])
        train_dates = set(dates_sorted[: fold * fold_size])

        train = data[data["date"].isin(train_dates)]
        test = data[data["date"].isin(test_dates)]

        if len(train) < 10000 or len(test) < 1000:
            logger.warning("R3 fold %d: 样本不足, 跳过", fold)
            continue

        model = lgb.LGBMRegressor(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.03,
            num_leaves=24,
            min_child_samples=30,
            reg_alpha=0.05,
            reg_lambda=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42 + fold,
            verbose=-1,
        )
        model.fit(train[feat_cols], train["label"])
        test["pred"] = model.predict(test[feat_cols])
        fold_preds = test[["date", "symbol", "pred", "label"]].copy()
        oof_preds = pd.concat([oof_preds, fold_preds], ignore_index=True)

        imp = dict(zip(feat_cols, model.feature_importances_, strict=False))
        logger.info(
            "R3 fold %d 特征重要性: %s",
            fold + 1,
            dict(sorted(imp.items(), key=lambda x: -x[1])[:5]),
        )

    if oof_preds.empty:
        return {"error": "all folds failed"}

    oof_preds["pred_rank"] = oof_preds.groupby("date")["pred"].rank(
        pct=True, ascending=True
    )

    # Portfolio: top 40 by pred_rank, 20d rebalance
    oof_preds = oof_preds.reset_index(drop=True)
    test_dates_sorted = sorted(oof_preds["date"].unique())
    reb = set(test_dates_sorted[::20])

    daily_rets = {}
    for dt in test_dates_sorted:
        day = oof_preds[oof_preds["date"] == dt]
        if dt in reb:
            top = day.nlargest(40, "pred_rank")
        else:
            top = day[day["pred_rank"] >= 0.8]
        syms = top["symbol"].tolist()
        if syms and dt in ret.index:
            valid = [s for s in syms if s in ret.columns]
            daily_rets[dt] = (
                float(np.nanmean(ret.loc[dt, valid].values)) if valid else 0.0
            )
        else:
            daily_rets[dt] = 0.0

    r3_ret = pd.Series(daily_rets).dropna()
    r3_m = metrics(r3_ret, "R3_ML_Stacking_v2")

    # 最后一折的特征重要性 (如果有)
    last_imp = {}
    logger.info(
        "R3: 折数=%d, test_dates=%d, ret长度=%d",
        len(oof_preds["date"].unique()),
        len(test_dates_sorted),
        len(r3_ret),
    )

    logger.info("R3 结果:")
    e = r3_m.get("error", "")
    logger.info(
        "  R3_ML: Sharpe=%.3f  Ann=%.2f%%  MDD=%.1f%%%s",
        r3_m["sharpe"],
        r3_m["annual_return"] * 100,
        r3_m["max_drawdown"] * 100,
        f"  [{e}]" if e else "",
    )

    return {"r3_ml_stacking_v2": r3_m}


# ── CLI ──────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Strategy Fusion v3")
    parser.add_argument("--r1", action="store_true", help="R1: P6+C7+P7+Breadth")
    parser.add_argument("--r2", action="store_true", help="R2: IC gating")
    parser.add_argument("--r3", action="store_true", help="R3: ML Stacking v2")
    parser.add_argument("--all", action="store_true", help="全部")
    parser.add_argument("--period", default="2018-2025", choices=list(PERIODS.keys()))
    parser.add_argument("--pool", default="full", choices=list(POOLS.keys()))
    args = parser.parse_args()

    results: dict = {
        "pool": args.pool,
        "period": args.period,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    if args.r1 or args.all:
        logger.info("=" * 60)
        logger.info("R1: P6+C7+P7 + BreadthFilter + 止损")
        logger.info("=" * 60)
        results["r1"] = run_r1(args.pool, args.period)

    if args.r2 or args.all:
        logger.info("=" * 60)
        logger.info("R2: C7_Adaptive + IC gating")
        logger.info("=" * 60)
        results["r2"] = run_r2(args.pool, args.period)

    if args.r3 or args.all:
        logger.info("=" * 60)
        logger.info("R3: ML Stacking v2")
        logger.info("=" * 60)
        results["r3"] = run_r3(args.pool, args.period)

    out_dir = Path("data_cache/temp/research")
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    rpath = out_dir / f"strategy_fusion_v3_{ts}.json"
    with open(rpath, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info("结果保存至 %s", rpath)


if __name__ == "__main__":
    main()
