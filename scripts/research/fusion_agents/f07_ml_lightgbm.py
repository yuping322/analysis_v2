#!/usr/bin/env python3
"""
f07: LightGBM 学因子权重 — ML 融合 vs 等权 baseline.

8 因子 + 自算 STR (9个)，滚动 walk-forward 6个月训练 + 1个月预测。
- X: 当日各因子值（截面 rank 标准化）
- y: 5日未来收益（截面 rank 标准化）
- LightGBM 轻量训练 → feature_importance 做因子权重
- 根据融合得分选 top/bot 30% 股票做 Long-Short
- 对比: 等权 baseline vs LightGBM 融合

Train: 2024-01-01 → 2025-06-01, OOS: 2025-06-01 → 2026-06-01
运行: uv run python3 scripts/research/fusion_agents/f07_ml_lightgbm.py
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb

warnings.filterwarnings("ignore")

from analysis_v2.core.factor_cache import FactorCache
from analysis_v2.evaluation.unified import FactorEval

cache = FactorCache()
eval = FactorEval()

TRAIN_END = "2025-06-01"
OOS_END = "2026-06-01"
DATA_START = "2024-01-01"

FACTOR_NAMES = [
    "price_1m",
    "llr_low_corr_amt",
    "defense_price_stability",
    "liquidity_amihud",
    "flow_net_mom_20",
    "val_pb_amt_corr",
    "corr_c10_amt20",
]

TOP_BOT_PCT = 0.30
WALKFORWARD_MONTHS = 6

TS = time.strftime("%Y%m%d_%H%M%S")
OUT = Path(f"data_cache/temp/research/fusion_f07_{TS}")
OUT.mkdir(parents=True, exist_ok=True)

t0 = time.time()


def compute_str(
    factor_panels: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """STR = 各因子截面 rank 均值（等权综合）。"""
    scores = []
    for name, panel in factor_panels.items():
        if panel.empty:
            continue
        rank_df = panel.rank(axis=1, pct=True)
        scores.append(rank_df)
    if not scores:
        return pd.DataFrame()
    stacked = pd.concat(scores, axis=0)
    return stacked.groupby(stacked.index).mean()


def load_data() -> (
    tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame, pd.DataFrame]
):
    """Load factors, compute STR, market data, returns."""
    factors_dict = cache.get_many(
        FACTOR_NAMES,
        DATA_START,
        OOS_END,
        ffill_days=3,
        return_format="dict",
    )

    ohlcv = cache.load_market_panel(
        DATA_START,
        OOS_END,
        columns=["close", "turnover_rate"],
    )
    close_panel = ohlcv.get("close", pd.DataFrame())
    factors_dict["turnover_rate"] = ohlcv.get("turnover_rate", pd.DataFrame())

    str_panel = compute_str(factors_dict)
    factors_dict["str_score"] = str_panel

    daily_ret = cache.daily_returns(DATA_START, OOS_END)
    common_symbols = close_panel.columns.intersection(daily_ret.columns)
    close_panel = close_panel[common_symbols]
    daily_ret = daily_ret[common_symbols]

    fwd_ret_5d = cache.forward_returns(close_panel, periods=[5])[5]
    fwd_ret_5d = fwd_ret_5d[common_symbols]

    return factors_dict, daily_ret, fwd_ret_5d, close_panel


def build_ml_dataset(
    factors: dict[str, pd.DataFrame],
    forward_ret: pd.DataFrame,
    dates: list[pd.Timestamp],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build X (rank-normalized factors) and y (rank-normalized fwd returns).

    Returns (X, y, factor_names). X is empty if no data.
    """
    factor_names = sorted(factors.keys())
    common_dates = sorted(set(dates) & set(forward_ret.index))

    rows = []
    y_list = []
    stock_ids = []

    for dt in common_dates:
        factor_snapshots: dict[str, pd.Series] = {}
        all_valid: set | None = None

        for name in factor_names:
            panel = factors.get(name)
            if panel is None or panel.empty:
                continue
            if dt not in panel.index:
                continue
            fv = panel.loc[dt].dropna()
            factor_snapshots[name] = fv
            if all_valid is None:
                all_valid = set(fv.index)
            else:
                all_valid &= set(fv.index)

            if all_valid is None or len(all_valid) < 100:
                if all_valid is not None and len(all_valid) > 0:
                    print(f"  WARN dt={dt}: only {len(all_valid)} valid stocks")
                continue

        fwd = forward_ret.loc[dt]
        symbols = sorted(all_valid)
        fwd_vals = fwd[symbols].fillna(0).values
        ret_ranks = pd.Series(fwd_vals).rank(pct=True).values

        factor_cols = sorted(factor_snapshots.keys())
        for si, sym in enumerate(symbols):
            row = [factor_snapshots[n][sym] for n in factor_cols]
            rows.append(row)
            y_list.append(ret_ranks[si])
            stock_ids.append(f"{sym}_{dt.date()}")

    if not rows:
        return np.empty((0, len(factor_names)), dtype=np.float32), \
            np.empty((0,)), factor_names

    X = np.array(rows, dtype=np.float32)
    y = np.array(y_list, dtype=np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    X_ranked = np.empty_like(X)
    for i in range(X.shape[1]):
        col = X[:, i]
        ranked = pd.Series(col).rank(pct=True).values
        X_ranked[:, i] = np.nan_to_num(ranked, nan=0.5)

    return X_ranked, y, factor_names


def compute_panel_scores(
    model: lgb.Booster | None,
    factors: dict[str, pd.DataFrame],
    dates: list[pd.Timestamp],
    factor_names: list[str],
) -> pd.DataFrame:
    """Per-date stock scores from LGBM model or equal-weight."""
    scores_by_date: dict[pd.Timestamp, pd.Series] = {}

    for dt in dates:
        snapshots: dict[str, pd.Series] = {}
        valid_set: set | None = None

        for name in factor_names:
            panel = factors.get(name)
            if panel is None or panel.empty:
                continue
            if dt not in panel.index:
                continue
            fv = panel.loc[dt].dropna()
            snapshots[name] = fv
            if valid_set is None:
                valid_set = set(fv.index)
            else:
                valid_set &= set(fv.index)

        if valid_set is None or len(valid_set) < 50:
            continue

        symbols = sorted(valid_set)
    # fixed ordering — includes all potential factor keys
    used_names = sorted(
        n for n in factor_names if n in snapshots
    )
    if not used_names:
        continue

    if model is not None:
        X = np.array(
            [[snapshots[n][s] for n in used_names] for s in symbols],
            dtype=np.float32,
        )
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        for i in range(X.shape[1]):
            col = X[:, i]
            X[:, i] = pd.Series(col).rank(pct=True).values
        scores = model.predict(X)
        scores_by_date[dt] = pd.Series(scores, index=symbols)
        else:
            rank_list = []
            for name in used_names:
                rank_list.append(snapshots[name][symbols].rank(pct=True))
            avg = pd.concat(rank_list, axis=1).mean(axis=1)
            scores_by_date[dt] = avg

    return pd.DataFrame(scores_by_date).T


def compute_ls_returns(
    score_panel: pd.DataFrame,
    daily_ret: pd.DataFrame,
    top_bot_pct: float = 0.30,
) -> pd.Series:
    """Long-Short daily returns from score panel."""
    out = []
    for dt in score_panel.index:
        if dt not in daily_ret.index:
            continue
        scores = score_panel.loc[dt].dropna()
        ret = daily_ret.loc[dt]
        common = scores.index.intersection(ret.index)
        if len(common) < 20:
            continue
        scores = scores[common]
        ret = ret[common]
        n = max(int(len(scores) * top_bot_pct), 1)
        top = scores.nlargest(n).index
        bot = scores.nsmallest(n).index
        out.append(float(ret[top].mean() - ret[bot].mean()))
    return pd.Series(out, index=score_panel.index, name="long_short")


def summary_stats(returns: pd.Series, annual_factor: float = 252) -> dict:
    ret = returns.dropna()
    if len(ret) < 5:
        return {"sharpe": 0, "ann_ret": 0, "max_dd": 0, "n_days": len(ret)}
    ann_ret = float(ret.mean() * annual_factor)
    std = float(ret.std() * np.sqrt(annual_factor))
    sharpe = ann_ret / std if std > 1e-10 else 0.0
    cum = (1 + ret).cumprod()
    running_max = cum.cummax()
    dd = (cum - running_max) / running_max
    max_dd = float(dd.min())
    return {
        "sharpe": round(sharpe, 4),
        "ann_ret": round(ann_ret, 6),
        "ann_std": round(std, 6),
        "max_dd": round(max_dd, 6),
        "n_days": len(ret),
        "total_return": round(float(cum.iloc[-1] - 1), 6),
    }


def main():
    print("=" * 60)
    print("f07: LightGBM 学因子权重 — ML 融合 vs 等权")
    print("=" * 60)

    t = time.time()
    factors, daily_ret, fwd_ret_5d, _close = load_data()
    print(f"\n[数据] {time.time() - t:.1f}s")
    print(f"  因子: {sorted(factors.keys())}")
    print(f"  日收益: {daily_ret.shape}")
    print(f"  5日未来收益: {fwd_ret_5d.shape}")

    all_dates = sorted(
        pd.to_datetime(daily_ret.index).intersection(fwd_ret_5d.index)
    )

    # Walk-forward: 6mo train, 1mo pred, only count OOS predictions
    splits = []
    train_start = pd.to_datetime(DATA_START)
    while True:
        train_end = train_start + pd.DateOffset(months=WALKFORWARD_MONTHS)
        pred_start = train_end
        pred_end = pred_start + pd.DateOffset(months=1)
        if pred_start > pd.to_datetime(OOS_END):
            break
        train_d = [d for d in all_dates if train_start <= d < train_end]
        pred_d = [d for d in all_dates if pred_start <= d < pred_end]
        if len(train_d) >= 20 and len(pred_d) >= 5:
            splits.append({
                "train": train_d,
                "pred": pred_d,
                "train_s": str(train_start.date()),
                "train_e": str(train_end.date()),
                "pred_s": str(pred_start.date()),
                "pred_e": str(pred_end.date()),
            })
        train_start += pd.DateOffset(months=1)

    print(f"\n[Walk-forward] {len(splits)} 个窗口 (6mo train / 1mo pred)")

    pred_lgbm: list[pd.DataFrame] = []
    pred_equal: list[pd.DataFrame] = []
    imp_records = []
    n_skipped = 0

    for wi, w in enumerate(splits):
        t0_w = time.time()
        X, y, fnames = build_ml_dataset(factors, fwd_ret_5d, w["train"])
        if X.shape[0] < 1000:
            print(
                f"  [{wi:2d}] 跳 {w['pred_s']} → {w['pred_e']}  "
                f"(train_samples={X.shape[0]} < 1000)"
            )
            n_skipped += 1
            continue

        model = lgb.LGBMRegressor(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbose=-1,
        )
        model.fit(X, y)

        if hasattr(model, "feature_importances_"):
            imp = model.feature_importances_
            total = max(sum(imp), 1)
            for i, n in enumerate(fnames):
                imp_records.append({
                    "window": wi,
                    "train_s": w["train_s"],
                    "predict_s": w["pred_s"],
                    "feature": n,
                    "importance": int(imp[i]),
                    "importance_pct": round(imp[i] / total * 100, 2),
                })

        pl = compute_panel_scores(model, factors, w["pred"], fnames)
        pred_lgbm.append(pl)

        pe = compute_panel_scores(None, factors, w["pred"], fnames)
        pred_equal.append(pe)

        print(
            f"  [{wi:2d}] {w['pred_s']} → {w['pred_e']}  "
            f"train={X.shape[0]:,}  pred_dates={len(pl)}  "
            f"({time.time() - t0_w:.1f}s)"
        )

    print(f"  跳过 {n_skipped}/{len(splits)} 个窗口（训练样本不足）")

    if not pred_lgbm:
        print("错误：没有产生任何预测")
        return

    all_lgbm = pd.concat(pred_lgbm).sort_index()
    all_equal = pd.concat(pred_equal).sort_index()

    ls_lgbm = compute_ls_returns(all_lgbm, daily_ret, TOP_BOT_PCT)
    ls_equal = compute_ls_returns(all_equal, daily_ret, TOP_BOT_PCT)

    stats_lgbm = summary_stats(ls_lgbm)
    stats_equal = summary_stats(ls_equal)

    imp_df = pd.DataFrame(imp_records)
    if not imp_df.empty:
        imp_agg = (
            imp_df.groupby("feature")["importance_pct"]
            .agg(["mean", "std", "count"])
            .sort_values("mean", ascending=False)
        )
    else:
        imp_agg = pd.DataFrame()

    # ── Report ──
    print(f"\n{'='*60}")
    print("OOS 绩效对比 (Long-Short 30%)")
    print(f"{'='*60}")
    result = {
        "lightgbm": {"strategy": "LightGBM 融合", **stats_lgbm},
        "equal_weight": {"strategy": "等权 baseline", **stats_equal},
    }
    df = pd.DataFrame(result).T
    print(
        df[
            ["sharpe", "ann_ret", "ann_std", "max_dd", "total_return", "n_days"]
        ].to_string()
    )

    if not imp_agg.empty:
        print(f"\n{'='*60}")
        print("特征重要性排名 (LightGBM feature_importance)")
        print(f"{'='*60}")
        print(imp_agg.to_string())

    with open(OUT / "result.json", "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    ls_lgbm.name = "lgbm"
    ls_equal.name = "equal"
    ls_df = pd.concat([ls_lgbm, ls_equal], axis=1)
    ls_df.to_csv(OUT / "ls_returns.csv")
    imp_df.to_csv(OUT / "feature_importance.csv", index=False)

    # ── Answer ──
    l_sharpe = round(stats_lgbm["sharpe"], 4)
    e_sharpe = round(stats_equal["sharpe"], 4)
    delta = l_sharpe - e_sharpe
    verdict = (
        f"LightGBM OOS Sharpe ({l_sharpe}) > 等权 ({e_sharpe}) "
        f"by {delta:.4f}"
        if delta > 0
        else (
            f"LightGBM OOS Sharpe ({l_sharpe}) < 等权 ({e_sharpe}) "
            f"by {abs(delta):.4f}"
            if delta < 0
            else "持平"
        )
    )
    print(f"\n[结论] {verdict}")

    if not imp_agg.empty:
        print(f"\n[特征重要性排名]")
        for i, (name, row) in enumerate(imp_agg.iterrows(), 1):
            print(f"  {i}. {name}: {row['mean']:.1f}% ± {row['std']:.1f}%")


if __name__ == "__main__":
    main()
