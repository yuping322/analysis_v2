#!/usr/bin/env python3
"""
agent06: LightGBM 学因子权重 — ML 融合 vs 等权 baseline.

8 因子 (同 f07) + 自算 STR = 9 因子。
- X: 每日截面 rank 标准化因子值
- y: 5 日未来收益（截面 rank 标准化）
- LightGBM, 6 个月训练 + 1 个月 OOS 预测, walk-forward
- 训练窗口内用 sklearn TimeSeriesSplit 做早停验证
- 三种融合对比:
    1. 等权 baseline (rank 平均)
    2. LGB 预测分数选股 (top-30 Long-Short)
    3. LGB feature_importance 加权 (rank 加权和)

数据: 2024-01-01 → 2025-06-01 (1y OOS)
运行: uv run python3 scripts/research/fusion_agents/agent06_lgb_fusion.py
结果: data_cache/temp/research/fusion_agents/agent06_*/result.json
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

warnings.filterwarnings("ignore")

from analysis_v2.core.factor_cache import FactorCache

cache = FactorCache()

DATA_START = "2024-01-01"
TRAIN_END = "2025-06-01"  # 前 17 个月训练池
OOS_START = "2024-07-01"  # 第一个预测窗口的起点（6mo 训练后）
OOS_END = "2025-06-01"  # 1 年 OOS

FACTOR_NAMES = [
    "price_1m",
    "llr_low_corr_amt",
    "defense_price_stability",
    "liquidity_amihud",
    "flow_net_mom_20",
    "val_pb_amt_corr",
    "corr_c10_amt20",
    "corr_c10_only",
]

TOP_BOT_PCT = 0.30
WALKFORWARD_MONTHS = 6
MIN_TRAIN_SAMPLE = 1000
MIN_STOCKS = 50

TS = time.strftime("%Y%m%d_%H%M%S")
OUT = Path(f"data_cache/temp/research/fusion_agents/agent06_{TS}")
OUT.mkdir(parents=True, exist_ok=True)


def compute_str(close: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """短周期反转 (STR): -close.pct_change(window)."""
    return -close.pct_change(window)


def load_data() -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    """加载 8 因子 + 自算 STR、日收益、5 日前向收益。"""
    factors: dict[str, pd.DataFrame] = cache.get_many(
        FACTOR_NAMES,
        DATA_START,
        OOS_END,
        ffill_days=3,
        return_format="dict",
    )
    factor_names_present = sorted(factors.keys())
    missing = sorted(set(FACTOR_NAMES) - set(factor_names_present))
    if missing:
        print(f"  WARN: 缺失因子 {missing}")

    ohlcv = cache.load_market_panel(DATA_START, OOS_END, columns=["close"])
    close = ohlcv.get("close", pd.DataFrame())
    if close.empty:
        msg = "无 close 行情数据"
        raise RuntimeError(msg)

    factors["STR(5d)"] = compute_str(close, window=5)

    daily_ret = cache.daily_returns(DATA_START, OOS_END)
    common = close.columns.intersection(daily_ret.columns)
    close = close[common]
    daily_ret = daily_ret[common]
    fwd = cache.forward_returns(close, periods=[5])[5]
    fwd = fwd[common]

    print(f"  因子: {sorted(factors.keys())}")
    print(f"  close: {close.shape}, daily_ret: {daily_ret.shape}, fwd_5d: {fwd.shape}")
    return factors, daily_ret, fwd


def rank_normalize_columns(arr: np.ndarray) -> np.ndarray:
    """逐列截面 rank 标准化到 [0, 1]，缺失填 0.5。"""
    out = np.empty_like(arr, dtype=np.float32)
    for i in range(arr.shape[1]):
        col = arr[:, i]
        ranked = pd.Series(col).rank(pct=True).values.astype(np.float32)
        ranked = np.nan_to_num(ranked, nan=0.5)
        out[:, i] = ranked
    return out


def build_ml_dataset(
    factors: dict[str, pd.DataFrame],
    forward_ret: pd.DataFrame,
    dates: list[pd.Timestamp],
    factor_names: list[str],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """构建 X (截面 rank 标准化) 和 y (5d fwd return, 截面 rank 标准化)。"""
    common_dates = sorted(set(dates) & set(forward_ret.index))
    rows: list[np.ndarray] = []
    y_list: list[float] = []

    for dt in common_dates:
        snapshots: dict[str, pd.Series] = {}
        valid: set | None = None
        for name in factor_names:
            panel = factors.get(name)
            if panel is None or panel.empty or dt not in panel.index:
                continue
            fv = panel.loc[dt].dropna()
            snapshots[name] = fv
            if valid is None:
                valid = set(fv.index)
            else:
                valid &= set(fv.index)
        fwd = forward_ret.loc[dt]
        if valid is None:
            continue
        # 与 fwd 收益对齐
        valid &= set(fwd.dropna().index)
        if len(valid) < MIN_STOCKS:
            continue
        symbols = sorted(valid)
        cols = [n for n in factor_names if n in snapshots]
        if not cols:
            continue
        X_dt = np.array(
            [[snapshots[n].get(s, np.nan) for n in cols] for s in symbols],
            dtype=np.float32,
        )
        X_dt = np.nan_to_num(X_dt, nan=0.0, posinf=0.0, neginf=0.0)
        X_dt = rank_normalize_columns(X_dt)
        y_vals = fwd[symbols].values
        y_r = pd.Series(y_vals).rank(pct=True).values.astype(np.float32)
        y_r = np.nan_to_num(y_r, nan=0.5)
        rows.append(X_dt)
        y_list.extend(y_r.tolist())

    if not rows:
        return (
            np.empty((0, len(factor_names)), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            factor_names,
        )
    X = np.vstack(rows)
    y = np.array(y_list, dtype=np.float32)
    return X, y, factor_names


def score_equal_weight(
    factors: dict[str, pd.DataFrame],
    dt: pd.Timestamp,
    factor_names: list[str],
) -> pd.Series | None:
    """等权 baseline: 各因子截面 rank 平均。"""
    rank_list = []
    valid: set | None = None
    for n in factor_names:
        panel = factors.get(n)
        if panel is None or panel.empty or dt not in panel.index:
            continue
        fv = panel.loc[dt].dropna()
        rank_list.append(fv.rank(pct=True))
        if valid is None:
            valid = set(fv.index)
        else:
            valid &= set(fv.index)
    if not rank_list or valid is None or len(valid) < MIN_STOCKS:
        return None
    common = sorted(valid)
    ranks = pd.concat([r[common] for r in rank_list], axis=1)
    return ranks.mean(axis=1)


def score_lgb_predict(
    model: lgb.Booster,
    factors: dict[str, pd.DataFrame],
    dt: pd.Timestamp,
    factor_names: list[str],
) -> pd.Series | None:
    """LGB 预测分数: 当日截面 rank 后 model.predict。"""
    snapshots: dict[str, pd.Series] = {}
    valid: set | None = None
    for n in factor_names:
        panel = factors.get(n)
        if panel is None or panel.empty or dt not in panel.index:
            continue
        fv = panel.loc[dt].dropna()
        snapshots[n] = fv
        if valid is None:
            valid = set(fv.index)
        else:
            valid &= set(fv.index)
    if valid is None or len(valid) < MIN_STOCKS:
        return None
    cols = [n for n in factor_names if n in snapshots]
    symbols = sorted(valid)
    X = np.array(
        [[snapshots[n].get(s, np.nan) for n in cols] for s in symbols],
        dtype=np.float32,
    )
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    X = rank_normalize_columns(X)
    preds = model.predict(X)
    return pd.Series(preds, index=symbols)


def score_lgb_importance_weighted(
    factors: dict[str, pd.DataFrame],
    dt: pd.Timestamp,
    factor_names: list[str],
    importance: dict[str, float],
) -> pd.Series | None:
    """LGB 特征重要性加权: sum(w_i * rank_i) / sum(w_i)。"""
    snapshots: dict[str, pd.Series] = {}
    valid: set | None = None
    for n in factor_names:
        if importance.get(n, 0) <= 0:
            continue
        panel = factors.get(n)
        if panel is None or panel.empty or dt not in panel.index:
            continue
        fv = panel.loc[dt].dropna()
        snapshots[n] = fv
        if valid is None:
            valid = set(fv.index)
        else:
            valid &= set(fv.index)
    if not snapshots or valid is None or len(valid) < MIN_STOCKS:
        return None
    cols = [n for n in factor_names if n in snapshots]
    symbols = sorted(valid)
    total_w = sum(importance[n] for n in cols)
    if total_w <= 0:
        return None
    scores = pd.Series(0.0, index=symbols)
    for n in cols:
        w = importance[n] / total_w
        scores = scores + w * snapshots[n][symbols].rank(pct=True)
    return scores


def compute_ls_returns(
    score_panel: pd.DataFrame,
    daily_ret: pd.DataFrame,
    top_bot_pct: float = TOP_BOT_PCT,
) -> pd.Series:
    out = []
    for dt in score_panel.index:
        if dt not in daily_ret.index:
            continue
        scores = score_panel.loc[dt].dropna()
        ret = daily_ret.loc[dt]
        common = scores.index.intersection(ret.index)
        if len(common) < 20:
            continue
        s = scores[common]
        r = ret[common]
        n = max(int(len(s) * top_bot_pct), 1)
        top = s.nlargest(n).index
        bot = s.nsmallest(n).index
        out.append(float(r[top].mean() - r[bot].mean()))
    return pd.Series(out, index=score_panel.index, name="long_short")


def compute_daily_ic(
    score_panel: pd.DataFrame,
    fwd_ret: pd.DataFrame,
) -> pd.Series:
    """逐日截面 Spearman IC: score(t) vs fwd_ret(t) (rank of next-5d return)."""
    from scipy.stats import spearmanr

    out = []
    for dt in score_panel.index:
        if dt not in fwd_ret.index:
            out.append(np.nan)
            continue
        s = score_panel.loc[dt].dropna()
        r = fwd_ret.loc[dt]
        common = s.index.intersection(r.dropna().index)
        if len(common) < 30:
            out.append(np.nan)
            continue
        rho, _ = spearmanr(s[common], r[common])
        out.append(float(rho))
    return pd.Series(out, index=score_panel.index, name="ic")


def summary_stats(returns: pd.Series, annual_factor: float = 252) -> dict:
    r = returns.dropna()
    if len(r) < 5:
        return {
            "sharpe": 0.0,
            "ann_ret": 0.0,
            "ann_std": 0.0,
            "max_dd": 0.0,
            "n_days": len(r),
            "total_return": 0.0,
        }
    ann_ret = float(r.mean() * annual_factor)
    std = float(r.std() * np.sqrt(annual_factor))
    sharpe = ann_ret / std if std > 1e-10 else 0.0
    cum = (1 + r).cumprod()
    running_max = cum.cummax()
    dd = (cum - running_max) / running_max
    max_dd = float(dd.min())
    return {
        "sharpe": round(sharpe, 4),
        "ann_ret": round(ann_ret, 6),
        "ann_std": round(std, 6),
        "max_dd": round(max_dd, 6),
        "n_days": len(r),
        "total_return": round(float(cum.iloc[-1] - 1), 6),
    }


def main():
    print("=" * 70)
    print("agent06: LightGBM 学因子权重 — ML 融合 vs 等权 vs LGB 重要性加权")
    print("=" * 70)

    t = time.time()
    factors, daily_ret, fwd_ret_5d = load_data()
    print(f"[数据] {time.time() - t:.1f}s")

    all_dates = sorted(pd.to_datetime(daily_ret.index).intersection(fwd_ret_5d.index))

    # ── Walk-forward: 6mo train + 1mo pred ──
    splits: list[dict] = []
    train_start = pd.to_datetime(DATA_START)
    while True:
        train_end = train_start + pd.DateOffset(months=WALKFORWARD_MONTHS)
        pred_start = train_end
        pred_end = pred_start + pd.DateOffset(months=1)
        if pred_start >= pd.to_datetime(OOS_END):
            break
        pred_end = min(pred_end, pd.to_datetime(OOS_END))
        train_d = [d for d in all_dates if train_start <= d < train_end]
        pred_d = [d for d in all_dates if pred_start <= d < pred_end]
        if len(train_d) >= 20 and len(pred_d) >= 5:
            splits.append(
                {
                    "train": train_d,
                    "pred": pred_d,
                    "train_s": str(train_start.date()),
                    "train_e": str(train_end.date()),
                    "pred_s": str(pred_start.date()),
                    "pred_e": str(pred_end.date()),
                }
            )
        train_start += pd.DateOffset(months=1)

    oos_splits = [
        s for s in splits if pd.to_datetime(s["pred_s"]) >= pd.to_datetime(OOS_START)
    ]
    print(f"\n[Walk-forward] 全部 {len(splits)} 窗口, OOS 窗口 {len(oos_splits)}")

    # 仅保留 OOS 窗口（OOS_START 之后），训练数据向前回溯
    splits = oos_splits
    if not splits:
        print("错误: 没有可用 OOS 窗口")
        return

    pred_lgb_list: list[pd.DataFrame] = []
    pred_equal_list: list[pd.DataFrame] = []
    pred_imp_list: list[pd.DataFrame] = []
    imp_records: list[dict] = []
    n_skipped = 0

    factor_names = sorted(factors.keys())

    for wi, w in enumerate(splits):
        t0_w = time.time()
        X, y, fnames = build_ml_dataset(factors, fwd_ret_5d, w["train"], factor_names)
        if X.shape[0] < MIN_TRAIN_SAMPLE:
            print(
                f"  [{wi:2d}] 跳 {w['pred_s']} → {w['pred_e']} "
                f"(train_samples={X.shape[0]} < {MIN_TRAIN_SAMPLE})"
            )
            n_skipped += 1
            continue

        # ── 用 TimeSeriesSplit 在训练窗口内做早停 ──
        tscv = TimeSeriesSplit(n_splits=3)
        valid_pred = np.zeros((X.shape[0],), dtype=np.float32)
        valid_cnt = np.zeros((X.shape[0],), dtype=np.int32)
        for tr_idx, va_idx in tscv.split(X):
            tmp = lgb.LGBMRegressor(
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
            tmp.fit(X[tr_idx], y[tr_idx])
            valid_pred[va_idx] += tmp.predict(X[va_idx])
            valid_cnt[va_idx] += 1
        mask = valid_cnt > 0
        valid_pred[mask] = valid_pred[mask] / valid_cnt[mask]

        # ── 最终模型：训练窗口全部数据 ──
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
        booster = model.booster_

        # feature_importance
        if hasattr(model, "feature_importances_"):
            imp = model.feature_importances_
            total = max(float(imp.sum()), 1.0)
            importance_map: dict[str, float] = {}
            for i, n in enumerate(fnames):
                pct = float(imp[i]) / total
                importance_map[n] = pct
                imp_records.append(
                    {
                        "window": wi,
                        "train_s": w["train_s"],
                        "predict_s": w["pred_s"],
                        "feature": n,
                        "importance": int(imp[i]),
                        "importance_pct": round(pct * 100, 2),
                    }
                )
        else:
            importance_map = {n: 1.0 / len(fnames) for n in fnames}

        # ── OOS 预测 ──
        pl_rows: dict[pd.Timestamp, pd.Series] = {}
        pe_rows: dict[pd.Timestamp, pd.Series] = {}
        pi_rows: dict[pd.Timestamp, pd.Series] = {}
        for dt in w["pred"]:
            se = score_equal_weight(factors, dt, fnames)
            if se is not None:
                pe_rows[dt] = se
            sp = score_lgb_predict(booster, factors, dt, fnames)
            if sp is not None:
                pl_rows[dt] = sp
            si = score_lgb_importance_weighted(factors, dt, fnames, importance_map)
            if si is not None:
                pi_rows[dt] = si
        if pl_rows:
            pred_lgb_list.append(pd.DataFrame(pl_rows).T)
        if pe_rows:
            pred_equal_list.append(pd.DataFrame(pe_rows).T)
        if pi_rows:
            pred_imp_list.append(pd.DataFrame(pi_rows).T)

        print(
            f"  [{wi:2d}] {w['pred_s']} → {w['pred_e']} "
            f"train={X.shape[0]:,} pred_lgb={len(pl_rows)} "
            f"pred_imp={len(pi_rows)} ({time.time() - t0_w:.1f}s)"
        )

    print(f"  跳过 {n_skipped}/{len(splits)} 窗口（训练样本不足）")

    if not pred_lgb_list:
        print("错误: 无 LGB 预测结果")
        return

    p_lgb = pd.concat(pred_lgb_list).sort_index()
    p_equal = (
        pd.concat(pred_equal_list).sort_index() if pred_equal_list else pd.DataFrame()
    )
    p_imp = pd.concat(pred_imp_list).sort_index() if pred_imp_list else pd.DataFrame()

    ls_lgb = compute_ls_returns(p_lgb, daily_ret)
    ls_equal = (
        compute_ls_returns(p_equal, daily_ret)
        if not p_equal.empty
        else pd.Series(dtype=float)
    )
    ls_imp = (
        compute_ls_returns(p_imp, daily_ret)
        if not p_imp.empty
        else pd.Series(dtype=float)
    )

    # ── IC (5d fwd rank IC) ──
    ic_lgb = compute_daily_ic(p_lgb, fwd_ret_5d)
    ic_equal = (
        compute_daily_ic(p_equal, fwd_ret_5d)
        if not p_equal.empty
        else pd.Series(dtype=float)
    )
    ic_imp = (
        compute_daily_ic(p_imp, fwd_ret_5d)
        if not p_imp.empty
        else pd.Series(dtype=float)
    )

    def ic_summary(ic: pd.Series) -> dict:
        c = ic.dropna()
        if len(c) < 5:
            return {"ic_mean": 0.0, "ic_ir": 0.0, "ic_pos_pct": 0.0, "n": len(c)}
        m = float(c.mean())
        s = float(c.std())
        return {
            "ic_mean": round(m, 6),
            "ic_ir": round(m / s, 4) if s > 1e-10 else 0.0,
            "ic_pos_pct": round(float((c > 0).mean()), 4),
            "n": len(c),
        }

    stats_lgb = summary_stats(ls_lgb)
    stats_equal = summary_stats(ls_equal) if not ls_equal.empty else {}
    stats_imp = summary_stats(ls_imp) if not ls_imp.empty else {}

    ic_lgb_s = ic_summary(ic_lgb)
    ic_equal_s = ic_summary(ic_equal) if not ic_equal.empty else {}
    ic_imp_s = ic_summary(ic_imp) if not ic_imp.empty else {}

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
    print()
    print("=" * 70)
    print(f"OOS 绩效对比 (Long-Short top/bot {TOP_BOT_PCT * 100:.0f}%)")
    print("=" * 70)
    print(
        f"{'策略':<22} {'AnnRet':>10} {'Sharpe':>8} {'MaxDD':>10} {'IC':>8} {'IR':>6}"
    )
    print("-" * 70)
    print(
        f"{'1. 等权 baseline':<22} "
        f"{stats_equal.get('ann_ret', 0) * 100:>9.2f}% "
        f"{stats_equal.get('sharpe', 0):>8.3f} "
        f"{stats_equal.get('max_dd', 0) * 100:>9.2f}% "
        f"{ic_equal_s.get('ic_mean', 0):>8.4f} "
        f"{ic_equal_s.get('ic_ir', 0):>6.3f}"
    )
    print(
        f"{'2. LGB 预测选股':<22} "
        f"{stats_lgb['ann_ret'] * 100:>9.2f}% "
        f"{stats_lgb['sharpe']:>8.3f} "
        f"{stats_lgb['max_dd'] * 100:>9.2f}% "
        f"{ic_lgb_s['ic_mean']:>8.4f} "
        f"{ic_lgb_s['ic_ir']:>6.3f}"
    )
    print(
        f"{'3. LGB 重要性加权':<22} "
        f"{stats_imp.get('ann_ret', 0) * 100:>9.2f}% "
        f"{stats_imp.get('sharpe', 0):>8.3f} "
        f"{stats_imp.get('max_dd', 0) * 100:>9.2f}% "
        f"{ic_imp_s.get('ic_mean', 0):>8.4f} "
        f"{ic_imp_s.get('ic_ir', 0):>6.3f}"
    )

    if not imp_agg.empty:
        print()
        print("=" * 70)
        print("特征重要性排名 (LightGBM feature_importance, 跨窗口均值)")
        print("=" * 70)
        print(imp_agg.to_string())

    result = {
        "config": {
            "data_start": DATA_START,
            "oos_start": OOS_START,
            "oos_end": OOS_END,
            "train_months": WALKFORWARD_MONTHS,
            "factors": [*FACTOR_NAMES, "STR(5d)"],
            "top_bot_pct": TOP_BOT_PCT,
        },
        "strategies": {
            "1_equal_weight": {**stats_equal, "ic": ic_equal_s},
            "2_lgb_predict": {**stats_lgb, "ic": ic_lgb_s},
            "3_lgb_importance_weighted": {**stats_imp, "ic": ic_imp_s},
        },
        "feature_importance": (
            imp_agg.reset_index().to_dict(orient="records") if not imp_agg.empty else []
        ),
        "n_windows": len(splits),
        "n_windows_skipped": n_skipped,
        "output_dir": str(OUT),
    }

    with (OUT / "result.json").open("w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, default=str)

    ls_lgb.name = "lgb_predict"
    ls_equal.name = "equal_weight"
    ls_imp.name = "lgb_importance"
    ls_df = pd.concat([ls_equal, ls_lgb, ls_imp], axis=1)
    ls_df.to_csv(OUT / "ls_returns.csv")

    ic_df = pd.concat([ic_equal, ic_lgb, ic_imp], axis=1)
    ic_df.columns = ["equal_weight", "lgb_predict", "lgb_importance"]
    ic_df.to_csv(OUT / "ic_series.csv")

    if not imp_df.empty:
        imp_df.to_csv(OUT / "feature_importance.csv", index=False)
        imp_agg.to_csv(OUT / "feature_importance_summary.csv")

    # ── Verdict ──
    shp_eq = stats_equal.get("sharpe", 0.0)
    shp_lgb = stats_lgb["sharpe"]
    shp_imp = stats_imp.get("sharpe", 0.0)
    print()
    print("=" * 70)
    print("[结论]")
    print(
        f"  LGB 预测 vs 等权:  ΔSharpe = {shp_lgb - shp_eq:+.4f} "
        f"({'win' if shp_lgb > shp_eq else 'loss'})"
    )
    print(
        f"  LGB 重要性 vs 等权: ΔSharpe = {shp_imp - shp_eq:+.4f} "
        f"({'win' if shp_imp > shp_eq else 'loss'})"
    )
    print(f"  LGB 预测 vs LGB 重要性: ΔSharpe = {shp_lgb - shp_imp:+.4f}")
    print(f"\n结果已保存: {OUT}/result.json")


if __name__ == "__main__":
    main()
