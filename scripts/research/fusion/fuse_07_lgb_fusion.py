"""fusion_07 — LightGBM 非线性融合。

让 LightGBM 学习因子权重，滚动训练 + 预测。

方法：
  A) 等权 baseline
  B) LightGBM feature_importance 加权
  C) LightGBM 预测 score 选 top 30

训练 60 天，预测 21 天，每 21 天滑动。

命令: uv run python3 scripts/research/fusion/fuse_07_lgb_fusion.py
"""

from __future__ import annotations  # noqa: I001

import json
import logging
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from analysis_v2.core.cli_output import header, print_table
from analysis_v2.core.config import CACHE_DIR
from analysis_v2.core.factor_cache import FactorCache

warnings.filterwarnings("ignore", category=UserWarning)
logger = logging.getLogger(__name__)

# ── 参数 ──

FACTOR_NAMES = [
    "corr_c10_amt20",
    "corr_c10_only",
    "bias_20",
    "rsi_14",
    "money_flow_20",  # 可能不可用 → 尝试 flow_net_mom_20
    "amt_1m_3m",
    "mom_1y",
    "ma_20",
]

START = "2024-01-01"
END = "2026-06-01"
TRAIN_DAYS = 60  # 每轮训练窗口
PRED_DAYS = 21  # 预测窗口（步长）
TOP_PCT = 0.3  # 做多 top 30%，做空 bottom 30%
MIN_STOCKS = 30  # 截面最小股票数

LGB_PARAMS = {
    "verbosity": -1,
    "n_estimators": 300,
    "learning_rate": 0.05,
    "max_depth": 4,
    "num_leaves": 16,
    "min_child_samples": 20,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.01,
    "reg_lambda": 0.01,
    "random_state": 42,
}


# ── 辅助函数 ──


def cross_sectional_rank(df: pd.DataFrame) -> pd.DataFrame:
    """截面 rank 标准化：每日期每个股票排名，映射到 [-1, 1]"""
    ranks = df.rank(axis=1, method="average", pct=True)
    return ranks * 2 - 1  # → [-1, 1]


def compute_str_salience(
    close: pd.DataFrame, window: int = 5, delta: float = 1.0
) -> pd.DataFrame:
    """从 close 计算 STR 因子。"""
    ret = close.pct_change().dropna(how="all")
    dates = ret.index
    symbols = ret.columns
    result = pd.DataFrame(index=dates, columns=symbols, dtype=float)
    for i in range(window, len(dates)):
        chunk = ret.iloc[i - window : i]
        abs_delta = chunk.abs() ** delta
        numer = (abs_delta * chunk.apply(np.sign)).sum(skipna=True)
        denom = abs_delta.sum(skipna=True)
        result.iloc[i] = numer / denom.replace(0, np.nan)
    return result


def compute_portfolio_return_ls(
    score: pd.Series,
    forward_ret: pd.Series,
    top_pct: float = 0.3,
) -> float:
    """给定截面 score 和 forward_return，取 top/bottom pct 做多空。"""
    common = score.dropna().index.intersection(forward_ret.dropna().index)
    if len(common) < MIN_STOCKS * 2:
        return np.nan
    s = score[common]
    r = forward_ret[common]
    sorted_idx = s.sort_values().index
    n = max(1, int(len(sorted_idx) * top_pct))
    long_ret = float(r[sorted_idx[-n:]].mean())
    short_ret = float(r[sorted_idx[:n]].mean())
    return long_ret - short_ret


def compute_metrics(ret: pd.Series) -> dict:
    ret = ret.dropna()
    if len(ret) < 5:
        return {"ann_ret": 0, "sharpe": 0, "max_dd": 0, "calmar": 0, "monthly_win": 0}
    ann_ret = float(ret.mean() * 252)
    sharpe = float(ret.mean() / ret.std() * np.sqrt(252)) if ret.std() > 0 else 0.0
    cum = (1 + ret).cumprod()
    roll_max = cum.cummax()
    dd = (cum - roll_max) / roll_max
    max_dd = float(dd.min())
    calmar = ann_ret / abs(max_dd) if max_dd < 0 else np.inf
    monthly = ret.resample("ME").apply(lambda x: x.sum())
    monthly_win = float((monthly > 0).mean())
    return {
        "ann_ret": round(ann_ret, 6),
        "sharpe": round(sharpe, 4),
        "max_dd": round(max_dd, 6),
        "calmar": round(calmar, 4),
        "monthly_win": round(monthly_win, 4),
    }


# ── 主流程 ──


def run() -> dict:  # noqa: C901, PLR0912, PLR0915
    t0 = time.time()
    header("LightGBM Nonlinear Fusion (fuse_07)")

    # 1. 加载因子
    print("  Loading factors...")
    cache = FactorCache()
    factors, future_ret = cache.with_returns(FACTOR_NAMES, START, END, ffill_days=5)

    # 尝试补充
    if "money_flow_20" not in factors:
        print("  money_flow_20 not available, trying flow_net_mom_20...")
        alt = cache.get("flow_net_mom_20", START, END, ffill_days=5)
        if not alt.empty:
            factors["money_flow_20"] = alt

    # STR
    print("  Computing STR from close...")
    try:
        ohlcv = cache.load_market_panel(START, END)
        if "close" in ohlcv:
            close_p = ohlcv["close"]
            syms = future_ret.columns.intersection(close_p.columns)
            str_val = compute_str_salience(close_p[syms])
            if not str_val.empty and str_val.notna().sum().sum() > 1000:
                factors["str_salience"] = str_val
    except Exception as e:
        print(f"  STR failed: {e}")

    factor_names = list(factors.keys())
    print(f"  Factors ({len(factor_names)}): {factor_names}")

    # 2. 对齐日期
    date_sets = [set(v.index) for v in factors.values()] + [set(future_ret.index)]
    common_dates = sorted(set.intersection(*date_sets))
    print(f"  Common dates: {len(common_dates)}")

    future_ret = future_ret.loc[common_dates]
    for name in factors:
        factors[name] = factors[name].loc[common_dates]

    n = len(common_dates)

    # 3. 预计算每个因子的截面 rank 标准化（避免重复 rank）
    print("\n  Cross-sectional rank standardization...")
    factors_ranked: dict[str, pd.DataFrame] = {}
    for name, panel in factors.items():
        factors_ranked[name] = cross_sectional_rank(panel)
    # y 也做截面 rank 标准化
    y_ranked = cross_sectional_rank(future_ret)

    # 因子覆盖差异较大（部分因子仅 ~500 只），训练时允许部分缺失，用 0 填充（rank 中位）
    min_factors_per_row = max(2, len(factor_names) - 3)  # 至少 6/9 因子可选

    # 4. 等权 baseline（用原始因子做 top-bottom）
    print("  Computing equal-weight baseline...")
    ls_ew = pd.Series(0.0, index=common_dates)
    for name in factor_names:
        for dt in common_dates:
            ls_ew[dt] += compute_portfolio_return_ls(
                factors[name].loc[dt], future_ret.loc[dt], TOP_PCT
            )
    ls_ew /= len(factor_names)
    ew_metrics = compute_metrics(ls_ew)

    # 5. LightGBM 滚动训练
    print(f"\n  LightGBM rolling (train {TRAIN_DAYS}d, pred {PRED_DAYS}d)...")
    ls_lgb_w = pd.Series(np.nan, index=common_dates)  # 权重 fusion
    ls_lgb_s = pd.Series(np.nan, index=common_dates)  # score fusion
    feat_importances: list[dict[str, float]] = []
    ic_list_lgb: list[float] = []

    i = TRAIN_DAYS
    while i + PRED_DAYS <= n:
        train_dates = common_dates[:i]
        pred_dates = common_dates[i : i + PRED_DAYS]

        # 构造训练集：每行 = (date, symbol)，特征 = 该日各因子截面 rank，y = 该日未来收益截面 rank
        # 允许部分因子缺失，缺失填 0（截面 rank 中位）
        frames: list[pd.DataFrame] = []
        for t in train_dates:
            cols: dict[str, pd.Series] = {}
            for name in factor_names:
                cols[name] = factors_ranked[name].loc[t]
            df_t = pd.DataFrame(cols)
            df_t["y"] = y_ranked.loc[t]
            # 至少有 min_factors_per_row 个因子 + y 非空
            valid_mask = df_t[factor_names].notna().sum(axis=1) >= min_factors_per_row
            valid_mask &= df_t["y"].notna()
            df_t = df_t[valid_mask].fillna(0.0)
            if len(df_t) >= MIN_STOCKS:
                frames.append(df_t)

        if len(frames) < 5:
            i += PRED_DAYS
            continue
        train_df = pd.concat(frames)
        if len(train_df) < 200:
            i += PRED_DAYS
            continue

        x_train = train_df[factor_names]
        y_train = train_df["y"]

        model = lgb.LGBMRegressor(**LGB_PARAMS)
        model.fit(x_train, y_train)

        fi = model.feature_importances_.astype(float)
        fi = fi / fi.sum() if fi.sum() > 0 else fi
        feat_importances.append(dict(zip(factor_names, fi, strict=True)))

        # 预测每个 pred date
        for dt in pred_dates:
            cols: dict[str, pd.Series] = {}
            for name in factor_names:
                cols[name] = factors_ranked[name].loc[dt]
            pred_df = pd.DataFrame(cols)
            r_dt = future_ret.loc[dt]
            # 至少 min_factors_per_row 个因子
            valid_mask = (
                pred_df[factor_names].notna().sum(axis=1) >= min_factors_per_row
            )
            pred_df = pred_df[valid_mask].fillna(0.0)
            if len(pred_df) < MIN_STOCKS * 2:
                continue
            r_dt = r_dt.dropna()
            common_syms = pred_df.index.intersection(r_dt.index)
            if len(common_syms) < MIN_STOCKS * 2:
                continue
            pred_df = pred_df.loc[common_syms]
            r_dt = r_dt[common_syms]

            # --- B: 用 feature_importance 加权融合因子 ---
            w = pd.Series(model.feature_importances_, index=factor_names)
            w = (
                w / w.sum()
                if w.sum() > 0
                else pd.Series(1.0 / len(factor_names), index=factor_names)
            )
            combined = (pred_df * w).sum(axis=1)
            ls_lgb_w[dt] = compute_portfolio_return_ls(combined, r_dt, TOP_PCT)

            # --- C: LightGBM 直接预测 score ---
            score_s = pd.Series(model.predict(pred_df), index=pred_df.index)
            ls_lgb_s[dt] = compute_portfolio_return_ls(score_s, r_dt, TOP_PCT)

            # IC (Spearman rank correlation between combined score and fwd return across stocks)
            if len(common_syms) >= MIN_STOCKS:
                rho, _ = spearmanr(combined.values, r_dt.values)
                if rho is not None and not np.isnan(rho):
                    ic_list_lgb.append(float(rho))

        i += PRED_DAYS

    lgb_w_metrics = compute_metrics(ls_lgb_w)
    lgb_s_metrics = compute_metrics(ls_lgb_s)

    # Aggregated feat importance
    avg_imp = pd.DataFrame(feat_importances).mean().sort_values(ascending=False)

    # 5. IC
    ic_mean = float(np.mean(ic_list_lgb)) if ic_list_lgb else 0
    ic_std = float(np.std(ic_list_lgb)) if ic_list_lgb else 0
    ic_ir = ic_mean / ic_std if ic_std > 0 else 0

    # 6. 打印
    cmp = pd.DataFrame(
        {
            "等权(Baseline)": [
                f"{ew_metrics['ann_ret'] * 100:.2f}%",
                f"{ew_metrics['sharpe']:.2f}",
                f"{ew_metrics['max_dd'] * 100:.2f}%",
                f"{ew_metrics['calmar']:.2f}",
                f"{ew_metrics['monthly_win'] * 100:.1f}%",
            ],
            "LGB权重加权": [
                f"{lgb_w_metrics['ann_ret'] * 100:.2f}%",
                f"{lgb_w_metrics['sharpe']:.2f}",
                f"{lgb_w_metrics['max_dd'] * 100:.2f}%",
                f"{lgb_w_metrics['calmar']:.2f}",
                f"{lgb_w_metrics['monthly_win'] * 100:.1f}%",
            ],
            "LGB Score多空(top/bottom 30%)": [
                f"{lgb_s_metrics['ann_ret'] * 100:.2f}%",
                f"{lgb_s_metrics['sharpe']:.2f}",
                f"{lgb_s_metrics['max_dd'] * 100:.2f}%",
                f"{lgb_s_metrics['calmar']:.2f}",
                f"{lgb_s_metrics['monthly_win'] * 100:.1f}%",
            ],
        },
        index=["年化收益", "Sharpe", "最大回撤", "Calmar", "月胜率"],
    )
    print_table(cmp, title="LightGBM 融合 vs 等权 Baseline")

    print(f"\n  预测期 IC: mean={ic_mean:.4f}  std={ic_std:.4f}  IR={ic_ir:.4f}")

    print("\n  因子重要性排名 (归一化):")
    for name, val in avg_imp.items():
        print(f"    {name}: {val:.3f}")

    # 7. 保存
    run_id = f"fuse_07_lgb_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir = Path(CACHE_DIR) / "temp" / "research" / "fusion" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "lgb_weight": lgb_w_metrics,
        "lgb_score": lgb_s_metrics,
        "baseline": ew_metrics,
        "ic": {
            "mean": round(ic_mean, 4),
            "std": round(ic_std, 4),
            "ir": round(ic_ir, 4),
        },
        "feature_importance": {k: round(v, 4) for k, v in avg_imp.items()},
        "params": {
            "factors": factor_names,
            "start": START,
            "end": END,
            "train_days": TRAIN_DAYS,
            "pred_days": PRED_DAYS,
            "top_pct": TOP_PCT,
            "lgb_params": LGB_PARAMS,
        },
    }
    (out_dir / "result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False)
    )

    # 保存日收益序列
    perf = pd.DataFrame({"ew": ls_ew, "lgb_weight": ls_lgb_w, "lgb_score": ls_lgb_s})
    perf.to_parquet(out_dir / "returns.parquet")

    print(f"\n  结果已保存: {out_dir}/")

    header("Done")
    print(f"  耗时: {time.time() - t0:.1f}s")
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    run()
