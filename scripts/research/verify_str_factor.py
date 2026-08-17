#!/usr/bin/env python3
"""
验证 STR (Salience Theory Ratio) 凸显性因子。

STR = sum(|r_i|^δ * sign(r_i)) / sum(|r_i|^δ)
- 行为金融学：凸显性 → 过度反应 → 预期反转
- 高 STR → 过去收益显著为正 → 预期未来反转（负 IC）

用法:
    uv run python3 scripts/research/verify_str_factor.py
"""

from __future__ import annotations

import logging
import sys
from itertools import product

import numpy as np
import pandas as pd
from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.core.factor_cache import FactorCache

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s"
)
logger = logging.getLogger("verify_str")


def compute_returns(close: pd.DataFrame) -> pd.DataFrame:
    """计算日收益率面板（date × symbol）"""
    return close.pct_change().iloc[1:]


def compute_str(returns: pd.DataFrame, window: int, delta: float) -> pd.DataFrame:
    """计算 STR 因子。

    STR = sum(|r_i|^δ * sign(r_i)) / sum(|r_i|^δ)
    """
    abs_ret = returns.abs()
    weighted = (abs_ret**delta) * returns.apply(np.sign)
    str_num = weighted.rolling(window, min_periods=max(5, window // 2)).sum()
    str_den = abs_ret.rolling(window, min_periods=max(5, window // 2)).sum()
    return str_num / str_den.replace(0, np.nan)


def str_rank(str_factor: pd.DataFrame) -> pd.DataFrame:
    """横截面 rank 化的 STR"""
    return str_factor.rank(axis=1, pct=True)


def main():
    logger.info("=" * 70)
    logger.info("STR (Salience Theory Ratio) 因子验证")
    logger.info("=" * 70)

    # ── 参数 ─────────────────────────────────────────────────
    start = "2024-06-01"
    end = "2026-06-01"
    windows = [5, 10, 20, 40]
    deltas = [1, 2, 3]

    # ── 1. 加载 close 数据 ──────────────────────────────────
    cache = FactorCache()
    logger.info("加载行情数据 %s → %s ...", start, end)
    ohlcv = cache.load_market_panel(start, end, columns=["close"])
    close = ohlcv.get("close")
    if close is None or close.empty:
        logger.error("close 数据为空，退出")
        sys.exit(1)
    logger.info("close 面板: %d 天 × %d 股票", close.shape[0], close.shape[1])

    returns = compute_returns(close)
    logger.info("returns 面板: %d 天 × %d 股票", returns.shape[0], returns.shape[1])

    # ── 2. 计算所有版本 STR 因子 ─────────────────────────
    logger.info("\n计算 STR 因子...")
    str_factors: dict[str, pd.DataFrame] = {}
    for w, d in product(windows, deltas):
        name = f"STR_w{w}_d{d}"
        str_raw = compute_str(returns, w, d)
        str_factors[name] = str_raw.iloc[w:]
        str_factors[f"{name}_rank"] = str_rank(str_raw).iloc[w:]

    logger.info("共 %d 个因子版本", len(str_factors))

    # ── 3. 使用 FactorEval 评估 IC ─────────────────────────
    evaluator = FactorEval()
    returns_aligned = returns.loc[
        returns.index >= min(f.index[0] for f in str_factors.values())
    ]

    ic_results = []
    for name, panel in str_factors.items():
        common_dates = panel.index.intersection(returns_aligned.index)
        common_symbols = panel.columns.intersection(returns_aligned.columns)
        if len(common_dates) < 20:
            continue
        fp = panel.loc[common_dates, common_symbols]
        rp = returns_aligned.loc[common_dates, common_symbols]
        ic_series = evaluator.ic(fp, rp)
        summary = evaluator.ic_summary(ic_series)
        summary["version"] = name
        # 提取参数
        parts = name.replace("_rank", "").split("_")
        summary["window"] = int(parts[1][1:])
        summary["delta"] = int(parts[2][1:])
        summary["is_rank"] = "_rank" in name
        ic_results.append(summary)

    ic_df = pd.DataFrame(ic_results)
    ic_df = ic_df.sort_values("mean_ic", ascending=False)

    print("\n" + "=" * 70)
    print("STR 因子 IC 评估结果（按 mean_IC 降序）")
    print("=" * 70)
    key_cols = ["version", "mean_ic", "std_ic", "ir", "p_value", "pos_pct", "n_days"]
    print(ic_df[key_cols].to_string(index=False))

    # ── 4. 最佳版本的 long-short 与分组收益 ──────────────
    best_row = ic_df.dropna(subset=["mean_ic"]).iloc[0]
    best_name = best_row["version"]
    logger.info("\n最佳因子: %s (mean_IC=%.4f)", best_name, best_row["mean_ic"])

    best_panel = str_factors[best_name]
    common_dates = best_panel.index.intersection(returns_aligned.index)
    common_symbols = best_panel.columns.intersection(returns_aligned.columns)
    bp = best_panel.loc[common_dates, common_symbols]
    rp = returns_aligned.loc[common_dates, common_symbols]

    ls_returns = evaluator.long_short(bp, rp, n_groups=10)
    print(
        f"\nLong-Short 收益: mean={ls_returns.mean() * 100:.4f}%, "
        f"std={ls_returns.std() * 100:.4f}%, "
        f"sharpe={ls_returns.mean() / ls_returns.std() * np.sqrt(252) if ls_returns.std() > 0 else 0:.4f}"
    )

    sig_res = evaluator.significance(ls_returns)
    print(
        f"Long-Short 显著性: t={sig_res['t'].values[0]:.4f}, p={sig_res['p'].values[0]:.6f}"
    )

    grp = evaluator.group_returns(bp, rp, n_groups=5)
    if not grp.empty:
        print(f"\n五分位分组收益（单调性: {grp['monotonicity'].iloc[0]}）：")
        print(grp[["group", "mean", "sharpe", "cum_return"]].to_string(index=False))

    # ── 5. 与现有因子的相关性 ────────────────────────────
    logger.info("\n加载现有因子用于相关性对比...")
    existing_factor_names = [
        "pe_ratio",
        "pb_ratio",
        "roc_20",
        "volatility_20",
        "rsi_14",
        "bias_20",
        "money_flow_20",
    ]
    existing = {}
    for fname in existing_factor_names:
        try:
            panel = cache.get(fname, start, end, ffill_days=3)
            if panel is not None and not panel.empty:
                existing[fname] = panel
        except Exception as exc:
            logger.debug("Skipping factor %s: %s", fname, exc)

    if existing:
        all_factors = {"best_str": best_panel, **existing}
        # Align all to same dates and symbols
        common_dates = set.intersection(*(set(df.index) for df in all_factors.values()))
        common_symbols = set.intersection(
            *(set(df.columns) for df in all_factors.values())
        )
        common_dates = sorted(common_dates)
        common_symbols = sorted(common_symbols)
        if len(common_dates) > 0 and len(common_symbols) > 0:
            aligned = {
                k: v.loc[common_dates, common_symbols].stack().dropna()
                for k, v in all_factors.items()
            }
            corr_df = pd.DataFrame(aligned)
            corr_mat = corr_df.corr(method="spearman")
            print(
                f"\nSTR vs 现有因子 Spearman 相关性（{len(common_dates)} 天, {len(common_symbols)} 股票）:"
            )
            print(corr_mat.round(4).to_string())

    # ── 6. 完整参数扫描结果表 ─────────────────────────────
    print("\n" + "=" * 70)
    print("完整参数扫描")
    print("=" * 70)
    raw_ic = ic_df[~ic_df["is_rank"]]
    rank_ic = ic_df[ic_df["is_rank"]]
    for label, subset in [("raw STR", raw_ic), ("rank STR", rank_ic)]:
        pivot = subset.pivot_table(
            index="window",
            columns="delta",
            values="mean_ic",
            aggfunc="first",
        )
        print(f"\n mean_IC ({label}):")
        print(pivot.round(6).to_string())

    print("\n" + "=" * 70)
    logger.info("验证完成")


if __name__ == "__main__":
    main()
