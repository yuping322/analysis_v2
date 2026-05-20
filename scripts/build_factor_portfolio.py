#!/usr/bin/env python3
"""
因子选股组合构建 — 完整方案

流程:
1. 读取因子评估结果，筛选高有效性因子
2. 读取原始CSV因子数据，构建复合因子
3. 按复合因子值分组，构建多空组合
4. 回测验证各组表现
5. 输出最新一期Top20股票组合
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from analysis_v2.core.config import (  # noqa: E402
    EVALUATION_DIR,
    MARKET_DATA_DIR,
    ML_DATA_DIR,
    OUTPUT_DIR as CONFIG_OUTPUT_DIR,
)
from analysis_v2.core.symbols import normalize_stock_symbol  # noqa: E402
from analysis_v2.data._error import API_EXCEPTIONS, _MUST_RERAISE

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ── 常量 ──────────────────────────────────────────────────


def _default_eval_csv() -> Path:
    found = sorted(
        EVALUATION_DIR.rglob("factor_evaluation_results.csv"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return found[0] if found else EVALUATION_DIR / "factor_evaluation_results.csv"


FACTOR_DIR = ML_DATA_DIR / "factors_all"
EVAL_CSV = _default_eval_csv()
MARKET_DIR = MARKET_DATA_DIR / "daily" / "stock_daily"
OUTPUT_DIR = CONFIG_OUTPUT_DIR

# CSV 中非因子列
META_COLS = {"instrument", "trade_date", "close", "open", "high", "low", "volume", "amount",
             "is_suspended", "is_st", "risk_flag", "is_limit", "future_return_1d", "price_no_fq"}


# ── 1. 因子筛选 ───────────────────────────────────────────

def select_factors(eval_csv: Path,
                   min_abs_ic_ir: float = 0.25,
                   min_abs_ic_mean: float = 0.015,
                   coverage_min: float = 0.90,
                   min_monotonicity: float = 0.40,
                   top_n: int = 30) -> pd.DataFrame:
    """从评估结果中筛选有效因子。"""
    df = pd.read_csv(eval_csv)
    logger.info("评估结果: %d 个因子", len(df))

    # 筛选条件
    mask = (
        (df["ic_ir"].abs() >= min_abs_ic_ir) &
        (df["ic_mean"].abs() >= min_abs_ic_mean) &
        (df["coverage"] >= coverage_min) &
        (df["monotonicity"].abs() >= min_monotonicity)
    )
    selected = df[mask].copy()

    if selected.empty:
        logger.warning("没有因子满足筛选条件，放宽条件重试...")
        mask = (
            (df["ic_ir"].abs() >= 0.15) &
            (df["ic_mean"].abs() >= 0.01) &
            (df["coverage"] >= 0.85)
        )
        selected = df[mask].copy()

    # 综合有效性得分
    selected["effectiveness_score"] = (
        selected["ic_ir"].abs() * 0.35 +
        selected["ic_mean"].abs() * 0.30 +
        selected["monotonicity"].abs() * 0.20 +
        selected["coverage"] * 0.10 +
        (1 - selected["turnover"].fillna(1).clip(0, 1)) * 0.05
    )

    selected = selected.sort_values("effectiveness_score", ascending=False).head(top_n)
    logger.info("筛选出 %d 个有效因子", len(selected))
    return selected


# ── 2. 加载原始因子数据 ──────────────────────────────────

def load_factor_cube(factor_names: list[str],
                     factor_dir: Path = FACTOR_DIR) -> dict[str, pd.DataFrame]:
    """
    加载指定因子的面板数据。
    返回: {factor_name: DataFrame(date × symbol)}
    """
    import glob
    csv_files = sorted(glob.glob(str(factor_dir / "factors_*.csv")))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {factor_dir}")

    usecols = ["instrument", "trade_date"] + factor_names
    raw: dict[str, dict[str, pd.Series]] = {f: {} for f in factor_names}

    for fp in csv_files:
        try:
            df = pd.read_csv(fp, usecols=lambda c: c in set(usecols))
            df = df.rename(columns={"instrument": "symbol", "trade_date": "date"})
            df["symbol"] = df["symbol"].astype(str).map(normalize_stock_symbol)
            df = df.drop_duplicates(subset=["symbol"], keep="first")
            idx = df.set_index("symbol")
            date_str = str(idx["date"].iloc[0])[:10]

            for f in factor_names:
                if f in idx.columns:
                    raw[f][date_str] = idx[f].dropna()
        except API_EXCEPTIONS as e:
            logger.debug("Failed to read %s: %s", fp, e)
            continue

    panels: dict[str, pd.DataFrame] = {}
    for f in factor_names:
        data = raw[f]
        if not data:
            continue
        panel = pd.DataFrame(data).T
        panel = panel.dropna(how="all", axis=1)
        panel.index = pd.to_datetime(panel.index)
        panel.index.name = "date"
        panel = panel.sort_index().sort_index(axis=1)
        panels[f] = panel

    logger.info("Loaded %d factor panels", len(panels))
    return panels


def load_close_panel(market_dir: Path = MARKET_DIR) -> pd.DataFrame:
    """加载收盘价面板 (date × symbol)。"""
    import glob
    pattern = str(market_dir / "date=*" / "data*.parquet")
    files = sorted(glob.glob(pattern))

    close_series: dict[str, pd.Series] = {}
    for fp in files:
        try:
            date_str = fp.split("date=")[1].split("/")[0]
            df = pd.read_parquet(fp)
            if "close" not in df.columns or df.empty:
                continue
            df["symbol"] = df["symbol"].astype(str).map(normalize_stock_symbol)
            close_series[date_str] = df.drop_duplicates(subset="symbol").set_index("symbol")["close"]
        except API_EXCEPTIONS:
            continue

    panel = pd.DataFrame(close_series).T
    panel.index = pd.to_datetime(panel.index)
    panel.index.name = "date"
    panel.columns = panel.columns.astype(str)
    panel = panel.sort_index().sort_index(axis=1)
    logger.info("Close panel: %s", panel.shape)
    return panel


# ── 3. 构建复合因子 ──────────────────────────────────────

def build_composite_factor(factor_panels: dict[str, pd.DataFrame],
                           selected_factors: pd.DataFrame,
                           close_panel: pd.DataFrame,
                           method: str = "zscore_equal") -> pd.DataFrame:
    """
    构建复合因子。

    method:
      - zscore_equal: 等权z-score组合（默认）
      - ic_weighted: 按|IC_IR|加权
    """
    composite = None
    total_weight = 0.0

    for _, row in selected_factors.iterrows():
        fname = row["factor"]
        ic_mean = row["ic_mean"]
        ic_ir = row["ic_ir"]

        fp = factor_panels.get(fname)
        if fp is None or fp.empty:
            continue

        # 对齐到 close_panel 的日期和股票
        common_dates = fp.index.intersection(close_panel.index)
        common_stocks = fp.columns.intersection(close_panel.columns)
        if len(common_dates) < 10 or len(common_stocks) < 100:
            continue

        fp_aligned = fp.loc[common_dates, common_stocks]

        # 截面 z-score 标准化
        zscore = fp_aligned.apply(
            lambda x: (x - x.mean()) / x.std() if x.std() > 0 else pd.Series(0, index=x.index),
            axis=1,
            result_type="expand",
        )
        zscore = zscore.reindex_like(fp_aligned).fillna(0)

        # 方向调整：如果IC为负，取反使其正向预测收益
        if ic_mean < 0:
            zscore = -zscore

        # 权重
        if method == "ic_weighted":
            weight = abs(ic_ir)
        else:
            weight = 1.0

        if composite is None:
            composite = zscore * weight
        else:
            composite = composite.add(zscore * weight, fill_value=0)
        total_weight += weight

    if composite is None:
        raise RuntimeError("No valid factor panels to build composite")

    # 归一化
    composite = composite / total_weight

    # 最终 z-score
    composite = composite.apply(
        lambda x: (x - x.mean()) / x.std() if x.std() > 0 else pd.Series(0, index=x.index),
        axis=1,
        result_type="expand",
    )
    composite = composite.reindex_like(composite).fillna(0)

    logger.info("Composite factor built: %s", composite.shape)
    return composite


# ── 4. 分组选股 + 回测 ──────────────────────────────────

def backtest_portfolios(composite: pd.DataFrame,
                        close_panel: pd.DataFrame,
                        n_groups: int = 5) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    按复合因子值分组，回测各组表现。

    Returns:
        group_returns: 每组每期收益 (date × group)
        group_stats:   各组统计指标
        latest_groups: 最新一期各组股票
    """
    common_dates = composite.index.intersection(close_panel.index)
    common_stocks = composite.columns.intersection(close_panel.columns)
    cf = composite.loc[common_dates, common_stocks].copy()
    cp = close_panel.loc[common_dates, common_stocks].copy()

    group_names = [f"G{i+1}" for i in range(n_groups)]
    returns_records: list[dict] = []
    latest_groups: dict[str, pd.Series] = {}

    for i in range(len(common_dates) - 1):
        date_t = common_dates[i]
        date_t1 = common_dates[i + 1]

        factor_t = cf.loc[date_t].dropna()
        if len(factor_t) < n_groups * 20:
            continue

        sorted_stocks = factor_t.sort_values(ascending=False)
        group_size = max(len(sorted_stocks) // n_groups, 1)

        for g in range(n_groups):
            start = g * group_size
            end = (g + 1) * group_size if g < n_groups - 1 else len(sorted_stocks)
            group_stocks = sorted_stocks.iloc[start:end]

            # 记录最新一期分组
            if i == len(common_dates) - 2:
                latest_groups[group_names[g]] = group_stocks

            # 计算下期等权收益
            close_t = cp.loc[date_t, group_stocks.index]
            close_t1 = cp.loc[date_t1, group_stocks.index]
            valid = close_t.notna() & close_t1.notna()
            if valid.sum() == 0:
                continue
            ret = (close_t1[valid] / close_t[valid] - 1).mean()

            returns_records.append({
                "date": date_t1,
                "group": group_names[g],
                "return": ret,
                "n_stocks": valid.sum(),
            })

    returns_df = pd.DataFrame(returns_records)
    if returns_df.empty:
        raise RuntimeError("No portfolio returns computed")

    returns_wide = returns_df.pivot(index="date", columns="group", values="return")

    # 统计指标
    stats_rows = []
    for g in group_names:
        if g not in returns_wide.columns:
            continue
        r = returns_wide[g].dropna()
        if len(r) < 5:
            continue
        cum = (1 + r).cumprod().iloc[-1] - 1
        ann_ret = r.mean() * 252
        ann_vol = r.std() * np.sqrt(252)
        sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
        win_rate = (r > 0).mean()
        max_dd = ((1 + r).cumprod() / (1 + r).cumprod().cummax() - 1).min()

        stats_rows.append({
            "group": g,
            "cum_return": cum,
            "annual_return": ann_ret,
            "annual_vol": ann_vol,
            "sharpe": sharpe,
            "win_rate": win_rate,
            "max_dd": max_dd,
            "n_periods": len(r),
        })

    stats_df = pd.DataFrame(stats_rows)

    # 多空组合 = Top组 - Bottom组
    if "G1" in returns_wide.columns and f"G{n_groups}" in returns_wide.columns:
        returns_wide["LongShort"] = returns_wide["G1"] - returns_wide[f"G{n_groups}"]
        ls = returns_wide["LongShort"].dropna()
        if len(ls) > 5:
            cum_ls = (1 + ls).cumprod().iloc[-1] - 1
            stats_df = pd.concat([stats_df, pd.DataFrame([{
                "group": "LongShort",
                "cum_return": cum_ls,
                "annual_return": ls.mean() * 252,
                "annual_vol": ls.std() * np.sqrt(252),
                "sharpe": (ls.mean() * 252) / (ls.std() * np.sqrt(252)) if ls.std() > 0 else 0,
                "win_rate": (ls > 0).mean(),
                "max_dd": ((1 + ls).cumprod() / (1 + ls).cumprod().cummax() - 1).min(),
                "n_periods": len(ls),
            }])], ignore_index=True)

    return returns_wide, stats_df, latest_groups


# ── 5. 主流程 ────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="因子选股组合构建")
    parser.add_argument("--eval-csv", type=str, default=str(EVAL_CSV), help="评估结果CSV路径")
    parser.add_argument("--factor-dir", type=str, default=str(FACTOR_DIR), help="因子CSV目录")
    parser.add_argument("--top-n", type=int, default=25, help="选取前N个有效因子")
    parser.add_argument("--n-groups", type=int, default=5, help="分组数量")
    parser.add_argument("--method", type=str, default="zscore_equal", choices=["zscore_equal", "ic_weighted"])
    parser.add_argument("--output", type=str, default=str(OUTPUT_DIR), help="输出目录")
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. 筛选因子
    selected = select_factors(Path(args.eval_csv), top_n=args.top_n)
    print("\n" + "=" * 70)
    print("【1/4】筛选出的有效因子（Top 15）")
    print("=" * 70)
    print(selected[["factor", "ic_mean", "ic_ir", "monotonicity",
                    "coverage", "effectiveness_score"]].head(15).to_string(index=False))
    selected.to_csv(out_dir / "selected_factors.csv", index=False)

    # 2. 加载数据
    print("\n" + "=" * 70)
    print("【2/4】加载因子面板与收盘价")
    print("=" * 70)
    factor_panels = load_factor_cube(selected["factor"].tolist(), Path(args.factor_dir))
    close_panel = load_close_panel()

    # 3. 构建复合因子
    print("\n" + "=" * 70)
    print("【3/4】构建复合因子")
    print("=" * 70)
    composite = build_composite_factor(factor_panels, selected, close_panel, method=args.method)
    composite.iloc[-1].to_csv(out_dir / "composite_factor_latest.csv")
    print(f"复合因子 shape: {composite.shape}")
    print(f"最新一期均值: {composite.iloc[-1].mean():.4f}, std: {composite.iloc[-1].std():.4f}")

    # 4. 分组回测
    print("\n" + "=" * 70)
    print("【4/4】分组回测")
    print("=" * 70)
    returns_wide, stats_df, latest_groups = backtest_portfolios(
        composite, close_panel, n_groups=args.n_groups
    )

    print("\n各组统计指标:")
    print(stats_df.to_string(index=False))
    stats_df.to_csv(out_dir / "portfolio_stats.csv", index=False)

    # 累积收益曲线
    cum_returns = (1 + returns_wide).cumprod()
    cum_returns.to_csv(out_dir / "cum_returns.csv")

    # 最新一期 Top 组合
    print("\n" + "=" * 70)
    print(f"【最终输出】最新一期 ({composite.index[-1].strftime('%Y-%m-%d')}) 各组股票数")
    print("=" * 70)
    for g, stocks in latest_groups.items():
        print(f"{g}: {len(stocks)} 只股票")

    # Top 20 股票详情
    top_stocks = latest_groups.get("G1", pd.Series())
    if not top_stocks.empty:
        top20 = top_stocks.head(20)
        top20_df = pd.DataFrame({
            "rank": range(1, len(top20) + 1),
            "symbol": top20.index,
            "composite_score": top20.values,
        })
        print("\nTop 20 股票:")
        print(top20_df.to_string(index=False))
        top20_df.to_csv(out_dir / "top20_stocks.csv", index=False)

    print(f"\n结果已保存到: {out_dir}")


if __name__ == "__main__":
    main()
