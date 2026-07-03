"""
Phase 0-Q2: 不同期长 IC 衰减曲线

目标：找出因子在 1d/3d/5d 预测期长上的 IC 对比。
回答：3 天窗口是否比 1 天有更强/更稳定的信号？
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("phase0_q2")

FACTORS_DIR = Path("data_cache/ml_data/factors")

# 从不同家族选代表性子集（减少计算量）
REPRESENTATIVE_FACTORS = [
    # Momentum
    "ROC6", "ROC12", "ROC120", "Price1M", "Price3M", "Price1Y",
    # Volume
    "VOL5", "VOL20", "VOL60", "VOL120", "VOL240",
    "DAVOL10", "TVMA6", "VEMA5", "VEMA10", "VEMA12", "VEMA26",
    # Volatility
    "VSTD10", "VSTD20", "ATR6", "ATR14",
    # Trend
    "BIAS5", "BIAS10", "BIAS60", "CCI10", "CCI20", "CCI88",
    "TRIX5", "DEGM",
    # Mean reversion
    "VR", "WVAD", "MASS",
    # Quality/Mixed
    "eps_ttm", "roe_ttm", "circulating_market_cap",
    "operating_revenue_growth_rate", "net_profit_growth_rate",
    "total_operating_revenue_ttm", "total_profit_ttm",
    "gross_profit_ttm", "net_asset_per_share",
    "operating_profit_per_share_ttm",
    "cash_flow_to_price_ratio", "cfo_to_ev",
    "debt_to_asset_ratio", "current_ratio",
    "account_receivable_turnover_rate",
    "non_operating_net_profit_ttm",
    "fifty_two_week_close_rank",
    # Technical
    "single_day_VPT", "money_flow_20",
    "bull_power", "bear_power",
    "ARBR", "BR",
    # Composite
    "DSRI", "GMI", "ACCA", "PEG",
    # Others
    "net_operate_cashflow_growth_rate",
    "net_asset_growth_rate",
    "total_profit_growth_rate",
]


def load_panel(
    start_ymd: str, end_ymd: str, factor_cols: list[str]
) -> pd.DataFrame:
    """加载 H1 面板，只读需要的列。"""
    files = sorted(FACTORS_DIR.rglob("factors_*.csv"))
    files = [
        f
        for f in files
        if start_ymd <= f.stem.replace("factors_", "") <= end_ymd
        and f.stat().st_size > 1000
    ]
    logger.info("加载 %d 个文件（%s ~ %s）", len(files), start_ymd, end_ymd)

    base_cols = [
        "instrument", "trade_date", "close",
        "is_suspended", "is_st", "is_limit",
    ]
    dfs = []
    for f in files:
        try:
            header = pd.read_csv(f, nrows=0).columns.tolist()
            load_cols = base_cols + [c for c in factor_cols if c in header]
            df = pd.read_csv(f, usecols=load_cols, low_memory=False)
            dfs.append(df)
        except Exception as e:
            logger.warning("跳过 %s: %s", f.name, e)

    panel = pd.concat(dfs, ignore_index=True)
    panel["trade_date"] = pd.to_datetime(panel["trade_date"])
    panel = panel.sort_values(["trade_date", "instrument"]).reset_index(drop=True)
    logger.info("面板 shape=%s, 交易日=%d", panel.shape, panel["trade_date"].nunique())
    return panel


def compute_future_returns(
    df: pd.DataFrame, horizons: list[int] = [1, 3, 5]
) -> pd.DataFrame:
    """计算多期未来收益率。"""
    df = df.sort_values(["instrument", "trade_date"]).copy()
    for h in horizons:
        col = f"future_return_{h}d"
        df[col] = df.groupby("instrument")["close"].transform(
            lambda s: s.shift(-h) / s - 1
        )
    return df


def filter_tradable(df: pd.DataFrame) -> pd.DataFrame:
    """过滤不可交易股票。"""
    mask = (
        (df["is_suspended"] == 0)
        & (df["is_st"] == 0)
        & (df["is_limit"] == 0)
    )
    return df[mask].copy()


def cross_sectional_ic_long(
    df: pd.DataFrame,
    factor_col: str,
    label_col: str,
    date_col: str = "trade_date",
    min_stocks: int = 10,
) -> pd.Series:
    """按日计算截面 IC（spearman rank），返回 IC 序列。"""
    from scipy.stats import spearmanr

    dates = sorted(df[date_col].unique())
    ic_values = []
    ic_dates = []

    for date in dates:
        day = df[df[date_col] == date]
        fv = day[factor_col].dropna()
        rv = day[label_col].reindex(fv.index).dropna()
        common = fv.index.intersection(rv.index)
        fv = fv[common]
        rv = rv[common]
        if len(fv) >= min_stocks and fv.std() > 1e-15 and rv.std() > 1e-15:
            corr, _ = spearmanr(fv, rv)
            ic_values.append(corr)
            ic_dates.append(date)

    return pd.Series(ic_values, index=pd.to_datetime(ic_dates))


def main():
    start_ymd = "20240101"
    end_ymd = "20251231"

    # Step 1: 确认可用因子
    available = []
    for f in REPRESENTATIVE_FACTORS:
        # check if factor exists in first file
        sample = FACTORS_DIR / "2024" / "factors_20240102.csv"
        if sample.exists():
            cols = pd.read_csv(sample, nrows=0).columns.tolist()
            if f in cols:
                available.append(f)
    logger.info("可用代表因子: %d/%d", len(available), len(REPRESENTATIVE_FACTORS))

    # Step 2: 加载面板
    t0 = time.time()
    panel = load_panel(start_ymd, end_ymd, available)
    logger.info("加载耗时: %.1fs", time.time() - t0)

    # Step 3: 计算多期收益
    t0 = time.time()
    panel = compute_future_returns(panel, horizons=[1, 3, 5])
    logger.info("未来收益计算耗时: %.1fs", time.time() - t0)

    # Step 4: 过滤可交易
    t0 = time.time()
    panel = filter_tradable(panel)
    logger.info("过滤后样本: %s", panel.shape)
    logger.info("过滤耗时: %.1fs", time.time() - t0)

    # Step 5: 算每个因子在每个期长上的 IC
    horizons = [1, 3, 5]
    results = []

    for factor in available:
        for h in horizons:
            label = f"future_return_{h}d"
            ic_series = cross_sectional_ic_long(panel, factor, label, min_stocks=10)
            if len(ic_series) > 0:
                ic_mean = ic_series.mean()
                ic_std = ic_series.std()
                ic_ir = ic_mean / ic_std if ic_std > 0 else 0
                hit_rate = (ic_series > 0).mean()
                results.append({
                    "factor": factor,
                    "horizon": h,
                    "ic_mean": ic_mean,
                    "ic_std": ic_std,
                    "ic_ir": ic_ir,
                    "hit_rate": hit_rate,
                    "n_days": len(ic_series),
                })

    df_results = pd.DataFrame(results)
    print(f"\n{'='*90}")
    print(f"因子 IC 期长对比（{start_ymd} ~ {end_ymd}）")
    print(f"{'='*90}")

    # 按 horizon 聚合
    for h in horizons:
        sub = df_results[df_results["horizon"] == h].sort_values("ic_ir", ascending=False)
        print(f"\n--- {h}d 期长 Top 15 因子（按 ICIR 排序）---")
        print(f"{'因子':<35s} {'IC均值':>8s} {'ICIR':>8s} {'命中率':>8s} {'天数':>6s}")
        print("-" * 70)
        for _, r in sub.head(15).iterrows():
            print(f"{r['factor']:<35s} {r['ic_mean']:>+8.4f} {r['ic_ir']:>+8.3f} {r['hit_rate']:>7.1%} {r['n_days']:>6d}")

    # 各期长 |IC| 均值对比
    print(f"\n--- 各期长 |IC| 均值对比 ---")
    pivot = df_results.groupby("horizon").agg(
        mean_abs_ic=("ic_mean", lambda x: x.abs().mean()),
        mean_abs_icir=("ic_ir", lambda x: x.abs().mean()),
        positive_ic_pct=("ic_mean", lambda x: (x > 0).mean()),
        n_factors=("factor", "count"),
    ).round(4)
    print(pivot.to_string())

    # 期长衰减：每个因子在 1d→3d→5d 的 IC 变化
    print(f"\n--- IC 随期长衰减（典型因子） ---")
    demo_factors = ["ROC6", "ROC120", "Price1M", "VOL20", "VSTD20", "ATR14",
                    "eps_ttm", "circulating_market_cap", "BIAS10", "CCI20", "VR",
                    "fifty_two_week_close_rank", "DEGM", "bull_power"]
    for f in demo_factors:
        row = df_results[df_results["factor"] == f].sort_values("horizon")
        if len(row) == 3:
            ic_1d = row.iloc[0]["ic_mean"]
            ic_3d = row.iloc[1]["ic_mean"]
            ic_5d = row.iloc[2]["ic_mean"]
            print(f"  {f:<35s}  1d:{ic_1d:>+7.4f}  3d:{ic_3d:>+7.4f}  5d:{ic_5d:>+7.4f}  "
                  f"衰减:{ic_5d/ic_1d if abs(ic_1d) > 0.001 else 0:>5.2f}x")

    # 保存结果
    out = Path("data_cache/temp/research/phase0_q2")
    out.mkdir(parents=True, exist_ok=True)
    df_results.to_csv(out / "ic_decay_results.csv", index=False)
    logger.info("结果已保存: %s/ic_decay_results.csv", out)

    return df_results


if __name__ == "__main__":
    main()
