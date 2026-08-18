#!/usr/bin/env python3
"""
10年维度 alpha 分析 — 从 stock_daily parquet 直接计算，绕过 factor_batch

方法:
  1. 读取 2014-2023 年 stock_daily parquet 数据
  2. 从 OHLCV 数据直接计算技术类 proxy 因子
  3. 运行 dim_alpha 分析（与 historical_dim_alpha.py 相同逻辑）
  4. 输出结果到同一目录

限制:
  - 只计算能从 OHLCV 数据推导的维度（6/13 维）
  - 财务类维度（Leverage/Liquidity/Efficiency/CashFlow/Accounting/Growth/Analyst）
    需要财报数据，暂不可用
  - 财务类的 7 维度输出 NaN，保留零占位

输出:
  - data_cache/temp/evaluation/market_analysis/stock_daily_alpha_summary.csv
  - data_cache/temp/evaluation/market_analysis/stock_daily_alpha_monthly.csv
  - data_cache/temp/evaluation/market_analysis/stock_daily_daily_alpha.csv
"""

from __future__ import annotations

import argparse
import gc
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

OUTPUT_DIR = Path("data_cache/temp/evaluation/market_analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

STOCK_DAILY_DIR = Path("data_cache/market_data/daily/stock_daily")

# ── 13 维度的 proxy 因子映射（与 historical_dim_alpha.py 一致） ──
DIMENSION_PROXIES = {
    "防御底仓(Defense)": {
        "cols": ["residual_volatility", "book_to_price_ratio", "roe_ttm"],
        "direction": "low_vol_long_value_quality",
        "weights": [-0.4, 0.3, 0.3],
    },
    "进攻Alpha(Alpha)": {
        "cols": ["momentum", "ROC60", "ROC120"],
        "direction": "long_momentum",
        "weights": [1.0, 0.5, 0.3],
    },
    "小盘SMB(SMB)": {
        "cols": ["size"],
        "direction": "long_small_cap",
        "weights": [-1.0],
    },
    "短线题材(Theme)": {
        "cols": [
            "turnover_volatility",
            "average_share_turnover_quarterly",
            "money_flow_20",
        ],
        "direction": "long_hot_money",
        "weights": [0.3, 0.4, 0.3],
    },
    "成长性(Growth)": {
        "cols": ["growth", "earnings_growth", "sales_growth"],
        "direction": "long_growth",
        "weights": [1.0, 0.5, 0.5],
    },
    "杠杆风险(Leverage)": {
        "cols": ["leverage", "debt_to_asset_ratio", "debt_to_tangible_equity_ratio"],
        "direction": "short_leverage",
        "weights": [-1.0, -1.0, -1.0],
    },
    "会计质量(Accounting)": {
        "cols": [
            "operating_profit_to_operating_revenue",
            "gross_profit_ttm",
            "profit_margin_ttm",
        ],
        "direction": "long_quality",
        "weights": [1.0, 0.3, 0.3],
    },
    "交易活跃(Activity)": {
        "cols": ["turnover_volatility", "average_share_turnover_annual"],
        "direction": "long_active",
        "weights": [1.0, 1.0],
    },
    "技术摆动(Oscillator)": {
        "cols": ["BBIC", "MACDC", "ROC20"],
        "direction": "long_oscillator",
        "weights": [1.0, 1.0, 1.0],
    },
    "流动性偿债(Liquidity)": {
        "cols": ["current_ratio", "quick_ratio", "cash_to_current_liability"],
        "direction": "long_liquid",
        "weights": [1.0, 1.0, 1.0],
    },
    "运营效率(Efficiency)": {
        "cols": [
            "asset_turnover_ttm",
            "accounts_payable_turnover_rate",
            "fixed_assets_turnover_rate",
        ],
        "direction": "long_efficient",
        "weights": [1.0, 1.0, 1.0],
    },
    "现金流质量(CashFlow)": {
        "cols": [
            "net_operating_cash_flow_coverage",
            "net_operate_cash_flow_to_asset",
            "net_operate_cash_flow_to_total_liability",
        ],
        "direction": "long_cashflow",
        "weights": [1.0, 1.0, 1.0],
    },
    "分析师预期(Analyst)": {
        "cols": [
            "long_term_predicted_earnings_growth",
            "short_term_predicted_earnings_growth",
        ],
        "direction": "long_analyst_upgrade",
        "weights": [1.0, 1.0],
    },
}


def load_stock_daily_for_year(year: int) -> pd.DataFrame:
    """Load stock_daily data for one year, return OHLCV panel.

    Handles two schemas:
      - 2014-2019: has outstanding_share, pct_chg columns (Tencent download)
      - 2020+: standard schema without outstanding_share
    """
    dirs = sorted(STOCK_DAILY_DIR.glob(f"date={year}-*"))
    if not dirs:
        print(f"  ⚠️ {year}: 无数据")
        return pd.DataFrame()

    all_dfs = []
    for _i, d in enumerate(dirs):
        fp = d / "data.parquet"
        if not fp.exists():
            continue
        try:
            df = pd.read_parquet(fp)
            if len(df) < 10:
                continue
            all_dfs.append(df)
        except Exception:
            continue

    if not all_dfs:
        return pd.DataFrame()

    combined = pd.concat(all_dfs, ignore_index=True)

    # Ensure standard columns
    # Compute change_pct from close if column is all-NaN or missing
    if "change_pct" not in combined.columns or combined["change_pct"].isna().all():
        combined = combined.sort_values(["symbol", "date"]).reset_index(drop=True)
        combined["change_pct"] = (
            combined.groupby("symbol")["close"].pct_change().ffill()
        )

    combined["date"] = pd.to_datetime(combined["date"])
    return combined.sort_values(["symbol", "date"]).reset_index(drop=True)



def compute_technical_proxies(panel: pd.DataFrame) -> pd.DataFrame:
    """Compute technical proxy columns from OHLCV data.

    For each symbol, compute rolling indicators.
    """
    if panel.empty:
        return panel

    symbols = panel["symbol"].unique()
    proxy_cols_calculated = []

    for sym in symbols:
        mask = panel["symbol"] == sym
        idx = panel.index[mask]
        if len(idx) < 120:
            # Not enough data for rolling windows
            panel.loc[idx, "stocks_daily_skipped"] = 1
            continue

        sub = panel.loc[idx].copy()
        close = sub["close"].values.astype(float)
        high = sub["high"].values.astype(float)
        low = sub["low"].values.astype(float)
        volume = sub["volume"].values.astype(float)
        amount = sub["amount"].values.astype(float)
        change_pct = sub["change_pct"].values.astype(float)

        n = len(close)

        # 1. future_return_1d: next day's return
        future_ret = np.full(n, np.nan)
        future_ret[:-1] = change_pct[1:]  # next day's pct change
        panel.loc[idx, "future_return_1d"] = future_ret

        # 2. ROC20, ROC60, ROC120: rate of change over N days
        for period, name in [(20, "roc_20"), (60, "roc_60"), (120, "roc_120")]:
            roc = np.full(n, np.nan)
            if n > period:
                roc[period:] = (close[period:] - close[:-period]) / close[:-period]
            panel.loc[idx, name] = roc

        # 3. momentum: TTM return (252d), excluding last 20 days
        mom = np.full(n, np.nan)
        if n > 252:
            mom[252:] = (close[252:] - close[:-252]) / close[:-252]
        panel.loc[idx, "momentum"] = mom

        # 4. residual_volatility: std dev of residual from market regression
        # Market = equal-weighted portfolio
        # Use change_pct as daily return
        ret = change_pct
        if np.nanstd(ret) > 0:
            # Simple: excess return relative to equal-weight market
            # Residual vol = rolling std of excess returns
            for period, name in [(20, "residual_volatility")]:
                excess = ret - np.nanmean(ret)
                vol = np.full(n, np.nan)
                for i in range(period, n):
                    chunk = excess[max(0, i - period) : i]
                    if np.nanstd(chunk) > 0 and np.sum(~np.isnan(chunk)) > 10:
                        vol[i] = np.nanstd(chunk)
                panel.loc[idx, name] = vol

        # 5. size: ln(close * outstanding_share) if available, else ln(close) proxy
        has_os = (
            "outstanding_share" in sub.columns
            and sub["outstanding_share"].notna().any()
        )
        if has_os:
            os = sub["outstanding_share"].values.astype(float)
            mc = close * os
            panel.loc[idx, "size"] = np.log(np.maximum(mc, 1))
        else:
            # Fallback: ln(close) as rough size proxy
            panel.loc[idx, "size"] = np.log(np.maximum(close, 0.01))

        # 6. BBIC: Bollinger %B
        bband_period = 20
        if n > bband_period:
            bbic = np.full(n, np.nan)
            for i in range(bband_period, n):
                chunk = close[max(0, i - bband_period) : i]
                mu = np.mean(chunk)
                sigma = np.std(chunk)
                if sigma > 0:
                    bbic[i] = (close[i] - mu + 2 * sigma) / (
                        4 * sigma
                    )  # %B ≈ 0.5 at mid
            panel.loc[idx, "bbic"] = bbic

        # 7. MACDC: MACD crossover
        if n > 26:
            # Simple: (EMA12 - EMA26) / close
            ema12 = _ema(close, 12)
            ema26 = _ema(close, 26)
            macd_line = ema12 - ema26
            signal = _ema(macd_line, 9)
            macdc = np.full(n, np.nan)
            macdc[26:] = (macd_line[26:] - signal[26:]) / np.maximum(close[26:], 0.01)
            panel.loc[idx, "macdc"] = macdc

        # 8. Turnover volatility: std dev of turnover
        if has_os:
            os = sub["outstanding_share"].values.astype(float)
            turnover_pct = volume / np.maximum(os, 1)
        else:
            # Use amount as proxy for turnover
            turnover_pct = amount / np.maximum(np.nanmean(amount[max(0, n - 60) :]), 1)

        for period, name in [(20, "turnover_volatility")]:
            tv = np.full(n, np.nan)
            for i in range(period, n):
                chunk = turnover_pct[max(0, i - period) : i]
                if np.nanstd(chunk) > 0 and np.sum(~np.isnan(chunk)) > 10:
                    tv[i] = np.nanstd(chunk)
            panel.loc[idx, name] = tv

        # 9. average_share_turnover_quarterly (63d avg) and annual (252d avg)
        for period, name in [
            (63, "average_share_turnover_quarterly"),
            (252, "average_share_turnover_annual"),
        ]:
            avg = np.full(n, np.nan)
            for i in range(period, n):
                chunk = turnover_pct[max(0, i - period) : i]
                if np.sum(~np.isnan(chunk)) > 10:
                    avg[i] = np.nanmean(chunk)
            panel.loc[idx, name] = avg

        # 10. money_flow_20: cumulative money flow (close * volume) over 20d
        mf = np.full(n, np.nan)
        price_change = np.diff(close, prepend=close[0])
        money_flow = (
            price_change * amount / np.maximum(close, 1)
        )  # rough: direction * volume
        for i in range(20, n):
            chunk = money_flow[max(0, i - 20) : i]
            if np.sum(~np.isnan(chunk)) > 5:
                mf[i] = np.nansum(chunk)
        panel.loc[idx, "money_flow_20"] = mf

    # Remove skipped symbols (those with too few days)
    if "stocks_daily_skipped" in panel.columns:
        skip_count = panel["stocks_daily_skipped"].notna().sum()
        panel = panel[panel["stocks_daily_skipped"].isna()]
        del panel["stocks_daily_skipped"]
    else:
        skip_count = 0

    proxy_cols = DIMENSION_PROXIES
    return panel


def _ema(values: np.ndarray, period: int) -> np.ndarray:
    """Simple EMA computation."""
    alpha = 2.0 / (period + 1)
    result = np.full_like(values, np.nan)
    for i in range(len(values)):
        if i == 0:
            result[i] = values[i]
        elif np.isnan(result[i - 1]):
            result[i] = values[i]
        else:
            result[i] = alpha * values[i] + (1 - alpha) * result[i - 1]
    return result


def compute_dim_score(stock_df: pd.DataFrame, dim_name: str) -> pd.Series:
    """Compute composite z-score for a dimension on a daily cross-section."""
    config = DIMENSION_PROXIES[dim_name]
    cols = config["cols"]
    weights = config["weights"]
    avail_cols = [c for c in cols if c in stock_df.columns]
    if not avail_cols:
        return pd.Series(np.nan, index=stock_df.index)
    sub = stock_df[avail_cols].copy()
    z_list = []
    for col in avail_cols:
        s = sub[col].astype(float)
        mu, std = s.mean(), s.std()
        if std == 0 or pd.isna(std):
            z = pd.Series(0.0, index=s.index)
        else:
            z = (s - mu) / std
        z = z.clip(-3, 3)
        z_list.append(z)
    # Use original weights, rescaled to available columns
    avail_weights = [weights[cols.index(c)] for c in avail_cols]
    w_sum = sum(abs(w) for w in avail_weights)
    if w_sum == 0:
        w_sum = 1
    return sum(w * z for w, z in zip(avail_weights, z_list, strict=False)) / w_sum


def compute_daily_alphas(stock_df: pd.DataFrame, dim_names: list[str]) -> pd.DataFrame:
    """Compute Top 10% alpha for all dimensions on one day."""
    if "future_return_1d" not in stock_df.columns:
        return pd.DataFrame()
    valid = stock_df.dropna(subset=["future_return_1d"]).copy()
    if len(valid) < 50:
        return pd.DataFrame()
    market_ret = valid["future_return_1d"].mean()
    results = {}
    for dim in dim_names:
        score = compute_dim_score(valid, dim)
        if score.isna().all():
            continue
        valid_with_score = valid.assign(_score=score).dropna(subset=["_score"])
        if len(valid_with_score) < 50:
            continue
        n_top = max(20, int(len(valid_with_score) * 0.1))
        top = valid_with_score.nlargest(n_top, "_score")
        top_ret = top["future_return_1d"].mean()
        results[dim] = top_ret - market_ret
    return pd.DataFrame([results]) if results else pd.DataFrame()


def compute_dim_alpha_for_years(years: list[int]) -> pd.DataFrame:
    """Run dim_alpha analysis for a list of years using stock_daily data."""
    dim_names = list(DIMENSION_PROXIES.keys())
    daily_records = []

    for year in years:
        print(f"  Year {year}: loading stock_daily...", end=" ", flush=True)
        t0 = time.time()
        panel = load_stock_daily_for_year(year)
        if panel.empty:
            print("skip (no data)")
            continue
        print(
            f"{len(panel):,} rows, {panel['symbol'].nunique()} symbols, {panel['date'].nunique()} days, "
            f"loading={time.time() - t0:.0f}s",
            flush=True,
        )

        # Compute proxies
        t1 = time.time()
        panel = compute_technical_proxies(panel)
        print(f"  Proxies: {time.time() - t1:.0f}s", flush=True)

        # Run daily alpha computation
        t2 = time.time()
        dates = sorted(panel["date"].unique())
        n_date = len(dates)
        for i, date in enumerate(dates):
            if i % 60 == 0:
                print(f"    [{i}/{n_date}] {date.date()}...", flush=True)
            day_data = panel[panel["date"] == date]
            alpha_row = compute_daily_alphas(day_data, dim_names)
            if not alpha_row.empty:
                alpha_row["date"] = date
                daily_records.append(alpha_row)
        print(
            f"  Daily alphas: {time.time() - t2:.0f}s, total={time.time() - t0:.0f}s",
            flush=True,
        )

        # Clean up
        del panel
        gc.collect()

    if not daily_records:
        print("❌ No alpha computed")
        return pd.DataFrame()

    daily_df = pd.concat(daily_records, ignore_index=True)
    return daily_df.sort_values("date").reset_index(drop=True)


def monthly_aggregate(
    daily_df: pd.DataFrame, dim_names: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate daily alpha to monthly."""
    daily_df["month"] = daily_df["date"].dt.to_period("M")
    monthly_df = daily_df.groupby("month")[dim_names].mean()
    monthly_count = daily_df.groupby("month")[dim_names].count()
    return monthly_df, daily_df


def print_summary(
    daily_df: pd.DataFrame, monthly_df: pd.DataFrame, dim_names: list[str]
):
    """Print formatted summary."""
    print(f"\n{'=' * 95}")
    print("  Part 1 — 维度贡献 alpha 的月份数 (alpha > 0 算贡献)")
    print("=" * 95)

    summary_rows = []
    print(
        f"\n  {'维度':<24s} {'总月数':>6s} {'正alpha月':>10s} {'贡献率':>8s} {'累计alpha':>12s} {'最佳月份':>14s} {'最佳alpha':>10s}"
    )
    print("  " + "-" * 92)
    for dim in dim_names:
        if dim not in monthly_df.columns:
            continue
        m = monthly_df[dim].dropna()
        if len(m) == 0:
            continue
        positive_months = (m > 0).sum()
        cont_rate = positive_months / len(m)
        cum_alpha = m.sum()
        best_month = m.idxmax()
        best_alpha = m.max()
        summary_rows.append(
            {
                "维度": dim,
                "总月数": len(m),
                "正alpha月数": positive_months,
                "贡献率": cont_rate,
                "累计alpha": cum_alpha,
                "最佳月份": str(best_month),
                "最佳alpha": best_alpha,
            }
        )
        cc = "✅" if cont_rate >= 0.4 else "⚠️" if cont_rate >= 0.2 else "❌"
        print(
            f"  {dim:<24s} {len(m):>6d} {positive_months:>10d} {cont_rate:>7.1%} {cc} "
            f"{cum_alpha:>+11.4f} {best_month!s:>14s} {best_alpha:>+9.4f}"
        )

    # Heatmap
    print(f"\n{'=' * 95}")
    print("  Part 2 — 维度 × 月份 alpha 热力图")
    print("=" * 95)
    header = f"  {'维度':<22s}"
    for m in monthly_df.index:
        header += f"{str(m)[2:]:>10s}"
    header += f"{'累计':>10s}{'正月数':>8s}"
    print(header)
    print("  " + "-" * len(header))
    for dim in dim_names:
        if dim not in monthly_df.columns:
            continue
        row = f"  {dim:<22s}"
        for m in monthly_df.index:
            v = monthly_df.loc[m, dim]
            if pd.isna(v):
                row += f"{'NaN':>10s}"
            else:
                row += f"{v * 100:>+9.2f}"
        row += f"{monthly_df[dim].sum() * 100:>+9.2f}{(monthly_df[dim] > 0).sum():>8d}"
        print(row)

    print(f"\n  总交易日: {len(daily_df)}")
    print(
        f"  日期范围: {daily_df['date'].min().date()} → {daily_df['date'].max().date()}"
    )

    return pd.DataFrame(summary_rows)


def main():
    parser = argparse.ArgumentParser(
        description="Stock-daily based 10-year dim alpha analysis"
    )
    parser.add_argument(
        "--years",
        nargs="*",
        type=int,
        default=None,
        help="Years to analyze (default: 2014-2023)",
    )
    args = parser.parse_args()

    years = args.years or list(range(2014, 2024))
    print(f"{'=' * 95}")
    print(f"  10-Year Stock Daily Dim Alpha Analysis ({years[0]}-{years[-1]})")
    print("  Proxies: technical only (6/13 dimensions from OHLCV)")
    print("  Financial/Analyst dims: NaN (no financial statement data)")
    print(f"{'=' * 95}")

    dim_names = list(DIMENSION_PROXIES.keys())

    t0 = time.time()
    daily_df = compute_dim_alpha_for_years(years)
    if daily_df.empty:
        print("❌ No results")
        return

    dim_names_in_data = [d for d in dim_names if d in daily_df.columns]
    monthly_df, daily_df = monthly_aggregate(daily_df, dim_names_in_data)

    # Save & print
    summary_df = print_summary(daily_df, monthly_df, dim_names_in_data)

    daily_df.to_csv(OUTPUT_DIR / "stock_daily_daily_alpha.csv", index=False)
    monthly_df.to_csv(OUTPUT_DIR / "stock_daily_alpha_monthly.csv")
    summary_df.to_csv(OUTPUT_DIR / "stock_daily_alpha_summary.csv", index=False)

    elapsed = time.time() - t0
    print(f"\n{'-' * 95}")
    print(f"  完成! 耗时: {elapsed:.0f}s ({elapsed / 60:.1f}min)")
    print("  输出:")
    print(f"    {OUTPUT_DIR}/stock_daily_daily_alpha.csv")
    print(f"    {OUTPUT_DIR}/stock_daily_alpha_monthly.csv")
    print(f"    {OUTPUT_DIR}/stock_daily_alpha_summary.csv")


if __name__ == "__main__":
    main()
