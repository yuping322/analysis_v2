"""
商业平台 vs AKShare 本地计算因子 — 全量比对脚本

用法:
    python scripts/compare_factors.py --date 2024-01-02

输出:
    - 对比报告 (stdout)
    - 差异明细 CSV: output/factor_comparison_{date}.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# ── 注册因子（确保所有因子已加载） ──────────────────────────
from analysis_v2.factors import FactorRegistry
from analysis_v2.factor_compute.data import init_data_source
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.data.session_cache import SessionDataSource
from analysis_v2.factors.batch_compute import compute_all_technical


def load_commercial(date: str) -> pd.DataFrame:
    """加载商业平台因子数据"""
    f = ROOT / f"data_cache/ml_data/factors/{date[:4]}/factors_{date}.csv"
    if not f.exists():
        raise FileNotFoundError(f"Commercial data not found: {f}")
    df = pd.read_csv(f)
    df["symbol"] = df["instrument"].str.replace(".XSHE", ".SZ", regex=False)
    return df


def load_stock_data(date: str, symbols: list) -> pd.DataFrame:
    """从本地 Parquet 加载行情数据"""
    init_data_source("data_cache/market_data")
    ds = DataSourceContext.get_data_source()
    all_data = []
    for sym in symbols:
        bar = ds.get_stock_daily(sym, end_date=date, count=260)
        if bar is not None and not bar.empty:
            bar["symbol"] = sym
            all_data.append(bar)
    if not all_data:
        return pd.DataFrame()
    return pd.concat(all_data).reset_index(drop=True)


def compute_local_factors(df: pd.DataFrame, date: str) -> pd.DataFrame:
    """使用 batch_compute 批量计算本地因子 (极速模式)"""
    tech = compute_all_technical(df, target_date=pd.Timestamp(date))

    # 添加估值因子
    init_data_source("data_cache/market_data")
    ds = DataSourceContext.get_data_source()
    val_list = []
    for sym in tech["symbol"].unique():
        v = ds.get_valuation(sym, end_date=date)
        if v is not None and not v.empty and date in v.index:
            row = v.loc[[date]]
            row["symbol"] = sym
            val_list.append(row)
    if val_list:
        val_df = pd.concat(val_list).reset_index()
        # 重命名 valuetion 的列
        val_rename = {
            "pe_ratio": "pe_ratio",
            "pb_ratio": "pb_ratio",
            "ps_ratio": "ps_ratio",
            "pcf_ratio": "pcf_ratio",
            "market_cap": "market_cap",
            "circulating_market_cap": "circulating_market_cap",
        }
        for col in val_rename:
            if col in val_df.columns:
                tech[col] = tech["symbol"].map(
                    val_df.set_index("symbol")[col]
                )

    # 自然对数市值
    if "market_cap" in tech.columns:
        mc = tech["market_cap"].dropna()
        tech["natural_log_of_market_cap"] = np.log(mc)
        tech["cube_of_size"] = tech["natural_log_of_market_cap"] ** 3

    return tech


def compare_factors(comm: pd.DataFrame, local: pd.DataFrame, date: str):
    """逐因子比对"""
    comm = comm.set_index("symbol")
    local = local.set_index("symbol")

    common_symbols = comm.index.intersection(local.index)
    print(f"\nCommon symbols: {len(common_symbols)}")

    results = []
    for factor in local.columns:
        if factor in ("date", "symbol", "trade_date"):
            continue
        if factor not in comm.columns:
            continue

        c = comm.loc[common_symbols, factor].dropna().astype(float)
        l = local.loc[common_symbols, factor].dropna().astype(float)
        common = c.index.intersection(l.index)
        if len(common) < 5:
            continue

        c_vals = c.loc[common]
        l_vals = l.loc[common]

        diff = c_vals - l_vals
        rel_diff = (diff.abs() / l_vals.abs().clip(lower=1e-10)).mean()
        corr = np.corrcoef(c_vals, l_vals)[0, 1] if len(common) > 2 else np.nan

        results.append({
            "factor": factor,
            "n": len(common),
            "correlation": corr,
            "mean_diff": diff.mean(),
            "mean_abs_diff": diff.abs().mean(),
            "mean_rel_diff_pct": rel_diff * 100,
            "max_abs_diff": diff.abs().max(),
        })

    result_df = pd.DataFrame(results)
    result_df = result_df.sort_values("correlation")

    print(f"\n{'='*80}")
    print(f"FACTOR COMPARISON REPORT — {date}")
    print(f"{'='*80}")
    print(f"\n{'Factor':<35s} {'N':>5s} {'Corr':>8s} {'MeanRel%':>9s} {'MeanDiff':>12s}")
    print(f"{'-'*35} {'-'*5} {'-'*8} {'-'*9} {'-'*12}")
    for _, row in result_df.iterrows():
        corr_str = f"{row['correlation']:.4f}" if not np.isnan(row["correlation"]) else "  N/A"
        print(f"{row['factor']:<35s} {row['n']:>5d} {corr_str:>8s} {row['mean_rel_diff_pct']:>8.2f}% {row['mean_diff']:>12.4e}")

    # 输出高风险因子
    bad = result_df[
        (result_df["correlation"] < 0.95) & (result_df["correlation"].notna())
    ]
    if len(bad) > 0:
        print(f"\n{'='*80}")
        print(f"HIGH RISK FACTORS (correlation < 0.95)")
        print(f"{'='*80}")
        for _, row in bad.iterrows():
            print(f"  {row['factor']:<35s} corr={row['correlation']:.4f}  rel_diff={row['mean_rel_diff_pct']:.2f}%")

    return result_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="2024-01-02")
    args = parser.parse_args()

    print(f"Loading commercial data for {args.date}...")
    comm = load_commercial(args.date)
    print(f"  {len(comm)} rows, {len(comm.columns)} columns")

    symbols = comm["symbol"].tolist()
    print(f"Loading stock data for {len(symbols)} symbols...")
    stock_df = load_stock_data(args.date, symbols)
    print(f"  {len(stock_df)} rows")

    print(f"Computing local factors (batch mode)...")
    local = compute_local_factors(stock_df, args.date)
    print(f"  {len(local)} rows, {len(local.columns)} columns")

    result_df = compare_factors(comm, local, args.date)

    # 保存结果
    out_dir = ROOT / "output"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"factor_comparison_{args.date}.csv"
    result_df.to_csv(out_path, index=False)
    print(f"\nResults saved to: {out_path}")


if __name__ == "__main__":
    main()
