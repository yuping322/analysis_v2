#!/usr/bin/env python3
"""ETF Beta Score 真实数据 Walk-Forward IC 评估."""

from __future__ import annotations

import os
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))


def compute_e1_baseline(close, window=60):
    result = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)
    for col in close.columns:
        series = close[col].dropna()
        vals = np.log(series).diff().dropna()
        for i in range(window, len(vals)):
            y = vals.iloc[i - window : i].values
            x = np.arange(window)
            if not np.all(np.isfinite(y)):
                continue
            try:
                corr = np.corrcoef(x, y)[0, 1]
                result.iloc[vals.index[i], result.columns.get_loc(col)] = corr**2
            except:
                pass
    return result


def compute_etf_beta_score(close, volume, window=40):
    ret = np.log(close / close.shift(1))
    ret_ma = ret.rolling(window).mean()
    vol_ma = volume.rolling(window).mean()
    corr_ret = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)
    corr_vol = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)
    for col in close.columns:
        r = ret[col].dropna()
        rm = ret_ma[col].dropna()
        v = volume[col].dropna()
        vm = vol_ma[col].dropna()
        common = (
            r.index.intersection(rm.index).intersection(v.index).intersection(vm.index)
        )
        for i in range(window, len(common)):
            idx = common[i]
            r_win = r.loc[:idx].iloc[-window:].values
            rm_win = rm.loc[:idx].iloc[-window:].values
            v_win = v.loc[:idx].iloc[-window:].values
            vm_win = vm.loc[:idx].iloc[-window:].values
            if len(r_win) < window // 2:
                continue
            try:
                cr = np.corrcoef(r_win, rm_win)[0, 1]
                cv = np.corrcoef(v_win, vm_win)[0, 1]
                corr_ret.loc[idx, col] = cr
                corr_vol.loc[idx, col] = cv
            except:
                pass
    return corr_ret * corr_vol


def compute_etf_alpha_layer(close, window=60):
    ret = np.log(close / close.shift(1))
    ret_ma = ret.rolling(window).mean()
    return ret - ret_ma


def compute_etf_composite(close, volume):
    beta = compute_etf_beta_score(close, volume)
    alpha = compute_etf_alpha_layer(close)
    beta_rank = beta.rank(axis=1, pct=True)
    alpha_rank = alpha.rank(axis=1, pct=True)
    return (beta_rank + alpha_rank) / 2


def _build_walk_forward_return_panel(factor_index, returns_df, horizon):
    """为每个因子日期匹配 walk-forward 目标收益行（date + horizon 后最近的未来日）。"""
    rows = {}
    for date in factor_index:
        future_dates = returns_df.index[returns_df.index > date]
        if len(future_dates) == 0:
            continue
        target = date + pd.Timedelta(days=horizon)
        closest = future_dates[future_dates >= target]
        fwd_date = closest[0] if len(closest) else future_dates[-1]
        rows[date] = returns_df.loc[fwd_date]
    return pd.DataFrame.from_dict(rows, orient="index")


def compute_rank_ic(factor_df, returns_df, horizon=20):
    """Walk-forward Spearman rank IC — 截面相关性委托给 core/ic_core.cross_sectional_ic()。"""
    from analysis_v2.core.ic_core import cross_sectional_ic

    align = factor_df.align(returns_df, join="inner")
    f = align[0]
    fwd_returns = _build_walk_forward_return_panel(f.index, returns_df, horizon)
    if fwd_returns.empty:
        return {"status": "no_data"}

    ic_series = cross_sectional_ic(f, fwd_returns, method="rank", min_stocks=9).dropna()
    if ic_series.empty:
        return {"status": "no_data"}
    ic_vals = ic_series.to_numpy()
    split = int(len(ic_vals) * 0.7)
    is_ic = ic_vals[:split] if split > 0 else ic_vals
    oos_ic = ic_vals[split:] if split < len(ic_vals) else np.array([np.nan])
    return {
        "status": "ok",
        "n_dates": len(ic_vals),
        "ic_mean": float(np.mean(ic_vals)),
        "ic_std": float(np.std(ic_vals)),
        "ic_ir": float(np.mean(ic_vals) / (np.std(ic_vals) + 1e-8)),
        "ic_win_rate": float(np.mean(ic_vals > 0)),
        "is_ic_mean": float(np.mean(is_ic)),
        "oos_ic_mean": float(np.mean(oos_ic)),
        "direction_match": np.sign(np.mean(is_ic)) == np.sign(np.mean(oos_ic))
        if len(oos_ic) > 1
        else None,
    }


def load_pool_data(pool, start, end):
    stocks_dir = _PROJECT_ROOT / "data_cache" / "stocks"
    if not stocks_dir.exists():
        stocks_dir = _PROJECT_ROOT / "data" / "stocks"
    if not stocks_dir.exists():
        print(f"  No stocks dir found at {stocks_dir}")
        return pd.DataFrame(), pd.DataFrame()
    close_data, volume_data = {}, {}
    for fp in sorted(stocks_dir.glob("*.parquet")):
        sym = fp.stem
        try:
            df = pd.read_parquet(fp)
            if "date" in df.columns:
                df = df.set_index("date")
            df.index = pd.to_datetime(df.index)
            df = df[(df.index >= start) & (df.index <= end)]
            if df.empty:
                continue
            if "close" in df.columns:
                close_data[sym] = df["close"]
            if "volume" in df.columns:
                volume_data[sym] = df["volume"]
        except Exception:
            pass
    if not close_data:
        return pd.DataFrame(), pd.DataFrame()
    close_df = pd.DataFrame(close_data)
    volume_df = (
        pd.DataFrame(volume_data) if volume_data else pd.DataFrame(index=close_df.index)
    )
    return close_df, volume_df


def generate_report(results, output_path=None):
    if output_path is None:
        output_path = str(_PROJECT_ROOT / "docs" / "research" / "etf_beta_ic_real.md")
    lines = [
        "# ETF Beta Score \u2014 Walk-Forward IC \u8bc4\u4f30 (\u771f\u5b9e\u6570\u636e)",
        "",
        f"> Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "> Mode: REAL data (OHLCV from data_cache/stocks/)",
        "> Horizon: 20d | IS: 2023-2025 | OOS: 2026",
        "",
        "## 1. Summary",
        "",
        "| Pool | Factor | IC Mean | IC IR | IS IC | OOS IC | Win Rate | N Dates |",
        "|------|--------|---------|-------|-------|--------|----------|---------|",
    ]
    for pool, factor_results in results.items():
        if factor_results.get("status") == "no_data":
            lines.append(
                f"| {pool} | N/A | \u2014 | \u2014 | \u2014 | \u2014 | \u2014 | \u2014 |"
            )
            continue
        for name, ic in factor_results.items():
            if ic.get("status") == "no_data":
                continue
            lines.append(
                f"| {pool} | {name} | {ic['ic_mean']:+.4f} | {ic['ic_ir']:+.2f} | {ic['is_ic_mean']:+.4f} | {ic['oos_ic_mean']:+.4f} | {ic['ic_win_rate']:.1%} | {ic['n_dates']} |"
            )
    lines.extend(
        [
            "",
            "## 2. \u53d1\u5e03\u5efa\u8bae",
            "",
            "Re-evaluated with real data.",
            "",
            "---",
            f"*Generated at {datetime.now().isoformat()}*",
        ]
    )
    report = "\n".join(lines)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        f.write(report)
    print(f"Report: {output_path}")
    return output_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--pools", nargs="+", default=["hs300", "csi500"])
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()
    results = {}
    for pool in args.pools:
        print("=" * 60)
        print(f"Pool: {pool}")
        print("=" * 60)
        close, volume = load_pool_data(pool, "2023-01-01", "2026-06-30")
        if close.empty:
            print("  No data")
            results[pool] = {"status": "no_data"}
            continue
        print(f"  Stocks: {len(close.columns)}, Dates: {len(close)}")
        fwd_ret = np.log(close / close.shift(1))
        factors = {
            "E1_baseline": compute_e1_baseline(close),
            "etf_beta_score": compute_etf_beta_score(close, volume),
            "etf_alpha_layer": compute_etf_alpha_layer(close),
            "etf_composite": compute_etf_composite(close, volume),
        }
        pool_results = {}
        for name, factor_df in factors.items():
            if factor_df.empty:
                continue
            ic = compute_rank_ic(factor_df, fwd_ret, horizon=args.horizon)
            print(
                f"  {name}: IC={ic.get('ic_mean', np.nan):+.4f} IS={ic.get('is_ic_mean', np.nan):+.4f} OOS={ic.get('oos_ic_mean', np.nan):+.4f} n={ic.get('n_dates', 0)}"
            )
            pool_results[name] = ic
        results[pool] = pool_results
    generate_report(results, args.output)
