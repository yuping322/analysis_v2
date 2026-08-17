"""
W 底形态因子的截面 IC 评估

直接基于已有日线数据计算 4 个核心因子，每日横截面 IC。

计算方式:
  - 加载 CSI500 + HS300 成分股的日线数据
  - 每天为每只股票计算 4 个 W-pattern 因子
  - 加载指数日线 → 计算大盘 10d 涨幅作 control factor
  - 每日 fwd_20d = close[t+20] / open[t+1] - 1
  - IC = pearson/秩相关 (factor, fwd_20d) 每日横截面
  - ICIR = mean(IC) / std(IC)
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

START = "2020-01-01"
END = "2026-06-30"
REBAL_FREQ = 5  # 每 5 个交易日取一次截面（避免相邻日自相关）


def compute_w_factors(df: pd.DataFrame) -> pd.DataFrame:
    """对单只股票的 K 线计算 4 个 W-pattern 因子。"""
    df = df.sort_index()
    out = pd.DataFrame(index=df.index)
    high, low, close = df["high"], df["low"], df["close"]
    out["range_compress_60"] = (
        -(high.rolling(60).max() - low.rolling(60).min()) / close.rolling(60).median()
    )
    vol_s = close.pct_change().rolling(5).std()
    vol_l = close.pct_change().rolling(60).std()
    out["vol_expand_5_60"] = (vol_s / vol_l).clip(0, 2) / 2.0
    llv_30 = low.rolling(30).min()
    prev_llv_30 = llv_30.shift(30)
    out["double_bottom"] = -(llv_30 - prev_llv_30) / prev_llv_30.replace(0, np.nan)
    out["pullback_breakout"] = close / high.rolling(60).max() - 1
    return out


def main():
    t0 = time.time()
    from analysis_v2.data.context import DataSourceContext

    ds = DataSourceContext.get_data_source()

    # Get pool
    print("[*] Resolving pool...")
    try:
        syms_hs300 = ds.get_index_components("000300.SH", "2024-12-31")
    except Exception as e:
        print(f"HS300 fail: {e}")
        syms_hs300 = []
    try:
        syms_zz500 = ds.get_index_components("000905.SH", "2024-12-31")
    except Exception as e:
        print(f"CSI500 fail: {e}")
        syms_zz500 = []
    syms = sorted(set(syms_hs300) | set(syms_zz500))
    print(
        f"  Pool: {len(syms)} symbols ({len(syms_hs300)} HS300 + {len(syms_zz500)} CSI500)"
    )

    # Load index for control factor (from parquet directly)
    print("[*] Loading CSI500 index for control factor...")
    idx_parts = sorted(Path("data_cache/market_data/daily/index_daily").iterdir())
    idx_dfs = []
    for p in idx_parts:
        df = pd.read_parquet(p)
        df = df[df["index_code"] == "000905.SH"]
        if not df.empty:
            idx_dfs.append(df)
    if idx_dfs:
        idx_df = pd.concat(idx_dfs, ignore_index=True)
        idx_df["date"] = pd.to_datetime(idx_df["date"])
        idx_df = idx_df.sort_values("date").set_index("date")
        # Filter range
        idx_df = idx_df.loc[START:END]
        idx_df["idx_ret_10d"] = idx_df["close"].pct_change(10)
        idx_df["idx_ret_20d"] = idx_df["close"].pct_change(20)
        idx_df["idx_vol_5d"] = idx_df["close"].pct_change().rolling(5).std()
        idx_df["idx_vol_20d"] = idx_df["close"].pct_change().rolling(20).std()
        idx_df["idx_vol_ratio"] = idx_df["idx_vol_5d"] / idx_df["idx_vol_20d"]
    else:
        idx_df = pd.DataFrame()
    print(f"  Index: {len(idx_df)} rows")

    # Batch fetch all stocks
    print(f"[*] Fetching {len(syms)} stocks ({START} ~ {END})...")
    t1 = time.time()
    df_dict = ds.get_stock_daily(syms, start_date=START, end_date=END)
    print(f"  Fetch done in {time.time() - t1:.0f}s, got {len(df_dict)} stocks")

    # Process each stock
    print("[*] Computing factors for each stock...")
    all_factors = []  # list of (date, symbol, factor1, ..., factor4)
    t1 = time.time()
    n_done = 0
    for sym, df in df_dict.items():
        if df is None or df.empty or len(df) < 100:
            continue
        df = df.sort_index()
        f = compute_w_factors(df)
        if f.empty:
            continue
        f["symbol"] = sym
        f = f.dropna()
        if len(f) < 30:
            continue
        all_factors.append(f)
        n_done += 1
        if n_done % 100 == 0:
            print(f"  .. {n_done} stocks, {time.time() - t1:.0f}s")
    print(f"  {n_done} stocks in {time.time() - t1:.0f}s")

    panel = pd.concat(all_factors)
    panel = panel.sort_index()
    print(
        f"[*] Panel: {panel.shape}, {panel.index.min().date()} ~ {panel.index.max().date()}"
    )

    # Compute fwd_20d return for each stock
    print("[*] Computing fwd_20d returns...")
    fwd_20_data = []
    for sym, df in df_dict.items():
        if df is None or df.empty or sym not in panel["symbol"].unique():
            continue
        df = df.sort_index()
        df = df[["open", "close"]].copy()
        # fwd_20d: use close[t+20] / open[t+1] - 1
        # But we have EOD price, so: t+1 open = df['open'].shift(-1), t+20 close = df['close'].shift(-20)
        fwd = df["close"].shift(-20) / df["open"].shift(-1) - 1
        fwd.name = "fwd_20"
        tmp = pd.DataFrame({"symbol": sym, "fwd_20": fwd.values}, index=df.index)
        fwd_20_data.append(tmp)
    fwd_panel = pd.concat(fwd_20_data)
    print(f"  Fwd panel: {fwd_panel.shape}")

    # Merge via reset_index
    print("  Merging...")
    panel_reset = panel.reset_index()
    if panel_reset.columns[0] != "date":
        panel_reset = panel_reset.rename(columns={panel_reset.columns[0]: "date"})
    fwd_lookup = fwd_panel.reset_index()
    if fwd_lookup.columns[0] != "date":
        fwd_lookup = fwd_lookup.rename(columns={fwd_lookup.columns[0]: "date"})
    panel_reset = panel_reset.merge(fwd_lookup, on=["date", "symbol"], how="left")
    print(f"  Merged: {panel_reset.shape}")

    # Rebalance: only every REBAL_FREQ-th date
    all_dates = sorted(panel_reset["date"].unique())
    sample_dates = all_dates[::REBAL_FREQ]
    panel_reset = panel_reset[panel_reset["date"].isin(sample_dates)]
    print(f"[*] After rebalance: {len(sample_dates)} dates, {len(panel_reset)} rows")

    # Add index features (broadcast by date)
    idx_features = idx_df[["idx_ret_10d", "idx_ret_20d", "idx_vol_ratio"]].copy()
    idx_features = idx_features.reset_index().rename(columns={"index": "date"})
    panel_reset = panel_reset.merge(idx_features, on="date", how="left")

    # Cross-section IC for each factor
    print("\n=== Cross-Section IC for each factor ===")
    factor_cols = [
        "range_compress_60",
        "vol_expand_5_60",
        "double_bottom",
        "pullback_breakout",
    ]
    results = []
    for fac in factor_cols:
        daily_ic = []
        for dt, sub in panel_reset.groupby("date"):
            sub2 = sub.dropna(subset=[fac, "fwd_20"])
            if len(sub2) < 30:
                continue
            # Spearman rank correlation
            corr = sub2[fac].rank().corr(sub2["fwd_20"].rank())
            if pd.notna(corr):
                daily_ic.append({"date": dt, "ic": float(corr)})
        if not daily_ic:
            print(f"  {fac}: NO DATA")
            continue
        ic_df = pd.DataFrame(daily_ic)
        ic_mean = ic_df["ic"].mean()
        ic_std = ic_df["ic"].std()
        icir = ic_mean / ic_std if ic_std > 0 else float("nan")
        # By year
        ic_df["year"] = pd.to_datetime(ic_df["date"]).dt.year
        yearly = ic_df.groupby("year")["ic"].agg(["mean", "count"]).round(4)
        pos_pct = (ic_df["ic"] > 0).mean()
        results.append(
            {
                "factor": fac,
                "ic_mean": ic_mean,
                "ic_std": ic_std,
                "icir": icir,
                "n_days": len(ic_df),
                "pos_pct": pos_pct,
            }
        )
        print(f"\n  {fac}:")
        print(f"    IC mean = {ic_mean:+.4f}, std = {ic_std:.4f}, ICIR = {icir:+.3f}")
        print(f"    Positive days: {pos_pct:.1%}, total days: {len(ic_df)}")
        print("    By year:")
        for yr, row in yearly.iterrows():
            print(f"      {yr}: ic={row['mean']:+.4f} ({int(row['count'])} days)")

    # IC after control for market
    print("\n=== IC after market filter (idx_ret_10d > 0) ===")
    panel_filt = panel_reset[panel_reset["idx_ret_10d"] > 0]
    for fac in factor_cols:
        daily_ic = []
        for dt, sub in panel_filt.groupby("date"):
            sub2 = sub.dropna(subset=[fac, "fwd_20"])
            if len(sub2) < 30:
                continue
            corr = sub2[fac].rank().corr(sub2["fwd_20"].rank())
            if pd.notna(corr):
                daily_ic.append(float(corr))
        if daily_ic:
            print(
                f"  {fac}: IC={np.mean(daily_ic):+.4f}, ICIR={np.mean(daily_ic) / np.std(daily_ic) if np.std(daily_ic) > 0 else 0:+.3f}, n={len(daily_ic)}"
            )

    print(f"\n[*] Total time: {time.time() - t0:.0f}s")
    return results


if __name__ == "__main__":
    main()
