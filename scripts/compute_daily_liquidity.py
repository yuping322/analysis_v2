#!/usr/bin/env python3
"""Compute average daily turnover (万元) from daily hist for all ETF codes.

Output: data_cache/market_data/daily/etf_hist_liquidity.parquet
  Columns: etf_code, adv_wan_daily (万元), avg_volume, avg_close
"""

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DATA_DIR = "data_cache/market_data/daily/etf_hist"
OUTPUT = "data_cache/market_data/daily/etf_hist_liquidity.parquet"


def main():
    print(f"Scanning daily hist partitions in {DATA_DIR}...")

    # Read all daily hist data
    daily_files = sorted(
        [
            os.path.join(DATA_DIR, d, "data.parquet")
            for d in os.listdir(DATA_DIR)
            if d.startswith("date=") and os.path.isdir(os.path.join(DATA_DIR, d))
        ]
    )
    print(f"Found {len(daily_files)} date partitions")

    # Read and concatenate all files (only needed columns)
    dfs = []
    for f in daily_files:
        try:
            df = pd.read_parquet(f, columns=["etf_code", "volume", "close"])
            dfs.append(df)
        except Exception as e:
            print(f"  Error reading {f}: {e}")

    if not dfs:
        print("No data found!")
        return

    all_df = pd.concat(dfs, ignore_index=True)
    print(f"Total rows: {len(all_df)}")
    print(f"Unique codes: {all_df['etf_code'].nunique()}")

    # Compute daily turnover = volume * close (元)
    all_df["amount"] = all_df["volume"] * all_df["close"]

    # Group by ETF code and compute averages
    liquidity = (
        all_df.groupby("etf_code")
        .agg(
            adv_wan_daily=("amount", "mean"),  # 日均成交额（元）
            avg_volume=("volume", "mean"),
            avg_close=("close", "mean"),
            n_days=("amount", "count"),
        )
        .reset_index()
    )

    # Convert to 万元
    liquidity["adv_wan_daily"] = liquidity["adv_wan_daily"] / 10000

    # Load existing spot data for comparison
    spot_path = "data_cache/market_data/meta/etf_spot/etf_spot.parquet"
    if os.path.exists(spot_path):
        spot = pd.read_parquet(spot_path)
        spot["code"] = spot["代码"].astype(str).str[:6].str.zfill(6)
        spot["adv_wan_spot"] = (
            pd.to_numeric(spot["成交额"], errors="coerce").fillna(0) / 10000
        )
        spot_lookup = spot.set_index("code")["adv_wan_spot"].to_dict()
        liquidity["adv_wan_spot"] = liquidity["etf_code"].map(
            lambda c: spot_lookup.get(c[:6], 0)
        )

        # Compare
        zero_spot = liquidity[liquidity["adv_wan_spot"] == 0]
        print(
            f"\nCodes with spot=0 but daily_hist>0: {len(zero_spot[zero_spot['adv_wan_daily'] > 0])}"
        )

        # Show some examples
        examples = (
            zero_spot[zero_spot["adv_wan_daily"] > 100]
            .sort_values("adv_wan_daily", ascending=False)
            .head(10)
        )
        print("Top 10 by daily hist liquidity (where spot=0):")
        for _, r in examples.iterrows():
            print(
                f"  {r['etf_code']}: daily_hist adv={r['adv_wan_daily']:.0f}万, spot={r['adv_wan_spot']:.0f}万, {r['n_days']} days"
            )

    # Save
    liquidity.to_parquet(OUTPUT, index=False)
    print(f"\nSaved to {OUTPUT}")
    print(f"Total ETF codes with daily hist liquidity: {len(liquidity)}")
    print(f"  With adv_wan_daily > 0: {(liquidity['adv_wan_daily'] > 0).sum()}")
    print(
        f"  SH 511xxx bond ETFs: {liquidity[liquidity['etf_code'].str.startswith('511')].shape[0]}"
    )


if __name__ == "__main__":
    main()
