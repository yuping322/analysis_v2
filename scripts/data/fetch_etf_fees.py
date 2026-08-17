#!/usr/bin/env python3
"""
批量获取 ETF 真实费率数据（管理费+托管费）
从 AKShare fund_fee_em 获取，缓存到 data_cache/market_data/meta/etf_fees/

Usage:
    uv run python scripts/data/fetch_etf_fees.py
"""

import glob
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

FEE_CACHE_DIR = "data_cache/market_data/meta/etf_fees"


def load_etf_codes() -> list[str]:
    """加载所有在 hist 数据中有行情的 ETF 代码"""
    hist_dirs = sorted(glob.glob("data_cache/market_data/daily/etf_hist/date=*"))
    if not hist_dirs:
        # Fall back to fund list
        meta_dirs = sorted(
            glob.glob("data_cache/market_data/meta/fund_list/fetch_date=*")
        )
        files = glob.glob(os.path.join(meta_dirs[-1], "*.parquet"))
        df = pd.read_parquet(files[0])
        mask = df["name"].str.contains("ETF|LOF|REIT", na=False)
        for kw in ["联接", "发起式联接"]:
            mask = mask & ~df["name"].str.contains(kw, na=False)
        codes = df[mask]["fund_code"].tolist()
        print(f"从基金列表加载 {len(codes)} 个ETF代码")
        return codes

    # Load from hist data
    c = pd.read_parquet(os.path.join(hist_dirs[0], "data.parquet"))
    codes = sorted(c["etf_code"].unique())
    print(f"从行情数据加载 {len(codes)} 个ETF代码")
    return codes


def parse_fee_string(s: str) -> float:
    """解析费率字符串，如 '0.15%（每年）' → 0.15"""
    if not isinstance(s, str):
        return 0.0
    s = s.strip()
    # Remove common suffixes
    s = s.replace("（每年）", "").replace("(每年)", "")
    s = s.replace("每年", "").replace("年化", "")
    s = s.replace("%", "").strip()
    try:
        return float(s)
    except (ValueError, TypeError):
        return 0.0


def fetch_fees(code: str) -> dict | None:
    """获取单只 ETF 的费率"""
    import akshare as ak

    try:
        code_clean = code.split(".", maxsplit=1)[0]
        df = ak.fund_fee_em(symbol=code_clean, indicator="运作费用")
        if df is None or df.empty:
            return None
        mgmt_fee = parse_fee_string(df.iloc[0, 1]) if len(df.columns) > 1 else 0.0
        cust_fee = parse_fee_string(df.iloc[0, 3]) if len(df.columns) > 3 else 0.0
        return {
            "fund_code": code,
            "management_fee": mgmt_fee,
            "custodian_fee": cust_fee,
        }
    except Exception as e:
        return None


def main():
    os.makedirs(FEE_CACHE_DIR, exist_ok=True)

    codes = load_etf_codes()

    # Load existing cache
    cache_path = os.path.join(FEE_CACHE_DIR, "etf_fees.parquet")
    done_codes = set()
    if os.path.exists(cache_path):
        existing = pd.read_parquet(cache_path)
        done_codes = set(existing["fund_code"].tolist())
        print(f"已有缓存: {len(done_codes)} 只ETF")

    to_fetch = [c for c in codes if c not in done_codes]
    print(f"需要获取: {len(to_fetch)} 只ETF")

    results = []
    batch_size = 50
    start_time = time.time()

    for i, code in enumerate(to_fetch):
        result = fetch_fees(code)
        if result:
            results.append(result)

        if (i + 1) % 10 == 0:
            elapsed = time.time() - start_time
            rate = (i + 1) / elapsed if elapsed > 0 else 0
            print(f"  [{i + 1}/{len(to_fetch)}] 完成, {rate:.1f} 只/秒")

        if (i + 1) % batch_size == 0 and results:
            # Periodic save
            df_new = pd.DataFrame(results)
            if os.path.exists(cache_path):
                df_old = pd.read_parquet(cache_path)
                df_all = pd.concat([df_old, df_new], ignore_index=True).drop_duplicates(
                    subset=["fund_code"]
                )
            else:
                df_all = pd.DataFrame(results)
            df_all.to_parquet(cache_path, index=False)
            print(f"  ✓ 已保存 {len(df_all)} 条")
            results = []

    # Final save
    if results:
        df_new = pd.DataFrame(results)
        if os.path.exists(cache_path):
            df_old = pd.read_parquet(cache_path)
            df_all = pd.concat([df_old, df_new], ignore_index=True).drop_duplicates(
                subset=["fund_code"]
            )
        else:
            df_all = pd.DataFrame(results)
        df_all.to_parquet(cache_path, index=False)
        print(f"  ✓ 最终保存 {len(df_all)} 条")

    # Load and print summary
    if os.path.exists(cache_path):
        final_df = pd.read_parquet(cache_path)
        print(f"\n共 {len(final_df)} 只ETF有费率数据")
        print("管理费分布:")
        print(final_df["management_fee"].describe())
        print("\n托管费分布:")
        print(final_df["custodian_fee"].describe())
        print("\n总费率分布:")
        print((final_df["management_fee"] + final_df["custodian_fee"]).describe())

    print(f"\n耗时: {time.time() - start_time:.0f}秒")


if __name__ == "__main__":
    main()
