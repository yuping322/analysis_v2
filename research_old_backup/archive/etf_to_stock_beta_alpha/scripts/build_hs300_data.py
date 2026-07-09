#!/usr/bin/env python3
"""预获取 HS300 历史成分股 + 行业分类，保存到缓存文件。

运行方式:
  python research/etf_to_stock_beta_alpha/scripts/build_hs300_data.py

输出:
  output/etf_to_stock_beta_alpha_v4_final/hs300_data.pkl
    — hs300_history: {调仓日期: [成分股]}
    — industry_to_symbols: {行业: [股票]}
"""
import logging, pickle, time, warnings
from pathlib import Path
import pandas as pd

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING)

OUT = Path("output/etf_to_stock_beta_alpha_v4_final")
OUT.mkdir(parents=True, exist_ok=True)

REBALANCE_DATES = [
    "2020-06-01", "2020-12-01",
    "2021-06-01", "2021-12-01",
    "2022-06-01", "2022-12-01",
    "2023-06-01", "2023-12-01",
    "2024-06-03", "2024-12-02",
    "2025-12-01",
]

def main():
    t0 = time.time()
    from analysis_v2.data.tushare_adapter import TushareDataSource
    
    # ── Step 1: HS300 历史成分股 ──
    print(f"[1/3] Building HS300 historical constituents ({len(REBALANCE_DATES)} periods)...")
    ds = TushareDataSource()
    hs300_history = {}
    for i, date in enumerate(REBALANCE_DATES):
        syms = ds.get_index_components("000300.SH", date)
        if syms and len(syms) > 0:
            normalized = []
            for s in syms:
                s = s.upper()
                parts = s.split(".")
                if len(parts) == 2:
                    if parts[0].startswith("6"):
                        normalized.append(f"{parts[0]}.SH")
                    else:
                        normalized.append(f"{parts[0]}.SZ")
                else:
                    normalized.append(s)
            hs300_history[date] = sorted(set(normalized))
            print(f"  {date}: {len(hs300_history[date])} stocks")
        else:
            print(f"  {date}: EMPTY")
        if i < len(REBALANCE_DATES) - 1:
            time.sleep(0.6)  # Tushare rate limit
    
    all_symbols = set()
    for syms in hs300_history.values():
        all_symbols.update(syms)
    print(f"  Unique stocks ever in HS300: {len(all_symbols)} [{time.time()-t0:.0f}s]")
    
    # ── Step 2: 行业分类 ──
    print(f"\n[2/3] Building industry map...")
    
    # 尝试加载现有缓存
    existing_ind = {}
    try:
        existing = pd.read_parquet("data_cache/temp/hs300_industry.parquet")
        col = "industry_l1" if "industry_l1" in existing.columns else "industry"
        for _, row in existing.iterrows():
            if pd.notna(row[col]):
                existing_ind[row["symbol"].upper()] = row[col]
        print(f"  Existing cache: {len(existing_ind)} stocks")
    except Exception:
        print(f"  No existing cache")
    
    # 获取缺失的股票行业数据
    missing = sorted(s for s in all_symbols if s not in existing_ind)
    print(f"  Need industry data for {len(missing)} stocks ({len(existing_ind)} cached)")
    
    symbol_industry = dict(existing_ind)
    if missing:
        for i in range(0, len(missing), 30):
            batch = missing[i:i+30]
            try:
                df = ds.get_industry_classification(batch)
                time.sleep(0.5)  # Rate limit
                if df is not None and not df.empty:
                    col2 = "industry_l1" if "industry_l1" in df.columns else "industry"
                    for _, row in df.iterrows():
                        sym = row["symbol"].upper()
                        if pd.notna(row.get(col2)):
                            symbol_industry[sym] = row[col2]
            except Exception as e:
                print(f"  Warning: batch {i//30+1} failed: {e}")
            if (i//30+1) % 5 == 0:
                print(f"  Progress: {min(i+30, len(missing))}/{len(missing)} [{time.time()-t0:.0f}s]")
    
    print(f"  Total industry-mapped stocks: {len(symbol_industry)}")
    
    industry_to_symbols = {}
    for sym, ind in symbol_industry.items():
        if pd.notna(ind) and str(ind) != "nan":
            industry_to_symbols.setdefault(str(ind), []).append(sym)
    
    print(f"  Industries: {len(industry_to_symbols)}")
    
    # ── Step 3: 缓存到文件 ──
    print(f"\n[3/3] Saving cache...")
    data = {
        "hs300_history": hs300_history,
        "industry_to_symbols": industry_to_symbols,
        "symbol_industry": symbol_industry,
        "all_symbols": sorted(all_symbols),
    }
    with open(OUT / "hs300_data.pkl", "wb") as f:
        pickle.dump(data, f)
    
    # 同时也保存 CSV 方便查看
    pd.DataFrame([
        {"period": k, "n_stocks": len(v)} for k, v in hs300_history.items()
    ]).to_csv(OUT / "hs300_periods.csv", index=False)
    
    print(f"  Saved: {OUT / 'hs300_data.pkl'}")
    print(f"  Total time: {time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
