"""P1.3 交叉切片：市值×波动率二维条件的因子IC分析

构建 market_cap_q5 和 vol_60d_q5 的2D交叉掩码，
计算每个 (cap_quantile, vol_quantile) 组合下各因子的截面IC。

用法:
  uv run python3 scripts/cond_fundamental/cross_slice_analyze.py

输出:
  scripts/cond_fundamental/output/cross_slice_ic.csv (汇总表)
  scripts/cond_fundamental/output/cross_slice_heatmaps.md (IC热力图)
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/cond_ic"))

from analysis_v2.core import FactorCache
from slicers import build_market_cap_slicer, build_volatility_slicer

# 关键财务因子验证列表
KEY_FACTORS = [
    "roa1","roa2","yoy_op_q","grossprofit","gross_profitability",
    "f_score","delta_roe","maximum_margin",
    "yoy_eps","pb_ratio","pe_ratio","debt_asset_ratio","sue",
    "current_ratio","yoy_ocfps","accrual","m_score","cash_to_current_liability"
]

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default=None,
                        help="输出 CSV 路径 (默认: output/cross_slice_ic.csv)")
    parser.add_argument("--start", type=str, default="2024-01-01",
                        help="开始日期")
    parser.add_argument("--end", type=str, default="2026-07-01",
                        help="结束日期")
    args = parser.parse_args()
    
    t0 = time.time()
    cache = FactorCache()
    start, end = args.start, args.end

    # 检查因子可用性
    avail = set(cache.list_available(start, end))
    factors = [f for f in KEY_FACTORS if f in avail]
    print(f"因子可用: {len(factors)}/{len(KEY_FACTORS)}")

    # 加载行情面板
    ohlcv = cache.load_market_panel(start, end)
    close = ohlcv["close"]
    returns = close.pct_change().shift(-1)

    # 构建2个切片器
    print("构建 market_cap_q5 + vol_60d_q5...")
    cap_slicer = build_market_cap_slicer(cache, start, end)
    vol_slicer = build_volatility_slicer(cache, start, end)
    cap_masks = cap_slicer.slice_panel()
    vol_masks = vol_slicer.slice_panel()
    labels = [f"Q{i}" for i in range(1,6)]
    print(f"  cap: {len(cap_masks)}, vol: {len(vol_masks)}")

    # 创建2D掩码：cap_Q{i} & vol_Q{j}
    results = []
    for fi, fname in enumerate(factors):
        f_panel = cache.get(fname, start, end)
        if f_panel is None or (isinstance(f_panel, pd.DataFrame) and f_panel.empty):
            continue
        if isinstance(f_panel, dict):
            f_panel = f_panel.get(fname, pd.DataFrame())
        if not isinstance(f_panel, pd.DataFrame) or f_panel.empty:
            continue

        common_dates = f_panel.index.intersection(returns.index)
        common_syms = f_panel.columns.intersection(returns.columns)
        f_panel = f_panel.loc[common_dates, common_syms]
        r_panel = returns.loc[common_dates, common_syms]

        # 1D: 市值
        ic_1d_cap = {}
        for li in labels:
            m = cap_masks[li].reindex(index=common_dates, columns=common_syms, fill_value=False)
            ics = []
            for dt in f_panel.index:
                sel = m.loc[dt] & f_panel.loc[dt].notna()
                if sel.sum() < 10: continue
                ic = stats.spearmanr(f_panel.loc[dt, sel], r_panel.loc[dt, sel])[0]
                if not np.isnan(ic): ics.append(ic)
            ic_1d_cap[li] = (np.mean(ics), np.std(ics)) if len(ics) > 10 else (np.nan, np.nan)

        # 1D: 波动率
        ic_1d_vol = {}
        for li in labels:
            m = vol_masks[li].reindex(index=common_dates, columns=common_syms, fill_value=False)
            ics = []
            for dt in f_panel.index:
                sel = m.loc[dt] & f_panel.loc[dt].notna()
                if sel.sum() < 10: continue
                ic = stats.spearmanr(f_panel.loc[dt, sel], r_panel.loc[dt, sel])[0]
                if not np.isnan(ic): ics.append(ic)
            ic_1d_vol[li] = (np.mean(ics), np.std(ics)) if len(ics) > 10 else (np.nan, np.nan)

        # 2D: cap × vol
        for li_cap in labels:
            for li_vol in labels:
                m = cap_masks[li_cap] & vol_masks[li_vol]
                m = m.reindex(index=common_dates, columns=common_syms, fill_value=False)
                ics = []
                for dt in f_panel.index:
                    sel = m.loc[dt] & f_panel.loc[dt].notna()
                    if sel.sum() < 10: continue
                    ic = stats.spearmanr(f_panel.loc[dt, sel], r_panel.loc[dt, sel])[0]
                    if not np.isnan(ic): ics.append(ic)
                ic_mean = np.mean(ics) if len(ics) > 10 else np.nan
                ic_std = np.std(ics) if len(ics) > 10 else np.nan
                
                # 对比1D
                cap_1d_mean, _ = ic_1d_cap.get(li_cap, (np.nan, np.nan))
                vol_1d_mean, _ = ic_1d_vol.get(li_vol, (np.nan, np.nan))
                max_1d = max(cap_1d_mean, vol_1d_mean) if not np.isnan(cap_1d_mean + vol_1d_mean) else np.nan
                lift = ic_mean - max_1d if not np.isnan(ic_mean + max_1d) else np.nan
                
                results.append({
                    "factor": fname, "cap_q": li_cap, "vol_q": li_vol,
                    "ic_2d": ic_mean, "ic_2d_std": ic_std, "n_dates": len(ics),
                    "ic_cap_1d": cap_1d_mean, "ic_vol_1d": vol_1d_mean,
                    "lift_vs_max_1d": lift
                })
        if (fi+1) % 3 == 0:
            print(f"  [{fi+1}/{len(factors)}] {fname} done ({time.time()-t0:.0f}s)")

    df = pd.DataFrame(results)
    out_dir = ROOT / "scripts/cond_fundamental/output"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = Path(args.out) if args.out else out_dir / "cross_slice_ic.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n[OK] saved {csv_path} ({len(df)} rows, {time.time()-t0:.0f}s)")

    # 打印Top 15 2D信号
    top = df.dropna(subset=["ic_2d"]).copy()
    top["abs_ic"] = top["ic_2d"].abs()
    if len(top) > 0:
        top = top.sort_values("abs_ic", ascending=False)
        print("\n===== Top 15 交叉切片信号 =====")
        for _, r in top.head(15).iterrows():
            lift_s = f"lift={r['lift_vs_max_1d']:+.4f}" if not np.isnan(r.get("lift_vs_max_1d", np.nan)) else ""
            print(f"  {r['factor'][:22]:<22} cap={r['cap_q']} vol={r['vol_q']}  "
                  f"ic_2d={r['ic_2d']:+.4f}  "
                  f"(1D: cap={r['ic_cap_1d']:+.4f} vol={r['ic_vol_1d']:+.4f})  "
                  f"{lift_s}")

if __name__ == "__main__":
    main()
