"""交叉切片扩展：4组2D条件分析

组合: market_cap×turnover, pb×vol, market_cap×pb, vol×turnover
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/cond_ic"))

from analysis_v2.core import FactorCache
from slicers import (build_market_cap_slicer, build_volatility_slicer,
                     build_turnover_slicer, build_pb_slicer)

# 关键因子
KEY_FACTORS = ["roa1","roa2","yoy_op_q","grossprofit","f_score","delta_roe",
    "maximum_margin","yoy_eps","pb_ratio","pe_ratio","debt_asset_ratio","sue",
    "current_ratio","yoy_ocfps","accrual","m_score","cash_to_current_liability"]

# 维度对
PAIRS = [
    ("market_cap_q5", "turn_30d_q5"),
    ("pb_q5", "vol_60d_q5"),
    ("market_cap_q5", "pb_q5"),
    ("vol_60d_q5", "turn_30d_q5"),
]

BUILDERS = {
    "market_cap_q5": build_market_cap_slicer,
    "vol_60d_q5": build_volatility_slicer,
    "turn_30d_q5": build_turnover_slicer,
    "pb_q5": build_pb_slicer,
}

def _ics(factor_panel, returns_panel, mask_df) -> tuple:
    """compute daily IC series"""
    ics = []
    for dt in factor_panel.index:
        sel = mask_df.loc[dt] & factor_panel.loc[dt].notna()
        if sel.sum() < 10: continue
        ic = stats.spearmanr(factor_panel.loc[dt, sel], returns_panel.loc[dt, sel])[0]
        if not np.isnan(ic): ics.append(ic)
    return ics

def main():
    t0 = time.time()
    cache = FactorCache()
    start, end = "2024-01-01", "2026-07-01"
    avail = set(cache.list_available(start, end))
    factors = [f for f in KEY_FACTORS if f in avail]

    # Load market panel
    ohlcv = cache.load_market_panel(start, end)
    close = ohlcv["close"]
    returns = close.pct_change().shift(-1)
    common_dates_all = returns.index  # will refine per factor

    # Build all 4 slicers once
    print("Building 4 slicers...")
    slicers = {}
    for name, builder in BUILDERS.items():
        s = builder(cache, start, end)
        if s is not None:
            masks = s.slice_panel()
            slicers[name] = masks
            print(f"  {name}: {len(masks)} slices")

    labels = ["Q1","Q2","Q3","Q4","Q5"]
    results = []

    for fi, fname in enumerate(factors):
        fp = cache.get(fname, start, end)
        if isinstance(fp, dict):
            fp = fp.get(fname, pd.DataFrame())
        if not isinstance(fp, pd.DataFrame) or fp.empty:
            continue
        common_dates = fp.index.intersection(returns.index)
        common_syms = fp.columns.intersection(returns.columns)
        f = fp.loc[common_dates, common_syms]
        r = returns.loc[common_dates, common_syms]

        for name_a, name_b in PAIRS:
            ma = slicers[name_a]
            mb = slicers[name_b]
            for la in labels:
                if la not in ma: continue
                for lb in labels:
                    if lb not in mb: continue
                    m = ma[la] & mb[lb]
                    m = m.reindex(index=common_dates, columns=common_syms, fill_value=False)
                    ics = _ics(f, r, m)
                    if len(ics) < 10:
                        continue
                    ic_mean = float(np.mean(ics))
                    ic_std = float(np.std(ics, ddof=1)) if len(ics) > 1 else 0.0
                    ic_ir = ic_mean / ic_std if ic_std > 1e-10 else 0.0
                    results.append({
                        "factor": fname, "dim_a": name_a, "slice_a": la,
                        "dim_b": name_b, "slice_b": lb,
                        "ic_2d": ic_mean, "ic_ir": ic_ir, "n_dates": len(ics),
                    })
        if (fi+1) % 4 == 0:
            print(f"  [{fi+1}/{len(factors)}] {fname} ({time.time()-t0:.0f}s)")

    df = pd.DataFrame(results)
    csv_path = ROOT / "scripts/cond_fundamental/output" / "cross_slice_extended.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n[OK] {csv_path} ({len(df)} rows, {time.time()-t0:.0f}s)")

    # Top 15
    top = df.dropna(subset=["ic_2d"]).copy()
    top["abs_ic"] = top["ic_2d"].abs()
    top = top.sort_values("abs_ic", ascending=False)
    print("\n===== Top 15 扩展交叉信号 =====")
    for _, r in top.head(15).iterrows():
        print(f"  {r['factor'][:20]:<20} {r['dim_a'][:15]:<15} {r['slice_a']} × "
              f"{r['dim_b'][:15]:<15} {r['slice_b']}  ic={r['ic_2d']:+.4f} ir={r['ic_ir']:+.2f}")

if __name__ == "__main__":
    main()
