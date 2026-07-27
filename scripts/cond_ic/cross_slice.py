"""2D 交叉切片 IC 分析。

合并自原 cond_ic/cross_slice_analyze.py (1 组: cap×vol)
      + cond_ic/cross_slice_extended.py (4 组: cap×turn, pb×vol, cap×pb, vol×turn)

模式:
  --mode analyze   1 组 (cap×vol) + 1D 对比 + lift 计算
  --mode extended  4 组 (cap×turn, pb×vol, cap×pb, vol×turn), 2D-only
  --mode both      跑两组 (默认)

用法:
  uv run python3 scripts/cond_ic/cross_slice.py --mode extended
  uv run python3 scripts/cond_ic/cross_slice.py --mode analyze --start 2025-01-01
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

# _common 自身负责 sys.path bootstrap, 这里直接 import 即可
from _common import compute_ic_series
from slicers import (
    build_market_cap_slicer,
    build_pb_slicer,
    build_turnover_slicer,
    build_volatility_slicer,
)

from analysis_v2.core import FactorCache

# ============== 关键财务因子 ==============
KEY_FACTORS = [
    "roa1",
    "roa2",
    "yoy_op_q",
    "grossprofit",
    "gross_profitability",
    "f_score",
    "delta_roe",
    "maximum_margin",
    "yoy_eps",
    "pb_ratio",
    "pe_ratio",
    "debt_asset_ratio",
    "sue",
    "current_ratio",
    "yoy_ocfps",
    "accrual",
    "m_score",
    "cash_to_current_liability",
]

# 切片维度对 (extended 模式)
PAIRS_EXTENDED = [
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

LABELS = ["Q1", "Q2", "Q3", "Q4", "Q5"]


# ============== mode=analyze (cap×vol + 1D lift) ==============
def run_analyze(args, cache: FactorCache, t0: float) -> pd.DataFrame:
    """1 组 2D: market_cap × vol_60d, 同时算 1D IC 和 lift。"""
    start, end = args.start, args.end
    avail = set(cache.list_available(start, end))
    factors = [f for f in KEY_FACTORS if f in avail]
    print(f"[analyze] 因子可用: {len(factors)}/{len(KEY_FACTORS)}")

    ohlcv = cache.load_market_panel(start, end)
    returns = ohlcv["close"].pct_change().shift(-1)

    print("[analyze] 构建 cap / vol slicers ...")
    cap_masks = build_market_cap_slicer(cache, start, end).slice_panel()
    vol_masks = build_volatility_slicer(cache, start, end).slice_panel()

    results = []
    for fi, fname in enumerate(factors):
        f_panel = cache.get(fname, start, end)
        if isinstance(f_panel, dict):
            f_panel = f_panel.get(fname, pd.DataFrame())
        if not isinstance(f_panel, pd.DataFrame) or f_panel.empty:
            continue

        common_dates = f_panel.index.intersection(returns.index)
        common_syms = f_panel.columns.intersection(returns.columns)
        f_p = f_panel.loc[common_dates, common_syms]
        r_p = returns.loc[common_dates, common_syms]

        # 1D cap & 1D vol
        ic_1d_cap = {
            li: _safe_1d(
                cap_masks[li].reindex(common_dates, common_syms, fill_value=False),
                f_p,
                r_p,
            )
            for li in LABELS
        }
        ic_1d_vol = {
            li: _safe_1d(
                vol_masks[li].reindex(common_dates, common_syms, fill_value=False),
                f_p,
                r_p,
            )
            for li in LABELS
        }

        for li_cap in LABELS:
            for li_vol in LABELS:
                mask = (cap_masks[li_cap] & vol_masks[li_vol]).reindex(
                    common_dates, common_syms, fill_value=False
                )
                ics = compute_ic_series(f_p, r_p, mask, min_n=10)
                ics = ics[~np.isnan(ics)]
                if len(ics) < 10:
                    continue
                ic_mean = float(np.mean(ics))
                ic_std = float(np.std(ics, ddof=1)) if len(ics) > 1 else 0.0
                cap_1d, _ = ic_1d_cap[li_cap]
                vol_1d, _ = ic_1d_vol[li_vol]
                max_1d = (
                    max(cap_1d, vol_1d) if not np.isnan(cap_1d + vol_1d) else np.nan
                )
                lift = ic_mean - max_1d if not np.isnan(ic_mean + max_1d) else np.nan
                results.append(
                    {
                        "factor": fname,
                        "cap_q": li_cap,
                        "vol_q": li_vol,
                        "ic_2d": ic_mean,
                        "ic_2d_std": ic_std,
                        "n_dates": len(ics),
                        "ic_cap_1d": cap_1d,
                        "ic_vol_1d": vol_1d,
                        "lift_vs_max_1d": lift,
                    }
                )
        if (fi + 1) % 3 == 0:
            print(f"  [{fi + 1}/{len(factors)}] {fname} ({time.time() - t0:.0f}s)")

    return pd.DataFrame(results)


# ============== mode=extended (4 组 2D) ==============
def run_extended(args, cache: FactorCache, t0: float) -> pd.DataFrame:
    """4 组 2D: cap×turn, pb×vol, cap×pb, vol×turn。只算 2D IC。"""
    start, end = args.start, args.end
    avail = set(cache.list_available(start, end))
    factors = [f for f in KEY_FACTORS if f in avail]
    print(f"[extended] 因子可用: {len(factors)}/{len(KEY_FACTORS)}")

    ohlcv = cache.load_market_panel(start, end)
    returns = ohlcv["close"].pct_change().shift(-1)

    print("[extended] 构建 4 slicers ...")
    slicers: dict[str, dict[str, pd.DataFrame]] = {}
    for name, builder in BUILDERS.items():
        s = builder(cache, start, end)
        if s is not None:
            slicers[name] = s.slice_panel()
            print(f"  {name}: {len(slicers[name])} slices")

    results = []
    for fi, fname in enumerate(factors):
        f_panel = cache.get(fname, start, end)
        if isinstance(f_panel, dict):
            f_panel = f_panel.get(fname, pd.DataFrame())
        if not isinstance(f_panel, pd.DataFrame) or f_panel.empty:
            continue
        common_dates = f_panel.index.intersection(returns.index)
        common_syms = f_panel.columns.intersection(returns.columns)
        f_p = f_panel.loc[common_dates, common_syms]
        r_p = returns.loc[common_dates, common_syms]

        for name_a, name_b in PAIRS_EXTENDED:
            if name_a not in slicers or name_b not in slicers:
                continue
            ma, mb = slicers[name_a], slicers[name_b]
            for la in LABELS:
                if la not in ma:
                    continue
                for lb in LABELS:
                    if lb not in mb:
                        continue
                    mask = (ma[la] & mb[lb]).reindex(
                        common_dates, common_syms, fill_value=False
                    )
                    ics = compute_ic_series(f_p, r_p, mask, min_n=10)
                    ics = ics[~np.isnan(ics)]
                    if len(ics) < 10:
                        continue
                    ic_mean = float(np.mean(ics))
                    ic_std = float(np.std(ics, ddof=1)) if len(ics) > 1 else 0.0
                    ic_ir = ic_mean / ic_std if ic_std > 1e-10 else 0.0
                    results.append(
                        {
                            "factor": fname,
                            "dim_a": name_a,
                            "slice_a": la,
                            "dim_b": name_b,
                            "slice_b": lb,
                            "ic_2d": ic_mean,
                            "ic_ir": ic_ir,
                            "n_dates": len(ics),
                        }
                    )
        if (fi + 1) % 4 == 0:
            print(f"  [{fi + 1}/{len(factors)}] {fname} ({time.time() - t0:.0f}s)")

    return pd.DataFrame(results)


# ============== helpers ==============
def _safe_1d(
    mask: pd.DataFrame, f_p: pd.DataFrame, r_p: pd.DataFrame
) -> tuple[float, float]:
    ics = compute_ic_series(f_p, r_p, mask, min_n=10)
    ics = ics[~np.isnan(ics)]
    if len(ics) > 10:
        return float(np.mean(ics)), float(np.std(ics, ddof=1)) if len(ics) > 1 else 0.0
    return float("nan"), float("nan")


# ============== main ==============
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["analyze", "extended", "both"], default="both")
    p.add_argument("--start", default="2024-01-01")
    p.add_argument("--end", default="2026-07-01")
    p.add_argument(
        "--out-dir", default=None, help="输出目录 (默认 scripts/cond_ic/output)"
    )
    args = p.parse_args()

    t0 = time.time()
    cache = FactorCache()

    if args.out_dir is None:
        out_dir = Path(__file__).resolve().parent / "output"
    else:
        out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = []
    if args.mode in ("analyze", "both"):
        df = run_analyze(args, cache, t0)
        path = out_dir / "cross_slice_ic.csv"
        df.to_csv(path, index=False)
        print(f"\n[OK] {path} ({len(df)} rows, {time.time() - t0:.0f}s)")
        _print_top_analyze(df)
        runs.append(path)

    if args.mode in ("extended", "both"):
        df = run_extended(args, cache, t0)
        path = out_dir / "cross_slice_extended.csv"
        df.to_csv(path, index=False)
        print(f"\n[OK] {path} ({len(df)} rows, {time.time() - t0:.0f}s)")
        _print_top_extended(df)
        runs.append(path)

    print(f"\n[done] {len(runs)} outputs in {time.time() - t0:.0f}s")


def _print_top_analyze(df: pd.DataFrame) -> None:
    if df.empty:
        return
    top = df.dropna(subset=["ic_2d"]).copy()
    if top.empty:
        return
    top["abs_ic"] = top["ic_2d"].abs()
    top = top.sort_values("abs_ic", ascending=False)
    print("\n===== Top 15 交叉切片信号 (analyze) =====")
    for _, r in top.head(15).iterrows():
        lift_s = (
            f"lift={r['lift_vs_max_1d']:+.4f}"
            if not np.isnan(r.get("lift_vs_max_1d", np.nan))
            else ""
        )
        print(
            f"  {str(r['factor'])[:22]:<22} cap={r['cap_q']} vol={r['vol_q']}  "
            f"ic_2d={r['ic_2d']:+.4f}  "
            f"(1D: cap={r['ic_cap_1d']:+.4f} vol={r['ic_vol_1d']:+.4f})  {lift_s}"
        )


def _print_top_extended(df: pd.DataFrame) -> None:
    if df.empty:
        return
    top = df.dropna(subset=["ic_2d"]).copy()
    if top.empty:
        return
    top["abs_ic"] = top["ic_2d"].abs()
    top = top.sort_values("abs_ic", ascending=False)
    print("\n===== Top 15 扩展交叉信号 (extended) =====")
    for _, r in top.head(15).iterrows():
        print(
            f"  {str(r['factor'])[:20]:<20} {str(r['dim_a'])[:15]:<15} {r['slice_a']} × "
            f"{str(r['dim_b'])[:15]:<15} {r['slice_b']}  "
            f"ic={r['ic_2d']:+.4f} ir={r['ic_ir']:+.2f}"
        )


if __name__ == "__main__":
    main()
