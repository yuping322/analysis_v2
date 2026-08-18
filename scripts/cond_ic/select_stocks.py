"""S7: 选股 pipeline - 从显著条件 IC 直接出 today top-20 portfolio.

输入：cond_ic_v1_full.csv (6696 行)
筛选标准：|ic_ir_in| ≥ 1.0 + fdr_significant=True + n_dates ≥ 60
输出：
  - actionable_groups.csv：所有显著 (group, factor) 组合 + 单行 top-20
  - portfolio_today.csv：扁平表，每行 1 个股票+组合

逻辑：
  - 一个组合 = (slicer, slice, factor)，比如 (market_cap_q5, Q1, dt_strength)
  - direction = sign(ic_mean_in) ：正向取 top-N（factor 高 → buy），反向取 bottom-N
  - today 的 universe = 该切片今天 mask=True 的股票
  - 按 factor today 值排序，取 top-20 (按方向)
  - 每个股票一行：(group_id, factor, slicer, slice, IC, direction, symbol, factor_value, industry, market_cap)

用法：
    uv run python3 scripts/cond_ic/select_stocks.py \
        --in scripts/cond_ic/output/cond_ic_v1_full.csv \
        --out-dir scripts/cond_ic/output/
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/cond_ic"))

from slicers import CategoricalSlicer, build_all_slicers

from analysis_v2.core import FactorCache


def filter_significant(
    cond_df: pd.DataFrame,
    abs_ir_min: float = 1.0,
    min_n_dates: int = 60,
) -> pd.DataFrame:
    """筛选强组合。"""
    df = cond_df.copy()
    df = df[df["slicer"] != "_GLOBAL_"]
    df = df[df["fdr_significant"] == True]
    df = df[df["n_dates"].fillna(0) >= min_n_dates]
    df["abs_ic_ir"] = df["ic_ir_in"].abs()
    df = df[df["abs_ic_ir"] >= abs_ir_min]
    return df.sort_values("abs_ic_ir", ascending=False)


def get_today_universe(mask_df: pd.DataFrame) -> list[str]:
    """取该切片最后一个有效日期的 universe。"""
    if mask_df.empty:
        return []
    # 取最后一个有非零 mask 的日期
    sums = mask_df.sum(axis=1)
    nonzero = sums[sums > 0]
    if nonzero.empty:
        return []
    last_date = nonzero.index[-1]
    row = mask_df.loc[last_date]
    return list(row[row.astype(bool)].index)


def get_today_factor_values(
    cache: FactorCache,
    factor_name: str,
    symbols: list[str],
    end: str,
) -> pd.Series:
    """取 today 的因子值（用最后一个有效行）。"""
    try:
        fdf = cache.get(factor_name, start="2026-01-01", end=end)
        if fdf is None or fdf.empty:
            return pd.Series(dtype=float)
        # 取最后一个非全 NaN 行
        last_finite = fdf.dropna(how="all").tail(1)
        if last_finite.empty:
            return pd.Series(dtype=float)
        row = last_finite.iloc[0]
        return row.reindex(symbols)
    except Exception:
        return pd.Series(dtype=float)


def get_today_meta(cache: FactorCache, symbols: list[str], end: str) -> pd.DataFrame:
    """拉每个股票的行业+市值用于展示。"""
    val = cache.load_meta_panel("stock_valuation", start="2026-07-01", end=end)
    sym_meta: dict[str, dict] = {}
    if val and isinstance(val, dict):
        # 取 latest
        latest_dt = max(val.keys())
        sub = val[latest_dt]
        sub_dedup = sub.drop_duplicates(subset="symbol", keep="last")
        sub_dedup = sub_dedup.set_index("symbol")
        for s in symbols:
            if s in sub_dedup.index:
                syminfo = sub_dedup.loc[s]
                cap = syminfo.get(
                    "circulating_market_cap", syminfo.get("market_cap", np.nan)
                )
                pb = syminfo.get("pb_ratio", np.nan)
                sym_meta[s] = {"market_cap": cap, "pb_ratio": pb}
    # 行业从 parquet
    base = ROOT / "data_cache/market_data/meta/industry"
    if base.exists():
        candidates = sorted(
            base.glob("fetch_date=*/data.parquet"), key=lambda p: p.parent.name
        )
        for cand in reversed(candidates):
            try:
                df = pd.read_parquet(cand)
                if len(df) > 1000 and "industry_l1" in df.columns:
                    df["symbol"] = df["symbol"].str.lower()
                    df = df.drop_duplicates(subset="symbol").set_index("symbol")
                    for s in symbols:
                        if s in df.index and s not in sym_meta:
                            sym_meta[s] = {}
                        if s in df.index:
                            sym_meta.setdefault(s, {})["industry_l1"] = df.loc[
                                s, "industry_l1"
                            ]
                    break
            except Exception:
                continue
    # 转 DataFrame
    return pd.DataFrame.from_dict(sym_meta, orient="index")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--in", dest="inp", default="scripts/cond_ic/output/cond_ic_v1_full.csv"
    )
    ap.add_argument("--out-dir", default="scripts/cond_ic/output/")
    ap.add_argument("--end", default="2026-07-31", help="用哪一天的因子值做选股")
    ap.add_argument("--top-n", type=int, default=20, help="每组取 top N 股票")
    ap.add_argument("--abs-ir-min", type=float, default=1.0, help="切片内 |IC IR| 阈值")
    ap.add_argument(
        "--max-groups",
        type=int,
        default=50,
        help="最多保留多少个最强组合（按 abs_ir 降序）",
    )
    ap.add_argument(
        "--exclude",
        default="",
        help="排除因子（逗号分隔），避免单一过强因子挤压其他结果",
    )
    ap.add_argument(
        "--max-per-factor",
        type=int,
        default=5,
        help="每个因子最多保留 N 个最强切片（避免一个因子占满全部 top）",
    )
    args = ap.parse_args()

    cond_path = ROOT / args.inp
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"loading {cond_path}...", flush=True)
    cond_df = pd.read_csv(cond_path)

    sig = filter_significant(cond_df, abs_ir_min=args.abs_ir_min)
    print(
        f"\nafter filter |IR|>={args.abs_ir_min} + FDR + n_dates>=60: {len(sig)} groups"
    )

    # 排除指定因子
    if args.exclude:
        excl = [x.strip() for x in args.exclude.split(",") if x.strip()]
        before = len(sig)
        sig = sig[~sig["factor"].isin(excl)]
        print(f"  excluded {before - len(sig)} rows for factors: {excl}")

    # 每因子最多保留 N 个最强
    if args.max_per_factor > 0:
        sig = (
            sig.sort_values("abs_ic_ir", ascending=False)
            .groupby("factor", group_keys=False)
            .head(args.max_per_factor)
        )
        print(f"  max {args.max_per_factor} per factor → kept {len(sig)}")

    # 截 max_groups
    sig = sig.head(args.max_groups)
    print(f"  → keep top {len(sig)} by |IR|\n")

    if len(sig) == 0:
        print("[no significant groups passing filter]")
        print("Try lowering --abs-ir-min to 0.5 or relaxing --n-dates to 30.")
        return

    # 构建 slicers
    print("building slicers...", flush=True)
    cache = FactorCache()
    start = "2026-01-01"
    end = args.end
    slicers = build_all_slicers(start, end)

    # 预计算 masks
    print("\nprecomputing masks...", flush=True)
    ohlcv = cache.load_market_panel(start=start, end=end)
    close = ohlcv["close"]
    slicer_masks: dict[str, dict[str, pd.DataFrame]] = {}
    for sname, slicer in slicers.items():
        if slicer is None:
            continue
        try:
            if isinstance(slicer, CategoricalSlicer):
                masks = slicer.slice_panel(reference_panel=close)
            else:
                masks = slicer.slice_panel()
            if not masks:
                continue
            for lname, m in masks.items():
                if isinstance(m, pd.DataFrame):
                    masks[lname] = m.reindex(
                        index=close.index, columns=close.columns, fill_value=False
                    )
            slicer_masks[sname] = masks
            print(f"  {sname}: {len(masks)} slices")
        except Exception as e:
            print(f"  {sname} ERR: {type(e).__name__}: {e}")

    # 选股
    rows = []
    portfolio_rows = []
    t0 = time.time()

    for i, (_, row) in enumerate(sig.iterrows(), 1):
        factor = row["factor"]
        sname = row["slicer"]
        slice_name = str(row["slice"])
        ic_mean = row["ic_mean_in"]
        ic_ir = row["ic_ir_in"]
        direction = "long" if ic_mean > 0 else "short"

        # 取今天该 universe
        mask_df = slicer_masks.get(sname, {}).get(slice_name)
        if mask_df is None or mask_df.empty:
            continue
        universe = get_today_universe(mask_df)
        if len(universe) < 10:
            continue

        # 取 today factor 值
        f_vals = get_today_factor_values(cache, factor, universe, end=end)
        if fvals_empty := f_vals.empty:
            continue
        f_vals = f_vals.dropna()
        if len(f_vals) < 10:
            continue

        # 按 direction 排序
        if direction == "long":
            sorted_syms = f_vals.sort_values(ascending=False)
        else:
            sorted_syms = f_vals.sort_values(ascending=True)
        top_syms = list(sorted_syms.head(args.top_n).index)

        # 拉 meta
        meta_df = get_today_meta(cache, top_syms, end=end)

        # 写入 group row
        group_id = f"{factor}|{sname}|{slice_name}|{direction}"
        rows.append(
            {
                "group_id": group_id,
                "factor": factor,
                "slicer": sname,
                "slice": slice_name,
                "direction": direction,
                "ic_mean_in": ic_mean,
                "ic_ir_abs": abs(ic_ir),
                "ic_p_value_in": row.get("ic_p_value_in"),
                "fdr_significant": True,
                "lift_mean": row.get("lift_mean"),
                "lift_ir": row.get("lift_ir"),
                "n_dates": row.get("n_dates"),
                "alpha_in_slice": row.get("alpha_in_slice"),
                "universe_size_today": len(universe),
                "top20_symbols_csv": ",".join(top_syms),
            }
        )

        # 每股写入 portfolio_rows
        for sym in top_syms:
            mv = meta_df.loc[sym] if sym in meta_df.index else pd.Series()
            portfolio_rows.append(
                {
                    "group_id": group_id,
                    "factor": factor,
                    "slicer": sname,
                    "slice": slice_name,
                    "direction": direction,
                    "ic_mean_in": ic_mean,
                    "ic_ir_abs": abs(ic_ir),
                    "symbol": sym,
                    "today_factor_value": float(f_vals.get(sym, np.nan)),
                    "rank_in_group": list(top_syms).index(sym) + 1,
                    "industry_l1": mv.get("industry_l1")
                    if isinstance(mv, pd.Series)
                    else np.nan,
                    "market_cap_yi": mv.get("market_cap")
                    if isinstance(mv, pd.Series)
                    else np.nan,
                    "pb_ratio": mv.get("pb_ratio")
                    if isinstance(mv, pd.Series)
                    else np.nan,
                }
            )

        el = time.time() - t0
        bar = "█" * (i * 30 // len(sig))
        print(
            f"  [{i}/{len(sig)}] {factor[:18]:<18} {sname[:12]:<12} {slice_name[:6]:<6} {direction}  #syms={len(universe):>4}  IC={ic_mean:+.4f}  IR={ic_ir:+.2f}  ({el:.0f}s)",
            flush=True,
        )

    groups_df = pd.DataFrame(rows)
    portfolio_df = pd.DataFrame(portfolio_rows)

    groups_out = out_dir / "actionable_groups.csv"
    portfolio_out = out_dir / "portfolio_today.csv"
    groups_df.to_csv(groups_out, index=False)
    portfolio_df.to_csv(portfolio_out, index=False)
    print(f"\n[OK] saved {groups_out} ({len(groups_df)} groups)")
    print(f"[OK] saved {portfolio_out} ({len(portfolio_df)} stock rows)")

    # 打印汇总 top 15 strongest groups
    if not groups_df.empty:
        print("\n=== Top 15 strongest (factor × slice) combos ===\n")
        print(
            groups_df.head(15)[
                [
                    "factor",
                    "slicer",
                    "slice",
                    "direction",
                    "ic_mean_in",
                    "ic_ir_abs",
                    "universe_size_today",
                    "top20_symbols_csv",
                ]
            ].to_string(index=False, max_colwidth=50)
        )

    # 打印每个 group 的 top 3 股票
    print("\n\n=== Stock picks per top 10 groups ===\n")
    for _, g in groups_df.head(10).iterrows():
        print(
            f"\n[{g['factor']} × {g['slicer']}/{g['slice']}]  dir={g['direction']}  IR={g['ic_ir_abs']:.2f}"
        )
        sub = portfolio_df[portfolio_df["group_id"] == g["group_id"]].head(5)
        print(
            sub[
                [
                    "symbol",
                    "today_factor_value",
                    "rank_in_group",
                    "industry_l1",
                    "market_cap_yi",
                    "pb_ratio",
                ]
            ].to_string(index=False)
        )


if __name__ == "__main__":
    main()
