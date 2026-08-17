"""S3: Conditional IC Explorer.

用法：
    uv run python3 scripts/cond_ic/explorer.py --factors 10 --dims 3
    uv run python3 scripts/cond_ic/explorer.py --factors auto --dims all
    uv run python3 scripts/cond_ic/explorer.py --prefilter <full_eval.csv> --dims all

设计：
    for factor F:
        global_ic = ic(F, returns, all stocks)
        for slicer S, slice L:
            ic_FL = ic(F, returns, mask=L)
            base_ic = ic(F, returns, mask=NOT L)
            lift = ic_FL - global_ic
            p_value (permutation or t-test)
            q_value (BH-FDR across all (F, L) pairs)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/cond_ic"))

from slicers import build_all_slicers

from analysis_v2.core import FactorCache

# ---------------- Conditional IC ----------------


def cs_ic_pair(
    factor_row: pd.Series,
    returns_row: pd.Series,
    mask_row: pd.Series,
) -> tuple[float, float, int]:
    """条件截面 IC：在 mask=True 的子集上计算 Spearman IC。

    returns (ic, n_valid, n_valid)
    """
    if mask_row.dtype != bool:
        mask_row = mask_row.astype(bool)
    valid = factor_row.notna() & returns_row.notna() & mask_row
    n = int(valid.sum())
    if n < 30:
        return np.nan, n, 0
    f = factor_row[valid].rank()
    r = returns_row[valid].rank()
    if f.std() == 0 or r.std() == 0:
        return np.nan, n, 0
    return float(f.corr(r)), n, n


def compute_ic_series_on_mask(
    factor_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    mask_df: pd.DataFrame,
    min_n_per_dt: int = 30,
) -> tuple[np.ndarray, list[int]]:
    """逐日截面 IC 在 mask 子集上。返回 IC array + 每日 n_stocks。"""
    ics = []
    n_valid_dates = 0
    for dt in factor_df.index:
        ic, _n, _ = cs_ic_pair(
            factor_df.loc[dt],
            returns_df.loc[dt],
            mask_df.loc[dt]
            if dt in mask_df.index
            else pd.Series(True, index=factor_df.columns),
        )
        if not np.isnan(ic):
            ics.append(ic)
            n_valid_dates += 1
    return np.array(ics), [n_valid_dates]


def summarize_ic(ic_array: np.ndarray) -> dict:
    """IC 序列汇总。"""
    if len(ic_array) == 0:
        return {
            "n": 0,
            "mean": np.nan,
            "std": np.nan,
            "ir": np.nan,
            "t_stat": np.nan,
            "p_value": np.nan,
            "pos_frac": np.nan,
        }
    n = len(ic_array)
    mean = float(np.mean(ic_array))
    std = float(np.std(ic_array, ddof=1)) if n > 1 else np.nan
    ir = mean / std if std and not np.isnan(std) and std > 0 else np.nan
    se = std / np.sqrt(n) if std and not np.isnan(std) and std > 0 else np.nan
    t_stat = mean / se if se and not np.isnan(se) and se > 0 else np.nan
    p_value = (
        2 * (1 - stats.t.cdf(abs(t_stat), df=n - 1)) if not np.isnan(t_stat) else np.nan
    )
    pos_frac = (
        float((np.sign(ic_array) == 1).mean())
        if mean > 0
        else float((np.sign(ic_array) == -1).mean())
    )
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "ir": ir,
        "t_stat": t_stat,
        "p_value": p_value,
        "pos_frac": pos_frac,
    }


# ---------------- FDR (Benjamini-Hochberg) ----------------


def bh_fdr(p_values: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """BH-FDR：返回每个 p_value 是否在 alpha 水平下显著（q<=alpha）。"""
    if len(p_values) == 0:
        return np.array([])
    n = len(p_values)
    order = np.argsort(p_values)
    p_sorted = p_values[order]
    q_threshold = np.minimum(1, p_sorted * n / (np.arange(n) + 1))
    # 取满足 q[i] <= alpha 的最大 rank
    significant = np.zeros(n, dtype=bool)
    k_max = -1
    for i in range(n - 1, -1, -1):
        if q_threshold[i] <= alpha:
            k_max = i
            break
    if k_max >= 0:
        significant[order[: k_max + 1]] = True
    return significant


# ---------------- 主扫描 ----------------


def sample_factor_list(
    n: int, full_eval_csv: str | None = None, include: list[str] | None = None
) -> list[str]:
    if full_eval_csv:
        df = pd.read_csv(full_eval_csv)
        if "ic_p_value" in df.columns:
            df = df[(df["ic_p_value"] < 0.05) & (df["n_dates"] >= 30)]
        df = df.sort_values("ic_ir", key=lambda s: s.abs(), ascending=False)
        if n > 0:
            return list(df.head(n)["factor"])
        return list(df["factor"])
    cache = FactorCache()
    all_f = list(cache.list_available("2026-01-01", "2026-07-31"))
    if include:
        return [f for f in include if f in all_f][:n]
    return list(
        np.random.default_rng(42).choice(all_f, size=min(n, len(all_f)), replace=False)
    )


def run_conditional_scan(
    factors: list[str],
    slicers_to_use: dict[str, Any],
    start: str,
    end: str,
    cache: FactorCache | None = None,
    n_syms_min: int = 30,
    out_path: Path | None = None,
    holding_period: int = 1,
) -> pd.DataFrame:
    """主条件 IC 扫描."""
    cache = cache or FactorCache()

    print("loading returns panel...", flush=True)
    ohlcv = cache.load_market_panel(start=start, end=end)
    close = ohlcv["close"]
    # forward returns for holding period
    returns_panel = np.log(close.shift(-holding_period) / close).iloc[:-holding_period]
    print(f"returns panel: {returns_panel.shape}", flush=True)

    # 先把所有切片器预计算（一次性算 mask）
    print("precomputing slicer masks...", flush=True)
    slicer_masks: dict[str, dict[str, pd.DataFrame]] = {}
    for sname, slicer in slicers_to_use.items():
        if slicer is None:
            continue
        try:
            # 工厂调用：根据 slicer 类型决定是否传 reference_panel
            from slicers import CategoricalSlicer

            if isinstance(slicer, CategoricalSlicer):
                masks = slicer.slice_panel(reference_panel=close)
            else:
                masks = slicer.slice_panel()
            if not masks:
                print(f"  {sname}: empty masks", flush=True)
                continue
            # 对齐日期
            for lname, m in masks.items():
                if isinstance(m, pd.DataFrame):
                    masks[lname] = m.reindex(
                        index=returns_panel.index,
                        columns=returns_panel.columns,
                        fill_value=False,
                    )
            slicer_masks[sname] = masks
            print(
                f"  {sname}: {len(masks)} slices  ({list(masks.keys())[:3]}...)",
                flush=True,
            )
        except Exception as e:
            print(f"  {sname} ERR: {type(e).__name__}: {e}", flush=True)

    rows: list[dict] = []
    t0 = time.time()

    for i, fname in enumerate(factors, 1):
        try:
            t_factor = time.time()
            fdf = cache.get(fname, start=start, end=end)
            if fdf is None or fdf.empty:
                print(f"  [{i}/{len(factors)}] {fname}: empty", flush=True)
                continue
            # 对齐
            common_dates = fdf.index.intersection(returns_panel.index)
            common_syms = fdf.columns.intersection(returns_panel.columns)
            if len(common_dates) < 30 or len(common_syms) < 50:
                print(f"  [{i}/{len(factors)}] {fname}: insufficient", flush=True)
                continue
            fdf = fdf.loc[common_dates, common_syms]
            rdt = returns_panel.loc[common_dates, common_syms]

            # 全局 IC
            global_ic, n_global, _ = [], 0, 0
            ics_global = []
            for dt in fdf.index:
                ic, _n, _ = cs_ic_pair(
                    fdf.loc[dt], rdt.loc[dt], pd.Series(True, index=fdf.columns)
                )
                if not np.isnan(ic):
                    ics_global.append(ic)
            ics_global = np.array(ics_global)
            gstat = summarize_ic(ics_global)

            row_global = {
                "factor": fname,
                "slicer": "_GLOBAL_",
                "slice": "_ALL_",
                "n_dates": gstat["n"],
                "ic_mean": gstat["mean"],
                "ic_std": gstat["std"],
                "ic_ir": gstat["ir"],
                "ic_t_stat": gstat["t_stat"],
                "ic_p_value": gstat["p_value"],
                "pos_frac": gstat["pos_frac"],
                "n_stocks_avg": n_global
                if False
                else int(fdf.notna().sum(axis=1).mean()),
                "lift_mean": np.nan,
                "lift_ir": np.nan,
                "alpha_in_slice": 1.0,  # 全市场
            }
            rows.append(row_global)

            # 条件 IC：每个切片器 × 每个切片
            for sname, masks in slicer_masks.items():
                for lname, mask_df in masks.items():
                    # mask_df 已 reindex 到 returns_panel
                    if mask_df.empty:
                        continue
                    # 在 mask=True 的股票上算 IC
                    ics_in, _ = compute_ic_series_on_mask(
                        fdf,
                        rdt,
                        mask_df,
                        min_n_per_dt=30,
                    )
                    stat_in = summarize_ic(ics_in)
                    # 在 mask=False 的股票上算 IC（对照）
                    ics_out, _ = compute_ic_series_on_mask(
                        fdf,
                        rdt,
                        ~mask_df,
                        min_n_per_dt=30,
                    )
                    stat_out = summarize_ic(ics_out)

                    n_stock_avg = (
                        int(mask_df.sum(axis=1).mean()) if not mask_df.empty else 0
                    )

                    row = {
                        "factor": fname,
                        "slicer": sname,
                        "slice": lname,
                        "n_dates": stat_in["n"],
                        "ic_mean_in": stat_in["mean"],
                        "ic_ir_in": stat_in["ir"],
                        "ic_p_value_in": stat_in["p_value"],
                        "pos_frac_in": stat_in["pos_frac"],
                        "n_dates_out": stat_out["n"],
                        "ic_mean_out": stat_out["mean"],
                        "ic_ir_out": stat_out["ir"],
                        "n_stocks_avg": n_stock_avg,
                        "lift_mean": stat_in["mean"] - gstat["mean"]
                        if not np.isnan(stat_in["mean"])
                        else np.nan,
                        "lift_ir": stat_in["ir"] - gstat["ir"]
                        if not (np.isnan(stat_in["ir"]) or np.isnan(gstat["ir"]))
                        else np.nan,
                        "alpha_in_slice": float(
                            mask_df.sum().sum() / (mask_df.shape[0] * mask_df.shape[1])
                        )
                        if mask_df.size > 0
                        else np.nan,
                    }
                    rows.append(row)

            el = time.time() - t_factor
            print(
                f"  [{i}/{len(factors)}] {fname[:25]:<25} "
                f"global_ic={gstat['mean']:+.4f} ({el:.2f}s)",
                flush=True,
            )
        except Exception as e:
            print(f"  [ERR] {fname}: {type(e).__name__}: {e}", flush=True)
            continue

    df = pd.DataFrame(rows)
    # 全局基准用于刚补的 lift
    gmap = (
        df[df["slicer"] == "_GLOBAL_"]
        .set_index("factor")[["ic_mean", "ic_ir"]]
        .to_dict()
    )

    # BH FDR across all (factor, slicer, slice) p_values
    if not df.empty and "ic_p_value_in" in df.columns:
        valid_mask = df["ic_p_value_in"].notna()
        if valid_mask.sum() > 0:
            ps = df.loc[valid_mask, "ic_p_value_in"].values
            sig = bh_fdr(ps, alpha=0.05)
            df["fdr_significant"] = False
            df.loc[valid_mask, "fdr_significant"] = sig

    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)
        print(f"\n[OK] saved {out_path} rows={len(df)}", flush=True)

    print(f"\n=== Total time: {time.time() - t0:.1f}s ===")
    return df


# ---------------- Main ----------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--factors", type=int, default=10, help="因子数（10 默认），或 0 = 用预筛全部"
    )
    ap.add_argument(
        "--dims",
        type=str,
        default="all",
        help="维度数（3 默认），或 all 表示全部 15 维度",
    )
    ap.add_argument(
        "--prefilter",
        default="",
        help="使用既有 full_eval.csv 预筛（按 |ic_ir| 排序取 top N）",
    )
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--end", default="2026-07-31")
    ap.add_argument("--out", default="scripts/cond_ic/output/cond_ic_v2.csv")
    ap.add_argument(
        "--factor-group",
        type=str,
        default="",
        help="按前缀过滤因子（如 prod, talib, raw_daily）",
    )
    ap.add_argument(
        "--holding-period", type=int, default=1, help="预测持有期（天数，默认 1=T+1）"
    )

    args = ap.parse_args()

    # 因子
    if args.prefilter:
        # 10 因子 top by |ic_ir|
        n = max(0, args.factors)
        factors = sample_factor_list(n, full_eval_csv=args.prefilter)
        print(f"prefilter mode: top {len(factors)} factors")
    elif args.factor_group:
        cache = FactorCache()
        all_f = list(cache.list_available(args.start, args.end))
        factors = [f for f in all_f if f.startswith(args.factor_group)]
        print(f"factor group '{args.factor_group}': {len(factors)} factors")
    else:
        champions = [
            "cr_20",
            "bear_power",
            "emac_60",
            "volume_1m",
            "mass",
            "mom20",
            "cci_88",
            "price_3m",
            "talib_rsi_14",
            "talib_ad",
        ]
        factors = sample_factor_list(args.factors, include=champions)
        print(f"random incl. champions: {len(factors)} factors")
    # 维度
    priority = [
        "market_cap_q5",
        "vol_60d_q5",
        "turn_30d_q5",
        "pb_q5",
        "market_state",
        "industry_l1",
        "price_band",
        "listing_age",
        "cap_q4",
        "pe_q5",
        "ps_q5",
        "pcf_q5",
        "peg_q5",
        "dv_ttm_q5",
        "amount_30d_q5",
        "amp_20d_q5",
    ]
    if args.dims == "all":
        all_slicers = build_all_slicers(args.start, args.end)
        slicers_to_use = all_slicers
    else:
        n_dims = int(args.dims)
        keep_list = priority[:n_dims]
        all_slicers = build_all_slicers(args.start, args.end, keep=keep_list)
        slicers_to_use = all_slicers
    print(f"\nusing {len(slicers_to_use)} slicers")

    out_path = ROOT / args.out
    df = run_conditional_scan(
        factors=factors,
        slicers_to_use=slicers_to_use,
        start=args.start,
        end=args.end,
        out_path=out_path,
        holding_period=args.holding_period,
    )

    # 摘要
    if not df.empty and "slicer" in df.columns:
        cond_df = df[df["slicer"] != "_GLOBAL_"]
        print("\n=== Top 15 conditional IC (by |ic_ir_in|) ===")
        if "ic_ir_in" in cond_df.columns and len(cond_df) > 0:
            top = cond_df.dropna(subset=["ic_ir_in"]).copy()
            top["abs_ir"] = top["ic_ir_in"].abs()
            top = top.sort_values("abs_ir", ascending=False).head(15)
            cols = [
                "factor",
                "slicer",
                "slice",
                "n_dates",
                "ic_mean_in",
                "ic_ir_in",
                "lift_mean",
                "lift_ir",
                "fdr_significant",
            ]
            cols = [c for c in cols if c in top.columns]
            print(top[cols].to_string(index=False))

        print("\n=== Top 15 by lift (improvement over global) ===")
        if "lift_ir" in cond_df.columns and len(cond_df) > 0:
            top2 = cond_df.dropna(subset=["lift_ir"]).copy()
            top2["abs_lift_ir"] = top2["lift_ir"].abs()
            top2 = top2.sort_values("abs_lift_ir", ascending=False).head(15)
            cols2 = [
                "factor",
                "slicer",
                "slice",
                "ic_ir_in",
                "ic_ir_out",
                "ic_mean_in",
                "ic_mean_out",
                "lift_ir",
                "fdr_significant",
            ]
            cols2 = [c for c in cols2 if c in top2.columns]
            print(top2[cols2].to_string(index=False))


if __name__ == "__main__":
    main()
