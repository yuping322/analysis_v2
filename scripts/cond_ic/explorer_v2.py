"""S9 (4-A): 4-维精简 + 时间窗口 IC 扫描.

输入：cond_ic_v1_full.csv 的因子列表
策略：
  - 4 个独立维度：market_cap_q5, vol_60d_q5, pb_q5, turn_30d_q5
  - 仅 5 切片/维度 = 108×4×5 = 2160 行
  - 加时间维度：每行带
    * ic_full (全期)
    * ic_first_60pct, ic_last_40pct
    * ic_per_year (2020-2021-...-2025)
    * ic_decay_ratio (后段/前段)
    * ic_year_consistency (各年同向比例)
    * ic_monthly_trend (月度 IC 斜率，正=增强，负=衰减)

时间窗口：
  - 全期: 2026-01-01 ~ 2026-07-23 (我们 cache 覆盖的)
  - 但因子有很多年份，用 factor_parquet 的最长 available period

输出：
  - cond_ic_v2_4dim.csv (2160 行 + 时间维度)
"""
from __future__ import annotations
import warnings
warnings.filterwarnings('ignore', category=RuntimeWarning)

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/cond_ic"))

from analysis_v2.core import FactorCache
from slicers import build_all_slicers, CategoricalSlicer

def cs_ic_pair(f_row: pd.Series, r_row: pd.Series) -> float | None:
    valid = f_row.notna() & r_row.notna()
    n = int(valid.sum())
    if n < 30:
        return None
    f = f_row[valid].rank()
    r = r_row[valid].rank()
    if f.std() == 0 or r.std() == 0:
        return None
    return float(f.corr(r))


def _rank_axis1(arr: np.ndarray) -> np.ndarray:
    """对 2D 数组每行 rank。"""
    out = np.empty_like(arr, dtype=float)
    n_cols = arr.shape[1]
    for i in range(arr.shape[0]):
        row = arr[i]
        if np.isnan(row).all():
            out[i] = row
            continue
        order = np.argsort(row)
        ranks = np.empty(n_cols)
        ranks[order] = np.arange(1, n_cols + 1)
        # 处理 ties
        s = pd.Series(row)
        if s.duplicated().any():
            ranks = s.rank(method="average").values
        out[i] = ranks
    return out


def compute_ic_series(
    fdf: pd.DataFrame, rdt: pd.DataFrame, mask_df: pd.DataFrame | None = None,
) -> list[float]:
    """计算 IC 时间序列（pd.Series.rank 向量化版，无内部函数）。

    核心思路：把 NaN 设为 +inf → rank → 再设回 NaN。
    """
    common = fdf.index.intersection(rdt.index)
    if len(common) == 0:
        return []
    f_df = fdf.loc[common]
    r_df = rdt.loc[common]
    if mask_df is not None:
        m_df = mask_df.loc[common]
        # 把 mask=False 的也置 NaN
        f_df = f_df.where(m_df.values, np.nan)
        r_df = r_df.where(m_df.values, np.nan)
    
    # pandas rank 默认 nan_policy=keep → 给 NaN 不参与
    f_ranked = f_df.rank(axis=1, method="average", numeric_only=False)
    r_ranked = r_df.rank(axis=1, method="average", numeric_only=False)
    
    # 中心化
    f_arr = f_ranked.values
    r_arr = r_ranked.values
    # 行均值（忽略 NaN）
    f_means = np.nanmean(f_arr, axis=1, keepdims=True)
    r_means = np.nanmean(r_arr, axis=1, keepdims=True)
    f_c = f_arr - f_means
    r_c = r_arr - r_means
    # 把 NaN 设为 0 让点积不含 NaN
    f_c = np.where(np.isnan(f_c), 0, f_c)
    r_c = np.where(np.isnan(r_c), 0, r_c)
    
    # 每行 valid count
    valid_count = (~np.isnan(f_arr)) & (~np.isnan(r_arr))
    n = valid_count.sum(axis=1)
    
    # Spearman = Pearson on ranks
    f_sq = (f_c ** 2).sum(axis=1)
    r_sq = (r_c ** 2).sum(axis=1)
    denom = np.sqrt(f_sq * r_sq)
    cov = (f_c * r_c).sum(axis=1)
    corr = np.where(denom > 0, cov / denom, np.nan)
    
    # n < 30 的置 NaN
    corr = np.where(n >= 30, corr, np.nan)
    return corr.tolist()


def ic_summary(ics: list[float]) -> dict:
    """IC 序列统计。

    注意 IR 是「平均 IC / IC 标准差」(= daily IR，**不年化**)，
    经典因子研究都用纯 mean/std。年化因子 `sqrt(252)` 仅在「日 IC vs 年 IC」
    转换时用，且要求 IC 序列是均匀时间间隔的。
    """
    arr = np.array([x for x in ics if not np.isnan(x)])
    if len(arr) < 5:
        return {"mean": np.nan, "ir": np.nan, "p": np.nan, "n": 0, "pos_frac": np.nan}
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else np.nan
    if std and not np.isnan(std) and len(arr) > 1 and std > 1e-10:
        from scipy import stats as sp_stats
        t_stat = float(mean / (std / np.sqrt(len(arr))))
        p_val = float(2 * sp_stats.t.sf(abs(t_stat), df=len(arr) - 1))
        ir = float(mean / std)
    else:
        t_stat, p_val, ir = np.nan, np.nan, np.nan
    return {
        "mean": mean, "ir": ir, "p": p_val, "n": int(len(arr)),
        "pos_frac": float((arr > 0).mean()) if mean > 0 else float((arr < 0).mean()),
    }


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dims", type=str, default="4",
        help="'all'=19 dims (含 P2 新增切片), '4'=4 core, 或逗号分隔列表")
    parser.add_argument("--max-factors", type=int, default=0,
        help="限制因子数 0=全部")
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", default="2026-07-31")
    parser.add_argument("--prefilter", type=str, default="",
        help="robust_score CSV 路径, 取 C+A+D 类")
    parser.add_argument("--out", type=str, default=None,
        help="输出路径 (默认自动)")
    parser.add_argument("--holding", type=int, default=1,
        help="持有期天数，默认1（T+1 收益率）")
    args = parser.parse_args()

    if args.prefilter:
        pf = pd.read_csv(args.prefilter)
        if "class" in pf.columns:
            pf = pf[pf["class"].isin({"C", "A", "D"})]
        all_factors = sorted(pf["factor"].unique())
        print(f"prefilter: {len(all_factors)} factors")
    else:
        cond_v1_path = ROOT / "scripts/cond_ic/output/cond_ic_v1_full.csv"
        cond_v1 = pd.read_csv(cond_v1_path)
        all_factors = sorted(cond_v1["factor"].unique())
        print(f"v1 mode: {len(all_factors)} factors")
    if args.max_factors > 0:
        all_factors = all_factors[:args.max_factors]
        print(f"limited to {len(all_factors)} factors")
    if args.out:
        out_path = Path(args.out)
    elif args.dims == "all":
        out_path = ROOT / "scripts/cond_ic/output/cond_ic_v2_15dim.csv"
    elif args.dims == "4":
        out_path = ROOT / "scripts/cond_ic/output/cond_ic_v2_4dim.csv"
    else:
        out_path = ROOT / f"scripts/cond_ic/output/cond_ic_v2_{args.dims}.csv"
    log_path = out_path.with_suffix(".log")
    _log_f = open(str(log_path), "w", buffering=1, encoding="utf-8")
    import sys
    sys.stdout = _log_f
    sys.stderr = _log_f
    print(f"output: {out_path}")
    print(f"scanning {len(all_factors)} factors, dims={args.dims}, start={args.start}, end={args.end}")
    save_interval = 20
    partial_files = []
    start, end = args.start, args.end
    cache = FactorCache()
    print("loading market panel...", flush=True)
    ohlcv = cache.load_market_panel(start=start, end=end)
    close = ohlcv["close"]
    returns = np.log(close.shift(-args.holding) / close).iloc[:-args.holding]
    print(f"returns shape: {returns.shape}  (holding={args.holding})")
    if returns.empty or len(returns) < 20:
        print(f"[WARN] Insufficient returns data for holding={args.holding}. Reducing date range may help.", flush=True)
        print(f"[WARN] returns shape={returns.shape}, need at least 20 dates", flush=True)
        # Only build needed slicers (skip new macro_proxy/calendar/market_state if not needed)
    _keep_dims = None if args.dims == "all" else (
        ["market_cap_q5", "vol_60d_q5", "pb_q5", "turn_30d_q5"] if args.dims == "4"
        else [d.strip() for d in args.dims.split(",")]
    )
    all_slicers = build_all_slicers(start, end, cache=cache, keep=_keep_dims)
    if args.dims == "all":
        slicers = all_slicers
    elif args.dims == "4":
        slicers = {k: v for k, v in all_slicers.items()
                   if k in {"market_cap_q5", "vol_60d_q5", "pb_q5", "turn_30d_q5"}}
    else:
        dim_list = [d.strip() for d in args.dims.split(",")]
        slicers = {k: v for k, v in all_slicers.items() if k in dim_list}
    print(f"\nbuilding {len(slicers)} slicers: {list(slicers.keys())}", flush=True)
    
    slicer_masks: dict[str, dict[str, pd.DataFrame]] = {}
    for sname, slicer in slicers.items():
        if slicer is None:
            print(f"  {sname}: NOT built"); continue
        try:
            if isinstance(slicer, CategoricalSlicer):
                masks = slicer.slice_panel(reference_panel=close)
            else:
                masks = slicer.slice_panel()
            if not masks:
                print(f"  {sname}: empty masks"); continue
            for lname, m in masks.items():
                if isinstance(m, pd.DataFrame):
                    masks[lname] = m.reindex(index=returns.index, columns=returns.columns, fill_value=False)
            slicer_masks[sname] = masks
            print(f"  {sname}: {len(masks)} slices")
        except Exception as e:
            print(f"  {sname} ERR: {type(e).__name__}: {e}")
    
    # 主循环（无 resume：每次全跑）
    rows = []
    t0 = time.time()
    for i, factor_name in enumerate(all_factors, 1):
        try:
            fdf = cache.get(factor_name, start=start, end=end)
            if fdf is None or fdf.empty:
                continue
            common_dates = fdf.index.intersection(returns.index)
            common_syms = fdf.columns.intersection(returns.columns)
            fdf = fdf.loc[common_dates, common_syms]
            rdt = returns.loc[common_dates, common_syms]
            
            # 全局 IC
            ics_global = compute_ic_series(fdf, rdt)
            stat_global = ic_summary(ics_global)
            
            # 每个切片
            for sname, masks in slicer_masks.items():
                for lname, mask_df in masks.items():
                    if mask_df.empty: continue
                    mask_df = mask_df.loc[common_dates, common_syms]
                    
                    # 全期 IC 在该切片
                    ics_full = compute_ic_series(fdf, rdt, mask_df)
                    stat_full = ic_summary(ics_full)
                    
                    if stat_full["n"] < 30: continue
                    
                    # 前 60% / 后 40%（按有效 IC 序列切分，避免 slicer 早期覆盖不足
                    # 导致的前置 NaN 把 first_60pct 整段冲成 NaN）
                    ics_valid = [x for x in ics_full if not np.isnan(x)]
                    n_valid = len(ics_valid)
                    if n_valid >= 20:
                        split = int(n_valid * 0.6)
                        ics_first = ics_valid[:split]
                        ics_last = ics_valid[split:]
                        stat_first = ic_summary(ics_first)
                        stat_last = ic_summary(ics_last)
                        decay_ratio = (
                            stat_last["mean"] / stat_first["mean"]
                            if (stat_first["mean"] and not np.isnan(stat_first["mean"])
                               and not np.isnan(stat_last["mean"]) and abs(stat_first["mean"]) > 1e-6)
                            else np.nan
                        )
                    else:
                        stat_first = {"mean": np.nan}; stat_last = {"mean": np.nan}
                        decay_ratio = np.nan
                    
                    # 每年 IC
                    ics_arr = pd.Series(ics_full, index=common_dates[: len(ics_full)])
                    yearly_ics = {}
                    for year in range(2020, 2027):
                        ys = ics_arr[ics_arr.index.year == year].dropna()
                        if len(ys) >= 10:
                            yearly_ics[str(year)] = float(ys.mean())
                        else:
                            yearly_ics[str(year)] = np.nan
                    
                    # 年度一致性：6 个年度方向相同比例（仅在 >=3 年有数据时计算）
                    yearly_vals = [v for v in yearly_ics.values() if not np.isnan(v)]
                    if len(yearly_vals) >= 3:
                        signs = np.sign(yearly_vals)
                        # 排除 0
                        signs = signs[signs != 0]
                        if len(signs) >= 3:
                            majority_sign = int(np.sign(np.sum(signs)))
                            consistency = float((signs == majority_sign).mean())
                        else:
                            consistency = np.nan
                    else:
                        consistency = np.nan
                    
                    # 月度 IC 趋势（OLS 斜率）
                    if n_valid >= 20:
                        try:
                            ts = pd.Series(ics_full).dropna()
                            if len(ts) >= 10:
                                x = np.arange(len(ts))
                                slope = float(np.polyfit(x, ts.values, 1)[0])
                            else:
                                slope = np.nan
                        except Exception:
                            slope = np.nan
                    else:
                        slope = np.nan
                    
                    # 显著性：用全期 stat_full
                    # FDR 后处理在汇总阶段做
                    row = {
                        "factor": factor_name,
                        "slicer": sname,
                        "slice": lname,
                        "direction": "long" if stat_full["mean"] > 0 else "short",
                        "ic_mean_full": stat_full["mean"],
                        "ic_ir_full": stat_full["ir"],
                        "ic_p_full": stat_full["p"],
                        "ic_n_full": stat_full["n"],
                        "pos_frac_full": stat_full["pos_frac"],
                        "ic_first_60pct": stat_first.get("mean", np.nan),
                        "ic_last_40pct": stat_last.get("mean", np.nan),
                        "ic_decay_ratio": decay_ratio,
                        "ic_yearly_consistency": consistency,
                        "ic_monthly_trend_slope": slope,
                        "ic_2020": yearly_ics.get("2020", np.nan),
                        "ic_2021": yearly_ics.get("2021", np.nan),
                        "ic_2022": yearly_ics.get("2022", np.nan),
                        "ic_2023": yearly_ics.get("2023", np.nan),
                        "ic_2024": yearly_ics.get("2024", np.nan),
                        "ic_2025": yearly_ics.get("2025", np.nan),
                        "ic_2026": yearly_ics.get("2026", np.nan),
                    }
                    rows.append(row)
            
            el = time.time() - t0
            done_icts = sum(1 for r in rows if r["factor"] == factor_name)
            if (i % 5) == 0 or i <= 5:
                print(f"  [{i}/{len(all_factors)}] {factor_name[:22]:<22} full_ic={stat_global.get('mean', np.nan):+.4f}  out_rows={done_icts:>2}  ({el:.0f}s)", flush=True)
            
            # --- periodic save: 每 save_interval 个因子 flush 到 CSV ---
            if i % save_interval == 0 and rows:
                _pdf = pd.DataFrame(rows)
                _base_cols = [c for c in _pdf.columns if not c.startswith('fdr_')]
                _pdf = _pdf[_base_cols]
                _part_start = i - save_interval + 1
                _part_end = i
                _part_path = out_path.with_stem(out_path.stem + f'_part{_part_start:03d}-{_part_end:03d}')
                _pdf.to_csv(_part_path, index=False)
                partial_files.append(str(_part_path))
                rows.clear()
                print(f'  >>> saved {_part_path.name}  rows={len(_pdf)}  ({time.time()-t0:.0f}s)', flush=True)
                sys.stdout.flush()
                
        except Exception as e:
            print(f"  [ERR] {factor_name}: {type(e).__name__}: {e}", flush=True)
    
    # --- flush 剩余 rows ---
    if rows:
        _pdf = pd.DataFrame(rows)
        _base_cols = [c for c in _pdf.columns if not c.startswith('fdr_')]
        _pdf = _pdf[_base_cols]
        _part_path = out_path.with_stem(out_path.stem + f'_part_remainder')
        _pdf.to_csv(_part_path, index=False)
        partial_files.append(str(_part_path))
        rows.clear()
        print(f'  >>> saved remainder {_part_path.name}  rows={len(_pdf)}  ({time.time()-t0:.0f}s)', flush=True)
    sys.stdout.flush()
    
    # --- 合并所有 partial CSV ---
    if partial_files:
        print(f'merging {len(partial_files)} partial files...', flush=True)
        all_parts = []
        for pf in sorted(partial_files):
            all_parts.append(pd.read_csv(pf))
        out_df = pd.concat(all_parts, ignore_index=True)
        print(f'merged: {len(out_df)} rows', flush=True)
    else:
        out_df = pd.DataFrame(rows)
    
    # BH FDR 在每个切片器内做（避免 28 行 × 1 slice）
    from scipy import stats as sp_stats
    out_df["abs_ic_ir_full"] = out_df["ic_ir_full"].abs()
    
    # 全局 FDR
    valid_mask = out_df["ic_p_full"].notna()
    p_vals = out_df.loc[valid_mask, "ic_p_full"].values
    if len(p_vals) > 0:
        order = np.argsort(p_vals)
        n = len(p_vals)
        q = np.zeros(n)
        q[-1] = p_vals[order[-1]] * n / n
        for j in range(n - 2, -1, -1):
            q[j] = min(p_vals[order[j]] * n / (j + 1), q[j + 1])
        q = np.minimum(1, q)
        out_df.loc[valid_mask, "fdr_q_value"] = q[np.argsort(np.argsort(p_vals))]
    out_df["fdr_significant"] = (out_df["fdr_q_value"] < 0.05) if "fdr_q_value" in out_df.columns else False
    
    out_df = out_df.sort_values("abs_ic_ir_full", ascending=False)
    
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(f"\n[OK] saved {out_path} rows={len(out_df)}  in {time.time()-t0:.0f}s")
    
    # --- 清理临时 partial 文件 ---
    for pf in partial_files:
        Path(pf).unlink(missing_ok=True)
    print(f'  cleaned {len(partial_files)} partial files')
    
    print("\n=== Preview ===")
    if not out_df.empty:
        prev = out_df[["factor","slicer","slice","direction","ic_mean_full","ic_ir_full",
                       "ic_first_60pct","ic_last_40pct","ic_decay_ratio","ic_yearly_consistency",
                       "fdr_significant"]].head(15)
        print(prev.to_string(index=False))


    if '_log_f' in dir():
        _log_f.close()
    
if __name__ == "__main__":
    main()
