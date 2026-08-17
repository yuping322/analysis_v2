"""S4: Validators - FDR / Bootstrap / 稳定性 / OOS 验证套件.

设计：

1. **FDR (BH)**：跨所有 (factor, slice) 多重检验校正
2. **Bootstrap**：对子样本重抽 100 次，看 IC 是否稳定
3. **稳定性**：前后两段（如前 60% vs 后 40% 时间）IC 是否一致
4. **OOS**：用前 60% 选因子，后 40% 验证（数据短，仅做示意性 OOS）

输入：cond_ic_v1.csv（来自 explorer.py）
输出：validators_v1.csv，包含每个 (factor, slicer, slice) 的：
- ic_p_value_in, fdr_q_value, fdr_significant
- bootstrap_mean, bootstrap_ci_low, bootstrap_ci_high, bootstrap_stable_frac
- stability_first_half_ic, stability_second_half_ic, stability_diff
- oos_train_ic, oos_test_ic, oos_decay_ratio

用法：
    uv run python3 scripts/cond_ic/validators.py \
        --in scripts/cond_ic/output/cond_ic_v1.csv \
        --out scripts/cond_ic/output/validators_v1.csv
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

from _common import bh_fdr_qvalues
from slicers import CategoricalSlicer, build_all_slicers

from analysis_v2.core import FactorCache

# ---------------- FDR (BH) ----------------

# ---------------- Bootstrap ----------------


def bootstrap_ic_mean(
    factor_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    mask_df: pd.DataFrame,
    n_iter: int = 100,
    seed: int = 42,
    sample_frac: float = 0.7,
    precomputed_ics: np.ndarray | None = None,
) -> dict:
    """对日期子样本重抽，估计 IC mean 的稳定性。

    先预计算每日截面 IC 序列，再对日期索引做 bootstrap 重抽样。
    比逐迭代重新计算 IC 快 ~100x。
    可接收外部 precomputed_ics 避免重复计算。
    """
    rng = np.random.default_rng(seed)
    n_dates = len(factor_df.index)
    if n_dates < 30:
        return {
            "mean": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "frac_positive": np.nan,
            "n_iter": 0,
        }
    n_iter = min(n_iter, 100)
    sample_size = max(20, int(n_dates * sample_frac))

    # Step 1: Pre-compute daily IC series (一次 O(n_dates) 计算)
    if precomputed_ics is not None:
        daily_ics = precomputed_ics
    else:
        daily_ics = _compute_daily_ic_series(factor_df, returns_df, mask_df)

    valid_ics = daily_ics[~np.isnan(daily_ics)]
    if len(valid_ics) < 5:
        return {
            "mean": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "frac_positive": np.nan,
            "n_iter": 0,
        }

    # Step 2: Bootstrap from pre-computed IC series (O(n_iter * sample_size), 无 IC 重算)
    indices = np.arange(len(valid_ics))
    means = []
    for _ in range(n_iter):
        idx = rng.choice(indices, size=sample_size, replace=True)
        means.append(float(np.mean(valid_ics[idx])))

    if not means:
        return {
            "mean": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "frac_positive": np.nan,
            "n_iter": 0,
        }
    arr = np.array(means)
    return {
        "mean": float(np.mean(arr)),
        "ci_low": float(np.percentile(arr, 2.5)),
        "ci_high": float(np.percentile(arr, 97.5)),
        "frac_positive": float((arr > 0).mean())
        if np.mean(arr) > 0
        else float((arr < 0).mean()),
        "n_iter": len(means),
    }


# ---------------- Stability ----------------


def split_stability(
    factor_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    mask_df: pd.DataFrame,
    split: float = 0.6,
    min_dates: int = 20,
    precomputed_ics: np.ndarray | None = None,
) -> dict:
    """前后两段 IC 比较。"""
    if mask_df.empty and precomputed_ics is None:
        return {"first_ic": np.nan, "second_ic": np.nan, "diff": np.nan}
    n = len(factor_df.index)
    if n < 2 * min_dates:
        return {"first_ic": np.nan, "second_ic": np.nan, "diff": np.nan}
    n_split = int(n * split)

    if precomputed_ics is not None:
        n_pre = len(precomputed_ics)
        n_pre_split = int(n_pre * split)
        first_ics = precomputed_ics[:n_pre_split]
        second_ics = precomputed_ics[n_pre_split:]
        first_ic = float(np.nanmean(first_ics)) if len(first_ics) > 0 else np.nan
        second_ic = float(np.nanmean(second_ics)) if len(second_ics) > 0 else np.nan
        diff = (
            second_ic - first_ic
            if not (np.isnan(first_ic) or np.isnan(second_ic))
            else np.nan
        )
        return {"first_ic": first_ic, "second_ic": second_ic, "diff": diff}

    def compute_ic_panel(f_df, r_df, m_df):
        ics = []
        for i in range(len(f_df)):
            f_row = f_df.iloc[i]
            r_row = r_df.iloc[i]
            m_row = (
                m_df.iloc[i].astype(bool)
                if i < len(m_df)
                else pd.Series(True, index=f_row.index)
            )
            valid = f_row.notna() & r_row.notna() & m_row
            if int(valid.sum()) < 30:
                continue
            f = f_row[valid].rank()
            r = r_row[valid].rank()
            if f.std() == 0 or r.std() == 0:
                continue
            ics.append(f.corr(r))
        return float(np.mean(ics)) if len(ics) >= 5 else np.nan

    first_ic = compute_ic_panel(
        factor_df.iloc[:n_split],
        returns_df.iloc[:n_split],
        mask_df.iloc[:n_split] if not mask_df.empty else mask_df,
    )
    second_ic = compute_ic_panel(
        factor_df.iloc[n_split:],
        returns_df.iloc[n_split:],
        mask_df.iloc[n_split:] if not mask_df.empty else mask_df,
    )
    diff = (
        second_ic - first_ic
        if not (np.isnan(first_ic) or np.isnan(second_ic))
        else np.nan
    )
    return {"first_ic": first_ic, "second_ic": second_ic, "diff": diff}


# ---------------- OOS ----------------


def oos_split(
    factor_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    mask_df: pd.DataFrame,
    train_split: float = 0.6,
    min_dates: int = 20,
    precomputed_ics: np.ndarray | None = None,
) -> dict:
    """OOS：前 60% 训练 → 后 40% 测试。"""
    # 在条件 IC 内只是把日期切两段，看 IC 一致性
    res = split_stability(
        factor_df,
        returns_df,
        mask_df,
        split=train_split,
        min_dates=min_dates,
        precomputed_ics=precomputed_ics,
    )
    train_ic = res["first_ic"]
    test_ic = res["second_ic"]
    decay = (
        (test_ic - train_ic) / abs(train_ic)
        if (train_ic and not np.isnan(train_ic) and not np.isnan(test_ic))
        else np.nan
    )
    return {
        "train_ic": train_ic,
        "test_ic": test_ic,
        "decay_ratio": decay,
        "consistent_sign": (
            bool(np.sign(train_ic) == np.sign(test_ic))
            if not (np.isnan(train_ic) or np.isnan(test_ic))
            else False
        ),
    }


# ---------------- Shared IC helper ----------------


def _compute_daily_ic_series(
    factor_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    mask_df: pd.DataFrame,
    min_n_per_dt: int = 30,
) -> np.ndarray:
    """预计算每日截面 IC 序列。返回 np.array，NaN 表示无效日期。"""
    ics = []
    for dt in factor_df.index:
        f_row = factor_df.loc[dt]
        r_row = returns_df.loc[dt]
        if not mask_df.empty:
            m_row = (
                mask_df.loc[dt].astype(bool)
                if dt in mask_df.index
                else pd.Series(True, index=f_row.index)
            )
        else:
            m_row = pd.Series(True, index=f_row.index)
        valid = f_row.notna() & r_row.notna() & m_row
        n_valid = int(valid.sum())
        if n_valid < min_n_per_dt:
            ics.append(np.nan)
            continue
        f = f_row[valid].rank()
        r = r_row[valid].rank()
        if f.std() == 0 or r.std() == 0:
            ics.append(np.nan)
            continue
        ics.append(f.corr(r))
    return np.array(ics, dtype=float)


# ---------------- Main ----------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--in", dest="inp", default="scripts/cond_ic/output/cond_ic_v1_full.csv"
    )
    ap.add_argument("--out", default="scripts/cond_ic/output/validators_v2.csv")
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--end", default="2026-07-31")
    ap.add_argument(
        "--bootstrap-iter",
        type=int,
        default=1000,
        help="Bootstrap 迭代次数（v3 设计 1000）",
    )
    ap.add_argument(
        "--limit", type=int, default=0, help="只跑 Top N (by |ic_ir_in|)，0 = 跑全部"
    )
    args = ap.parse_args()

    cond_path = ROOT / args.inp
    if not cond_path.exists():
        print(f"ERROR: cond_ic csv not found: {cond_path}")
        return

    cond_df = pd.read_csv(cond_path)
    cond_df = cond_df[cond_df["slicer"] != "_GLOBAL_"].copy()
    print(f"loaded {len(cond_df)} (factor, slicer, slice) rows")

    # 限制：只对 top N by |ic_ir_in| 跑 validator (bootstrap)
    if args.limit > 0 and "ic_ir_in" in cond_df.columns:
        cond_df = cond_df.dropna(subset=["ic_ir_in"]).copy()
        cond_df["abs_ir"] = cond_df["ic_ir_in"].abs()
        cond_df = (
            cond_df.sort_values("abs_ir", ascending=False)
            .head(args.limit)
            .reset_index(drop=True)
        )
        print(f"limited to top {len(cond_df)} by |ic_ir_in|")

    cache = FactorCache()
    print("loading returns panel...", flush=True)
    ohlcv = cache.load_market_panel(start=args.start, end=args.end)
    close = ohlcv["close"]
    returns_panel = np.log(close / close.shift(1)).iloc[1:]

    print("building slicers...", flush=True)
    slicers = build_all_slicers(args.start, args.end)

    # 预计算所有 slicer 的 masks（与 explorer 同样逻辑）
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
                        index=returns_panel.index,
                        columns=returns_panel.columns,
                        fill_value=False,
                    )
            slicer_masks[sname] = masks
            print(f"  {sname}: {len(masks)} slices")
        except Exception as e:
            print(f"  {sname} ERR: {type(e).__name__}: {e}")

    # 全部 p_value 取出做 BH FDR
    ps = cond_df["ic_p_value_in"].dropna().values
    qs = bh_fdr_qvalues(ps)
    cond_df["fdr_q_value"] = np.nan
    valid_idx = cond_df["ic_p_value_in"].notna()
    cond_df.loc[valid_idx, "fdr_q_value"] = qs
    cond_df["fdr_significant"] = cond_df["fdr_q_value"] < 0.05

    # 每个 (factor, slicer, slice) 跑 bootstrap + stability + oos
    out_rows = []
    factor_cache_get_cache: dict[str, pd.DataFrame] = {}

    t0 = time.time()
    for _i, row in cond_df.iterrows():
        fname = row["factor"]
        sname = row["slicer"]
        lname = row["slice"]

        try:
            if fname not in factor_cache_get_cache:
                fdf = cache.get(fname, start=args.start, end=args.end)
                if fdf is None or fdf.empty:
                    continue
                factor_cache_get_cache[fname] = fdf
            fdf = factor_cache_get_cache[fname].copy()

            common_dates = fdf.index.intersection(returns_panel.index)
            common_syms = fdf.columns.intersection(returns_panel.columns)
            fdf = fdf.loc[common_dates, common_syms]
            rdt = returns_panel.loc[common_dates, common_syms]

            mask_df = slicer_masks.get(sname, {}).get(lname, pd.DataFrame())
            if mask_df.empty:
                continue
            mask_df = mask_df.loc[common_dates, common_syms]

            # Pre-compute daily IC series once, share across all three validations
            daily_ics = _compute_daily_ic_series(fdf, rdt, mask_df)

            # Bootstrap
            bs = bootstrap_ic_mean(
                fdf, rdt, mask_df, n_iter=args.bootstrap_iter, precomputed_ics=daily_ics
            )

            # Stability
            st = split_stability(fdf, rdt, mask_df, precomputed_ics=daily_ics)

            # OOS
            oos = oos_split(fdf, rdt, mask_df, precomputed_ics=daily_ics)

            new_row = {
                "factor": fname,
                "slicer": sname,
                "slice": lname,
                "fdr_q_value": row.get("fdr_q_value", np.nan),
                "fdr_significant": row.get("fdr_significant", False),
                "ic_mean_in": row.get("ic_mean_in", np.nan),
                "ic_ir_in": row.get("ic_ir_in", np.nan),
                "bootstrap_mean": bs["mean"],
                "bootstrap_ci_low": bs["ci_low"],
                "bootstrap_ci_high": bs["ci_high"],
                "bootstrap_stable_frac": bs["frac_positive"],
                "stability_first_ic": st["first_ic"],
                "stability_second_ic": st["second_ic"],
                "stability_diff": st["diff"],
                "oos_train_ic": oos["train_ic"],
                "oos_test_ic": oos["test_ic"],
                "oos_decay_ratio": oos["decay_ratio"],
                "oos_consistent_sign": oos["consistent_sign"],
                "n_dates_in": row.get("n_dates", 0),
            }
            out_rows.append(new_row)
            if (len(out_rows) % 10) == 0:
                el = time.time() - t0
                print(
                    f"  [{len(out_rows)}/{len(cond_df)}] {fname[:18]:<18} {sname[:15]:<15} {lname[:10]::<10}  bs={bs['mean']:+.4f} oos={oos['test_ic']:+.4f}  ({el:.1f}s)",
                    flush=True,
                )
        except Exception as e:
            print(
                f"  [ERR] {fname} {sname} {lname}: {type(e).__name__}: {e}", flush=True
            )

    out_df = pd.DataFrame(out_rows)
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(f"\n[OK] saved {out_path} rows={len(out_df)}")

    if not out_df.empty:
        print("\n=== Top 10 by bootstrap mean IC (stable) ===")
        top = out_df.dropna(subset=["bootstrap_mean"]).copy()
        top["abs_bs"] = top["bootstrap_mean"].abs()
        top = top.sort_values("abs_bs", ascending=False).head(10)
        cols = [
            "factor",
            "slicer",
            "slice",
            "ic_ir_in",
            "bootstrap_mean",
            "bootstrap_ci_low",
            "bootstrap_ci_high",
            "bootstrap_stable_frac",
            "fdr_significant",
            "oos_test_ic",
            "oos_consistent_sign",
        ]
        print(top[cols].to_string(index=False))


if __name__ == "__main__":
    main()
