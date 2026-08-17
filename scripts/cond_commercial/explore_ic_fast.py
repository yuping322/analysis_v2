"""Phase B3 (优化): 商业独有因子 IC explorer.

目标:
- catalog 中商业独有 + cov>=0.3 的 ~18 个高质量因子
- alpha101_* 商业独有家族 (cov>=0.3 的前 N 个)
- alpha191_* (cov 较低但商业独有)
- 仅跑全局 IC + 自分位 + log_cap_q5 (向量化, 无 slicer build)
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/cond_commercial"))

from commercial_loader import get as c_get
from commercial_loader import load_market_panel

OUT = Path(__file__).resolve().parent / "output"
CATALOG = OUT / "catalog.csv"


def daily_rank_ic_mat(f_mat: np.ndarray, r_mat: np.ndarray) -> np.ndarray:
    T, _N = f_mat.shape
    out = np.full(T, np.nan)
    for t in range(T):
        m = ~np.isnan(f_mat[t]) & ~np.isnan(r_mat[t])
        if m.sum() < 30:
            continue
        f_r = scipy_stats.rankdata(f_mat[t][m])
        r_r = scipy_stats.rankdata(r_mat[t][m])
        if f_r.std() == 0 or r_r.std() == 0:
            continue
        out[t] = np.corrcoef(f_r, r_r)[0, 1]
    return out


def quintile_masks(f_mat: np.ndarray, q: int = 5) -> list[np.ndarray]:
    T, N = f_mat.shape
    masks = [np.zeros((T, N), dtype=bool) for _ in range(q)]
    for t in range(T):
        valid = ~np.isnan(f_mat[t])
        if valid.sum() < q * 20:
            continue
        ranks = pd.Series(f_mat[t]).rank(method="first").values
        try:
            bins = pd.qcut(ranks, q=q, labels=False, duplicates="drop")
        except Exception:
            continue
        for qi in range(q):
            masks[qi][t] = bins == qi
    return masks


def ics_in_mask(f_mat, r_mat, m5):
    T = f_mat.shape[0]
    out = []
    for t in range(T):
        m = m5[t] & ~np.isnan(f_mat[t]) & ~np.isnan(r_mat[t])
        if m.sum() < 30:
            continue
        fvr = scipy_stats.rankdata(f_mat[t][m])
        rvr = scipy_stats.rankdata(r_mat[t][m])
        if fvr.std() == 0 or rvr.std() == 0:
            continue
        out.append(np.corrcoef(fvr, rvr)[0, 1])
    return np.array(out)


def ics_summary(ics):
    valid = ics[~np.isnan(ics)]
    if len(valid) < 10:
        return None
    ic_mean = float(np.mean(valid))
    ic_std = float(np.std(valid, ddof=1)) if len(valid) > 1 else 0.0
    ic_ir = ic_mean / ic_std if ic_std > 0 else 0.0
    t_stat = ic_mean / (ic_std / np.sqrt(len(valid))) if ic_std > 0 else 0.0
    p_val = (
        2 * (1 - scipy_stats.t.cdf(abs(t_stat), df=len(valid) - 1))
        if len(valid) > 2
        else 1.0
    )
    return {
        "ic_mean": ic_mean,
        "ic_ir": ic_ir,
        "ic_p_value": float(p_val),
        "pos_frac": float(np.mean(valid > 0)),
        "n_dates": len(valid),
        "ic_std": ic_std,
    }


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2024-01-01")
    p.add_argument("--end", default="2026-07-01")
    p.add_argument("--n-alpha", type=int, default=20, help="alpha101 因子数")
    p.add_argument("--n-alpha191", type=int, default=10, help="alpha191 因子数")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    t0 = time.time()
    out_csv = Path(args.out) if args.out else (OUT / "commercial_only_ic.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    # === 1. 选目标 ===
    cat = pd.read_csv(CATALOG)
    not_local = ~cat["in_local_cache"]
    high_cov = cat["coverage"] >= 0.3

    financial_only = cat[
        not_local & high_cov & (cat["category"] == "fundamental")
    ].sort_values("coverage", ascending=False)
    misc_only = cat[
        not_local
        & high_cov
        & ~cat["category"].isin(
            ["fundamental", "alpha101", "alpha191", "composite", "market_ohlcv"]
        )
    ].sort_values("coverage", ascending=False)
    high_priority = pd.concat([financial_only, misc_only]).drop_duplicates(
        subset="factor"
    )

    a101 = (
        cat[not_local & cat["factor"].str.startswith("alpha101_")]
        .sort_values("coverage", ascending=False)
        .head(args.n_alpha)
    )
    a191 = (
        cat[not_local & cat["factor"].str.startswith("alpha191_")]
        .sort_values("coverage", ascending=False)
        .head(args.n_alpha191)
    )

    targets = (
        list(high_priority["factor"]) + list(a101["factor"]) + list(a191["factor"])
    )
    print(
        f"目标因子: {len(targets)} (high-cov独有 {len(high_priority)} + alpha101 top {len(a101)} + alpha191 top {len(a191)})"
    )

    # === 2. 加载 close / rets ===
    print("\n加载 close / returns...")
    ohlcv = load_market_panel(args.start, args.end)
    close = ohlcv.get("close")
    if close is None or close.empty:
        print("[FAIL] 无 close")
        return
    rets = c_get("future_return_1d", args.start, args.end)
    if rets is None or rets.empty:
        rets = close.pct_change().shift(-1)
    log_close = np.log(close.clip(lower=0.5))
    common_dates = close.index.intersection(rets.index)
    common_cols = close.columns.intersection(rets.columns)
    print(f"common dates: {len(common_dates)}, common cols: {len(common_cols)}")

    # === 3. 评估 ===
    r_panel = rets.loc[common_dates, common_cols]
    lc_panel = log_close.loc[common_dates, common_cols]
    r_mat = r_panel.values
    lc_mat = lc_panel.values
    lc_masks_global = quintile_masks(lc_mat, q=5)

    rows = []
    log_path = OUT / "explore_ic_fast.log"
    log_f = open(log_path, "w")
    n_done = 0
    for i, fname in enumerate(targets):
        fs = time.time()
        panel = c_get(fname, args.start, args.end)
        if panel is None or panel.empty:
            log_f.write(f"[SKIP] {fname}\n")
            continue
        cd = panel.index.intersection(common_dates)
        cc = panel.columns.intersection(common_cols)
        if len(cd) < 30 or len(cc) < 30:
            log_f.write(f"[SKIP] {fname}: d={len(cd)} c={len(cc)}\n")
            continue
        f_mat = panel.loc[cd, cc].values
        r_sub = r_panel.loc[cd, cc].values
        lc_sub = lc_panel.loc[cd, cc].values
        n_train = int(len(cd) * 0.6)

        # 全局
        ics = daily_rank_ic_mat(f_mat, r_sub)
        s = ics_summary(ics)
        if s:
            valid = ics[~np.isnan(ics)]
            tr = valid[:n_train]
            te = valid[n_train:]
            rows.append(
                {
                    "factor": fname,
                    "slicer": "_GLOBAL_",
                    "slice": "_ALL_",
                    "category": cat[cat.factor == fname].category.iloc[0]
                    if (cat.factor == fname).any()
                    else "?",
                    **s,
                    "train_ic": float(np.mean(tr)) if len(tr) > 0 else np.nan,
                    "test_ic": float(np.mean(te)) if len(te) > 0 else np.nan,
                }
            )
        # 自分位
        sq_masks = quintile_masks(f_mat, q=5)
        for qi in range(5):
            ic_q = ics_in_mask(f_mat, r_sub, sq_masks[qi])
            s2 = ics_summary(ic_q)
            if s2:
                tr = ic_q[:n_train]
                te = ic_q[n_train:]
                rows.append(
                    {
                        "factor": fname,
                        "slicer": "self_q5",
                        "slice": f"Q{qi + 1}",
                        "category": cat[cat.factor == fname].category.iloc[0]
                        if (cat.factor == fname).any()
                        else "?",
                        **s2,
                        "train_ic": float(np.mean(tr)) if len(tr) > 0 else np.nan,
                        "test_ic": float(np.mean(te)) if len(te) > 0 else np.nan,
                    }
                )
        # log_cap 切片
        for qi in range(5):
            lc_m_local = quintile_masks(lc_sub, q=5)[qi]
            ic_q = ics_in_mask(f_mat, r_sub, lc_m_local)
            s3 = ics_summary(ic_q)
            if s3:
                tr = ic_q[:n_train]
                te = ic_q[n_train:]
                rows.append(
                    {
                        "factor": fname,
                        "slicer": "log_cap_q5",
                        "slice": f"Q{qi + 1}",
                        "category": cat[cat.factor == fname].category.iloc[0]
                        if (cat.factor == fname).any()
                        else "?",
                        **s3,
                        "train_ic": float(np.mean(tr)) if len(tr) > 0 else np.nan,
                        "test_ic": float(np.mean(te)) if len(te) > 0 else np.nan,
                    }
                )
        elapsed = time.time() - t0
        fel = time.time() - fs
        n_done += 1
        if n_done % 5 == 0 or n_done == len(targets):
            msg = f"[{n_done}/{len(targets)}] {fname[:25]:<25} ({fel:.2f}s) elapsed={elapsed:.0f}s rows={len(rows)}"
            print(msg)
            log_f.write(msg + "\n")
            log_f.flush()
    log_f.close()

    if not rows:
        print("[FAIL] 0 行")
        return

    df = pd.DataFrame(rows)
    # FDR
    p_vals = df["ic_p_value"].fillna(1.0).values
    n = len(p_vals)
    order = np.argsort(p_vals)
    q = np.ones(n)
    q_min = 1.0
    for i in range(n - 1, -1, -1):
        qi = p_vals[order[i]] * n / (i + 1)
        q_min = min(q_min, qi)
        q[order[i]] = q_min
    df["fdr_q_value"] = q
    df["fdr_significant"] = q < 0.05
    n_fdr = int(df["fdr_significant"].sum())

    df.to_csv(out_csv, index=False)
    print(
        f"\n[OK] 保存 {out_csv}: {len(df)} 行, FDR 显著 {n_fdr}/{len(df)} ({n_fdr / len(df) * 100:.1f}%)"
    )

    # === 报告 ===
    print("\n" + "=" * 80)
    print("=== Top 20 by |IC_mean| (任意 slicer) ===")
    top = df.dropna(subset=["ic_mean"]).copy()
    top["abs_ic"] = top["ic_mean"].abs()
    top = top.sort_values("abs_ic", ascending=False).head(20)
    for _, r in top.iterrows():
        sig = "***" if r.get("fdr_significant") else "  "
        print(
            f"  {sig} {r['factor'][:25]:<25} {r['slicer'][:10]:<10} {str(r['slice'])[:6]:<6} "
            f"IC={r['ic_mean']:+.4f} IR={r['ic_ir']:.2f} n={r['n_dates']:>3} "
            f"train={r['train_ic']:+.4f} test={r['test_ic']:+.4f}"
        )

    print("\n=== 商业独有 (non-alpha) Top 15 全局 IC ===")
    non_alpha = df[
        (df["slicer"] == "_GLOBAL_") & (~df["factor"].str.startswith("alpha"))
    ].copy()
    non_alpha = non_alpha.sort_values(
        "ic_mean", key=lambda s: s.abs(), ascending=False
    ).head(15)
    for _, r in non_alpha.iterrows():
        print(
            f"  IC={r['ic_mean']:+.4f} IR={r['ic_ir']:.2f} train={r['train_ic']:+.4f} test={r['test_ic']:+.4f}  [{r['category']}] {r['factor']}"
        )

    if len(a101):
        print("\n=== alpha101 Top 15 全局 IC ===")
        a101_glob = df[
            (df["slicer"] == "_GLOBAL_") & (df["factor"].str.startswith("alpha101_"))
        ].copy()
        a101_glob = a101_glob.sort_values(
            "ic_mean", key=lambda s: s.abs(), ascending=False
        ).head(15)
        for _, r in a101_glob.iterrows():
            print(
                f"  IC={r['ic_mean']:+.4f} IR={r['ic_ir']:.2f} train={r['train_ic']:+.4f} test={r['test_ic']:+.4f}  {r['factor']}"
            )

    print(f"\n总耗时: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
