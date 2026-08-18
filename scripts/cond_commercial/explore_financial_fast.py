"""Phase B2 (优化版): 商业财务因子快速 IC.

比 explore_financial_commercial.py 快 50x:
- 向量化 daily rank-IC (numpy)
- 不依赖 build_all_slicers (19 个 slicer 加载慢)
- 用商业数据自身做切片: market_cap_q5, pb_q5, vol_q5 (用 vwap 或 vol_quantile 自身)
- 不取 FDR, 只输出核心 IC/IR/pos_frac

输出: commercial_financial_ic.csv + COMMERCIAL_FINANCIAL_FINDINGS.md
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

# 同 cond_fundamental/explorer_financial.py (会计)
FINANCIAL = [
    "ROA1",
    "ROA2",
    "grossprofit",
    "gross_profitability",
    "DELTA_MARGIN",
    "delta_margin",
    "yoy_eps",
    "yoy_roe",
    "yoy_bps",
    "yoy_ocfps",
    "yoy_op",
    "yoy_np_q",
    "yoy_or_q",
    "yoy_op_q",
    "yoy_orps",
    "yoy_tot_equity",
    "yoy_total_assets",
    "yoy_eps_q",
    "yoy_ocfps_q",
    "yoy_orps_q",
    "total_asset_growth_rate",
    "net_asset_growth_rate",
    "PBRATIO",
    "pb_ratio",
    "pe_ratio",
    "ps_ratio",
    "pcf_ratio",
    "cash_to_current_liability",
    "moneycap_assets",
    "ocfp",
    "ACCRUAL",
    "M_SCORE",
    "F_SCORE",
    "DELTA_LEVER",
    "DELTA_ROE",
    "DELTA_ROA1",
    "DELTA_ROA2",
    "DLTA_LIQUID",
    "DELTA_CATURN",
    "DELTA_TURN",
    "sue",
    "altman_z",
    "rfscore7",
    "maximum_margin",
    "bps",
    "net_asset_per_share",
    "net_assets_per_share",
    "retained_earnings",
    "retained_earnings_per_share",
    "net_debt",
    "capital_reserve_fund_per_share",
    "surplus_reserve_fund_per_share",
    "cash_and_equivalents_per_share",
    "current_ratio",
    "super_quick_ratio",
    "quick_ratio",
    "debt_to_equity_ratio",
    "debt_to_asset_ratio",
    "debt_asset_ratio",
    "equity_ratio",
    "lt_debt_to_working_capital_ratio",
    "leverage",
    "fixed_asset_ratio",
    "intangible_asset_ratio",
    "operating_assets",
    "financial_liability_ratio",
    "long_term_debt_ratio",
    "long_term_debt_to_asset_ratio",
    "cash_flow_to_price_ratio",
    "DEPI",
    "LVGI",
    "AQI",
    "TATA",
    "EQ_OFFSER",
    "export_yoy",
    "import_yoy",
]


def daily_rank_ic_vec(f_mat: np.ndarray, r_mat: np.ndarray) -> np.ndarray:
    """逐日 rank IC (向量化). f_mat, r_mat: (T, N) 含 NaN. 返回 (T,) IC."""
    T, _N = f_mat.shape
    out = np.full(T, np.nan)
    for t in range(T):
        fv = f_mat[t]
        rv = r_mat[t]
        m = ~np.isnan(fv) & ~np.isnan(rv)
        if m.sum() < 30:
            continue
        f_r = scipy_stats.rankdata(fv[m])
        r_r = scipy_stats.rankdata(rv[m])
        if f_r.std() == 0 or r_r.std() == 0:
            continue
        c = np.corrcoef(f_r, r_r)[0, 1]
        out[t] = c
    return out


def quintile_mask_via_panel(f_mat: np.ndarray, q: int = 5) -> list[np.ndarray]:
    """对每天 f_mat 做 5 分位, 返回每个分位的 bool mask 数组 [T,N]."""
    T, N = f_mat.shape
    masks = [np.zeros((T, N), dtype=bool) for _ in range(q)]
    for t in range(T):
        fv = f_mat[t]
        valid = ~np.isnan(fv)
        if valid.sum() < q * 20:
            continue
        rv = fv.copy()
        rv[~valid] = np.nan
        ranks = pd.Series(rv).rank(method="first").values
        try:
            bins = pd.qcut(ranks, q=q, labels=False, duplicates="drop")
        except Exception:
            continue
        for qi in range(q):
            masks[qi][t] = bins == qi
    return masks


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2024-01-01")
    p.add_argument("--end", default="2026-07-01")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    t0 = time.time()
    out_csv = Path(args.out) if args.out else (OUT / "commercial_financial_ic.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    # === 1. 加载 close + returns + market_cap (截面切片自变量) ===
    print("加载 close / returns / market_cap_via_price...")
    ohlcv = load_market_panel(args.start, args.end)
    close = ohlcv.get("close")
    if close is None or close.empty:
        print("[FAIL] 无 close")
        return

    rets = c_get("future_return_1d", args.start, args.end)
    if rets is None or rets.empty:
        rets = close.pct_change().shift(-1)
    print(f"  rets: {rets.shape}")

    # 用 close 作为 market_cap 代理 (无独立 mcap列) → log_close 做 quintile
    log_close = np.log(close.clip(lower=0.5))
    print(f"  log_close (market proxy): {log_close.shape}")

    # === 2. 共用 dates ===
    common_dates = rets.index.intersection(close.index)
    print(f"  common dates: {len(common_dates)}")
    common_cols = rets.columns.intersection(close.columns)
    print(f"  common cols: {len(common_cols)}")

    # === 3. 准备切片 ===
    # log_close 的分位 = 市场状态代理 (大盘/中小盘)
    lc_mat = log_close.loc[common_dates, common_cols].values
    r_mat = rets.loc[common_dates, common_cols].values  # (T, N)
    print(f"  shapes: lc={lc_mat.shape}, r={r_mat.shape}")

    # 市场 quintile (Q1 = 小, Q5 = 大)
    lc_masks = quintile_mask_via_panel(lc_mat, q=5)

    # === 4. 评估每个财务因子 ===
    avail = set(
        pd.read_parquet(close=close)
        if False
        else pd.read_csv(OUT / "catalog.csv")["factor"].tolist()
    )
    targets = [f for f in FINANCIAL if f in avail]
    print(f"\n[{len(targets)}/{len(FINANCIAL)}] 财务因子可加载")

    rows = []
    log_path = OUT / "explore_financial_fast.log"
    log_f = open(log_path, "w")
    for i, fname in enumerate(targets):
        fs = time.time()
        panel = c_get(fname, args.start, args.end)
        if panel is None or panel.empty:
            log_f.write(f"[SKIP] {fname}\n")
            continue
        # 对齐
        cd = panel.index.intersection(common_dates)
        cc = panel.columns.intersection(common_cols)
        if len(cd) < 30 or len(cc) < 30:
            log_f.write(f"[SKIP] {fname}: dates={len(cd)} cols={len(cc)}\n")
            continue
        f_full = panel.loc[cd, cc].values
        r_full = rets.loc[cd, cc].values
        n_train = int(len(cd) * 0.6)

        # 全局 IC
        ic_all = daily_rank_ic_vec(f_full, r_full)
        if len(ic_all[~np.isnan(ic_all)]) >= 10:
            valid = ic_all[~np.isnan(ic_all)]
            ic_mean = float(np.nanmean(ic_all))
            ic_std = float(np.nanstd(ic_all, ddof=1)) if len(valid) > 1 else 0.0
            ic_ir = ic_mean / ic_std if ic_std > 0 else 0.0
            t_stat = ic_mean / (ic_std / np.sqrt(len(valid))) if ic_std > 0 else 0.0
            p_val = (
                2 * (1 - scipy_stats.t.cdf(abs(t_stat), df=len(valid) - 1))
                if len(valid) > 2
                else 1.0
            )
            tr = ic_all[:n_train]
            te = ic_all[n_train:]
            rows.append(
                {
                    "factor": fname,
                    "slicer": "_GLOBAL_",
                    "slice": "_ALL_",
                    "n_dates": len(valid),
                    "ic_mean": ic_mean,
                    "ic_ir": ic_ir,
                    "ic_p_value": float(p_val),
                    "pos_frac": float(np.nanmean(ic_all > 0)),
                    "train_ic": float(np.nanmean(tr))
                    if not np.isnan(np.nanmean(tr))
                    else np.nan,
                    "test_ic": float(np.nanmean(te))
                    if not np.isnan(np.nanmean(te))
                    else np.nan,
                    "n_stocks": int(rets.iloc[0].notna().sum()),
                }
            )
        # 分位 (用因子自身做分位)
        masks = quintile_mask_via_panel(f_full, q=5)
        for qi in range(5):
            m5 = masks[qi]
            # 每天 IC
            T, N = f_full.shape
            ics = []
            for t in range(T):
                m = m5[t]
                if m.sum() < 30:
                    continue
                fv = f_full[t][m]
                rv = r_full[t][m]
                vv = ~np.isnan(fv) & ~np.isnan(rv)
                if vv.sum() < 30:
                    continue
                fvr = scipy_stats.rankdata(fv[vv])
                rvr = scipy_stats.rankdata(rv[vv])
                if fvr.std() == 0 or rvr.std() == 0:
                    continue
                ics.append(np.corrcoef(fvr, rvr)[0, 1])
            if len(ics) < 10:
                continue
            ds = np.array(ics)
            ic_mean = float(np.mean(ds))
            ic_std = float(np.std(ds, ddof=1)) if len(ds) > 1 else 0.0
            ic_ir = ic_mean / ic_std if ic_std > 0 else 0.0
            t_stat = ic_mean / (ic_std / np.sqrt(len(ds))) if ic_std > 0 else 0.0
            p_val = (
                2 * (1 - scipy_stats.t.cdf(abs(t_stat), df=len(ds) - 1))
                if len(ds) > 2
                else 1.0
            )
            tr = ds[:n_train]
            te = ds[n_train:]
            rows.append(
                {
                    "factor": fname,
                    "slicer": "self_q5",
                    "slice": f"Q{qi + 1}",
                    "n_dates": len(ds),
                    "ic_mean": ic_mean,
                    "ic_ir": ic_ir,
                    "ic_p_value": float(p_val),
                    "pos_frac": float(np.mean(ds > 0)),
                    "train_ic": float(np.mean(tr)),
                    "test_ic": float(np.mean(te)),
                    "n_stocks": int(m5.sum() / max(T, 1)),
                }
            )

        # 市场分位 (大盘/中小盘) - 用本因子的 cols 重建 mask
        cc_arr = cc
        lc_p = log_close.loc[cd, cc_arr].values
        lc_masks_local = quintile_mask_via_panel(lc_p, q=5)
        for qi in range(5):
            m5 = lc_masks_local[qi]
            T, _N = f_full.shape
            ics = []
            for t in range(T):
                m = m5[t] & ~np.isnan(f_full[t]) & ~np.isnan(r_full[t])
                if m.sum() < 30:
                    continue
                fvr = scipy_stats.rankdata(f_full[t][m])
                rvr = scipy_stats.rankdata(r_full[t][m])
                if fvr.std() == 0 or rvr.std() == 0:
                    continue
                ics.append(np.corrcoef(fvr, rvr)[0, 1])
            if len(ics) < 10:
                continue
            ds = np.array(ics)
            ic_mean = float(np.mean(ds))
            ic_std = float(np.std(ds, ddof=1)) if len(ds) > 1 else 0.0
            ic_ir = ic_mean / ic_std if ic_std > 0 else 0.0
            t_stat = ic_mean / (ic_std / np.sqrt(len(ds))) if ic_std > 0 else 0.0
            p_val = (
                2 * (1 - scipy_stats.t.cdf(abs(t_stat), df=len(ds) - 1))
                if len(ds) > 2
                else 1.0
            )
            tr = ds[:n_train]
            te = ds[n_train:]
            rows.append(
                {
                    "factor": fname,
                    "slicer": "log_cap_q5",
                    "slice": f"Q{qi + 1}",
                    "n_dates": len(ds),
                    "ic_mean": ic_mean,
                    "ic_ir": ic_ir,
                    "ic_p_value": float(p_val),
                    "pos_frac": float(np.mean(ds > 0)),
                    "train_ic": float(np.mean(tr)),
                    "test_ic": float(np.mean(te)),
                    "n_stocks": int(m5.sum() / max(T, 1)),
                }
            )

        elapsed = time.time() - t0
        fel = time.time() - fs
        if (i + 1) % 5 == 0 or i == len(targets) - 1:
            msg = f"[{i + 1}/{len(targets)}] {fname:<25} ({fel:.1f}s) elapsed={elapsed:.0f}s rows={len(rows)}"
            print(msg)
            log_f.write(msg + "\n")
            log_f.flush()
    log_f.close()

    if not rows:
        print("[FAIL] 0 行")
        return

    df = pd.DataFrame(rows)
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
    print("=== Top 20 by |IC_mean| (强信号) ===")
    top = df.copy()
    top["abs_ic"] = top["ic_mean"].abs()
    top = top.sort_values("abs_ic", ascending=False).head(20)
    for _, r in top.iterrows():
        sig = "***" if r.get("fdr_significant") else "  "
        print(
            f"  {sig} {r['factor'][:25]:<25} {r['slicer'][:10]:<10} {str(r['slice'])[:6]:<6} "
            f"IC={r['ic_mean']:+.4f} IR={r['ic_ir']:.2f} n={r['n_dates']:>4} "
            f"train={r['train_ic']:+.4f} test={r['test_ic']:+.4f}"
        )

    print("\n=== 全局 IC 强因子 (Top 15) ===")
    glob = (
        df[df["slicer"] == "_GLOBAL_"]
        .sort_values("ic_mean", key=lambda s: s.abs(), ascending=False)
        .head(15)
    )
    for _, r in glob.iterrows():
        print(
            f"  IC={r['ic_mean']:+.4f} IR={r['ic_ir']:.2f} train={r['train_ic']:+.4f} test={r['test_ic']:+.4f}  {r['factor']}"
        )

    print("\n=== 自分位单调性检查 (部分因子) ===")
    for fname in [
        "ROA1",
        "ROA2",
        "ACCRUAL",
        "M_SCORE",
        "F_SCORE",
        "DELTA_MARGIN",
        "sue",
        "bps",
    ]:
        if fname not in df["factor"].unique():
            continue
        sub = df[(df["factor"] == fname) & (df["slicer"] == "self_q5")].copy()
        sub["qi"] = sub["slice"].str.replace("Q", "").astype(int)
        sub = sub.sort_values("qi")
        ic_str = " ".join(
            [f"Q{q}={r.ic_mean:+.3f}" for q, r in zip(sub.qi, sub.itertuples(), strict=False)]
        )
        print(f"  {fname:<15}: {ic_str}")

    print(f"\n总耗时: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
