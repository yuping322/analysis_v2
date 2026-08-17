"""Phase B3: 商业独有因子 IC explorer (复用 cond_ic/slicers).

读 scripts/cond_commercial/output/catalog.csv 选:
- 商业独有 (not in FactorCache) + cov >= 0.3 : 18 个 (ACCURAL, ROA1/2 等)
- alpha101_* (56 个, 用 2024+ schema)
- alpha191_* (191 个, 大多只在 2026 部分数据)
共 ~250 个商业独有因子,对每个跑全局 IC + 4 维切片条件 IC。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/cond_ic"))
sys.path.insert(0, str(ROOT / "scripts/cond_commercial"))

from commercial_loader import get as c_get
from commercial_loader import load_market_panel
from slicers import CategoricalSlicer, build_all_slicers

CATALOG = Path(__file__).resolve().parent / "output" / "catalog.csv"
OUT = Path(__file__).resolve().parent / "output"


def load_target_factors() -> list[str]:
    df = pd.read_csv(CATALOG)
    # 优先组: 商业独有 cov>=0.3
    cand = df[(~df["in_local_cache"]) & (df["coverage"] >= 0.3)].sort_values(
        "coverage", ascending=False
    )
    out = list(cand["factor"])
    # 其次: alpha101 (商业独有家族)
    a101 = df[
        (df["factor"].str.startswith("alpha101_")) & (~df["in_local_cache"])
    ].sort_values("coverage", ascending=False)
    out += list(a101["factor"])
    # 再其次: alpha191 (只在 2026 少量数据)
    a191 = df[
        (df["factor"].str.startswith("alpha191_")) & (~df["in_local_cache"])
    ].sort_values("coverage", ascending=False)
    out += list(a191["factor"])
    return out


def bh_fdr_qvalues(p_values: np.ndarray) -> np.ndarray:
    n = len(p_values)
    if n == 0:
        return np.array([])
    order = np.argsort(p_values)
    p_sorted = p_values[order]
    q = np.ones(n)
    cumulative_min = 1.0
    for i in range(n - 1, -1, -1):
        q_i = p_sorted[i] * n / (i + 1)
        cumulative_min = min(cumulative_min, q_i)
        q[order[i]] = cumulative_min
    return q


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2024-01-01")
    p.add_argument("--end", default="2026-07-21")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument(
        "--include-alpha",
        default="auto",
        help="alpha101+alpha191 因子: 'auto'(高 cov 前 30)|'all'|0/空=跳过",
    )
    p.add_argument("--out", default=None)
    args = p.parse_args()

    t0 = time.time()
    out_path = Path(args.out) if args.out else (OUT / "commercial_ic_full.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    targets = load_target_factors()
    print(f"候选商业独有因子 (high cov ∪ alpha101 ∪ alpha191): {len(targets)}")
    if args.include_alpha == "all":
        pass
    elif args.include_alpha == "auto":
        # alpha 保留前 30 by coverage (避免 191 个都跑浪费时间)
        alphas = sorted([t for t in targets if t.startswith("alpha")], key=lambda x: x)
        non_alpha = [t for t in targets if not t.startswith("alpha")]
        targets = non_alpha + alphas[:30]
    elif not args.include_alpha:
        targets = [t for t in targets if not t.startswith("alpha")]
    print(f"实际目标: {len(targets)} 个")

    if args.limit and args.limit < len(targets):
        targets = targets[: args.limit]
        print(f"--limit: 跑前 {args.limit} 个")

    # 4 维精简 slicer (cond_ic/explorer_v2.py 同款)
    print(f"\n窗口: {args.start} ~ {args.end}")
    all_slicers = build_all_slicers(args.start, args.end)
    slicer_names = [
        n
        for n, s in all_slicers.items()
        if s is not None
        and n in {"market_cap_q5", "pb_q5", "pe_q5", "ps_q5", "dv_ttm_q5"}
    ]
    print(f"使用 slicer ({len(slicer_names)}): {slicer_names}")

    print("\n[1] 预计算掩码...")
    ohlcv = load_market_panel(args.start, args.end)
    close_ref = ohlcv.get("close", pd.DataFrame())
    if close_ref.empty:
        print("[FAIL] 无行情")
        return
    slicer_masks: dict = {}
    for sname, slicer in all_slicers.items():
        if slicer is None or sname not in slicer_names:
            continue
        try:
            if isinstance(slicer, CategoricalSlicer):
                masks = slicer.slice_panel(reference_panel=close_ref)
            else:
                masks = slicer.slice_panel()
        except Exception as e:
            print(f"  [SKIP] {sname}: {e}")
            continue
        if masks:
            slicer_masks[sname] = masks
            print(f"  {sname}: {len(masks)} 切片")

    print("\n[2] 加载收益 future_return_1d...")
    rets = c_get("future_return_1d", args.start, args.end)
    if rets is None or rets.empty:
        # fallback
        close = c_get("close", args.start, args.end) or c_get(
            "price_no_fq", args.start, args.end
        )
        rets = close.pct_change().shift(-1) if close is not None else None
    if rets is None or rets.empty:
        print("[FAIL] 无收益")
        return
    print(f"  rets shape: {rets.shape}")

    print(f"\n[3] 计算 IC ({len(targets)} 因子 × {len(slicer_masks)} 维度)")
    print("-" * 80)
    log_path = OUT / "explore_ic_commercial.log"
    log_f = open(log_path, "w")
    all_rows = []
    for i, fname in enumerate(targets):
        f_start = time.time()
        try:
            panel = c_get(fname, args.start, args.end)
            if panel is None or panel.empty:
                log_f.write(f"[SKIP] {fname}: empty\n")
                continue
            common = panel.index.intersection(rets.index)
            if len(common) < 30:
                log_f.write(f"[SKIP] {fname}: dates={len(common)}\n")
                continue
            f_al = panel.loc[common]
            r_al = rets.loc[common]
            common_cols = f_al.columns.intersection(r_al.columns)
            n_train = int(len(common) * 0.6)
            # === 全局 IC ===
            ics = []
            for d in common:
                xv = f_al.loc[d].dropna()
                yv = r_al.loc[d].reindex(xv.index).dropna()
                xv = xv.reindex(yv.index)
                if len(xv) < 30:
                    continue
                if xv.std() == 0 or yv.std() == 0:
                    continue
                ics.append(float(xv.rank().corr(yv.rank())))
            if len(ics) >= 10:
                ds = pd.Series(ics)
                ic_mean = float(ds.mean())
                ic_std = float(ds.std()) if len(ds) > 1 else 0.0
                ic_ir = ic_mean / ic_std if ic_std > 0 else 0.0
                t_stat = ic_mean / (ic_std / np.sqrt(len(ds))) if ic_std > 0 else 0.0
                p_value = (
                    2 * (1 - scipy_stats.t.cdf(abs(t_stat), df=len(ds) - 1))
                    if len(ds) > 2
                    else 1.0
                )
                train = ds.iloc[:n_train]
                test = ds.iloc[n_train:]
                all_rows.append(
                    {
                        "factor": fname,
                        "slicer": "_GLOBAL_",
                        "slice": "_ALL_",
                        "n_dates": len(ds),
                        "ic_mean": ic_mean,
                        "ic_ir": ic_ir,
                        "ic_p_value": p_value,
                        "pos_frac": float((ds > 0).mean()),
                        "train_ic": float(train.mean()),
                        "test_ic": float(test.mean()),
                        "n_stocks": int(rets.iloc[0].notna().sum()),
                    }
                )
            # === 切片 IC ===
            for sname, masks in slicer_masks.items():
                for slice_name, mask in masks.items():
                    if mask is None or mask.empty:
                        continue
                    try:
                        mask_al = (
                            mask.reindex(index=common, columns=common_cols)
                            .fillna(False)
                            .astype(bool)
                        )
                        n_pos = int(mask_al.values.sum())
                        if n_pos < 1000:
                            continue
                        daily_ics = []
                        for d in common:
                            m = mask_al.loc[d]
                            f_row = f_al.loc[d][m]
                            r_row = r_al.loc[d][m]
                            valid = f_row.notna() & r_row.notna()
                            n_v = int(valid.sum())
                            if n_v < 30:
                                continue
                            xv = f_row[valid].rank()
                            yv = r_row[valid].rank()
                            if xv.std() == 0 or yv.std() == 0:
                                continue
                            daily_ics.append(float(xv.corr(yv)))
                        if len(daily_ics) < 10:
                            continue
                        ds = pd.Series(daily_ics)
                        ic_mean = float(ds.mean())
                        ic_std = float(ds.std()) if len(ds) > 1 else 0.0
                        ic_ir = ic_mean / ic_std if ic_std > 0 else 0.0
                        t_stat = (
                            ic_mean / (ic_std / np.sqrt(len(ds))) if ic_std > 0 else 0.0
                        )
                        p_value = (
                            2 * (1 - scipy_stats.t.cdf(abs(t_stat), df=len(ds) - 1))
                            if len(ds) > 2
                            else 1.0
                        )
                        pos_frac = float((ds > 0).mean())
                        train_ic = (
                            float(ds.iloc[:n_train].mean()) if n_train > 0 else np.nan
                        )
                        test_ic = (
                            float(ds.iloc[n_train:].mean())
                            if n_train < len(ds)
                            else np.nan
                        )
                        all_rows.append(
                            {
                                "factor": fname,
                                "slicer": sname,
                                "slice": str(slice_name),
                                "n_dates": len(ds),
                                "ic_mean": ic_mean,
                                "ic_ir": ic_ir,
                                "ic_p_value": p_value,
                                "pos_frac": pos_frac,
                                "train_ic": train_ic,
                                "test_ic": test_ic,
                                "n_stocks": n_pos,
                            }
                        )
                    except Exception:
                        continue
            elapsed = time.time() - t0
            f_el = time.time() - f_start
            if (i + 1) % 3 == 0 or i == len(targets) - 1:
                print(
                    f"  [{i + 1}/{len(targets)}] {fname[:30]:<30} ({f_el:.1f}s) elapsed={elapsed:.0f}s rows={len(all_rows)}",
                    flush=True,
                )
                log_f.write(
                    f"[OK] {fname} rows={len(all_rows)} elapsed={elapsed:.0f}s\n"
                )
                log_f.flush()
        except Exception as e:
            print(f"  [ERR] {fname}: {e}", flush=True)
            log_f.write(f"[ERR] {fname}: {e}\n")

    log_f.close()

    if not all_rows:
        print("\n[FAIL] 0 行")
        return

    df = pd.DataFrame(all_rows)
    print(f"\n总行数: {len(df)}, 有效因子: {df['factor'].nunique()}")

    if len(df):
        p_vals = df["ic_p_value"].fillna(1.0).values
        q_vals = bh_fdr_qvalues(p_vals)
        df["fdr_q_value"] = q_vals
        df["fdr_significant"] = q_vals < 0.05
        n_fdr = int(df["fdr_significant"].sum())
        print(f"FDR 显著: {n_fdr}/{len(df)} ({n_fdr / len(df) * 100:.1f}%)")

    df.to_csv(out_path, index=False)
    print(f"\n[OK] 保存: {out_path} ({len(df)} rows)")

    # === 汇总 ===
    print("\n" + "=" * 80)
    print("=== Top 20 by |IC_mean| ===")
    top = df.dropna(subset=["ic_mean"]).copy()
    top["abs_ic"] = top["ic_mean"].abs()
    top = top.sort_values("abs_ic", ascending=False).head(20)
    for _, r in top.iterrows():
        sig = "***" if r.get("fdr_significant") else "  "
        print(
            f"  {sig} {r['factor'][:25]:<25} {r['slicer'][:12]:<12} {str(r['slice'])[:10]:<10} "
            f"ic={r['ic_mean']:+.4f} ir={r['ic_ir']:.2f} fdr={r.get('fdr_q_value', 1):.4f} "
            f"train={r['train_ic']:+.4f} test={r['test_ic']:+.4f}"
        )

    print("\n=== 全局 IC 强因子 Top 15 ===")
    glob = df[df["slicer"] == "_GLOBAL_"].copy()
    glob = glob.sort_values("ic_mean", key=lambda s: s.abs(), ascending=False).head(15)
    for _, r in glob.iterrows():
        print(
            f"  IC={r['ic_mean']:+.4f}  IR={r['ic_ir']:.2f}  train={r['train_ic']:+.4f} test={r['test_ic']:+.4f}  {r['factor']}"
        )

    print("\n=== 维度 FDR 显著率 ===")
    for sname, sgrp in df.groupby("slicer"):
        sig = int(sgrp["fdr_significant"].sum())
        print(f"  {sname:<20}: {sig}/{len(sgrp)} ({sig / len(sgrp) * 100:.0f}%)")

    print(f"\n总耗时: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
