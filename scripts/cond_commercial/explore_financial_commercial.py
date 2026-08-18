"""Phase B2: 商业财务因子 explorer.

复用 cond_ic/explorer_financial.py 的核心逻辑:
  - 因子集 (改成商业数据里有名字的)
  - BH-FDR 校正
  - 切片 (slicer) 计算方式
  - 输出 CSV

差异:
  - 数据源: commercial_loader (而不是 FactorCache)
  - 因子集: 用商业数据有名字的财务质量因子
  - 收益: 直接用商业数据 future_return_1d 列 (如果可用), 否则基于 close 计算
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

from commercial_loader import get as c_get
from commercial_loader import list_available as c_list_avail
from slicers import CategoricalSlicer, build_all_slicers

# ----- 商业数据有名字的财务质量因子 (从 catalog.csv 选 cov>=0.3) -----
COMMERCIAL_FINANCIAL = [
    # 盈利能力 (高质量)
    "ROA1",
    "ROA2",
    "grossprofit",
    "gross_profitability",
    "DELTA_MARGIN",
    "delta_margin",
    # 成长性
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
    # 估值
    "PBRATIO",
    "pb_ratio",
    "pe_ratio",
    "ps_ratio",
    "pcf_ratio",
    # 现金流
    "cash_to_current_liability",
    "moneycap_assets",
    "ocfp",
    # 应计/质量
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
    # 每股
    "bps",
    "net_asset_per_share",
    "net_assets_per_share",
    "retained_earnings",
    "retained_earnings_per_share",
    "net_debt",
    "capital_reserve_fund_per_share",
    "surplus_reserve_fund_per_share",
    "cash_and_equivalents_per_share",
    # 安全/杠杆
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
    # 其他 Barra 风格
    "DEPI",
    "LVGI",
    "AQI",
    "TATA",
    "EQ_OFFSER",
    # industry index 价格类
    "export_yoy",
    "import_yoy",
]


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
    p.add_argument("--end", default="2026-07-01")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    t0 = time.time()
    out_path = (
        Path(args.out)
        if args.out
        else (Path(__file__).resolve().parent / "output" / "commercial_cond_ic.csv")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    avail = c_list_avail(args.start, args.end)
    print(f"商业数据可用列: {len(avail)}")

    factors = [f for f in COMMERCIAL_FINANCIAL if f in avail]
    if args.limit and args.limit < len(factors):
        factors = factors[: args.limit]
    print(f"待分析: {len(factors)} (缺失 {len(COMMERCIAL_FINANCIAL) - len(factors)})")
    missing = [f for f in COMMERCIAL_FINANCIAL if f not in avail]
    if missing:
        print(
            f"  缺失({len(missing)}): {missing[:10]}..."
            if len(missing) > 10
            else f"  缺失({len(missing)}): {missing}"
        )

    # 选 4 个核心 slicer (体积/估值/波动率/换手率) - 商业数据可能缺 vol/turn 因子
    print(f"\n窗口: {args.start} ~ {args.end}")
    all_slicers = build_all_slicers(args.start, args.end)
    slicer_names = [n for n, s in all_slicers.items() if s is not None]
    print(f"可用 slicer ({len(slicer_names)}): {slicer_names}")

    # --- 预计算切片掩码 ---
    print("\n[1] 预计算切片掩码...")
    from commercial_loader import load_market_panel

    try:
        ohlcv = load_market_panel(args.start, args.end)
        close_ref = ohlcv.get("close", pd.DataFrame())
    except Exception as e:
        print(f"  [WARN] load_market_panel failed: {e}")
        close_ref = pd.DataFrame()

    slicer_masks: dict = {}
    for sname, slicer in all_slicers.items():
        if slicer is None or close_ref.empty:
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

    if not slicer_masks:
        print("[FAIL] 无可用切片")
        return

    # --- 加载 returns ---
    print("\n[2] 加载收益...")
    try:
        ret_panel = c_get("future_return_1d", args.start, args.end)
        if ret_panel is None:
            msg = "future_return_1d missing"
            raise ValueError(msg)
        rets_source = "future_return_1d"
    except Exception:
        close = c_get("close", args.start, args.end)
        if close is None:
            print("[FAIL] 无行情数据")
            return
        ret_panel = close.pct_change().shift(-1)
        rets_source = "close.pct_change().shift(-1)"
    print(f"  source: {rets_source}, shape: {ret_panel.shape}")

    # --- 计算每个因子在每个切片的 IC ---
    print(f"\n[3] 计算条件 IC ({len(factors)} 因子 × {len(slicer_masks)} 维度)")
    print("-" * 80)
    log_path = out_path.parent / "explorer_financial_commercial.log"
    log_f = open(log_path, "w")
    all_rows = []
    for i, fname in enumerate(factors):
        f_start = time.time()
        try:
            panel = c_get(fname, args.start, args.end)
            if panel is None or panel.empty:
                log_f.write(f"[SKIP] {fname}: 空\n")
                continue
            common = panel.index.intersection(ret_panel.index)
            if len(common) < 30:
                log_f.write(f"[SKIP] {fname}: 共用日期仅 {len(common)}\n")
                continue
            f_al = panel.loc[common]
            r_al = ret_panel.loc[common]
            n_train = int(len(common) * 0.6)
            for sname, masks in slicer_masks.items():
                for slice_name, mask in masks.items():
                    if mask is None or mask.empty:
                        continue
                    try:
                        # 取 mask 中在 (common dates, f_al & r_al common cols) 的子集
                        common_cols = f_al.columns.intersection(r_al.columns)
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
                        n_d = len(ds)
                        ic_mean = float(ds.mean())
                        ic_std = float(ds.std()) if n_d > 1 else 0.0
                        ic_ir = ic_mean / ic_std if ic_std > 0 else 0.0
                        t_stat = (
                            ic_mean / (ic_std / np.sqrt(n_d)) if ic_std > 0 else 0.0
                        )
                        p_value = (
                            2 * (1 - scipy_stats.t.cdf(abs(t_stat), df=n_d - 1))
                            if n_d > 2
                            else 1.0
                        )
                        pos_frac = (ds > 0).sum() / n_d
                        train_ic = (
                            float(ds.iloc[:n_train].mean()) if n_train > 0 else np.nan
                        )
                        test_ic = (
                            float(ds.iloc[n_train:].mean()) if n_train < n_d else np.nan
                        )
                        all_rows.append(
                            {
                                "factor": fname,
                                "slicer": sname,
                                "slice": str(slice_name),
                                "n_dates": n_d,
                                "ic_mean": ic_mean,
                                "ic_std": ic_std,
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
            if (i + 1) % 5 == 0 or i == len(factors) - 1:
                print(
                    f"  [{i + 1}/{len(factors)}] {fname:<25} ({f_el:.1f}s) elapsed={elapsed:.0f}s rows={len(all_rows)}"
                )
                log_f.write(f"[OK] {fname} rows={len(all_rows)}\n")
                log_f.flush()
        except Exception as e:
            print(f"  [ERR] {fname}: {e}")
            log_f.write(f"[ERR] {fname}: {e}\n")

    log_f.close()

    if not all_rows:
        print("\n[FAIL] 无有效行")
        return

    df = pd.DataFrame(all_rows)
    print(f"\n总行数: {len(df)}, 有效因子: {df['factor'].nunique()}")
    valid = df[df["slicer"] != "_MISSING_"].copy()
    print(f"有效行: {len(valid)}")

    # FDR
    if len(valid):
        p_vals = valid["ic_p_value"].fillna(1.0).values
        q_vals = bh_fdr_qvalues(p_vals)
        valid["fdr_q_value"] = q_vals
        valid["fdr_significant"] = q_vals < 0.05
        n_fdr = int(valid["fdr_significant"].sum())
        print(f"FDR 显著: {n_fdr}/{len(valid)} ({n_fdr / len(valid) * 100:.1f}%)")

    valid.to_csv(out_path, index=False)
    print(f"\n[OK] 保存: {out_path} ({len(valid)} rows)")

    # === 汇总 ===
    print("\n" + "=" * 80)
    print("=== Top 20 by |IC| ===")
    top = valid.dropna(subset=["ic_mean"]).copy()
    top["abs_ic"] = top["ic_mean"].abs()
    top = top.sort_values("abs_ic", ascending=False).head(20)
    for _, r in top.iterrows():
        sig = "***" if r.get("fdr_significant") else "  "
        print(
            f"  {sig} {r['factor'][:25]:<25} {r['slicer'][:12]:<12} {str(r['slice'])[:10]:<10} "
            f"ic={r['ic_mean']:+.4f} ir={r['ic_ir']:.2f} fdr={r.get('fdr_q_value', 1):.4f} "
            f"train={r['train_ic']:+.4f} test={r['test_ic']:+.4f}"
        )

    print("\n=== 维度 FDR 显著率 ===")
    for sname, sgrp in valid.groupby("slicer"):
        sig = sgrp["fdr_significant"].sum()
        print(f"  {sname:<20}: {sig}/{len(sgrp)} ({sig / len(sgrp) * 100:.0f}%)")

    print("\n=== 因子平均 |IC| (Top 10 by |IC|) ===")
    by_f = (
        valid.groupby("factor")["ic_mean"]
        .apply(lambda s: float(s.abs().mean()))
        .sort_values(ascending=False)
        .head(10)
    )
    for f, v in by_f.items():
        print(f"  {f[:30]:<30}: |IC|={v:.4f}")

    print(f"\n总耗时: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
