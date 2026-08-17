"""cond_ic: 财务基本面因子条件 IC 分析。

用法:
    uv run python3 scripts/cond_ic/explorer_financial.py
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

ROOT = Path(__file__).resolve().parents[2]

from _common import bh_fdr_qvalues
from slicers import CategoricalSlicer, build_all_slicers

from analysis_v2.core import FactorCache

# ============== 选定的财务基本面因子 ==============

FINANCIAL_FACTORS = [
    # --- 盈利能力 (有数据) ---
    "roa1",
    "roa2",
    "grossprofit",
    "gross_profitability",
    "delta_margin",
    # --- 成长性 ---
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
    "total_asset_growth_rate",
    "net_asset_growth_rate",
    # --- 估值 ---
    "pbratio",
    # --- 安全/质量 ---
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
    # --- 现金流 ---
    "cash_to_current_liability",
    "moneycap_assets",
    # --- 应计/衍生指标 ---
    "accrual",
    "delta_roe",
    "delta_roa1",
    "delta_roa2",
    "delta_lever",
    "dlta_liquid",
    "delta_turn",
    "f_score",
    "m_score",
    "sue",
    "altman_z",
    "rfscore7",
    "maximum_margin",
    # --- 每股数据 ---
    "bps",
    "net_asset_per_share",
    "net_assets_per_share",
    "retained_earnings",
    "retained_earnings_per_share",
    "net_debt",
]

# ============== 计算条件 IC ==============


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="限制因子数量 (0=全量)")
    parser.add_argument(
        "--dims", type=str, default="all", help="维度 (all=全部, 逗号分隔)"
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="输出 CSV 路径 (默认: financial_cond_ic.csv)",
    )
    args = parser.parse_args()

    t0 = time.time()
    cache = FactorCache()

    # 检查因子可用性
    avail = set(cache.list_available("2024-01-01", "2026-07-01"))
    factors = [f for f in FINANCIAL_FACTORS if f in avail]
    if args.limit and args.limit < len(factors):
        factors = factors[: args.limit]
    print(f"可用财务因子: {len(factors)}/{len(FINANCIAL_FACTORS)}")
    print(f"缺失: {[f for f in FINANCIAL_FACTORS if f not in avail]}")

    # 构建切片器
    start, end = "2024-01-01", "2026-07-01"
    print(f"\n构建切片器: {start} ~ {end}")
    all_slicers = build_all_slicers(start, end)
    slicer_names = [n for n, s in all_slicers.items() if s is not None]
    if args.dims != "all":
        desired = set(args.dims.split(","))
        slicer_names = [n for n in slicer_names if n in desired]
        print(f"过滤切片器 (--dims): {slicer_names}")
    else:
        print(f"切片器: {slicer_names}")

    # 预计算切片掩码
    print("\n预计算切片掩码...")
    slicer_masks: dict[str, dict[str, pd.DataFrame]] = {}
    for sname, slicer in all_slicers.items():
        if slicer is None:
            continue
        if isinstance(slicer, CategoricalSlicer):
            # 需要 reference_panel: 用行情 close 面板确定股票范围
            try:
                ohlcv = cache.load_market_panel(start, end)
                close = ohlcv.get("close", pd.DataFrame())
            except Exception:
                close = pd.DataFrame()
            if not close.empty:
                masks = slicer.slice_panel(reference_panel=close)
                slicer_masks[sname] = masks
                print(f"  {sname}: {len(masks)} 个切片")
            else:
                print(f"  {sname}: 跳过 (无行情数据)")
        else:
            masks = slicer.slice_panel()
            slicer_masks[sname] = masks
            print(f"  {sname}: {len(masks)} 个切片")

    if not slicer_masks:
        print("[FAIL] 无可用切片器")
        return

    # 加载行情 close（用于收益率计算）
    try:
        ohlcv = cache.load_market_panel(start, end)
        close = ohlcv.get("close", pd.DataFrame())
        returns = close.pct_change().shift(-1) if not close.empty else pd.DataFrame()
    except Exception:
        close = pd.DataFrame()
        returns = pd.DataFrame()

    out_dir = ROOT / "scripts/cond_ic/output"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out) if args.out else out_dir / "financial_cond_ic.csv"
    log_path = out_dir / "explorer_financial.log"
    log_f = open(log_path, "a")

    CHUNK_SIZE = 5  # 每 chunk 报一次进度
    all_rows = []

    for i, fname in enumerate(factors):
        f_start = time.time()
        try:
            # 加载因子面板
            panel_dict = cache.get(fname, start, end)
            if panel_dict is None:
                all_rows.append(
                    {
                        "factor": fname,
                        "slicer": "_MISSING_",
                        "slice": "_NO_DATA_",
                        "n_dates": 0,
                        "ic_mean": np.nan,
                        "ic_std": np.nan,
                        "ic_ir": np.nan,
                        "ic_p_value": 1.0,
                        "pos_frac": np.nan,
                        "train_ic": np.nan,
                        "test_ic": np.nan,
                    }
                )
                continue

            if isinstance(panel_dict, dict):
                # FactorCache returns {factor_name: DataFrame} or {column: DataFrame}
                if fname in panel_dict:
                    panel = panel_dict[fname]
                else:
                    panel = panel_dict.get(list(panel_dict.keys())[0], pd.DataFrame())
            else:
                panel = panel_dict

            if not isinstance(panel, pd.DataFrame) or panel.empty:
                all_rows.append(
                    {
                        "factor": fname,
                        "slicer": "_MISSING_",
                        "slice": "_NO_DATA_",
                        "n_dates": 0,
                        "ic_mean": np.nan,
                        "ic_std": np.nan,
                        "ic_ir": np.nan,
                        "ic_p_value": 1.0,
                        "pos_frac": np.nan,
                        "train_ic": np.nan,
                        "test_ic": np.nan,
                    }
                )
                continue

            # 展平到 (date × symbol) panel
            if panel.index.nlevels == 2:
                try:
                    panel = panel.unstack()
                except Exception:
                    all_rows.append(
                        {
                            "factor": fname,
                            "slicer": "_FAIL_",
                            "slice": "_UNSTACK_",
                            "n_dates": 0,
                            "ic_mean": np.nan,
                            "ic_std": np.nan,
                            "ic_ir": np.nan,
                            "ic_p_value": 1.0,
                            "pos_frac": np.nan,
                            "train_ic": np.nan,
                            "test_ic": np.nan,
                        }
                    )
                    continue

            if panel.empty:
                continue

            date_index = panel.index
            n_total = len(date_index)
            n_train = max(1, int(n_total * 0.6))

            # 对每个切片计算条件 IC
            for sname, masks in slicer_masks.items():
                for slice_name, mask in masks.items():
                    # 对齐 mask 和 panel
                    common_dates = date_index.intersection(mask.index)
                    common_symbols = panel.columns.intersection(mask.columns)
                    if len(common_dates) < 10 or len(common_symbols) < 20:
                        continue

                    # 应用 mask: mask 是 bool DataFrame
                    sub_mask = mask.reindex(
                        index=common_dates, columns=common_symbols, fill_value=False
                    )
                    sub_panel = panel.reindex(
                        index=common_dates, columns=common_symbols
                    )

                    # 每日截面 IC
                    daily_ics = []
                    for dt in sub_panel.index:
                        xs = sub_panel.loc[dt].dropna()
                        if len(xs) < 10:
                            daily_ics.append(np.nan)
                            continue
                        if not returns.empty and dt in returns.index:
                            ret_slice = returns.loc[dt].reindex(xs.index).dropna()
                            common = xs.index.intersection(ret_slice.index)
                            if len(common) < 10:
                                daily_ics.append(np.nan)
                                continue
                            ic_val = scipy_stats.spearmanr(
                                xs[common], ret_slice[common]
                            )[0]
                        else:
                            ic_val = np.nan
                        daily_ics.append(ic_val)

                    daily_series = pd.Series(daily_ics, index=common_dates)
                    n_dates = daily_series.notna().sum()
                    if n_dates < 10:
                        continue

                    ic_mean = float(daily_series.mean())
                    ic_std = float(daily_series.std()) if n_dates > 1 else 0.0
                    ic_ir = ic_mean / ic_std if ic_std > 0 else 0.0
                    t_stat = (
                        ic_mean / (ic_std / np.sqrt(n_dates)) if ic_std > 0 else 0.0
                    )
                    p_value = (
                        2 * (1 - scipy_stats.t.cdf(abs(t_stat), df=n_dates - 1))
                        if n_dates > 2
                        else 1.0
                    )
                    pos_frac = (
                        (daily_series > 0).sum() / n_dates if n_dates > 0 else 0.0
                    )

                    # OOS simple split: first 60% / last 40%
                    train = daily_series.iloc[:n_train]
                    test = daily_series.iloc[n_train:]
                    train_ic = float(np.nanmean(train)) if len(train) > 0 else np.nan
                    test_ic = float(np.nanmean(test)) if len(test) > 0 else np.nan

                    all_rows.append(
                        {
                            "factor": fname,
                            "slicer": sname,
                            "slice": str(slice_name),
                            "n_dates": n_dates,
                            "ic_mean": ic_mean,
                            "ic_std": ic_std,
                            "ic_ir": ic_ir,
                            "ic_p_value": p_value,
                            "pos_frac": pos_frac,
                            "train_ic": train_ic,
                            "test_ic": test_ic,
                        }
                    )

            elapsed = time.time() - t0
            f_elapsed = time.time() - f_start
            if (i + 1) % CHUNK_SIZE == 0 or i == len(factors) - 1:
                print(
                    f"  [{i + 1}/{len(factors)}] {fname:<30} ({f_elapsed:.1f}s) total={elapsed:.0f}s",
                    flush=True,
                )
                log_f.write(
                    f"  [{i + 1}/{len(factors)}] {fname:<30} ({f_elapsed:.1f}s) total={elapsed:.0f}s\n"
                )
                log_f.flush()

        except Exception as e:
            print(f"  [ERR] {fname}: {type(e).__name__}: {e}", flush=True)
            log_f.write(f"  [ERR] {fname}: {type(e).__name__}: {e}\n")

    # === 整理输出 ===
    if not all_rows:
        print("\n[FAIL] 没有有效数据")
        log_f.close()
        return

    df = pd.DataFrame(all_rows)
    print(f"\n总行数: {len(df)}")
    print(f"有效因子: {df['factor'].nunique()}")

    # 去掉 _MISSING_ / _FAIL_ 行再算 FDR
    valid = df[df["slicer"] != "_MISSING_"].copy()
    print(f"有效行 (有数据): {len(valid)}")

    # FDR
    if len(valid) > 0:
        p_vals = valid["ic_p_value"].fillna(1.0).values
        q_vals = bh_fdr_qvalues(p_vals)
        valid["fdr_q_value"] = q_vals
        valid["fdr_significant"] = q_vals < 0.05
        n_fdr = valid["fdr_significant"].sum()
        print(f"FDR 显著: {n_fdr}/{len(valid)} ({n_fdr / len(valid) * 100:.1f}%)")
    else:
        valid["fdr_q_value"] = np.nan
        valid["fdr_significant"] = False

    valid.to_csv(out_path, index=False)
    print(f"\n[OK] 保存: {out_path} ({len(valid)} rows)")

    # === 打印汇总 ===
    print("\n" + "=" * 60)
    print("=== Top 20 by |IC| ===")
    top = valid.dropna(subset=["ic_mean"]).copy()
    top["abs_ic"] = top["ic_mean"].abs()
    top = top.sort_values("abs_ic", ascending=False).head(20)
    for _, r in top.iterrows():
        print(
            f"  {r['factor'][:25]:<25} {r['slicer'][:15]:<15} {str(r['slice'])[:10]:<10} "
            f"ic={r['ic_mean']:+.4f} ir={r['ic_ir']:.2f} fdr={r['fdr_significant']} "
            f"train={r['train_ic']:+.4f} test={r['test_ic']:+.4f}"
        )

    print("\n=== 切片维度 FDR 显著率 ===")
    for sname, sgrp in valid.groupby("slicer"):
        sig = sgrp["fdr_significant"].sum() if "fdr_significant" in sgrp else 0
        print(f"  {sname:<20}: {sig}/{len(sgrp)} ({sig / len(sgrp) * 100:.0f}%)")

    print("\n=== 因子类别平均 |IC| ===")
    cats = {
        "盈利能力": "roe|roa|margin|profit",
        "成长性": "yoy_|growth|inc_",
        "估值": "pe_|pb_|ps_|pcf_|dividend",
        "质量/安全": "current|debt_|equity|quick|roic",
        "现金流": "cash_flow|ocf_",
        "效率": "turnover|turnover",
        "每股": "eps|per_share",
    }
    for cat_name, pattern in cats.items():
        sub = valid[valid["factor"].str.contains(pattern)]
        if len(sub) > 0:
            mean_abs_ic = abs(sub["ic_mean"].fillna(0)).mean()
            fdr_frac = sub["fdr_significant"].mean() if "fdr_significant" in sub else 0
            print(
                f"  {cat_name:<12}: n={len(sub):>4} |ic|={mean_abs_ic:.4f} fdr={fdr_frac * 100:.0f}%"
            )

    elapsed_total = time.time() - t0
    print(f"\n总耗时: {elapsed_total:.0f}s")
    log_f.write(f"Total: {elapsed_total:.0f}s, rows={len(valid)}\n")
    log_f.close()


if __name__ == "__main__":
    main()
