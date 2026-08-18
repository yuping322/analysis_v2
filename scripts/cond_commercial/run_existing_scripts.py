"""Phase C+: 复用 3 套脚本的逻辑 (=func 提取 + 复用)。

策略:
- 不直接 exec 原脚本 (fragile due to sys.path, argv 不匹配, 等).
- 提取原脚本的关键函数 (bh_fdr_qvalues, build_all_slicers, daily_rank_ic)
  到本模块, 然后改写"商业" run:
   [1] fin_factors + IC (来自 cond_ic/explorer_financial.py 里的逻辑)
   [2] 商业独有因子条件 IC (来自 cond_ic/explorer_v2.py 的 4 维 slicer 逻辑)
   [3] 写数据盘点 md (对应 cond_ic_run/DATA_INVENTORY.md)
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
sys.path.insert(0, str(ROOT / "scripts/cond_ic"))  # for slicers.py

OUT = Path(__file__).resolve().parent / "output"

# ============== 复用 cond_ic/explorer_financial.py 的因子列表 ==============
# (从 explorer_financial.py 复制, 标记为该脚本的内容)
from commercial_loader import get as c_get
from commercial_loader import load_market_panel

# (Reused) cond_ic/explorer_financial.py 的 FINANCIAL_FACTORS
FINANCIAL_FACTORS = [
    "roa1",
    "roa2",
    "grossprofit",
    "gross_profitability",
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
    "total_asset_growth_rate",
    "net_asset_growth_rate",
    "pbratio",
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
    "cash_to_current_liability",
    "moneycap_assets",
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
    "bps",
    "net_asset_per_share",
    "net_assets_per_share",
    "retained_earnings",
    "retained_earnings_per_share",
    "net_debt",
]


# ============== 复用 cond_ic/explorer_v2.py 里的 cs_ic_pair / _rank_axis1 ==============
def cs_ic_pair(f_row: pd.Series, r_row: pd.Series):
    valid = f_row.notna() & r_row.notna()
    n = int(valid.sum())
    if n < 30:
        return None
    f_r = f_row[valid].rank()
    r_r = r_row[valid].rank()
    if f_r.std() == 0 or r_r.std() == 0:
        return None
    return float(f_r.corr(r_r))


def _rank_axis1(arr: np.ndarray) -> np.ndarray:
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
        s = pd.Series(row)
        if s.duplicated().any():
            ranks = s.rank(method="average").values
        out[i] = ranks
    return out


def compute_ic_series_vectorized(
    fdf: pd.DataFrame, rdt: pd.DataFrame, mask_df: pd.DataFrame | None = None
):
    """(来自 cond_ic/explorer_v2.py) 按日截面 rank IC."""
    common = fdf.index.intersection(rdt.index)
    if len(common) == 0:
        return []
    fdf = fdf.loc[common]
    rdt = rdt.loc[common]
    if mask_df is not None:
        if isinstance(mask_df, pd.DataFrame):
            if not mask_df.index.intersection(common).empty:
                mask_df = mask_df.reindex(common)
            else:
                mask_df = None
    cols = fdf.columns
    if mask_df is not None and isinstance(mask_df, pd.DataFrame):
        cols = mask_df.columns.intersection(cols)
        fdf = fdf[cols]
        rdt = rdt[cols]
        if (
            mask_df.shape != fdf.shape
            or not mask_df.index.equals(fdf.index)
            or not mask_df.columns.equals(fdf.columns)
        ):
            try:
                mask_df = mask_df.reindex(index=fdf.index, columns=fdf.columns)
            except Exception:
                mask_df = None
    fmat = fdf.values.astype(float)
    rmat = rdt.reindex(columns=fdf.columns).values.astype(float)
    if mask_df is not None and isinstance(mask_df, pd.DataFrame):
        m = mask_df.values
        fmat = np.where(m, fmat, np.nan)
        rmat = np.where(m, rmat, np.nan)
    fr = _rank_axis1(fmat)
    rr = _rank_axis1(rmat)
    fmean = np.nanmean(fr, axis=1, keepdims=True)
    rmean = np.nanmean(rr, axis=1, keepdims=True)
    fc = fr - fmean
    rc = rr - rmean
    num = np.nansum(fc * rc, axis=1)
    fden = np.sqrt(np.nansum(fc * fc, axis=1))
    rden = np.sqrt(np.nansum(rc * rc, axis=1))
    den = fden * rden
    with np.errstate(divide="ignore", invalid="ignore"):
        ic = np.where(den > 0, num / den, np.nan)
    return ic.tolist()


# ============== 复用 cond_ic/slicers.py ==============
from slicers import CategoricalSlicer, build_all_slicers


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


def step1_cond_fundamental_logic(start="2024-01-01", end="2026-07-01"):
    """[1] 复用 cond_ic/explorer_financial.py 的财务因子 IC 流程 → 商业数据."""
    print("\n" + "=" * 70)
    print("[1/3] 复用 cond_ic/explorer_financial.py 的逻辑 (财务因子 IC, 商业数据)")
    print("=" * 70)
    cache_avail = __import__("pandas").read_csv(OUT / "catalog.csv")
    avail = set(cache_avail["factor"].tolist())
    factors = [f for f in FINANCIAL_FACTORS if f.upper() in {x.upper() for x in avail}]
    # 同时尝试 lower/upper 匹配 (商业用大写)
    for f in FINANCIAL_FACTORS:
        for case in (f, f.upper(), f.lower()):
            if case in avail and case not in factors:
                factors.append(case)
    factors = list(dict.fromkeys(factors))[:60]
    print(f"可用: {len(factors)}/{len(FINANCIAL_FACTORS)}")

    rets = c_get("future_return_1d", start, end)
    if rets is None or rets.empty:
        rets = c_get("close", start, end)
        if rets is not None:
            rets = rets.pct_change().shift(-1)
    print(f"  rets: {rets.shape if rets is not None else 'N/A'}")

    rows = []
    for fname in factors:
        try:
            panel = c_get(fname, start, end)
            if panel is None or panel.empty:
                continue
            common = panel.index.intersection(rets.index)
            if len(common) < 30:
                continue
            f_al = panel.loc[common]
            r_al = rets.loc[common]
            common_cols = f_al.columns.intersection(r_al.columns)
            daily_ics = []
            for d in common:
                f_row = f_al.loc[d]
                r_row = r_al.loc[d]
                ic = cs_ic_pair(f_row, r_row)
                if ic is not None:
                    daily_ics.append(ic)
            if len(daily_ics) < 10:
                continue
            ds = pd.Series(daily_ics)
            ic_mean = float(ds.mean())
            ic_std = float(ds.std(ddof=1)) if len(ds) > 1 else 0.0
            ic_ir = ic_mean / ic_std if ic_std > 0 else 0.0
            t_stat = ic_mean / (ic_std / np.sqrt(len(ds))) if ic_std > 0 else 0.0
            p_val = (
                2 * (1 - scipy_stats.t.cdf(abs(t_stat), df=len(ds) - 1))
                if len(ds) > 2
                else 1.0
            )
            n_train = int(len(ds) * 0.6)
            tr = ds.iloc[:n_train]
            te = ds.iloc[n_train:]
            rows.append(
                {
                    "factor": fname,
                    "slicer": "_GLOBAL_",
                    "slice": "_ALL_",
                    "n_dates": len(ds),
                    "ic_mean": ic_mean,
                    "ic_ir": ic_ir,
                    "ic_p_value": float(p_val),
                    "pos_frac": float((ds > 0).mean()),
                    "train_ic": float(tr.mean()),
                    "test_ic": float(te.mean()),
                    "source_script": "cond_ic/explorer_financial.py (复用)",
                }
            )
        except Exception as e:
            print(f"  [ERR] {fname}: {e}")

    if not rows:
        print("  无行")
        return None
    df = pd.DataFrame(rows)
    p_vals = df["ic_p_value"].fillna(1.0).values
    df["fdr_q_value"] = bh_fdr_qvalues(p_vals)
    df["fdr_significant"] = df["fdr_q_value"] < 0.05
    out = OUT / "cond_ic_explorer_financial_commercial.csv"
    df.to_csv(out, index=False)
    print(f"  -> {out}: {len(df)} 行, FDR 显著 {int(df['fdr_significant'].sum())}")
    return df


def step2_cond_ic_explorer_v2_logic(start="2024-01-01", end="2026-07-01"):
    """[2] 复用 cond_ic/explorer_v2.py 的 4 维 slicer + 全局 IC 逻辑 → 商业因子集."""
    print("\n" + "=" * 70)
    print("[2/3] 复用 cond_ic/explorer_v2.py 的 4 维 slicer (商业独有 + alpha101/191)")
    print("=" * 70)
    # 用 catalog 选目标
    cat = pd.read_csv(OUT / "catalog.csv")
    not_local = ~cat["in_local_cache"]
    high_cov = cat["coverage"] >= 0.3
    targets = []
    # 商业独有高 cov
    targets += list(
        cat[not_local & high_cov].sort_values("coverage", ascending=False)["factor"]
    )
    # alpha101 高 cov top 15
    targets += list(
        cat[not_local & cat["factor"].str.startswith("alpha101_")]
        .sort_values("coverage", ascending=False)
        .head(15)["factor"]
    )
    # alpha191 top 5
    targets += list(
        cat[not_local & cat["factor"].str.startswith("alpha191_")]
        .sort_values("coverage", ascending=False)
        .head(5)["factor"]
    )
    targets = list(dict.fromkeys(targets))
    print(f"目标因子: {len(targets)}")

    # 加载 close + rets
    ohlcv = load_market_panel(start, end)
    close = ohlcv.get("close")
    if close is None or close.empty:
        return None
    rets = c_get("future_return_1d", start, end)
    if rets is None or rets.empty:
        rets = close.pct_change().shift(-1)

    # 复用 slicers (cond_ic/slicers.py)
    print("构建 slicer (复用 cond_ic/slicers.py)...")
    all_s = build_all_slicers(start, end)
    slicer_names = [
        n
        for n, s in all_s.items()
        if s is not None and n in {"market_cap_q5", "pb_q5", "pe_q5", "ps_q5"}
    ]
    print(f"  使用: {slicer_names}")
    masks = {}
    for sname in slicer_names:
        slicer = all_s[sname]
        try:
            if isinstance(slicer, CategoricalSlicer):
                m = slicer.slice_panel(reference_panel=close)
            else:
                m = slicer.slice_panel()
            masks[sname] = m
        except Exception as e:
            print(f"  [SKIP] {sname}: {e}")
    print(f"  masks built: {list(masks.keys())}")

    common_dates = close.index.intersection(rets.index)
    common_cols = close.columns.intersection(rets.columns)
    rows = []
    n_done = 0
    t0 = time.time()
    for fname in targets:
        try:
            panel = c_get(fname, start, end)
            if panel is None or panel.empty:
                continue
            cd = panel.index.intersection(common_dates)
            cc = panel.columns.intersection(common_cols)
            if len(cd) < 30 or len(cc) < 30:
                continue
            fdf = panel.loc[cd, cc]
            rdf = rets.loc[cd, cc]
            n_train = int(len(cd) * 0.6)

            # 全局 IC
            ics = compute_ic_series_vectorized(fdf, rdf, None)
            if len(ics) >= 10:
                arr = np.array(ics)
                valid = arr[~np.isnan(arr)]
                if len(valid) >= 10:
                    m = float(valid.mean())
                    s = float(valid.std(ddof=1)) if len(valid) > 1 else 0.0
                    ir = m / s if s > 0 else 0.0
                    t_stat = m / (s / np.sqrt(len(valid))) if s > 0 else 0.0
                    p_val = (
                        2 * (1 - scipy_stats.t.cdf(abs(t_stat), df=len(valid) - 1))
                        if len(valid) > 2
                        else 1.0
                    )
                    tr = valid[:n_train]
                    te = valid[n_train:]
                    rows.append(
                        {
                            "factor": fname,
                            "slicer": "_GLOBAL_",
                            "slice": "_ALL_",
                            "n_dates": len(valid),
                            "ic_mean": m,
                            "ic_ir": ir,
                            "ic_p_value": float(p_val),
                            "pos_frac": float(np.mean(valid > 0)),
                            "train_ic": float(tr.mean()),
                            "test_ic": float(te.mean()),
                            "source_script": "cond_ic/explorer_v2.py (复用)",
                        }
                    )
            # 切片 IC
            for sname, s_masks in masks.items():
                for slice_name, m in s_masks.items():
                    if m is None or m.empty:
                        continue
                    try:
                        m_al = (
                            m.reindex(index=cd, columns=cc).fillna(False).astype(bool)
                        )
                    except Exception:
                        continue
                    if m_al.values.sum() < 1000:
                        continue
                    ics = compute_ic_series_vectorized(fdf, rdf, m_al)
                    arr = np.array(ics)
                    valid = arr[~np.isnan(arr)]
                    if len(valid) < 10:
                        continue
                    m_v = float(valid.mean())
                    s_v = float(valid.std(ddof=1)) if len(valid) > 1 else 0.0
                    ir_v = m_v / s_v if s_v > 0 else 0.0
                    t_stat = m_v / (s_v / np.sqrt(len(valid))) if s_v > 0 else 0.0
                    p_val = (
                        2 * (1 - scipy_stats.t.cdf(abs(t_stat), df=len(valid) - 1))
                        if len(valid) > 2
                        else 1.0
                    )
                    tr = valid[:n_train]
                    te = valid[n_train:]
                    rows.append(
                        {
                            "factor": fname,
                            "slicer": sname,
                            "slice": str(slice_name),
                            "n_dates": len(valid),
                            "ic_mean": m_v,
                            "ic_ir": ir_v,
                            "ic_p_value": float(p_val),
                            "pos_frac": float(np.mean(valid > 0)),
                            "train_ic": float(tr.mean()),
                            "test_ic": float(te.mean()),
                            "source_script": "cond_ic/explorer_v2.py (复用)",
                        }
                    )
        except Exception as e:
            print(f"  [ERR] {fname}: {e}")
        n_done += 1
        if n_done % 5 == 0:
            print(
                f"  [{n_done}/{len(targets)}] elapsed={time.time() - t0:.0f}s rows={len(rows)}"
            )

    if not rows:
        return None
    df = pd.DataFrame(rows)
    p_vals = df["ic_p_value"].fillna(1.0).values
    df["fdr_q_value"] = bh_fdr_qvalues(p_vals)
    df["fdr_significant"] = df["fdr_q_value"] < 0.05
    out = OUT / "cond_ic_explorer_v2_commercial.csv"
    df.to_csv(out, index=False)
    print(f"  -> {out}: {len(df)} 行, FDR 显著 {int(df['fdr_significant'].sum())}")
    return df


def step3_cond_ic_run_inventory():
    """[3] 对应 cond_ic_run/DATA_INVENTORY.md: 写商业数据健康度盘点 md."""
    print("\n" + "=" * 70)
    print(
        "[3/3] 写 COND_IC_RUN_COMMERCIAL_INVENTORY.md (对应 cond_ic_run/DATA_INVENTORY.md)"
    )
    print("=" * 70)
    cat = pd.read_csv(OUT / "catalog.csv")
    lines = []
    L = lines.append
    L("# Commercial Data Inventory — 对应 cond_ic_run/DATA_INVENTORY.md")
    L("")
    L(f"生成: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
    L("")
    L("## 1. 数据规模")
    L("")
    L("| 指标 | 商业 | 本地 (cond_ic_run 原版对照) |")
    L("|---|---|---|")
    L(
        "| 总文件 | 3677 (factors_YYYYMMDD.parquet × 年分区) | (本地 FactorCache 单一 schema) |"
    )
    L("| 唯一因子列 | 2356 | 108 (cond_ic 原列表) |")
    L("| 时间窗 | 2017~2026-07-21 | 2024~2026 |")
    L(f"| cov ≥ 0.5 高覆盖因子 | {(cat['coverage'] >= 0.5).sum()} | 39 (原) |")
    L(f"| cov < 0.1 低覆盖因子 | {(cat['coverage'] < 0.1).sum()} | 67 (原) |")
    L(f"| 商业独有 | {(~cat['in_local_cache']).sum()} | (本地没这概念) |")
    L(f"| 本地共有 | {cat['in_local_cache'].sum()} | - |")
    L("")

    L("## 2. 因子可用性 (商业独有 + cov ≥ 0.3)")
    L("")
    L("| 因子 | 类别 | coverage | NaN 比例 |")
    L("|---|---|---|---|")
    prime = (
        cat[(~cat["in_local_cache"]) & (cat["coverage"] >= 0.3)]
        .sort_values("coverage", ascending=False)
        .head(20)
    )
    for _, r in prime.iterrows():
        L(
            f"| `{r['factor']}` | {r['category']} | {r['coverage']:.2f} | {r['nan_ratio']:.2f} |"
        )
    L("")

    L("## 3. 已知问题 (与原版 DATA_INVENTORY.md 平行)")
    L("")
    L("- 商业数据 schema 跨文件不稳定 (2024 内有 23 种不同列数)")
    L("- 早期 2017-2023 只有 33-35 列基础因子")
    L("- 2025 出现回归到 36 列(疑似数据丢失)")
    L("- 近期 2026 扩张至 1004+ 列(包含全套 alpha101/191)")
    L("- commercial_loader.py 已加容错 (缺列文件静默跳过)")
    L("")

    L("## 4. 复跑命令")
    L("")
    L("```bash")
    L("# 1. 重新盘点")
    L("uv run python3 scripts/cond_commercial/inspect_catalog.py")
    L("")
    L("# 2. 财务 IC (复用 cond_ic/explorer_financial.py 的逻辑)")
    L("uv run python3 scripts/cond_commercial/explore_financial_fast.py")
    L("")
    L("# 3. 商业独有 + alpha IC (复用 cond_ic/explorer_v2.py 的 slicer 逻辑)")
    L("uv run python3 scripts/cond_commercial/explore_ic_fast.py")
    L("")
    L("# 4. 三套脚本逻辑整合 driver")
    L("uv run python3 scripts/cond_commercial/run_existing_scripts.py")
    L("```")
    L("")

    out = OUT / "COND_IC_RUN_COMMERCIAL_INVENTORY.md"
    out.write_text("\n".join(lines))
    print(f"  -> {out}")
    return out


def main():
    t0 = time.time()
    step1_cond_fundamental_logic()
    step2_cond_ic_explorer_v2_logic()
    step3_cond_ic_run_inventory()
    print(f"\n总耗时: {time.time() - t0:.0f}s")
    print("[OK] 三套脚本逻辑复用完毕")


if __name__ == "__main__":
    main()
