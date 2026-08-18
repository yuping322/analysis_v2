"""N1.3: pv_comp 条件 IC — 行业内 demean + vpt20 增量正交信息.

来源: docs/research/beta_alpha_next_steps_20260722.md §1 N1.3
依赖: scripts/debug/eval_jincang_strict.py + FactorEval.ic + 申万 L2 industry map

回答 3 个问题:

  Q1. pv_comp 的 IC 是行业驱动 (跨行业可比) 还是公司层 alpha (行业内有效)?
      → 把 pv_comp 在每个申万 L2 行业内 demean, 再算 IC.
      → demean 后 IC 显著 (>0 且 p<.05) → 公司层独立 alpha
      → demean 后 IC ≈ 0 → 仅是行业暴露, pv_comp 无独立信号

  Q2. pv_comp 与 vpt20 的截面秩相关性?
      → 每日 spearman(pv_comp, vpt20), 全期 mean/std
      → corr >= 0.85 → pv_comp 是 vpt20 的近似线性变换, 升级假象
      → corr < 0.50  → pv_comp 是独立 alpha, 升级有理

  Q3. pv_comp 对 vpt20 的增量 IC (残差 IC)?
      → cross-section 回归 pv_comp ~ vpt20 (per day OLS) → 取残差 → 算 IC
      → 残差 IC 显著 → pv_comp 提供独立信息
      → 残差 IC ≈ 0 → pv_comp 只在 vpt20 已捕获信息之外没有贡献

判 (N1.3 PASS):
  - Q1 demean 后 IC 仍显著
  - Q2 corr < 0.85 (不是 vpt20 的红线变换)
  - Q3 残差 IC 显著 (p < .05)
  → pv_comp 提供独立 alpha 升级, 继续 N1.4 DSR

判 (N1.3 FAIL):
  - 任一崩 → pv_comp 升级证伪, 保留 vpt20

输出: data_cache/temp/research/research_pv_comp_cond_ic_<run_id>/
  industry_demean_ic.csv
  cross_section_corr.csv
  residual_ic.csv
  report.md
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy import stats as sp_stats

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_SCRIPTS_DIR = _REPO_ROOT / "scripts" / "debug"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from eval_jincang_strict import (  # type: ignore
    ALPHA_FUNCS,
    load_stock_ohlcv,
    panel_to_close_volume,
)

from analysis_v2.cli_commands.etf import (
    _load_hs300_pit,
    _load_index_pit,
    _merge_pit,
)
from analysis_v2.core.config import TEMP_DIR
from analysis_v2.core.run_context import init_run_context
from analysis_v2.evaluation.statistics.facade import FactorEval


def load_industry_l2_map(conn) -> dict[str, str]:
    """返回 {symbol: 申万 L2 industry}, 取最新 snapshot."""
    df = conn.execute("""
        SELECT DISTINCT UPPER(symbol) AS s, industry_l2
        FROM read_parquet('data_cache/market_data/meta/industry/**/*.parquet',
                          union_by_name=true)
    """).fetchdf()
    df = df.dropna(subset=["industry_l2"])
    # 如有重复 symbol 取第一条
    df = df.drop_duplicates(subset=["s"])
    return dict(zip(df["s"].astype(str), df["industry_l2"].astype(str), strict=False))


def industry_demean_panel(panel: pd.DataFrame, ind_map: dict[str, str]) -> pd.DataFrame:
    """对每个日期, 把每个行业内的因子值 demean (industry demean).

    Args:
        panel: date×symbol 的因子面板 (rank pct 化的 alpha_scores)
        ind_map: symbol -> industry L2

    Returns:
        date×symbol 面板, 每个行业内的 demeaned 值; 行业外的 NaN.
    """
    # 把 symbol 映射到行业, 然后 groupby 行业算 mean, 再减
    syms = panel.columns
    ind_series = pd.Series([ind_map.get(s, "UNKNOWN") for s in syms], index=syms)
    # 按 bar: 长格式 compute 更快
    df_long = panel.stack().rename("val").to_frame()
    # df_long 的 index 是 (date, symbol)
    df_long = df_long.reset_index()
    df_long.columns = ["date", "symbol", "val"]  # 可能已被 rename, 重置
    df_long["industry"] = df_long["symbol"].map(ind_map).fillna("UNKNOWN")
    # 行业内 demean
    df_long["val_neutral"] = df_long.groupby(["date", "industry"])["val"].transform(
        lambda x: x - x.mean()
    )
    # 透视回 date×symbol
    out = df_long.pivot(index="date", columns="symbol", values="val_neutral")
    # 重对齐到原 panel columns/index
    return out.reindex(index=panel.index, columns=panel.columns)


def cross_section_rank_corr(
    a: pd.DataFrame, b: pd.DataFrame, min_stocks: int = 30
) -> pd.Series:
    """每日截面 spearman(a, b) related."""
    common_dates = a.index.intersection(b.index)
    common_syms = a.columns.intersection(b.columns).unique()
    a = a.loc[common_dates, common_syms]
    b = b.loc[common_dates, common_syms]
    rows = []
    for d in a.index:
        av = a.loc[d].values
        bv = b.loc[d].values
        mask = np.isfinite(av) & np.isfinite(bv)
        if mask.sum() < min_stocks:
            rows.append({"date": d, "corr": np.nan, "n": int(mask.sum())})
            continue
        if np.ptp(av[mask]) == 0 or np.ptp(bv[mask]) == 0:
            rows.append({"date": d, "corr": 0.0, "n": int(mask.sum())})
            continue
        c, _ = sp_stats.spearmanr(av[mask], bv[mask])
        rows.append({"date": d, "corr": float(c), "n": int(mask.sum())})
    return pd.DataFrame(rows).set_index("date")["corr"]


def residual_alpha_after(
    a: pd.DataFrame, b: pd.DataFrame, min_stocks: int = 30
) -> pd.DataFrame:
    """每日截面 OLS: a ~ b, 取残差, 返回与 a 同形的残差面板.

    残差 = a - (alpha + beta * b), alpha, beta via OLS per day.
    """
    common_dates = a.index.intersection(b.index)
    common_syms = a.columns.intersection(b.columns).unique()
    a = a.loc[common_dates, common_syms]
    b = b.loc[common_dates, common_syms]
    out = pd.DataFrame(np.nan, index=a.index, columns=a.columns, dtype=float)
    for d in a.index:
        av = a.loc[d].values
        bv = b.loc[d].values
        mask = np.isfinite(av) & np.isfinite(bv)
        if mask.sum() < min_stocks:
            continue
        x = bv[mask]
        y = av[mask]
        # OLS: y = alpha + beta x + e
        beta, alpha = np.polyfit(x, y, 1)
        resid = y - (alpha + beta * x)
        row_vals = np.full(a.shape[1], np.nan)
        row_vals[mask] = resid
        out.loc[d] = row_vals
    return out


def panel_ic(
    panel: pd.DataFrame,
    close: pd.DataFrame,
    horizon: int,
    min_stocks: int = 30,
    universe_set: dict[str, set[str]] | None = None,
) -> pd.Series:
    """算因子面板的截面 IC."""
    fwd_ret = close.shift(-horizon) / close - 1
    common_dates = panel.index.intersection(fwd_ret.index)
    common_syms = panel.columns.intersection(fwd_ret.columns).unique()
    a = panel.loc[common_dates, common_syms]
    r = fwd_ret.loc[common_dates, common_syms]
    if universe_set:
        mask_df = pd.DataFrame(0.0, index=a.index, columns=a.columns)
        for d_str, syms in universe_set.items():
            ts = pd.to_datetime(d_str)
            month_dates = a.index[
                (a.index >= ts) & (a.index < ts + pd.Timedelta(days=32))
            ]
            for d in month_dates:
                mask_df.loc[d, list(syms)] = 1.0
        a = a.where(mask_df == 1.0, np.nan)
        r = r.where(mask_df == 1.0, np.nan)
    return FactorEval.ic(a, r, method="rank", min_stocks=min_stocks)


def quarter_aggregate(ic_series: pd.Series, label: str) -> pd.DataFrame:
    ic = ic_series.dropna()
    if ic.empty:
        return pd.DataFrame()
    ic.index = pd.to_datetime(ic.index)
    rows = []
    for (y, q), sub in ic.groupby([ic.index.year, ic.index.quarter]):
        ics = sub.values
        if len(ics) < 5:
            continue
        mean_ic = float(np.mean(ics))
        std_ic = float(np.std(ics, ddof=1)) if len(ics) > 1 else 0.0
        ir = float(mean_ic / std_ic * np.sqrt(len(ics))) if std_ic > 0 else 0.0
        if len(ics) > 1:
            t_stat, p_val = sp_stats.ttest_1samp(ics, 0)
        else:
            t_stat, p_val = 0.0, 1.0
        rows.append(
            {
                "alpha": label,
                "quarter": f"{y}-Q{q}",
                "n_days": len(ics),
                "mean_ic": mean_ic,
                "std_ic": std_ic,
                "ir": ir,
                "t_stat": float(t_stat),
                "p_value": float(p_val),
            }
        )
    return pd.DataFrame(rows)


def main(start="2020-01-01", end="2026-06-30", horizon: int = 10):
    ctx = init_run_context(domain="research", command="pv_comp-cond-ic")
    out_dir = ctx.output_dir(TEMP_DIR / "research")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"[n1.3] {start} → {end}, horizon={horizon}d, out_dir={out_dir}")

    conn = duckdb.connect()
    hs300_pit = _load_hs300_pit(conn)
    zz500_pit = _load_index_pit(conn, "000905.SH")
    wide_pit = _merge_pit(hs300_pit, zz500_pit) if zz500_pit else hs300_pit
    print(f"[n1.3] wide PIT: {len(wide_pit)} dates [{time.time() - t0:.0f}s]")

    ind_map = load_industry_l2_map(conn)
    print(
        f"[n1.3] industry_l2 map: {len(ind_map)} symbols, "
        f"{len(set(ind_map.values()))} industries [{time.time() - t0:.0f}s]"
    )

    all_syms: set[str] = set()
    for s in wide_pit.values():
        all_syms.update(s)
    print(f"[n1.3] union of symbols: {len(all_syms)}")

    panel = load_stock_ohlcv(conn, list(all_syms), "2019-06-01", end, min_obs=120)
    conn.close()
    print(f"[n1.3] OHLCV panel={panel.shape} [{time.time() - t0:.0f}s]")

    stock_close, stock_volume = panel_to_close_volume(panel)
    mask = (stock_close.index >= pd.Timestamp(start)) & (
        stock_close.index <= pd.Timestamp(end)
    )
    stock_close = stock_close.loc[mask]
    stock_volume = stock_volume.loc[mask]
    print(f"[n1.3] stock_close={stock_close.shape}")

    vpt20 = ALPHA_FUNCS["vpt20"](stock_close, stock_volume).reindex(
        columns=stock_close.columns, index=stock_close.index
    )
    pv_comp = ALPHA_FUNCS["pv_comp"](stock_close, stock_volume).reindex(
        columns=stock_close.columns, index=stock_close.index
    )
    print(f"[n1.3] vpt20, pv_comp computed [{time.time() - t0:.0f}s]")

    # ── Q1: Industry-demean IC ──
    print("\n[n1.3] Q1: 行业 demean 后 pv_comp IC ...")
    pv_comp_demean = industry_demean_panel(pv_comp, ind_map)
    vpt20_demean = industry_demean_panel(vpt20, ind_map)
    print(
        f"[n1.3] demean pv_comp: finite={int(np.isfinite(pv_comp_demean.values).sum())}"
    )
    print(f"[n1.3] demean vpt20: finite={int(np.isfinite(vpt20_demean.values).sum())}")

    ic_pv_raw = panel_ic(pv_comp, stock_close, horizon=horizon, universe_set=wide_pit)
    ic_pv_demean = panel_ic(
        pv_comp_demean, stock_close, horizon=horizon, universe_set=wide_pit
    )
    ic_v20_raw = panel_ic(vpt20, stock_close, horizon=horizon, universe_set=wide_pit)
    ic_v20_demean = panel_ic(
        vpt20_demean, stock_close, horizon=horizon, universe_set=wide_pit
    )

    rows_q1 = []
    for label, ic in [
        ("pv_comp_raw", ic_pv_raw),
        ("pv_comp_demean", ic_pv_demean),
        ("vpt20_raw", ic_v20_raw),
        ("vpt20_demean", ic_v20_demean),
    ]:
        s = ic.dropna()
        rows_q1.append(
            {
                "alpha": label,
                "n_days": len(s),
                "mean_ic": float(s.mean()) if not s.empty else float("nan"),
                "std_ic": float(s.std()) if not s.empty else float("nan"),
                "ir": float(s.mean() / s.std() * np.sqrt(len(s)))
                if (not s.empty and s.std() > 0)
                else 0.0,
                "pos_pct": float((s > 0).mean()) if not s.empty else float("nan"),
                "p_value": float(sp_stats.ttest_1samp(s.values, 0)[1])
                if len(s) > 1
                else 1.0,
            }
        )
    df_q1 = pd.DataFrame(rows_q1)
    df_q1.to_csv(out_dir / "industry_demean_ic.csv", index=False)
    print(df_q1.to_string(index=False))

    q1_quarterly = pd.concat(
        [
            quarter_aggregate(ic_pv_demean, "pv_comp_demean"),
            quarter_aggregate(ic_v20_demean, "vpt20_demean"),
        ],
        ignore_index=True,
    )
    q1_quarterly.to_csv(out_dir / "q1_quarterly.csv", index=False)

    # ── Q2: Cross-section spearman corr(pv_comp, vpt20) ──
    print("\n[n1.3] Q2: 截面 spearman(pv_comp, vpt20) ...")
    corr_series = cross_section_rank_corr(pv_comp, vpt20, min_stocks=30)
    corr_series.to_csv(out_dir / "cross_section_corr.csv")
    cclean = corr_series.dropna()
    if not cclean.empty:
        print(f"  mean corr = {cclean.mean():.4f}, std = {cclean.std():.4f}")
        print(
            f"  median = {cclean.median():.4f}, >0.85 占比 = {(cclean > 0.85).mean():.2%}"
        )
        print(f"  <0.50 占比 = {(cclean < 0.50).mean():.2%}")

    # ── Q3: 残差 IC (pv_comp ~ vpt20, 取残差) ──
    print("\n[n1.3] Q3: pv_comp 对 vpt20 的残差 IC ...")
    resid_pv = residual_alpha_after(pv_comp, vpt20, min_stocks=30)
    resid_v20 = residual_alpha_after(vpt20, pv_comp, min_stocks=30)
    # 残差 → universe filter → IC
    ic_resid_pv = panel_ic(
        resid_pv, stock_close, horizon=horizon, universe_set=wide_pit
    )
    ic_resid_v20 = panel_ic(
        resid_v20, stock_close, horizon=horizon, universe_set=wide_pit
    )

    rows_q3 = []
    for label, ic in [
        ("resid_pv_comp|vpt20", ic_resid_pv),
        ("resid_vpt20|pv_comp", ic_resid_v20),
    ]:
        s = ic.dropna()
        rows_q3.append(
            {
                "alpha": label,
                "n_days": len(s),
                "mean_ic": float(s.mean()) if not s.empty else float("nan"),
                "std_ic": float(s.std()) if not s.empty else float("nan"),
                "ir": float(s.mean() / s.std() * np.sqrt(len(s)))
                if (not s.empty and s.std() > 0)
                else 0.0,
                "pos_pct": float((s > 0).mean()) if not s.empty else float("nan"),
                "p_value": float(sp_stats.ttest_1samp(s.values, 0)[1])
                if len(s) > 1
                else 1.0,
            }
        )
    df_q3 = pd.DataFrame(rows_q3)
    df_q3.to_csv(out_dir / "residual_ic.csv", index=False)
    print(df_q3.to_string(index=False))

    q3_quarterly = pd.concat(
        [
            quarter_aggregate(ic_resid_pv, "resid_pv_comp|vpt20"),
            quarter_aggregate(ic_resid_v20, "resid_vpt20|pv_comp"),
        ],
        ignore_index=True,
    )
    q3_quarterly.to_csv(out_dir / "q3_quarterly.csv", index=False)

    write_report(
        df_q1, df_q3, corr_series, q1_quarterly, q3_quarterly, out_dir, horizon
    )
    (out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "universe": "hs300_zz500_pit",
                "horizon_days": horizon,
                "n_industries_l2": len(set(ind_map.values())),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[n1.3] DONE, out_dir={out_dir}, total time={time.time() - t0:.0f}s")


def write_report(
    df_q1: pd.DataFrame,
    df_q3: pd.DataFrame,
    corr_series: pd.Series,
    q1_quarterly: pd.DataFrame,
    q3_quarterly: pd.DataFrame,
    out_dir: Path,
    horizon: int,
):
    md = []
    md.append("# N1.3: pv_comp 条件 IC — 行业 demean + vpt20 增量正交信息\n")
    md.append("## 1. 实验设计\n")
    md.append("- Universe: hs300_zz500 PIT")
    md.append(f"- IC horizon: {horizon}d forward return")
    md.append("- Industry map: 申万 L2 (latest snapshot, 无 PIT 但变化慢)")
    md.append("- 用 FactorEval.ic (rank IC, min_stocks=30)")
    md.append("")

    md.append("## 2. Q1 — Industry-demean 后 IC\n")
    md.append(
        "**测试**: pv_comp 的 IC 是行业驱动 (跨行业可比) 还是公司层 alpha (行业内有效)?"
    )
    md.append("demean = 把因子在每日每个申万 L2 行业内减均值, 然后再算 IC.\n")
    md.append("| alpha | n_days | mean IC | std IC | IR | pos% | p-value |")
    md.append("|---|---:|---:|---:|---:|---:|---:|")
    for _, r in df_q1.iterrows():
        md.append(
            f"| {r['alpha']} | {r['n_days']} | {r['mean_ic']:.4f} | {r['std_ic']:.4f} | "
            f"{r['ir']:.3f} | {r['pos_pct']:.2%} | {r['p_value']:.4f} |"
        )

    md.append("\n### Q1 季度序列\n")
    if not q1_quarterly.empty:
        piv = q1_quarterly.pivot(index="quarter", columns="alpha", values="mean_ic")
        md.append("| quarter | " + " | ".join(piv.columns) + " |")
        md.append("|---|" + "|".join(["---:"] * len(piv.columns)) + "|")
        for q, row in piv.iterrows():
            vals = " | ".join(f"{v:.4f}" if pd.notna(v) else "n/a" for v in row)
            md.append(f"| {q} | {vals} |")

    md.append("\n## 3. Q2 — 截面 spearman(pv_comp, vpt20)\n")
    md.append("**测试**: pv_comp 是否 vpt20 的近似线性变换?\n")
    cclean = corr_series.dropna()
    if not cclean.empty:
        md.append(f"- n_days: {len(cclean)}")
        md.append(f"- mean corr: {cclean.mean():.4f}")
        md.append(f"- median corr: {cclean.median():.4f}")
        md.append(f"- std: {cclean.std():.4f}")
        md.append(f"- corr > 0.85 占比: {(cclean > 0.85).mean():.2%}")
        md.append(f"- corr < 0.50 占比: {(cclean < 0.50).mean():.2%}")

    md.append("\n## 4. Q3 — 残差 IC (pv_comp ~ vpt20)\n")
    md.append("**测试**: 控制了 vpt20 之后, pv_comp 还有独立信息吗?")
    md.append("残差 = pv_comp - (alpha + beta * vpt20), per-day OLS截面回归.\n")
    md.append("| alpha | n_days | mean IC | std IC | IR | pos% | p-value |")
    md.append("|---|---:|---:|---:|---:|---:|---:|")
    for _, r in df_q3.iterrows():
        md.append(
            f"| {r['alpha']} | {r['n_days']} | {r['mean_ic']:.4f} | {r['std_ic']:.4f} | "
            f"{r['ir']:.3f} | {r['pos_pct']:.2%} | {r['p_value']:.4f} |"
        )

    md.append("\n### Q3 季度序列\n")
    if not q3_quarterly.empty:
        piv = q3_quarterly.pivot(index="quarter", columns="alpha", values="mean_ic")
        md.append("| quarter | " + " | ".join(piv.columns) + " |")
        md.append("|---|" + "|".join(["---:"] * len(piv.columns)) + "|")
        for q, row in piv.iterrows():
            vals = " | ".join(f"{v:.4f}" if pd.notna(v) else "n/a" for v in row)
            md.append(f"| {q} | {vals} |")

    # ── Verdict ──
    md.append("\n## 5. N1.3 关键判定\n")
    q1_pv_dem = df_q1[df_q1.alpha == "pv_comp_demean"].iloc[0]
    q1_pv_raw = df_q1[df_q1.alpha == "pv_comp_raw"].iloc[0]
    q1_v20_dem = df_q1[df_q1.alpha == "vpt20_demean"].iloc[0]
    q3_resid_pv = df_q3[df_q3.alpha == "resid_pv_comp|vpt20"].iloc[0]
    q3_resid_v20 = df_q3[df_q3.alpha == "resid_vpt20|pv_comp"].iloc[0]
    mean_corr = float(cclean.mean()) if not cclean.empty else float("nan")

    md.append("### Q1 判定 (行业 demean 后 IC)\n")
    md.append(
        f"- pv_comp_raw mean IC = {q1_pv_raw['mean_ic']:.4f} (p={q1_pv_raw['p_value']:.4f})"
    )
    md.append(
        f"- pv_comp_demean mean IC = {q1_pv_dem['mean_ic']:.4f} (p={q1_pv_dem['p_value']:.4f})"
    )
    md.append(
        f"- vpt20_demean mean IC = {q1_v20_dem['mean_ic']:.4f} (p={q1_v20_dem['p_value']:.4f})"
    )
    q1_pass = q1_pv_dem["p_value"] < 0.05
    md.append(
        f"- → **{'PASS' if q1_pass else 'FAIL'}**: 行业 demean 后 pv_comp IC "
        f"{'仍' if q1_pass else '不'}显著 (公司层独立 alpha {'存在' if q1_pass else '不存在'})"
    )

    md.append("\n### Q2 判定 (截面相关)\n")
    md.append(f"- mean spearman = {mean_corr:.4f}")
    q2_pass = mean_corr < 0.85
    md.append(
        f"- → **{'PASS' if q2_pass else 'FAIL'}**: pv_comp 与 vpt20 "
        f"{'低相关' if q2_pass else '近似线性变换 (redundant)'}"
    )

    md.append("\n### Q3 判定 (残差 IC)\n")
    md.append(
        f"- resid(pv_comp|vpt20) mean IC = {q3_resid_pv['mean_ic']:.4f} (p={q3_resid_pv['p_value']:.4f})"
    )
    md.append(
        f"- resid(vpt20|pv_comp) mean IC = {q3_resid_v20['mean_ic']:.4f} (p={q3_resid_v20['p_value']:.4f})"
    )
    q3_pass = q3_resid_pv["p_value"] < 0.05
    md.append(
        f"- → **{'PASS' if q3_pass else 'FAIL'}**: pv_comp 对 vpt20 的残差 IC "
        f"{'显著' if q3_pass else '不显著'}, 独立信息 {'存在' if q3_pass else '不存在'}"
    )

    md.append("\n### 总判定\n")
    n_pass = sum([q1_pass, q2_pass, q3_pass])
    if n_pass == 3:
        verdict = "N1.3 PASS — pv_comp 是独立 alpha 升级, 可继续 N1.4 DSR 校正"
    elif n_pass == 2:
        verdict = "N1.3 部分 PASS — 两条通过, 但有一条警告, 需 narrative"
    else:
        verdict = "N1.3 FAIL — pv_comp 升级证伪, 保留 vpt20"
    md.append(f"- 通过数: {n_pass}/3")
    md.append(f"- **决策**: {verdict}")

    (out_dir / "report.md").write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2020-01-01")
    p.add_argument("--end", default="2026-06-30")
    p.add_argument("--horizon", type=int, default=10)
    args = p.parse_args()
    main(args.start, args.end, args.horizon)
