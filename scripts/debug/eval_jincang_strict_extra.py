"""N4: PIT 重建扩 cs_top800 / cs_top1000 — universe 宽度全谱补全.

来源: docs/research/beta_alpha_next_steps_20260722.md §1 N4
依赖: scripts/debug/eval_jincang_strict.py (复用 build_mktcap_pit + 5 alpha 信号)

补全 universe 宽度全谱 Sharpe 曲线——把 cs_top800 / cs_top1000 加到 jincang_strict
105-cell 矩阵里, 跑同一 5alpha × 3period 网格, 验证小盘/微盘风格在严格 PIT 下能否复现
AGENTS.md 原记录的真实数.

输出: data_cache/temp/research/research_jincang-strict-extra_<run_id>/
  results.csv           # 30 行 (2 universe × 5 alpha × 3 period)
  report.md
  manifest.json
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

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_SCRIPTS_DIR = _REPO_ROOT / "scripts" / "debug"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from eval_jincang_strict import (  # type: ignore
    ALPHA_FUNCS,
    build_mktcap_pit,
    load_etf_close,
    load_stock_ohlcv,
    panel_to_close_volume,
    run_beta_alpha_with_alpha,
)

from analysis_v2.backtesting.etf_backtest import _compute_metrics
from analysis_v2.cli_commands.etf import _load_industry_map
from analysis_v2.core.config import TEMP_DIR
from analysis_v2.core.run_context import init_run_context

EXTRA_UNIVERSES = [
    ("cs_top800", "mktcap", (800, None)),
    ("cs_top1000", "mktcap", (1000, None)),
]


def run_grid(
    universes: dict[str, dict[str, set[str]]],
    etf_close,
    etf_volume,
    stock_close,
    stock_volume,
    alpha_scores_d: dict[str, pd.DataFrame],
    start: str,
    end: str,
    out_dir: Path,
    baseline_results_csv: Path | None = None,
) -> pd.DataFrame:
    """跑 2 universe × 5 alpha × 3 period = 30 cells."""
    rows = []
    total = len(universes) * len(ALPHA_FUNCS) * 3
    cnt = 0

    for uname, u_pit in universes.items():
        all_u_syms = set().union(*u_pit.values())
        u_cols = [s for s in stock_close.columns if s in all_u_syms]
        print(
            f"\n[n4] universe={uname} (PIT dates={len(u_pit)}, symbols={len(all_u_syms)}, cols_in_panel={len(u_cols)})"
        )
        if not u_cols:
            print("  SKIP: no overlapping columns")
            continue

        for aname, asc in alpha_scores_d.items():
            if asc is None:
                continue
            for pname, p_start, p_end in [
                ("full", start, end),
                ("IS", "2020-01-01", "2023-12-31"),
                ("OOS", "2024-01-01", "2026-06-30"),
            ]:
                cnt += 1
                t1 = time.time()
                e_mask = (etf_close.index >= pd.Timestamp(p_start)) & (
                    etf_close.index <= pd.Timestamp(p_end)
                )
                s_mask = (stock_close.index >= pd.Timestamp(p_start)) & (
                    stock_close.index <= pd.Timestamp(p_end)
                )
                ec_p = etf_close.loc[e_mask]
                ev_p = etf_volume.loc[e_mask]
                sc_p = stock_close.loc[s_mask, u_cols]
                sv_p = stock_volume.loc[s_mask, u_cols]
                pit_p = {d: s for d, s in u_pit.items() if p_start <= d <= p_end}
                asc_p = asc.loc[s_mask, u_cols]

                if not pit_p or ec_p.shape[0] < 60:
                    rows.append(
                        {
                            "universe": uname,
                            "alpha": aname,
                            "period": pname,
                            "sharpe": np.nan,
                            "ann_ret": np.nan,
                            "max_dd": np.nan,
                            "n_dates": int(ec_p.shape[0]),
                            "n_pit": len(pit_p),
                            "error": "too short",
                        }
                    )
                    print(f"  [{cnt}/{total}] {uname}+{aname}+{pname}: SKIP")
                    continue

                try:
                    nav = run_beta_alpha_with_alpha(
                        ec_p,
                        ev_p,
                        sc_p,
                        sv_p,
                        pit_p,
                        _load_industry_map(duckdb.connect()),
                        asc_p,
                    )
                    m = _compute_metrics(nav)
                    rows.append(
                        {
                            "universe": uname,
                            "alpha": aname,
                            "period": pname,
                            "sharpe": m["sharpe_ratio"],
                            "ann_ret": m["annual_return"],
                            "max_dd": m["max_drawdown"],
                            "n_dates": int(ec_p.shape[0]),
                            "n_pit": len(pit_p),
                            "error": "",
                        }
                    )
                    print(
                        f"  [{cnt}/{total}] {uname}+{aname}+{pname}: "
                        f"Sh={m['sharpe_ratio']:.3f} Ret={m['annual_return']:.3f} "
                        f"DD={m['max_drawdown']:.3f} [{time.time() - t1:.0f}s]"
                    )
                except Exception as e:
                    rows.append(
                        {
                            "universe": uname,
                            "alpha": aname,
                            "period": pname,
                            "sharpe": np.nan,
                            "ann_ret": np.nan,
                            "max_dd": np.nan,
                            "n_dates": int(ec_p.shape[0]),
                            "n_pit": len(pit_p),
                            "error": str(e)[:80],
                        }
                    )
                    print(
                        f"  [{cnt}/{total}] {uname}+{aname}+{pname}: ERR {type(e).__name__}: {str(e)[:60]}"
                    )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "results.csv", index=False)
    print(
        f"\n[n4] wrote results.csv shape={df.shape}, total time={time.time() - t0_global:.0f}s"
    )
    return df


def merge_with_baseline(
    extra_df: pd.DataFrame,
    baseline_csv: Path | None,
) -> pd.DataFrame:
    """与 jincang_strict 主矩阵合并得到完整 universe 宽度全谱."""
    if baseline_csv is None or not baseline_csv.exists():
        return extra_df
    base = pd.read_csv(baseline_csv)
    return pd.concat([base, extra_df], ignore_index=True)


def write_report(extra_df: pd.DataFrame, full_df: pd.DataFrame, out_dir: Path):
    md = []
    md.append("# N4: universe 宽度全谱补全 (cs_top800 / cs_top1000)\n")
    md.append("## 1. 实验设计\n")
    md.append(
        "- 在 jincang_strict 105-cell 基础上扩 2 个 universe, 同 5 alpha × 3 period 网格"
    )
    md.append(
        "- **新增 universe**: cs_top800 (大盘股 proxy) / cs_top1000 (微盘股 proxy)"
    )
    md.append("- **Alpha**: vpt20 / rev20d / mom60d / pv_comp / equal")
    md.append("- **IS**: 2020-01-01 ~ 2023-12-31; **OOS**: 2024-01-01 ~ 2026-06-30\n")

    md.append("## 2. 新增 universe 单独结果 (30 cells)\n")
    md.append("| universe | alpha | period | Sharpe | AnnRet | MaxDD | n_pit |")
    md.append("|---|---|---|---:|---:|---:|---:|")
    for _, r in extra_df.iterrows():
        if pd.isna(r["sharpe"]):
            continue
        md.append(
            f"| {r['universe']} | {r['alpha']} | {r['period']} | "
            f"{r['sharpe']:.3f} | {r['ann_ret']:.3f} | {r['max_dd']:.3f} | {r['n_pit']} |"
        )

    md.append("\n## 3. Universe 宽度全谱 (Sharpe_full, 含基线)\n")
    piv = full_df[full_df.period == "full"].pivot_table(
        index="universe",
        columns="alpha",
        values="sharpe",
        aggfunc="first",
    )
    piv = piv.reindex(
        [
            "hs300",
            "hs300_zz500",
            "cs_top30",
            "cs_top50",
            "cs_top100",
            "cs_top200",
            "cs_top500",
            "cs_top800",
            "cs_top1000",
        ]
    )
    piv = piv.reindex(columns=["vpt20", "rev20d", "mom60d", "pv_comp", "equal"])
    md.append("| universe | " + " | ".join(piv.columns) + " |")
    md.append("|---|" + "|".join(["---:"] * len(piv.columns)) + "|")
    for u, row in piv.iterrows():
        vals = " | ".join(f"{v:.3f}" if pd.notna(v) else "n/a" for v in row)
        md.append(f"| {u} | {vals} |")

    md.append("\n## 4. OOS Sharpe 全谱\n")
    piv_oos = full_df[full_df.period == "OOS"].pivot_table(
        index="universe",
        columns="alpha",
        values="sharpe",
        aggfunc="first",
    )
    piv_oos = piv_oos.reindex(
        [
            "hs300",
            "hs300_zz500",
            "cs_top30",
            "cs_top50",
            "cs_top100",
            "cs_top200",
            "cs_top500",
            "cs_top800",
            "cs_top1000",
        ]
    )
    piv_oos = piv_oos.reindex(columns=["vpt20", "rev20d", "mom60d", "pv_comp", "equal"])
    md.append("| universe | " + " | ".join(piv_oos.columns) + " |")
    md.append("|---|" + "|".join(["---:"] * len(piv_oos.columns)) + "|")
    for u, row in piv_oos.iterrows():
        vals = " | ".join(f"{v:.3f}" if pd.notna(v) else "n/a" for v in row)
        md.append(f"| {u} | {vals} |")

    md.append("\n## 5. 关键结论 (vs vpt20 baseline)\n")
    bl_hs300 = full_df[
        (full_df.universe == "hs300")
        & (full_df.alpha == "vpt20")
        & (full_df.period == "full")
    ]
    bl_wide = full_df[
        (full_df.universe == "hs300_zz500")
        & (full_df.alpha == "vpt20")
        & (full_df.period == "full")
    ]
    bl_wide_sharpe = (
        float(bl_wide.iloc[0]["sharpe"]) if not bl_wide.empty else float("nan")
    )
    bl_hs300_sharpe = (
        float(bl_hs300.iloc[0]["sharpe"]) if not bl_hs300.empty else float("nan")
    )
    md.append(
        f"- v19 baseline (hs300+vpt20) full Sharpe: {bl_hs300_sharpe:.3f}"
        if not np.isnan(bl_hs300_sharpe)
        else "- v19 baseline (hs300+vpt20) full Sharpe: n/a"
    )
    md.append(
        f"- wide baseline (hs300_zz500+vpt20) full Sharpe: {bl_wide_sharpe:.3f}"
        if not np.isnan(bl_wide_sharpe)
        else "- wide baseline (hs300_zz500+vpt20) full Sharpe: n/a"
    )

    for u in ["cs_top800", "cs_top1000"]:
        for a in ["vpt20", "pv_comp"]:
            row = full_df[
                (full_df.universe == u)
                & (full_df.alpha == a)
                & (full_df.period == "full")
            ]
            if not row.empty and pd.notna(row.iloc[0]["sharpe"]):
                sh = row.iloc[0]["sharpe"]
                delta = sh - bl_wide_sharpe
                marker = "✓超 wide" if delta > 0 else "✗低于 wide"
                md.append(
                    f"- {u}+{a} full Sharpe={sh:.3f} (Δ vs wide = {delta:+.3f}) {marker}"
                )

    (out_dir / "report.md").write_text("\n".join(md), encoding="utf-8")


def main(start="2020-01-01", end="2026-06-30", baseline_csv: str | None = None):
    global t0_global
    ctx = init_run_context(domain="research", command="jincang-strict-extra")
    out_dir = ctx.output_dir(TEMP_DIR / "research")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    t0_global = t0
    print(f"[n4] {start} → {end}, out_dir={out_dir}")

    conn = duckdb.connect()
    etf_close, etf_volume = load_etf_close(conn, start, end)
    print(f"[n4] etf_close={etf_close.shape} [{time.time() - t0:.0f}s]")

    # 构建 cs_top800 / cs_top1000
    universes: dict[str, dict[str, set[str]]] = {}
    pit_data_start = "2019-06-01"
    for name, _k, p in EXTRA_UNIVERSES:
        top_n, bottom_n = p
        un = build_mktcap_pit(conn, pit_data_start, end, top_n, bottom_n)
        universes[name] = un
        latest = max(un.keys()) if un else "n/a"
        n = len(un.get(latest, set()))
        print(
            f"[n4] {name} PIT: {len(un)} dates, latest {latest}={n} stocks [{time.time() - t0:.0f}s]"
        )

    all_syms: set[str] = set()
    for u in universes.values():
        for s in u.values():
            all_syms.update(s)
    print(f"[n4] union of symbols: {len(all_syms)}")
    panel = load_stock_ohlcv(conn, list(all_syms), pit_data_start, end, min_obs=120)
    print(f"[n4] OHLCV panel={panel.shape} [{time.time() - t0:.0f}s]")
    conn.close()

    stock_close, stock_volume = panel_to_close_volume(panel)
    print(f"[n4] stock_close={stock_close.shape}, stock_volume={stock_volume.shape}")

    # Pre-compute alpha
    print("[n4] computing 5 alpha signals ...")
    alpha_scores_d: dict[str, pd.DataFrame] = {}
    for aname, fn in ALPHA_FUNCS.items():
        try:
            sc = fn(stock_close, stock_volume)
            sc = sc.reindex(columns=stock_close.columns, index=stock_close.index)
            alpha_scores_d[aname] = sc
            print(
                f"  {aname}: shape={sc.shape} finite={int(np.isfinite(sc.values).sum())}"
            )
        except Exception as e:
            print(f"  {aname}: FAILED: {e}")
            alpha_scores_d[aname] = None

    ind_map = _load_industry_map(duckdb.connect())

    extra_df = run_grid(
        universes,
        etf_close,
        etf_volume,
        stock_close,
        stock_volume,
        alpha_scores_d,
        start,
        end,
        out_dir,
    )

    # 与基线合并
    baseline_path = Path(baseline_csv) if baseline_csv else None
    full_df = merge_with_baseline(extra_df, baseline_path)
    full_df.to_csv(out_dir / "results_full.csv", index=False)

    write_report(extra_df, full_df, out_dir)
    (out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "is_period": "2020-01-01 ~ 2023-12-31",
                "oos_period": "2024-01-01 ~ 2026-06-30",
                "n_extra_universes": 2,
                "n_alphas": 5,
                "n_extra_cells": len(extra_df),
                "n_full_cells": len(full_df),
                "baseline_csv": str(baseline_path) if baseline_path else None,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[n4] DONE, out_dir={out_dir}, total time={time.time() - t0:.0f}s")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2020-01-01")
    p.add_argument("--end", default="2026-06-30")
    p.add_argument(
        "--baseline-csv",
        default="data_cache/temp/research/research_jincang-strict_20260722_130340_c1096e/results.csv",
        help="jincang_strict 主矩阵 results.csv, 合并后生成 full 谱",
    )
    args = p.parse_args()
    main(args.start, args.end, args.baseline_csv)
