"""N6: wide universe (hs300_zz500) 下重扫 conditional-IC 全库.

来源: docs/research/beta_alpha_verification_20260722.md §3 后续未做 (N6)
依赖: analysis_v2.evaluation.statistics.ic.conditional_ic + compute_beta_alpha_eligibility
       FactorCache.list_available / get_many

差异 vs CLI 默认 `eval conditional-ic`:
  - 默认 CLI: hb_pit = HS300 PIT (narrow)
  - 本脚本:  hb_pit = hs300 ∪ zz500 PIT (wide baseline, 与 jincang_strict wide universe 一致)
  - 其余算法 (compute_beta_alpha_eligibility / scan_factor_library / FDR α=0.05) 不变

判 (N6 PASS):
  - 至少有 5 个 FDR 显著因子, |corr_with_vpt20| < 0.30, |ic_ir| > 1.0
  - 这些因子进入候选清单 N6.3, 作为下一轮 alpha 升级候选

判 (N6 弱/FAIL):
  - 全库扫完后, 满足上述门槛的因子 < 5 → wide universe 下没有可继续做的 alpha 升级候选
  - 此时结论 = "wide + vpt20 已经收尾, 后续应转向 ML 集成而非单因子叠加"

输出: data_cache/temp/evaluation/research_cond_ic_wide_<run_id>/
  conditional_ic_ranking_wide.csv
  report.md
  manifest.json
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from datetime import timezone as _tz

import duckdb
import pandas as pd

from analysis_v2.backtesting.etf_backtest import compute_beta_alpha_eligibility
from analysis_v2.cli_commands.etf import (
    ETF_CODES,
    _load_hs300_pit,
    _load_index_pit,
    _load_industry_map,
    _merge_pit,
)
from analysis_v2.core import FactorCache
from analysis_v2.core.config import TEMP_DIR
from analysis_v2.core.run_context import (
    get_run_context,
    has_run_context,
    init_run_context,
)
from analysis_v2.evaluation.statistics.ic.conditional_ic import (
    build_eligibility_mask,
    scan_factor_library,
)


def main(
    start="2020-01-01",
    end="2026-06-30",
    fdr_alpha: float = 0.05,
    max_corr_with_ref: float = 0.30,
    min_abs_ir: float = 1.0,
    out_csv: str | None = None,
    factor_list: str | None = None,
    factor_list_file: str | None = None,
):
    if not has_run_context():
        init_run_context(domain="eval", command="cond-ic-wide")
    ctx = get_run_context()
    output_dir = ctx.output_dir(TEMP_DIR / "evaluation")
    output_dir.mkdir(parents=True, exist_ok=True)
    if out_csv is None:
        out_csv = str(output_dir / "conditional_ic_ranking_wide.csv")

    t0 = time.time()
    print(
        f"[n6] {start} → {end}, FDR α={fdr_alpha}, max_corr_with_vpt20={max_corr_with_ref}, "
        f"min_abs_ir={min_abs_ir}"
    )
    print(f"[n6] out_csv={out_csv}")

    conn = duckdb.connect()
    ec_str = ", ".join(repr(c) for c in ETF_CODES)
    etf_close = conn.execute(f"""
        SELECT UPPER(etf_code) s, date::DATE d, close
        FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet',
                          union_by_name=True, hive_partitioning=true)
        WHERE UPPER(etf_code) IN ({ec_str})
          AND date >= '{start}' AND date <= '{end}'
    """).fetchdf()
    etf_close = (
        etf_close.drop_duplicates(["d", "s"])
        .pivot(index="d", columns="s", values="close")
        .sort_index()
        .astype(float)
    )

    # ── wide pit = hs300 + zz500 ──
    hs300_pit = _load_hs300_pit(conn)
    zz500_pit = _load_index_pit(conn, "000905.SH")
    wide_pit = _merge_pit(hs300_pit, zz500_pit) if zz500_pit else hs300_pit
    ind_map = _load_industry_map(conn)
    print(
        f"[n6] wide PIT: {len(wide_pit)} months, "
        f"hs300 PIT {len(hs300_pit)} + zz500 PIT {len(zz500_pit) if zz500_pit else 0} "
        f"[{time.time() - t0:.0f}s]"
    )

    # 加载 wide universe 个股 close (只为限定有行情覆盖)
    latest_snap = max(wide_pit.keys())
    wide_all = sorted(wide_pit[latest_snap])
    print(f"[n6] wide universe latest snapshot: {len(wide_all)} stocks")

    sl_list = []
    for i in range(0, len(wide_all), 50):
        cs = ",".join(repr(s) for s in wide_all[i : i + 50])
        sl_list.append(
            conn.execute(f"""
            SELECT UPPER(symbol) s, date::DATE d, close
            FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet',
                              union_by_name=True, hive_partitioning=true)
            WHERE UPPER(symbol) IN ({cs})
              AND date >= '{start}' AND date <= '{end}' AND adjust='none'
        """).fetchdf()
        )
    stock_close = pd.concat(sl_list, ignore_index=True)
    stock_close = (
        stock_close.drop_duplicates(["d", "s"])
        .pivot(index="d", columns="s", values="close")
        .sort_index()
        .astype(float)
    )
    print(f"[n6] stock_close={stock_close.shape} [{time.time() - t0:.0f}s]")
    conn.close()

    # ── eligibility (wide) ──
    eligible_by_date = compute_beta_alpha_eligibility(
        etf_close,
        stock_close,
        wide_pit,
        ind_map,
    )
    print(
        f"[n6] eligible rebalance dates: {len(eligible_by_date)} "
        f"[{time.time() - t0:.0f}s]"
    )

    cache = FactorCache()
    ohlcv = cache.load_market_panel(start, end)
    close_panel = ohlcv["close"]
    returns_panel = close_panel.pct_change(20, fill_method=None).shift(-20)
    returns_panel.columns = returns_panel.columns.str.upper()
    print(f"[n6] returns_panel={returns_panel.shape} [{time.time() - t0:.0f}s]")

    # ── reference: vpt20 (现场算) ──
    from analysis_v2.backtesting.etf_backtest import _compute_vpt20

    vol_panel = ohlcv.get("volume")
    ref_panel = None
    if vol_panel is not None and not vol_panel.empty:
        ref_panel = _compute_vpt20(close_panel, vol_panel)
        ref_panel.columns = ref_panel.columns.str.upper()
        print(f"[n6] reference vpt20 shape={ref_panel.shape} [{time.time() - t0:.0f}s]")
    else:
        print("[n6] WARNING: no vol panel, skipping reference corr")

    # ── 全库扫描 ──
    if factor_list:
        factor_names = [s.strip() for s in factor_list.split(",") if s.strip()]
    elif factor_list_file:
        with open(factor_list_file, encoding="utf-8") as f:
            factor_names = [s.strip() for s in f if s.strip()]
        print(
            f"[n6] using factor whitelist from {factor_list_file}: {len(factor_names)} factors"
        )
    else:
        factor_names = cache.list_available(start, end)
    print(f"[n6] factor library: {len(factor_names)} factors")

    batch_size = 50
    all_results = []
    n_total_loaded = 0
    n_total_skip = 0
    mask = build_eligibility_mask(
        returns_panel.index,
        returns_panel.columns,
        eligible_by_date,
    )
    for i in range(0, len(factor_names), batch_size):
        batch = factor_names[i : i + batch_size]
        batch_panels = cache.get_many(
            batch, start, end, ohlcv_fallback=False, ffill_days=5
        )
        batch_panels = {
            k: (
                v
                if v is None or v.empty
                else v.rename(columns=lambda c: c.upper() if isinstance(c, str) else c)
            )
            for k, v in batch_panels.items()
        }
        batch_panels = {
            k: v for k, v in batch_panels.items() if v is not None and not v.empty
        }
        skipped = [f for f in batch if f not in batch_panels]
        n_total_loaded += len(batch_panels)
        n_total_skip += len(skipped)
        if not batch_panels:
            print(
                f"  batch {i // batch_size + 1}: 0/{len(batch)} loaded "
                f"[{time.time() - t0:.0f}s]"
            )
            continue
        df_batch = scan_factor_library(
            batch_panels,
            returns_panel,
            mask,
            reference_panel=ref_panel,
            fdr_alpha=fdr_alpha,
        )
        all_results.append(df_batch)
        print(
            f"  batch {i // batch_size + 1}: {len(batch_panels)}/{len(batch)} loaded, "
            f"{len(skipped)} skip [{time.time() - t0:.0f}s]"
        )

    if not all_results:
        print("[n6] ERROR: no factor panels loaded")
        return 1
    ranking = pd.concat(all_results, ignore_index=True)
    ranking = ranking.reindex(
        ranking["ic_ir"].abs().sort_values(ascending=False).index
    ).reset_index(drop=True)
    ranking.to_csv(out_csv, index=False)

    n_sig = int(ranking["fdr_significant"].sum()) if "fdr_significant" in ranking else 0
    print(f"\n[n6] written: {out_csv} ({len(ranking)} rows, {n_sig} FDR-significant)")

    # ── 候选清单: FDR 显著 + |corr_with_vpt20| < 0.30 + |ic_ir| > 1.0 ──
    if "corr_with_reference" in ranking.columns:
        cand = ranking[
            (ranking["fdr_significant"] == True)  # noqa: E712
            & (ranking["corr_with_reference"].abs() < max_corr_with_ref)
            & (ranking["ic_ir"].abs() > min_abs_ir)
        ].copy()
    else:
        cand = pd.DataFrame()
    cand_csv = str(output_dir / "candidate_alpha_upgrade.csv")
    cand.to_csv(cand_csv, index=False)
    print(
        f"[n6] candidates ({len(cand)} rows): FDR<.05 + |corr_vpt20|<{max_corr_with_ref} + "
        f"|ic_ir|>{min_abs_ir} → {cand_csv}"
    )

    # ── FDR 显著但与 vpt20 高相关的因子 — 单独看看 ──
    if "corr_with_reference" in ranking.columns:
        sig_only = ranking[(ranking["fdr_significant"] == True)]  # noqa: E712
        high_corr_sig = sig_only[
            sig_only["corr_with_reference"].abs() >= max_corr_with_ref
        ]
    else:
        high_corr_sig = pd.DataFrame()
    print(
        f"[n6] FDR sig total={n_sig}, high_corr_with_vpt20 (≥{max_corr_with_ref}) "
        f"={len(high_corr_sig)}, low_corr (<{max_corr_with_ref}) = {n_sig - len(high_corr_sig)}"
    )

    # manifest
    git_sha = "unknown"
    try:
        import subprocess as _sp

        git_sha = _sp.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=_sp.DEVNULL, text=True
        ).strip()
    except Exception:
        pass
    manifest = {
        "command": "research cond-ic-wide",
        "args": {
            "start": start,
            "end": end,
            "fdr_alpha": fdr_alpha,
            "universe": "hs300_zz500 PIT (wide)",
            "reference": "vpt20 (现场算 from OHLCV)",
            "max_corr_with_vpt20": max_corr_with_ref,
            "min_abs_ir": min_abs_ir,
            "factor_list": factor_list,
            "factor_list_file": factor_list_file,
            "whitelist": factor_list is not None or factor_list_file is not None,
        },
        "n_factors_scanned": len(factor_names),
        "n_results": len(ranking),
        "n_fdr_significant": n_sig,
        "n_candidates": len(cand),
        "exit_code": 0,
        "run_id": ctx.run_id,
        "time": datetime.now(_tz.utc).isoformat(),
        "git_sha": git_sha,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    write_report(ranking, cand, high_corr_sig, output_dir, manifest)
    print(f"[n6] DONE, total={time.time() - t0:.0f}s, out_dir={output_dir}")
    print(
        json.dumps(
            {
                "n_results": len(ranking),
                "n_fdr_significant": n_sig,
                "n_candidates": len(cand),
                "output": out_csv,
            }
        )
    )


def write_report(ranking, cand, high_corr_sig, output_dir, manifest):
    md = []
    md.append("# N6: wide universe (hs300_zz500) 重扫 conditional-IC\n")
    md.append("## 1. 实验设计\n")
    md.append(
        "- universe: hs300_zz500 PIT (wide baseline, 与 jincang_strict wide universe 同)"
    )
    md.append(f"- 时间: {manifest['args']['start']} → {manifest['args']['end']}")
    md.append(f"- FDR α: {manifest['args']['fdr_alpha']}")
    md.append(f"- reference: {manifest['args']['reference']}")
    md.append(
        f"- 候选门槛: FDR<.05 + |corr_with_vpt20|<{manifest['args']['max_corr_with_vpt20']} "
        f"+ |ic_ir|>{manifest['args']['min_abs_ir']}"
    )
    md.append(
        "- 算法口径与 CLI `eval conditional-ic` 一致, 唯一替换 hb_pit 为 wide PIT"
    )
    md.append("")

    md.append("## 2. 全库扫描结果\n")
    md.append(f"- 扫描因子数: {manifest['n_factors_scanned']}")
    md.append(f"- 有效结果数 (有面板且能算 IC): {manifest['n_results']}")
    md.append(
        f"- FDR 显著因子数: {manifest['n_fdr_significant']} "
        f"({manifest['n_fdr_significant'] / manifest['n_results']:.1%})"
    )
    md.append(
        f"- 候选清单数 (FDR<.05 且 |corr_vpt20|<0.30 且 |ic_ir|>1.0): {manifest['n_candidates']}"
    )
    md.append("")

    md.append("## 3. Top 20 因子 (按 |ic_ir| 降序)\n")
    md.append(
        "| rank | factor | IC mean | IC IR | n_dates | p_value | FDR sig | corr_vpt20 |"
    )
    md.append("|---:|---|---:|---:|---:|---:|:---:|---:|")
    for i, (_, r) in enumerate(ranking.head(20).iterrows(), 1):
        sig = "✓" if r.get("fdr_significant") else ""
        corr = r.get("corr_with_reference")
        corr_str = f"{corr:.3f}" if corr is not None and not pd.isna(corr) else "n/a"
        md.append(
            f"| {i} | {r['factor']} | {r['ic_mean']:.4f} | {r['ic_ir']:.3f} | "
            f"{r['n_dates']} | {r['p_value']:.4g} | {sig} | {corr_str} |"
        )

    md.append("\n## 4. 候选清单 (FDR 显著 + 低 vpt20 相关 + |IR|>1)\n")
    if not cand.empty:
        md.append(
            "| rank | factor | IC mean | IC IR | n_dates | corr_vpt20 | p_value_fdr |"
        )
        md.append("|---:|---|---:|---:|---:|---:|---:|")
        for i, (_, r) in enumerate(cand.iterrows(), 1):
            corr = r.get("corr_with_reference")
            corr_str = (
                f"{corr:.3f}" if corr is not None and not pd.isna(corr) else "n/a"
            )
            md.append(
                f"| {i} | {r['factor']} | {r['ic_mean']:.4f} | {r['ic_ir']:.3f} | "
                f"{r['n_dates']} | {corr_str} | {r['p_value_fdr']:.4g} |"
            )
    else:
        md.append("(空)")

    md.append("\n## 5. FDR 显著但与 vpt20 高相关 (corr ≥ 0.30)\n")
    if not high_corr_sig.empty:
        md.append("| factor | IC mean | IC IR | corr_vpt20 |")
        md.append("|---|---:|---:|---:|")
        for _, r in high_corr_sig.iterrows():
            corr = r.get("corr_with_reference")
            corr_str = (
                f"{corr:.3f}" if corr is not None and not pd.isna(corr) else "n/a"
            )
            md.append(
                f"| {r['factor']} | {r['ic_mean']:.4f} | {r['ic_ir']:.3f} | {corr_str} |"
            )
    else:
        md.append("(空或非常少)")

    md.append("\n## 6. N6 判定\n")
    n_cand = manifest["n_candidates"]
    if n_cand >= 5:
        verdict = (
            f"**N6 PASS**: 宽 universe 下找到 {n_cand} 个候选因子, "
            "FDR<.05 + |corr_vpt20|<0.30 + |IC IR|>1.0, "
            "可作为下一轮 alpha 升级候选库 (合成方式: IC 加权 + 行业中性化 + ML 集成, "
            "不再用简单残差叠加)"
        )
    elif n_cand > 0:
        verdict = (
            f"**N6 弱 PASS**: 仅 {n_cand} 个候选因子, 数量偏少, "
            "需要 narrative 决定是否进入下一轮合成"
        )
    else:
        verdict = (
            "**N6 FAIL**: 无因子满足 FDR<.05 + |corr_vpt20|<0.30 + |IC IR|>1.0, "
            "wide + vpt20 已收尾, 后续应转向 ML 集成或换 universe"
        )
    md.append(f"- {verdict}")

    (output_dir / "report.md").write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2020-01-01")
    p.add_argument("--end", default="2026-06-30")
    p.add_argument("--fdr-alpha", type=float, default=0.05)
    p.add_argument("--max-corr", type=float, default=0.30)
    p.add_argument("--min-ir", type=float, default=1.0)
    p.add_argument("--output", default=None)
    p.add_argument("--factor-list", default=None, help="逗号分隔因子名白名单")
    p.add_argument(
        "--factor-list-file", default=None, help="因子名白名单文件 (一行一个)"
    )
    args = p.parse_args()
    main(
        args.start,
        args.end,
        args.fdr_alpha,
        args.max_corr,
        args.min_ir,
        args.output,
        args.factor_list,
        args.factor_list_file,
    )
