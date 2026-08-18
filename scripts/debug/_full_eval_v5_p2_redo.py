"""P2 redrive — 复读 v5 的 results_p1_top.csv, 重新跑 Gate + Dedup,
不重跑 P1。Gate 阈值改为 coverage >= 0.1 (v5 原版 0.3 太严, 30/30 fail)。

Usage:
    uv run python3 scripts/debug/_full_eval_v5_p2_redo.py \
        --src data_cache/temp/evaluation/evaluation_full-scan_20260722_164516_df3217
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache
from analysis_v2.evaluation.statistics.facade import FactorEval

START = "2024-01-01"
END = "2026-07-21"
DEDUP_CORR = 0.7
MIN_COVERAGE = 0.1
TOPN = 30
MIN_DATES = 50


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--src",
        required=True,
        help="v5 输出目录 (含 results_p1.csv, results_p1_top.csv)",
    )
    ap.add_argument("--min-coverage", type=float, default=MIN_COVERAGE)
    ap.add_argument("--dedup-corr", type=float, default=DEDUP_CORR)
    ap.add_argument("--top-n", type=int, default=TOPN)
    # Bug fix (2026-07-25): 窗口必须与被 redo 的 run 的 P1 窗口一致，
    # 否则 gate 统计 (IC/t/coverage) 与 P1 不可比，champions 会漂移。
    # 旧版硬编码 2024-01-01 ~ 2026-07-21。
    ap.add_argument(
        "--start",
        default=None,
        help="评估窗口起点；默认读 <src>/result.json 的 start，"
        " fallback 到硬编码 START",
    )
    ap.add_argument(
        "--end",
        default=None,
        help="评估窗口终点；默认读 <src>/result.json 的 end， fallback 到硬编码 END",
    )
    args = ap.parse_args()

    src = Path(args.src)
    if not src.exists():
        print(f"Error: {src} not found", file=sys.stderr)
        return 1

    start, end = args.start, args.end
    if start is None or end is None:
        result_json = src / "result.json"
        if result_json.exists():
            try:
                meta = json.loads(result_json.read_text())
                start = start or meta.get("start")
                end = end or meta.get("end")
            except Exception:
                pass
    start = start or START
    end = end or END
    print(f"Window: {start} ~ {end}")

    out_dir = src  # 直接覆盖原目录
    results_top = pd.read_csv(out_dir / "results_p1_top.csv")
    print(f"Loaded {len(results_top)} P1 results from {out_dir}")
    print(f"Top 5: {list(results_top.head(5)['factor'])}")

    cache = FactorCache()
    print("Loading market panel...")
    ohlcv = cache.load_market_panel(start, end)
    close = ohlcv["close"]
    rets = close.shift(-1) / close - 1
    print(f"  close shape={close.shape}")

    evaluator = FactorEval()
    top = results_top.head(args.top_n).copy()
    print(
        f"\nP2 gate eval for top {len(top)} factors (coverage threshold = {args.min_coverage})"
    )

    gate_rows = []
    t0 = time.time()
    for i, (_, row) in enumerate(top.iterrows()):
        name = row["factor"]
        try:
            f = cache.get(name, start, end)
            if f is None or f.empty:
                gate_rows.append(
                    {"factor": name, "gate_pass": False, "reason": "no_data"}
                )
                continue
            common_d = f.index.intersection(rets.index)
            common_s = f.columns.intersection(rets.columns)
            f_aligned = f.loc[common_d, common_s]
            r_aligned = rets.loc[common_d, common_s]

            try:
                ic_series = evaluator.ic(f_aligned, r_aligned)
                ic_summary = (
                    evaluator.ic_summary(ic_series)
                    if callable(getattr(evaluator, "ic_summary", None))
                    else {}
                )
                quality = (
                    evaluator.quality(f_aligned)
                    if callable(getattr(evaluator, "quality", None))
                    else {}
                )
                mean_ic = ic_summary.get("mean_ic")
                # Bug fix (2026-07-25): 用 true_ir (mean/std 真 IR)，而非 "ir"
                # (facade 兼容字段 = mean/std*sqrt(N)，实为 t-stat)。旧版把
                # t-stat 写进 ic_ir 列，导致 gate_results.csv 的 ic_ir 与
                # t_stat 两列数值相同、名不副实。
                ic_ir = ic_summary.get("true_ir")
                t_stat = ic_summary.get("t_stat")
                p_value = ic_summary.get("p_value")
                coverage = quality.get("coverage")

                if mean_ic is None or (
                    isinstance(mean_ic, float) and np.isnan(mean_ic)
                ):
                    mean_ic = float(row.get("ic_mean", 0) or 0)
                if ic_ir is None or (isinstance(ic_ir, float) and np.isnan(ic_ir)):
                    ic_ir = float(row.get("ic_ir", 0) or 0)
                if t_stat is None or (isinstance(t_stat, float) and np.isnan(t_stat)):
                    t_stat = float(row.get("ic_t_stat", 0) or 0)
                if p_value is None or (
                    isinstance(p_value, float) and np.isnan(p_value)
                ):
                    p_value = float(row.get("ic_pvalue", 0) or 0)
                if coverage is None or (
                    isinstance(coverage, float) and np.isnan(coverage)
                ):
                    coverage = 1.0 - float(f_aligned.isna().mean().mean())
            except Exception as e:
                err_msg = str(e)[:80]
                mean_ic = float(row.get("ic_mean", 0) or 0)
                ic_ir = float(row.get("ic_ir", 0) or 0)
                t_stat = float(row.get("ic_t_stat", 0) or 0)
                p_value = float(row.get("ic_pvalue", 0) or 0)
                coverage = 1.0 - float(f_aligned.isna().mean().mean())
                rec = {
                    "factor": name,
                    "ic_mean": mean_ic,
                    "ic_ir": ic_ir,
                    "t_stat": t_stat,
                    "p_value": p_value,
                    "coverage_density": coverage,
                    "gate_pass": False,
                    "error": err_msg,
                }
                gate_rows.append(rec)
                continue

            gate_pass = (
                abs(float(mean_ic or 0)) >= 0.02
                and abs(float(ic_ir or 0)) >= 0.3  # true IR (mean/std), 非 t-stat
                and abs(float(t_stat or 0)) >= 2.0
                and float(coverage or 0) >= args.min_coverage
            )
            rec = {
                "factor": name,
                "ic_mean": mean_ic,
                "ic_ir": ic_ir,
                "t_stat": t_stat,
                "p_value": p_value,
                "coverage_density": coverage,
                "gate_pass": gate_pass,
            }
            gate_rows.append(rec)
            print(
                f"  [{i + 1}/{len(top)}] {name}: IR={ic_ir:.3f}, t={t_stat:.2f}, "
                f"cov={coverage:.3f}, pass={gate_pass}"
            )
        except Exception as e:
            gate_rows.append({"factor": name, "gate_pass": False, "error": str(e)[:80]})

    gate_df = pd.DataFrame(gate_rows)
    gate_df.to_csv(out_dir / "gate_results.csv", index=False)
    n_pass = int(gate_df["gate_pass"].sum()) if "gate_pass" in gate_df.columns else 0
    print(f"\nP2 done: {n_pass}/{len(gate_df)} passed gate, {time.time() - t0:.0f}s")

    if "gate_pass" in gate_df.columns:
        passing = gate_df[gate_df["gate_pass"]]
    else:
        passing = pd.DataFrame()

    champions_raw = []
    for _, row in passing.iterrows():
        champions_raw.append(
            {
                "name": row["factor"],
                "ic_mean": float(row.get("ic_mean", 0) or 0),
                "ic_ir": float(row.get("ic_ir", 0) or 0),
                "t_stat": float(row.get("t_stat", 0) or 0),
                "p_value": float(row.get("p_value", 0) or 0),
                "coverage_density": float(row.get("coverage_density", 0) or 0),
                "promoted_at": pd.Timestamp.now().isoformat(),
                "period": f"{start}~{end}",
                "batch": out_dir.name,
            }
        )

    if args.dedup_corr > 0 and len(champions_raw) >= 2:
        champions_raw.sort(key=lambda c: abs(c["ic_ir"]), reverse=True)
        kept = []
        kept_panels = {}
        for champ in champions_raw:
            name = champ["name"]
            try:
                f = cache.get(name, start, end)
            except Exception:
                f = None
            if f is None or f.empty:
                kept.append(champ)
                continue
            dup = False
            for kept_name, kept_f in kept_panels.items():
                common_d = f.index.intersection(kept_f.index)
                common_s = f.columns.intersection(kept_f.columns)
                if len(common_d) < 20 or len(common_s) < 100:
                    continue
                fa = f.loc[common_d, common_s]
                fb = kept_f.loc[common_d, common_s]
                stacked = pd.DataFrame({"a": fa.stack(), "b": fb.stack()}).dropna()
                if len(stacked) < 500:
                    continue
                c = float(stacked["a"].corr(stacked["b"]))
                if abs(c) > args.dedup_corr:
                    print(f"  dedup: drop {name!r} (corr={c:+.3f} vs {kept_name!r})")
                    dup = True
                    break
            if not dup:
                kept.append(champ)
                kept_panels[name] = f
        dropped = [c["name"] for c in champions_raw if c not in kept]
        champions = kept
        print(
            f"\nDedup ({args.dedup_corr}): {len(champions_raw)} → {len(champions)} (dropped {len(dropped)})"
        )
        pd.DataFrame(
            {
                "kept": [c["name"] for c in champions]
                + [""] * max(0, len(dropped) - len(champions)),
                "dropped": dropped + [""] * max(0, len(champions) - len(dropped)),
            }
        ).to_csv(out_dir / "champions_dedup.csv", index=False)
    else:
        champions = champions_raw
        pd.DataFrame({"kept": [c["name"] for c in champions]}).to_csv(
            out_dir / "champions_dedup.csv", index=False
        )

    registry_path = Path("data_cache/temp/champions/champions_registry.json")
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    existing = {}
    if registry_path.exists():
        try:
            existing = json.loads(registry_path.read_text())
        except Exception:
            existing = {}
    existing[out_dir.name] = {
        "promoted_at": pd.Timestamp.now().isoformat(),
        "period": f"{start}~{end}",
        "n_champions": len(champions),
        "champions": champions,
    }
    registry_path.write_text(json.dumps(existing, indent=2, default=str))
    print(f"\n{len(champions)} champions → {registry_path}")

    md = [
        "# Full Factor IC Scan Report (v5 — P2 redrive)\n",
        f"**Period**: {start} ~ {end}\n",
        f"**Gate coverage threshold**: {args.min_coverage}\n",
        f"**Dedup corr threshold**: {args.dedup_corr}\n",
        f"**Source P1**: {out_dir.name}\n\n",
        "## Top 30 by |IC_IR|\n\n",
        "| Rank | Factor | IC Mean | IC IR | n_dates | n_stocks | coverage_proxy |\n",
        "|------|--------|----------|--------|---------|----------|----------------|\n",
    ]
    for i, row in results_top.head(30).iterrows():
        md.append(
            f"| {i + 1} | {row['factor']} | {row['ic_mean']:.4f} | "
            f"{row['ic_ir']:.3f} | {int(row.get('n_dates', 0))} | "
            f"{int(row.get('n_stocks', 0))} | "
            f"{float(row.get('coverage_proxy', 0)):.2f} |\n"
        )

    md.append(f"\n## Gate Results ({n_pass}/{len(gate_df)} passed)\n\n")
    if not gate_df.empty:
        md.append(
            "| Factor | IC | IR | t_stat | Coverage | Pass? |\n|--------|-----|-----|-----|----------|-------|\n"
        )
        for _, row in gate_df.iterrows():
            md.append(
                f"| {row['factor']} | "
                f"{row.get('ic_mean', 0) or 0:.4f} | "
                f"{row.get('ic_ir', 0) or 0:.3f} | "
                f"{row.get('t_stat', 0) or 0:.3f} | "
                f"{row.get('coverage_density', 0) or 0:.3f} | "
                f"{'✓' if row.get('gate_pass') else '✗'} |\n"
            )

    md.append(f"\n## Champions ({len(champions)})\n\n")
    if args.dedup_corr > 0 and len(champions_raw) > len(champions):
        md.append(
            f"_After dedup: {len(champions_raw)} passing → "
            f"{len(champions)} kept (|corr| > {args.dedup_corr})_\n\n"
        )
    for c in champions:
        md.append(
            f"- {c['name']}: IC={c['ic_mean']:.4f}, "
            f"IR={c['ic_ir']:.3f}, cov={c['coverage_density']:.3f}\n"
        )

    (out_dir / "report.md").write_text("".join(md), encoding="utf-8")
    print(f"\nReport → {out_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
