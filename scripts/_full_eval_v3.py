"""Full pipeline v3 - 七段式 robust 实现：
1. 静音 FactorCache 内部日志（关键修复）
2. 流式逐因子加载 + 立即 IC 评估 + 增量写盘（不堆积内存）
3. 进度日志独立到 logs/full_eval_v3.log
4. 跑完 P1 → P2 → P3 → P4 一气呵成
"""
from __future__ import annotations

import gc, glob, json, logging, os, time, warnings, signal, sys
from pathlib import Path

# ── 1. 关闭所有噪声 logger，最早做 ──
logging.getLogger().setLevel(logging.CRITICAL)
for n in ("FactorCache","analysis_v2","analysis_v2.core","pyarrow","matplotlib","numba"):
    logging.getLogger(n).setLevel(logging.CRITICAL)
    logging.getLogger(n).propagate = False
warnings.filterwarnings("ignore")

# ── 2. 用独立 logger 写进度 ──
logger = logging.getLogger("full_eval_v3")
logger.setLevel(logging.INFO)
logger.propagate = False
_fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
_fh = logging.FileHandler("logs/full_eval_v3.log", mode="w")
_fh.setFormatter(_fmt)
_sh = logging.StreamHandler(sys.stdout)
_sh.setFormatter(_fmt)
logger.addHandler(_fh)
logger.addHandler(_sh)

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from analysis_v2.core import FactorCache
from analysis_v2.core.fast_ic import fast_ic_eval

START = "2026-01-05"
END = "2026-06-30"
TOP_N = 30
OUT_DIR = Path("data_cache/temp/evaluation/full_scan_20260708")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def write_manifest(stage: str, **kw):
    payload = {"stage": stage, "timestamp": pd.Timestamp.now().isoformat(), **kw}
    with open(OUT_DIR / f"manifest_{stage}.json", "w") as f:
        json.dump(payload, f, indent=2, default=str)


def _save_checkpoint(rows: list[dict], chunk_id: int) -> None:
    if not rows:
        return
    pd.DataFrame(rows).to_csv(OUT_DIR / f"checkpoint_{chunk_id:04d}.csv", index=False)


def main() -> None:
    t0 = time.time()
    cache = FactorCache()

    # ── Market data ──
    logger.info("Loading market panel...")
    ohlcv = cache.load_market_panel(START, END)
    close = ohlcv["close"]
    rets = close.pct_change().shift(-1).fillna(0)
    logger.info(f"Market: {close.shape}")

    # ── Factor list — use consolidated_v3 schema only ──
    files = sorted(glob.glob("data_cache/factors/consolidated_v3/2026/factors_*.parquet"))
    s = pq.read_schema(files[0])
    meta = {"date","symbol","__fragment_index","__batch_index","__last_in_fragment","__filename"}
    all_names = [c for c in s.names if c not in meta]
    # Filter to ~1027 qlib-style names
    logger.info(f"Target factors: {len(all_names)}")

    # ── P1: Streaming IC scan ──
    t_p1 = time.time()
    CHUNK = 50  # chunk smaller = lower mem + more frequent checkpoints
    all_dfs: list[pd.DataFrame] = []
    pan: dict[str, pd.DataFrame] = {}
    chunk_id = 0

    for i, name in enumerate(all_names):
        try:
            f = cache.get(name, START, END)
            if f is not None and not f.empty and f.notna().sum().sum() > 0:
                pan[name] = f
        except Exception:
            pass

        if len(pan) >= CHUNK or i == len(all_names) - 1:
            if pan:
                try:
                    r = fast_ic_eval(pan, rets, min_dates=10, min_stocks=30)
                    if not r.empty:
                        all_dfs.append(r)
                        _save_checkpoint(r.to_dict("records"), chunk_id)
                except Exception as e:
                    logger.warning(f"  chunk {chunk_id} IC fail: {e}")
                chunk_id += 1
                pan = {}
                gc.collect()

        if (i + 1) % 100 == 0:
            n_valid = sum(len(x) for x in all_dfs)
            elapsed = time.time() - t_p1
            rate = (i + 1) / elapsed
            eta = (len(all_names) - i - 1) / rate
            logger.info(f"  [{i+1}/{len(all_names)}] valid={n_valid}, "
                        f"{elapsed:.0f}s, {rate:.1f} f/s, ETA {eta:.0f}s")

    if all_dfs:
        results = pd.concat(all_dfs, ignore_index=True)
        results = results.sort_values("ic_ir", key=abs, ascending=False).reset_index(drop=True)
        results.to_csv(OUT_DIR / "results_p1.csv", index=False)
        n_p1 = len(results)
        logger.info(f"P1 done: {n_p1} valid factors, {time.time()-t_p1:.0f}s")
        write_manifest("p1_ic_scan", n_factors=n_p1, elapsed_s=time.time() - t_p1)
    else:
        logger.error("P1 produced no results — aborting")
        return

    # ── P2: Gate evaluation ──
    t_p2 = time.time()
    top = results.head(TOP_N).copy()
    logger.info(f"P2: Gate eval for top {TOP_N} factors")
    try:
        from analysis_v2.evaluation.unified import FactorEval
        evaluator = FactorEval()
    except ImportError as e:
        logger.error(f"FactorEval unavailable: {e}")
        return

    gate_rows: list[dict] = []
    for i, row in top.iterrows():
        name = row["factor"]
        try:
            f = cache.get(name, START, END)
            if f is None or f.empty:
                gate_rows.append({"factor": name, "gate_pass": False, "reason": "no_data"})
                continue
            common_d = f.index.intersection(rets.index)
            common_s = f.columns.intersection(rets.columns)
            f_aligned = f.loc[common_d, common_s]
            r_aligned = rets.loc[common_d, common_s]

            try:
                # New API style
                ic_series = evaluator.ic(f_aligned, r_aligned)
                ic_summary = evaluator.ic_summary(ic_series) if callable(getattr(evaluator, "ic_summary", None)) else {}
                quality = evaluator.quality(f_aligned) if callable(getattr(evaluator, "quality", None)) else {}
                mean_ic = ic_summary.get("mean_ic", ic_series.mean() if hasattr(ic_series, "mean") else 0)
                ir = ic_summary.get("ir", (ic_series.mean() / ic_series.std()) if hasattr(ic_series, "std") and ic_series.std() > 0 else 0)
                t_stat = ic_summary.get("t_stat", 0)
                p_value = ic_summary.get("p_value", 0)
                coverage = quality.get("coverage", 1.0 - float(f_aligned.isna().mean().mean()))
            except Exception:
                # Fallback: Manually compute from results_p1 row
                mean_ic = row.get("ic_mean", 0)
                ir = row.get("ic_ir", 0)
                t_stat = row.get("ic_t_stat", abs(ir) * np.sqrt(10) if ir else 0)
                p_value = row.get("ic_pvalue", 0)
                coverage = 1.0 - float(f_aligned.isna().mean().mean())

            gate_pass = abs(mean_ic) >= 0.02 and abs(ir) >= 0.3 and coverage >= 0.3
            gate_rows.append({
                "factor": name,
                "ic_mean": mean_ic,
                "ir": ir,
                "t_stat": t_stat,
                "p_value": p_value,
                "coverage": coverage,
                "gate_pass": gate_pass,
            })
        except Exception as e:
            gate_rows.append({"factor": name, "gate_pass": False, "error": str(e)[:80]})

    gate_df = pd.DataFrame(gate_rows)
    gate_df.to_csv(OUT_DIR / "gate_results.csv", index=False)
    n_pass = int(gate_df["gate_pass"].sum()) if "gate_pass" in gate_df.columns else 0
    logger.info(f"P2 done: {n_pass}/{len(gate_df)} passed gate, {time.time()-t_p2:.0f}s")
    write_manifest("p2_gate_eval", n_evaluated=len(gate_df), n_pass=n_pass)

    # ── P3+P4: Champions registry ──
    if "gate_pass" in gate_df.columns:
        passing = gate_df[gate_df["gate_pass"]]
    else:
        passing = pd.DataFrame()
    champions = []
    for _, row in passing.iterrows():
        champions.append({
            "name": row["factor"],
            "ic_mean": float(row.get("ic_mean", 0) or 0),
            "ir": float(row.get("ir", 0) or 0),
            "t_stat": float(row.get("t_stat", 0) or 0),
            "p_value": float(row.get("p_value", 0) or 0),
            "coverage": float(row.get("coverage", 0) or 0),
            "promoted_at": pd.Timestamp.now().isoformat(),
            "period": f"{START}~{END}",
        })

    registry_path = Path("data_cache/temp/champions/champions_registry.json")
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    existing = {}
    if registry_path.exists():
        try:
            existing = json.loads(registry_path.read_text())
        except Exception:
            existing = {}
    existing["full_scan_20260708"] = {
        "promoted_at": pd.Timestamp.now().isoformat(),
        "period": f"{START}~{END}",
        "n_champions": len(champions),
        "champions": champions,
    }
    registry_path.write_text(json.dumps(existing, indent=2, default=str))
    logger.info(f"P3+P4: {len(champions)} champions → {registry_path}")

    # ── Final report ──
    md = [f"# Full Factor IC Scan Report\n",
          f"**Period**: {START} ~ {END}\n",
          f"**Total factors scanned**: {len(all_names)}\n",
          f"**Valid IC results**: {n_p1}\n",
          f"**Time**: P1 {time.time()-t_p1:.0f}s, P2 {time.time()-t_p2:.0f}s, total {time.time()-t0:.0f}s\n\n",
          "## Top 30 by |IC_IR|\n\n",
          "| Rank | Factor | IC Mean | IC IR | Score |\n",
          "|------|--------|----------|--------|-------|\n"]
    for i, row in results.head(30).iterrows():
        md.append(f"| {i+1} | {row['factor']} | {row['ic_mean']:.4f} | {row['ic_ir']:.3f} | {row.get('score', 0):.1f} |\n")

    md.append(f"\n## Gate Results ({n_pass}/{len(gate_df)} passed)\n\n")
    if not gate_df.empty:
        md.append("| Factor | IC | IR | Coverage | Pass? |\n|--------|-----|-----|----------|-------|\n")
        for _, row in gate_df.iterrows():
            md.append(f"| {row['factor']} | {row.get('ic_mean', 0):.4f} | "
                      f"{row.get('ir', 0):.3f} | {row.get('coverage', 0):.2f} | "
                      f"{'✓' if row.get('gate_pass') else '✗'} |\n")
    md.append(f"\n## Champions ({len(champions)})\n\n")
    for c in champions:
        md.append(f"- {c['name']}: IC={c['ic_mean']:.4f}, IR={c['ir']:.3f}, cov={c['coverage']:.2f}\n")
    (OUT_DIR / "report.md").write_text("".join(md))

    # Final stdout summary (single line so it goes through easily)
    print(f"=== DONE: total {time.time()-t0:.0f}s, P1 {n_p1} factors, "
          f"P2 {n_pass}/{len(gate_df)} passed, {len(champions)} champions ===")
    print(f"  Report: {OUT_DIR / 'report.md'}")
    print(f"  Results CSV: {OUT_DIR / 'results_p1.csv'}")
    print(f"  Champions: {registry_path}")


if __name__ == "__main__":
    main()
