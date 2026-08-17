"""Full factor evaluation pipeline — clean version.

P1: Load 1027 factors via cache.get_many (batch) → fast_ic_eval → results_all.csv
P2: Top-N → UnifiedEvaluator Gate evaluation → gate_results.csv
P3: Pass-gate factors → issue certificates
P4: Write champions_registry.json

Run in background:
    nohup python3 scripts/full_eval_pipeline_v2.py > logs/full_eval.log 2>&1 &
"""

from __future__ import annotations

import gc
import glob
import json
import logging
import time
from pathlib import Path

# Silence noisy FactorCache logs BEFORE importing it
logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("logs/full_eval.log"),
    ],
)
for name in (
    "analysis_v2",
    "analysis_v2.core",
    "FactorCache",
    "analysis_v2.core.factor_cache",
    "pyarrow",
):
    logging.getLogger(name).setLevel(logging.ERROR)

logger = logging.getLogger("full_eval")
logger.setLevel(logging.INFO)

import pandas as pd
import pyarrow.parquet as pq

from analysis_v2.core import FactorCache
from analysis_v2.core.fast_ic import fast_ic_eval

START = "2026-01-05"
END = "2026-06-30"
TOP_N = 30
OUT_DIR = Path("data_cache/temp/evaluation/full_scan_20260708")
OUT_DIR.mkdir(parents=True, exist_ok=True)
CHUNK = 100  # factors per batch


def write_manifest(stage: str, **kwargs):
    payload = {"stage": stage, "timestamp": pd.Timestamp.now().isoformat(), **kwargs}
    with open(OUT_DIR / f"manifest_{stage}.json", "w") as f:
        json.dump(payload, f, indent=2, default=str)


def main():
    t0 = time.time()
    cache = FactorCache()
    file_handler = logging.FileHandler("logs/full_eval.log")
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    )
    logger.addHandler(file_handler)

    # ── Market data ──
    logger.info("Loading market panel...")
    ohlcv = cache.load_market_panel(START, END)
    close = ohlcv["close"]
    rets = close.pct_change().shift(-1).fillna(0)
    logger.info(f"Market: {close.shape}")

    # ── Factor names ──
    files = sorted(
        glob.glob("data_cache/factors/consolidated_v3/2026/factors_*.parquet")
    )
    s = pq.read_schema(files[0])
    meta = {
        "date",
        "symbol",
        "__fragment_index",
        "__batch_index",
        "__last_in_fragment",
        "__filename",
    }
    all_names = [c for c in s.names if c not in meta]
    logger.info(f"Target factors: {len(all_names)}")

    # ── P1: Batch IC scan ──
    t_p1 = time.time()
    all_dfs: list[pd.DataFrame] = []
    pan = {}
    for i, name in enumerate(all_names):
        try:
            f = cache.get(name, START, END)
            if f is not None and not f.empty and f.notna().sum().sum() > 0:
                pan[name] = f
        except Exception:
            pass

        # Flush every CHUNK
        if len(pan) >= CHUNK or i == len(all_names) - 1:
            if pan:
                try:
                    r = fast_ic_eval(pan, rets, min_dates=10, min_stocks=30)
                    if not r.empty:
                        all_dfs.append(r)
                    # Checkpoint each chunk
                    chunk_id = i // CHUNK
                    if not r.empty:
                        r.to_csv(
                            OUT_DIR / f"checkpoint_{chunk_id:03d}.csv", index=False
                        )
                except Exception as e:
                    logger.warning(f"IC eval failed at chunk {i}: {e}")
                pan = {}
                gc.collect()

        if (i + 1) % 50 == 0:
            n_valid = sum(len(x) for x in all_dfs)
            logger.info(
                f"  [{i + 1}/{len(all_names)}] valid={n_valid}, {time.time() - t0:.0f}s"
            )

    if all_dfs:
        results = pd.concat(all_dfs, ignore_index=True)
        results = results.sort_values("ic_ir", key=abs, ascending=False).reset_index(
            drop=True
        )
        results.to_csv(OUT_DIR / "results_p1.csv", index=False)
        logger.info(f"P1 done: {len(results)} valid factors, {time.time() - t_p1:.0f}s")
        write_manifest(
            "p1_ic_scan", n_factors=len(results), elapsed_s=time.time() - t_p1
        )
    else:
        logger.error("P1 produced no results — aborting")
        return

    # ── P2: Gate eval for Top-N ──
    t_p2 = time.time()
    top = results.head(TOP_N).copy()
    logger.info(f"\n=== P2: Gate evaluation for top {TOP_N} ===")
    try:
        from analysis_v2.evaluation.unified import FactorEval

        evaluator = FactorEval()
    except ImportError as e:
        logger.error(f"UnifiedEvaluator unavailable: {e}")
        return

    gate_rows = []
    for i, row in top.iterrows():
        name = row["factor"]
        try:
            f = cache.get(name, START, END)
            if f is None or f.empty:
                gate_rows.append(
                    {"factor": name, "gate_pass": False, "reason": "no_data"}
                )
                continue
            common_d = f.index.intersection(rets.index)
            common_s = f.columns.intersection(rets.columns)
            f_aligned = f.loc[common_d, common_s]
            r_aligned = rets.loc[common_d, common_s]

            ic_series = evaluator.ic(f_aligned, r_aligned)
            ic_summary = evaluator.ic_summary(ic_series)
            quality = evaluator.quality(f_aligned)

            gate_pass = (
                abs(ic_summary.get("mean_ic", 0)) >= 0.02
                and abs(ic_summary.get("ir", 0)) >= 0.3
                and quality.get("coverage", 0) >= 0.3
            )
            gate_rows.append(
                {
                    "factor": name,
                    "ic_mean": ic_summary.get("mean_ic"),
                    "ir": ic_summary.get("ir"),
                    "t_stat": ic_summary.get("t_stat"),
                    "p_value": ic_summary.get("p_value"),
                    "coverage": quality.get("coverage"),
                    "nan_ratio": quality.get("nan_ratio"),
                    "gate_pass": gate_pass,
                }
            )
        except Exception as e:
            gate_rows.append({"factor": name, "gate_pass": False, "error": str(e)[:80]})

    gate_df = pd.DataFrame(gate_rows)
    gate_df.to_csv(OUT_DIR / "gate_results.csv", index=False)
    n_pass = int(gate_df["gate_pass"].sum()) if "gate_pass" in gate_df.columns else 0
    logger.info(
        f"P2 done: {n_pass}/{len(gate_df)} passed gate, {time.time() - t_p2:.0f}s"
    )
    write_manifest("p2_gate_eval", n_evaluated=len(gate_df), n_pass=n_pass)

    # ── P3+P4: Champions registry ──
    champions = []
    passing = (
        gate_df[gate_df["gate_pass"]]
        if "gate_pass" in gate_df.columns
        else pd.DataFrame()
    )
    for _, row in passing.iterrows():
        champions.append(
            {
                "name": row["factor"],
                "ic_mean": float(row.get("ic_mean", 0) or 0),
                "ir": float(row.get("ir", 0) or 0),
                "t_stat": float(row.get("t_stat", 0) or 0),
                "p_value": float(row.get("p_value", 0) or 0),
                "coverage": float(row.get("coverage", 0) or 0),
                "promoted_at": pd.Timestamp.now().isoformat(),
                "period": f"{START}~{END}",
            }
        )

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

    print(f"\n=== Total: {time.time() - t0:.0f}s ===")
    print(f"Results: {OUT_DIR / 'results_p1.csv'}")
    print(f"Gate:    {OUT_DIR / 'gate_results.csv'}")
    print(f"Champions: {registry_path}")
    if champions:
        print("\nTop 5 champions:")
        for c in champions[:5]:
            print(f"  {c['name']:35s} IC={c['ic_mean']:.4f} IR={c['ir']:.3f}")


if __name__ == "__main__":
    main()
