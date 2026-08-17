#!/usr/bin/env python3
"""全量因子评估管道 P1+P2+P3+P4
- P1: 从 FactorCache 批量加载 1027 因子
- P2: 分批 fast_ic_eval → 合并 CSV
- P3: Top-N → UnifiedEvaluator Gate
- P4: 证书写入 champions_registry.json
"""

import gc
import glob
import json
import logging
import os
import time

import pandas as pd
import pyarrow.parquet as pq

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("full_eval")
t0 = time.time()

OUT_DIR = "data_cache/temp/evaluation/full_scan_20260708"
os.makedirs(OUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────────
# P1+P2: 加载 + 分批 IC 评估
# ─────────────────────────────────────────────────
from analysis_v2.core import FactorCache
from analysis_v2.core.fast_ic import fast_ic_eval

cache = FactorCache()

logger.info("Loading market panel...")
ohlcv = cache.load_market_panel("2026-01-05", "2026-06-30")
close = ohlcv["close"]
rets = close.pct_change().shift(-1)
logger.info(f"Market: {close.shape}")

# 因子列表（来自 consolidated_v3 schema）
files = sorted(glob.glob("data_cache/factors/consolidated_v3/2026/factors_*.parquet"))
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

# 分批：每 100 个因子加载 + 跑 IC + 写 chunk CSV
CHUNK = 100
all_results = []
n_panels = 0
n_no_data = 0
n_error = 0

for i in range(0, len(all_names), CHUNK):
    chunk_idx = i // CHUNK
    chunk = all_names[i : i + CHUNK]
    panels = {}
    for name in chunk:
        try:
            f = cache.get(name, "2026-01-05", "2026-06-30")
            if (
                f is not None
                and not f.empty
                and isinstance(f, pd.DataFrame)
                and f.notna().sum().sum() > 0
            ):
                panels[name] = f
                n_panels += 1
            else:
                n_no_data += 1
        except Exception:
            n_error += 1

    if panels:
        try:
            res = fast_ic_eval(panels, rets, min_dates=10, min_stocks=30)
            if not res.empty:
                res.to_csv(f"{OUT_DIR}/chunk_{chunk_idx:03d}.csv", index=False)
                all_results.append(res)
                logger.info(
                    f"  Chunk {chunk_idx:03d}: {len(panels)} panels → {len(res)} valid IC, total={sum(len(r) for r in all_results)} ({time.time() - t0:.0f}s)"
                )
        except Exception as e:
            logger.warning(f"  Chunk {chunk_idx} eval failed: {e}")

    del panels
    gc.collect()

logger.info(
    f"P1+P2 done: {n_panels} panels, {n_no_data} no_data, {n_error} errors, {len(all_results)} chunks ({time.time() - t0:.0f}s)"
)

# 合并
if all_results:
    full = pd.concat(all_results, ignore_index=True)
    full.to_csv(f"{OUT_DIR}/full_results.csv", index=False)
    logger.info(f"Total: {len(full)} factors with valid IC")

    # Top 50 by score
    top = full.sort_values("score", ascending=False).head(50).reset_index(drop=True)
    top.to_csv(f"{OUT_DIR}/top50.csv", index=False)
    print("\n=== Top 20 by score ===")
    print(
        top[["factor", "n_dates", "n_stocks", "ic_mean", "ic_ir", "score"]]
        .head(20)
        .to_string()
    )

    # ─────────────────────────────────────────────────
    # P3: Top-N → Gate evaluation via UnifiedEvaluator
    # ─────────────────────────────────────────────────
    logger.info("\n=== P3: Top-N Gate evaluation ===")
    try:
        from analysis_v2.evaluation.unified import FactorEval

        evaluator = FactorEval()
        certificates = []

        # 取 Top 20
        for idx, row in top.head(20).iterrows():
            fname = row["factor"]
            try:
                panel = cache.get(fname, "2026-01-05", "2026-06-30")
                if panel is None or panel.empty:
                    continue

                # 跑 IC + 显著性
                ic = evaluator.ic(panel, rets)
                ic_summary = evaluator.ic_summary(ic)

                cert = {
                    "factor": fname,
                    "n_dates": int(row["n_dates"]),
                    "n_stocks": int(row["n_stocks"]),
                    "ic_mean": float(ic_summary.get("mean_ic", row["ic_mean"])),
                    "ic_ir": float(ic_summary.get("ir", row["ic_ir"])),
                    "t_stat": float(ic_summary.get("t_stat", 0)),
                    "p_value": float(ic_summary.get("p_value", 1)),
                    "score": float(row["score"]),
                    "gate_status": "PASS"
                    if row["score"] > 60 and abs(row["ic_ir"]) > 0.3
                    else "FAIL",
                    "eval_date": pd.Timestamp.now().strftime("%Y-%m-%d"),
                    "period": "2026-01-05~2026-06-30",
                }
                certificates.append(cert)
                logger.info(
                    f"  [{idx + 1}] {fname}: IC={cert['ic_mean']:.4f} IR={cert['ic_ir']:.3f} t={cert['t_stat']:.2f} → {cert['gate_status']}"
                )
            except Exception as e:
                logger.warning(f"  {fname} gate failed: {e}")

        # ─────────────────────────────────────────────────
        # P4: 写入 champions_registry.json
        # ─────────────────────────────────────────────────
        registry_path = OUT_DIR + "/champions_registry.json"
        registry = {
            "generated_at": pd.Timestamp.now().isoformat(),
            "period": "2026-01-05~2026-06-30",
            "n_factors_evaluated": len(full),
            "n_certificates": len(certificates),
            "certificates": certificates,
        }
        with open(registry_path, "w") as f:
            json.dump(registry, f, indent=2, ensure_ascii=False, default=str)

        logger.info(f"P3+P4 done: {len(certificates)} certificates → {registry_path}")

        # Print summary
        passed = [c for c in certificates if c["gate_status"] == "PASS"]
        print("\n=== Champion Registry ===")
        print(f"Total eval: {len(full)} factors")
        print(f"Certificates: {len(certificates)}, PASS: {len(passed)}")
        print("\nPASS factors:")
        for c in passed:
            print(
                f"  {c['factor']:35s} IC={c['ic_mean']:.4f} IR={c['ic_ir']:.3f} score={c['score']:.1f}"
            )
    except Exception as e:
        logger.error(f"P3/P4 failed: {e}", exc_info=True)

print(f"\n=== Total: {time.time() - t0:.0f}s ===")
