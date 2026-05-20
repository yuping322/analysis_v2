"""Cluster-based training runner: 4 clusters × v2/v3 = 8 results.

Usage:
    python -m analysis_v2.ml.cluster.train_clusters
    python -m analysis_v2.ml.cluster.train_clusters --method v2
    python -m analysis_v2.ml.cluster.train_clusters --method v3
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from analysis_v2.core.config import PROJECT_ROOT
from analysis_v2.data._error import API_EXCEPTIONS, _MUST_RERAISE

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

CLUSTER_DIR = (
    PROJECT_ROOT / "data_cache" / "temp" / "evaluation" / "stock_clusters" / "20260515"
)
OUTPUT_DIR = PROJECT_ROOT / "data_cache" / "temp" / "evaluation" / "cluster_training"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class TrainResult:
    cluster_id: int
    cluster_name: str
    n_stocks_in_cluster: int
    n_stocks_matched: int
    method: str
    status: str
    metrics: dict[str, Any]
    output_path: str
    duration_s: float


def _load_cluster_files() -> list[tuple[int, str, Path]]:
    """Find cluster CSV files and return (id, name, path)."""
    if not CLUSTER_DIR.exists():
        logger.error("Cluster dir not found: %s", CLUSTER_DIR)
        return []

    clusters: list[tuple[int, str, Path]] = []
    for f in sorted(CLUSTER_DIR.glob("cluster_*.csv")):
        name = f.stem  # cluster_0_高换手_小盘_2105
        parts = name.split("_", 2)  # ["cluster", "0", "高换手_小盘_2105"]
        if len(parts) >= 3:
            try:
                cid = int(parts[1])
            except ValueError:
                continue
            clusters.append((cid, name, f))

    clusters.sort(key=lambda x: x[0])
    return clusters


def _count_matched_stocks(
    csv_path: Path, factor_col: str = "stock_id", source: str = "v2"
) -> int:
    """Count how many cluster stocks exist in the factor data."""
    try:
        cluster_ids = set(pd.read_csv(csv_path)["stock_id"].tolist())

        if source == "v2":
            weekly_dir = PROJECT_ROOT / "data_cache" / "ml_data" / "factors_weekly"
            if weekly_dir.exists():
                sample_files = sorted(weekly_dir.glob("factors_*.csv"))[:3]
                if sample_files:
                    all_ids = set()
                    for sf in sample_files:
                        df = pd.read_csv(sf, nrows=0)
                        sid_col = "stock_id" if "stock_id" in df.columns else df.columns[0]
                        df = pd.read_csv(sf, usecols=[sid_col])
                        all_ids.update(df[sid_col].dropna().tolist())
                    return len(cluster_ids & all_ids)
        elif source == "v3":
            daily_dir = PROJECT_ROOT / "data_cache" / "ml_data" / "factors"
            if daily_dir.exists():
                sample_files = sorted(daily_dir.rglob("factors_*.csv"))[:3]
                if sample_files:
                    all_ids = set()
                    for sf in sample_files:
                        df = pd.read_csv(sf, nrows=0)
                        icol = "instrument" if "instrument" in df.columns else df.columns[0]
                        df = pd.read_csv(sf, usecols=[icol])
                        all_ids.update(df[icol].dropna().tolist())
                    return len(cluster_ids & all_ids)
    except API_EXCEPTIONS:
        pass
    return -1  # unknown


def train_v2(csv_path: Path) -> TrainResult:
    """Run v2 weekly pipeline on a cluster."""
    from analysis_v2.ml.v2.pipeline import PipelineConfig, WeakFactorPipelineV2

    # Extract cluster info from filename: cluster_0_高换手_小盘_2105
    stem = csv_path.stem
    parts = stem.split("_", 2)
    cid = int(parts[1]) if len(parts) >= 3 else 0
    cluster_name = parts[2] if len(parts) >= 3 else stem

    n_stocks = len(pd.read_csv(csv_path))
    n_matched = _count_matched_stocks(csv_path, source="v2")

    config = PipelineConfig(stock_list_csv=str(csv_path))
    pipeline = WeakFactorPipelineV2(config)

    t0 = time.time()
    try:
        result = pipeline.run()
        elapsed = time.time() - t0

        # Extract key metrics
        oof_pred = result.get("oof_predictions")
        metrics = {}
        if oof_pred is not None and len(oof_pred) > 0:
            # Compute rank IC vs pchg
            from scipy import stats

            from analysis_v2.ml.v2.run_phase1 import compute_oof_rank_ic

            label_col = "pchg"
            panel = pipeline.panel
            if panel is not None:
                label = panel.df.set_index(["date", "stock_id"])[label_col]
                ic = compute_oof_rank_ic(oof_pred, label)
                metrics["rank_ic"] = round(ic, 4) if not pd.isna(ic) else None

        metrics["n_weights"] = len(result.get("weights", []))
        metrics["n_family_scores"] = len(result.get("family_scores", pd.DataFrame()))

        train_result = TrainResult(
            cluster_id=cid,
            cluster_name=cluster_name,
            n_stocks_in_cluster=n_stocks,
            n_stocks_matched=n_matched,
            method="v2",
            status="ok",
            metrics=metrics,
            output_path=str(OUTPUT_DIR / f"v2_{csv_path.stem}.json"),
            duration_s=elapsed,
        )
    except API_EXCEPTIONS as e:
        elapsed = time.time() - t0
        train_result = TrainResult(
            cluster_id=cid,
            cluster_name=cluster_name,
            n_stocks_in_cluster=n_stocks,
            n_stocks_matched=n_matched,
            method="v2",
            status=f"error: {e}",
            metrics={},
            output_path="",
            duration_s=elapsed,
        )
        logger.exception("v2 training failed for %s", csv_path.name)

    return train_result


def train_v3(csv_path: Path) -> TrainResult:
    """Run v3 daily training on a cluster (via subprocess)."""
    # Parse: cluster_0_高换手_小盘_2105
    stem = csv_path.stem
    parts = stem.split("_", 2)
    cid = int(parts[1]) if len(parts) >= 3 else 0
    cluster_name = parts[2] if len(parts) >= 3 else stem

    n_stocks = len(pd.read_csv(csv_path))
    n_matched = _count_matched_stocks(csv_path, source="v3")

    output_path = OUTPUT_DIR / f"v3_{csv_path.stem}.json"

    t0 = time.time()
    try:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "analysis_v2.ml.v3.train",
                "--stock-list-csv",
                str(csv_path),
                "--model",
                "ridge",
                "--n-splits",
                "3",
                "--label-horizon",
                "1",
            ],
            capture_output=True,
            text=True,
            timeout=600,
            cwd=str(PROJECT_ROOT),
        )
        elapsed = time.time() - t0

        # Parse IC from stdout
        metrics: dict[str, Any] = {}
        for line in result.stdout.splitlines():
            if "均值 IC:" in line:
                try:
                    ic_str = line.split("均值 IC:")[1].strip().split()[0]
                    metrics["mean_ic"] = float(ic_str)
                except (ValueError, IndexError):
                    pass
            if "正比率:" in line:
                try:
                    pos_str = line.split("正比率:")[1].strip()
                    metrics["positive_rate"] = pos_str
                except (ValueError, IndexError):
                    pass

        if result.returncode != 0:
            logger.error("v3 training failed: %s", result.stderr[:500])
            status = f"error: rc={result.returncode}"
        else:
            status = "ok"

        # Save output
        output_data = {
            "cluster_id": cid,
            "cluster_name": cluster_name,
            "n_stocks_in_cluster": n_stocks,
            "n_stocks_matched": n_matched,
            "method": "v3",
            "status": status,
            "metrics": metrics,
            "stdout": result.stdout[-2000:],
            "stderr": result.stderr[-500:],
            "duration_s": elapsed,
        }
        with open(output_path, "w") as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False, default=str)

        train_result = TrainResult(
            cluster_id=cid,
            cluster_name=cluster_name,
            n_stocks_in_cluster=n_stocks,
            n_stocks_matched=n_matched,
            method="v3",
            status=status,
            metrics=metrics,
            output_path=str(output_path),
            duration_s=elapsed,
        )
    except subprocess.TimeoutExpired:
        elapsed = time.time() - t0
        train_result = TrainResult(
            cluster_id=cid,
            cluster_name=cluster_name,
            n_stocks_in_cluster=n_stocks,
            n_stocks_matched=n_matched,
            method="v3",
            status="timeout",
            metrics={},
            output_path="",
            duration_s=elapsed,
        )
    except API_EXCEPTIONS as e:
        elapsed = time.time() - t0
        train_result = TrainResult(
            cluster_id=cid,
            cluster_name=cluster_name,
            n_stocks_in_cluster=n_stocks,
            n_stocks_matched=n_matched,
            method="v3",
            status=f"error: {e}",
            metrics={},
            output_path="",
            duration_s=elapsed,
        )
        logger.exception("v3 training failed for %s", csv_path.name)

    return train_result


def print_summary(results: list[TrainResult]) -> None:
    """Print comparison table."""
    print("\n" + "=" * 100)
    print("聚类训练结果汇总")
    print("=" * 100)
    print(
        f"{'集群':>3s} {'名称':<25s} {'方法':>3s} {'聚类内':>6s} {'匹配':>6s} {'状态':<12s} {'排名IC':>8s} {'耗时':>6s}"
    )
    print("-" * 100)

    for r in sorted(results, key=lambda x: (x.cluster_id, x.method)):
        status_short = r.status[:11]
        ic_str = ""
        if r.metrics:
            if "rank_ic" in r.metrics and r.metrics["rank_ic"] is not None:
                ic_str = f"{r.metrics['rank_ic']:.4f}"
            elif "mean_ic" in r.metrics and r.metrics["mean_ic"] is not None:
                ic_str = f"{r.metrics['mean_ic']:.4f}"

        matched_str = str(r.n_stocks_matched) if r.n_stocks_matched >= 0 else "?"
        print(
            f"{r.cluster_id:>3d} {r.cluster_name:<25s} {r.method:>3s} "
            f"{r.n_stocks_in_cluster:>6d} {matched_str:>6s} "
            f"{status_short:<12s} {ic_str:>8s} {r.duration_s:>5.1f}s"
        )

    print("-" * 100)
    ok_count = sum(1 for r in results if r.status == "ok")
    print(f"成功: {ok_count}/{len(results)}")
    print(f"输出: {OUTPUT_DIR}")
    print("=" * 100)


def main() -> None:
    parser = argparse.ArgumentParser(description="聚类训练批量运行")
    parser.add_argument(
        "--method", type=str, default="v2,v3", help="v2, v3, 或 v2,v3"
    )
    args = parser.parse_args()

    methods = [m.strip() for m in args.method.split(",")]

    clusters = _load_cluster_files()
    if not clusters:
        logger.error("No cluster files found in %s", CLUSTER_DIR)
        return

    logger.info("Found %d cluster files: %s", len(clusters), CLUSTER_DIR)
    for cid, name, path in clusters:
        logger.info("  [%d] %s → %d stocks in CSV", cid, name, len(pd.read_csv(path)))

    results: list[TrainResult] = []

    for cid, name, csv_path in clusters:
        if "v2" in methods:
            logger.info("\n%s", "=" * 60)
            logger.info("Training v2 on cluster [%d] %s", cid, name)
            logger.info("%s", "=" * 60)
            r = train_v2(csv_path)
            results.append(r)

        if "v3" in methods:
            logger.info("\n%s", "=" * 60)
            logger.info("Training v3 on cluster [%d] %s", cid, name)
            logger.info("%s", "=" * 60)
            r = train_v3(csv_path)
            results.append(r)

    print_summary(results)

    # Save all results summary
    summary_path = OUTPUT_DIR / "summary.json"
    summary_data = [
        {
            "cluster_id": r.cluster_id,
            "cluster_name": r.cluster_name,
            "method": r.method,
            "n_stocks_in_cluster": r.n_stocks_in_cluster,
            "n_stocks_matched": r.n_stocks_matched,
            "status": r.status,
            "metrics": r.metrics,
            "duration_s": r.duration_s,
        }
        for r in results
    ]
    with open(summary_path, "w") as f:
        json.dump(summary_data, f, indent=2, ensure_ascii=False)
    logger.info("Summary saved: %s", summary_path)


if __name__ == "__main__":
    main()
