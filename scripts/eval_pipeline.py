"""聚类评估流水线：先用 stock_cluster 跑出 K 个聚类，再为每个聚类评估因子。

用法:
    uv run python scripts/eval_pipeline.py --mode cluster --k 8 --start 2026-02-01 --end 2026-06-04
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

OUT_ROOT = PROJECT_ROOT / "data_cache" / "temp" / "evaluation" / "phase1_2026"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--mode",
        required=True,
        choices=["cluster", "index", "concept"],
    )
    p.add_argument(
        "--k",
        type=int,
        default=8,
        help="cluster 模式: K 个聚类",
    )
    p.add_argument("--start", default="2026-02-01")
    p.add_argument("--end", default="2026-06-04")
    p.add_argument(
        "--pools",
        default=None,
        help="index 模式: 逗号分隔指数列表（默认 HS300,ZZ500,ZZ1000）",
    )
    p.add_argument(
        "--concepts",
        default=None,
        help="concept 模式: 逗号分隔概念名（默认 全部）",
    )
    p.add_argument(
        "--limit-factors",
        type=int,
        default=0,
        help="每个 pool 限制因子数 (0=全部)",
    )
    p.add_argument(
        "--output-root",
        default=str(OUT_ROOT),
    )
    return p.parse_args()


def run_cluster_mode(args: argparse.Namespace) -> int:
    from analysis_v2.cli_commands.factor.eval_by_index import evaluate_index
    from analysis_v2.cli_commands.factor.stock_cluster import run_clustering

    tag = f"K{args.k}"
    out_dir = Path(args.output_root) / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: 聚类
    print(f"[{tag}] Step 1: 聚类 (k={args.k})")
    t0 = time.time()
    clusters = run_clustering(
        n_clusters=args.k,
        start_date=args.start,
        end_date=args.end,
        window=20,
        pool_name=None,
        use_pca=True,
        pca_variance_ratio=0.9,
        output_dir=out_dir / "clustering",
    )
    print(f"[{tag}] 聚类完成 ({time.time() - t0:.1f}s): {len(clusters)} 簇")

    # 保存每簇股票列表
    cluster_files = {}
    for c in clusters:
        idx = c["id"]
        syms = sorted(c["stocks"])
        fp = out_dir / f"cluster_{idx}_symbols.json"
        fp.write_text(json.dumps(syms, ensure_ascii=False))
        cluster_files[idx] = str(fp)
        print(f"  Cluster {idx} ({c.get('name', '?')}): {len(syms)} 只")

    # Step 2: 对每簇评估
    print(f"\n[{tag}] Step 2: 评估每簇因子")
    summary = []
    for idx, fp in cluster_files.items():
        symbols = json.loads(Path(fp).read_text())
        if len(symbols) < 30:
            print(f"  Cluster {idx}: {len(symbols)} 股票太少，跳过")
            continue
        out_csv = out_dir / f"cluster_{idx}_eval.csv"
        df = evaluate_index(
            pool_name=f"{tag}_C{idx}",
            start_date=args.start,
            end_date=args.end,
            output_dir=out_dir,
            symbol_list=symbols,
        )
        if not df.empty:
            df.to_csv(out_csv, index=False)
            best = df.nlargest(5, "total_score")[["factor", "ic_ir", "total_score"]]
            summary.append(
                {"cluster": idx, "n_factors": len(df), "top5": best.to_dict("records")}
            )
            print(
                f"  Cluster {idx}: {len(df)} 因子, top score={df['total_score'].max():.1f}"
            )

    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str)
    )
    print(f"\n[{tag}] 完成 -> {out_dir}")
    return 0


def run_index_mode(args: argparse.Namespace) -> int:
    from analysis_v2.cli_commands.factor.eval_by_index import evaluate_index

    pools = args.pools.split(",") if args.pools else ["HS300", "ZZ500", "ZZ1000"]
    out_dir = Path(args.output_root) / "indices"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = []
    for pool in pools:
        print(f"\n[{pool}] 评估开始")
        t0 = time.time()
        out_csv = out_dir / f"{pool}_eval.csv"
        df = evaluate_index(
            pool_name=pool,
            start_date=args.start,
            end_date=args.end,
            output_dir=out_dir,
        )
        if not df.empty:
            df.to_csv(out_csv, index=False)
            best = df.nlargest(5, "total_score")[["factor", "ic_ir", "total_score"]]
            summary.append(
                {"pool": pool, "n_factors": len(df), "top5": best.to_dict("records")}
            )
            print(
                f"  [{pool}] {len(df)} 因子 ({time.time() - t0:.1f}s), "
                f"top score={df['total_score'].max():.1f}"
            )
        else:
            print(f"  [{pool}] 无结果")

    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str)
    )
    print(f"\n[indices] 完成 -> {out_dir}")
    return 0


def run_concept_mode(args: argparse.Namespace) -> int:
    from analysis_v2.cli_commands.factor.eval_by_index import evaluate_index

    out_dir = Path(args.output_root) / "concepts"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.concepts:
        concepts = [c.strip() for c in args.concepts.split(",")]
    else:
        # 默认从 cluster_patterns.json 抽取核心概念
        patterns_file = (
            PROJECT_ROOT
            / "analysis_v2"
            / "cli_commands"
            / "factor"
            / "cluster_patterns.json"
        )
        if patterns_file.exists():
            data = json.loads(patterns_file.read_text())
            concepts = list(data.get("patterns", {}).keys())
        else:
            concepts = [
                "光伏",
                "锂电池",
                "军工",
                "创新药",
                "高成长",
                "低估值",
                "高盈利",
            ]
        print(f"[concepts] 默认概念列表 ({len(concepts)}): {concepts[:5]}...")

    summary = []
    for concept in concepts:
        print(f"\n[{concept}] 评估开始")
        t0 = time.time()
        safe = concept.replace("/", "_")
        out_csv = out_dir / f"{safe}_eval.csv"
        df = evaluate_index(
            pool_name=concept,
            start_date=args.start,
            end_date=args.end,
            output_dir=out_dir,
        )
        if not df.empty:
            df.to_csv(out_csv, index=False)
            best = df.nlargest(5, "total_score")[["factor", "ic_ir", "total_score"]]
            summary.append(
                {
                    "concept": concept,
                    "n_factors": len(df),
                    "top5": best.to_dict("records"),
                }
            )
            print(
                f"  [{concept}] {len(df)} 因子 ({time.time() - t0:.1f}s), "
                f"top score={df['total_score'].max():.1f}"
            )
        else:
            print(f"  [{concept}] 无结果")

    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str)
    )
    print(f"\n[concepts] 完成 -> {out_dir}")
    return 0


def main() -> int:
    args = parse_args()
    if args.mode == "cluster":
        return run_cluster_mode(args)
    if args.mode == "index":
        return run_index_mode(args)
    if args.mode == "concept":
        return run_concept_mode(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
