from __future__ import annotations

import argparse
import json
import logging
import pathlib
import tempfile

import numpy as np
import pandas as pd

from analysis_v2.evaluation.candidate import FactorCandidate
from analysis_v2.evaluation.eval_directory import EvalDirectory
from analysis_v2.evaluation.full_evaluator import FullEvaluationConfig, FullFactorEvaluator
from analysis_v2.evaluation.package_protocol import CertificatePackage, PackageIO

logger = logging.getLogger(__name__)


def _cmd_evaluate_batch(args: argparse.Namespace) -> int:
    eval_dir = EvalDirectory(args.eval_root) if args.eval_root else None
    package_dir = pathlib.Path(args.package_dir) if args.package_dir else None

    batch_id = args.batch_id
    if not batch_id:
        if eval_dir:
            batch_id = eval_dir.pick_next_incoming()
            if not batch_id:
                logger.error("No incoming batches found")
                return 1
            package_dir = eval_dir.processing_path(batch_id)
        elif package_dir:
            pkg = PackageIO.read_candidate_package(package_dir)
            batch_id = pkg.manifest.batch_id
        else:
            logger.error("Provide --package-dir, --eval-root, or --batch-id")
            return 1

    try:
        if not package_dir:
            package_dir = eval_dir.processing_path(batch_id) if eval_dir and eval_dir.has_batch(batch_id) else pathlib.Path(batch_id)
        candidate_pkg = PackageIO.read_candidate_package(package_dir)
    except Exception as e:
        logger.exception("Failed to read candidate package from %s", package_dir)
        return 1

    logger.info(
        "Loaded candidate package: batch_id=%s, n_candidates=%d",
        candidate_pkg.manifest.batch_id, len(candidate_pkg.candidates),
    )

    try:
        evaluator = FullFactorEvaluator(
            FullEvaluationConfig(
                top_k=args.top_k,
                rebalance=args.rebalance,
                commission=args.commission,
                slippage=args.slippage,
                stamp_tax=args.stamp_tax,
                min_oos_sharpe=args.min_oos_sharpe,
                min_coverage=args.min_coverage,
            )
        )

        candidates = [FactorCandidate.from_dict(c) for c in candidate_pkg.candidates]
        close_data = _load_close_data(args)
        factors_data = _load_factors_data(args, candidate_pkg, candidates)

        report = evaluator.evaluate_batch(candidates, factors_data, close_data)
        cp = CertificatePackage(
            batch_id=candidate_pkg.manifest.batch_id,
            certificates=[c.to_dict() for c in report.certificates],
            batch_report={
                "n_candidates": report.n_candidates,
                "n_pass": report.n_pass,
                "n_watch": report.n_watch,
                "n_fail": report.n_fail,
                "pass_rate": round(report.n_pass / max(report.n_candidates, 1), 4),
            },
            manifest=candidate_pkg.manifest,
            metadata={"config": {"top_k": args.top_k, "rebalance": args.rebalance}},
        )

        if eval_dir:
            dst = eval_dir.completed_path(candidate_pkg.manifest.batch_id)
            PackageIO.write_certificate_package(cp, dst)
            eval_dir.complete_batch(candidate_pkg.manifest.batch_id)
            logger.info("Certificate package written to %s", dst)
        else:
            dst = pathlib.Path(args.output_dir or tempfile.mkdtemp(prefix="cert_"))
            PackageIO.write_certificate_package(cp, dst)
            logger.info("Certificate package written to %s", dst)

        print(json.dumps({
            "batch_id": candidate_pkg.manifest.batch_id,
            "n_candidates": report.n_candidates,
            "n_pass": report.n_pass,
            "n_watch": report.n_watch,
            "n_fail": report.n_fail,
            "output_dir": str(dst),
        }, indent=2))
        return 0
    except Exception as e:
        logger.exception("Batch evaluation failed")
        if eval_dir:
            eval_dir.fail_batch(batch_id, str(e))
        print(json.dumps({"error": str(e)}))
        return 1


def _cmd_preview(args: argparse.Namespace) -> int:
    from analysis_v2.evaluation.eval_directory import EvalDirectory
    eval_dir = EvalDirectory(args.eval_root)
    batches = eval_dir.list_batches()
    if not batches:
        print("No batches found.")
        return 0
    print(f"{'Batch ID':<40} {'Status':<12} {'Source':<12} {'Created':<30}")
    print("-" * 94)
    for b in batches:
        print(f"{b.batch_id:<40} {b.status:<12} {b.source:<12} {b.created_at:<30}")
    return 0


def _load_close_data(args: argparse.Namespace) -> pd.DataFrame:
    if args.close_data_path:
        path = pathlib.Path(args.close_data_path)
        if path.suffix == ".parquet":
            return pd.read_parquet(path)
        return pd.read_csv(path, index_col=0, parse_dates=True)
    try:
        from analysis_v2.core.config import MARKET_DATA_DIR
        stock_dir = pathlib.Path(str(MARKET_DATA_DIR)) / "daily" / "stock_daily"
        if stock_dir.exists():
            files = sorted(stock_dir.glob("*.parquet"))[:100]
            if files:
                dfs = {}
                for f in files:
                    code = f.stem
                    df = pd.read_parquet(f)
                    if "close" in df.columns:
                        dfs[code] = df["close"]
                if dfs:
                    panel = pd.DataFrame(dfs)
                    panel.index = pd.to_datetime(panel.index)
                    return panel
    except ImportError:
        pass
    logger.warning("No close data found, generating synthetic data")
    rng = np.random.default_rng(42)
    idx = pd.bdate_range("2023-01-01", periods=504)
    cols = [f"s{i:03d}" for i in range(100)]
    data = 100 * (1 + rng.normal(scale=0.015, size=(len(idx), len(cols)))).cumprod(axis=0)
    return pd.DataFrame(data, index=idx, columns=cols)


def _load_factors_data(args: argparse.Namespace, pkg, candidates: list) -> dict:
    if pkg.factors_data:
        result: dict = {}
        for name, raw in pkg.factors_data.items():
            if isinstance(raw, dict) and "index" in raw and "columns" in raw and "values" in raw:
                idx = pd.to_datetime(raw["index"])
                cols = raw["columns"]
                data = np.array(raw["values"])
                result[name] = pd.DataFrame(data, index=idx, columns=cols)
            else:
                logger.warning("Skipping factor %s: unsupported format", name)
        return result
    rng = np.random.default_rng(42)
    close = _load_close_data(args)
    result: dict = {}
    for c in candidates:
        name = c.name if hasattr(c, "name") else c.get("name", c.get("factor_id", "factor"))
        if name not in result:
            result[name] = pd.DataFrame(
                rng.normal(size=(len(close), len(close.columns))),
                index=close.index, columns=close.columns,
            )
    return result


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("evaluation", help="因子评估认证：批量评估、证书管理")
    sub = p.add_subparsers(dest="action", required=True)

    eb = sub.add_parser("evaluate-batch", help="批量评估候选因子并生成证书")
    eb.add_argument("--batch-id", type=str, default="", help="批次ID（默认从candidate package读取）")
    eb.add_argument("--package-dir", type=str, default="", help="candidate package目录路径")
    eb.add_argument("--eval-root", type=str, default="", help="共享评估目录根路径")
    eb.add_argument("--output-dir", type=str, default="", help="证书输出目录（不指定则使用eval-root）")
    eb.add_argument("--close-data-path", type=str, default="", help="close价格数据路径（parquet/csv）")
    eb.add_argument("--top-k", type=int, default=30, help="topK持仓数")
    eb.add_argument("--rebalance", type=str, default="weekly", choices=["daily", "weekly", "monthly"])
    eb.add_argument("--commission", type=float, default=0.0003)
    eb.add_argument("--slippage", type=float, default=0.0005)
    eb.add_argument("--stamp-tax", type=float, default=0.001)
    eb.add_argument("--min-oos-sharpe", type=float, default=0.3)
    eb.add_argument("--min-coverage", type=float, default=0.3)
    eb.set_defaults(handler=_cmd_evaluate_batch)

    pl = sub.add_parser("list", help="查看评估目录中所有批次状态")
    pl.add_argument("--eval-root", type=str, default=".", help="共享评估目录根路径")
    pl.set_defaults(handler=_cmd_preview)
