"""UnifiedEvaluator CLI — evaluate, batch, scan"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from analysis_v2.evaluation.unified import UnifiedEvaluator
from analysis_v2.evaluation.unified_types import FactorCertificate, FactorSpec, GateResult, UnifiedConfig

logger = logging.getLogger(__name__)


def register(sub) -> None:
    """Register unified domain subcommands."""
    p = sub.add_parser("unified", help="因子统一评估：评估、批量、扫描、报告")
    sp = p.add_subparsers(dest="unified_cmd", required=True)

    e = sp.add_parser("evaluate", help="评估单个因子")
    e.add_argument("name", type=str, help="因子名称")
    e.add_argument("--expression", type=str, default=None, help="因子表达式")
    e.add_argument("--panel", type=str, default=None, help="预计算面板路径 (.parquet)")
    e.add_argument("--universe", type=str, default="csi500", help="股票池 (默认 csi500)")
    e.add_argument("--horizon", type=int, default=1, help="预测周期 (默认 1)")
    e.add_argument("--direction", type=int, default=1, help="方向 1/-1 (默认 1)")
    e.add_argument("--report-dir", type=str, default=None, help="报告输出目录")
    e.add_argument("--json", action="store_true", help="JSON 输出")
    e.add_argument("--html", action="store_true", help="生成 HTML 报告")
    e.set_defaults(handler=_cmd_evaluate)

    b = sp.add_parser("batch", help="批量评估多个因子")
    b.add_argument("specs", type=str, help="因子描述 JSON 文件路径")
    b.add_argument("--universe", type=str, default="csi500", help="股票池 (默认 csi500)")
    b.add_argument("--report-dir", type=str, default=None, help="报告输出目录")
    b.add_argument("--max-workers", type=int, default=8, help="最大并行数 (默认 8)")
    b.set_defaults(handler=_cmd_batch)

    s = sp.add_parser("scan", help="快速扫描因子表达式")
    s.add_argument("expression", type=str, help="因子表达式")
    s.add_argument("--universe", type=str, default="csi500", help="股票池 (默认 csi500)")
    s.add_argument("--name", type=str, default="SCAN_NAME", help="因子名称 (默认 SCAN_NAME)")
    s.set_defaults(handler=_cmd_scan)

    r = sp.add_parser("report", help="从已有证书 JSON 生成报告")
    r.add_argument("certificate", type=str, help="证书 JSON 文件路径")
    r.add_argument("--output", type=str, default=None, help="输出 HTML 文件路径")
    r.set_defaults(handler=_cmd_report)


def _print_sep(title: str = "", char: str = "=", width: int = 60) -> None:
    if title:
        print(f"\n{char * 4} {title} {char * (width - len(title) - 6)}")
    else:
        print(char * width)


def _print_certificate(cert: FactorCertificate) -> None:
    _print_sep(f"Factor: {cert.factor_name}")
    print(f"  Status: {cert.status}  |  Grade: {cert.grade:4s}  |  Score: {cert.score:.1f}")
    print()
    print(f"  {'Gate':20s} {'Passed':8s} {'Score':>8s}")
    print(f"  {'-' * 20} {'-' * 8} {'-' * 8}")
    for name, gr in sorted(cert.gates.items()):
        mark = "PASS" if gr.passed else "FAIL"
        print(f"  {name:20s} {mark:8s} {gr.score:8.3f}")
    print()
    if cert.warnings:
        print("  Warnings:")
        for w in cert.warnings:
            print(f"    - {w}")
    if cert.recommendations:
        print("  Recommendations:")
        for r in cert.recommendations:
            print(f"    - {r}")
    if cert.failure_reasons:
        print("  Failure reasons:")
        for r in cert.failure_reasons:
            print(f"    - {r}")
    _print_sep()


def _print_batch_summary(certs: list[FactorCertificate]) -> None:
    _print_sep("Batch Summary")
    print(f"  {'Factor':24s} {'Status':8s} {'Grade':6s} {'Score':>8s}  Gates")
    print(f"  {'-' * 24} {'-' * 8} {'-' * 6} {'-' * 8}  {'-' * 20}")
    for cert in sorted(certs, key=lambda c: c.score, reverse=True):
        gate_marks = "".join("P" if g.passed else "F" for g in cert.gates.values())
        print(f"  {cert.factor_name:24s} {cert.status:8s} {cert.grade:6s} {cert.score:8.1f}  {gate_marks}")
    n_pass = sum(1 for c in certs if c.status == "PASS")
    n_watch = sum(1 for c in certs if c.status == "WATCH")
    n_fail = sum(1 for c in certs if c.status == "FAIL")
    print(f"\n  Total: {len(certs)}  |  PASS: {n_pass}  |  WATCH: {n_watch}  |  FAIL: {n_fail}")
    _print_sep()


def _cmd_evaluate(args) -> int:
    spec = FactorSpec(
        name=args.name,
        expression=args.expression,
        universe=args.universe,
        horizon=args.horizon,
        direction=args.direction,
    )
    if args.panel:
        import pandas as pd
        spec.panel = pd.read_parquet(args.panel)

    config = UnifiedConfig(
        report_dir=args.report_dir,
        export_json=args.json or args.html,
        export_html=args.html,
    )
    evaluator = UnifiedEvaluator(config=config)
    cert = evaluator.evaluate(spec)

    _print_certificate(cert)

    if args.json:
        print(json.dumps(cert.to_dict(), indent=2, ensure_ascii=False))

    status_map = {"PASS": 0, "WATCH": 1, "FAIL": 2}
    return status_map.get(cert.status, 2)


def _cmd_batch(args) -> int:
    specs_path = Path(args.specs)
    if not specs_path.exists():
        logger.error("Specs file not found: %s", args.specs)
        return 1
    raw = json.loads(specs_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        raw = [raw]

    specs: list[FactorSpec] = []
    for item in raw:
        item.setdefault("universe", args.universe)
        specs.append(FactorSpec(**item))

    config = UnifiedConfig(report_dir=args.report_dir)
    evaluator = UnifiedEvaluator(config=config)
    certs = evaluator.evaluate_batch(specs)

    _print_batch_summary(certs)

    if args.report_dir:
        report_dir = Path(args.report_dir)
        report_dir.mkdir(parents=True, exist_ok=True)
        batch_report = report_dir / "batch_report.json"
        batch_report.write_text(
            json.dumps(
                {c.factor_name: c.to_dict() for c in certs},
                indent=2,
                ensure_ascii=False,
                default=str,
            ),
            encoding="utf-8",
        )
        print(f"Batch report saved to {batch_report}")

    n_fail = sum(1 for c in certs if c.status == "FAIL")
    return 1 if n_fail > 0 else 0


def _cmd_scan(args) -> int:
    evaluator = UnifiedEvaluator()
    result = evaluator.quick_scan(args.expression, universe=args.universe, name=args.name)
    print(f"{args.name:20s} | IC={result['ic_mean']:.4f} | IR={result['ic_ir']:.3f} | "
          f"Spread={result['spread_return']:.4f} | Grade={result['grade']:4s} | "
          f"Score={result['score']:.1f}")
    return 0


def _cmd_report(args) -> int:
    cert_path = Path(args.certificate)
    if not cert_path.exists():
        logger.error("Certificate file not found: %s", args.certificate)
        return 1
    data = json.loads(cert_path.read_text(encoding="utf-8"))

    spec_dict = data.get("spec", {"name": data.get("factor_name", "unknown")})
    spec = FactorSpec(**spec_dict)
    cert = FactorCertificate(factor_name=data["factor_name"], spec=spec)
    for k, v in data.items():
        if k in ("factor_name", "spec", "gates"):
            continue
        if hasattr(cert, k):
            setattr(cert, k, v)
    for gname, gdata in data.get("gates", {}).items():
        cert.gates[gname] = GateResult(
            gate_name=gname,
            passed=gdata.get("passed", False),
            score=gdata.get("score", 0.0),
            warnings=gdata.get("warnings", []),
        )

    output = args.output
    if not output:
        output = str(cert_path.with_suffix(".html"))
    evaluator = UnifiedEvaluator()
    evaluator._write_html_report(cert, Path(output))
    print(f"Report saved to {output}")
    return 0
