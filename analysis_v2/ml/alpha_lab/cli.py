"""cli — alpha_lab 命令行子命令入口（在 cli_commands/alpha_lab.py 调用）。"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from analysis_v2.core.config import TEMP_ALPHA_LAB_CHAMPIONS_DIR, TEMP_ALPHA_LAB_DIR
from analysis_v2.ml.alpha_lab.config import AlphaLabConfig

logger = logging.getLogger(__name__)


def cmd_run(args: argparse.Namespace) -> int:
    from analysis_v2.ml.alpha_lab.pipeline import run
    from analysis_v2.ml.alpha_lab.reporting import generate_report

    cfg = AlphaLabConfig(
        years=tuple(int(y) for y in args.years.split(",")),
        train_years=tuple(int(y) for y in args.train_years.split(",")),
        oos_year=args.oos_year,
        population_size=args.population,
        n_generations=args.generations,
        max_depth=args.depth,
        top_k=args.top_k,
        corr_threshold=args.corr_threshold,
        n_workers=args.workers,
        pools=args.pools.split(",") if args.pools else ["HS300", "ZZ500", "ZZ1000", "ALL"],
        criteria_preset=args.criteria_preset,
    )
    result = run(cfg, output_dir=Path(args.output_dir) if args.output_dir else None)

    if args.report:
        report_path = (
            Path(args.output_dir) / "report.md"
            if args.output_dir
            else TEMP_ALPHA_LAB_DIR / f"run_{result.run_id}" / "report.md"
        )
        generate_report(result, report_path)
        print(f"Report: {report_path}")

    if args.json:
        out = (
            Path(args.output_dir) / "result.json"
            if args.output_dir
            else TEMP_ALPHA_LAB_DIR / f"run_{result.run_id}" / "result.json"
        )
        print(f"Result: {out}")
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False, default=str))

    print(
        f"\nalpha_lab run finished: {result.n_a_plus} A+ / {result.n_after_dedup} candidates "
        f"({result.elapsed_seconds:.1f}s)"
    )
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    """评估表达式文件中的每个表达式。"""
    from analysis_v2.ml.alpha_lab.data import load_factor_panel
    from analysis_v2.ml.alpha_lab.grading.a_plus_grader import grade_a_plus
    from analysis_v2.ml.alpha_lab.mining.complexity import count_expression_complexity

    exprs: list[str] = []
    with open(args.factor_file) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line and not any(c in line for c in "+-*/()"):
                exprs.append(line.split("=", 1)[1].strip())
            else:
                exprs.append(line)

    years = tuple(int(y) for y in args.years.split(","))
    fp, rp, _ = load_factor_panel(years=years, min_coverage=0.5, cache_to_parquet=True)

    from analysis_v2.ml.alpha_lab.config import APlusCriteria
    criteria = APlusCriteria.from_preset(args.criteria_preset)

    out_rows: list[dict[str, Any]] = []
    for i, expr in enumerate(exprs):
        score = grade_a_plus(
            name=f"expr_{i + 1:03d}",
            expression=expr,
            factor_panel=fp,
            returns_panel=rp,
            complexity=count_expression_complexity(expr),
            years=years,
            pools=args.pools.split(",") if args.pools else ["HS300", "ZZ500", "ZZ1000", "ALL"],
            panel_for_universe=fp,
            criteria=criteria,
        )
        out_rows.append(score.to_dict())
        print(
            f"[{i + 1}/{len(exprs)}] {expr[:50]:50s} score={score.total_score:.1f} grade={score.grade} a+={score.is_a_plus}"
        )

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(out_rows, indent=2, ensure_ascii=False, default=str))
        print(f"Saved: {out}")

    return 0


def cmd_list(args: argparse.Namespace) -> int:
    from analysis_v2.ml.alpha_lab.registry import ALChampionRegistry

    reg = ALChampionRegistry(storage_path=str(args.registry) if args.registry else str(TEMP_ALPHA_LAB_CHAMPIONS_DIR))
    if args.a_plus_only:
        champions = reg.list_a_plus()
    elif args.grade:
        champions = reg.list_by_grade(args.grade)
    else:
        champions = reg.list_all()

    if not champions:
        print("No champions found in registry.")
        return 0

    print(f"Found {len(champions)} champions:")
    print(f"{'Name':<40s} {'Grade':<6s} {'Score':<8s} {'Status':<10s} {'Expression'}")
    for c in champions[: args.top]:
        metrics = c.metrics
        print(
            f"{c.name[:38]:<40s} {metrics.get('is_grade', '?'):<6s} "
            f"{metrics.get('a_plus_score', 0):<8.1f} {c.status:<10s} {c.expression[:60]}"
        )

    if args.json:
        out = [c.to_dict() for c in champions[: args.top]]
        print(json.dumps(out, indent=2, ensure_ascii=False))

    return 0


def cmd_promote(args: argparse.Namespace) -> int:
    """把 A+ 因子从 ALChampionRegistry 复制到 ChampionRegistry。"""
    from analysis_v2.mining.champion_registry import ChampionRegistry
    from analysis_v2.ml.alpha_lab.registry import ALChampionRegistry

    al_reg = ALChampionRegistry(storage_path=str(args.source) if args.source else str(TEMP_ALPHA_LAB_CHAMPIONS_DIR))
    target = ChampionRegistry(storage_path=args.target or "data_cache/champions")
    a_plus = al_reg.list_a_plus() if args.a_plus_only else al_reg.list_all()
    n = 0
    for c in a_plus:
        target.register(
            name=c.name,
            expression=c.expression,
            metrics=c.metrics,
            generation=c.generation,
        )
        n += 1
    print(f"Promoted {n} factors to {target.storage_path}")
    return 0


def cmd_backtest(args: argparse.Namespace) -> int:
    """对 A+ 因子做完整回测。"""
    from analysis_v2.ml.alpha_lab.data import load_factor_panel
    from analysis_v2.ml.alpha_lab.evaluation.backtest_runner import run_backtest
    from analysis_v2.ml.alpha_lab.registry import ALChampionRegistry

    reg = ALChampionRegistry(storage_path=str(args.registry) if args.registry else str(TEMP_ALPHA_LAB_CHAMPIONS_DIR))
    a_plus = reg.list_top_a_plus(top_k=args.top_k) if args.a_plus_only else reg.list_all()[: args.top_k]

    years = tuple(int(y) for y in args.years.split(","))
    fp, rp, cp = load_factor_panel(years=years, min_coverage=0.5, cache_to_parquet=True)

    out_rows: list[dict[str, Any]] = []
    for c in a_plus:
        expr = c.expression
        try:
            f_w = fp[c.name.split("_")[-1] if c.name in fp.columns else fp.columns[0]].unstack(level=1)
        except Exception:
            f_w = fp.iloc[:, 0].unstack(level=1)
        c_w = cp["close"].unstack(level=1) if cp is not None else None
        if c_w is None:
            print(f"  {c.name}: no close panel, skip")
            continue
        try:
            bt = run_backtest(c.name, expr, f_w, c_w, n_quantiles=args.quantiles)
            out_rows.append(bt.to_dict())
            print(
                f"  {c.name}: ann={bt.annual_return:.3f} sharpe={bt.sharpe_ratio:.2f} mdd={bt.max_drawdown:.3f}"
            )
        except Exception as e:
            print(f"  {c.name}: backtest failed: {e}")

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(
            json.dumps(out_rows, indent=2, ensure_ascii=False, default=str)
        )
        print(f"Saved: {args.output}")

    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from analysis_v2.ml.alpha_lab.reporting import generate_report

    result_path = Path(args.source)
    if not result_path.exists():
        result_path = TEMP_ALPHA_LAB_DIR / args.source
    if not result_path.exists():
        print(f"Result file not found: {result_path}")
        return 1

    data = json.loads(result_path.read_text(encoding="utf-8"))
    out = Path(args.output) if args.output else result_path.parent / "report.md"
    generate_report(data, out)
    print(f"Report: {out}")
    return 0


def register_subparsers(subparsers: Any) -> None:
    """注册 alpha-lab 子命令到 argparse 子解析器。"""
    parser = subparsers.add_parser(
        "alpha-lab",
        help="非 ML A+ 因子挖掘与评估",
        description="alpha_lab — 从 factors_all 数据挖掘并评估 A+ 级非 ML 因子",
    )
    sub = parser.add_subparsers(dest="alpha_lab_cmd", required=True)

    # ── run ────────────────────────────────────────────────────────────
    run_p = sub.add_parser("run", help="完整管线 (load → mine → grade → backtest)")
    run_p.add_argument("--years", default="2024,2025,2026", help="加载年份 (CSV)")
    run_p.add_argument("--train-years", default="2024,2025", help="训练年份 (CSV)")
    run_p.add_argument("--oos-year", type=int, default=2026, help="OOS 验证年")
    run_p.add_argument("--population", type=int, default=80, help="GA 种群")
    run_p.add_argument("--generations", type=int, default=25, help="GA 代数")
    run_p.add_argument("--depth", type=int, default=6, help="最大深度")
    run_p.add_argument("--top-k", type=int, default=50, help="保留 top K 候选")
    run_p.add_argument("--corr-threshold", type=float, default=0.7, help="IC 相关性去重阈值")
    run_p.add_argument("--workers", type=int, default=4, help="并行 workers")
    run_p.add_argument("--pools", default="HS300,ZZ500,ZZ1000,ALL", help="股票池")
    run_p.add_argument("--criteria-preset", default="balanced", choices=["strict", "balanced", "relaxed"], help="评级标准预设")
    run_p.add_argument("--output-dir", default=None, help="输出目录")
    run_p.add_argument("--report", action="store_true", help="生成 markdown 报告")
    run_p.add_argument("--json", action="store_true", help="输出 result.json")
    run_p.set_defaults(handler=cmd_run)

    # ── eval ───────────────────────────────────────────────────────────
    eval_p = sub.add_parser("eval", help="评估表达式文件")
    eval_p.add_argument("--factor-file", required=True, help="表达式文件 (每行一个)")
    eval_p.add_argument("--years", default="2024,2025,2026")
    eval_p.add_argument("--pools", default="HS300,ZZ500,ZZ1000,ALL")
    eval_p.add_argument("--criteria-preset", default="balanced", choices=["strict", "balanced", "relaxed"], help="评级标准预设")
    eval_p.add_argument("--output", default=None, help="输出 JSON")
    eval_p.set_defaults(handler=cmd_eval)

    # ── list ───────────────────────────────────────────────────────────
    list_p = sub.add_parser("list", help="列出 A+ / 评级因子")
    list_p.add_argument("--top", type=int, default=20)
    list_p.add_argument("--a-plus-only", action="store_true")
    list_p.add_argument("--grade", default=None, help="按 grade 过滤 (A+/A/A-/...)")
    list_p.add_argument("--registry", default=None, help="registry 目录")
    list_p.add_argument("--json", action="store_true")
    list_p.set_defaults(handler=cmd_list)

    # ── promote ────────────────────────────────────────────────────────
    promote_p = sub.add_parser("promote", help="推送到 ChampionRegistry")
    promote_p.add_argument("--source", default=None, help="ALChampionRegistry 源目录")
    promote_p.add_argument("--target", default=None, help="ChampionRegistry 目标目录")
    promote_p.add_argument("--a-plus-only", action="store_true")
    promote_p.set_defaults(handler=cmd_promote)

    # ── backtest ───────────────────────────────────────────────────────
    bt_p = sub.add_parser("backtest", help="对 A+ 因子做完整回测")
    bt_p.add_argument("--top-k", type=int, default=10)
    bt_p.add_argument("--a-plus-only", action="store_true")
    bt_p.add_argument("--years", default="2024,2025,2026")
    bt_p.add_argument("--quantiles", type=int, default=5)
    bt_p.add_argument("--registry", default=None)
    bt_p.add_argument("--output", default=None)
    bt_p.set_defaults(handler=cmd_backtest)

    # ── report ─────────────────────────────────────────────────────────
    rpt_p = sub.add_parser("report", help="从 result.json 生成 markdown 报告")
    rpt_p.add_argument("--source", required=True, help="result.json 路径")
    rpt_p.add_argument("--output", default=None)
    rpt_p.set_defaults(handler=cmd_report)


def register(subparsers: Any) -> None:
    register_subparsers(subparsers)


__all__ = ["cmd_backtest", "cmd_eval", "cmd_list", "cmd_promote", "cmd_report", "cmd_run", "register", "register_subparsers"]
