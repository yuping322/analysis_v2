"""alpha_lab CLI domain — 注册到 `analysis-v2 alpha-lab ...` 命令。

入口由 cli_commands/__init__.py 动态加载。
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from analysis_v2.core.config import (
    TEMP_ALPHA_LAB_CHAMPIONS_DIR,
    TEMP_ALPHA_LAB_DIR,
    TEMP_CHAMPIONS_DIR,
)
from analysis_v2.ml.platform.data import load_factor_panel
from analysis_v2.ml.platform.evaluators.a_plus_grader import grade_a_plus
from analysis_v2.ml.platform.evaluators.backtest_runner import run_backtest
from analysis_v2.ml.platform.evaluators.config import AlphaLabConfig, APlusCriteria
from analysis_v2.ml.platform.primitives.expression import safe_eval_factor
from analysis_v2.ml.platform.primitives.expression_utils import (
    count_expression_complexity,
)
from analysis_v2.ml.platform.registry.a_plus_registry import ALChampionRegistry
from analysis_v2.ml.platform.reporting import generate_alpha_lab_report

logger = logging.getLogger(__name__)

DEFAULT_POOLS = ["HS300", "ZZ500", "ZZ1000", "ALL"]


def _parse_factor_lines(text: str) -> list[str]:
    out: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" in line:
            lhs, _, rhs = line.partition("=")
            if lhs.strip().isidentifier():
                out.append(rhs.strip())
                continue
        out.append(line)
    return out


def cmd_run(args: argparse.Namespace) -> int:
    from analysis_v2.ml.platform.pipeline.alpha_lab import AlphaLabPipeline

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
        pools=args.pools.split(",")
        if args.pools
        else ["HS300", "ZZ500", "ZZ1000", "ALL"],
        criteria_preset=args.criteria_preset,
        top_k_base_factors=args.top_k_base_factors,
        subsample_top_n=args.subsample_top_n,
    )
    result = AlphaLabPipeline.run(
        cfg, output_dir=Path(args.output_dir) if args.output_dir else None
    )

    if args.report:
        report_path = (
            Path(args.output_dir) / "report.md"
            if args.output_dir
            else TEMP_ALPHA_LAB_DIR / f"run_{result.run_id}" / "report.md"
        )
        generate_alpha_lab_report(result, report_path)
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
        f"\\nalpha_lab run finished: {result.n_a_plus} A+ / {result.n_after_dedup} candidates "
        f"({result.elapsed_seconds:.1f}s)"
    )
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    exprs = _parse_factor_lines(Path(args.factor_file).read_text(encoding="utf-8"))
    if not exprs:
        print(f"No expressions found in {args.factor_file}")
        return 1

    years = tuple(int(y) for y in args.years.split(","))
    fp, rp, cp = load_factor_panel(years=years, min_coverage=0.5, cache_to_parquet=True)

    criteria = APlusCriteria.from_preset(args.criteria_preset)
    pools = args.pools.split(",") if args.pools else ["HS300", "ZZ500", "ZZ1000", "ALL"]

    out_rows: list[dict[str, Any]] = []
    for i, expr in enumerate(exprs):
        score = grade_a_plus(
            name=f"expr_{i + 1:03d}",
            expression=expr,
            factor_panel=fp,
            returns_panel=rp,
            complexity=count_expression_complexity(expr),
            years=years,
            pools=pools,
            panel_for_universe=fp,
            criteria=criteria,
            extra_panel=cp,
        )
        out_rows.append(score.to_dict())
        print(
            f"[{i + 1}/{len(exprs)}] {expr[:50]:50s} "
            f"score={score.total_score:.1f} grade={score.grade} a+={score.is_a_plus}"
        )

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(out_rows, indent=2, ensure_ascii=False, default=str))
        print(f"Saved: {out}")

    return 0


def cmd_mine(args: argparse.Namespace) -> int:
    """从表达式列表挖掘 A+ 因子（聚合 grade + backtest）。"""
    from analysis_v2.ml.platform.pipeline.alpha_lab import AlphaLabPipeline

    cfg = AlphaLabConfig(
        years=tuple(int(y) for y in args.years.split(',')),
        population_size=args.population,
        n_generations=args.generations,
        max_depth=args.depth,
        top_k=args.top_k,
        corr_threshold=getattr(args, 'corr_threshold', 0.7),
        pools=args.pools.split(',') if hasattr(args, 'pools') and args.pools else ['HS300', 'ZZ500', 'ZZ1000', 'ALL'],
        criteria_preset=getattr(args, 'criteria_preset', 'balanced'),
        top_k_base_factors=getattr(args, 'top_k_base_factors', 0),
        subsample_top_n=getattr(args, 'subsample_top_n', 0),
    )
    result = AlphaLabPipeline.run(
        cfg, output_dir=Path(args.output_dir) if hasattr(args, 'output_dir') and args.output_dir else None
    )
    print()
    print(f'alpha_lab mine finished: {result.n_a_plus} A+ / {result.n_after_dedup} candidates ({result.elapsed_seconds:.1f}s)')
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    reg = ALChampionRegistry(
        storage_path=str(args.registry)
        if args.registry
        else str(TEMP_ALPHA_LAB_CHAMPIONS_DIR)
    )
    if args.a_plus_only:
        champions = reg.list_a_plus()
    elif args.grade:
        champions = reg.list_by_grade(args.grade)
    else:
        champions = reg.list_all()

    if not champions:
        print("No champions found in registry.")
        if args.json:
            print(json.dumps([], indent=2, ensure_ascii=False))
        return 0

    print(f"Found {len(champions)} champions:")
    print(f"{'Name':<40s} {'Grade':<6s} {'Score':<8s} {'Status':<10s} {'Expression'}")
    rows: list[dict[str, Any]] = []
    for c in champions[: args.top]:
        metrics = c.metrics
        print(
            f"{c.name[:38]:<40s} {metrics.get('is_grade', '?'):<6s} "
            f"{metrics.get('a_plus_score', 0):<8.1f} {c.status:<10s} {c.expression[:60]}"
        )
        rows.append(c.to_dict())

    if args.json:
        print(json.dumps(rows, indent=2, ensure_ascii=False))

    return 0


def cmd_promote(args: argparse.Namespace) -> int:
    from analysis_v2.mining.champion_registry import ChampionRegistry

    al_reg = ALChampionRegistry(
        storage_path=str(args.source)
        if args.source
        else str(TEMP_ALPHA_LAB_CHAMPIONS_DIR)
    )
    target_dir = args.target or str(TEMP_CHAMPIONS_DIR)
    target = ChampionRegistry(storage_path=target_dir)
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
    reg = ALChampionRegistry(
        storage_path=str(args.registry)
        if args.registry
        else str(TEMP_ALPHA_LAB_CHAMPIONS_DIR)
    )
    a_plus = (
        reg.list_top_a_plus(top_k=args.top_k)
        if args.a_plus_only
        else reg.list_all()[: args.top_k]
    )

    years = tuple(int(y) for y in args.years.split(","))
    fp, rp, cp = load_factor_panel(years=years, min_coverage=0.5, cache_to_parquet=True)
    if cp is None:
        print("No close panel available, cannot backtest")
        return 1
    c_w = cp["close"].unstack(level=1)

    out_rows: list[dict[str, Any]] = []
    for c in a_plus:
        expr = c.expression
        f_w = safe_eval_factor(expr, fp, extra_panel=cp)
        if f_w is None:
            print(f"  {c.name}: cannot eval expression, skip")
            continue
        common_dates = f_w.index.intersection(c_w.index)
        common_syms = f_w.columns.intersection(c_w.columns)
        f_w = f_w.loc[common_dates, common_syms]
        c_w_aligned = c_w.loc[common_dates, common_syms]
        try:
            bt = run_backtest(
                c.name, expr, f_w, c_w_aligned, n_quantiles=args.quantiles
            )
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
    result_path = Path(args.source)
    if not result_path.exists() and not result_path.is_absolute():
        candidate = TEMP_ALPHA_LAB_DIR / args.source
        if candidate.exists():
            result_path = candidate
    if not result_path.exists():
        print(f"Result file not found: {result_path}")
        return 1

    data = json.loads(result_path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        data = {
            "run_id": Path(args.source).stem,
            "all_factor_scores": data,
            "a_plus_factors": [d for d in data if d.get("is_a_plus")],
            "top_factors": sorted(
                data, key=lambda s: s.get("total_score", 0.0), reverse=True
            )[:20],
            "backtest_results": [],
            "errors": [],
            "ga_summary": {},
            "config": {},
            "n_candidates_evaluated": len(data),
            "n_after_dedup": len(data),
            "n_a_plus": sum(1 for d in data if d.get("is_a_plus")),
            "n_registered": sum(1 for d in data if d.get("is_a_plus")),
            "elapsed_seconds": 0.0,
            "started_at": "",
            "finished_at": "",
            "output_dir": str(result_path.parent),
        }
    out = Path(args.output) if args.output else result_path.parent / "report.md"
    generate_alpha_lab_report(data, out)
    print(f"Report: {out}")
    return 0


def register_into(sub: argparse.ArgumentParser | argparse._SubParsersAction) -> None:
    if isinstance(sub, argparse.ArgumentParser):
        parser = sub
    else:
        parser = sub.add_parser(
            "alpha-lab",
            help="非 ML A+ 因子挖掘与评估",
            description="alpha_lab — 从 factors_all 数据挖掘并评估 A+ 级非 ML 因子",
        )
    sub = parser.add_subparsers(dest="alpha_lab_cmd", required=True)

    # run
    run_p = sub.add_parser("run", help="完整管线 (load → mine → grade → backtest)")
    run_p.add_argument("--years", default="2024,2025,2026", help="加载年份 (CSV)")
    run_p.add_argument("--train-years", default="2024,2025", help="训练年份 (CSV)")
    run_p.add_argument("--oos-year", type=int, default=2026, help="OOS 验证年")
    run_p.add_argument("--population", type=int, default=80, help="GA 种群")
    run_p.add_argument("--generations", type=int, default=25, help="GA 代数")
    run_p.add_argument("--depth", type=int, default=6, help="最大深度")
    run_p.add_argument("--top-k", type=int, default=50, help="保留 top K 候选")
    run_p.add_argument(
        "--corr-threshold", type=float, default=0.7, help="IC 相关性去重阈值"
    )
    run_p.add_argument(
        "--workers", type=int, default=4, help="并行 workers(预留, 当前未使用)"
    )
    run_p.add_argument("--pools", default="HS300,ZZ500,ZZ1000,ALL", help="股票池")
    run_p.add_argument(
        "--top-k-base-factors",
        type=int,
        default=0,
        help="GA 种子仅用 top N 基础因子 (0=全部)",
    )
    run_p.add_argument(
        "--subsample-top-n",
        type=int,
        default=0,
        help="opt-in subsample: 切到 top-N by market_cap (0=不切, 默认 0)",
    )
    run_p.add_argument(
        "--criteria-preset",
        default="balanced",
        choices=["strict", "balanced", "relaxed"],
        help="评级标准预设",
    )
    run_p.add_argument("--output-dir", default=None, help="输出目录")
    run_p.add_argument("--report", action="store_true", help="生成 markdown 报告")
    run_p.add_argument("--json", action="store_true", help="输出 result.json")
    run_p.set_defaults(handler=cmd_run)

    # eval
    eval_p = sub.add_parser("eval", help="评估表达式文件")
    eval_p.add_argument(
        "--factor-file", required=True, help="表达式文件 (每行一个, 可写 'name = expr')"
    )
    eval_p.add_argument("--years", default="2024,2025,2026")
    eval_p.add_argument("--pools", default="HS300,ZZ500,ZZ1000,ALL")
    eval_p.add_argument(
        "--criteria-preset",
        default="balanced",
        choices=["strict", "balanced", "relaxed"],
        help="评级标准预设",
    )
    eval_p.add_argument("--output", default=None, help="输出 JSON")
    eval_p.set_defaults(handler=cmd_eval)

    # list
    list_p = sub.add_parser("list", help="列出 A+ / 评级因子")
    list_p.add_argument("--top", type=int, default=20)
    list_p.add_argument("--a-plus-only", action="store_true")
    list_p.add_argument("--grade", default=None, help="按 grade 过滤 (A+/A/A-/...)")
    list_p.add_argument("--registry", default=None, help="registry 目录")
    list_p.add_argument("--json", action="store_true")
    list_p.set_defaults(handler=cmd_list)

    # promote
    promote_p = sub.add_parser("promote", help="推送到 ChampionRegistry")
    promote_p.add_argument("--source", default=None, help="ALChampionRegistry 源目录")
    promote_p.add_argument(
        "--target",
        default=None,
        help="ChampionRegistry 目标目录(默认 TEMP_CHAMPIONS_DIR)",
    )
    promote_p.add_argument("--a-plus-only", action="store_true")
    promote_p.set_defaults(handler=cmd_promote)

    # backtest
    bt_p = sub.add_parser("backtest", help="对 A+ 因子做完整回测(求值后)")
    bt_p.add_argument("--top-k", type=int, default=10)
    bt_p.add_argument("--a-plus-only", action="store_true")
    bt_p.add_argument("--years", default="2024,2025,2026")
    bt_p.add_argument("--quantiles", type=int, default=5)
    bt_p.add_argument("--registry", default=None)
    bt_p.add_argument("--output", default=None)
    bt_p.set_defaults(handler=cmd_backtest)

    # report
    rpt_p = sub.add_parser(
        "report", help="从 result.json / eval 输出生成 markdown 报告"
    )
    rpt_p.add_argument(
        "--source", required=True, help="result.json 路径(或 eval/backtest 输出)"
    )
    rpt_p.add_argument("--output", default=None)
    rpt_p.set_defaults(handler=cmd_report)


__all__ = ["register_into"]
