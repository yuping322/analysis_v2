"""CLI: strategy - 多策略筛选器对比回测.

usage:
    analysis-v2 strategy list --group legacy|production|all
    analysis-v2 strategy run --name Strat09_HighGrowth_PEG --top-k 30
    analysis-v2 strategy compare --groups legacy,production --periods 2024全年,2026H1
    analysis-v2 strategy add --name Strat11 --weights yoy_np_q:0.5
"""

from __future__ import annotations

import json
import logging
import pathlib
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from analysis_v2.core import FactorCache
from analysis_v2.core.console import err, out
from analysis_v2.core.run_context import get_run_context, has_run_context

logger = logging.getLogger(__name__)

START, END = "2020-01-02", "2026-07-12"
OUT_BASE = Path("data_cache") / "temp" / "strategy"
_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
LEGACY_DIR = _PACKAGE_ROOT / "strategies" / "legacy"
NL = "\n"

LEGACY_WEIGHTS: dict = {
    "Strat01_ETF_Premium": {"pe_ratio": -0.5, "pb_ratio": -0.5},
    "Strat02_ETF_Momentum_EPO": {"yoy_eps": 0.5, "growth": 0.5},
    "Strat03_RSRS_Timing": {"gs_ret_std_20": -1.0},
    "Strat04_FScore_RSRS": {"f_score": 0.7, "dim_quality": 0.3},
    "Strat05_Consistency_Risk": {"market_cap": -1.0},
    "Strat06_MultiFactor_Quantile": {
        "f_score": 0.4,
        "pb_ratio": -0.3,
        "market_cap": -0.3,
    },
    "Strat07_PEG_Growth_RSRS": {"yoy_eps": 0.6, "pe_ratio": -0.4},
    "Strat08_PB_POE_MA": {"pb_ratio": -1.0},
    "Strat09_HighGrowth_PEG": {"yoy_np_q": 0.5, "yoy_or_q": 0.5},
    "Strat10_ThreeRound_Screen": {
        "f_score": 0.33,
        "pb_ratio": -0.33,
        "yoy_np_q": 0.34,
    },
    # Strat11-19 小盘价值族 + 风险/质量门控 — proxy 由原始策略主因子映射
    "Strat11_PBValue_DualStop": {
        "pb_ratio": -0.5,
        "pe_ratio": -0.3,
        "market_cap": -0.2,
    },
    "Strat12_BreadthGatedPosition": {
        "pb_ratio": -0.45,
        "pe_ratio": -0.35,
        "market_cap": -0.2,
    },
    "Strat13_DividendStability": {
        "pb_ratio": -0.4,
        "pe_ratio": -0.4,
        "market_cap": -0.2,
    },
    "Strat14_SmallCapV2": {
        "pb_ratio": -0.5,
        "pe_ratio": -0.25,
        "market_cap": -0.25,
    },
    "Strat15_LowPBBaseline": {
        "pb_ratio": -0.6,
        "pe_ratio": -0.3,
        "market_cap": -0.1,
    },
    "Strat16_FreezeStop": {
        "pb_ratio": -0.4,
        "pe_ratio": -0.3,
        "market_cap": -0.15,
        "gs_ret_std_20": -0.15,
    },
    "Strat17_NormalOnly": {
        "pb_ratio": -0.45,
        "pe_ratio": -0.3,
        "market_cap": -0.25,
    },
    "Strat18_ReducePosition": {
        "pb_ratio": -0.4,
        "pe_ratio": -0.3,
        "market_cap": -0.2,
        "gs_ret_std_20": -0.1,
    },
    "Strat19_QualityDefense": {
        "f_score": 0.5,
        "roe": 0.3,
        "market_cap": -0.2,
    },
}

# Production 特殊策略 (regime/filter) 的因子代理 override
# C1/C2/C4/E1 用 placeholder (__volume_filter__/__regime_filter__/etf_r2_momentum_20d)
# 没有真实因子, 在标准因子权重对比里用最接近的代理跑出可比数字
PRODUCTION_WEIGHT_OVERRIDES: dict = {
    "C1_VolumeFilter": {
        "prod_amt_std": 0.5,
        "corr_c10_amt20": 0.5,
    },
    "C2_EnhancedRegime": {
        "prod_amt_std": 0.4,
        "corr_c10_amt20": 0.4,
        "prod_fund_flow_corr": 0.2,
    },
    "C4_RegimeFactor": {
        "pb_ratio": -0.5,
        "roe": 0.3,
        "market_cap": -0.2,
    },
    "E1_ETFBetaAlpha": {
        "prod_pv_anomaly_std": 0.5,
        "prod_indneut_price_momentum": 0.5,
    },
}

SCREENER_DEFS = {
    "f_score": {
        "factors": ["f_score"],
        "rebalance": "monthly",
        "top_k": 500,
        "desc": "F-Score top 20%",
    },
    "peg_growth": {
        "factors": ["yoy_eps", "growth"],
        "valuation": ["market_cap"],
        "rebalance": "weekly",
        "top_k": 4,
        "desc": "PEG成长",
    },
    "multi_factor_quantile": {
        "factors": ["roa1"],
        "valuation": ["pb_ratio", "market_cap"],
        "rebalance": "weekly",
        "top_k": 15,
        "desc": "多因子分位",
    },
    "high_growth_peg": {
        "factors": ["yoy_np_q", "yoy_or_q"],
        "valuation": ["pe_ratio", "market_cap"],
        "rebalance": "weekly",
        "top_k": 15,
        "desc": "高增长 PEG",
    },
    "three_round": {
        "factors": ["growth"],
        "valuation": ["pe_ratio", "pb_ratio"],
        "rebalance": "weekly",
        "top_k": 50,
        "desc": "三轮筛选",
    },
}


def register(subparsers):
    p = subparsers.add_parser("strategy", help="策略筛选器: 对比回测")
    sub = p.add_subparsers(dest="action", required=True)

    list_p = sub.add_parser("list", help="列出所有可用策略")
    list_p.add_argument(
        "--group",
        default="screener",
        choices=[
            "screener",
            "legacy",
            "production",
            "all",
            # 扩展：让迁移自 JQ / QuantGPT 的策略也能被直接列出
            "combined",
            "baseline",
            "new_factor",
            "single_factor",
            "migrated_jq",
            "quantgpt_migrated",
            "migrated",  # 别名：migrated_jq + quantgpt_migrated
        ],
    )
    list_p.add_argument("--format", default="table", choices=["table", "json"])
    list_p.set_defaults(handler=_cmd_list)

    run_p = sub.add_parser("run", help="运行单个策略")
    run_p.add_argument("--name", required=True)
    run_p.add_argument("--start", default=START)
    run_p.add_argument("--end", default=END)
    run_p.add_argument("--top-k", type=int, default=30)
    run_p.add_argument("--cost-bp", type=float, default=15.0)
    run_p.add_argument(
        "--rebalance",
        default="monthly",
        choices=["daily", "weekly", "monthly", "5d", "10d", "20d"],
    )
    run_p.set_defaults(handler=_cmd_run)

    eval_p = sub.add_parser(
        "eval", help="一组参数 → 一行结果；参数扫描即多行（ADR-0014）"
    )
    eval_p.add_argument("--alpha", required=True, help="ALL_STRATEGIES 里的策略名")
    eval_p.add_argument("--start", required=True)
    eval_p.add_argument("--end", required=True)
    eval_p.add_argument("--top-k", type=int, default=None, help="覆盖 selection.top_k")
    eval_p.add_argument(
        "--params",
        default=None,
        help=(
            "参数网格，形如 "
            "'selection.top_k=10,20,30;alpha.combine.weight_compose.window=30,60'"
        ),
    )
    eval_p.add_argument("--output", default=None, help="结果落盘文件名（不含后缀）")
    eval_p.set_defaults(handler=_cmd_eval)

    comp_p = sub.add_parser("compare", help="多策略多周期对比")
    comp_p.add_argument("--groups", default="legacy,production")
    comp_p.add_argument("--periods", default="2024全年,2025H1,2025H2,2026H1")
    comp_p.add_argument("--start", default=START)
    comp_p.add_argument("--end", default=END)
    comp_p.add_argument("--top-k", type=int, default=30)
    comp_p.add_argument("--cost-bp", type=float, default=15.0)
    comp_p.add_argument("--rebalance", default="monthly")
    comp_p.add_argument("--min-coverage", type=float, default=0.3)
    comp_p.add_argument("--names", default=None)
    comp_p.add_argument("--all", action="store_true")
    comp_p.set_defaults(handler=_cmd_compare)

    add_p = sub.add_parser("add", help="注册新策略 (生成模板)")
    add_p.add_argument("--name", required=True)
    add_p.add_argument("--weights", required=True)
    add_p.add_argument("--description", default="")
    add_p.add_argument(
        "--group", default="legacy", choices=["legacy", "production", "composite"]
    )
    add_p.set_defaults(handler=_cmd_add)
    # ── certify ────────────────────
    certify_p = sub.add_parser("certify", help="单策略生成 OOS 部署证书")
    certify_p.add_argument("name", help="strategy name")
    certify_p.add_argument(
        "--cert-dir",
        default=None,
        help="证书目录 (默认 data_cache/strategy_certificates)",
    )
    certify_p.add_argument("--start", default=START)
    certify_p.add_argument("--end", default=END)
    certify_p.add_argument("--json", action="store_true", help="输出 JSON")
    certify_p.set_defaults(handler=_cmd_certify)

    # ── decay-check ────────────────
    decay_p = sub.add_parser(
        "decay-check", help="衰减下线检查：跑滚动 OOS 并对比证书基线"
    )
    decay_p.add_argument("--name", default="all", help='strategy name or "all"')
    decay_p.add_argument("--cert-dir", default=None)
    decay_p.add_argument("--state-dir", default=None)
    decay_p.add_argument("--start", default=START)
    decay_p.add_argument("--end", default=END)
    decay_p.add_argument("--json", action="store_true")
    decay_p.set_defaults(handler=_cmd_decay_check)

    # ── parity ─────────────────────
    parity_p = sub.add_parser(
        "parity", help="qsearch parity 对照：execute_weights vs qsearch 自报数字"
    )
    parity_p.add_argument(
        "--config",
        required=True,
        type=pathlib.Path,
        help="YAML path describing the strategy",
    )
    parity_p.add_argument("--json", action="store_true")
    parity_p.set_defaults(handler=_cmd_parity)


def _collect_strategies(groups, names=None):
    """Collect strategy definitions for compare_all.

    Passes StrategyMeta objects through unflattened so declarative
    strategies (directional_weights) survive — compare_all interprets
    them via the compiler seam. Manual proxy dicts (LEGACY_WEIGHTS /
    PRODUCTION_WEIGHT_OVERRIDES) stay as plain weight dicts.
    """
    from analysis_v2.strategies.registry import (
        ALL_STRATEGIES,
        get_strategies_by_group,
    )

    if names:
        result = {}
        for n in names:
            if n in LEGACY_WEIGHTS:
                result[n] = dict(LEGACY_WEIGHTS[n])
            elif n in ALL_STRATEGIES:
                result[n] = ALL_STRATEGIES[n]
            else:
                err("Unknown strategy: " + n)
        return result
    result = {}
    for g in groups:
        if g == "legacy":
            for name, w in LEGACY_WEIGHTS.items():
                result[name] = dict(w)
            for name, meta in get_strategies_by_group("legacy").items():
                if name not in result:
                    result[name] = meta
        elif g == "screener":
            for name, meta in SCREENER_DEFS.items():
                result[name] = dict.fromkeys(meta["factors"], 1.0)
        else:
            for name, meta in get_strategies_by_group(g).items():
                if name in PRODUCTION_WEIGHT_OVERRIDES:
                    result[name] = dict(PRODUCTION_WEIGHT_OVERRIDES[name])
                else:
                    result[name] = meta
    return result


def _get_strategy_groups():
    from analysis_v2.strategies.registry import get_strategies_by_group

    groups = {"screener": list(SCREENER_DEFS.keys())}
    for g in [
        "legacy",
        "production",
        "combined",
        "baseline",
        "new_factor",
        "single_factor",
    ]:
        names = list(get_strategies_by_group(g).keys())
        if names:
            groups[g] = names
    return groups


def _cmd_list(args):
    fmt = args.format
    group = args.group
    # "migrated" 是兼容别名，合并 migrated_jq + quantgpt_migrated 两组
    if group == "migrated":
        from analysis_v2.strategies.registry import get_strategies_by_group

        merged: dict[str, list[str]] = {}
        for _g in ("migrated_jq", "quantgpt_migrated"):
            names = list(get_strategies_by_group(_g).keys())
            if names:
                merged[_g] = names
        groups_data = merged
    elif group == "all":
        groups_data = _get_strategy_groups()
    elif group == "screener":
        groups_data = {"screener": list(SCREENER_DEFS.keys())}
    else:
        from analysis_v2.strategies.registry import get_strategies_by_group

        groups_data = {group: list(get_strategies_by_group(group).keys())}
    if fmt == "json":
        print(json.dumps(groups_data, indent=2, ensure_ascii=False))
        return 0
    total = sum(len(v) for v in groups_data.values())
    out("\n  " + "Strategy".ljust(40) + "  Group     Description")
    out("-" * 100)
    for gname, names in sorted(groups_data.items()):
        out("[" + gname + "] (" + str(len(names)) + ")")
        from analysis_v2.strategies.registry import get_strategy_display

        for n in names:
            if n in SCREENER_DEFS:
                desc = SCREENER_DEFS[n]["desc"]
                out("  " + n.ljust(40) + "  " + gname.ljust(9) + " " + desc)
            elif n in LEGACY_WEIGHTS:
                out(
                    "  "
                    + n.ljust(40)
                    + "  "
                    + gname.ljust(9)
                    + " (factor-proxy: "
                    + str(list(LEGACY_WEIGHTS[n].keys()))
                    + ")"
                )
            else:
                disp = get_strategy_display(n)
                short = (disp[:50] + "...") if len(disp) > 50 else disp
                out("  " + n.ljust(40) + "  " + gname.ljust(9) + " " + short)
    out(
        "\nTotal: " + str(total) + " strategies in " + str(len(groups_data)) + " groups"
    )
    return 0


def _run_registry_strategy(
    name, weights, close, factor_panels, start, end, top_k, cost_bp, rebalance
):
    from analysis_v2.strategies.comparison import compare_all

    periods = [(p, ps, pe) for p, ps, pe in _get_periods(start, end)]
    results = compare_all(
        close=close,
        factor_panels=factor_panels,
        strategies={name: weights},
        rebalances=[rebalance],
        top_k=top_k,
        cost_bp=cost_bp,
        include_ic=False,
        min_coverage=0.3,
    )
    return results.get(name, {})


def _get_periods(start, end):
    from analysis_v2.strategies.registry import BT_PERIODS

    return [p for p in BT_PERIODS if p[1] >= start and p[2] <= end]


def _cmd_run(args):
    name = args.name
    if name in SCREENER_DEFS:
        close, pool = _load_all_data(args.start, args.end)
        meta = SCREENER_DEFS[name]
        fp = SCREENER_FNS[name](pool, meta["top_k"])
        r = _bt(close, fp, tk=meta["top_k"], rb=meta["rebalance"])
        out(
            "["
            + name
            + "] ann="
            + format(r["ann"], "+.2%")
            + " sharpe="
            + format(r["sharpe"], ".2f")
            + " dd="
            + format(r["dd"], ".2%")
            + " tot="
            + format(r["tot"], "+.2%")
        )
        return 0
    from analysis_v2.strategies.registry import ALL_STRATEGIES

    if name in LEGACY_WEIGHTS:
        weights = dict(LEGACY_WEIGHTS[name])
    elif name in ALL_STRATEGIES:
        # Pass the StrategyMeta unflattened: declarative strategies carry
        # directional_weights, which a .weights flatten would drop.
        weights = ALL_STRATEGIES[name]
    else:
        err("Unknown strategy: " + name)
        return 1
    out("Loading factors " + args.start + " -> " + args.end + "...")
    close, panels = _load_factors(args.start, args.end)
    out(
        "Running "
        + name
        + " (top_k="
        + str(args.top_k)
        + ", cost_bp="
        + str(args.cost_bp)
        + ", rebalance="
        + args.rebalance
        + ")"
    )
    results = _run_registry_strategy(
        name,
        weights,
        close,
        panels,
        args.start,
        args.end,
        args.top_k,
        args.cost_bp,
        args.rebalance,
    )
    if not results:
        err("No results for " + name)
        return 1
    print()
    out("=== " + name + " ===")
    out(f"{'Period':12s} {'TotRet':>8s} {'AnnRet':>8s} {'Sharpe':>7s} {'MaxDD':>8s}")
    for period, rebals in results.items():
        for _rb, r in rebals.items():
            out(
                f"{period:12s} {r['total_return']:+7.1%} {r['annual_return']:+7.1%} {r['sharpe_ratio']:+.2f} {r['max_drawdown']:+7.1%}"
            )
    if has_run_context():
        ctx = get_run_context()
        od = ctx.output_dir(OUT_BASE / "run")
        od.mkdir(parents=True, exist_ok=True)
        with open(od / "result.json", "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False, default=str)
        out("\nSaved: " + str(od / "result.json"))
    return 0


def _load_factors(start, end):
    from analysis_v2.strategies.legacy.loader import load_all_factors

    return load_all_factors(start, end)


def _parse_grid(raw: str | None) -> dict[str, tuple]:
    """``"selection.top_k=10,20,30;selection.rebalance_days=1,5"`` → 参数网格。

    值按 int → float → str 依次尝试解析。空串返回空网格（只跑基准配置）。
    """
    if not raw:
        return {}
    grid: dict[str, tuple] = {}
    for raw_chunk in raw.split(";"):
        chunk = raw_chunk.strip()
        if not chunk:
            continue
        if "=" not in chunk:
            msg = f"参数网格要写成 '路径=值1,值2'，收到 {chunk!r}"
            raise ValueError(msg)
        path, _, values = chunk.partition("=")
        parsed: list[object] = []
        for raw_value in values.split(","):
            value = raw_value.strip()
            for cast in (int, float):
                try:
                    parsed.append(cast(value))
                    break
                except ValueError:
                    continue
            else:
                parsed.append(value)
        grid[path.strip()] = tuple(parsed)
    return grid


def _cmd_eval(args):
    """一组参数 → 一行结果（ADR-0014 §S3）。"""
    from analysis_v2.api import sweep
    from analysis_v2.core.config import TEMP_EVALUATION_DIR
    from analysis_v2.strategies import ALL_STRATEGIES, StrategyContext, from_meta

    name = args.alpha
    if name not in ALL_STRATEGIES:
        err("Unknown strategy: " + name)
        return 1

    try:
        grid = _parse_grid(args.params)
    except ValueError as e:
        err(str(e))
        return 2

    out("Loading factors " + args.start + " -> " + args.end + "...")
    close, panels = _load_factors(args.start, args.end)
    spec = from_meta(ALL_STRATEGIES[name])
    if args.top_k:
        spec = spec.with_params(**{"selection.top_k": int(args.top_k)})

    ctx = StrategyContext(factor_panels=panels, close_panel=close)
    table = sweep(spec, grid, ctx)

    out(table.to_string(index=False))
    if args.output:
        TEMP_EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
        stem = TEMP_EVALUATION_DIR / args.output
        # 用 CSV 不用 parquet：扫描结果是实验性输出，没有登记表 schema，
        # 直接 to_parquet 会绕开 StoreManager 的 schema 校验 + quality_gate
        # （tests/test_architecture.py::test_no_new_write_parquet_bypass）。
        # 一行一个参数组合，量小且需要人读，CSV 更合适。
        table.to_csv(stem.with_suffix(".csv"), index=False)
        # spec 快照落盘：任何一行结果都能追回是哪组参数跑出来的
        stem.with_suffix(".spec.json").write_text(
            json.dumps(
                {
                    "strategy": name,
                    "base_spec": repr(spec),
                    "grid": {k: list(v) for k, v in grid.items()},
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        out("Saved: " + str(stem.with_suffix(".csv")))
    return 0


def _cmd_compare(args):
    from analysis_v2.strategies.comparison import compare_all, print_summary

    if args.all:
        groups = ["screener"]
    else:
        groups = [g.strip() for g in args.groups.split(",")]
    periods = [p.strip() for p in args.periods.split(",")]
    bt_periods = [
        (p, ps, pe) for p, ps, pe in _get_periods(args.start, args.end) if p in periods
    ]
    if not bt_periods:
        err("No valid periods in " + str(periods))
        return 1
    names = [n.strip() for n in args.names.split(",")] if args.names else None
    strategies = _collect_strategies(groups, names)
    if not strategies:
        err("No strategies found for groups=" + str(groups))
        return 1
    out("Loading factors " + args.start + " -> " + args.end + "...")
    close, panels = _load_factors(args.start, args.end)
    out(
        "Comparing "
        + str(len(strategies))
        + " strategies x "
        + str(len(bt_periods))
        + " periods"
    )
    results = compare_all(
        close=close,
        factor_panels=panels,
        strategies=strategies,
        rebalances=[args.rebalance],
        periods=bt_periods,
        top_k=args.top_k,
        cost_bp=args.cost_bp,
        include_ic=True,
        min_coverage=args.min_coverage,
    )
    print_summary(results)
    if has_run_context():
        ctx = get_run_context()
        od = ctx.output_dir(OUT_BASE / "compare")
        od.mkdir(parents=True, exist_ok=True)

        def _ser(o):
            if isinstance(o, (np.integer,)):
                return int(o)
            if isinstance(o, (np.floating,)):
                return float(o)
            if isinstance(o, np.ndarray):
                return o.tolist()
            if isinstance(o, pd.Timestamp):
                return str(o)
            return o

        with open(od / "result.json", "w") as f:
            json.dump(results, f, indent=2, default=_ser, ensure_ascii=False)
        try:
            from analysis_v2.strategies.comparison import results_to_dataframe

            df = results_to_dataframe(results)
            df.to_csv(od / "summary.csv")
        except Exception:
            pass
        try:
            _write_report(results, od, args)
        except Exception as e:
            logger.warning("Failed to write report.md: %s", e)
        manifest = {
            "command": "strategy compare",
            "groups": groups,
            "periods": periods,
            "start": args.start,
            "end": args.end,
            "top_k": args.top_k,
            "cost_bp": args.cost_bp,
            "rebalance": args.rebalance,
            "min_coverage": args.min_coverage,
            "n_strategies": len(strategies),
            "completed_at": datetime.now().isoformat(),
        }
        with open(od / "manifest.json", "w") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)
        out("\nSaved: " + str(od))
    return 0


def _write_report(results, out_dir, args):
    lines = ["# Strategy Comparison Report", ""]
    lines.append("- groups: " + str(args.groups))
    lines.append("- periods: " + str(args.periods))
    lines.append(
        "- top_k="
        + str(args.top_k)
        + ", cost_bp="
        + str(args.cost_bp)
        + ", rebalance="
        + str(args.rebalance)
    )
    lines.append("")
    skipped = results.pop("_skipped", {}) if "_skipped" in results else {}
    results.pop("_ic_meta", None)
    for period in args.periods.split(","):
        rows = []
        for sname, periods in results.items():
            if period in periods:
                rebal = periods[period].get(args.rebalance, {})
                if isinstance(rebal, dict):
                    rows.append(
                        (
                            sname,
                            rebal.get("total_return", 0),
                            rebal.get("sharpe_ratio", 0),
                            rebal.get("max_drawdown", 0),
                        )
                    )
        rows.sort(key=lambda x: x[1], reverse=True)
        if not rows:
            continue
        lines.append("## " + period)
        lines.append("")
        lines.append("| # | Strategy | TR | Sharpe | MaxDD |")
        lines.append("|---:|---|---:|---:|---:|")
        for i, (name, tr, sharpe, dd) in enumerate(rows[:20]):
            tag = " *legacy*" if name.startswith("Strat") else ""
            lines.append(
                "| "
                + str(i + 1)
                + " | "
                + name
                + tag
                + " | "
                + format(tr, "+.1%")
                + " | "
                + format(sharpe, "+.2f")
                + " | "
                + format(dd, "+.1%")
                + " |"
            )
        lines.append("")
    if skipped:
        lines.append("## Skipped")
        for name, info in sorted(skipped.items()):
            lines.append("- " + name + ": " + format(info["coverage"], ".0%"))
        lines.append("")
    from analysis_v2.core.md2html import write_md_and_html

    write_md_and_html(out_dir / "report.md", "\n".join(lines))


def _cmd_add(args):
    name = args.name
    if not name.replace("_", "").isalnum():
        err("Invalid name: " + name)
        return 1
    weights = {}
    for pair in args.weights.split(","):
        if ":" not in pair:
            err("Invalid: " + pair)
            return 1
        k, v = pair.split(":", 1)
        weights[k.strip()] = float(v.strip())
    existing = sorted(LEGACY_DIR.glob("strat_*.py"))
    next_n = 1
    for p in existing:
        try:
            n = int(p.stem.split("_")[1])
            next_n = max(next_n, n + 1)
        except (IndexError, ValueError):
            pass
    fname = "strat_" + str(next_n).zfill(2) + "_" + name.lower() + ".py"
    fp_out = LEGACY_DIR / fname
    body = []
    body.append('"""' + name + " - " + (args.description or "TODO") + ".")
    body.append("")
    body.append("Auto-generated by analysis-v2 strategy add.")
    body.append("Weights: " + str(weights))
    body.append('"""' + NL)
    body.append("from analysis_v2.strategies.base import BaseStrategy")
    body.append("from analysis_v2.strategies.config import StrategyMeta")
    body.append("")
    body.append("WEIGHTS = " + repr(weights))
    body.append("DESCRIPTION = " + repr(args.description or "TODO"))
    body.append("")
    body.append("class " + name + "(BaseStrategy):")
    body.append('    """' + (args.description or name) + '."""')
    body.append("    META = StrategyMeta(")
    body.append("        name=" + repr(name) + ",")
    body.append("        display=" + repr(args.description or name) + ",")
    body.append("        group=" + repr(args.group) + ",")
    body.append("        weights=WEIGHTS,")
    body.append("        description=DESCRIPTION,")
    body.append("    )")
    fp_out.write_text(NL.join(body), encoding="utf-8")
    out("Created: " + str(fp_out))
    LEGACY_WEIGHTS[name] = weights
    out("Registered (live for this session).")
    out("Next: edit " + str(fp_out))
    return 0


def _load_cons_factor(name):
    rows = []
    base = Path("data_cache/factors/consolidated_v3")
    if not base.exists():
        return pd.DataFrame()
    for ydir in sorted(base.iterdir()):
        if not ydir.is_dir():
            continue
        try:
            y = int(ydir.name)
        except ValueError:
            continue
        if y < int(START[:4]) - 1:
            continue
        for fp in sorted(ydir.glob("*.parquet")):
            try:
                t = (
                    pq.ParquetFile(fp)
                    .read(columns=["symbol", "date", name])
                    .to_pandas()
                )
                t["date"] = pd.to_datetime(t["date"])
                rows.append(t)
            except:
                continue
    if not rows:
        return pd.DataFrame()
    df = pd.concat(rows, ignore_index=True).pivot_table(
        index="date", columns="symbol", values=name
    )
    df.columns = [c.upper() for c in df.columns]
    return df


def _load_val_panel(key):
    rows = []
    val_dir = Path("data_cache/market_data/daily/stock_valuation")
    if not val_dir.exists():
        return pd.DataFrame()
    for p in sorted(val_dir.glob("date=*/*.parquet")):
        d = p.parent.name.split("=")[1][:10]
        if d < START[:10] or d > END[:10]:
            continue
        try:
            t = pq.ParquetFile(p).read(columns=["symbol", key]).to_pandas()
        except Exception:
            # BUG-29 fix (2026-07-31): pq.read_table(fp) auto-discovers hive
            # partition col ("date=2026-07-23" → dictionary<string>), conflicts
            # with the in-file date32[day] column. Disable partitioning discovery.
            t = pq.read_table(p, columns=["symbol", key], partitioning=None).to_pandas()
        t["_date"] = pd.Timestamp(d)
        rows.append(t)
    if not rows:
        return pd.DataFrame()
    df = pd.concat(rows, ignore_index=True).pivot_table(
        index="_date", columns="symbol", values=key
    )
    df.columns = [c.upper() for c in df.columns]
    return df


def _screen_fscore(pool, top_k):
    return pool["f_score"].rank(axis=1, pct=True)


def _screen_mfq(pool, top_k):
    roa1, pb, mc = pool["roa1"], pool["pb_ratio"], pool["market_cap"]
    common = roa1.columns.intersection(pb.columns).intersection(mc.columns)
    roa1, pb, mc = (d[common] for d in (roa1, pb, mc))
    out_df = pd.DataFrame(0.0, index=roa1.index, columns=common)
    for dt in roa1.index:
        r = roa1.loc[dt].dropna()
        p = pb.loc[dt].dropna()
        c = mc.loc[dt].dropna()
        both = r.index.intersection(p.index).intersection(c.index)
        if len(both) < 50:
            continue
        r1 = both[r[both] >= r[both].median()]
        if len(r1) < 5:
            continue
        r2 = r1[p[r1] < p[r1].median()]
        if len(r2) < 5:
            continue
        n = max(top_k, int(len(r2) * 0.1)) + 5
        top_c = c[r2].nsmallest(min(n, len(r2))).index
        out_df.loc[dt, list(top_c)] = 1.0
    return out_df


def _screen_peg(pool, top_k):
    g, ye, mc = pool["growth"], pool["yoy_eps"], pool["market_cap"]
    common = g.columns.intersection(ye.columns).intersection(mc.columns)
    g, ye, mc = (d[common] for d in (g, ye, mc))
    out_df = pd.DataFrame(0.0, index=g.index, columns=common)
    for dt in g.index:
        g0 = g.loc[dt].dropna()
        y0 = ye.loc[dt].dropna()
        m0 = mc.loc[dt].dropna()
        both = g0.index.intersection(y0.index).intersection(m0.index)
        if len(both) < 100:
            continue
        gt = both[g0[both] >= g0[both].quantile(0.7)]
        if len(gt) < 1:
            continue
        peg = gt[y0[gt] >= y0[gt].median()]
        if len(peg) < 3:
            continue
        out_df.loc[dt, list(peg)] = 1.0
    return out_df


def _screen_hgp(pool, top_k):
    np_, or_, pe, mc = (
        pool["yoy_np_q"],
        pool["yoy_or_q"],
        pool["pe_ratio"],
        pool["market_cap"],
    )
    common = (
        np_.columns.intersection(or_.columns)
        .intersection(pe.columns)
        .intersection(mc.columns)
    )
    np_, or_, pe, mc = (d[common] for d in (np_, or_, pe, mc))
    out_df = pd.DataFrame(0.0, index=np_.index, columns=common)
    for dt in np_.index:
        n0 = np_.loc[dt].dropna()
        o0 = or_.loc[dt].dropna()
        p0 = pe.loc[dt].dropna()
        m0 = mc.loc[dt].dropna()
        common_dt = (
            n0.index.intersection(o0.index)
            .intersection(p0.index)
            .intersection(m0.index)
        )
        if len(common_dt) < 100:
            continue
        gt = common_dt[
            (n0[common_dt] >= n0[common_dt].quantile(0.7))
            & (o0[common_dt] >= o0[common_dt].quantile(0.5))
        ]
        if len(gt) < 5:
            continue
        pe_low = gt[p0[gt] < 30]
        if len(pe_low) < 3:
            continue
        out_df.loc[dt, list(pe_low)] = 1.0
    return out_df


def _screen_three(pool, top_k):
    g, pe, pb = pool["growth"], pool["pe_ratio"], pool["pb_ratio"]
    common = g.columns.intersection(pe.columns).intersection(pb.columns)
    g, pe, pb = (d[common] for d in (g, pe, pb))
    out_df = pd.DataFrame(0.0, index=g.index, columns=common)
    for dt in g.index:
        g0 = g.loc[dt].dropna()
        p0 = pe.loc[dt].dropna()
        b0 = pb.loc[dt].dropna()
        common_dt = g0.index.intersection(p0.index).intersection(b0.index)
        if len(common_dt) < 100:
            continue
        gt = common_dt[(p0[common_dt] < 50) & (p0[common_dt] > 0)]
        if len(gt) < 20:
            continue
        top_g = gt[g0[gt] >= g0[gt].quantile(0.7)]
        if len(top_g) < 5:
            continue
        top_b = top_g[b0[top_g] < b0[top_g].quantile(0.5)]
        if len(top_b) < 5:
            continue
        out_df.loc[dt, list(top_b)] = 1.0
    return out_df


SCREENER_FNS = {
    "f_score": _screen_fscore,
    "peg_growth": _screen_peg,
    "multi_factor_quantile": _screen_mfq,
    "high_growth_peg": _screen_hgp,
    "three_round": _screen_three,
}


def _load_all_data(start, end):
    cache = FactorCache()
    close = cache.load_market_panel(start, end)["close"]
    pool = {
        "f_score": _load_cons_factor("f_score"),
        "yoy_eps": _load_cons_factor("yoy_eps"),
        "yoy_np_q": _load_cons_factor("yoy_np_q"),
        "yoy_or_q": _load_cons_factor("yoy_or_q"),
        "growth": _load_cons_factor("growth"),
        "roa1": _load_cons_factor("roa1"),
        "pb_ratio": _load_val_panel("pb_ratio"),
        "pe_ratio": _load_val_panel("pe_ratio"),
        "market_cap": _load_val_panel("market_cap"),
    }
    for _k, v in pool.items():
        if not v.empty:
            v.columns = [c.upper() for c in v.columns]
    return close, pool


def _bt(close, fp, tk=30, rb="monthly"):
    from analysis_v2.backtesting import (
        FactorStrategyConfig,
        run_factor_strategy_backtest,
    )

    cfg = FactorStrategyConfig(top_k=tk, rebalance=rb)
    bt = run_factor_strategy_backtest(close_panel=close, factor_panel=fp, config=cfg)
    r = bt.result
    return {
        "ann": r.annual_return,
        "sharpe": r.sharpe_ratio,
        "dd": r.max_drawdown,
        "tot": r.total_return,
    }


# ───────────────────────────────────────────────────────────────
#  certify
# ───────────────────────────────────────────────────────────────
def _cmd_certify(args):
    from analysis_v2.core import FactorCache
    from analysis_v2.strategies import (
        ALL_STRATEGIES,
        dump_strategy_oos_certificate,
        generate_strategy_oos_certificate,
    )

    name = args.name
    meta = ALL_STRATEGIES.get(name)
    if meta is None:
        err(f"strategy {name!r} not found in ALL_STRATEGIES")
        return 1

    cache = FactorCache()
    close = cache.load_market_panel(args.start, args.end).get("close")
    if close is None or close.empty:
        err(f"empty close panel for {args.start}~{args.end}")
        return 2

    # Build a WeightedCompositeStrategy to generate weights.
    from analysis_v2.strategies import compile_weighted_composite

    try:
        strategy = compile_weighted_composite(meta)
    except Exception as exc:
        err(f"compile failed: {exc!r}")
        return 2

    factor_panels = {}
    if meta.factors_needed:
        try:
            loaded = cache.get_many(meta.factors_needed, args.start, args.end)
            factor_panels = dict(loaded) if isinstance(loaded, dict) else loaded
        except Exception as exc:
            err(f"factor load failed: {exc!r}")
            # continue with empty — weights generated from metadata.

    cert = generate_strategy_oos_certificate(
        strategy,
        factor_panels,
        close,
    )
    cert_dir = (
        Path(args.cert_dir)
        if args.cert_dir
        else Path("data_cache/strategy_certificates")
    )
    out_path = dump_strategy_oos_certificate(name, cert, certificate_dir=cert_dir)
    if args.json:
        import json as _json

        out(_json.dumps(cert.to_dict(), indent=2, ensure_ascii=False))
    else:
        out(f"Certificate for {name!r}:")
        out(f"  path       : {out_path}")
        out(f"  pass_gate  : {cert.pass_gate}")
        out(f"  oos_sharpe : {cert.oos_sharpe:.4f}")
        out(f"  is_sharpe  : {cert.is_sharpe:.4f}")
        out(f"  decay      : {cert.sharpe_decay_rate:.4f}")
        if cert.failure_reasons:
            out(f"  failures   : {cert.failure_reasons}")
    return 0


# ───────────────────────────────────────────────────────────────
#  decay-check
# ───────────────────────────────────────────────────────────────
def _cmd_decay_check(args):
    from analysis_v2.core import FactorCache
    from analysis_v2.strategies import ALL_STRATEGIES, DecayMonitor

    names = [args.name] if args.name != "all" else list(ALL_STRATEGIES)
    cert_dir = (
        Path(args.cert_dir)
        if args.cert_dir
        else Path("data_cache/strategy_certificates")
    )
    state_dir = (
        Path(args.state_dir) if args.state_dir else Path("data_cache/temp/decay_state")
    )
    monitor = DecayMonitor(certificate_dir=cert_dir, state_dir=state_dir)
    cache = FactorCache()

    results = []
    for name in names:
        meta = ALL_STRATEGIES.get(name)
        if meta is None:
            err(f"unknown strategy: {name}")
            continue
        try:
            close = cache.load_market_panel(args.start, args.end).get("close")
            if close is None or close.empty:
                continue
            from analysis_v2.strategies import compile_weighted_composite

            strategy = compile_weighted_composite(meta)
            factor_panels = {}
            if meta.factors_needed:
                loaded = cache.get_many(meta.factors_needed, args.start, args.end)
                factor_panels = dict(loaded) if isinstance(loaded, dict) else loaded
            verdict = monitor.evaluate(
                meta,
                strategy,
                factor_panels,
                close,
            )
            results.append(verdict)
        except Exception as exc:
            err(f"decay check failed for {name}: {exc!r}")

    if args.json:
        import json as _json

        out(
            _json.dumps(
                [
                    {
                        "strategy_name": v.strategy_name,
                        "baseline_oos_sharpe": v.baseline_oos_sharpe,
                        "current_oos_sharpe": v.current_oos_sharpe,
                        "ratio": v.ratio,
                        "streak": v.streak,
                        "should_retire": v.should_retire,
                        "reason": v.reason,
                    }
                    for v in results
                ],
                indent=2,
                ensure_ascii=False,
            )
        )
    else:
        out(f"Decay check results ({len(results)} strategies):")
        for v in results:
            marker = "RETIRE" if v.should_retire else "OK"
            out(
                f"  {v.strategy_name:40s} {marker:>6s}  "
                f"ratio={v.ratio:.3f} streak={v.streak} "
                f"cur={v.current_oos_sharpe:.3f} base={v.baseline_oos_sharpe:.3f}"
            )
    return 0


# ───────────────────────────────────────────────────────────────
#  parity
# ───────────────────────────────────────────────────────────────
def _cmd_parity(args):
    from scripts.parity.check_qsearch_parity import run_check

    return run_check(Path(args.config), json_out=bool(args.json))
