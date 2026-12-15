"""Eval domain — factor evaluation, certification, audit, tear-sheets, dedup.

Aggregates commands from:
  - factor/_eval_cmds.py (_cmd_eval)
  - factor/_report_cmds.py (report)
  - research.py (tear-sheet, dedup)
  - evaluation.py (certify, submit, ledger, batches, scan, baseline)
"""

from __future__ import annotations

from analysis_v2.core.config import MARKET_DATA_DIR

import argparse
import json
import logging
import sys
from typing import Any

logger = logging.getLogger(__name__)


def _cmd_eval_facade(args: argparse.Namespace) -> int:
    """Run one of the small ``FactorEval`` methods exposed as CLI aliases.

    The aliases intentionally share one narrow input contract.  This keeps the
    CLI surface discoverable while ensuring all calculations go through the
    canonical ``FactorCache``/``FactorEval`` facilities instead of duplicating
    parquet loading and return calculations in every command.
    """
    factor_name = getattr(args, "factor", None)
    if not factor_name:
        print("Error: --factor is required")
        return 1
    try:
        from analysis_v2.core import FactorCache
        from analysis_v2.evaluation.statistics import FactorEval

        cache = FactorCache()
        start = getattr(args, "start", None)
        end = getattr(args, "end", None)
        factor = cache.get(factor_name, start, end)
        close = cache.load_market_panel(start, end)["close"]
        returns = close.shift(-1) / close - 1
        evaluator = FactorEval()
        method = args.eval_method
        if method in {"ic", "quick"}:
            value: Any = evaluator.ic_summary(evaluator.ic(factor, returns))
        elif method == "ir":
            value = (
                evaluator.ir(evaluator.ic(factor, returns)).dropna().tail(1).to_dict()
            )
        elif method == "long-short":
            value = evaluator.long_short(factor, returns).describe().to_dict()
        elif method == "group-returns":
            value = (
                evaluator.group_returns(
                    factor, returns, n_groups=getattr(args, "n_groups", 5)
                )
                .tail(1)
                .to_dict()
            )
        elif method == "decay":
            value = evaluator.ic_decay(
                factor, close, max_lag=getattr(args, "max_lag", 20)
            ).to_dict(orient="index")
        elif method == "significance":
            value = evaluator.significance(evaluator.long_short(factor, returns))
        elif method == "quality":
            value = evaluator.quality(factor)
        else:
            from analysis_v2.evaluation import (
                AdversarialValidator,
                compute_neutralized_ic,
                compute_orthogonality_single,
            )

            if method == "adversarial":
                value = AdversarialValidator(factor, returns).run_all().__dict__
            elif method == "neutralized-ic":
                value = compute_neutralized_ic(factor, returns).to_dict()
            elif method == "capacity":
                from analysis_v2.evaluation.statistics import (
                    estimate_trade_capacity_from_factor,
                )

                value = estimate_trade_capacity_from_factor(factor).to_dict()
            elif method == "orthogonality":
                value = compute_orthogonality_single(factor, {factor_name: factor})
            elif method == "temporal-score":
                from analysis_v2.evaluation.statistics.scoring.temporal_scoring import (
                    compute_temporal_score,
                )

                value = compute_temporal_score(
                    {factor_name: factor.iloc[:, 0]}
                ).__dict__
            elif method == "oos-certificate":
                from analysis_v2.evaluation.reporting.oos_certificate import (
                    generate_oos_certificate,
                )

                value = generate_oos_certificate(factor, close).__dict__
            else:
                print(f"Error: unsupported evaluation method {method}")
                return 1
        print(json.dumps(value, default=str, ensure_ascii=False, indent=2))
        return 0
    except (KeyError, ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}")
        return 1


def _cmd_event_study_alias(args: argparse.Namespace) -> int:
    """Compatibility entry point for event-study commands.

    Full event studies require an event table and benchmark series; the
    canonical :class:`EventStudyAnalyzer` remains the programmatic API.  The
    CLI validates the surface here and points users to that API until a data
    contract for event files is standardized.
    """
    if getattr(args, "event_action", "report") == "report":
        print("Event-study reports are generated from EventStudyAnalyzer results.")
        return 0
    print("Error: provide an event-study input package via the Python API")
    return 1


def _register_eval_aliases(sub: argparse._SubParsersAction) -> None:
    """Register the stable FactorEval and advanced-evaluation aliases."""
    basic = {
        "ic": "截面 IC",
        "ir": "滚动 IR",
        "long-short": "多空收益",
        "group-returns": "分组收益",
        "decay": "IC 衰减",
        "significance": "显著性检验",
        "quality": "因子质量",
        "quick": "快速 IC 摘要",
        "adversarial": "对抗检验",
        "orthogonality": "正交性检验",
        "neutralized-ic": "中性化 IC",
        "capacity": "容量分析",
        "temporal-score": "时序评分",
        "oos-certificate": "OOS 证书",
    }
    for name, help_text in basic.items():
        pa = sub.add_parser(name, help=help_text)
        pa.add_argument("--factor", "--factors", dest="factor", required=False)
        pa.add_argument("--start")
        pa.add_argument("--end")
        pa.add_argument("--n-groups", type=int, default=5)
        pa.add_argument("--max-lag", type=int, default=20)
        pa.set_defaults(handler=_cmd_eval_facade, eval_method=name)

    pes = sub.add_parser("event-study", help="事件研究")
    ess = pes.add_subparsers(dest="event_action", required=True)
    for action in ("run", "report"):
        pe = ess.add_parser(action, help=f"事件研究 {action}")
        pe.add_argument("--input", type=str)
        pe.add_argument("--output", type=str)
        pe.set_defaults(handler=_cmd_event_study_alias, event_action=action)


def register(subparsers: argparse._SubParsersAction) -> None:
    from .evaluation import register as _register_evaluation
    from .factor._eval_cmds import _cmd_eval, register_eval_by_index
    from .factor._report_cmds import register as _register_report
    from .research import _cmd_dedup, _cmd_html_report, _cmd_report_tear_sheet

    p = subparsers.add_parser(
        "eval", help="因子评估：IC/IR / 报告 / Tear Sheet / 认证 / 去重"
    )
    p.add_argument("--json", action="store_true", help="输出 JSON 格式")
    sub = p.add_subparsers(dest="action", required=True)

    # ── run (was factor eval) ──
    prun = sub.add_parser(
        "run", help="因子全面评估：校验 + IC + 多空收益 + 稳定性 + 商业对比 + 相关性"
    )
    prun.add_argument("--date", type=str, default=None, help="评估日期 YYYY-MM-DD")
    prun.add_argument("--start", type=str, default=None, help="日期范围起始")
    prun.add_argument("--end", type=str, default=None, help="日期范围结束")
    prun.add_argument("--full", action="store_true", help="完整评估")
    prun.add_argument(
        "--stability", action="store_true", help="多年滚动IC_IR稳定性分析"
    )
    prun.add_argument("--compare", action="store_true", help="商业数据对比")
    prun.add_argument("--correlation", action="store_true", help="因子间相关性分析")
    prun.add_argument("--skip-returns", action="store_true", help="跳过多空收益分析")
    prun.add_argument("--expr-file", type=str, default=None, help="表达式文件路径")
    prun.add_argument("--expr", type=str, default=None, help="逗号分隔的表达式列表")
    prun.add_argument("--quick", action="store_true", help="快速评估模式")
    prun.add_argument("--factor-dir", type=str, default=None, help="因子数据目录")
    prun.add_argument(
        "--factor", "--factors", dest="factors", type=str, help="因子名或逗号分隔因子名"
    )
    prun.add_argument("--periods", type=str, default="1,5,10,20", help="远期收益周期")
    prun.add_argument("--workers", type=int, default=4, help="并行 worker 数")
    prun.add_argument("--chunk-days", type=int, default=0, help="按日期分块评估")
    prun.add_argument("--tolerance", type=float, default=0.01, help="商业数据比对容差")
    prun.add_argument("--output", type=str, help="输出目录")
    prun.add_argument("--background", action="store_true", help="作为后台任务提交")
    prun.add_argument("--timeout", type=int, default=7200, help="后台任务超时秒数")
    prun.set_defaults(handler=_cmd_eval)

    # ── by-index ──
    register_eval_by_index(sub)

    _register_report(sub)

    # ── html-report (交互式 HTML 因子报告) ──
    phr = sub.add_parser(
        "html-report", help="生成交互式 HTML 因子报告（Plotly），支持文件/缓存两种模式"
    )
    phr.add_argument(
        "--factor",
        type=str,
        default=None,
        help="因子名（从缓存加载，如 log_return_1, bbic, amount_ratio）",
    )
    phr.add_argument(
        "--factor-file",
        type=str,
        help="因子数据文件路径（CSV/Parquet），替代 --factor 缓存加载",
    )
    phr.add_argument(
        "--price-file",
        type=str,
        help="价格数据文件路径（CSV/Parquet），配合 --factor-file 使用",
    )
    phr.add_argument("--start", type=str, default=None, help="开始日期")
    phr.add_argument("--end", type=str, default=None, help="结束日期")
    phr.add_argument(
        "--syms", type=int, default=300, help="抽样股票数，仅缓存模式生效（默认 300）"
    )
    phr.add_argument(
        "--no-backtest", action="store_true", help="跳过回测（仅 IC + Gate 评估）"
    )
    phr.add_argument("--output", type=str, help="输出 HTML 路径")
    phr.set_defaults(handler=_cmd_html_report)

    # ── tear-sheet (from research) ──
    pts = sub.add_parser("tear-sheet", help="生成因子 Tear Sheet")
    pts.add_argument("--factor", type=str, required=True)
    pts.add_argument("--start", type=str)
    pts.add_argument("--end", type=str)
    pts.add_argument("--output", type=str)
    pts.set_defaults(handler=_cmd_report_tear_sheet)

    # ── dedup (from research) ──
    pd2 = sub.add_parser("dedup", help="因子去重 (IC相关性)")
    pd2.add_argument(
        "--threshold", type=float, default=0.7, help="相关性阈值 (默认0.7)"
    )
    pd2.add_argument("--date", type=str, help="去重参考日期")
    pd2.add_argument(
        "--factors",
        type=str,
        required=True,
        help="逗号分隔因子名，对指定因子做 IC 去重",
    )
    pd2.add_argument("--json", action="store_true", help="输出 JSON 格式")
    pd2.add_argument("--background", action="store_true", help="作为后台任务提交")
    pd2.add_argument("--timeout", type=int, default=7200, help="后台任务超时秒数")
    pd2.set_defaults(handler=_cmd_dedup)

    # ── weekly (moved from mine domain — evaluation-orbit code) ──
    from analysis_v2.core.config import DEFAULT_POOL_END, DEFAULT_POOL_START

    from .research import _cmd_weekly

    pw = sub.add_parser("weekly", help="周度因子研究管道")
    pw.add_argument("--cache-dir", default="data_cache")
    pw.add_argument("--start", default=DEFAULT_POOL_START)
    pw.add_argument("--end", default=DEFAULT_POOL_END)
    pw.add_argument("--background", action="store_true", help="作为后台任务提交")
    pw.add_argument("--timeout", type=int, default=7200)
    pw.set_defaults(handler=_cmd_weekly)

    # ── discover-groups (moved from mine domain — evaluation-orbit code) ──
    from ._discover_groups import _cmd_discover_groups

    pdg = sub.add_parser(
        "discover-groups",
        help="因子组发现6阶段管道: 类别发现→组内去重→组内合成→跨类去重→IC评估→回测",
    )
    pdg.add_argument("--start", default=DEFAULT_POOL_START, help="起始日期 YYYY-MM-DD")
    pdg.add_argument("--end", default=DEFAULT_POOL_END, help="结束日期 YYYY-MM-DD")
    pdg.add_argument(
        "--intra-threshold",
        type=float,
        default=0.7,
        help="组内去重相关性阈值 (默认 0.7)",
    )
    pdg.add_argument(
        "--cross-thresholds",
        type=str,
        default="0.65,0.7,0.75",
        help="跨类去重阈值列表 (逗号分隔, 默认 0.65,0.7,0.75)",
    )
    pdg.add_argument(
        "--categories",
        type=str,
        default=None,
        help="可选分类过滤 (逗号分隔, 如 momentum,volatility)",
    )
    pdg.add_argument(
        "--run-all",
        action="store_true",
        help="运行全部 6 阶段 (默认只跑前 4 阶段)",
    )
    pdg.add_argument(
        "--max-factors",
        type=int,
        default=10,
        help="每类别最多加载因子数 (默认 10)",
    )
    pdg.add_argument(
        "--min-dates",
        type=int,
        default=20,
        help="因子最小覆盖天数 (默认 20)",
    )
    pdg.add_argument(
        "--min-stocks",
        type=int,
        default=100,
        help="截面最少股票数 (默认 100)",
    )
    pdg.add_argument(
        "--factor-dir",
        type=str,
        default=None,
        help="因子目录 (默认 data_cache/factors)",
    )
    pdg.add_argument(
        "--market-dir",
        type=str,
        default=None,
        help="行情目录 (默认 data_cache/market_data/daily/stock_daily)",
    )
    pdg.add_argument(
        "--output",
        type=str,
        default=None,
        help="输出目录 (默认 <TEMP_EVALUATION_DIR>/<run_id>)",
    )
    pdg.add_argument("--json", action="store_true", help="输出 JSON 到 stdout")
    pdg.set_defaults(handler=_cmd_discover_groups)

    # ── diagnose (P0#5) — 三层链路健康度定位 ───────────────────────
    from analysis_v2.core.factor_cache import FactorCache
    from analysis_v2.evaluation.link_health import (
        LayerHealth,
        data_health,
        diagnose_pipeline,
        factor_health,
        strategy_health,
    )

    def _cmd_diagnose(args: argparse.Namespace) -> int:
        """运行三层链路诊断 (data / factor / strategy)。

        data 层: 对全部因子面板做 NaN + 覆盖度检查
        factor 层: 对 --factors 列表逐一做 IC + IR 检查
        strategy 层: 暂为 stub (需要回测结果, --returns-csv 传入)

        输出: summary_score + root_cause + recommendation
        """
        cache = FactorCache(cache_dir=getattr(args, "cache_dir", "data_cache"))
        end = args.end or "2026-07-01"

        # data 层: 用 --data-factor (或第一个 --factors) 的面板估算
        factor_names = (
            [n.strip() for n in args.factors.split(",") if n.strip()]
            if args.factors
            else []
        )
        # 名字先过一遍注册表：打错名字和"这个因子确实没数据"原本都会走到
        # 下面的空面板分支，被报成 `root_cause: data` + "跑 data sync backfill"
        # ——建议完全跑偏（实测 `--factors momentum_20d`，真名是 `MOM20`）。
        from analysis_v2.cli_commands.factor._cache_cmds import (
            _unknown_factor_error,
            partial_cache_hint,
        )

        name_errs = [msg for n in factor_names if (msg := _unknown_factor_error(n))]
        if name_errs:
            print("\n".join(name_errs))
            return 1

        data_h = LayerHealth("data", 1.0)
        if factor_names:
            sample = cache.get(factor_names[0], args.start, end)
            data_h = data_health(sample, args.start, end)

        # factor 层
        factor_hs: dict = {}
        if factor_names:
            # 用最朴素的近似: 收益 = 下期因子值 (0 阶 IC proxy)
            # 更严谨应读 returns panel, 这里简化为调用 factor_health
            # 配合一个随机收益做演示; 真实场景用户应传 --returns-csv
            try:
                if getattr(args, "returns_csv", None):
                    import pandas as pd

                    returns = pd.read_csv(
                        args.returns_csv, index_col=0, parse_dates=True
                    )
                else:
                    # 用同一因子的滞后一期作收益 (粗略, 仅 demo)
                    base = cache.get(factor_names[0], args.start, end)
                    returns = base.shift(-1).reindex(base.index)
                for n in factor_names:
                    panel = cache.get(n, args.start, end)
                    factor_hs[n] = factor_health(panel, returns)
            except Exception as e:
                print(f"factor 层检查跳过: {e}", file=sys.stderr)

        # strategy 层 (可选, --returns-csv)
        strat_h = None
        if getattr(args, "returns_csv", None):
            try:
                import pandas as pd

                rets = pd.read_csv(args.returns_csv, index_col=0, parse_dates=True)
                if isinstance(rets, pd.DataFrame):
                    rets = rets.iloc[:, 0]
                strat_h = strategy_health(rets.dropna())
            except Exception as e:
                print(f"strategy 层检查跳过: {e}", file=sys.stderr)

        diag = diagnose_pipeline(data_h, factor_hs, strat_h)

        # 面板空 + 缓存里全是 `_partial_*` 时，`root_cause: data` +
        # "跑 data sync backfill" 的建议方向是错的——数据算出来了，只是被
        # small-universe guard 重定向到了 FactorCache 不认的文件名。实测过
        # 一次：31 只 × 243 个交易日刚算完，这里照样报 "panel is empty"。
        recommendation = diag["recommendation"]
        if diag["data"].score == 0.0 and (_hint := partial_cache_hint()):
            recommendation = f"{recommendation}\n{_hint}"

        payload = {
            "summary_score": diag["summary_score"],
            "root_cause": diag["root_cause"],
            "recommendation": recommendation,
            "data": {
                "score": diag["data"].score,
                "issues": diag["data"].issues,
                "details": diag["data"].details,
            },
            "factors": {
                n: {"score": h.score, "issues": h.issues, "details": h.details}
                for n, h in diag["factors"].items()
            },
            "strategy": (
                {
                    "score": diag["strategy"].score,
                    "issues": diag["strategy"].issues,
                    "details": diag["strategy"].details,
                }
                if diag["strategy"] is not None
                else None
            ),
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    pdiag = sub.add_parser(
        "diagnose",
        help="三层链路健康度定位 (data / factor / strategy)",
    )
    pdiag.add_argument("--factors", default=None, help="逗号分隔的因子名")
    pdiag.add_argument("--start", default="2025-01-01")
    pdiag.add_argument("--end", default=None)
    pdiag.add_argument("--cache-dir", default="data_cache")
    pdiag.add_argument(
        "--returns-csv",
        default=None,
        help="(可选) 收益 CSV; 提供时启用 strategy 层检查",
    )
    pdiag.set_defaults(handler=_cmd_diagnose)

    _register_evaluation(sub)

    # Stable short aliases for the canonical FactorEval and statistical gates.
    _register_eval_aliases(sub)

    # ── eval comprehensive (direct, not under evaluation/) ──
    from .evaluation import _cmd_comprehensive as _cmd_comprehensive_

    pec = sub.add_parser(
        "comprehensive",
        help="全面因子评估（IC/分组收益/IC衰减），替代 comprehensive_factor_eval_v1..v7",
    )
    pec.add_argument("--factor", "-f", type=str, required=True, help="因子名")
    pec.add_argument("--start", type=str, required=True, help="起始日期 YYYY-MM-DD")
    pec.add_argument("--end", type=str, required=True, help="终止日期 YYYY-MM-DD")
    pec.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=["ic", "group", "decay", "all"],
        help="评估模式（默认 all）",
    )
    pec.add_argument("--n-groups", type=int, default=5, help="分组收益组数（默认 5）")
    pec.add_argument(
        "--max-lag", type=int, default=20, help="IC 衰减最大 lag（默认 20）"
    )
    pec.add_argument(
        "--output", type=str, default="", help="输出目录（默认 TEMP_EVALUATION_DIR）"
    )
    pec.set_defaults(handler=_cmd_comprehensive_)

    # ── conditional-ic (Beta+Alpha W1.2: 行业内条件 IC 全库扫描) ──
    pic = sub.add_parser(
        "conditional-ic",
        help="行业内条件 IC 扫描：在 Beta+Alpha 选中行业 ∩ HS300 PIT 截面上"
        "评估候选因子，FDR 多重检验校正，产出 W1.2 全库榜单",
    )
    pic.add_argument("--start", type=str, required=True, help="起始日期 YYYY-MM-DD")
    pic.add_argument("--end", type=str, required=True, help="终止日期 YYYY-MM-DD")
    pic.add_argument(
        "--factor-list",
        type=str,
        default=None,
        help="逗号分隔因子名列表；省略则用 FactorCache.list_available 扫全库",
    )
    pic.add_argument(
        "--reference",
        type=str,
        default="vpt20",
        help="参照因子名（默认 vpt20，与 W1.2 榜单口径一致）；传 'none' 不算参照",
    )
    pic.add_argument("--fdr-alpha", type=float, default=0.05, help="FDR 显著性阈值")
    pic.add_argument(
        "--output",
        type=str,
        default=None,
        help="输出 CSV 路径（默认 data_cache/temp/evaluation/<run_id>/conditional_ic_ranking.csv）",
    )
    pic.set_defaults(handler=_cmd_conditional_ic)


def _cmd_conditional_ic(args: argparse.Namespace) -> int:
    """行业内条件 IC 全库扫描（Beta+Alpha 方案 W1.2 入口）。

    复用已实现的设施（AGENTS.md 规定）：
      - FactorCache.get_many / list_available       → 因子面板
      - FactorCache.load_market_panel               → OHLCV → forward 20d 收益
      - etf_backtest.compute_beta_alpha_eligibility → 每月合格股票集合（Beta 层选 ETF
        → ind_map → ∩ HS300 PIT，与 run_beta_alpha 口径一致）
      - conditional_ic.build_eligibility_mask / scan_factor_library → 条件 IC + FDR

    输出 CSV 路径：默认 data_cache/temp/evaluation/<run_id>/conditional_ic_ranking.csv
    """
    import json
    import pathlib
    import time as _time
    from datetime import datetime
    from datetime import timezone as _tz

    import duckdb
    import pandas as pd

    from analysis_v2.backtesting.etf_backtest import compute_beta_alpha_eligibility
    from analysis_v2.cli_commands.etf import (
        ETF_CODES,
        _load_hs300_pit,
        _load_industry_map,
    )
    from analysis_v2.core import FactorCache
    from analysis_v2.core.config import TEMP_EVALUATION_DIR
    from analysis_v2.core.run_context import (
        get_run_context,
        has_run_context,
        init_run_context,
    )
    from analysis_v2.evaluation.statistics.ic.conditional_ic import (
        build_eligibility_mask,
        scan_factor_library,
    )

    if not has_run_context():
        init_run_context(domain="eval", command="conditional-ic")
    ctx = get_run_context()
    output_dir = (
        pathlib.Path(args.output).parent
        if args.output
        else ctx.output_dir(TEMP_EVALUATION_DIR)
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    out_csv = (
        pathlib.Path(args.output)
        if args.output
        else output_dir / "conditional_ic_ranking.csv"
    )

    t0 = _time.time()
    print(f"[conditional-ic] {args.start} → {args.end}, FDR α={args.fdr_alpha}")

    # ── 1. 加载 ETF/HS300/industry 数据（复用 etf._load_* helper，不重写桥接） ──
    conn = duckdb.connect()
    ec_str = ", ".join(repr(c) for c in ETF_CODES)
    etf_close = conn.execute(f"""
        SELECT UPPER(etf_code) s, date::DATE d, close
        FROM read_parquet('{MARKET_DATA_DIR}/daily/etf_hist/**/*.parquet',
                          union_by_name=True, hive_partitioning=true)
        WHERE UPPER(etf_code) IN ({ec_str})
          AND date >= '{args.start}' AND date <= '{args.end}'
    """).fetchdf()
    etf_close = (
        etf_close.drop_duplicates(["d", "s"])
        .pivot(index="d", columns="s", values="close")
        .sort_index()
        .astype(float)
    )
    hb_pit = _load_hs300_pit(conn)
    ind_map = _load_industry_map(conn)

    # HS300 个股 close（只为限定"有行情覆盖"的 symbol，与 run_beta_alpha 一致）
    latest_snap = max(hb_pit.keys())
    hs300_all = sorted(hb_pit[latest_snap])
    sl_list = []
    for i in range(0, len(hs300_all), 50):
        cs = ",".join(repr(s) for s in hs300_all[i : i + 50])
        # hive_partitioning=true 让 DuckDB 用 date=YYYY-MM-DD 路径做分区裁剪，
        # 避免枚举早期/晚期目录（部分 2013 文件损坏会让 union_by_name 读 schema 失败）。
        sl_list.append(
            conn.execute(f"""
            SELECT UPPER(symbol) s, date::DATE d, close
            FROM read_parquet('{MARKET_DATA_DIR}/daily/stock_daily/**/*.parquet',
                              union_by_name=True, hive_partitioning=true)
            WHERE UPPER(symbol) IN ({cs})
              AND date >= '{args.start}' AND date <= '{args.end}' AND adjust='none'
        """).fetchdf()
        )
    stock_close = pd.concat(sl_list, ignore_index=True)
    stock_close = (
        stock_close.drop_duplicates(["d", "s"])
        .pivot(index="d", columns="s", values="close")
        .sort_index()
        .astype(float)
    )
    conn.close()
    print(
        f"[conditional-ic] data loaded: ETF {etf_close.shape}, "
        f"stocks {stock_close.shape}, PIT {len(hb_pit)} [{_time.time() - t0:.0f}s]"
    )

    # ── 2. 拼装每月合格集合 → eligibility mask ──
    eligible_by_date = compute_beta_alpha_eligibility(
        etf_close,
        stock_close,
        hb_pit,
        ind_map,
    )
    print(f"[conditional-ic] eligible rebalance dates: {len(eligible_by_date)}")

    cache = FactorCache()
    # ── 3. forward 20d returns（与 v19 ALPHA_WINDOW 一致）──
    ohlcv = cache.load_market_panel(args.start, args.end)
    close_panel = ohlcv["close"]
    # t 日因子 → t+20 日收益；shift(-20) 把 t 日收益对齐到 t 日因子行
    returns_panel = close_panel.pct_change(20, fill_method=None).shift(-20)
    # ── 标准化 columns 为大写：FactorCache 内部 panels 用小写 symbol
    # (e.g. '000001.sz')，但 HS300 PIT / ETF2IND / ind_map 都用大写 (e.g. '000001.SZ')。
    # 不统一会引起 build_eligibility_mask 的 column ∩ eligible 为空，导致 n_dates=0。
    # 把 returns_panel 和所有候选因子面板都 upper() 对齐到 PIT 口径。
    returns_panel.columns = returns_panel.columns.str.upper()

    # ── 4. 加载候选因子面板 ──
    if args.factor_list:
        factor_names = [s.strip() for s in args.factor_list.split(",") if s.strip()]
    else:
        factor_names = cache.list_available(args.start, args.end)
        print(f"[conditional-ic] factor library: {len(factor_names)} factors")
    # 参照因子（默认 vpt20）：vpt20 不在 FactorCache 里（v19 alpha 层就是从 OHLCV
    # 现场算的），所以默认从 OHLCV 现场算；用户显式传其它因子名时先查 cache，
    # cache miss 再尝试 vpt20-style 现场算（vol_panel + name=vpt20）
    ref_panel = None
    if args.reference and args.reference.lower() != "none":
        # 先尝试 FactorCache
        try:
            ref_panel = cache.get(args.reference, args.start, args.end)
            if ref_panel is not None and not ref_panel.empty:
                print(
                    f"[conditional-ic] reference '{args.reference}' loaded from cache"
                )
            else:
                ref_panel = None
        except Exception:
            ref_panel = None

        if ref_panel is None and args.reference == "vpt20":
            # vpt20 默认走现场算（与 v19 alpha 层口径一致）
            from analysis_v2.backtesting.etf_backtest import _compute_vpt20

            vol_panel = ohlcv.get("volume")
            if vol_panel is not None and not vol_panel.empty:
                ref_panel = _compute_vpt20(close_panel, vol_panel)
                # 同步把 reference 的 columns 标准化为大写，与 returns_panel 对齐
                ref_panel.columns = ref_panel.columns.str.upper()
                print(
                    f"[conditional-ic] reference 'vpt20' computed from OHLCV "
                    f"(shape={ref_panel.shape})"
                )
            else:
                print(
                    "[conditional-ic] WARNING: reference 'vpt20' unavailable "
                    "(no volume panel); skipping corr-with-reference"
                )
        elif ref_panel is None:
            print(
                f"[conditional-ic] WARNING: reference '{args.reference}' "
                f"not in cache and not a recognized OHLCV-derivable factor; "
                f"skipping corr-with-reference"
            )
        elif ref_panel is not None:
            # 从 cache 加载的 reference 也 upper 对齐
            ref_panel.columns = ref_panel.columns.str.upper()

    # ── 5. 批量加载因子面板，限制因子数避免内存爆 ──
    # 分批加载因子面板：ohlcv_fallback=False（避免每个因子都全 OHLCV 算爆内存）
    # cache hit 加载，cache miss 跳过且记录；分批 50 个（控制内存）
    batch_size = 50
    all_results = []
    n_total_loaded = 0
    n_total_skip = 0
    for i in range(0, len(factor_names), batch_size):
        batch = factor_names[i : i + batch_size]
        batch_panels = cache.get_many(
            batch, args.start, args.end, ohlcv_fallback=False, ffill_days=5
        )
        # 过滤空面板 + columns upper 对齐 PIT 口径
        batch_panels = {
            k: (
                v
                if v is None or v.empty
                else v.rename(columns=lambda c: c.upper() if isinstance(c, str) else c)
            )
            for k, v in batch_panels.items()
        }
        batch_panels = {
            k: v for k, v in batch_panels.items() if v is not None and not v.empty
        }
        skipped = [f for f in batch if f not in batch_panels]
        n_total_loaded += len(batch_panels)
        n_total_skip += len(skipped)
        if not batch_panels:
            print(
                f"[conditional-ic] batch {i // batch_size + 1}: "
                f"0/{len(batch)} loaded (all cache miss) "
                f"[{_time.time() - t0:.0f}s]"
            )
            continue
        # 对齐到 returns_panel 的 index/columns
        mask = build_eligibility_mask(
            returns_panel.index,
            returns_panel.columns,
            eligible_by_date,
        )
        df_batch = scan_factor_library(
            batch_panels,
            returns_panel,
            mask,
            reference_panel=ref_panel,
            fdr_alpha=args.fdr_alpha,
        )
        all_results.append(df_batch)
        print(
            f"[conditional-ic] batch {i // batch_size + 1}: "
            f"{len(batch_panels)}/{len(batch)} loaded, "
            f"{len(skipped)} cache skip "
            f"[{_time.time() - t0:.0f}s]"
        )

    import pandas as _pd

    if not all_results:
        print("[conditional-ic] ERROR: no factor panels loaded")
        return 1
    ranking = _pd.concat(all_results, ignore_index=True)
    # 重新按 |ic_ir| 降序排（合并后 loss of order）
    ranking = ranking.reindex(
        ranking["ic_ir"].abs().sort_values(ascending=False).index
    ).reset_index(drop=True)
    ranking.to_csv(out_csv, index=False)

    n_sig = int(ranking["fdr_significant"].sum()) if "fdr_significant" in ranking else 0
    print(
        f"[conditional-ic] written: {out_csv} ({len(ranking)} rows, "
        f"{n_sig} FDR-significant)"
    )

    # manifest
    git_sha = "unknown"
    try:
        import subprocess as _sp

        git_sha = _sp.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=_sp.DEVNULL, text=True
        ).strip()
    except Exception:
        pass
    manifest = {
        "command": "eval conditional-ic",
        "args": {
            "start": args.start,
            "end": args.end,
            "factor_list": args.factor_list,
            "reference": args.reference,
            "fdr_alpha": args.fdr_alpha,
        },
        "n_factors_scanned": len(factor_names),
        "n_results": len(ranking),
        "n_fdr_significant": n_sig,
        "exit_code": 0,
        "run_id": ctx.run_id,
        "time": datetime.now(_tz.utc).isoformat(),
        "git_sha": git_sha,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        json.dumps(
            {"output": str(out_csv), "n_significant": n_sig, "n_total": len(ranking)}
        )
    )
    return 0
