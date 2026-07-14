"""Mine domain — genetic mining, ML training, champion management, alpha-lab.

Aggregates commands from:
  - research.py (champion-mine, champions, champions-sync, mine-eval,
    explore, validate, ensemble, ml, full-run, ga-explore/*)
  - alpha_lab.py (run, eval, list, promote, backtest, report)
"""

from __future__ import annotations
from pathlib import Path

import argparse
import logging

logger = logging.getLogger(__name__)


def register(subparsers: argparse._SubParsersAction) -> None:
    from .research import (
        _cmd_champion_mine, _cmd_mine_eval, _cmd_champions, _cmd_champions_sync,
        _cmd_explore, _cmd_validate_oos, _cmd_ensemble, _cmd_ml, _cmd_full_run,
        _cmd_weekly,
        _cmd_ga_explore_run, _cmd_ga_explore_batch, _cmd_ga_explore_seeds,
        _cmd_ga_explore_list, _cmd_ga_explore_clear, _cmd_ga_explore_backtest,
        _cmd_ga_explore_vectorbt,
    )
    from ._discover_groups import _cmd_discover_groups
    # Lazy import (avoids circular import with analysis_v2.ml.platform)
    _register_alpha_lab = None
    try:
        from .alpha_lab import register_into as _register_alpha_lab
    except ImportError as exc:
        logger.warning("alpha_lab not available: %s", exc)

    p = subparsers.add_parser("mine", help="因子挖掘：遗传算法 / 冠军管理 / ML 训练 / Alpha Lab")
    p.add_argument("--json", action="store_true", help="输出 JSON 格式")
    sub = p.add_subparsers(dest="action", required=True)

    # ── weekly (moved from research) ──
    from analysis_v2.core.config import DEFAULT_POOL_START, DEFAULT_POOL_END
    _base = argparse.ArgumentParser(add_help=False)
    _base.add_argument("--json", action="store_true", help="输出 JSON 格式")

    pw = sub.add_parser("weekly", parents=[_base], help="周度因子研究管道")
    pw.add_argument("--cache-dir", default="data_cache")
    pw.add_argument("--start", default=DEFAULT_POOL_START)
    pw.add_argument("--end", default=DEFAULT_POOL_END)
    pw.add_argument("--background", action="store_true", help="作为后台任务提交")
    pw.add_argument("--timeout", type=int, default=7200)
    pw.set_defaults(handler=_cmd_weekly)

    # ── run (was champion-mine) ──
    pcm = sub.add_parser("run", help="GA挖掘→去重→注册到FactorRegistry (全自动闭环)")
    pcm.add_argument("--symbols", type=int, default=200, help="最大股票数 (默认200)")
    pcm.add_argument("--population", type=int, default=30, help="GA种群大小 (默认30)")
    pcm.add_argument("--generations", type=int, default=5, help="GA进化代数 (默认5)")
    pcm.add_argument("--top-k", type=int, default=5, help="保留Top-K因子 (默认5)")
    pcm.add_argument("--horizon", type=int, default=1, help="预测周期 T+N (默认1)")
    pcm.add_argument("--corr-threshold", type=float, default=0.7, help="相关性去重阈值 (默认0.7)")
    pcm.add_argument("--start", default=DEFAULT_POOL_START, help="起始日期")
    pcm.add_argument("--end", default=DEFAULT_POOL_END, help="结束日期")
    pcm.add_argument("--output", default="/tmp/champion_mine", help="输出目录")
    pcm.add_argument("--background", action="store_true", help="作为后台任务提交")
    pcm.add_argument("--timeout", type=int, default=7200)
    pcm.set_defaults(handler=_cmd_champion_mine)

    # ── eval (was mine-eval) ──
    pmine = sub.add_parser("eval", help="评估因子表达式文件（IC分析 + Evaluator + 可选回测）")
    pmine.add_argument("--factor-file", type=str, required=True, help="因子表达式文件路径")
    pmine.add_argument("--start", type=str, required=True, help="起始日期 YYYY-MM-DD")
    pmine.add_argument("--end", type=str, required=True, help="结束日期 YYYY-MM-DD")
    pmine.add_argument("--output", type=str, default=str(Path(__file__).parent.parent / "data_cache" / "temp" / "mine_eval"), help="输出目录")
    pmine.add_argument("--max-factors", type=int, default=20, help="最大评估因子数")
    pmine.add_argument("--syms", type=int, default=300, help="最大股票数")
    pmine.add_argument("--backtest", action="store_true", help="执行回测")
    pmine.add_argument("--quantiles", type=int, default=5, help="分位数组数")
    pmine.add_argument("--direction", type=str, default="long", choices=["long", "short", "long_short"])
    pmine.add_argument("--size", type=float, default=1.0)
    pmine.add_argument("--capital", type=float, default=1_000_000.0)
    pmine.add_argument("--commission", type=float, default=0.0003)
    pmine.add_argument("--background", action="store_true")
    pmine.add_argument("--timeout", type=int, default=7200)
    pmine.set_defaults(handler=_cmd_mine_eval)

    # ── champions ──
    pc = sub.add_parser("champions", help="列出冠军因子，或对其执行回测")
    pc.add_argument("--top", type=int, default=20)
    pc.add_argument("--backtest", action="store_true", help="对冠军因子执行回测")
    pc.add_argument("--start", type=str, default="2026-01-05")
    pc.add_argument("--end", type=str, default="2026-05-08")
    pc.add_argument("--output", type=str, default=None)
    pc.add_argument("--n-quantiles", type=int, default=5)
    pc.add_argument("--commission", type=float, default=0.0003)
    pc.add_argument("--capital", type=float, default=1_000_000)
    pc.add_argument("--direction", type=str, default="long", choices=["long", "short"])
    pc.add_argument("--workers", type=int, default=4)
    pc.add_argument("--background", action="store_true")
    pc.add_argument("--timeout", type=int, default=7200)
    pc.set_defaults(handler=_cmd_champions)

    # ── sync (was champions-sync) ──
    pcs = sub.add_parser("sync", help="手动同步 ChampionRegistry → FactorRegistry")
    pcs.add_argument("--file", type=str, default=None, help="champions_registry.json 路径")
    pcs.set_defaults(handler=_cmd_champions_sync)

    # ── explore ──
    pex = sub.add_parser("explore", help="GA网格搜索 x 多期OOS验证")
    pex.add_argument("--dry-run", action="store_true")
    pex.add_argument("--parallel", type=int, default=4)
    pex.add_argument("--background", action="store_true")
    pex.add_argument("--timeout", type=int, default=7200)
    pex.set_defaults(handler=_cmd_explore)

    # ── validate (was validate-oos) ──
    pvo = sub.add_parser("validate", help="Walk-forward: 训练->OOS验证挖掘因子")
    pvo.add_argument("--background", action="store_true")
    pvo.add_argument("--timeout", type=int, default=7200)
    pvo.set_defaults(handler=_cmd_validate_oos)

    # ── ensemble ──
    pen = sub.add_parser("ensemble", help="低相关因子组合回测")
    pen.add_argument("--background", action="store_true")
    pen.add_argument("--timeout", type=int, default=7200)
    pen.set_defaults(handler=_cmd_ensemble)

    # ── ml ──
    pml = sub.add_parser("ml", help="ML因子组合训练 (LightGBM)")
    pml.add_argument("--train-end", type=str)
    pml.add_argument("--test-end", type=str)
    pml.add_argument("--n-estimators", type=int, default=200)
    pml.add_argument("--learning-rate", type=float, default=0.05)
    pml.add_argument("--max-depth", type=int, default=4)
    pml.add_argument("--min-samples-leaf", type=int, default=50)
    pml.add_argument("--backtest", action="store_true", help="训练后对 ML 预测信号执行分档回测")
    pml.add_argument("--background", action="store_true")
    pml.add_argument("--timeout", type=int, default=7200)
    pml.set_defaults(handler=_cmd_ml)

    # ── full (was full-run) ──
    pfull = sub.add_parser("full", help="完整研究管道: weekly->explore->validate->ensemble->ml->report")
    pfull.add_argument("--cache-dir", default="data_cache")
    pfull.add_argument("--start", default=DEFAULT_POOL_START)
    pfull.add_argument("--end", default=DEFAULT_POOL_END)
    pfull.add_argument("--train-end", type=str)
    pfull.add_argument("--test-end", type=str)
    pfull.add_argument("--n-estimators", type=int, default=200)
    pfull.add_argument("--learning-rate", type=float, default=0.05)
    pfull.add_argument("--max-depth", type=int, default=4)
    pfull.add_argument("--min-samples-leaf", type=int, default=50)
    pfull.add_argument("--ignore-errors", action="store_true")
    pfull.add_argument("--background", action="store_true")
    pfull.add_argument("--timeout", type=int, default=7200)
    pfull.set_defaults(handler=_cmd_full_run)

    # ── ga (ga-explore subcommands) ──
    pge = sub.add_parser("ga", help="GA 探索实验管理")
    pge_sub = pge.add_subparsers(dest="ga_action", required=True)

    # ga run
    prun = pge_sub.add_parser("run", help="运行单次 GA 探索")
    prun.add_argument("--name", type=str, default=None)
    prun.add_argument("--start", type=str, required=True)
    prun.add_argument("--end", type=str, required=True)
    prun.add_argument("--factors", type=str, default=None)
    prun.add_argument("--horizon", type=int, default=1)
    prun.add_argument("--pop", type=int, default=80)
    prun.add_argument("--gens", type=int, default=20)
    prun.add_argument("--depth", type=int, default=6)
    prun.add_argument("--symbols", type=int, default=500)
    prun.add_argument("--top-k", type=int, default=5)
    prun.add_argument("--eval-sample-ratio", type=float, default=0.3)
    prun.add_argument("--no-winsorize", action="store_true")
    prun.add_argument("--no-standardize", action="store_true")
    prun.add_argument("--ml-factors", action="store_true")
    prun.add_argument("--factor-coverage", type=float, default=0.5)
    prun.add_argument("--background", action="store_true")
    prun.add_argument("--timeout", type=int, default=7200)
    prun.set_defaults(handler=_cmd_ga_explore_run)

    # ga batch
    pbat = pge_sub.add_parser("batch", help="运行预设批量实验")
    pbat.add_argument("--dry-run", action="store_true")
    pbat.add_argument("--background", action="store_true")
    pbat.add_argument("--timeout", type=int, default=7200)
    pbat.set_defaults(handler=_cmd_ga_explore_batch)

    # ga seeds
    pseed = pge_sub.add_parser("seeds", help="运行种子探索实验")
    pseed.add_argument("--names", type=str, default=None)
    pseed.add_argument("--list", action="store_true")
    pseed.add_argument("--dry-run", action="store_true")
    pseed.add_argument("--pop", type=int, default=150)
    pseed.add_argument("--gens", type=int, default=35)
    pseed.add_argument("--depth", type=int, default=6)
    pseed.add_argument("--symbols", type=int, default=900)
    pseed.add_argument("--horizon", type=int, default=1)
    pseed.add_argument("--top-k", type=int, default=5)
    pseed.add_argument("--eval-sample-ratio", type=float, default=1.0)
    pseed.add_argument("--no-winsorize", action="store_true")
    pseed.add_argument("--no-standardize", action="store_true")
    pseed.add_argument("--background", action="store_true")
    pseed.add_argument("--timeout", type=int, default=7200)
    pseed.set_defaults(handler=_cmd_ga_explore_seeds)

    # ga list
    plst = pge_sub.add_parser("list", help="列出已有探索结果")
    plst.add_argument("--dir", type=str, default=None)
    plst.set_defaults(handler=_cmd_ga_explore_list)

    # ga clear
    pclr = pge_sub.add_parser("clear", help="清空探索结果 JSON")
    pclr.add_argument("--dir", type=str, default=None)
    pclr.set_defaults(handler=_cmd_ga_explore_clear)

    # ga backtest
    pbt = pge_sub.add_parser("backtest", help="IC+Spread评估 GA champion因子")
    pbt.add_argument("--champions-dir", default=None)
    pbt.add_argument("--start", type=str, default="2026-01-05")
    pbt.add_argument("--end", type=str, default="2026-05-08")
    pbt.add_argument("--syms", type=int, default=300)
    pbt.add_argument("--top-k", type=int, default=10)
    pbt.add_argument("--background", action="store_true")
    pbt.add_argument("--timeout", type=int, default=7200)
    pbt.set_defaults(handler=_cmd_ga_explore_backtest)

    # ga vectorbt
    pvt = pge_sub.add_parser("vectorbt", help="Vectorbt全量回测 GA champion因子")
    pvt.add_argument("--champions-dir", default=None)
    pvt.add_argument("--start", type=str, default="2026-01-05")
    pvt.add_argument("--end", type=str, default="2026-05-08")
    pvt.add_argument("--syms", type=int, default=300)
    pvt.add_argument("--top-k", type=int, default=10)
    pvt.add_argument("--quantiles", type=int, default=5)
    pvt.add_argument("--size", type=float, default=1.0)
    pvt.add_argument("--capital", type=float, default=1_000_000.0)
    pvt.add_argument("--direction", type=str, default="long", choices=["long", "short", "long_short"])
    pvt.add_argument("--background", action="store_true")
    pvt.add_argument("--timeout", type=int, default=7200)
    pvt.set_defaults(handler=_cmd_ga_explore_vectorbt)

    # ── discover-groups ──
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
    pdg.add_argument("--factor-dir", type=str, default=None, help="因子目录 (默认 data_cache/factors)")
    pdg.add_argument(
        "--market-dir",
        type=str,
        default=None,
        help="行情目录 (默认 data_cache/market_data/daily/stock_daily)",
    )
    pdg.add_argument("--output", type=str, default=None, help="输出目录 (默认 <TEMP_MINING_DIR>/<run_id>)")
    pdg.add_argument("--json", action="store_true", help="输出 JSON 到 stdout")
    pdg.set_defaults(handler=_cmd_discover_groups)

    # ── lab (alpha-lab subcommands) ──
    plab = sub.add_parser("lab", help="非 ML A+ 因子挖掘与评估: run/eval/list/promote/backtest/report")
    if _register_alpha_lab is not None:
        _register_alpha_lab(plab)
    else:
        plab.set_defaults(handler=lambda args: print("alpha_lab unavailable (ML circular import)."))