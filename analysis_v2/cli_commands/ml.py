"""ML domain — 分数工厂 CLI（build-weights, list-scores, list-weights）。

入口由 cli_commands/__init__.py 动态加载。
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from analysis_v2.core.console import err, out

if TYPE_CHECKING:
    import argparse

logger = logging.getLogger(__name__)


def _cmd_build_weights(args: argparse.Namespace) -> int:
    import pandas as pd  # noqa: PLC0415

    from analysis_v2.ml.build_weights import build_weights  # noqa: PLC0415
    from analysis_v2.ml.contract import (  # noqa: PLC0415
        SCORE_PANEL_DIR,
        load_score_panel,
    )

    score_path = SCORE_PANEL_DIR / f"{args.score}.parquet"
    if not score_path.exists():
        err(f"ScorePanel not found: {score_path}")
        return 1

    score_panel = load_score_panel(args.score)
    out(
        f"Loaded ScorePanel '{args.score}': "
        f"{len(score_panel)} dates x {len(score_panel.columns)} symbols"
    )

    tradable_mask = None
    if args.tradable:
        tradable_mask = pd.read_parquet(args.tradable)
        out(f"Loaded tradable mask: {tradable_mask.shape}")

    close_panel = None
    if args.close:
        close_panel = pd.read_parquet(args.close)
        out(f"Loaded close panel: {close_panel.shape}")

    result = build_weights(
        score_panel,
        tradable_mask=tradable_mask,
        close_panel=close_panel,
        n_stocks=args.n_stocks,
        max_single_weight=args.max_weight,
        max_turnover=args.max_turnover,
        rebalance_freq=args.rebalance_freq,
        stop_loss_threshold=args.stop_loss,
        name=args.out,
    )

    out(
        f"\nWeights built: {result.n_rebalance_dates} rebalance dates, "
        f"{result.n_symbols} symbols"
    )
    out(f"  avg stocks held: {result.stats['avg_stocks_held']:.1f}")
    out(f"  avg max weight:  {result.stats['avg_max_weight']:.3f}")

    if result.path:
        out(f"  exported to: {result.path}")
    else:
        out("  (not exported — pass --out <name> to save)")

    return 0


def _cmd_list_scores(_args: argparse.Namespace) -> int:
    from analysis_v2.ml.contract import SCORE_PANEL_DIR  # noqa: PLC0415

    if not SCORE_PANEL_DIR.exists():
        out("No score panels found.")
        return 0

    files = sorted(SCORE_PANEL_DIR.glob("*.parquet"))
    if not files:
        out("No score panels found.")
        return 0

    out(f"{'Name':<30s} {'Size':>10s}")
    out("-" * 42)
    for f in files:
        size_kb = f.stat().st_size / 1024
        out(f"{f.stem:<30s} {size_kb:>8.1f} KB")
    return 0


def _cmd_list_weights(_args: argparse.Namespace) -> int:
    from analysis_v2.ml.contract import WEIGHTS_DIR  # noqa: PLC0415

    if not WEIGHTS_DIR.exists():
        out("No weights found.")
        return 0

    files = sorted(WEIGHTS_DIR.glob("*.parquet"))
    if not files:
        out("No weights found.")
        return 0

    out(f"{'Name':<30s} {'Size':>10s}")
    out("-" * 42)
    for f in files:
        size_kb = f.stat().st_size / 1024
        out(f"{f.stem:<30s} {size_kb:>8.1f} KB")
    return 0


def register(subparsers: argparse._SubParsersAction) -> None:
    from analysis_v2.cli_commands.ml_cmds import (
        _cmd_inspect,
        _cmd_list,
        _cmd_predict,
        _cmd_promote,
        _cmd_train,
    )

    p = subparsers.add_parser(
        "ml",
        help="因果 ML 训练、推理、模型注册与分数工厂",
    )
    sub = p.add_subparsers(dest="ml_cmd", required=True)

    # ── build-weights ──
    bw = sub.add_parser(
        "build-weights",
        help="ScorePanel → 门控建仓 → Weights（TopNEqualWeight）",
    )
    bw.add_argument("--score", required=True, help="ScorePanel 名称（不含 .parquet）")
    bw.add_argument("--out", default=None, help="输出 Weights 名称（默认不导出）")
    bw.add_argument("--n-stocks", type=int, default=30, help="目标持仓数（默认 30）")
    bw.add_argument(
        "--max-weight", type=float, default=0.05, help="单股上限（默认 0.05）"
    )
    bw.add_argument(
        "--max-turnover", type=float, default=0.30, help="最大换手率（默认 0.30）"
    )
    bw.add_argument(
        "--rebalance-freq", type=int, default=5, help="调仓频率/天（默认 5）"
    )
    bw.add_argument(
        "--stop-loss", type=float, default=None, help="个股止损阈值（如 -0.15）"
    )
    bw.add_argument("--tradable", default=None, help="tradable mask Parquet 路径")
    bw.add_argument(
        "--close", default=None, help="close panel Parquet 路径（止损需要）"
    )
    bw.set_defaults(handler=_cmd_build_weights)

    # ── list-scores ──
    ls = sub.add_parser("list-scores", help="列出已保存的 ScorePanel")
    ls.set_defaults(handler=_cmd_list_scores)

    # ── list-weights ──
    lw = sub.add_parser("list-weights", help="列出已保存的 Weights")
    lw.set_defaults(handler=_cmd_list_weights)

    # ── causal model lifecycle ──
    train = sub.add_parser("train", help="按 JSON 配置训练并生成 OOF")
    train.add_argument("--config", required=True)
    train.set_defaults(handler=_cmd_train)

    predict = sub.add_parser("predict", help="使用已注册模型生成预测因子")
    predict.add_argument("--name", required=True)
    predict.add_argument("--version", default="champion")
    predict.add_argument("--start", default="1900-01-01")
    predict.add_argument("--end", default="2100-01-01")
    predict.add_argument("--as-of", default=None)
    predict.add_argument("--output", default=None)
    predict.add_argument("--publish", action="store_true")
    predict.set_defaults(handler=_cmd_predict)

    promote = sub.add_parser("promote", help="将 candidate 指定为 champion")
    promote.add_argument("--name", required=True)
    promote.add_argument("--version", required=True)
    promote.add_argument("--min-oof-dates", type=int, default=252)
    promote.set_defaults(handler=_cmd_promote)

    listing = sub.add_parser("list", help="列出模型版本")
    listing.add_argument("--name", default=None)
    listing.set_defaults(handler=_cmd_list)

    inspect = sub.add_parser("inspect", help="查看模型 manifest")
    inspect.add_argument("--name", required=True)
    inspect.add_argument("--version", required=True)
    inspect.set_defaults(handler=_cmd_inspect)
