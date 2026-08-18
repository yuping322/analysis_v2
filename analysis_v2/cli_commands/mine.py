"""Mine domain — ML factor training and champion factor ingestion.

Aggregates commands from research.py:
  - ml: ML 因子组合训练 (LightGBM)
  - sync: 手动同步外部 champion JSON（如 qsearch 产出）→ FactorRegistry

GA-based factor mining and the alpha-lab pipeline have been retired from
this repository — factor discovery now happens in the qsearch project.
See docs/design/foundation_consolidation_plan_20260717.md. History is
recoverable from the ``pre-mining-retirement`` git tag.
"""

from __future__ import annotations

import argparse
import logging

logger = logging.getLogger(__name__)


def register(subparsers: argparse._SubParsersAction) -> None:
    from .research import _cmd_champions_sync, _cmd_ml

    p = subparsers.add_parser("mine", help="ML 因子组合训练 / 冠军因子同步")
    p.add_argument("--json", action="store_true", help="输出 JSON 格式")
    sub = p.add_subparsers(dest="action", required=True)

    # ── ml ──
    pml = sub.add_parser("ml", help="ML因子组合训练 (LightGBM)")
    pml.add_argument("--config", type=str, help="新 causal ML TrainingSpec JSON")
    pml.add_argument("--train-end", type=str)
    pml.add_argument("--test-end", type=str)
    pml.add_argument("--n-estimators", type=int, default=200)
    pml.add_argument("--learning-rate", type=float, default=0.05)
    pml.add_argument("--max-depth", type=int, default=4)
    pml.add_argument("--min-samples-leaf", type=int, default=50)
    pml.add_argument(
        "--backtest", action="store_true", help="训练后对 ML 预测信号执行分档回测"
    )
    pml.add_argument("--background", action="store_true")
    pml.add_argument("--timeout", type=int, default=7200)
    pml.set_defaults(handler=_cmd_ml)

    # ── sync (ingest external champion JSON, e.g. from qsearch) ──
    pcs = sub.add_parser("sync", help="手动同步冠军因子 JSON → FactorRegistry")
    pcs.add_argument(
        "--file", type=str, default=None, help="champions_registry.json 路径"
    )
    pcs.set_defaults(handler=_cmd_champions_sync)
