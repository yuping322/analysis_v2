"""Factor domain — factor computation, listing, batch, external import, cluster.

Entry point for the `factor` CLI domain. Delegates to sub-modules.
"""

from __future__ import annotations

import argparse
import logging

logger = logging.getLogger(__name__)


def register(subparsers: argparse._SubParsersAction) -> None:
    from analysis_v2.cli_commands.external import register as _register_external
    from analysis_v2.factor_batch.cli import register as _register_batch

    from ._cache_cmds import register_cache as _register_cache
    from ._champion_cmds import register as _register_champion
    from ._compute_cmds import register as _register_compute
    from ._diagnose_cmds import register as _register_diagnose
    from ._eval_cmds import register as _register_eval
    from ._meta_cmds import register as _register_meta
    from ._report_cmds import register as _register_report
    from .stock_cluster import register_cli as _register_cluster

    p = subparsers.add_parser("factor", help="因子管理：计算/清单/批量/外部导入/聚类")
    p.add_argument("--json", action="store_true", help="输出 JSON 格式")
    sub = p.add_subparsers(dest="action", required=True)

    _register_compute(sub)
    _register_eval(sub)
    _register_meta(sub)
    _register_report(sub)
    _register_diagnose(sub)
    _register_champion(sub)
    _register_cache(sub)
    _register_cluster(sub)
    _register_batch(sub)
    _register_external(sub)
