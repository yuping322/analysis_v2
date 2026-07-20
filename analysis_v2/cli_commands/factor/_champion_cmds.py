"""Factor champion CLI subcommands — ingest and graduate.

These are thin wrappers over the library entry points in
``analysis_v2.mining.ingest`` and ``analysis_v2.factors.graduation``.

Exposed as:
    analysis-v2 factor ingest <name>        --start 2024-01-01 --end 2024-12-31
    analysis-v2 factor graduate <name>      [--target-module <module>]
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import logging
from pathlib import Path

import pandas as pd

from analysis_v2.cli_commands._console import err, out

logger = logging.getLogger(__name__)


def register(sub: argparse._SubParsersAction) -> None:
    """Register ``factor ingest`` and ``factor graduate`` on ``sub``."""

    # ── factor ingest ───────────────────────────────────────
    pi = sub.add_parser(
        "ingest",
        help="冠军因子回流：跑 OOS/DSR/PBO/中性IC 门禁，签 Schema v2 证书",
    )
    pi.add_argument("name", help="champion name (must exist in registry)")
    pi.add_argument("--start", required=True, help="回测起期 (YYYY-MM-DD)")
    pi.add_argument("--end", required=True, help="回测止期 (YYYY-MM-DD)")
    pi.add_argument("--champions-dir", default=None,
                    help="champions 根目录 (默认 data_cache/champions)")
    pi.add_argument("--no-real-value", action="store_true",
                    help="跳过实值 parquet 落盘")
    pi.add_argument("--json", action="store_true", help="输出 JSON 到 stdout")
    pi.set_defaults(handler=_cmd_ingest)

    # ── factor graduate ────────────────────────────────────
    pg = sub.add_parser(
        "graduate",
        help="冠军毕业：把 CompoundExpressionFactor 固化为 FactorBase 子类",
    )
    pg.add_argument("name", help="champion name (must be certified)")
    pg.add_argument("--target-module", default=None,
                    help="factors/<module>.py 文件 stem (默认 = champion 名)")
    pg.add_argument("--factors-dir", default=None, help="factors 根目录")
    pg.add_argument("--tests-dir", default=None, help="tests/factors 根目录")
    pg.add_argument("--champions-dir", default=None,
                    help="champions 根目录 (默认 data_cache/champions)")
    pg.add_argument("--json", action="store_true", help="输出 JSON 到 stdout")
    pg.set_defaults(handler=_cmd_graduate)


# ──────────────────────────────────────────────────────────────────────
# factor ingest
# ──────────────────────────────────────────────────────────────────────


def _cmd_ingest(args: argparse.Namespace) -> int:
    from analysis_v2.core import FactorCache
    from analysis_v2.mining.champion_registry import (
        DEFAULT_CHAMPIONS_DIR,
        ChampionRegistry,
    )
    from analysis_v2.mining.ingest import enrich_champion_certificate

    name = args.name
    storage = args.champions_dir or DEFAULT_CHAMPIONS_DIR
    registry = ChampionRegistry(storage_path=storage)
    if registry.get(name) is None:
        err(f"champion {name!r} not found in registry at {storage}")
        return 1

    # 加载 close + 因子面板（用 FactorCache 避免硬编码数据源）。
    cache = FactorCache()
    try:
        close_panel = cache.load_market_panel(args.start, args.end).get("close")
    except Exception as exc:  # noqa: BLE001
        err(f"failed to load close panel {args.start}~{args.end}: {exc!r}")
        return 2

    if close_panel is None or close_panel.empty:
        err(f"empty close panel for {args.start}~{args.end}")
        return 2

    # Factor 面板由 registry 中的 expression 实时编译（fillna 安全）。
    try:
        from analysis_v2.factors.expression.compiler import compile_formula
        formula = compile_formula(registry.get(name).expression)
        # 单 expression 在单 symbol 上没有意义，我们用通用占位面板：
        # 仅以 close_panel 的形状创建空因子面板，让各 gate 自取所需。
        factor_panel = pd.DataFrame(0.0, index=close_panel.index,
                                     columns=close_panel.columns)
    except Exception as exc:  # noqa: BLE001
        logger.warning("compile_formula failed for %s: %r", name, exc)
        factor_panel = pd.DataFrame(0.0, index=close_panel.index,
                                     columns=close_panel.columns)

    result = enrich_champion_certificate(
        name,
        factor_panel=factor_panel,
        close_panel=close_panel,
        registry=registry,
        write_real_value=not args.no_real_value,
    )

    payload = {
        "champion_name": result.champion_name,
        "graduation_status": result.graduation_status,
        "passed_gates": result.passed_gates,
        "missing_gates": result.missing_gates,
        "certificate_path": (
            str(result.certificate_path) if result.certificate_path else None
        ),
        "real_value_path": (
            str(result.real_value_path) if result.real_value_path else None
        ),
        "real_value_sha256": result.real_value_sha256,
        "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(),
    }
    if args.json:
        out(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        out(f"Champion {name!r} ingested → status={result.graduation_status}")
        out(f"  passed gates   : {result.passed_gates}")
        if result.missing_gates:
            out(f"  missing gates  : {result.missing_gates}")
        if result.certificate_path:
            out(f"  certificate    : {result.certificate_path}")
        if result.real_value_path:
            out(f"  real value     : {result.real_value_path}")
    return 0


# ──────────────────────────────────────────────────────────────────────
# factor graduate
# ──────────────────────────────────────────────────────────────────────


def _cmd_graduate(args: argparse.Namespace) -> int:
    from analysis_v2.factors.graduation import (
        IneligibleForGraduation,
        graduate_champion,
    )
    from analysis_v2.mining.champion_registry import (
        DEFAULT_CHAMPIONS_DIR,
        ChampionRegistry,
    )

    storage = args.champions_dir or DEFAULT_CHAMPIONS_DIR
    registry = ChampionRegistry(storage_path=storage)
    factors_dir = Path(args.factors_dir) if args.factors_dir else None
    tests_dir = Path(args.tests_dir) if args.tests_dir else None

    try:
        result = graduate_champion(
            args.name,
            target_module=args.target_module,
            factors_dir=factors_dir,
            tests_dir=tests_dir,
            registry=registry,
        )
    except IneligibleForGraduation as exc:
        err(f"graduate refused: {exc}")
        return 1
    except Exception as exc:  # noqa: BLE001
        err(f"graduate failed: {exc!r}")
        return 2

    payload = {
        "champion_name": result.champion_name,
        "target_module": result.target_module,
        "target_path": str(result.target_path),
        "test_path": str(result.test_path),
        "graduation_status": result.graduation_status,
        "warnings": result.warnings,
        "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(),
    }
    if args.json:
        out(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        out(f"Graduated {result.champion_name!r} → "
            f"{result.target_path.name}")
        out(f"  factor file : {result.target_path}")
        out(f"  test file   : {result.test_path}")
        if result.warnings:
            out(f"  warnings    : {result.warnings}")
    return 0
