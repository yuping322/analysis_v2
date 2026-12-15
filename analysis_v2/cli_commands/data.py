"""Data domain — data source listing, provider listing, data fetching."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import logging
import os
import signal
import time
import uuid
from datetime import date, datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from analysis_v2.schemas.base import SyncSpec

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
DEFAULT_VALIDATION_OUTPUT_DIR = os.path.join(
    PROJECT_ROOT, "data_cache", "temp", "validation"
)
DEFAULT_QA_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data_cache", "temp", "qa")

from analysis_v2.core.run_context import get_run_context, has_run_context
from analysis_v2.core.store.normalize import normalize_for_storage
from analysis_v2.schemas.factor_schemas import FACTOR_BASE_SCHEMA

logger = logging.getLogger(__name__)


def _get_all_adapter_classes():
    """Discover all available data adapter classes without initializing them."""
    from importlib import import_module

    adapters = {}
    pkg_path = Path(__file__).parent.parent / "data"
    for py_file in pkg_path.glob("*_adapter.py"):
        module_name = py_file.stem
        try:
            mod = import_module(f"analysis_v2.data.{module_name}")
            for attr_name in dir(mod):
                cls = getattr(mod, attr_name, None)
                if (
                    isinstance(cls, type)
                    and cls.__name__.endswith("DataSource")
                    and not cls.__name__.startswith("_")
                    and cls.__name__ != "AbstractDataSource"
                    and hasattr(cls, "get_stock_daily")
                ):
                    adapters[cls.__name__] = cls
        except ImportError:
            pass
    return adapters


def _cmd_list_sources(args: argparse.Namespace) -> int:
    try:
        all_adapters = _get_all_adapter_classes()
        if not all_adapters:
            print("No data adapters found.")
            return 0

        providers = sorted(all_adapters.keys())
        if args.json:
            out = {"adapters": providers}
            print(json.dumps(out, indent=2, ensure_ascii=False))
        else:
            import pandas as pd

            from analysis_v2.core import cli_output
            from analysis_v2.core.cli_utils import _print_table

            cli_output.header(f"Data Adapters ({len(providers)})")
            rows = []
            for name in providers:
                rows.append({"name": name})
            _print_table(pd.DataFrame(rows))
        return 0
    except Exception as e:
        print(f"Error: {e}")
        return 1


def _cmd_list_providers(args: argparse.Namespace) -> int:
    try:
        from analysis_v2.data.provider_registry import discover_methods

        all_adapters = _get_all_adapter_classes()
        if not all_adapters:
            print("No data adapters found.")
            return 0

        if args.json:
            out = {}
            for name, cls in sorted(all_adapters.items()):
                try:
                    instance = cls()
                    methods = discover_methods(instance)
                    out[name] = sorted(methods)
                except Exception as e:
                    out[name] = {"error": str(e)}
            print(json.dumps(out, indent=2, ensure_ascii=False))
        else:
            from analysis_v2.core import cli_output

            cli_output.header("Data Providers & Methods")
            for name, cls in sorted(all_adapters.items()):
                try:
                    instance = cls()
                    methods = discover_methods(instance)
                    print(f"\n  {name}  ({len(methods)} methods)")
                    for m in sorted(methods)[:10]:
                        print(f"    - {m}")
                    if len(methods) > 10:
                        print(f"    ... and {len(methods) - 10} more")
                except Exception as e:
                    print(f"\n  {name}  (failed to load: {e})")
        return 0
    except Exception as e:
        print(f"Error: {e}")
        return 1


def _cmd_method_audit(args: argparse.Namespace) -> int:
    """Adapter 方法实现质量审计：real / notimpl / 静默空壳 + 单源支撑 + md 契约漂移。"""
    from analysis_v2.data_quality.adapter_audit import (
        to_json_result,
        to_table,
    )

    sources = (
        [s.strip() for s in args.sources.split(",") if s.strip()]
        if getattr(args, "sources", None)
        else None
    )
    if sources is None:
        all_adapters = _get_all_adapter_classes()
        sources = sorted(
            name.removesuffix("DataSource").lower() for name in all_adapters
        )
    if getattr(args, "json", False):
        print(json.dumps(to_json_result(sources), indent=2, ensure_ascii=False))
    else:
        print(to_table(sources))
    return 0


def _parse_value(v: str):
    """解析字符串为合适类型"""
    if v is None or v.lower() == "none":
        return None
    if v.lower() == "true":
        return True
    if v.lower() == "false":
        return False
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        pass
    return v


def _cmd_fetch(args: argparse.Namespace) -> int:
    """P6-B1（2026-08-07）：单表/单方法手动 ad-hoc 拉取（旧 DataFetcher 手动
    模式/自动补全模式）已删除——跟 `data sync --tables <table> --symbols
    <symbols> --start <start> --end <end>` 完全重复（`data sync` 现在
    v2 是唯一实现，支持任意子集的 --tables），不需要两套入口。保留
    `--list-tables`（查表名）和 `--test`（测已配置 adapter 的连通性）这
    两个 fetch 本身特有、`sync` 没有覆盖的功能。
    """
    if getattr(args, "list_tables", False):
        from analysis_v2.schemas import TABLES

        tables = sorted(TABLES.list_all().keys())
        print("可用表:")
        for t in tables:
            print(f"  - {t}")
        return 0

    if getattr(args, "test", False):
        return _cmd_test_common(args)

    print(
        "Error: data fetch 的单表拉取功能已迁移到 data sync，用法："
        "analysis-v2 data sync --tables <table> --symbols <symbols> "
        "--start <start> --end <end>（--tables 支持逗号分隔多表）"
    )
    print("data fetch 现在只支持 --list-tables / --test 两个查询类选项")
    return 2


def _cmd_test_common(args: argparse.Namespace) -> int:
    """Run connectivity test for all data adapters."""
    try:
        all_adapters = _get_all_adapter_classes()
        results = []

        for name, cls in sorted(all_adapters.items()):
            status = "unknown"
            error_msg = ""
            try:
                instance = cls()
                if hasattr(instance, "get_stock_daily"):
                    result = instance.get_stock_daily("000001.SZ", count=1)
                    if result is not None and not result.empty:
                        status = "ok"
                    else:
                        status = "empty"
                else:
                    status = "no_stock_daily"
            except Exception as e:
                status = "error"
                error_msg = str(e)

            results.append({"adapter": name, "status": status, "error": error_msg})

        if getattr(args, "json", False):
            print(json.dumps(results, indent=2, ensure_ascii=False))
        else:
            print(f"\nAdapter connectivity test ({len(results)} adapters):")
            for r in results:
                icon = "✓" if r["status"] == "ok" else "✗"
                print(
                    f"  {icon} {r['adapter']}: {r['status']}"
                    + (f" ({r['error']})" if r["error"] else "")
                )

        return 0
    except ImportError as e:
        print(f"Error: data module not available: {e}")
        return 1
    except Exception as e:
        print(f"Test failed: {e}")
        return 1


def _run_quality_impl(**kwargs) -> int:
    """Run quality report from kwargs (for --background support)."""
    try:
        from analysis_v2.data_quality.scoring_core import (
            generate_quality_report,
        )

        report = generate_quality_report(
            samples=kwargs.get("samples", 10),
            output_dir=kwargs.get("output_dir"),
            no_cache=kwargs.get("no_cache", False),
        )
        print(report)
        return 0
    except ImportError:
        print(
            "Error: data_quality module not available. Install with: pip install analysis-v2[quality]"
        )
        return 1
    except Exception as e:
        print(f"Quality check failed: {e}")
        return 1


def _cmd_quality(args: argparse.Namespace) -> int:
    """Five-dimension data quality scorecard."""
    if args.output_dir == DEFAULT_QA_OUTPUT_DIR and has_run_context():
        from analysis_v2.core.config import TEMP_QA_DIR

        args.output_dir = str(get_run_context().output_dir(TEMP_QA_DIR))

    if getattr(args, "background", False):
        from .pipeline import submit_callable

        task_id = submit_callable(
            name="data:quality",
            fn=_run_quality_impl,
            kwargs={
                "samples": args.samples,
                "output_dir": args.output_dir,
                "no_cache": args.no_cache,
            },
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0
    return _run_quality_impl(
        samples=args.samples,
        output_dir=args.output_dir,
        no_cache=args.no_cache,
    )


def _run_validation_impl(**kwargs) -> int:
    """Run validation from kwargs (for --background support)."""
    try:
        from analysis_v2.data_quality.validation import (
            run_validation,
        )

        result = run_validation(
            mode=kwargs.get("mode", "daily"),
            output_dir=kwargs.get("output_dir"),
            no_cache=kwargs.get("no_cache", False),
        )
        print(f"Validation done: {result}")
        return 0
    except ImportError:
        print("Error: data_quality module not available")
        return 1
    except Exception as e:
        print(f"Validation failed: {e}")
        return 1


def _cmd_validate(args: argparse.Namespace) -> int:
    """Scheduled data quality validation."""
    if args.output_dir == DEFAULT_VALIDATION_OUTPUT_DIR and has_run_context():
        from analysis_v2.core.config import TEMP_VALIDATION_DIR

        args.output_dir = str(get_run_context().output_dir(TEMP_VALIDATION_DIR))

    if getattr(args, "background", False):
        from .pipeline import submit_callable

        task_id = submit_callable(
            name="data:validate",
            fn=_run_validation_impl,
            kwargs={
                "mode": args.mode,
                "output_dir": args.output_dir,
                "no_cache": args.no_cache,
            },
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0
    return _run_validation_impl(
        mode=args.mode,
        output_dir=args.output_dir,
        no_cache=args.no_cache,
    )


def _run_compare_impl(**kwargs) -> int:
    """Run multi-source comparison from kwargs (for --background support)."""
    try:
        from analysis_v2.data_quality.compare import (
            compare_sources_cli,
        )

        summaries = compare_sources_cli(
            method=kwargs.get("method", "stock_daily"),
            symbol=kwargs.get("symbol", "000001.SZ"),
            sources=kwargs.get("sources", ""),
            start_date=kwargs.get("start_date", ""),
            end_date=kwargs.get("end_date", ""),
            count=kwargs.get("count"),
            adjust=kwargs.get("adjust", "qfq"),
            output_dir=kwargs.get("output_dir"),
        )
        print(f"Compare done: {len(summaries)} symbols checked")
        return 0
    except ImportError:
        print("Error: data_quality module not available")
        return 1
    except Exception as e:
        print(f"Compare failed: {e}")
        return 1


def _cmd_compare(args: argparse.Namespace) -> int:
    """Multi-source cross-comparison."""
    from analysis_v2.core.field_mapping import normalize_symbol

    if args.output_dir == DEFAULT_QA_OUTPUT_DIR and has_run_context():
        from analysis_v2.core.config import TEMP_COMPARE_DIR

        args.output_dir = str(get_run_context().output_dir(TEMP_COMPARE_DIR))

    _sym = normalize_symbol(args.symbol) if args.symbol else None
    if getattr(args, "background", False):
        from .pipeline import submit_callable

        task_id = submit_callable(
            name="data:compare",
            fn=_run_compare_impl,
            kwargs={
                "method": args.method,
                "symbol": _sym,
                "sources": args.sources,
                "start_date": args.start_date,
                "end_date": args.end_date,
                "count": args.count,
                "adjust": args.adjust,
                "output_dir": args.output_dir,
            },
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0
    return _run_compare_impl(
        method=args.method,
        symbol=_sym,
        sources=args.sources,
        start_date=args.start_date,
        end_date=args.end_date,
        count=args.count,
        adjust=args.adjust,
        output_dir=args.output_dir,
    )


def _run_spot_check_impl(**kwargs) -> int:
    """Run spot check from kwargs (for --background support)."""
    try:
        from analysis_v2.data_quality.spot_check import (
            run_spot_check,
        )

        report = run_spot_check(
            mode=kwargs.get("mode", "quick"),
            date=kwargs.get("date"),
            samples=kwargs.get("samples", 10),
            sources=kwargs.get("sources"),
            output_dir=kwargs.get("output_dir"),
        )
        print(report)
        return 0
    except ImportError:
        print("Error: data_quality module not available")
        return 1
    except Exception as e:
        print(f"Spot check failed: {e}")
        return 1


def _cmd_spot_check(args: argparse.Namespace) -> int:
    """Random spot-check of data quality."""
    if args.output_dir == DEFAULT_QA_OUTPUT_DIR and has_run_context():
        from analysis_v2.core.config import TEMP_QA_DIR

        args.output_dir = str(get_run_context().output_dir(TEMP_QA_DIR))

    if getattr(args, "background", False):
        from .pipeline import submit_callable

        task_id = submit_callable(
            name="data:spot-check",
            fn=_run_spot_check_impl,
            kwargs={
                "mode": args.mode,
                "date": args.date,
                "samples": args.samples,
                "sources": args.sources,
                "output_dir": args.output_dir,
            },
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0
    return _run_spot_check_impl(
        mode=args.mode,
        date=args.date,
        samples=args.samples,
        sources=args.sources,
        output_dir=args.output_dir,
    )


def _cmd_scan_internal(args: argparse.Namespace) -> int:
    """Scan null rates (shared impl for sync and background paths)."""
    try:
        import sys

        from analysis_v2.data_quality.scan import (
            main as scan_main,
        )

        sys.argv = ["scan"]
        if args.table:
            sys.argv.extend(["--table", args.table])
        if args.layer:
            sys.argv.extend(["--layer", args.layer])
        if args.latest_only:
            sys.argv.append("--latest-only")
        if args.json:
            sys.argv.append("--json")
        return scan_main()
    except ImportError:
        print("Error: data_quality module not available")
        return 1
    except Exception as e:
        print(f"Scan failed: {e}")
        return 1


def _run_scan_impl(**kwargs) -> int:
    """Run data scan from kwargs (for --background support)."""
    import argparse

    ns = argparse.Namespace(**kwargs)
    return _cmd_scan_internal(ns)


def _cmd_scan(args: argparse.Namespace) -> int:
    """Scan null rates across all tables or a specific table."""
    if getattr(args, "background", False):
        from .pipeline import submit_callable

        task_id = submit_callable(
            name="data:scan",
            fn=_run_scan_impl,
            kwargs={
                "table": args.table,
                "layer": args.layer,
                "latest_only": args.latest_only,
                "json": getattr(args, "json", False),
            },
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0
    return _cmd_scan_internal(args)


def _cmd_inventory(args: argparse.Namespace) -> int:
    """Cache inventory & health check."""
    from analysis_v2.data_quality.inventory import run_inventory

    timeout = getattr(args, "timeout", 300) or 300
    fmt = getattr(args, "format", None) or (
        "json" if getattr(args, "json", False) else "md"
    )

    _timed_out = False

    def _alarm_handler(_signum: int, _frame: object) -> None:
        nonlocal _timed_out
        _timed_out = True
        raise TimeoutError(f"Inventory scan timed out after {timeout}s")

    old_handler = signal.signal(signal.SIGALRM, _alarm_handler)
    signal.alarm(timeout)
    try:
        output = run_inventory(output_format=fmt)
        signal.alarm(0)
    except TimeoutError:
        if _timed_out:
            print(
                f"Inventory scan timed out after {timeout}s",
                file=__import__("sys").stderr,
            )
            return 1
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)

    out_path = getattr(args, "output", None)
    if out_path:
        Path(out_path).write_text(output, encoding="utf-8")
        print(f"Inventory written to {out_path}")
    else:
        print(output)
    return 0


def _run_availability_impl(**kwargs) -> int:
    """Run availability check from kwargs."""
    from analysis_v2.data_quality.source_check import (
        check_availability,
        to_table,
    )

    result = check_availability()
    print(to_table(result))
    return 0  # 检查本身成功，部分源不可用不是错误


def _cmd_availability(args: argparse.Namespace) -> int:
    """Check all data source availability."""
    from analysis_v2.data_quality.source_check import (
        check_availability,
        to_table,
    )

    result = check_availability()
    if getattr(args, "json", False):
        print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    else:
        print(to_table(result))
    return 0  # 检查本身成功，部分源不可用不是错误


def _cmd_coverage(args: argparse.Namespace) -> int:
    """字段覆盖率检查：对比各表关键字段覆盖率与阈值（原 python -m data_quality.coverage）。"""
    from analysis_v2.data_quality.coverage import ALL_TABLES, check_table

    table_arg = getattr(args, "table", None) or "all"
    if table_arg != "all" and table_arg not in ALL_TABLES:
        print(f"未知表 '{table_arg}'. 可选: {[*ALL_TABLES.keys(), 'all']}")
        return 1
    tables = list(ALL_TABLES.keys()) if table_arg == "all" else [table_arg]

    min_coverage_override = getattr(args, "min_coverage", None)
    json_output = getattr(args, "json", False)
    quiet = getattr(args, "quiet", False)

    results = []
    all_pass = True
    for name in tables:
        path, key_cols, min_cov = ALL_TABLES[name]
        if min_coverage_override is not None:
            min_cov = min_coverage_override
        result = check_table(
            name, path, key_cols, min_cov, verbose=not json_output and not quiet
        )
        results.append(result)
        if result["status"] != "PASS":
            all_pass = False

    if json_output:
        print(json.dumps(results, indent=2, ensure_ascii=False))
    else:
        print(f"\n{'=' * 60}")
        print(f"  OVERALL: {'ALL PASS' if all_pass else 'SOME FAILURES'}")
        print(f"{'=' * 60}")

    return 0 if all_pass else 1


def _git_sha() -> str:
    """返回当前仓库 HEAD 的短 SHA；不可用时返回 'unknown'。"""
    import subprocess

    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
                cwd=os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
            )
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def _send_webhook(level: str, payload: dict[str, Any]) -> dict[str, Any]:
    """发送 sync 结果 webhook；未配置 URL 时静默跳过。

    返回值记录在 manifest 内便于审计：{"sent": bool, "reason": str}
    """
    from analysis_v2.core.config import SYNC_WEBHOOK_LEVEL, SYNC_WEBHOOK_URL

    if not SYNC_WEBHOOK_URL:
        return {"sent": False, "reason": "ANALYSIS_SYNC_WEBHOOK_URL unset"}

    if SYNC_WEBHOOK_LEVEL == "never":
        return {"sent": False, "reason": "SYNC_WEBHOOK_LEVEL=never"}

    is_fail = level == "fail"
    if is_fail and SYNC_WEBHOOK_LEVEL == "always":
        level_to_send = "fail"
    elif not is_fail and SYNC_WEBHOOK_LEVEL == "fail":
        return {"sent": False, "reason": f"level={level} but SYNC_WEBHOOK_LEVEL=fail"}

    import json as _json
    import urllib.error
    import urllib.request

    body = _json.dumps(
        {
            "event": "analysis_v2.data.sync",
            "level": level_to_send,
            "payload": payload,
        },
        ensure_ascii=False,
        default=str,
    ).encode("utf-8")

    req = urllib.request.Request(
        SYNC_WEBHOOK_URL,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            resp.read()
        return {"sent": True, "status": resp.status}
    except urllib.error.URLError as e:
        return {"sent": False, "reason": f"URLError: {e}"}
    except Exception as e:
        return {"sent": False, "reason": f"{type(e).__name__}: {e}"}


def _write_sync_manifest(
    plan_name: str,
    started_at: str,
    finished_at: str,
    duration_sec: float,
    exit_code: int,
    params: dict[str, Any],
    result: dict[str, Any],
) -> Path:
    """写 sync manifest 到 data_cache/temp/audit/sync_<plan>_<ts>.json。

    返回 manifest 路径。失败时只 log，不抛。
    """
    from analysis_v2.core.config import TEMP_AUDIT_DIR

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    uid = uuid.uuid4().hex[:6]
    fname = f"sync_{plan_name}_{ts}_{uid}.json"
    out_path = TEMP_AUDIT_DIR / fname
    out_path.parent.mkdir(parents=True, exist_ok=True)

    webhook_result = _send_webhook(
        level="fail" if exit_code != 0 else "ok",
        payload={
            "plan": plan_name,
            "ok": result.get("ok", 0),
            "fail": result.get("fail", 0),
            "duration_sec": round(duration_sec, 2),
            "exit_code": exit_code,
        },
    )

    manifest = {
        "run_id": fname.removesuffix(".json"),
        "plan": plan_name,
        "started_at": started_at,
        "finished_at": finished_at,
        "duration_sec": round(duration_sec, 2),
        "exit_code": exit_code,
        "ok": result.get("ok", 0),
        "fail": result.get("fail", 0),
        "params": params,
        "git_sha": _git_sha(),
        "stages": result.get("details", {}),
        "post_process": result.get("post_process", {}),
        "webhook": webhook_result,
    }
    try:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, default=str, indent=2)
    except Exception as e:
        logger.warning("Failed to write sync manifest %s: %s", out_path, e)
    return out_path


def _v2_supported_tables(prefer: str | None = None) -> dict[str, str]:
    """`data` 新栈能处理的表名 → 使用的 Source 名字（"tushare"/"akshare"）。

    默认两个源都支持时优先 tushare（跟 P2/P5 已验证过的 `stock_daily`
    保持一致的选源顺序，不是新决策）。不发起任何网络请求。

    `prefer`（2026-08-13 新增，对应 `data sync --source`）：把优先级倒过来，
    让指定的源在两边都支持时胜出。动机是 Tushare 按"单 token 最多 5 个 IP"
    限制，出口 IP 会漂的环境下会对**所有**端点返回"IP数量超限"——此前
    选源写死优先 tushare，这种情况下整个 `data sync` 直接卡死，即使有几张表
    akshare 也能拉。`--source akshare` 就是这条退路。
    指定源不支持的表仍然回落到另一个源（否则会静默少同步一批表）。
    """
    from analysis_v2.data.sources.akshare import supported_tables as ak_supported
    from analysis_v2.data.sources.tushare import supported_tables as ts_supported

    pairs = {"tushare": ts_supported(), "akshare": ak_supported()}
    # 后写入的一方在"两个源都支持"时胜出，所以把偏好的源放最后写。
    winner = prefer if prefer in pairs else "tushare"
    loser = "akshare" if winner == "tushare" else "tushare"

    result: dict[str, str] = {}
    for source_name in (loser, winner):
        for name in sorted(pairs[source_name]):
            result[name] = source_name
    return result


def _resolve_plan_symbols(universe: str | None) -> list[str] | None:
    """把 `SyncSpec.symbols` 的字符串取值解析成真实代码列表。跟 legacy
    `DataDownloader._get_symbols` 的分类完全一致（all/indices/etf_only/
    fund_only/commodity_futures），只是改用 `core/symbols.py::
    get_symbols_for_universe`（零 legacy 依赖，`core` 层既有工具，`data
    sync` 本来就在用它读 stocks/etf/fund universe）。`None` 表示这张表不
    需要按 symbol 迭代（静态/宏观表），原样返回 `None`。
    """
    if universe is None:
        return None
    from analysis_v2.core.symbols import get_symbols_for_universe

    key = {
        "all": "stocks",
        "indices": "indices",
        "etf_only": "etf",
        "fund_only": "fund",
        "commodity_futures": "futures",
    }.get(universe, "stocks")
    return get_symbols_for_universe(key)


def _tables_for_plan(plan_name: str, supported: dict[str, str]) -> dict[str, SyncSpec]:
    """从 `TableDef.sync`（`schemas/base.py::SyncSpec`，零依赖契约层，不
    经过 `_registry.py::AutoRegistry`）按 plan 名筛出表名 → SyncSpec，只保留
    `data/sources/` 实际支持的表。`"all"` 是 daily ∪ bulk（不含
    event），跟 legacy `ALL_PLAN` 语义一致；`"ondemand"` 是 `"event"` 的
    别名（legacy 遗留叫法）。
    """
    from analysis_v2.schemas import _load_all_table_defs

    plan_name = "event" if plan_name == "ondemand" else plan_name
    target_plans = {"daily", "bulk"} if plan_name == "all" else {plan_name}

    result: dict[str, SyncSpec] = {}
    for td in _load_all_table_defs():
        if td.name not in supported:
            continue
        for spec in td.sync:
            if spec.plan in target_plans:
                result[td.name] = spec
                break
    return result


# 本地聚合表：数据不来自 tushare/akshare adapter，而是由本地新闻流水线
# （`data/news/`）在已落盘的 news_raw/news_sentiment_daily 之上做二次聚合
# 算出来的，所以 `_v2_supported_tables()`（按 data/sources/ 的 fetcher 覆盖
# 面统计）里没有它们，走不了 `download_and_write_managed` 那条通用下载路径。
#
# P6-B1 复盘（2026-08-07）：这两张表原本由 `data_download/fetcher.py` 的
# `@register_handler("industry_news_sentiment")`/`("concept_sentiment")` 两个
# **自定义 handler** 负责，删除 fetcher.py 时漏了它们——当时误把 adapter 层
# 的 `get_concept_sentiment()`（确实只是读缓存转发，不是真实数据源）跟
# fetcher 的 handler（真实的聚合计算 + 落盘）当成同一回事。实际上聚合函数
# `aggregate_industry_sentiment`/`compute_concept_heat` 一直健在，只是没人
# 调了，`data sync news` 因此变成空操作。这里按 legacy 的等价语义补回来：
# 跟 legacy 一样在编排层（CLI）做特例，不污染 `data_download/` 引擎的
# "加表/加源不改引擎"不变量。
_LOCAL_AGGREGATE_TABLES: dict[str, str] = {
    "news_sources": "news",
    "news_raw": "news",
    "news_sentiment_daily": "news",
    "industry_news_sentiment": "news",
    "concept_sentiment": "news",
}

_LOCAL_AGGREGATE_ORDER: dict[str, int] = {
    "news_sources": 0,
    "news_raw": 1,
    "news_sentiment_daily": 2,
    "industry_news_sentiment": 3,
    "concept_sentiment": 4,
}


def _run_local_aggregate(table_name: str, date: str, manager: Any) -> int:
    """跑一张本地聚合表并落盘，返回写入行数。

    实现跟 legacy `fetcher.py` 的两个 handler 逐行等价（包括
    industry 要跑 sw_l1/sw_l2 两个层级、异常只 warn 不中断整个 sync）。
    """
    if table_name == "news_sources":
        import json
        from pathlib import Path
        import pandas as pd

        src_file = Path(__file__).resolve().parents[1] / "data" / "news" / "sources.json"
        if not src_file.exists():
            return 0
        payload = json.loads(src_file.read_text(encoding="utf-8"))
        items = payload.get("sources", payload) if isinstance(payload, dict) else payload
        rows = []
        if isinstance(items, list):
            for it in items:
                if isinstance(it, dict):
                    sid = str(it.get("id") or it.get("source_id") or it.get("name") or "").strip()
                    name = str(it.get("name") or sid).strip()
                    if sid:
                        rows.append({"source_id": sid, "name": name, "fetch_date": date})
        elif isinstance(items, dict):
            for sid, val in items.items():
                name = str(val.get("name", sid)) if isinstance(val, dict) else str(val)
                rows.append({"source_id": str(sid), "name": name, "fetch_date": date})
        if not rows:
            return 0
        df = pd.DataFrame(rows).drop_duplicates(subset=["source_id", "fetch_date"], keep="last")
        manager.upsert_write(table_name, df, partition_value=date)
        return len(df)

    if table_name == "news_raw":
        import hashlib
        import pandas as pd

        now_ts = pd.Timestamp.utcnow().tz_localize(None)
        rows = []
        # Fuse local news_flash + stock_announcement for `date`
        for src_table, date_col, src_name in (
            ("news_flash", "pub_date", "news_flash"),
            ("stock_announcement", "announce_date", "stock_announcement"),
        ):
            try:
                part = manager.read(src_table, partition_value=date)
            except Exception:
                part = None
            if part is None or part.empty:
                continue
            for _, r in part.iterrows():
                title = str(r.get("title") or "").strip()
                content = str(r.get("content") or title).strip()
                if not title and not content:
                    continue
                h = hashlib.sha256(f"{date}|{title}|{content[:200]}".encode("utf-8")).hexdigest()[:32]
                rows.append(
                    {
                        "date": date,
                        "content_hash": h,
                        "cluster_id": h[:12],
                        "source_id": str(r.get("source_id") or r.get("symbol") or src_name),
                        "source": str(r.get("source") or src_name),
                        "title": title,
                        "content": content,
                        "url": str(r.get("url") or ""),
                        "pub_ts": pd.Timestamp(date),
                        "first_seen_at": now_ts,
                    }
                )
        if not rows:
            # Free fallback: fetch live Cailian Press telegraphs via AkShare
            try:
                import akshare as ak

                cls_df = ak.stock_info_global_cls()
                if cls_df is not None and not cls_df.empty:
                    for _, r in cls_df.iterrows():
                        title = str(r.get("标题") or "").strip()
                        content = str(r.get("内容") or title).strip()
                        if not title and not content:
                            continue
                        pub_d = str(r.get("发布日期") or date)
                        h = hashlib.sha256(f"{pub_d}|{title}|{content[:200]}".encode("utf-8")).hexdigest()[:32]
                        rows.append(
                            {
                                "date": date,
                                "content_hash": h,
                                "cluster_id": h[:12],
                                "source_id": "cls_global",
                                "source": "akshare_cls",
                                "title": title or content[:60],
                                "content": content,
                                "url": "",
                                "pub_ts": pd.Timestamp(pub_d),
                                "first_seen_at": now_ts,
                            }
                        )
            except Exception:
                pass
        if not rows:
            return 0
        df = pd.DataFrame(rows).drop_duplicates(subset=["content_hash"], keep="last")
        manager.upsert_write(table_name, df, partition_value=date)
        return len(df)

    if table_name == "news_sentiment_daily":
        import pandas as pd
        from analysis_v2.data.news.sentiment_scorer import score_sentiment

        scored_rows = []
        # 1. Stock announcements already carry exact symbol
        try:
            ann = manager.read("stock_announcement", partition_value=date)
        except Exception:
            ann = None
        if ann is not None and not ann.empty and "symbol" in ann.columns:
            for _, r in ann.iterrows():
                sym = str(r.get("symbol") or "").strip().upper()
                title = str(r.get("title") or "").strip()
                if sym and title:
                    scored_rows.append(
                        {"symbol": sym, "score": float(score_sentiment(title)), "source": "stock_announcement"}
                    )
        # 2. Match news_raw / news_flash titles to stock names from stock_basic
        try:
            raw_df = manager.read("news_raw", partition_value=date)
        except Exception:
            raw_df = None
        if raw_df is not None and not raw_df.empty:
            try:
                latest_sb = manager.latest_partition_value("stock_info")
                sb = manager.read("stock_info", partition_value=latest_sb) if latest_sb else manager.read("stock_info")
            except Exception:
                sb = None
            if sb is not None and not sb.empty and {"symbol", "name"}.issubset(sb.columns):
                name_to_sym = {
                    str(n).strip(): str(s).strip().upper()
                    for s, n in zip(sb["symbol"], sb["name"])
                    if isinstance(n, str) and len(n.strip()) >= 2
                }
                for _, r in raw_df.iterrows():
                    text = f"{r.get('title', '')} {str(r.get('content', ''))[:120]}"
                    if not text.strip():
                        continue
                    sc = float(score_sentiment(text))
                    src = str(r.get("source") or "news_raw")
                    for nm, sym in name_to_sym.items():
                        if nm in text:
                            scored_rows.append({"symbol": sym, "score": sc, "source": src})
        if not scored_rows:
            return 0
        sdf = pd.DataFrame(scored_rows)
        grp = sdf.groupby("symbol", as_index=False).agg(
            sentiment_mean=("score", "mean"),
            sentiment_std=("score", "std"),
            news_volume=("score", "count"),
            positive_ratio=("score", lambda x: float((x > 0).mean())),
            source_count=("source", "nunique"),
        )
        grp["sentiment_std"] = grp["sentiment_std"].fillna(0.0)
        mu = float(grp["sentiment_mean"].mean())
        sd = float(grp["sentiment_mean"].std(ddof=0))
        grp["sentiment_zscore"] = (
            (grp["sentiment_mean"] - mu) / sd if sd > 1e-12 else 0.0
        )
        grp["date"] = date
        grp["_source"] = "rule_sentiment_scorer"
        cols = [
            "symbol", "date", "sentiment_mean", "sentiment_std", "news_volume",
            "positive_ratio", "sentiment_zscore", "source_count", "_source",
        ]
        df = grp[cols]
        manager.upsert_write(table_name, df, partition_value=date)
        return len(df)

    if table_name == "industry_news_sentiment":
        from analysis_v2.data.news.sector_aggregator import (
            aggregate_industry_sentiment,
        )

        total = 0
        for level in ("sw_l1", "sw_l2"):
            df = aggregate_industry_sentiment(date=date, level=level)
            if df is not None and not df.empty:
                df = df.copy()
                df["level"] = level
                manager.upsert_write(table_name, df, partition_value=date)
                total += len(df)
        return total

    if table_name == "concept_sentiment":
        from analysis_v2.data.news.concept_extractor import (
            compute_concept_heat,
        )

        df = compute_concept_heat(date=date)
        if df is not None and not df.empty:
            manager.upsert_write(table_name, df, partition_value=date)
            return len(df)
        return 0

    msg = f"未登记的本地聚合表: {table_name}"
    raise ValueError(msg)


def _local_aggregate_for_plan(plan_name: str, tables_arg: str | None) -> list[str]:
    """选出本次 sync 要跑的本地聚合表。`--tables` 显式模式按名字点选，
    plan 模式按 `_LOCAL_AGGREGATE_TABLES` 的 plan 归属选。"""
    if tables_arg:
        if tables_arg.strip().lower() == "all":
            return sorted(_LOCAL_AGGREGATE_TABLES, key=lambda t: (_LOCAL_AGGREGATE_ORDER.get(t, 99), t))
        wanted = {t.strip() for t in tables_arg.split(",") if t.strip()}
        return sorted(wanted & set(_LOCAL_AGGREGATE_TABLES), key=lambda t: (_LOCAL_AGGREGATE_ORDER.get(t, 99), t))
    plan_name = "event" if plan_name == "ondemand" else plan_name
    return sorted(
        (t for t, p in _LOCAL_AGGREGATE_TABLES.items() if p == plan_name or plan_name == "all"),
        key=lambda t: (_LOCAL_AGGREGATE_ORDER.get(t, 99), t),
    )


def _any_sync_spec_for_tables(tables: list[str]) -> dict[str, SyncSpec]:
    """`--tables` 显式模式用：不按 plan 过滤，每张表直接取它自己声明的第
    一个 `SyncSpec`（不论属于哪个 plan）作为 symbols/start/workers/force
    默认值来源——用户既然显式点名了这张表，没理由不用它自己的默认配置，
    跟走 plan 选择这张表时应该拿到同一份默认值。没有声明任何 SyncSpec 的
    表（没有下载计划，只能靠显式 --tables 单独点名）留空，退化成"必须
    显式传 --start"。
    """
    from analysis_v2.schemas import _load_all_table_defs

    wanted = set(tables)
    result: dict[str, SyncSpec] = {}
    for td in _load_all_table_defs():
        if td.name in wanted and td.sync:
            result[td.name] = td.sync[0]
    return result


def _cmd_sync_internal(args: argparse.Namespace) -> int:  # noqa: PLR0911
    """同步数据——`data`/`data_download` 唯一实现（P6-B1 深化，
    2026-08-07：legacy `DataDownloader`/`data_download/fetcher.py` 路径
    已删除，见迁移计划文档"CLI 默认引擎"章节）。产物写到正式的
    `data_cache/market_data/`。

    两种选表方式：
    1. `--tables`（逗号分隔，或 `"all"` 选 `data/sources/` 已覆盖的
       全部表）——显式指定时忽略 `plan`。
    2. `plan` 位置参数（daily/bulk/event/funds/news/static/concepts/all/
       ondemand，默认 all）——从每张表的 `TableDef.sync` 按 plan 名筛选，
       跟 legacy `PLANS` 的表分类完全一致（同一份 `SyncSpec` 声明），只是
       派生方式换成直接读 schemas 契约层，不经过 `AutoRegistry`。每张表
       的 symbols/start/end/workers/force 默认值取自己的 `SyncSpec`，可被
       `--symbols`/`--start`/`--end`/`--workers`/`--force` 整体覆盖。

    `--dry-run` 只打印计划（表/symbols 数/日期范围），不下载。
    """
    supported = _v2_supported_tables(getattr(args, "source", None))

    tables_arg = getattr(args, "tables", None)
    plan_name = getattr(args, "plan", "all") or "all"
    # 本地聚合表（news 系）单独一条路径，见 _LOCAL_AGGREGATE_TABLES 注释
    local_agg_tables = _local_aggregate_for_plan(plan_name, tables_arg)
    table_specs: dict[str, Any] = {}
    if tables_arg:
        if tables_arg.strip().lower() == "all":
            tables = sorted(supported)
        else:
            tables = [
                t.strip()
                for t in tables_arg.split(",")
                if t.strip() and t.strip() not in _LOCAL_AGGREGATE_TABLES
            ]
        unsupported = [t for t in tables if t not in supported]
        if unsupported:
            print(
                f"Error: 不支持以下表（data/sources/ 未覆盖，"
                f"见迁移计划文档 P4 尾巴）：{unsupported}"
            )
            return 1
        table_specs = _any_sync_spec_for_tables(tables)
    else:
        table_specs = _tables_for_plan(plan_name, supported)
        tables = sorted(table_specs)
        if not tables and not local_agg_tables:
            print(f"Error: plan '{plan_name}' 没有匹配到任何已支持的表")
            return 1

    cli_start = getattr(args, "start", None)
    cli_end = getattr(args, "end", None)

    # 2026-08-14：`--start 2026-08-12 --end 2026-08-10` 此前会一路跑完并报
    # "Sync complete: 1 ok, 0 fail"、退出码 0——非法区间被静默接受，用户以为
    # 同步成功了，实际一行都不会写。区间顺序是纯输入校验，在这里拦掉最省事。
    if cli_start and cli_end and cli_start > cli_end:
        print(
            f"Error: --start ({cli_start}) 晚于 --end ({cli_end})，"
            "这个区间是空的，不会同步任何数据。"
        )
        return 1
    cli_symbols_arg = getattr(args, "symbols", None)
    cli_symbols = (
        [s.strip() for s in cli_symbols_arg.split(",") if s.strip()]
        if cli_symbols_arg
        else None
    )
    cli_workers = getattr(args, "workers", None)
    cli_force = bool(getattr(args, "force", False))
    dry_run = bool(getattr(args, "dry_run", False))

    from analysis_v2.core.config import MARKET_DATA_DIR
    from analysis_v2.core.sync_lock import SyncSingleInstance
    from analysis_v2.data import build_production_view, build_view
    from analysis_v2.data.domains.market import (
        MarketDataMixin,
        stock_daily_partition_complete,
    )
    from analysis_v2.data.sources.akshare import AKShareSinaSource
    from analysis_v2.data.sources.tushare import TushareSource
    from analysis_v2.data_download import FetchContext
    from analysis_v2.data_download.production import (
        download_and_write_managed,
    )
    from analysis_v2.schemas import _load_all_table_defs

    all_table_defs = {td.name: td for td in _load_all_table_defs()}

    # 逐表解析 symbols/start/end/workers/force：plan 模式下取该表 SyncSpec
    # 的默认值，--tables 显式模式或没有匹配 SyncSpec 时退化成"全市场 +
    # 必须显式传 --start/--end"（跟 P6-A1 阶段的既有行为一致）。
    per_table_symbols: dict[str, list[str] | None] = {}
    per_table_start: dict[str, str] = {}
    per_table_end: dict[str, str] = {}
    per_table_workers: dict[str, int] = {}
    per_table_force: dict[str, bool] = {}

    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    full_market: list[str] | None = None

    for t in tables:
        spec = table_specs.get(t)
        if cli_symbols is not None:
            per_table_symbols[t] = cli_symbols
        elif spec is not None:
            per_table_symbols[t] = _resolve_plan_symbols(spec.symbols)
        else:
            if full_market is None:
                print(
                    "未传 --symbols/plan 无 SyncSpec，取全市场股票列表（get_stock_list）..."
                )
                full_market = build_production_view().get_stock_list()
                print(f"全市场 symbols 数: {len(full_market)}")
            per_table_symbols[t] = full_market

        start = cli_start or (spec.start if spec is not None else None)
        if not start:
            print(f"Error: 表 {t!r} 没有 plan 默认起始日期，需要显式传 --start")
            return 1
        per_table_start[t] = start
        per_table_end[t] = cli_end or (spec.end if spec is not None else None) or today
        per_table_workers[t] = cli_workers or (spec.workers if spec is not None else 1)
        per_table_force[t] = cli_force or (spec.force if spec is not None else False)

    if dry_run:
        print(
            f"=== Sync plan preview: {plan_name if not tables_arg else 'tables=' + tables_arg} ==="
        )
        for t in tables:
            syms = per_table_symbols[t]
            syms_desc = f"{len(syms)} symbols" if syms is not None else "N/A"
            print(
                f"  {t}: symbols={syms_desc} dates={per_table_start[t]}~"
                f"{per_table_end[t]} workers={per_table_workers[t]} "
                f"force={per_table_force[t]}"
            )
        for t in local_agg_tables:
            print(f"  {t}: 本地聚合（不联网）dates={cli_end or today}")
        print(f"Total: {len(tables) + len(local_agg_tables)} tables")
        return 0

    cmd_repr = f"data sync {plan_name if not tables_arg else tables_arg}"
    guard = SyncSingleInstance(cmd_repr)
    if not guard.acquire():
        return 1

    try:
        started_at = datetime.now(timezone.utc).isoformat()
        t0 = time.time()

        # 本地聚合表也要进 view，否则 `view.manager` 的 table_registry
        # （`build_view` 只登记传入的 TableDef）不认识它们，upsert_write 会失败。
        view = build_view(
            [all_table_defs[t] for t in tables + local_agg_tables],
            base_dir=MARKET_DATA_DIR,
        )
        tushare_source = TushareSource()
        akshare_source = AKShareSinaSource()

        ok_tables: list[str] = []
        failed_tables: list[str] = []

        # Tushare token 探针：只在真的有表要走 Tushare 时跑。
        #
        # 2026-08-14 修：原实现探针失败就 `return 1` 取消整次同步——但
        # `--source akshare` 正是"Tushare 挂了走退路"的逃生口，一次
        # `--tables A,B,...` 里只要有一张表回落到 Tushare（akshare 没实现），
        # 整批（包括十几张 akshare 能跑的表）就全被取消了。实测触发：
        # `--source akshare` 拉 12 张表，只因 money_flow 回落 Tushare 而
        # 全军覆没。
        #
        # 现在只把走 Tushare 的表标记为失败并跳过，其余照跑。fail-fast 的
        # 原意（不要跑出一堆"写入行数: 0"）保留了，代价从"全放弃"降到
        # "放弃真的依赖它的那几张"。全部表都走 Tushare 时行为不变。
        tushare_tables = [t for t in tables if supported[t] == "tushare"]
        if tushare_tables:
            try:
                tushare_source.validate_token()
            except Exception as e:
                print(f"Error: Tushare token 校验失败: {e}")
                print(
                    f"  跳过依赖 Tushare 的 {len(tushare_tables)} 张表: "
                    f"{', '.join(tushare_tables)}"
                )
                failed_tables.extend(tushare_tables)
                tables = [t for t in tables if supported[t] != "tushare"]
                if not tables and not local_agg_tables:
                    print("没有可用的表，取消本次同步。")
                    return 1
                print(f"  继续同步其余 {len(tables)} 张表（akshare）。\n")
        for table_name in tables:
            td = all_table_defs[table_name]
            source = (
                tushare_source if supported[table_name] == "tushare" else akshare_source
            )
            # stock_daily 是唯一有 domain 覆盖（三种复权分别写同一分区）+
            # 专用完整性判断的表，见 data/domains/market.py::
            # fetch_stock_daily/stock_daily_partition_complete。其余表走
            # 默认单次 fetch+write 编排。
            is_stock_daily = table_name == "stock_daily"
            domains = [MarketDataMixin] if is_stock_daily else []
            is_complete = stock_daily_partition_complete if is_stock_daily else None

            ctx = FetchContext(
                start=per_table_start[table_name],
                end=per_table_end[table_name],
                symbols=per_table_symbols[table_name],
            )
            try:
                n = download_and_write_managed(
                    td,
                    source,
                    view.manager,
                    ctx,
                    domains=domains,
                    force=per_table_force[table_name],
                    max_workers=per_table_workers[table_name],
                    is_complete=is_complete,
                )
                print(f"table={table_name} source={source.name} 写入行数: {n}")
                ok_tables.append(table_name)
            except Exception as e:
                failed_tables.append(table_name)
                print(f"table={table_name} 下载失败: {type(e).__name__}: {e}")

        # 本地聚合表（不联网，在已落盘的 news 数据之上二次计算）
        for table_name in local_agg_tables:
            agg_date = cli_end or today
            try:
                n = _run_local_aggregate(table_name, agg_date, view.manager)
                print(f"table={table_name} source=local_aggregate 写入行数: {n}")
                ok_tables.append(table_name)
            except Exception as e:
                failed_tables.append(table_name)
                print(f"table={table_name} 本地聚合失败: {type(e).__name__}: {e}")

        result = {
            "ok": len(ok_tables),
            "fail": len(failed_tables),
            "details": {
                "ok_tables": ok_tables,
                "failed_tables": failed_tables,
            },
        }
        print(f"\nSync complete: {result['ok']} ok, {result['fail']} fail")

        duration = time.time() - t0
        finished_at = datetime.now(timezone.utc).isoformat()
        exit_code = 0 if not failed_tables else 1

        manifest_path = _write_sync_manifest(
            plan_name=plan_name if not tables_arg else "tables:" + tables_arg,
            started_at=started_at,
            finished_at=finished_at,
            duration_sec=duration,
            exit_code=exit_code,
            params={
                "symbols": cli_symbols_arg,
                "start": cli_start,
                "end": cli_end,
                "workers": cli_workers,
                "dry_run": dry_run,
                "background": bool(getattr(args, "background", False)),
                "force": cli_force,
                "tables": tables,
            },
            result=result,
        )
        print(f"Manifest: {manifest_path}")
        return exit_code
    finally:
        guard.release()


def _cmd_event(args: argparse.Namespace) -> int:
    """按需实时拉取事件驱动数据（用 EventLive wrapper）。

    用法:
        analysis-v2 data event --list
        analysis-v2 data event dragon_tiger --date 2026-07-08
        analysis-v2 data event limit_up_pool --date 2026-07-08 --write-cache
        analysis-v2 data event call_auction --symbol 000001.SZ --date 2026-07-08
    """
    from analysis_v2.data.event_live import fetch as event_fetch
    from analysis_v2.data.event_live import supported_tables

    if getattr(args, "list", False):
        print("Supported event tables (按需实时拉取，跳过 daily sync):")
        for t in supported_tables():
            print(f"  - {t}")
        return 0

    table = (args.table or "").strip()
    if not table:
        print("Error: 缺少表名（可用 --list 查看）")
        return 1

    if table not in supported_tables():
        print(f"Error: 未知表 {table!r}。可用 --list 查看支持列表")
        return 1

    date = getattr(args, "date", None)
    if table not in {"fund_portfolio", "industry_daily", "eco_calendar"} and not date:
        print(f"Error: {table} 需要 --date")
        return 1

    kwargs: dict = {}
    for flag, key in [
        ("symbol", "symbol"),
        ("fund_code", "fund_code"),
        ("industry_name", "industry_name"),
        ("country", "country"),
    ]:
        v = getattr(args, flag, None)
        if v:
            kwargs[key] = v

    import traceback as _tb

    try:
        df = event_fetch(
            table,
            date=date,
            write_cache=getattr(args, "write_cache", False),
            **kwargs,
        )
    except (NotImplementedError, ValueError) as e:
        print(f"Error: {e}")
        return 1
    except Exception as e:
        err_type = type(e).__name__
        err_msg = str(e) or "(no message)"
        print(f"Error [{err_type}]: {err_msg}")
        print(
            "Hint: 检查 Tushare/AKShare token 配置（环境变量或 .env）以及网络连通性。"
        )
        import sys

        sys.stderr.write(_tb.format_exc())
        return 1

    if df is None or df.empty:
        print(f"No data for {table} on {date}")
        return 1

    if getattr(args, "json", False):
        print(df.to_json(orient="records", force_ascii=False))
    else:
        print(f"# rows: {len(df)}  (use --json to dump)")
        print(df.to_string())
    return 0


def _run_sync_impl(**kwargs) -> int:
    """Run sync from kwargs (for --background support)."""
    import argparse

    ns = argparse.Namespace(**kwargs)
    return _cmd_sync_internal(ns)


def _cmd_sync(args: argparse.Namespace) -> int:
    """同步数据：daily/bulk/all"""
    if getattr(args, "background", False):
        from .pipeline import submit_callable

        task_id = submit_callable(
            name="data:sync",
            fn=_run_sync_impl,
            kwargs={
                "plan": args.plan,
                "dry_run": args.dry_run,
                "symbols": getattr(args, "symbols", None),
                "start": getattr(args, "start", None),
                "end": getattr(args, "end", None),
                "workers": args.workers,
                "force": getattr(args, "force", None),
                "tables": getattr(args, "tables", None),
            },
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0
    return _cmd_sync_internal(args)


def _cmd_backfill_internal(args: argparse.Namespace) -> int:
    """Backfill missing columns (shared impl for sync and background paths)."""
    import glob
    from pathlib import Path

    import pandas as pd
    import pyarrow.parquet as pq

    cache_dir = Path(args.cache_dir)
    if not cache_dir.exists():
        print(f"Error: cache directory does not exist: {cache_dir}")
        return 1

    # Find all year directories
    year_pattern = str(cache_dir / "*")
    # allowlisted: data backfill 维护性命令，扫描因子缓存目录做列对齐（FactorCache 是只读消费层）
    year_dirs = sorted(glob.glob(year_pattern))
    years = [d for d in year_dirs if Path(d).is_dir() and Path(d).name.isdigit()]

    if not years:
        print(f"No year directories found in {cache_dir}")
        return 1

    print(f"Scanning {len(years)} year directories: {[Path(y).name for y in years]}")

    # Collect all date directories and their column counts
    date_info: list[tuple[str, int]] = []  # (date_str, num_cols)

    for year_dir in years:
        year = Path(year_dir).name
        if args.year and year != args.year:
            continue

        date_pattern = str(cache_dir / year / "*" / "factors.parquet")
        # allowlisted: data backfill 维护性命令，扫描因子缓存目录做列对齐
        parquet_files = glob.glob(date_pattern)

        for pf in parquet_files:
            date_str = Path(pf).parent.name
            try:
                schema = pq.read_schema(pf)
                num_cols = len(schema.names)
                date_info.append((date_str, num_cols))
            except Exception as e:
                print(f"  Warning: failed to read {pf}: {e}")

    if not date_info:
        print("No factor parquet files found")
        return 1

    # Find baseline (date with most columns)
    date_info.sort(key=lambda x: x[1], reverse=True)
    baseline_date, baseline_cols = date_info[0]
    print(f"\nBaseline: {baseline_date} with {baseline_cols} columns")

    # Read baseline columns
    baseline_path = cache_dir / baseline_date[:4] / baseline_date / "factors.parquet"
    try:
        # allowlisted: data backfill 维护性命令，读 baseline 因子文件
        baseline_df = pd.read_parquet(baseline_path)
        base_columns = set(baseline_df.columns) - {"date", "symbol"}
        print(f"Base columns (excluding date/symbol): {len(base_columns)}")
    except Exception as e:
        print(f"Error: failed to read baseline file {baseline_path}: {e}")
        return 1

    # Process each date
    stats = {"processed": 0, "skipped": 0, "filled": 0, "errors": 0}
    filled_cols_total = 0

    for date_str, num_cols in sorted(date_info):
        if date_str == baseline_date:
            stats["skipped"] += 1
            continue

        parquet_path = cache_dir / date_str[:4] / date_str / "factors.parquet"
        try:
            # allowlisted: data backfill 维护性命令，逐日读因子文件并补列
            df = pd.read_parquet(parquet_path)
            existing_cols = set(df.columns) - {"date", "symbol"}
            missing_cols = base_columns - existing_cols

            if not missing_cols:
                stats["skipped"] += 1
                continue

            if args.dry_run:
                print(
                    f"  [DRY RUN] {date_str}: would fill {len(missing_cols)} missing columns"
                )
                stats["processed"] += 1
                stats["filled"] += len(missing_cols)
                continue

            # Add missing columns aligned by symbol
            for col in missing_cols:
                if (
                    col in baseline_df.columns
                    and "symbol" in df.columns
                    and "symbol" in baseline_df.columns
                ):
                    aligned = baseline_df[["symbol", col]].dropna()
                    df = df.merge(
                        aligned, on="symbol", how="left", suffixes=("", "_new")
                    )
                    df[col] = df[col + "_new"].fillna(df[col])
                    df = df.drop(columns=[col + "_new"])

            # Write back
            df = normalize_for_storage(
                df,
                schema=FACTOR_BASE_SCHEMA,
                primary_key=["symbol", "date"],
                preserve_extra=True,
            )
            tmp_path = str(parquet_path) + ".tmp." + uuid.uuid4().hex
            df.to_parquet(tmp_path, index=False)
            os.replace(tmp_path, parquet_path)
            stats["processed"] += 1
            stats["filled"] += len(missing_cols)
            filled_cols_total += len(missing_cols)
            print(f"  {date_str}: filled {len(missing_cols)} columns")

        except Exception as e:
            stats["errors"] += 1
            print(f"  Error processing {date_str}: {e}")

    # Print summary
    print("\n=== Summary ===")
    print(f"  Total dates scanned: {len(date_info)}")
    print(f"  Dates with changes: {stats['processed']}")
    print(f"  Dates skipped (complete): {stats['skipped']}")
    print(f"  Dates with errors: {stats['errors']}")
    print(f"  Total columns filled: {stats['filled']}")

    if args.dry_run:
        print("\n  (dry-run mode: no files were modified)")

    return 0


def _run_backfill_impl(**kwargs) -> int:
    """Run backfill from kwargs (for --background support)."""
    import argparse

    ns = argparse.Namespace(**kwargs)
    return _cmd_backfill_internal(ns)


def _cmd_backfill(args: argparse.Namespace) -> int:
    """Backfill missing columns across factor parquet files."""
    # P6-B1（2026-08-07）：--data 模式（旧 DataFetcher.backfill，强制重拉
    # 某张表 N 年历史）已删除——跟 `data sync --tables <table> --symbols
    # <universe symbols> --start <N years ago> --force` 完全重复，不需要
    # 单独一套实现。
    if getattr(args, "data", False):
        print(
            "Error: data backfill --data 已删除，用 data sync 替代，例如："
            "analysis-v2 data sync --tables <table> --start <N 年前日期> "
            "--force"
        )
        return 2

    # ── Factor mode: backfill factor parquet columns ────────────
    if getattr(args, "background", False):
        from .pipeline import submit_callable

        task_id = submit_callable(
            name="data:backfill",
            fn=_run_backfill_impl,
            kwargs={
                "dry_run": args.dry_run,
                "year": args.year,
                "cache_dir": args.cache_dir,
            },
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0
    return _cmd_backfill_internal(args)


def _run_pit_sample_check(
    manifest: dict,
    start: str,
    end: str,
    sample_size: int,
) -> dict:
    """Sample a handful of factors and run the PIT (point-in-time / no
    lookahead) audit against each, attaching a summary to the manifest.

    Best-effort: this loads a close-price panel and the sampled factor
    panels, which can fail or be slow in environments without a populated
    data_cache — any failure degrades to a skipped result rather than
    aborting manifest generation (the manifest's core value — the
    coverage listing — must not depend on PIT audit succeeding).
    """
    import random

    from analysis_v2.core.factor_cache import FactorCache
    from analysis_v2.evaluation.statistics.audit import run_pit_audit

    factor_names = list(manifest["factors"].keys())
    if not factor_names:
        return {"status": "skipped", "reason": "no factors in manifest"}

    sample = random.sample(factor_names, min(sample_size, len(factor_names)))
    cache = FactorCache()
    try:
        close_panels = cache.load_market_panel(start, end, columns=["close"])
        close = close_panels.get("close")
        if close is None or close.empty:
            return {"status": "skipped", "reason": "no close panel available"}
    except Exception as exc:
        return {"status": "skipped", "reason": f"close panel load failed: {exc}"}

    results: dict[str, Any] = {}
    for name in sample:
        try:
            factor_panel = cache.get(name, start, end)
            if factor_panel.empty:
                results[name] = {"status": "skipped", "reason": "empty factor panel"}
                continue
            audit = run_pit_audit(factor_panel, close)
            results[name] = audit.to_dict()
        except Exception as exc:
            results[name] = {"status": "error", "reason": str(exc)}

    n_checked = sum(1 for r in results.values() if "pass_gate" in r)
    n_passed = sum(1 for r in results.values() if r.get("pass_gate") is True)
    return {
        "status": "completed",
        "n_sampled": len(sample),
        "n_checked": n_checked,
        "n_passed": n_passed,
        "factors": results,
    }


def _cmd_manifest(args: argparse.Namespace) -> int:
    """Generate a factor coverage manifest (schema-only scan, no data loaded).

    Wraps analysis_v2.api.factor_manifest(). With --out, also writes the
    result to disk (default: data_cache/factors/manifest.json) — this is
    the same underlying scan qsearch's AnalysisCacheReader is expected to
    consume; see docs/reference/factor_file_contract.md.
    """
    from analysis_v2.api import factor_manifest
    from analysis_v2.core.config import FACTOR_CACHE_DIR

    manifest = factor_manifest(args.start, args.end)

    pit_sample = getattr(args, "pit_sample", 0)
    if pit_sample > 0:
        manifest["pit_check"] = _run_pit_sample_check(
            manifest, args.start, args.end, pit_sample
        )

    out_path = args.out
    if out_path is None and not args.no_save:
        out_path = str(Path(FACTOR_CACHE_DIR) / "manifest.json")

    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)

    if getattr(args, "json", False):
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
    else:
        print(f"Factors: {manifest['n_factors']}")
        print(f"Schema version: {manifest['schema_version']}")
        print(f"Generated at: {manifest['generated_at']}")
        if "pit_check" in manifest:
            pc = manifest["pit_check"]
            print(
                f"PIT check: {pc.get('status')} "
                f"({pc.get('n_passed', 0)}/{pc.get('n_checked', 0)} passed)"
                if pc.get("status") == "completed"
                else f"PIT check: {pc.get('status')} ({pc.get('reason', '')})"
            )
        if out_path:
            print(f"Written to: {out_path}")
    return 0


def _cmd_freshness(args: argparse.Namespace) -> int:
    """Check data freshness: report which tables are stale."""
    from datetime import datetime
    from pathlib import Path

    from analysis_v2.schemas import TABLES

    data_dirs = {
        "daily": Path(os.path.join(PROJECT_ROOT, "data_cache", "market_data", "daily")),
        "quarterly": Path(
            os.path.join(PROJECT_ROOT, "data_cache", "market_data", "quarterly")
        ),
        "meta": Path(os.path.join(PROJECT_ROOT, "data_cache", "market_data", "meta")),
        "event": Path(os.path.join(PROJECT_ROOT, "data_cache", "market_data", "event")),
        "snapshot": Path(
            os.path.join(PROJECT_ROOT, "data_cache", "market_data", "snapshot")
        ),
        "none": Path(os.path.join(PROJECT_ROOT, "data_cache", "market_data", "meta")),
    }

    today = datetime.now()
    max_lag_hours = getattr(args, "max_lag_hours", 48)

    stale_tables = []
    ok_tables = []
    no_data_tables = []

    for table_name, schema in sorted(TABLES.list_all().items()):
        layer = getattr(schema, "storage_layer", None)
        if layer is None or layer not in (
            "daily",
            "quarterly",
            "meta",
            "event",
            "snapshot",
        ):
            continue
        base_dir = data_dirs.get(layer if layer in data_dirs else "daily")
        if base_dir is None:
            continue
        table_dir = base_dir / table_name
        if not table_dir.exists():
            no_data_tables.append(table_name)
            continue
        partitions = sorted(
            [d.name for d in table_dir.iterdir() if d.name.startswith("date=")]
        )
        if not partitions:
            no_data_tables.append(table_name)
            continue
        latest_str = partitions[-1].replace("date=", "")
        try:
            latest_dt = datetime.strptime(latest_str, "%Y-%m-%d")
        except ValueError:
            continue
        lag_hours = (today - latest_dt).total_seconds() / 3600
        n_partitions = len(partitions)
        oldest_str = partitions[0].replace("date=", "")
        freq = getattr(schema, "frequency", "daily")

        if lag_hours > max_lag_hours:
            stale_tables.append(
                {
                    "table": table_name,
                    "latest": latest_str,
                    "lag_hours": lag_hours,
                    "partitions": n_partitions,
                    "oldest": oldest_str,
                    "frequency": freq,
                }
            )
        else:
            ok_tables.append(
                {
                    "table": table_name,
                    "latest": latest_str,
                    "partitions": n_partitions,
                    "oldest": oldest_str,
                    "frequency": freq,
                }
            )

    if getattr(args, "json", False):
        import json

        print(
            json.dumps(
                {
                    "stale": stale_tables,
                    "ok": ok_tables,
                    "no_data": no_data_tables,
                    "total_tables": len(TABLES.list_all()),
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 1 if stale_tables else 0

    from analysis_v2.core.cli_output import header

    header(f"Data Freshness Report ({today.strftime('%Y-%m-%d %H:%M')})")
    print(f"  Max allowed lag: {max_lag_hours:.0f}h ({max_lag_hours / 24:.0f}d)")
    print(f"  Registered tables: {len(TABLES.list_all())}")
    print(f"  Tables with data:  {len(ok_tables) + len(stale_tables)}")
    print(f"  No data dir:       {len(no_data_tables)}")
    print()

    if stale_tables:
        header(f"STALE TABLES ({len(stale_tables)})")
        for t in stale_tables:
            lag_h = t["lag_hours"]
            lag_str = f"{lag_h:.0f}h" if lag_h < 168 else f"{lag_h / 24:.0f}d"
            print(
                f"  ! {t['table']:30s} latest={t['latest']}  lag={lag_str:>6s}  parts={t['partitions']:4d}  freq={t['frequency']}"
            )
        print()

    if no_data_tables:
        header(f"NO DATA ({len(no_data_tables)})")
        for t in sorted(no_data_tables):
            print(f"    {t}")
        print()

    header("SUMMARY")
    print(f"  OK:     {len(ok_tables)} tables")
    print(f"  STALE:  {len(stale_tables)} tables")
    print(f"  EMPTY:  {len(no_data_tables)} tables")
    print()
    if stale_tables:
        print("  Recommendation: run 'analysis-v2 data sync daily' to fix stale tables")
    else:
        print("  All tables are fresh.")

    return 1 if stale_tables else 0


def _cmd_refresh_symbols(args: argparse.Namespace) -> int:
    """刷新 all_symbols.txt：从数据源拉取全市场上市股票列表。

    防误写保护：新列表比现有列表缩水 20% 以上时拒绝（--force 跳过）；
    写入前将旧文件备份为 all_symbols.txt.bak。

    P6 硬骨头替代方案（2026-08-06）：`get_stock_list` 是声明成
    `OperationDef` 的没有本地表意义的方法——`View` 对这类方法走真正的实时
    拉取（`data/sources/live_operations.py::NewStackLiveOperations.
    _get_stock_list` → `TushareSource.fetch_stock_list`），因此可以安全
    切到 `build_production_view()`。（P5 期间这里保留 `AutoDataSource` 是
    因为 `data/domains/unimplemented.py` 当时把 `get_stock_list` 错误
    分类成"从未实现过"、给了个 `NotImplementedError` 占位，切了会导致
    这条刷新命令永远失败——该分类错误已在 P6 修复，见 `unimplemented.py`
    的更新说明。）
    """
    from analysis_v2.core.config import ALL_SYMBOLS_FILE
    from analysis_v2.data import _ensure_initialized, build_production_view

    _ensure_initialized()
    ds = build_production_view()
    try:
        symbols = sorted(set(ds.get_stock_list() or []))
    except Exception as e:
        print(f"Error: get_stock_list failed: {e}")
        return 1
    if not symbols:
        print("Error: 数据源未返回股票列表（tushare 需要有效 token）")
        return 1

    old_symbols: list[str] = []
    if ALL_SYMBOLS_FILE.exists():
        old_symbols = [
            s.strip()
            for s in ALL_SYMBOLS_FILE.read_text().splitlines()
            if s.strip() and not s.startswith("#")
        ]

    added = sorted(set(symbols) - set(old_symbols))
    removed = sorted(set(old_symbols) - set(symbols))

    if (
        old_symbols
        and len(symbols) < 0.8 * len(old_symbols)
        and not getattr(args, "force", False)
    ):
        print(
            f"Refused: 新列表 {len(symbols)} 只 < 现有 {len(old_symbols)} 只的 80%，"
            "疑似数据源异常；确认无误请加 --force"
        )
        return 1

    print(f"当前: {len(old_symbols)} 只, 最新: {len(symbols)} 只")
    print(
        f"  新增 {len(added)}: {', '.join(added[:10])}{' ...' if len(added) > 10 else ''}"
    )
    print(
        f"  移除 {len(removed)}: {', '.join(removed[:10])}{' ...' if len(removed) > 10 else ''}"
    )

    if getattr(args, "dry_run", False):
        print("(dry-run: 未写入)")
        return 0

    if old_symbols:
        backup = ALL_SYMBOLS_FILE.with_name(ALL_SYMBOLS_FILE.name + ".bak")
        backup.write_text("\n".join(old_symbols) + "\n")
        print(f"旧列表已备份: {backup}")
    ALL_SYMBOLS_FILE.write_text("\n".join(symbols) + "\n")
    print(f"已写入 {ALL_SYMBOLS_FILE} ({len(symbols)} 只)")
    return 0


# ── pool (moved from cli_commands/pool.py) ──────────────────────────


def _cmd_pool(args: argparse.Namespace) -> int:
    from analysis_v2.core.symbols import get_known_pools
    from analysis_v2.data.stock_pools import get_stock_pool

    pool = args.pool_name.upper()
    if pool not in get_known_pools():
        known = ", ".join(get_known_pools())
        print(f"Unknown pool '{args.pool_name}'. Known pools: {known}")
        return 1

    date_str = args.date or date.today().isoformat()
    symbols = get_stock_pool(pool, date=date_str)
    from analysis_v2.core import cli_output

    cli_output.header(f"Stock Pool: {pool}")
    cli_output.summary({"pool": pool, "date": date_str, "symbols": len(symbols)})
    print()
    for i in range(0, len(symbols), 8):
        print("  " + "  ".join(symbols[i : i + 8]))
    print(f"\n  Total: {len(symbols)} symbols")
    return 0


def _cmd_refresh_symbols(args: argparse.Namespace) -> int:
    """Refresh all_symbols.txt from stock_info parquet table.

    Reads the latest stock_info snapshot and writes sorted
    unique symbols to ALL_SYMBOLS_FILE.
    """
    import pandas as pd

    from analysis_v2.core.config import ALL_SYMBOLS_FILE, MARKET_DATA_DIR

    sym_dir = MARKET_DATA_DIR / "meta" / "stock_info"
    if not sym_dir.exists():
        print(f"ERROR: stock_info directory not found: {sym_dir}")
        return 1

    parquet_files = list(sym_dir.rglob("*.parquet"))
    if not parquet_files:
        print(f"ERROR: no parquet files found in {sym_dir}")
        return 1

    # allowlisted: data refresh-symbols 维护性命令，读 stock_info 快照（meta 分区，非 FactorCache 范围）
    df = pd.concat([pd.read_parquet(p) for p in parquet_files], ignore_index=True)
    if "symbol" not in df.columns:
        print("ERROR: stock_info parquet files have no 'symbol' column")
        return 1

    symbols = sorted(df["symbol"].dropna().unique().tolist())
    lines = (
        ["# Auto-generated by analysis-v2 data refresh-symbols", "# DO NOT EDIT -- run 'analysis-v2 data refresh-symbols' to regenerate", *symbols, ""]
    )
    ALL_SYMBOLS_FILE.write_text(chr(10).join(lines))
    print(f"Wrote {len(symbols)} symbols to {ALL_SYMBOLS_FILE}")
    print(f"  Sources: {len(parquet_files)} parquet files from {sym_dir}")
    return 0


def _cmd_fix(args: argparse.Namespace) -> int:
    """Fix data schema drift: normalize types, fill missing columns, unify dates.

    Scans all partitions of registered tables and rewrites any partition
    whose Parquet schema diverges from the canonical CacheTable schema.
    Fixes:
    - large_string → string (cross-partition schema consistency)
    - null → string for schema-mandated string columns (e.g. _source)
    - Missing schema columns (auto-added as NA)
    - Date column type unification (timestamp[*] → date32)
    """
    import time as _time

    import pyarrow.parquet as pq

    from analysis_v2.core.config import MARKET_DATA_DIR as _MARKET_DATA_DIR
    from analysis_v2.core.store.manager import StoreManager as _StoreManager
    from analysis_v2.schemas import TABLES as _TABLES

    store = _StoreManager(_MARKET_DATA_DIR, table_registry=_TABLES)

    tables_arg = args.table or []
    if tables_arg:
        table_names = [t for t in tables_arg if _TABLES.has(t)]
        missing = [t for t in tables_arg if not _TABLES.has(t)]
        if missing:
            logger.warning("Unknown tables (skipped): %s", missing)
    else:
        table_names = sorted(_TABLES.list_all().keys())

    print(f"Scanning {len(table_names)} table(s) for schema drift...")
    start_t = _time.time()

    total_fixed = 0
    total_skipped = 0
    total_errors = 0

    for tbl in table_names:
        meta = _TABLES.get(tbl)
        pv_list = store._partition.list_all_partitions(
            tbl, meta.storage_layer, meta.partition_by
        )
        if not pv_list:
            logger.info("Table '%s': no partitions, skipping", tbl)
            continue

        schema_def = meta.schema
        partition_by = meta.partition_by
        fixed_partitions = []
        skipped_partitions = 0

        for pv in pv_list:
            files = store._partition.list_partition_files(
                tbl, meta.storage_layer, partition_by, pv
            )
            if not files:
                continue

            try:
                pf = pq.ParquetFile(files[0])
            except Exception as exc:
                logger.error(
                    "Table '%s' partition '%s': cannot read parquet: %s", tbl, pv, exc
                )
                total_errors += 1
                continue

            col_set = set(pf.schema_arrow.names)
            col_types = {}
            for i in range(len(pf.schema_arrow)):
                col_types[pf.schema_arrow.field(i).name] = str(
                    pf.schema_arrow.field(i).type
                )

            missing_cols = [c for c in schema_def if c not in col_set]
            type_drift = []
            for c in schema_def:
                ctype = col_types.get(c)
                if ctype is None:
                    continue
                expected = "string" if schema_def[c] == "string" else None
                is_dict = "dictionary" in ctype
                if expected and ctype == "null":
                    type_drift.append((c, "null", "string"))
                elif "large_string" in ctype and expected == "string":
                    type_drift.append((c, ctype, "string"))
                elif ctype.startswith("timestamp") and expected == "date":
                    type_drift.append((c, ctype, "date32"))
                elif is_dict and expected == "string":
                    type_drift.append((c, ctype, "string"))
                elif is_dict and expected == "date":
                    type_drift.append((c, ctype, "date32"))

            if not missing_cols and not type_drift:
                skipped_partitions += 1
                continue

            for c, old, new in type_drift:
                logger.info(
                    "Table '%s' partition '%s': type drift %s: %s->%s",
                    tbl,
                    pv,
                    c,
                    old,
                    new,
                )
            if missing_cols:
                logger.info(
                    "Table '%s' partition '%s': missing cols: %s", tbl, pv, missing_cols
                )

            fixed_partitions.append(pv)

            if not args.dry_run:
                try:
                    df = store.read(tbl, where={partition_by: pv})
                    if df.empty:
                        logger.warning(
                            "Table '%s' partition '%s': empty after read, skipping",
                            tbl,
                            pv,
                        )
                        skipped_partitions += 1
                        continue

                    store._writer.write(
                        table=tbl,
                        storage_layer=meta.storage_layer,
                        data=df,
                        partition_by=partition_by,
                        partition_value=pv,
                        schema=schema_def,
                        primary_key=meta.primary_key,
                        preserve_extra=True,
                        skip_validation=True,
                    )
                except Exception as exc:
                    logger.error(
                        "Table '%s' partition '%s': fix failed: %s", tbl, pv, exc
                    )
                    total_errors += 1

        if fixed_partitions:
            label = "would fix" if args.dry_run else "fixed"
            print(f"  {tbl}: {label} {len(fixed_partitions)}/{len(pv_list)} partitions")
            total_fixed += len(fixed_partitions)
        elif not args.quiet:
            print(f"  {tbl}: {len(pv_list)} partitions, all clean")
        total_skipped += skipped_partitions

    elapsed = _time.time() - start_t
    suffix = " (dry-run)" if args.dry_run else ""
    print(
        f"\nDone: {total_fixed} would-fix, {total_skipped} skipped, {total_errors} errors in {elapsed:.1f}s{suffix}"
    )
    return 0 if total_errors == 0 else 2


# ── meta describe：一张表的 schema / 读实现 / 各源 fetcher / 同步计划 ──────
#
# 2026-09-02 新增，见
# docs/design/table_contract_dispatch_consolidation_20260902.md Step 4。
# 这是"一处看完一张表"这个诉求的落地方式：不是把代码搬到一起（那会破坏
# schemas/ 的零依赖分层，见同一份设计文档 §2 C1），而是运行时反查已有的
# TableDef/domains 覆盖/source fetcher 三份注册表——纯反射，不引入任何新
# 数据源，输出不会因为忘记同步文档而腐烂。


def _describe_contract_module(table_name: str) -> str | None:
    """反查这张表的 TableDef 定义在 `schemas/contracts/` 的哪个文件里。"""
    import importlib
    import pkgutil

    from analysis_v2.schemas import contracts

    for _, module_name, _ in pkgutil.iter_modules(contracts.__path__):
        module = importlib.import_module(f"{contracts.__name__}.{module_name}")
        for td in getattr(module, "TABLES", []):
            if td.name == table_name:
                return f"contracts/{module_name}.py"
    return None


def _describe_source_location(fn: Any) -> str:
    """反射拿到一个（可能是 staticmethod 的）函数定义在源码里的 file:line。"""
    import inspect

    target = fn.__func__ if isinstance(fn, staticmethod) else fn
    try:
        file = inspect.getsourcefile(target)
        _, lineno = inspect.getsourcelines(target)
    except (TypeError, OSError):
        return "<无法定位>"
    if file is None:
        return "<无法定位>"
    rel = os.path.relpath(file, PROJECT_ROOT)
    return f"{rel}:{lineno}"


def _describe_read_methods(td: Any, overrides: dict[str, Any]) -> list[tuple[str, str]]:
    """这张表所有能触发读取的方法名，逐个报告是 domains 覆盖还是默认实现。"""
    from analysis_v2.schemas.base import resolve_provider_method

    names = [f"get_{td.name}"]
    pm = resolve_provider_method(td)
    if pm and pm not in names:
        names.append(pm)
    for alias in td.aliases:
        alias_name = f"get_{alias}"
        if alias_name not in names:
            names.append(alias_name)

    default_impl = {
        "live": "mixin.py::_live_reader",
        "live_cached": "mixin.py::_live_cached_reader",
    }.get(td.access, "mixin.py::_default_reader")

    lines: list[tuple[str, str]] = []
    for name in names:
        override = overrides.get(name)
        if override is not None:
            loc = _describe_source_location(override)
            lines.append((f"view.{name}(...)", f"{loc}   [domains 覆盖]"))
        else:
            lines.append((f"view.{name}(...)", f"{default_impl}   [默认实现]"))
    return lines


def _describe_fetch_overrides() -> dict[str, Any]:
    """`domains/` 里 `fetch_<table>` 静态方法的名字 → 函数，供 describe 展示
    用（与 `data_download/engine.py::download_and_write` 消费的是同一批
    方法，但那边是运行时按需线性扫描，这里一次性收集全部用于展示）。

    通过公开基类 `DomainMixin`（`analysis_v2.data` 根导出）的
    `__subclasses__()` 反射拿到全部 11 个 domain mixin 类，不 import
    `data.production.ALL_MIXINS`——`import analysis_v2.data` 这条根导入
    本身已经间接 import 了 `.production` 及其引用的全部 11 个 domains
    模块（见 `data/__init__.py:105` 的 `from .production import
    build_production_view`），子类在模块加载时就已完成注册，不需要额外的
    深层 import（见 tests/test_architecture.py::test_cli_deep_imports_frozen）。
    """
    from analysis_v2.data import DomainMixin

    return {
        name: fn
        for cls in DomainMixin.__subclasses__()
        for name, fn in cls.__dict__.items()
        if name.startswith("fetch_")
    }


def _describe_fetch_section(td: Any) -> list[str]:
    """这张表在 domains/（写编排覆盖）和各 source（tushare/akshare）里的
    下载实现分别在哪；`sync=()` 或没有任何 fetcher 时如实说明。"""
    lines: list[str] = []

    fetch_override = _describe_fetch_overrides().get(f"fetch_{td.name}")
    if fetch_override is not None:
        loc = _describe_source_location(fetch_override)
        lines.append(f"  domains 写编排   {loc}   fetch_{td.name}")

    if td.source != "remote":
        lines.append(
            f"  本地派生         source={td.source!r}（非远端拉取，不查 source fetcher）"
        )
        return lines

    if not td.sync:
        lines.append("  (无 sync 计划——不在批量下载范围内)")

    # `data.sources.akshare`/`data.sources.tushare` 已经是
    # `_CLI_DEEP_IMPORT_BASELINE`（tests/test_architecture.py）里冻结的既有
    # 深层 import——CLI 其它命令（--list-tables/--test 等）早就直接 import
    # 这两个具体模块，这里沿用同样的路径，不新增违规。用 `import ... as`
    # 整模块导入（而不是 `from ... import _DOMAIN_FETCHERS as ...`）单纯是
    # 为了不把两个模块同名的 `_DOMAIN_FETCHERS` 常量重命名成非常量风格的
    # 名字（ruff N811）。
    import analysis_v2.data.sources.akshare as _akshare_source
    import analysis_v2.data.sources.tushare as _tushare_source

    for src_name, domain_fetchers, special, fetch_method in (
        (
            "tushare",
            _tushare_source._DOMAIN_FETCHERS,
            _tushare_source._SPECIAL_CASED_TABLES,
            _tushare_source.TushareSource.fetch,
        ),
        (
            "akshare",
            _akshare_source._DOMAIN_FETCHERS,
            _akshare_source._STOCK_DAILY_SPECIAL_TABLES,
            _akshare_source.AKShareSinaSource.fetch,
        ),
    ):
        fetcher = domain_fetchers.get(td.name)
        if fetcher is not None:
            loc = _describe_source_location(fetcher)
            lines.append(f"  {src_name:8s} {loc}")
        elif td.name in special:
            loc = _describe_source_location(fetch_method)
            lines.append(
                f"  {src_name:8s} {loc}   fetch() 内特判分支（不经 _DOMAIN_FETCHERS 分发）"
            )
        else:
            lines.append(f"  {src_name:8s} （无）")
    return lines


def _cmd_meta_describe(args: argparse.Namespace) -> int:
    """`analysis-v2 data meta describe <table>`：一处看完一张表——
    schema/主键/分区、读实现在哪、各源下载实现在哪、同步计划。

    只用 `analysis_v2.data` 根导出的 `build_production_view()` 装配一个
    真实 View，直接读它已经算好的 `_table_defs`/`_overrides`——不重新实现
    一遍 `View` 内部的摊平逻辑，也不需要 `data.mixin`/`data.production` 的
    深层 import（见 tests/test_architecture.py::test_cli_deep_imports_frozen）。
    """
    from analysis_v2.data import build_production_view

    view = build_production_view()
    table_defs = view._table_defs
    td = table_defs.get(args.table)
    if td is None:
        candidates = sorted(n for n in table_defs if args.table in n)
        print(f"未知表：{args.table!r}")
        if candidates:
            print(f"相似的表名：{', '.join(candidates[:10])}")
        return 1

    overrides = view._overrides
    contract_module = _describe_contract_module(td.name) or "<未找到>"

    if getattr(args, "json", False):
        payload = {
            "name": td.name,
            "contract_module": contract_module,
            "primary_key": list(td.primary_key),
            "partition_by": td.partition_by,
            "storage_entity_col": td.storage_entity_col,
            "access": td.access,
            "source": td.source,
            "custom_storage": td.custom_storage,
            "fill_missing_ohlc_derived": td.fill_missing_ohlc_derived,
            "read_methods": _describe_read_methods(td, overrides),
            "fetch": _describe_fetch_section(td),
            "sync": [
                {
                    "plan": s.plan,
                    "stage": s.stage,
                    "symbols": s.symbols,
                    "workers": s.workers,
                }
                for s in td.sync
            ],
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    print(f"表 {td.name}                     {contract_module}")
    print(f"  主键      {', '.join(td.primary_key)}")
    print(f"  分区      {td.partition_by}            实体列 {td.storage_entity_col}")
    print(f"  access    {td.access}           来源 {td.source}")
    declared = []
    if td.fill_missing_ohlc_derived:
        declared.append("fill_missing_ohlc_derived=True")
    if td.custom_storage:
        declared.append("custom_storage=True")
    if declared:
        print(f"  声明      {', '.join(declared)}")

    print("\n读")
    for label, detail in _describe_read_methods(td, overrides):
        print(f"  {label:32s} {detail}")

    print("\n下载")
    for line in _describe_fetch_section(td):
        print(line)

    if td.sync:
        print("\n同步计划")
        for s in td.sync:
            print(
                f"  {s.plan}  stage={s.stage}  symbols={s.symbols}  workers={s.workers}"
            )

    return 0


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "data",
        help="数据相关命令：[meta] 发现 | [fetch] 拉数 | [sync] 同步 | [qa] 质量",
    )
    p.add_argument("--json", action="store_true", help="输出 JSON 格式")
    sub = p.add_subparsers(dest="action", required=True)

    # ── meta (discovery) ────────────────────────────────────────
    pm = sub.add_parser("meta", help="发现：列出数据源/方法")
    pm.add_argument("--json", action="store_true", help="输出 JSON 格式")
    pm_sub = pm.add_subparsers(dest="meta_action")

    def _cmd_meta(args: argparse.Namespace) -> int:
        _cmd_list_sources(args)
        print()
        _cmd_list_providers(args)
        return 0

    pm.set_defaults(handler=_cmd_meta)

    pl = pm_sub.add_parser("list-sources", help="列出所有可用数据适配器")
    pl.set_defaults(handler=_cmd_list_sources)

    pp = pm_sub.add_parser("list-providers", help="列出各数据适配器提供的方法")
    pp.set_defaults(handler=_cmd_list_providers)

    pma = pm_sub.add_parser(
        "method-audit",
        help="方法实现质量审计：real/notimpl/静默空壳 + 单源支撑 + md 契约漂移",
    )
    pma.add_argument(
        "--sources", type=str, default=None, help="逗号分隔的源名（默认全部）"
    )
    pma.add_argument("--json", action="store_true", help="输出 JSON 格式")
    pma.set_defaults(handler=_cmd_method_audit)

    pmd = pm_sub.add_parser(
        "describe",
        help="一处看完一张表：schema/主键/分区 + 读实现在哪 + 各源下载实现"
        "在哪 + 同步计划",
    )
    pmd.add_argument("table", help="TableDef.name，如 stock_daily")
    pmd.add_argument("--json", action="store_true", help="输出 JSON 格式")
    pmd.set_defaults(handler=_cmd_meta_describe)

    # ── fetch ────────────────────────────────────────────────────
    # P6-B1（2026-08-07）：单表手动拉取/自动补全/后台提交已删除，见
    # _cmd_fetch docstring——功能并入 data sync --tables。只保留
    # --list-tables/--test 两个查询类选项。
    pf = sub.add_parser(
        "fetch", help="查表名 / 测试数据源连通性（拉取数据请用 data sync）"
    )
    pf.add_argument("--json", action="store_true", help="输出 JSON 格式（配合 --test）")
    pf.add_argument(
        "--test", action="store_true", help="测试所有适配器连通性（无需其他参数）"
    )
    pf.add_argument("--list-tables", action="store_true", help="列出所有可用表并退出")
    pf.set_defaults(handler=_cmd_fetch)

    # ── event ─────────────────────────────────────────────────────
    pe = sub.add_parser(
        "event",
        help="按需实时拉取事件驱动数据（不依赖本地缓存，不写 daily sync）",
    )
    pe.add_argument("table", type=str, nargs="?", help="表名（见 --list）")
    pe.add_argument("--date", type=str, help="日期 YYYY-MM-DD")
    pe.add_argument(
        "--write-cache",
        action="store_true",
        help="落本地 Parquet 缓存（默认纯内存）",
    )
    pe.add_argument("--symbol", type=str, help="股票代码（call_auction 必需）")
    pe.add_argument("--fund-code", type=str, help="基金代码（fund_portfolio 必需）")
    pe.add_argument("--industry-name", type=str, help="行业名（industry_daily 必需）")
    pe.add_argument("--country", type=str, help="国家（eco_calendar 可选）")
    pe.add_argument("--list", action="store_true", help="列出支持的表名后退出")
    pe.add_argument(
        "--json", action="store_true", help="输出 JSON 格式（默认 dataframe.to_string）"
    )
    pe.set_defaults(handler=_cmd_event)

    # ── sync ──────────────────────────────────────────────────────
    ps = sub.add_parser(
        "sync", help="同步数据：daily/bulk/event/funds/news/static/concepts/all"
    )
    ps.add_argument(
        "plan",
        nargs="?",
        default="all",
        # event/ondemand 为事件驱动数据，按需拉取（默认不在 daily）
        choices=[
            "daily",
            "bulk",
            "event",
            "funds",
            "news",
            "static",
            "ondemand",
            "all",
            "concepts",
        ],
        help="下载计划（默认 all）",
    )
    ps.add_argument("--dry-run", action="store_true", help="仅预览下载计划")
    ps.add_argument(
        "--workers", type=int, default=None, help="并发数（默认使用计划设定值）"
    )
    ps.add_argument(
        "--symbols",
        type=str,
        default=None,
        help="逗号分隔的股票代码，如 000001.SZ,600519.SH",
    )
    ps.add_argument("--start", type=str, default=None, help="开始日期 YYYY-MM-DD")
    ps.add_argument("--end", type=str, default=None, help="结束日期 YYYY-MM-DD")
    ps.add_argument(
        "--background", action="store_true", help="作为后台任务提交（返回 task_id）"
    )
    ps.add_argument(
        "--timeout", type=int, default=7200, help="后台任务超时秒数（默认 7200）"
    )
    ps.add_argument(
        "--force",
        action="store_true",
        help="强制重拉历史（跳过增量判断；默认走增量跳过，已存在分区不重写）",
    )
    ps.add_argument(
        "--source",
        type=str,
        choices=["tushare", "akshare"],
        default=None,
        help=(
            "两个源都支持某张表时优先用哪个（默认 tushare）。"
            "Tushare 按单 token 最多 5 个 IP 限制，出口 IP 会漂的环境下会对"
            "所有端点返回“IP数量超限”——此时用 --source akshare 走退路。"
            "指定源不支持的表仍回落到另一个源。"
        ),
    )
    ps.add_argument(
        "--tables",
        type=str,
        default=None,
        help=(
            "逗号分隔的表名，仅下载指定表（如 stock_daily,daily_basic），"
            '或 "all" 选 data/sources/ 已支持的全部表；不传时按 plan '
            "位置参数（daily/bulk/...）从各表的 TableDef.sync 派生表清单"
        ),
    )
    ps.set_defaults(handler=_cmd_sync)

    # ── qa (quality) ─────────────────────────────────────────────
    pq = sub.add_parser("qa", help="质量：评分/校验/对比/抽查/扫描")
    pq.add_argument("--json", action="store_true", help="输出 JSON 格式")
    pq.add_argument(
        "--step-timeout",
        type=int,
        default=600,
        help="每个 QA 步骤的超时秒数（默认 600），超时后强制终止该步骤",
    )

    def _run_qa_step_with_timeout(step_name: str, fn, kwargs: dict, timeout: int = 600):
        """在子进程中运行 QA 步骤，超时可真正 kill。

        使用 os.fork()：子进程执行步骤，父进程监控。
        超时后父进程 SIGTERM → SIGKILL 子进程，然后继续下一步。

        返回 (exit_code, output_text, timed_out)。
        """
        import json
        import tempfile

        # 临时文件用于子进程 → 父进程传递结果（避免 pipe 缓冲区限制）
        tmp = tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".json")
        tmp.close()
        tmp_path = tmp.name

        child_pid = os.fork()
        if child_pid == 0:
            # 子进程：执行 QA 步骤
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    ec = fn(**kwargs)
                result = {"exit_code": ec, "output": buf.getvalue(), "timed_out": False}
            except Exception as e:
                result = {
                    "exit_code": 1,
                    "output": f"{type(e).__name__}: {e}",
                    "timed_out": False,
                }
            with open(tmp_path, "w") as f:
                json.dump(result, f)
            os._exit(0)

        # 父进程：等待子进程，超时则 kill
        deadline = time.monotonic() + timeout
        child_done = False
        while time.monotonic() < deadline:
            pid, _ = os.waitpid(child_pid, os.WNOHANG)
            if pid == child_pid:
                child_done = True
                break
            time.sleep(0.1)

        if not child_done:
            # 超时 —— 杀子进程
            os.kill(child_pid, signal.SIGTERM)
            time.sleep(5)
            try:
                os.kill(child_pid, signal.SIGKILL)
                os.waitpid(child_pid, 0)
            except OSError:
                pass
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            return 1, f"[超时 — {step_name} 超过 {timeout}s 限制，已强制终止]", True

        # 子进程正常完成，读取结果
        try:
            with open(tmp_path) as f:
                result = json.load(f)
            os.unlink(tmp_path)
            return result["exit_code"], result["output"], result["timed_out"]
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            return 1, f"[错误 — {step_name} 无法读取子进程结果]", False

    def _cmd_qa(args: argparse.Namespace) -> int:
        """Run all QA subcommands in sequence."""
        qa_overall_timeout = 4800  # 整体超时秒数（80分钟），超时后自动跳过剩余步骤

        exit_code = 0
        step_timeout = getattr(args, "step_timeout", 600)
        qa_start = time.monotonic()

        sections = [
            (
                "availability",
                "Data source availability check",
                _run_availability_impl,
                {},
            ),
            (
                "quality",
                "Five-dimension quality scorecard",
                _run_quality_impl,
                {
                    "samples": 10,
                    "output_dir": DEFAULT_QA_OUTPUT_DIR,
                    "no_cache": False,
                },
            ),
            (
                "validate",
                "Scheduled data validation",
                _run_validation_impl,
                {
                    "mode": "daily",
                    "output_dir": DEFAULT_VALIDATION_OUTPUT_DIR,
                    "no_cache": False,
                },
            ),
            (
                "compare",
                "Multi-source cross-comparison",
                _run_compare_impl,
                {
                    "method": "stock_daily",
                    "symbol": "000001.SZ",
                    "sources": "",
                    "start_date": "",
                    "end_date": "",
                    "count": None,
                    "adjust": "qfq",
                    "output_dir": DEFAULT_QA_OUTPUT_DIR,
                },
            ),
            (
                "spot-check",
                "Random spot check",
                _run_spot_check_impl,
                {
                    "mode": "quick",
                    "date": None,
                    "samples": 10,
                    "sources": None,
                    "output_dir": DEFAULT_QA_OUTPUT_DIR,
                },
            ),
        ]

        for name, title, fn, kwargs in sections:
            elapsed = time.monotonic() - qa_start
            if elapsed >= qa_overall_timeout:
                logger.warning(
                    "QA 整体超时 %ss，跳过步骤: %s (已运行 %ds)",
                    qa_overall_timeout,
                    name,
                    int(elapsed),
                )
                print(
                    f"\n[跳过] 整体超时 {qa_overall_timeout}s，剩余步骤已跳过 ({name})"
                )
                break

            print(f"\n{'=' * 60}")
            print(f"{title} ({name})")
            print(f"{'=' * 60}")
            try:
                ec, output, timed_out = _run_qa_step_with_timeout(
                    name, fn, kwargs, step_timeout
                )
                print(output)
                if timed_out:
                    print(f"[超时 — {name} 超过 {step_timeout}s 限制，已强制终止]")
                if ec != 0:
                    exit_code = 1
            except Exception as e:
                print(f"步骤 {name} 异常: {e}")
                exit_code = 1

        # scan — uses _cmd_scan_internal which expects a Namespace
        elapsed = time.monotonic() - qa_start
        if elapsed < qa_overall_timeout:
            print(f"\n{'=' * 60}")
            print("Scan table null rates (scan)")
            print(f"{'=' * 60}")
            scan_ns = argparse.Namespace(
                table=None,
                layer=None,
                latest_only=False,
                json=False,
            )
            if _cmd_scan_internal(scan_ns) != 0:
                exit_code = 1
        else:
            logger.warning("QA 整体超时 %ss，跳过步骤: scan", qa_overall_timeout)
            print(f"\n[跳过] 整体超时 {qa_overall_timeout}s，跳过 scan")

        # inventory — uses _cmd_inventory with default json=False, output=None
        elapsed = time.monotonic() - qa_start
        if elapsed < qa_overall_timeout:
            print(f"\n{'=' * 60}")
            print("Cache inventory & health check (inventory)")
            print(f"{'=' * 60}")
            inv_ns = argparse.Namespace(json=False, output=None)
            if _cmd_inventory(inv_ns) != 0:
                exit_code = 1
        else:
            logger.warning("QA 整体超时 %ss，跳过步骤: inventory", qa_overall_timeout)
            print(f"\n[跳过] 整体超时 {qa_overall_timeout}s，跳过 inventory")

        return exit_code

    pq.set_defaults(handler=_cmd_qa)
    pq_sub = pq.add_subparsers(dest="qa_action")

    p_quality = pq_sub.add_parser("quality", help="五维数据质量评分卡")
    p_quality.add_argument("--samples", type=int, default=5, help="抽样数量")
    p_quality.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_QA_OUTPUT_DIR,
        dest="output_dir",
        help="输出目录",
    )
    p_quality.add_argument("--no-cache", action="store_true", help="禁用缓存")
    p_quality.add_argument("--json", action="store_true", help="输出 JSON 格式")
    p_quality.add_argument(
        "--background", action="store_true", help="作为后台任务提交（返回 task_id）"
    )
    p_quality.add_argument(
        "--timeout", type=int, default=7200, help="后台任务超时秒数（默认 7200）"
    )
    p_quality.add_argument(
        "--step-timeout",
        type=int,
        default=600,
        help="每个 QA 步骤的超时秒数（默认 600），超时后强制终止该步骤",
    )
    p_quality.set_defaults(handler=_cmd_quality)
    p_validate = pq_sub.add_parser("validate", help="数据校验：多源交叉验证")
    p_validate.add_argument(
        "--mode",
        type=str,
        default="daily",
        choices=["daily", "weekly", "monthly"],
        help="校验模式",
    )
    p_validate.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_VALIDATION_OUTPUT_DIR,
        dest="output_dir",
        help="输出目录",
    )
    p_validate.add_argument("--no-cache", action="store_true", help="禁用缓存")
    p_validate.add_argument("--json", action="store_true", help="输出 JSON 格式")
    p_validate.add_argument(
        "--background", action="store_true", help="作为后台任务提交（返回 task_id）"
    )
    p_validate.add_argument(
        "--timeout", type=int, default=7200, help="后台任务超时秒数（默认 7200）"
    )
    p_validate.add_argument(
        "--step-timeout",
        type=int,
        default=600,
        help="每个 QA 步骤的超时秒数（默认 600），超时后强制终止该步骤",
    )
    p_validate.set_defaults(handler=_cmd_validate)
    p_compare = pq_sub.add_parser("compare", help="数据源对比")
    p_compare.add_argument("--method", type=str, default="stock_daily", help="对比方法")
    p_compare.add_argument("--symbol", type=str, default="000001.SZ", help="股票代码")
    p_compare.add_argument("--sources", type=str, default="", help="数据源列表")
    p_compare.add_argument(
        "--start-date", type=str, default="", dest="start_date", help="起始日期"
    )
    p_compare.add_argument(
        "--end-date", type=str, default="", dest="end_date", help="截止日期"
    )
    p_compare.add_argument("--count", type=int, help="数量限制")
    p_compare.add_argument("--adjust", type=str, default="qfq", help="复权方式")
    p_compare.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_QA_OUTPUT_DIR,
        dest="output_dir",
        help="输出目录",
    )
    p_compare.add_argument("--json", action="store_true", help="输出 JSON 格式")
    p_compare.add_argument(
        "--background", action="store_true", help="作为后台任务提交（返回 task_id）"
    )
    p_compare.add_argument(
        "--timeout", type=int, default=7200, help="后台任务超时秒数（默认 7200）"
    )
    p_compare.add_argument(
        "--step-timeout",
        type=int,
        default=600,
        help="每个 QA 步骤的超时秒数（默认 600），超时后强制终止该步骤",
    )
    p_compare.set_defaults(handler=_cmd_compare)

    def _add_spot_check_args(p: argparse.ArgumentParser) -> None:
        """共享参数定义：spot 与 spot-check(别名) 必须完全一致，避免重复维护漂移。"""
        p.add_argument(
            "--mode",
            type=str,
            default="quick",
            choices=["quick", "full"],
            help="抽查模式",
        )
        p.add_argument("--date", type=str, help="抽查日期")
        p.add_argument("--samples", type=int, default=5, help="抽样数量")
        p.add_argument("--sources", type=str, help="指定数据源")
        p.add_argument(
            "--output-dir",
            type=str,
            default=DEFAULT_QA_OUTPUT_DIR,
            dest="output_dir",
            help="输出目录",
        )
        p.add_argument("--json", action="store_true", help="输出 JSON 格式")
        p.add_argument(
            "--background", action="store_true", help="作为后台任务提交（返回 task_id）"
        )
        p.add_argument(
            "--timeout", type=int, default=7200, help="后台任务超时秒数（默认 7200）"
        )
        p.add_argument(
            "--step-timeout",
            type=int,
            default=600,
            help="每个 QA 步骤的超时秒数（默认 600），超时后强制终止该步骤",
        )
        p.set_defaults(handler=_cmd_spot_check)

    p_spot = pq_sub.add_parser("spot", help="数据抽查")
    _add_spot_check_args(p_spot)
    p_scan = pq_sub.add_parser("scan", help="数据存储扫描")
    # 别名：spot-check 是 spot 的旧名，保留向后兼容
    p_spot_check = pq_sub.add_parser("spot-check", help="数据抽查 (同 spot，向后兼容)")
    _add_spot_check_args(p_spot_check)

    p_scan.add_argument("--table", type=str, default=None, help="扫描指定表")
    p_scan.add_argument("--latest-only", action="store_true", help="只看最新分区")
    p_scan.add_argument(
        "--layer",
        type=str,
        choices=["daily", "quarterly"],
        default=None,
        help="过滤层 (daily 或 quarterly)",
    )
    p_scan.add_argument("--json", action="store_true", help="输出 JSON 格式")
    p_scan.add_argument(
        "--background", action="store_true", help="作为后台任务提交（返回 task_id）"
    )
    p_scan.add_argument(
        "--timeout", type=int, default=7200, help="后台任务超时秒数（默认 7200）"
    )
    p_scan.add_argument(
        "--step-timeout",
        type=int,
        default=600,
        help="每个 QA 步骤的超时秒数（默认 600），超时后强制终止该步骤",
    )
    p_scan.set_defaults(handler=_cmd_scan)
    p_inventory = pq_sub.add_parser(
        "inventory", help="缓存清单与健康检查：表目录/存储审计/异常检测"
    )
    p_inventory.add_argument("--json", action="store_true", help="输出 JSON 格式")
    p_inventory.add_argument(
        "--format",
        choices=["md", "json", "df"],
        default=None,
        help="输出格式，优先于 --json（df = 表格摊平后的 JSON records）",
    )
    p_inventory.add_argument(
        "--timeout",
        type=int,
        default=300,
        help="超时秒数（默认 300），超时后强制终止扫描",
    )
    p_inventory.add_argument(
        "--step-timeout",
        type=int,
        default=600,
        help="每个 QA 步骤的超时秒数（默认 600），超时后强制终止该步骤",
    )
    p_inventory.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        dest="output",
        help="写入文件 (默认 stdout)",
    )
    p_inventory.set_defaults(handler=_cmd_inventory)
    p_avail = pq_sub.add_parser(
        "availability", help="检查所有数据源可用性（is_available）"
    )
    p_avail.add_argument("--json", action="store_true", help="输出 JSON 格式")
    p_avail.add_argument(
        "--step-timeout",
        type=int,
        default=600,
        help="每个 QA 步骤的超时秒数（默认 600），超时后强制终止该步骤",
    )
    p_avail.set_defaults(handler=_cmd_availability)
    p_coverage = pq_sub.add_parser(
        "coverage", help="字段覆盖率检查：对比各表关键字段覆盖率与阈值"
    )
    p_coverage.add_argument(
        "--table", type=str, default="all", help="指定表名（默认 all）"
    )
    p_coverage.add_argument(
        "--min-coverage",
        type=float,
        default=None,
        dest="min_coverage",
        help="覆盖阈值覆盖默认值",
    )
    p_coverage.add_argument("--quiet", action="store_true", help="只输出汇总")
    p_coverage.add_argument("--json", action="store_true", help="输出 JSON 格式")
    p_coverage.set_defaults(handler=_cmd_coverage)
    pb = sub.add_parser("backfill", help="回填因子 parquet 的缺失列")
    pb.add_argument(
        "--dry-run",
        action="store_true",
        help="仅预览，不写入文件",
    )
    pb.add_argument(
        "--year",
        type=str,
        default=None,
        help="指定基准年份（默认自动选择列数最多的日期所在年份）",
    )
    pb.add_argument(
        "--cache-dir",
        type=str,
        default=str(os.path.join(PROJECT_ROOT, "data_cache", "factors")),
        dest="cache_dir",
        help="因子缓存目录",
    )
    pb.add_argument(
        "--data",
        action="store_true",
        help="回填数据表模式（默认只处理因子列）",
    )
    pb.add_argument(
        "--table",
        type=str,
        default=None,
        help="回填数据表时指定表名（默认 auto-update 自动检测缺失）",
    )
    pb.add_argument(
        "--years",
        type=int,
        default=8,
        help="回填数据表时的历史年数（默认 8）",
    )
    pb.add_argument(
        "--background", action="store_true", help="作为后台任务提交（返回 task_id）"
    )
    pb.add_argument(
        "--timeout", type=int, default=7200, help="后台任务超时秒数（默认 7200）"
    )
    pb.set_defaults(handler=_cmd_backfill)

    # P6-B1（2026-08-07）：auto-update（旧 DataFetcher.auto_update）已删除
    # ——data sync 本身默认就是"只补缺失日期"（should_skip/incremental_range
    # 增量判断，见 data_download/incremental.py），不加 --force 时行为
    # 等价，不需要单独一个子命令。

    # ── pool (reparented from standalone pool domain) ──────────────
    pp = sub.add_parser("pool", help="查看股票池：按名称列出成分股代码")
    pp.add_argument(
        "pool_name", type=str, help="股票池名称（如 HS300, ZZ500, SMALL 等）"
    )
    pp.add_argument(
        "--date", type=str, default=None, help="日期 YYYY-MM-DD（默认今天）"
    )
    pp.set_defaults(handler=_cmd_pool)
    # ── fix (data schema drift repair) ────────────────────────────
    pf = sub.add_parser(
        "fix",
        help="修复数据 schema 漂移：统一类型/补全缺失列/修复 large_string",
    )
    pf.add_argument(
        "--table",
        type=str,
        nargs="*",
        default=None,
        help="指定修复的表名（默认全部，用 --dry-run 预览）",
    )
    pf.add_argument(
        "--dry-run",
        action="store_true",
        help="仅扫描并报告，不实际写入文件",
    )
    pf.add_argument(
        "--quiet",
        action="store_true",
        help="仅输出有问题的表",
    )
    pf.set_defaults(handler=_cmd_fix)
    # ── freshness ──────────────────────────────────────────────────
    pfresh = sub.add_parser("freshness", help="检查所有数据表的新鲜度")
    pfresh.add_argument(
        "--max-lag-hours",
        type=float,
        default=48,
        help="最大允许落后小时数（默认48）",
    )
    pfresh.add_argument(
        "--json",
        action="store_true",
        help="输出 JSON 格式",
    )
    pfresh.set_defaults(handler=_cmd_freshness)

    # ── manifest ───────────────────────────────────────────────────
    pmf = sub.add_parser(
        "manifest",
        help="生成因子清单（schema-only 扫描：因子名/覆盖区间/更新日期，不加载数据）",
    )
    pmf.add_argument("--start", required=True, help="起始日期 YYYY-MM-DD")
    pmf.add_argument("--end", required=True, help="结束日期 YYYY-MM-DD")
    pmf.add_argument(
        "--out",
        type=str,
        default=None,
        help="输出路径（默认 data_cache/factors/manifest.json）",
    )
    pmf.add_argument("--no-save", action="store_true", help="不写入磁盘，仅打印")
    pmf.add_argument(
        "--pit-sample",
        type=int,
        default=0,
        help="抽样 N 个因子做 PIT（前视偏差）审计，写入 manifest 的 pit_check 字段（默认 0=跳过）",
    )
    pmf.add_argument("--json", action="store_true", help="输出 JSON 格式")
    pmf.set_defaults(handler=_cmd_manifest)

    # ── refresh-symbols ────────────────────────────────────────────
    prs = sub.add_parser(
        "refresh-symbols",
        help="从数据源刷新全市场股票列表（all_symbols.txt）",
    )
    prs.add_argument("--dry-run", action="store_true", help="只预览变更，不写文件")
    prs.add_argument(
        "--force",
        action="store_true",
        help="跳过缩水保护（新列表比旧列表少 20%% 以上时默认拒绝写入）",
    )
    prs.set_defaults(handler=_cmd_refresh_symbols)

    # ── audit ──────────────────────────────────────────────────
    from analysis_v2.cli_commands.data_audit import register as _register_audit

    _register_audit(sub)

    # ── field (字段契约体检，read-only) ───────
    from analysis_v2.cli_commands.field_cmds import register as _register_field

    _register_field(sub)

    # ── doctor (聚合 audit+field+freshness 的单一裁决) ───────
    from analysis_v2.cli_commands.data_doctor import register as _register_doctor

    _register_doctor(sub)
