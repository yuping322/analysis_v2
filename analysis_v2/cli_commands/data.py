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
from datetime import date
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
DEFAULT_VALIDATION_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data_cache", "temp", "validation")
DEFAULT_QA_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data_cache", "temp", "qa")

from analysis_v2.core.run_context import get_run_context, has_run_context
from analysis_v2.schemas.factor_schemas import FACTOR_BASE_SCHEMA
from analysis_v2.core.store.normalize import normalize_for_storage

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


def _cmd_fetch_internal(args: argparse.Namespace) -> int:
    """Fetch data - 支持两种模式:
    1. 手动模式: fetch <method> [args...] [key=value ...]
    2. 自动模式: fetch --type <table>
    """
    try:
        from analysis_v2.data import _ensure_initialized
        from analysis_v2.core.data_context import DataSourceContext

        _ensure_initialized()

        if hasattr(args, "timeout") and args.timeout:
            from analysis_v2.data.router import set_default_timeout

            set_default_timeout(float(args.timeout))
            logger.info("Data source timeout set to %.1fs", args.timeout)

        # 设置数据源
        if getattr(args, "source", None) and args.source != "auto":
            adapters = _get_all_adapter_classes()
            matched = [
                cls
                for name, cls in sorted(adapters.items())
                if name.lower().startswith(args.source.lower())
            ]
            if matched:
                instance = matched[0]()
                DataSourceContext.set_data_source(instance)
                logger.info("Set data source to %s", type(instance).__name__)

        # 模式一：自动补全 (--type)
        if getattr(args, "type", None):
            return _cmd_fetch_auto(args)

        # 模式二：手动调用 - 通过 DataFetcher 获取归一化数据
        raw_args = getattr(args, "args", None) or []

        # 提取 kwargs (key=value 格式)
        kwargs = {}
        method_args = []
        for arg in raw_args:
            if "=" in arg:
                k, v = arg.split("=", 1)
                kwargs[k] = _parse_value(v)
            else:
                method_args.append(arg)

        if not method_args:
            print("Error: 必须指定方法名 (如 get_stock_daily)")
            print("用法: analysis-v2 data fetch <method> [symbol] [key=value ...]")
            print("或使用: analysis-v2 data fetch --type <table> (自动补全)")
            return 2

        method_name = method_args[0]
        rest_args = method_args[1:]

        # 从 TABLES 找到 method 对应的表名
        from analysis_v2.schemas import TABLES

        table_name = None
        for name, table in TABLES.list_all().items():
            if table.provider_method == method_name:
                table_name = name
                break

        if table_name is None:
            # 检查参数是否直接是表名
            table_names = sorted(TABLES.list_all().keys())
            if method_name in table_names:
                # 用户输入的是表名而非方法名 → 自动切换到自动补全模式
                args.type = method_name
                return _cmd_fetch_auto(args)
            print(f"Error: 方法或表名 '{method_name}' 不存在")
            print(f"提示: 使用 'analysis-v2 data fetch --type {method_name}' 指定表名")
            print("     或使用 'analysis-v2 data fetch --list-tables' 查看所有可用表")
            return 1

        # 第一个非 key=value 的参数作为 symbol
        symbol = None
        for arg in rest_args:
            if "=" not in arg:
                symbol = arg
                break

        # 解析 DataFetcher 参数
        symbols = [symbol] if symbol else None
        start_date = kwargs.get("start_date") or getattr(args, "start", None)
        end_date = kwargs.get("end_date") or getattr(args, "end", None)

        print(f"Fetching {table_name} via DataFetcher (symbols={symbols})...")

        from analysis_v2.data_download import DataFetcher

        fetcher = DataFetcher()
        success = fetcher.fetch(
            symbols=symbols,
            start_date=start_date,
            end_date=end_date,
            tables=[table_name],
            force=False,
        )

        return 0 if success else 1

    except ImportError as e:
        logger.error("Data fetch failed - import error: %s", e)
        print(f"Error: required module not available: {e}")
        return 1
    except Exception as e:
        logger.error("Data fetch failed: %s", e, exc_info=True)
        print(f"Error: {e}")
        return 1


def _cmd_fetch_auto(args: argparse.Namespace) -> int:
    """自动补全模式：只写表名，自动查找并补充最近 N 年缺失数据"""
    try:
        from analysis_v2.schemas import TABLES
        from analysis_v2.data_download import DataFetcher

        table_name = args.type
        if not TABLES.has(table_name):
            print(f"Error: 未知表名 '{table_name}'")
            print(f"可用表: {', '.join(sorted(TABLES.list_all().keys()))}")
            return 1

        fetcher = DataFetcher()

        # 默认补充最近 3 年
        years = getattr(args, "years", None) or 3

        # 调用 DataFetcher 的批量下载
        # 利用已有的 find_missing + fetch 逻辑
        from datetime import datetime, timedelta

        end_date = datetime.now().strftime("%Y-%m-%d")
        start_date = (datetime.now() - timedelta(days=years * 365)).strftime("%Y-%m-%d")

        print(f"自动补全模式: {table_name} ({start_date} ~ {end_date})")

        from analysis_v2.core.config import ALL_SYMBOLS_FILE
        all_symbols = []
        if ALL_SYMBOLS_FILE.exists():
            all_symbols = [s.strip() for s in ALL_SYMBOLS_FILE.read_text().splitlines() if s.strip() and not s.startswith("#")]
        if not all_symbols:
            all_symbols = ["000001.SZ", "000002.SZ", "000858.SZ", "002594.SZ", "600519.SH", "000300.SH"]
        success = fetcher.fetch(
            symbols=all_symbols,
            start_date=start_date,
            end_date=end_date,
            tables=[table_name],
            force=True,
        )

        return 0 if success else 1

    except ImportError as e:
        logger.error("Auto fetch failed: %s", e)
        print(f"Error: {e}")
        return 1
    except Exception as e:
        logger.error("Auto fetch failed: %s", e, exc_info=True)
        print(f"Error: {e}")
        return 1


def _run_fetch_impl(**kwargs) -> int:
    """Run data fetch from kwargs (for --background support)."""
    import argparse

    ns = argparse.Namespace(**kwargs)
    return _cmd_fetch_internal(ns)


def _cmd_fetch(args: argparse.Namespace) -> int:
    # --list-tables 优先
    if getattr(args, "list_tables", False):
        from analysis_v2.schemas import TABLES

        tables = sorted(TABLES.list_all().keys())
        print("可用表:")
        for t in tables:
            print(f"  - {t}")
        return 0

    if getattr(args, "test", False):
        return _cmd_test_common(args)

    if getattr(args, "background", False):
        from analysis_v2.core.field_mapping import normalize_symbol

        from .pipeline import submit_callable

        _sym = (
            ",".join(
                normalize_symbol(s.strip())
                for s in (args.symbols or "").split(",")
                if s.strip()
            )
            if args.symbols
            else None
        )
        task_id = submit_callable(
            name="data:fetch",
            fn=_run_fetch_impl,
            kwargs={
                "type": args.type,
                "auto": getattr(args, "auto", False),
                "years": getattr(args, "years", 3),
                "symbols": _sym,
                "method": args.method,
                "positional": args.positional,
                "kwargs": args.kwargs,
                "source": getattr(args, "source", "auto"),
                "start": args.start,
                "end": args.end,
                "timeout": getattr(args, "timeout", None),
                "json": getattr(args, "json", False),
            },
            timeout=getattr(args, "timeout", 7200) or 7200,
        )
        print(f"Task submitted: {task_id}")
        return 0
    return _cmd_fetch_internal(args)


def _cmd_test_common(args: argparse.Namespace) -> int:
    """Run connectivity test for all data adapters."""
    try:
        if hasattr(args, "timeout") and args.timeout:
            from analysis_v2.data.router import set_default_timeout

            set_default_timeout(float(args.timeout))
            logger.info("Data source timeout set to %.1fs", args.timeout)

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
    fmt = "json" if getattr(args, "json", False) else "md"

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
            print(f"Inventory scan timed out after {timeout}s", file=__import__("sys").stderr)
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


def _git_sha() -> str:
    """返回当前仓库 HEAD 的短 SHA；不可用时返回 'unknown'。"""
    import subprocess

    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            cwd=os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
        ).decode().strip()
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


def _v2_supported_tables() -> dict[str, str]:
    """`data_v2` 新栈能处理的表名 → 优先使用的 Source 名字（"tushare"/
    "akshare"）。两个源都支持时优先 tushare（跟 P2/P5 已验证过的
    `stock_daily` 保持一致的选源顺序，不是新决策）。不发起任何网络请求。
    """
    from analysis_v2.data_v2.sources.akshare import supported_tables as ak_supported
    from analysis_v2.data_v2.sources.tushare import supported_tables as ts_supported

    ts = ts_supported()
    ak = ak_supported()
    result: dict[str, str] = {}
    for name in sorted(ak):
        result[name] = "akshare"
    for name in sorted(ts):
        result[name] = "tushare"  # tushare 覆盖同名 akshare 条目，优先级更高
    return result


def _cmd_sync_v2_internal(args: argparse.Namespace) -> int:  # noqa: C901, PLR0911, PLR0912, PLR0915
    """`--engine v2` 分支：走 data_v2/data_download_v2 新链路真实下载并落盘。

    P6-A1（2026-08-07）从"硬编码只支持 stock_daily 一张表"扩展到
    `data_v2/sources/` 实际覆盖的全部 93 张表（tushare 76 + akshare 42，
    并集 93，跟 P4 记录的"14 张表两个源都没实现"互补，见迁移计划文档）。
    `--tables` 传 `"all"` 显式选择全部支持的表（不是默认行为，避免不小心
    跑一次几十张表的全量下载）；`--symbols` 不传时默认全市场（走
    `View.get_stock_list()`，跟 legacy 引擎"不传 symbols 就是全市场"的
    习惯一致）。

    **P6-B1 深化（2026-08-07）：产物目录从隔离的 `data_cache/
    market_data_v2/` 改成正式的 `data_cache/market_data/`**（跟 legacy
    引擎、`View`/`build_production_view()` 读的是同一个目录，同一套
    `StoreManager` parquet 格式，落盘后两边可以互相读到对方写的数据）。
    `--engine v2` 仍然只在显式传参时触发，`data sync` 不带 `--engine` 的
    默认行为不变（仍是 `_cmd_sync_internal` 的 legacy `DataDownloader`
    路径，见该函数）——只是"用户主动选 v2 引擎"这件事现在是真的在写生产
    数据，不再是写一个没人读的隔离沙盒。切换默认引擎本身需要针对全部
    93 张表的真实多日连续运行验证（网络稳定性、Tushare/AKShare 配额、
    跟 legacy 产物的逐表逐列对拍），这些验证在当前开发环境的网络/配额
    限制下做不完整，不属于本次改动范围，留给有真实多日运行条件时再决定。
    """
    supported = _v2_supported_tables()

    tables_arg = getattr(args, "tables", None)
    if not tables_arg:
        print(
            'Error: --engine v2 需要显式传 --tables（逗号分隔的表名，或传 '
            '"all" 选择全部已支持的表）'
        )
        return 1
    if tables_arg.strip().lower() == "all":
        tables = sorted(supported)
    else:
        tables = [t.strip() for t in tables_arg.split(",") if t.strip()]

    unsupported = [t for t in tables if t not in supported]
    if unsupported:
        print(
            f"Error: --engine v2 不支持以下表（data_v2/sources/ 未覆盖，"
            f"见迁移计划文档 P4 尾巴）：{unsupported}"
        )
        return 1

    compare_legacy = getattr(args, "compare_legacy", False)
    if compare_legacy and tables != ["stock_daily"]:
        print(
            "Error: --compare-legacy 目前只支持单独对拍 stock_daily "
            "（--tables stock_daily），跟 legacy 的逐列对拍逻辑是 "
            "stock_daily 专用实现，没有推广到其它表"
        )
        return 1

    start = getattr(args, "start", None)
    end = getattr(args, "end", None)
    if not start and not end:
        print("Error: --engine v2 需要 --start 和/或 --end")
        return 1
    start = str(start or end)
    end = str(end or start)

    from analysis_v2.core.config import MARKET_DATA_DIR
    from analysis_v2.data_download_v2 import FetchContext
    from analysis_v2.data_download_v2.production import download_and_write_managed
    from analysis_v2.data_v2 import build_production_view, build_view
    from analysis_v2.data_v2.domains.market import (
        MarketDataMixin,
        stock_daily_partition_complete,
    )
    from analysis_v2.data_v2.sources.akshare import AKShareSinaSource
    from analysis_v2.data_v2.sources.tushare import TushareSource
    from analysis_v2.schemas import _load_all_table_defs

    symbols_arg = getattr(args, "symbols", None)
    if symbols_arg:
        symbols = [s.strip() for s in symbols_arg.split(",") if s.strip()]
    else:
        print("[engine=v2] 未传 --symbols，取全市场股票列表（get_stock_list）...")
        symbols = build_production_view().get_stock_list()
        print(f"[engine=v2] 全市场 symbols 数: {len(symbols)}")

    all_table_defs = {td.name: td for td in _load_all_table_defs()}
    v2_base_dir = MARKET_DATA_DIR
    print(f"[engine=v2] tables={tables} symbols={len(symbols)} 只 start={start} end={end}")
    print(f"[engine=v2] 写入目录: {v2_base_dir}（正式生产目录）")

    tushare_source = TushareSource()
    akshare_source = AKShareSinaSource()
    view = build_view([all_table_defs[t] for t in tables], base_dir=v2_base_dir)
    max_workers = getattr(args, "workers", None) or 1
    force = getattr(args, "force", False)

    failed_tables: list[str] = []
    for table_name in tables:
        td = all_table_defs[table_name]
        source = tushare_source if supported[table_name] == "tushare" else akshare_source
        # stock_daily 是唯一有 domain 覆盖（三种复权分别写同一分区）+ 专用
        # 完整性判断的表，见 data_v2/domains/market.py::fetch_stock_daily/
        # stock_daily_partition_complete。其余表走默认单次 fetch+write 编排
        # （domains=[]，is_complete=None 时 should_skip 退化为"任意文件即
        # 完整"，对只有一次 fetch+write 的表是正确的）。
        is_stock_daily = table_name == "stock_daily"
        domains = [MarketDataMixin] if is_stock_daily else []
        is_complete = stock_daily_partition_complete if is_stock_daily else None

        ctx = FetchContext(start=start, end=end, symbols=symbols)
        try:
            n = download_and_write_managed(
                td,
                source,
                view.manager,
                ctx,
                domains=domains,
                force=force,
                max_workers=max_workers,
                is_complete=is_complete,
            )
            print(f"[engine=v2] table={table_name} source={source.name} 写入行数: {n}")
        except Exception as e:
            failed_tables.append(table_name)
            print(f"[engine=v2] table={table_name} 下载失败: {type(e).__name__}: {e}")

    if failed_tables and not compare_legacy:
        print(f"[engine=v2] 以下表下载失败: {failed_tables}")
        return 1
    if failed_tables:
        print(
            f"[engine=v2] 以下表下载失败: {failed_tables}——"
            "--compare-legacy 已指定，继续用已经落盘的部分数据（如果有）"
            "做对拍，不是完整跑通，只是配额/网络失败时不浪费已经拿到的"
            "真实数据"
        )

    if compare_legacy:
        return _compare_v2_vs_legacy_stock_daily(symbols, start, end, v2_base_dir)
    return 0


def _compare_v2_vs_legacy_stock_daily(
    symbols: list[str], start: str, end: str, v2_base_dir: Path
) -> int:
    """同样的 symbols/start/end 跑一次 legacy 引擎（写到独立临时目录），
    读回两边结果逐列 diff，打印一致性报告。legacy 侧一次性把 3 种复权都
    下载（旧 handler 的固定行为，不是这里选的），diff 时按 symbol+date+
    adjust 对齐后逐列比较共同字段。"""
    import shutil

    from analysis_v2.core.config import CACHE_DIR
    from analysis_v2.data_download.fetcher import DataFetcher
    from analysis_v2.data_download.fetcher import FetchContext as LegacyFetchContext

    legacy_base_dir = CACHE_DIR / "temp" / "v2_engine_verify" / f"legacy_{uuid.uuid4().hex[:8]}"
    print(f"[compare-legacy] legacy 写入目录: {legacy_base_dir}")

    fetcher = DataFetcher(base_dir=str(legacy_base_dir))
    start_dt = datetime.strptime(start, "%Y-%m-%d")  # noqa: DTZ007
    end_dt = datetime.strptime(end, "%Y-%m-%d")  # noqa: DTZ007
    ctx = LegacyFetchContext(symbols=symbols, start_date=start_dt, end_date=end_dt, force=True)
    try:
        legacy_n = fetcher._fetch_stock_daily(ctx)
        print(f"[compare-legacy] legacy 写入行数: {legacy_n}")
    except Exception as e:
        print(f"[compare-legacy] legacy 下载失败: {type(e).__name__}: {e}")
        print("[compare-legacy] 继续用两边已经落盘的部分数据做对拍")

    try:
        from analysis_v2.data_v2 import build_view
        from analysis_v2.schemas.contracts.market_data import TABLES as MARKET_TABLES

        td = next(t for t in MARKET_TABLES if t.name == "stock_daily")
        v2_view = build_view([td], base_dir=v2_base_dir)
        v2_df = v2_view.manager.read(
            "stock_daily", where={"date": (start, end)}
        )
        legacy_df = fetcher._manager.read("stock_daily", where={"date": (start, end)})
    except Exception as e:
        print(f"[compare-legacy] 读取失败: {type(e).__name__}: {e}")
        shutil.rmtree(legacy_base_dir, ignore_errors=True)
        return 1

    ok = _print_diff_report(v2_df, legacy_df, key_cols=["symbol", "date", "adjust"])
    shutil.rmtree(legacy_base_dir, ignore_errors=True)
    return 0 if ok else 1


def _print_diff_report(v2_df, legacy_df, key_cols: list[str]) -> bool:  # noqa: C901, PLR0912
    """逐列比较两个 DataFrame（按 key_cols 对齐），打印差异，返回是否一致。"""
    import pandas as pd

    print(f"[diff] v2: {len(v2_df)} 行, legacy: {len(legacy_df)} 行")
    v2_cols = set(v2_df.columns)
    legacy_cols = set(legacy_df.columns)
    only_v2 = v2_cols - legacy_cols
    only_legacy = legacy_cols - v2_cols
    if only_v2:
        print(f"[diff] 只有 v2 有的列: {sorted(only_v2)}")
    if only_legacy:
        print(f"[diff] 只有 legacy 有的列: {sorted(only_legacy)}")

    for col in key_cols:
        if col not in v2_df.columns or col not in legacy_df.columns:
            print(f"[diff] FAIL: key 列 {col!r} 缺失，无法对齐比较")
            return False

    # _source 记的是"哪条链路写的"，两边天然不同（这是它存在的目的，不是
    # 该消除的差异），不拿来比较；真正要验证的是行情数值本身一致。
    common_cols = sorted((v2_cols & legacy_cols) - set(key_cols) - {"_source"})
    v2_idx = v2_df.set_index(key_cols)
    legacy_idx = legacy_df.set_index(key_cols)

    missing_in_v2 = legacy_idx.index.difference(v2_idx.index)
    missing_in_legacy = v2_idx.index.difference(legacy_idx.index)
    if len(missing_in_v2) > 0:
        print(f"[diff] v2 缺少的 key: {list(missing_in_v2)[:10]}")
    if len(missing_in_legacy) > 0:
        print(f"[diff] legacy 缺少的 key: {list(missing_in_legacy)[:10]}")

    shared_keys = v2_idx.index.intersection(legacy_idx.index)
    all_match = len(missing_in_v2) == 0 and len(missing_in_legacy) == 0
    mismatch_count = 0
    for col in common_cols:
        v2_vals = v2_idx.loc[shared_keys, col]
        legacy_vals = legacy_idx.loc[shared_keys, col]
        if pd.api.types.is_numeric_dtype(v2_vals) and pd.api.types.is_numeric_dtype(legacy_vals):
            diff_mask = ~(
                ((v2_vals - legacy_vals).abs() < 1e-6)
                | (v2_vals.isna() & legacy_vals.isna())
            )
        else:
            diff_mask = ~(
                (v2_vals.astype(str) == legacy_vals.astype(str))
                | (v2_vals.isna() & legacy_vals.isna())
            )
        n_diff = int(diff_mask.sum())
        if n_diff > 0:
            mismatch_count += 1
            all_match = False
            sample = shared_keys[diff_mask][:3]
            print(f"[diff] 列 {col!r} 有 {n_diff} 处不一致，样例 key: {list(sample)}")
            for k in sample:
                print(f"    {k}: v2={v2_idx.loc[k, col]!r} legacy={legacy_idx.loc[k, col]!r}")

    if all_match:
        print(f"[diff] PASS: {len(shared_keys)} 行 x {len(common_cols)} 列全部一致")
    else:
        print(f"[diff] FAIL: {mismatch_count} 列存在不一致")
    return all_match


def _cmd_sync_internal(args: argparse.Namespace) -> int:
    """同步数据（shared impl for sync and background paths）"""
    if getattr(args, "engine", "legacy") == "v2":
        return _cmd_sync_v2_internal(args)

    try:
        from analysis_v2.data_download import PLANS, DataDownloader
    except ImportError:
        print("Error: data_download module not available")
        return 1

    plan_name = args.plan
    if plan_name not in PLANS:
        print(f"Error: unknown plan '{plan_name}'")
        print(f"Available plans: {', '.join(PLANS.keys())}")
        return 1

    dry_run = bool(getattr(args, "dry_run", False))

    # 单例锁：防止两个 data sync 同时跑（tushare 限流 + parquet 写入冲突 + _should_skip 误判）
    cmd_repr = f"data sync {plan_name}" + (" --dry-run" if dry_run else "")
    from analysis_v2.core.sync_lock import SyncSingleInstance

    guard = SyncSingleInstance(cmd_repr)
    if not guard.acquire():
        return 1
    try:
        started_at = datetime.now(timezone.utc).isoformat()
        t0 = time.time()

        downloader = DataDownloader()
        tables_arg = getattr(args, 'tables', None)
        tables_list = [t.strip() for t in tables_arg.split(",") if t.strip()] if tables_arg else None
        result = downloader.download(
            plan_name=plan_name,
            dry_run=dry_run,
            symbols=getattr(args, 'symbols', None),
            start_date=getattr(args, 'start', None),
            end_date=getattr(args, 'end', None),
            workers=args.workers,
            force=getattr(args, 'force', None),
            tables=tables_list,
        )

        if dry_run:
            print("\n(dry-run mode: no data was downloaded)")
            # dry-run 也写 manifest，便于审计历史 dry-run 记录
            duration = time.time() - t0
            manifest_path = _write_sync_manifest(
                plan_name=plan_name,
                started_at=started_at,
                finished_at=datetime.now(timezone.utc).isoformat(),
                duration_sec=duration,
                exit_code=0,
                params={
                    "symbols": getattr(args, 'symbols', None),
                    "start": getattr(args, 'start', None),
                    "end": getattr(args, 'end', None),
                    "workers": getattr(args, 'workers', None),
                    "dry_run": True,
                    "background": bool(getattr(args, 'background', False)),
                    "force": bool(getattr(args, 'force', False)),
                    "tables": tables_list,
                },
                result=result,
            )
            print(f"Manifest: {manifest_path}")
            return 0

        ok = result.get("ok", 0)
        fail = result.get("fail", 0)
        print(f"\nSync complete: {ok} ok, {fail} fail")

        duration = time.time() - t0
        finished_at = datetime.now(timezone.utc).isoformat()
        exit_code = 0 if fail == 0 else 1

        manifest_path = _write_sync_manifest(
            plan_name=plan_name,
            started_at=started_at,
            finished_at=finished_at,
            duration_sec=duration,
            exit_code=exit_code,
            params={
                "symbols": getattr(args, 'symbols', None),
                "start": getattr(args, 'start', None),
                "end": getattr(args, 'end', None),
                "workers": getattr(args, 'workers', None),
                "dry_run": dry_run,
                "background": bool(getattr(args, 'background', False)),
                "force": bool(getattr(args, 'force', False)),
                "tables": tables_list,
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


def _cmd_staged_internal(args: argparse.Namespace) -> int:
    """分阶段下载数据（shared impl for sync and background paths）"""
    try:
        from analysis_v2.data_download import DataFetcher, default_staged_plan
    except ImportError:
        print("Error: data_download module not available")
        return 1

    from datetime import datetime as _dt

    today = _dt.now().strftime("%Y-%m-%d")
    fetcher = DataFetcher()
    plan = default_staged_plan(today)

    if args.dry_run:
        print("=== Staged Download Plan (dry run) ===")
        for si, stage in enumerate(plan):
            syms = stage.get("symbols", "all")
            if isinstance(syms, int):
                syms_display = "all" if syms == -1 else f"first {syms}"
            else:
                syms_display = "all"
            end_date = stage.get("end_date", today)
            print(f"\nStage {si + 1}/{len(plan)}:")
            print(f"  Tables: {stage['tables']}")
            print(f"  Symbols: {syms_display}")
            print(f"  Dates: {stage.get('start_date', 'N/A')} ~ {end_date}")
            print(f"  Workers: {stage.get('workers', 2)}")
        print(
            f"\nTotal stages: {len(plan)}, total tables: {sum(len(s['tables']) for s in plan)}"
        )
        return 0

    result = fetcher.fetch_staged(plan)
    ok = sum(len(r["ok"]) for r in result.values())
    fail = sum(len(r["fail"]) for r in result.values())
    print(f"\nStaged download complete: {ok} ok, {fail} fail")
    return 0 if fail == 0 else 1


def _run_staged_impl(**kwargs) -> int:
    """Run staged download from kwargs (for --background support)."""
    import argparse

    ns = argparse.Namespace(**kwargs)
    return _cmd_staged_internal(ns)


def _cmd_staged(args: argparse.Namespace) -> int:
    """分阶段下载数据：每阶段独立配置 table/symbols/workers/日期范围"""
    if getattr(args, "background", False):
        from .pipeline import submit_callable

        task_id = submit_callable(
            name="data:staged",
            fn=_run_staged_impl,
            kwargs={
                "dry_run": args.dry_run,
            },
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0
    return _cmd_staged_internal(args)


def _cmd_phase1_internal(args: argparse.Namespace) -> int:
    """Phase 1: Tushare 分批下载（shared impl for sync and background paths）"""
    from datetime import datetime as _dt

    today = _dt.now().strftime("%Y-%m-%d")

    os.environ["ANALYSIS_DEFAULT_DATA_SOURCE"] = "tushare"
    os.environ["ANALYSIS_TRUST_ENV"] = "false"
    from analysis_v2.core import config as _cfg

    _cfg.DEFAULT_DATA_SOURCE = "tushare"
    _cfg.TRUST_ENV = False

    from analysis_v2.data import _ensure_initialized

    _ensure_initialized()
    from analysis_v2.core.config import ALL_SYMBOLS_FILE, INDICES
    from analysis_v2.data_download import DataFetcher

    fetcher = DataFetcher()
    stocks = [s.strip() for s in ALL_SYMBOLS_FILE.read_text().splitlines() if s.strip()]
    indices = INDICES
    logger.info("Stocks: %d, Indices: %d", len(stocks), len(indices))

    start = args.start
    end = args.end or today
    B = args.batch_size
    block_start = args.block_start or "2026-04-01"
    selected_batch = args.batch

    def _fetch(table, syms, st, ed, w=1):
        logger.info(">>> %s [%s~%s] syms=%d", table, st, ed, len(syms))
        try:
            fetcher.fetch(
                symbols=syms,
                start_date=st,
                end_date=ed,
                tables=[table],
                force=True,
                max_workers=w,
            )
        except Exception as e:
            logger.error("!!! %s: %s", table, e)

    def _batch0():
        logger.info("=" * 60)
        logger.info("Batch 0: Index tables (9 indices only)")
        logger.info("=" * 60)
        _fetch("index_spot", indices, end, end, 1)
        time.sleep(2)
        _fetch("index_weight", indices, "2026-01-01", end, 1)
        time.sleep(2)
        _fetch("index_weekly", indices, start, end, 1)
        time.sleep(2)
        _fetch("index_monthly", indices, start, end, 1)
        time.sleep(2)
        _fetch("block_deal_summary", stocks, block_start, end, 1)
        time.sleep(5)

    def _batch1():
        logger.info("=" * 60)
        logger.info("Batch 1: stock_monthly")
        logger.info("=" * 60)
        for i in range(0, len(stocks), B):
            logger.info("--- stock_monthly [%d-%d] ---", i, i + B)
            _fetch("stock_monthly", stocks[i : i + B], start, end, 1)
            time.sleep(60)

    def _batch2():
        logger.info("=" * 60)
        logger.info("Batch 2: Per-symbol tables")
        logger.info("=" * 60)
        per_sym = [
            "disclosure_date",
            "share_structure",
            "management_holdings",
            "revenue_composition",
        ]
        for i in range(0, len(stocks), B):
            batch = stocks[i : i + B]
            logger.info("=== Event batch [%d-%d] ===", i, i + len(batch))
            for t in per_sym:
                _fetch(t, batch, "2024-01-01", end, 1)
                time.sleep(5)
            time.sleep(60)

    def _batch3():
        logger.info("=" * 60)
        logger.info("Batch 3: ETF/Fund histories")
        logger.info("=" * 60)
        fund_tables = ["etf_hist", "fund_nav", "fund_portfolio", "convert_bond_hist"]
        for i in range(0, len(stocks), B):
            batch = stocks[i : i + B]
            logger.info("=== Fund batch [%d-%d] ===", i, i + len(batch))
            for t in fund_tables:
                _fetch(t, batch, "2024-01-01", end, 1)
                time.sleep(5)
            time.sleep(60)

    def _batch4():
        logger.info("=" * 60)
        logger.info("Batch 4: call_auction")
        logger.info("=" * 60)
        for i in range(0, len(stocks), 50):
            _fetch("call_auction", stocks[i : i + 50], block_start, end, 1)
            time.sleep(60)

    if selected_batch in ("all", "0"):
        _batch0()
    if selected_batch in ("all", "1"):
        _batch1()
    if selected_batch in ("all", "2"):
        _batch2()
    if selected_batch in ("all", "3"):
        _batch3()
    if selected_batch in ("all", "4"):
        _batch4()

    logger.info("=== PHASE 1 ALL DONE ===")
    return 0


def _run_phase1_impl(**kwargs) -> int:
    """Run phase1 from kwargs (for --background support)."""
    import argparse

    ns = argparse.Namespace(**kwargs)
    return _cmd_phase1_internal(ns)


def _cmd_phase1(args: argparse.Namespace) -> int:
    """Phase 1: Tushare 分批下载（指数/月K线/事件/ETF/集合竞价）"""
    if getattr(args, "background", False):
        from .pipeline import submit_callable

        task_id = submit_callable(
            name="data:phase1",
            fn=_run_phase1_impl,
            kwargs={
                "batch": args.batch,
                "start": args.start,
                "end": args.end,
                "block_start": args.block_start,
                "workers": getattr(args, "workers", 1),
                "batch_size": args.batch_size,
            },
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0
    return _cmd_phase1_internal(args)


def _cmd_phase2_internal(args: argparse.Namespace) -> int:
    """Phase 2: Lixinger 分批下载（shared impl for sync and background paths）"""
    from datetime import datetime as _dt

    today = _dt.now().strftime("%Y-%m-%d")

    os.environ["ANALYSIS_DEFAULT_DATA_SOURCE"] = "lixinger"
    from analysis_v2.core import config as _cfg

    _cfg.DEFAULT_DATA_SOURCE = "lixinger"

    from analysis_v2.data import _ensure_initialized

    _ensure_initialized()
    from analysis_v2.core.config import ALL_SYMBOLS_FILE
    from analysis_v2.data_download import DataFetcher

    fetcher = DataFetcher()
    symbols = [
        s.strip() for s in ALL_SYMBOLS_FILE.read_text().splitlines() if s.strip()
    ]
    logger.info("Symbols: %d, source=lixinger", len(symbols))

    start = args.start
    end = args.end or today
    selected_batch = args.batch

    def _fetch(table, syms, st, ed, w=1):
        logger.info(">>> %s [%s~%s]", table, st, ed)
        try:
            fetcher.fetch(
                symbols=syms,
                start_date=st,
                end_date=ed,
                tables=[table],
                force=True,
                max_workers=w,
            )
        except Exception as e:
            logger.error("!!! %s: %s", table, e)

    def _batch1():
        logger.info("=" * 60)
        logger.info("Batch 1: Macro tables")
        logger.info("=" * 60)
        macro_tables = [
            "cpi_data",
            "ppi_data",
            "pmi_index",
            "gdp_data",
            "m2_supply",
            "foreign_trade",
            "social_financing",
            "gold_price",
            "crude_oil",
            "currency_exchange_rate",
            "macro_series",
        ]
        for t in macro_tables:
            _fetch(t, symbols, start, end, 1)

    def _batch2():
        logger.info("=" * 60)
        logger.info("Batch 2: top10_float_shareholders")
        logger.info("=" * 60)
        _fetch("top10_float_shareholders", symbols[:500], "2024-01-01", end, 2)
        time.sleep(5)
        _fetch("top10_float_shareholders", symbols[500:], "2024-01-01", end, 2)

    def _batch3():
        logger.info("=" * 60)
        logger.info("Batch 3: Backup tables (if tushare Phase 1 missed)")
        logger.info("=" * 60)
        for t in ("block_deal_summary", "etf_hist", "fund_nav", "fund_portfolio"):
            _fetch(t, symbols, "2024-01-01", end, 2)

    if selected_batch in ("all", "1"):
        _batch1()
    if selected_batch in ("all", "2"):
        _batch2()
    if selected_batch in ("all", "3"):
        _batch3()

    logger.info("=== PHASE 2 ALL DONE ===")
    return 0


def _run_phase2_impl(**kwargs) -> int:
    """Run phase2 from kwargs (for --background support)."""
    import argparse

    ns = argparse.Namespace(**kwargs)
    return _cmd_phase2_internal(ns)


def _cmd_phase2(args: argparse.Namespace) -> int:
    """Phase 2: Lixinger 分批下载（宏观/股东/备份表）"""
    if getattr(args, "background", False):
        from .pipeline import submit_callable

        task_id = submit_callable(
            name="data:phase2",
            fn=_run_phase2_impl,
            kwargs={
                "batch": args.batch,
                "start": args.start,
                "end": args.end,
                "workers": getattr(args, "workers", 1),
            },
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0
    return _cmd_phase2_internal(args)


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
    """Backfill missing columns across factor parquet files or data tables."""
    # ── Data mode: backfill data tables ─────────────────────────
    if getattr(args, "data", False):
        from analysis_v2.schemas import TABLES

        table = getattr(args, "table", None) or "stock_daily"
        years = getattr(args, "years", 8)
        dry_run = getattr(args, "dry_run", False)

        if not TABLES.has(table):
            print(f"Error: 未知表名 '{table}'")
            print(f"可用表: {', '.join(sorted(TABLES.list_all().keys()))}")
            return 1

        if dry_run:
            print(f"[DRY RUN] Would backfill data table: {table} ({years} years)")
            print("  Pass without --dry-run to execute")
            return 0

        from analysis_v2.core.symbols import get_symbols_for_universe
        from analysis_v2.data_download import DataFetcher

        universe = TABLES.get(table).universe
        symbols = get_symbols_for_universe(universe)
        if not symbols:
            print(
                f"Error: universe '{universe}' 无可用代码列表"
                "（先同步 fund_list/etf_list/convert_bond_list 等 meta 表）"
            )
            return 1

        fetcher = DataFetcher()
        success = fetcher.backfill(
            symbols=symbols,
            years=years,
            tables=[table],
            force=True,
        )
        if success:
            print(f"Backfill {table}: success ({len(symbols)} symbols, {years}y)")
            return 0
        print(f"Backfill {table}: FAILED")
        return 1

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


def _cmd_auto_update_internal(args: argparse.Namespace) -> int:
    """Smart incremental update: only fill missing dates per table."""
    try:
        from analysis_v2.data_download import DataFetcher
    except ImportError as e:
        print(f"Error: data_download module not available: {e}")
        return 1

    dry_run = getattr(args, "dry_run", False)
    if dry_run:
        print("Dry-run mode: would scan and fetch pending updates")
        print("  (pass without --dry-run to actually update)")
        return 0

    fetcher = DataFetcher()
    daily_only = getattr(args, "daily_only", False)
    repair_gaps = getattr(args, "repair_gaps", False)
    ok = fetcher.auto_update(
        symbols=None,
        force=False,
        max_workers=getattr(args, "workers", 4),
        daily_only=daily_only,
        repair_gaps=repair_gaps,
    )
    return 0 if ok else 1


def _run_auto_update_impl(**kwargs) -> int:
    import argparse

    ns = argparse.Namespace(**kwargs)
    return _cmd_auto_update_internal(ns)


def _cmd_auto_update(args: argparse.Namespace) -> int:
    """Smart incremental update: detect missing dates per table and only fetch those."""
    if getattr(args, "background", False):
        from .pipeline import submit_callable

        task_id = submit_callable(
            name="data:auto_update",
            fn=_run_auto_update_impl,
            kwargs={
                "workers": getattr(args, "workers", 4),
                "daily_only": getattr(args, "daily_only", False),
                "dry_run": getattr(args, "dry_run", False),
                "repair_gaps": getattr(args, "repair_gaps", False),
            },
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0
    return _cmd_auto_update_internal(args)



def _run_pit_sample_check(
    manifest: dict, start: str, end: str, sample_size: int,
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
        manifest["pit_check"] = _run_pit_sample_check(manifest, args.start, args.end, pit_sample)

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
            print(f"PIT check: {pc.get('status')} "
                  f"({pc.get('n_passed', 0)}/{pc.get('n_checked', 0)} passed)"
                  if pc.get("status") == "completed" else
                  f"PIT check: {pc.get('status')} ({pc.get('reason', '')})")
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
        "quarterly": Path(os.path.join(PROJECT_ROOT, "data_cache", "market_data", "quarterly")),
        "meta": Path(os.path.join(PROJECT_ROOT, "data_cache", "market_data", "meta")),
        "event": Path(os.path.join(PROJECT_ROOT, "data_cache", "market_data", "event")),
        "snapshot": Path(os.path.join(PROJECT_ROOT, "data_cache", "market_data", "snapshot")),
        "none": Path(os.path.join(PROJECT_ROOT, "data_cache", "market_data", "meta")),
    }

    today = datetime.now()
    max_lag_hours = getattr(args, "max_lag_hours", 48)

    stale_tables = []
    ok_tables = []
    no_data_tables = []

    for table_name, schema in sorted(TABLES.list_all().items()):
        layer = getattr(schema, "storage_layer", None)
        if layer is None or layer not in ("daily", "quarterly", "meta", "event", "snapshot"):
            continue
        base_dir = data_dirs.get(layer if layer in data_dirs else "daily")
        if base_dir is None:
            continue
        table_dir = base_dir / table_name
        if not table_dir.exists():
            no_data_tables.append(table_name)
            continue
        partitions = sorted([d.name for d in table_dir.iterdir() if d.name.startswith("date=")])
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
            stale_tables.append({
                "table": table_name, "latest": latest_str, "lag_hours": lag_hours,
                "partitions": n_partitions, "oldest": oldest_str, "frequency": freq,
            })
        else:
            ok_tables.append({
                "table": table_name, "latest": latest_str,
                "partitions": n_partitions, "oldest": oldest_str, "frequency": freq,
            })

    if getattr(args, "json", False):
        import json
        print(json.dumps({
            "stale": stale_tables, "ok": ok_tables, "no_data": no_data_tables,
            "total_tables": len(TABLES.list_all()),
        }, indent=2, ensure_ascii=False))
        return 1 if stale_tables else 0

    from analysis_v2.core.cli_output import header
    header(f"Data Freshness Report ({today.strftime('%Y-%m-%d %H:%M')})")
    print(f"  Max allowed lag: {max_lag_hours:.0f}h ({max_lag_hours/24:.0f}d)")
    print(f"  Registered tables: {len(TABLES.list_all())}")
    print(f"  Tables with data:  {len(ok_tables) + len(stale_tables)}")
    print(f"  No data dir:       {len(no_data_tables)}")
    print()

    if stale_tables:
        header(f"STALE TABLES ({len(stale_tables)})")
        for t in stale_tables:
            lag_h = t["lag_hours"]
            lag_str = f"{lag_h:.0f}h" if lag_h < 168 else f"{lag_h/24:.0f}d"
            print(f"  ! {t['table']:30s} latest={t['latest']}  lag={lag_str:>6s}  parts={t['partitions']:4d}  freq={t['frequency']}")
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
    拉取（`data_v2/sources/live_operations.py::NewStackLiveOperations.
    _get_stock_list` → `TushareSource.fetch_stock_list`），因此可以安全
    切到 `build_production_view()`。（P5 期间这里保留 `AutoDataSource` 是
    因为 `data_v2/domains/unimplemented.py` 当时把 `get_stock_list` 错误
    分类成"从未实现过"、给了个 `NotImplementedError` 占位，切了会导致
    这条刷新命令永远失败——该分类错误已在 P6 修复，见 `unimplemented.py`
    的更新说明。）
    """
    from analysis_v2.core.config import ALL_SYMBOLS_FILE
    from analysis_v2.data import _ensure_initialized
    from analysis_v2.data_v2 import build_production_view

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
    print(f"  新增 {len(added)}: {', '.join(added[:10])}{' ...' if len(added) > 10 else ''}")
    print(f"  移除 {len(removed)}: {', '.join(removed[:10])}{' ...' if len(removed) > 10 else ''}")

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
    from analysis_v2.core.stock_pools import get_stock_pool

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
        print("  " + "  ".join(symbols[i:i+8]))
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
    lines = [
        "# Auto-generated by analysis-v2 data refresh-symbols",
        "# DO NOT EDIT -- run 'analysis-v2 data refresh-symbols' to regenerate",
    ] + symbols + [""]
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

    from analysis_v2.core.config import CACHE_DIR as _CACHE_DIR
    from analysis_v2.schemas import TABLES as _TABLES
    from analysis_v2.core.store.manager import StoreManager as _StoreManager

    store = _StoreManager(_CACHE_DIR / "market_data", table_registry=_TABLES)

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
                logger.error("Table '%s' partition '%s': cannot read parquet: %s", tbl, pv, exc)
                total_errors += 1
                continue

            col_set = set(pf.schema_arrow.names)
            col_types = {}
            for i in range(len(pf.schema_arrow)):
                col_types[pf.schema_arrow.field(i).name] = str(pf.schema_arrow.field(i).type)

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
                logger.info("Table '%s' partition '%s': type drift %s: %s->%s", tbl, pv, c, old, new)
            if missing_cols:
                logger.info("Table '%s' partition '%s': missing cols: %s", tbl, pv, missing_cols)

            fixed_partitions.append(pv)

            if not args.dry_run:
                try:
                    df = store.read(tbl, where={partition_by: pv})
                    if df.empty:
                        logger.warning("Table '%s' partition '%s': empty after read, skipping", tbl, pv)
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
                    logger.error("Table '%s' partition '%s': fix failed: %s", tbl, pv, exc)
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
    print(f"\nDone: {total_fixed} would-fix, {total_skipped} skipped, {total_errors} errors in {elapsed:.1f}s{suffix}")
    return 0 if total_errors == 0 else 2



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

    # ── fetch ────────────────────────────────────────────────────
    pf = sub.add_parser("fetch", help="获取数据")
    pf.add_argument("--json", action="store_true", help="输出 JSON 格式")
    pf.add_argument(
        "--type",
        type=str,
        help="数据类型 (表名: stock_daily, north_money, concept_list, ...)",
    )
    pf.add_argument(
        "--auto", action="store_true", help="自动补全模式 (配合 --type 使用)"
    )
    pf.add_argument("--years", type=int, default=3, help="自动补全年数 (默认 3 年)")
    pf.add_argument("--symbols", type=str, help="股票代码，逗号分隔")
    pf.add_argument("--source", type=str, default="auto", help="数据源名称")
    pf.add_argument("--start", type=str, help="起始日期")
    pf.add_argument("--end", type=str, help="截止日期")
    pf.add_argument("--timeout", type=float, help="数据源调用超时(秒)，默认10")
    pf.add_argument(
        "--test", action="store_true", help="测试所有适配器连通性（无需其他参数）"
    )
    pf.add_argument(
        "--background", action="store_true", help="作为后台任务提交（返回 task_id）"
    )
    pf.add_argument(
        "--background-timeout",
        type=int,
        default=7200,
        help="后台任务超时秒数（默认 7200）",
    )
    pf.add_argument("--list-tables", action="store_true", help="列出所有可用表并退出")
    # 手动模式参数
    pf.add_argument(
        "args",
        type=str,
        nargs="*",
        help="手动模式: 方法名 [key=value ...]",
    )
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
    pe.add_argument(
        "--list", action="store_true", help="列出支持的表名后退出"
    )
    pe.add_argument(
        "--json", action="store_true", help="输出 JSON 格式（默认 dataframe.to_string）"
    )
    pe.set_defaults(handler=_cmd_event)

    # ── sync ──────────────────────────────────────────────────────
    ps = sub.add_parser("sync", help="同步数据：daily/bulk/event/funds/news/static/concepts/all")
    ps.add_argument(
        "plan",
        nargs="?",
        default="all",
        # event/ondemand 为事件驱动数据，按需拉取（默认不在 daily）
        choices=["daily", "bulk", "event", "funds", "news", "static", "ondemand", "all", "concepts"],
        help="下载计划（默认 all）",
    )
    ps.add_argument("--dry-run", action="store_true", help="仅预览下载计划")
    ps.add_argument(
        "--workers", type=int, default=None, help="并发数（默认使用计划设定值）"
    )
    ps.add_argument(
        "--symbols", type=str, default=None, help="逗号分隔的股票代码，如 000001.SZ,600519.SH"
    )
    ps.add_argument(
        "--start", type=str, default=None, help="开始日期 YYYY-MM-DD"
    )
    ps.add_argument(
        "--end", type=str, default=None, help="结束日期 YYYY-MM-DD"
    )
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
        "--tables",
        type=str,
        default=None,
        help="逗号分隔的表名，仅下载指定表（如 stock_daily,daily_basic）",
    )
    ps.add_argument(
        "--engine",
        choices=["legacy", "v2"],
        default="legacy",
        help=(
            "下载引擎（默认 legacy）。v2 走 data_v2/data_download_v2 新链路，"
            '支持 data_v2/sources/ 已覆盖的全部表（--tables 传具体表名或 '
            '"all"），不传 --symbols 时默认全市场；产物写到正式的 '
            "market_data/ 目录（跟 legacy 引擎、View 读同一批数据）——仍需"
            "显式传 --engine v2 才会触发，还没经过全表多日连续运行验证，"
            "不是 data sync 的默认引擎"
        ),
    )
    ps.add_argument(
        "--compare-legacy",
        action="store_true",
        help=(
            "仅 --engine v2 时有效：用同样的 symbols/start/end 额外跑一次 "
            "legacy 引擎（写到独立的临时目录，不碰 --engine v2 或默认的正式"
            "产物），逐列 diff 两边结果，打印一致性报告"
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
                    qa_overall_timeout, name, int(elapsed),
                )
                print(f"\n[跳过] 整体超时 {qa_overall_timeout}s，剩余步骤已跳过 ({name})")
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
            "--mode", type=str, default="quick", choices=["quick", "full"], help="抽查模式"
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
    p_inventory = pq_sub.add_parser("inventory", help="缓存清单与健康检查：表目录/存储审计/异常检测")
    p_inventory.add_argument("--json", action="store_true", help="输出 JSON 格式")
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
        "--data", action="store_true",
        help="回填数据表模式（默认只处理因子列）",
    )
    pb.add_argument(
        "--table", type=str, default=None,
        help="回填数据表时指定表名（默认 auto-update 自动检测缺失）",
    )
    pb.add_argument(
        "--years", type=int, default=8,
        help="回填数据表时的历史年数（默认 8）",
    )
    pb.add_argument(
        "--background", action="store_true", help="作为后台任务提交（返回 task_id）"
    )
    pb.add_argument(
        "--timeout", type=int, default=7200, help="后台任务超时秒数（默认 7200）"
    )
    pb.set_defaults(handler=_cmd_backfill)

    # ── auto-update (smart incremental) ───────────────────────────
    pa = sub.add_parser(
        "auto-update",
        help="智能增量更新：只补缺失日期（比 sync 快很多）",
    )
    pa.add_argument(
        "--workers", type=int, default=4, help="并发数（默认 4）"
    )
    pa.add_argument(
        "--daily-only",
        action="store_true",
        help="只处理日频表（跳过 event/news 表，更快完成）",
    )
    pa.add_argument(
        "--dry-run", action="store_true", help="仅预览更新计划，不实际下载"
    )
    pa.add_argument(
        "--background", action="store_true", help="作为后台任务提交（返回 task_id）"
    )
    pa.add_argument(
        "--timeout", type=int, default=7200, help="后台任务超时秒数（默认 7200）"
    )
    pa.add_argument(
        "--repair-gaps",
        action="store_true",
        help="额外扫描并修复历史缺口（earliest→latest 间的缺失日）",
    )
    pa.set_defaults(handler=_cmd_auto_update)

    # ── pool (reparented from standalone pool domain) ──────────────
    pp = sub.add_parser("pool", help="查看股票池：按名称列出成分股代码")
    pp.add_argument("pool_name", type=str, help="股票池名称（如 HS300, ZZ500, SMALL 等）")
    pp.add_argument("--date", type=str, default=None, help="日期 YYYY-MM-DD（默认今天）")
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
    pmf.add_argument("--out", type=str, default=None, help="输出路径（默认 data_cache/factors/manifest.json）")
    pmf.add_argument("--no-save", action="store_true", help="不写入磁盘，仅打印")
    pmf.add_argument(
        "--pit-sample", type=int, default=0,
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
