"""Routine batch signal scan for named stock pools.

This command is intentionally one-shot.  It produces a terminal summary and,
when ``--json`` is used, a machine-readable result; it does not create a live
service or a persistent dashboard database.
"""

from __future__ import annotations

import argparse  # noqa: TC003
import json
import logging
import sys
import time
from pathlib import Path  # noqa: TC003
from typing import Any

import pandas as pd

from analysis_v2.core.config import TEMP_REPORTS_DIR
from analysis_v2.core.run_context import get_run_context
from analysis_v2.data.stock_pools import get_stock_pool
from analysis_v2.signals.base import SignalRegistry
from analysis_v2.signals.batch import (
    BatchSignalScanner,
    SymbolScan,
    TushareBatchDataSource,
)

logger = logging.getLogger(__name__)

# 默认只运行可由 OHLCV 日线稳定计算的信号。新闻、事件、基本面和横截面
# 信号仍可通过 ``--all-signals`` 或 ``--category`` 显式加入，避免一次例行
# 扫描把外部慢接口当成“无信号”。
_DEFAULT_TECHNICAL_TYPES = frozenset(
    {
        "breakthrough",
        "candlestick",
        "cross",
        "divergence",
        "extreme",
        "multi_tf",
        "pattern",
        "regime",
        "rsrs",
        "sr",
        "timing",
        "trend",
        "volatility",
        "volume_flow",
    }
)
_DEFAULT_EXCLUDED_SIGNALS = frozenset({"sector_top_bottom", "sentiment_cycle_regime"})

_POOL_ALIASES: dict[str, str] = {
    "300": "HS300",
    "HS300": "HS300",
    "沪深300": "HS300",
    "1000": "ZZ1000",
    "ZZ1000": "ZZ1000",
    "中证1000": "ZZ1000",
    "2000": "GZ2000",
    "GZ2000": "GZ2000",
    "国证2000": "GZ2000",
    "STAR": "STAR",
    "KCB": "STAR",
    "科创板": "STAR",
}

_INDEX_CODES: dict[str, str] = {
    "HS300": "000300.SH",
    "ZZ1000": "000852.SH",
    "GZ2000": "399303.SZ",
}


def _canonical_pool(raw: str) -> str:
    key = raw.strip().upper() if raw.strip().isascii() else raw.strip()
    try:
        return _POOL_ALIASES[key]
    except KeyError as exc:
        known = "300, 1000, 2000, STAR/科创板"
        message = f"未知股票池 '{raw}'，可用: {known}"
        raise ValueError(message) from exc


def _load_star_symbols() -> list[str]:
    """从本地全量代码表筛选科创板 688/689。"""
    from analysis_v2.core.config import ALL_SYMBOLS_FILE  # noqa: PLC0415

    if not ALL_SYMBOLS_FILE.exists():
        return []
    symbols = []
    for line in ALL_SYMBOLS_FILE.read_text(encoding="utf-8").splitlines():
        symbol = line.strip().upper()
        code = symbol.split(".", 1)[0]
        if code.startswith(("688", "689")):
            symbols.append(symbol)
    return sorted(set(symbols))


def _load_tushare_index_pool(
    index_code: str, pool_date: str | None
) -> tuple[list[str], str | None]:
    """在路由没有成分快照时，按最新 index_weight 解析一次。"""
    try:
        from analysis_v2.data.tushare_adapter import TushareDataSource  # noqa: PLC0415

        source = TushareDataSource()
        frame = source.get_index_weight(index_code, date=pool_date)
    except Exception as exc:
        logger.warning("Tushare pool fallback failed for %s: %s", index_code, exc)
        return [], None
    if frame is None or frame.empty or "con_code" not in frame.columns:
        return [], None

    frame = frame.copy()
    if not isinstance(frame.index, pd.DatetimeIndex):
        frame.index = pd.to_datetime(frame.index, errors="coerce")
    frame = frame.loc[frame.index.notna()]
    if frame.empty:
        return [], None
    latest = pd.Timestamp(pool_date) if pool_date else frame.index.max()
    # Exact-date queries return an exact index; historical queries use the latest
    # available constituent snapshot not later than the requested date.
    frame = frame.loc[frame.index <= latest]
    if frame.empty:
        return [], None
    effective_date = frame.index.max()
    current = frame.loc[frame.index == effective_date, "con_code"]
    symbols = sorted({str(v).upper() for v in current.dropna().tolist()})
    return symbols, effective_date.strftime("%Y-%m-%d")


def resolve_pools(
    pool_specs: list[str],
    *,
    pool_date: str | None = None,
) -> tuple[dict[str, list[str]], dict[str, str | None]]:
    """Resolve aliases to deduplicated symbol lists and effective dates."""
    pools: dict[str, list[str]] = {}
    dates: dict[str, str | None] = {}
    for raw in pool_specs:
        canonical = _canonical_pool(raw)
        if canonical in pools:
            continue
        if canonical == "STAR":
            symbols = _load_star_symbols()
            pools[canonical] = symbols
            dates[canonical] = pool_date
            continue

        symbols: list[str] = []
        try:
            symbols = get_stock_pool(canonical, date=pool_date)
        except Exception as exc:
            logger.warning("Local pool resolver failed for %s: %s", canonical, exc)
        effective_date = pool_date
        if not symbols:
            symbols, effective_date = _load_tushare_index_pool(
                _INDEX_CODES[canonical], pool_date
            )
        pools[canonical] = sorted(set(symbols))
        dates[canonical] = effective_date
    return pools, dates


def _signal_names(args: argparse.Namespace) -> list[str]:
    if args.name:
        names = list(dict.fromkeys(args.name))
    elif args.category:
        names = []
        for category in args.category:
            names.extend(SignalRegistry.list_by_type(category))
        names = list(dict.fromkeys(names))
    elif args.timeframe:
        names = [
            name
            for name in SignalRegistry.list_all()
            if getattr(SignalRegistry.get(name), "timeframe", "daily")
            in set(args.timeframe)
        ]
    elif args.all_signals:
        names = SignalRegistry.list_all()
    else:
        names = [
            name
            for name in SignalRegistry.list_all()
            if name not in _DEFAULT_EXCLUDED_SIGNALS
            if getattr(SignalRegistry.get(name), "signal_type", "")
            in _DEFAULT_TECHNICAL_TYPES
        ]
    return names


def _data_source(
    name: str,
    symbols: list[str],
    *,
    end_date: str | None,
    history_bars: int,
) -> Any:
    if name == "storage":
        from analysis_v2.data_v2 import build_production_view  # noqa: PLC0415

        return build_production_view()
    if name == "tushare":
        from analysis_v2.data.tushare_adapter import TushareDataSource  # noqa: PLC0415

        # Fetch the whole market once per trade day, then serve all signal
        # calls from memory.  This avoids one upstream request per symbol.
        return TushareBatchDataSource(
            TushareDataSource(),
            symbols,
            end_date=end_date,
            history_bars=history_bars,
        )
    return None


def _result_to_json(scan: SymbolScan) -> dict[str, Any]:
    return {
        "symbol": scan.symbol,
        "elapsed_ms": scan.elapsed_ms,
        "failures": [failure.__dict__ for failure in scan.failures],
        "signals": [
            {
                "symbol": result.symbol,
                "signal_name": result.signal_name,
                "signal_type": result.signal_type,
                "direction": result.direction,
                "strength": result.strength,
                "date": str(result.date),
                "metadata": result.metadata,
            }
            for result in scan.results
        ],
    }


def _summary_row(scan: SymbolScan) -> dict[str, Any]:
    actionable = [r for r in scan.results if r.direction in {"buy", "sell"}]
    buys = sum(r.direction == "buy" for r in actionable)
    sells = sum(r.direction == "sell" for r in actionable)
    top = [f"{r.direction}:{r.signal_name}({r.strength:.2f})" for r in actionable[:3]]
    return {
        "symbol": scan.symbol,
        "signals": len(actionable),
        "buy": buys,
        "sell": sells,
        "failures": len(scan.failures),
        "elapsed_ms": scan.elapsed_ms,
        "top": top,
        "_score": sum(r.strength for r in actionable),
    }


def _write_run_artifacts(  # noqa: PLR0913
    *,
    pools: dict[str, list[str]],
    pool_dates: dict[str, str | None],
    signal_names: list[str],
    scans: dict[str, SymbolScan],
    elapsed_ms: int,
    source: str,
    source_stats: dict[str, Any] | None = None,
) -> Path:
    """写入标准临时报告，不建立长期状态库。"""
    ctx = get_run_context()
    out_dir = ctx.output_dir(TEMP_REPORTS_DIR)
    pool_membership: dict[str, list[str]] = {}
    for pool, symbols in pools.items():
        for symbol in symbols:
            pool_membership.setdefault(symbol, []).append(pool)
    result = {
        "type": "signal_routine",
        "outputs": ["result.json", "report.md", "manifest.json"],
        "pools": pools,
        "pool_dates": pool_dates,
        "signal_names": signal_names,
        "source": source,
        "source_stats": source_stats,
        "elapsed_ms": elapsed_ms,
        "symbols": {
            symbol: {**_result_to_json(scan), "pools": pool_membership.get(symbol, [])}
            for symbol, scan in scans.items()
        },
    }
    (out_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )

    lines = [
        "# Signal Routine 扫描报告",
        "",
        f"数据源: {source}",
        f"信号数: {len(signal_names)}",
        "",
    ]
    for pool, symbols in pools.items():
        rows = [_summary_row(scans[s]) for s in symbols if s in scans]
        active = [r for r in rows if r["signals"] > 0]
        lines.extend(
            [
                f"## {pool}",
                f"- 成分数: {len(symbols)}",
                f"- 有效信号标的: {len(active)}",
                f"- 有效信号数: {sum(r['signals'] for r in rows)}",
                "",
            ]
        )
        for row in sorted(
            rows, key=lambda item: (item["_score"], item["signals"]), reverse=True
        )[:50]:
            lines.extend(
                [
                    f"- {row['symbol']}: signals={row['signals']} buy={row['buy']} "
                    f"sell={row['sell']} failures={row['failures']} "
                    f"top={', '.join(row['top'])}"
                ]
            )
        lines.append("")
    from analysis_v2.core.md2html import write_md_and_html  # noqa: PLC0415

    write_md_and_html(out_dir / "report.md", "\n".join(lines), title="signal_routine")
    ctx.write_manifest(
        TEMP_REPORTS_DIR,
        extras={
            "command_type": "signal_routine",
            "pools": list(pools),
            "n_symbols": len(scans),
            "n_signals": len(signal_names),
            "source": source,
            "source_stats": source_stats,
            "elapsed_ms": elapsed_ms,
        },
    )
    return out_dir


def _cmd_routine(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    try:
        pool_specs = [p.strip() for p in args.pools.split(",") if p.strip()]
        pools, pool_dates = resolve_pools(pool_specs, pool_date=args.pool_date)
    except ValueError as exc:
        print(f"Error: {exc}")
        return 1

    nonempty_pools = {pool: symbols for pool, symbols in pools.items() if symbols}
    if not nonempty_pools:
        print("Error: 所有股票池都为空；请检查成分数据或 Tushare token")
        return 1

    symbols = sorted(
        {symbol for values in nonempty_pools.values() for symbol in values}
    )
    names = _signal_names(args)
    if not names:
        print("Error: 没有可运行的信号")
        return 1

    print(
        f"Signal routine: pools={','.join(nonempty_pools)} "
        f"symbols={len(symbols)} signals={len(names)}",
        file=sys.stderr,
    )
    end_date = args.end
    source = _data_source(
        args.source,
        symbols,
        end_date=end_date,
        history_bars=args.history_bars,
    )
    scanner = BatchSignalScanner(
        names,
        data_source=source,
        max_workers=args.workers,
    )
    scans = scanner.scan(
        symbols,
        end_date=end_date,
        recent_days=None if args.recent_days < 0 else args.recent_days,
        min_strength=args.min_strength,
    )
    elapsed_ms = int((time.perf_counter() - started) * 1000)

    pool_membership = {
        symbol: [pool for pool, values in nonempty_pools.items() if symbol in values]
        for symbol in symbols
    }
    if args.json:
        payload = {
            "type": "signal_routine",
            "outputs": ["result.json", "report.md", "manifest.json"],
            "pools": {
                pool: {
                    "date": pool_dates.get(pool),
                    "symbols": len(values),
                }
                for pool, values in nonempty_pools.items()
            },
            "signals": names,
            "source": args.source,
            "symbols": {
                symbol: {
                    **_result_to_json(scan),
                    "pools": pool_membership[symbol],
                }
                for symbol, scan in scans.items()
            },
            "initialization_failures": [
                f.__dict__ for f in scanner.initialization_failures
            ],
            "cache": scanner.data_source.cache_stats,
            "source_stats": getattr(source, "batch_stats", None),
            "elapsed_ms": elapsed_ms,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    else:
        print(f"Signal routine completed in {elapsed_ms / 1000:.1f}s")
        print(f"Signals: {len(names)} | unique symbols: {len(scans)}")
        print(f"Data cache: {scanner.data_source.cache_stats}")
        if getattr(source, "batch_stats", None) is not None:
            print(f"Source batch: {source.batch_stats}")
        if scanner.initialization_failures:
            print(
                f"Signal initialization failures: {len(scanner.initialization_failures)}"
            )
        for pool, values in nonempty_pools.items():
            rows = [_summary_row(scans[s]) for s in values if s in scans]
            active = [r for r in rows if r["signals"] > 0]
            print(
                f"\n[{pool}] symbols={len(values)} active={len(active)} "
                f"signals={sum(r['signals'] for r in rows)} "
                f"failures={sum(r['failures'] for r in rows)}"
            )
            print("symbol       signals buy sell fail  top")
            print("------------ ------- --- ---- ----  ------------------------------")
            for row in sorted(
                rows, key=lambda item: (item["_score"], item["signals"]), reverse=True
            )[: args.top]:
                print(
                    f"{row['symbol']:<12} {row['signals']:>7} {row['buy']:>3} "
                    f"{row['sell']:>4} {row['failures']:>4}  {'; '.join(row['top'])}"
                )

    out_dir = _write_run_artifacts(
        pools=nonempty_pools,
        pool_dates=pool_dates,
        signal_names=names,
        scans=scans,
        elapsed_ms=elapsed_ms,
        source=args.source,
        source_stats=getattr(source, "batch_stats", None),
    )
    print(f"\n临时报告: {out_dir}", file=sys.stderr)
    return 2 if any(scan.failures for scan in scans.values()) else 0


def register(subparsers: argparse._SubParsersAction) -> None:
    routine = subparsers.add_parser(
        "routine", help="按股票池批量运行已注册信号（一次性、无长期持久化）"
    )
    routine.add_argument(
        "--pools",
        default="300,1000,2000,STAR",
        help="池别名逗号分隔：300,1000,2000,STAR/科创板",
    )
    routine.add_argument("--pool-date", help="成分快照日期；默认使用数据源最新快照")
    routine.add_argument("--end", help="信号计算截止日期；默认由数据源决定")
    routine.add_argument(
        "--category",
        action="append",
        help="只运行指定 signal_type，可重复传入；优先级高于默认技术信号",
    )
    routine.add_argument(
        "--timeframe",
        action="append",
        choices=["daily", "intraday", "minute", "weekly"],
        help="只运行指定 timeframe，可重复传入",
    )
    routine.add_argument(
        "--name",
        action="append",
        help="只运行指定信号名，可重复传入；优先级高于 category/timeframe",
    )
    routine.add_argument(
        "--all-signals",
        action="store_true",
        help="运行全部已注册信号（可能触发新闻/事件/基本面外部数据源）",
    )
    routine.add_argument(
        "--source",
        choices=["storage", "auto", "tushare"],
        default="storage",
        help="行情来源：storage 默认只读本地缓存，auto 使用路由，tushare 按交易日批量预取",
    )
    routine.add_argument(
        "--history-bars",
        type=int,
        default=320,
        help="tushare 批量预取的历史交易日数量（默认 320）",
    )
    routine.add_argument(
        "--recent-days",
        type=int,
        default=5,
        help="只展示最近事件，计算仍使用完整历史；设为 -1 保留全部事件",
    )
    routine.add_argument(
        "--min-strength",
        type=float,
        default=0.0,
        help="输出信号最低 strength（默认 0）",
    )
    routine.add_argument(
        "--workers", type=int, default=16, help="symbol 并发数（默认 16）"
    )
    routine.add_argument("--top", type=int, default=30, help="每个池终端显示的标的数")
    routine.add_argument("--json", action="store_true", help="输出完整 JSON")
    routine.set_defaults(handler=_cmd_routine)


__all__ = ["register", "resolve_pools"]
