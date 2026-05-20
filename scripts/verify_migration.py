#!/usr/bin/env python3
"""§12 迁移回归：同行情下 ``Factor.compute`` 与 ``Factor.compute_batch`` 数值对齐检查。

不依赖已删除的 ``_compute_legacy``；默认可复现 mock 行情（§12.4）。
迁移前在主干执行 ``git tag pre-factor-migration`` 便于对照旧实现。

示例::

    uv run python scripts/verify_migration.py \\
      --scope implemented \\
      --symbols 000001.SZ \\
      --dates 2024-03-01 2024-03-15 \\
      --report data_cache/tmp/migration_diff_report.csv

    uv run python scripts/verify_migration.py \\
      --factors ma_5,ma_10,rsi_14,macd_dif,atr_14,cci_20 \\
      --report data_cache/tmp/migration_diff_report.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import analysis_v2.factors  # noqa: F401 — 注册因子
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.factors import FactorRegistry
from analysis_v2.factors.migration_scope import (
    FactorScopeEntry,
    InputTier,
    iter_implemented_factors,
    migration_threshold_for_factor,
)
from analysis_v2.factors.migration_mocks import (
    batch_series_for_symbol,
    make_migration_mock_data_source,
    series_diff_stats,
)
from analysis_v2.data._error import API_EXCEPTIONS, _MUST_RERAISE

DEFAULT_FACTORS = (
    "ma_5,ma_10,ma_20,ma_60,ma_120,"
    "ema_5,ema_10,ema_12,ema_26,ema_120,"
    "rsi_6,rsi_14,"
    "macd_dif,macd_dea,"
    "atr_14,"
    "cci_20"
)


def _parse_symbols_arg(raw: str) -> list[str]:
    p = Path(raw)
    if p.is_file():
        lines: list[str] = []
        for line in p.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s and not s.startswith("#"):
                lines.append(s)
        return lines
    return [x.strip() for x in raw.split(",") if x.strip()]


def _parse_factors_arg(raw: str) -> list[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def _resolve_scope_entries(
    scope: str,
    factors_arg: str,
    input_tier: str | None,
) -> list[FactorScopeEntry]:
    if scope == "implemented":
        tier: InputTier | None = input_tier if input_tier else None  # type: ignore[assignment]
        return iter_implemented_factors(input_tier=tier)
    names = _parse_factors_arg(factors_arg.replace("\n", "").replace(" ", ""))
    by_name = {e.name: e for e in iter_implemented_factors()}
    entries: list[FactorScopeEntry] = []
    for name in names:
        if name in by_name:
            entries.append(by_name[name])
        else:
            entries.append(
                FactorScopeEntry(
                    name=name,
                    input_tier="ohlcv",
                    threshold=migration_threshold_for_factor(name),
                )
            )
    return entries


def verify_entry(  # noqa: PLR0913
    entry: FactorScopeEntry,
    symbol: str,
    end_date: str,
    *,
    count: int,
    threshold: float | None,
    use_mock: bool,
) -> dict[str, object]:
    row: dict[str, object] = {
        "factor": entry.name,
        "input_tier": entry.input_tier,
        "symbol": symbol,
        "end_date": end_date,
        "n_compare": 0,
        "max_abs_diff": "",
        "mean_abs_diff": "",
        "threshold": "",
        "passed": "",
        "relaxed": "yes" if entry.relaxed else "no",
        "error": "",
    }
    if entry.skip_reason:
        row["passed"] = "skip"
        row["error"] = entry.skip_reason
        return row

    th = float(threshold) if threshold is not None else entry.threshold
    row["threshold"] = th

    try:
        fac = FactorRegistry.get(entry.name)
    except ValueError as e:
        row["passed"] = "skip"
        row["error"] = f"not_registered: {e}"
        return row

    fetch_count = max(count, 280) if entry.input_tier == "gs_quant" else count
    batch_kwargs: dict[str, object] = {"count": fetch_count}
    if entry.input_tier in ("financial", "valuation", "mixed"):
        dates = pd.date_range(end=end_date, periods=fetch_count, freq="B")
        batch_kwargs["start_date"] = str(dates[0].date())
    compute_count = fetch_count if entry.input_tier == "gs_quant" else count

    try:
        if use_mock:
            mock = make_migration_mock_data_source(entry.input_tier, symbols=[symbol])
            with patch.object(DataSourceContext, "get_data_source", return_value=mock):
                single = fac.compute(symbol, end_date=end_date, count=compute_count)
                batch = fac.compute_batch([symbol], end_date=end_date, **batch_kwargs)
        else:
            single = fac.compute(symbol, end_date=end_date, count=compute_count)
            batch = fac.compute_batch([symbol], end_date=end_date, **batch_kwargs)
    except API_EXCEPTIONS as e:  # noqa: BLE001
        row["passed"] = "error"
        row["error"] = str(e)
        return row

    try:
        batch_col = batch_series_for_symbol(batch, symbol, fac)
    except KeyError as e:
        row["passed"] = "error"
        row["error"] = str(e)
        return row

    if entry.input_tier == "industry":
        sv = float(single.iloc[-1])
        bv = float(batch_col.iloc[-1])
        mx = abs(sv - bv)
        row["n_compare"] = 1
        row["max_abs_diff"] = mx
        row["mean_abs_diff"] = mx
    else:
        n, mx, mn = series_diff_stats(single, batch_col)
        row["n_compare"] = n
        row["max_abs_diff"] = mx
        row["mean_abs_diff"] = mn
        if n == 0 or not np.isfinite(mx):
            row["passed"] = "skip"
            row["error"] = "no_overlapping_finite_points"
            return row

    if mx < th:
        row["passed"] = "yes"
    elif entry.relaxed:
        row["passed"] = "relaxed"
    else:
        row["passed"] = "no"
    return row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="迁移回归：compute vs compute_batch（§12）",
    )
    parser.add_argument(
        "--scope",
        choices=("default", "implemented"),
        default="default",
        help="default=--factors 列表；implemented=§6.2 已实现因子全集",
    )
    parser.add_argument(
        "--input-tier",
        choices=("ohlcv", "valuation", "financial", "macro", "industry", "gs_quant", "mixed"),
        default=None,
        help="与 --scope implemented 联用，按数据层过滤",
    )
    parser.add_argument(
        "--symbols",
        default="000001.SZ",
        help="股票列表（逗号分隔）或包含代码的文件路径（每行一个，# 开头为注释）",
    )
    parser.add_argument(
        "--dates",
        nargs="+",
        default=["2024-03-15"],
        help="作为 end_date 的若干交易日（YYYY-MM-DD）",
    )
    parser.add_argument(
        "--factors",
        default=DEFAULT_FACTORS,
        help="因子名逗号分隔（--scope default 时生效）",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=120,
        help="返回截断行数 / warmup（MACD 等建议 >= 120）",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="全局覆盖阈值；省略时按 §12.3 / migration_scope 分级",
    )
    parser.add_argument(
        "--no-mock",
        action="store_true",
        help="使用 DataSourceContext 真实数据源（需本地已缓存行情）",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="写入 CSV 报告路径",
    )
    args = parser.parse_args(argv)

    symbols = _parse_symbols_arg(args.symbols)
    entries = _resolve_scope_entries(args.scope, args.factors, args.input_tier)
    if not symbols or not entries:
        print("symbols 与 factors 不能为空", file=sys.stderr)
        return 2

    th0 = args.threshold
    rows = [
        verify_entry(
            entry,
            sym,
            str(d),
            count=args.count,
            threshold=th0,
            use_mock=not args.no_mock,
        )
        for entry in entries
        for sym in symbols
        for d in args.dates
    ]

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "factor",
            "input_tier",
            "symbol",
            "end_date",
            "n_compare",
            "max_abs_diff",
            "mean_abs_diff",
            "threshold",
            "passed",
            "relaxed",
            "error",
        ]
        with args.report.open("w", encoding="utf-8", newline="") as fp:
            w = csv.DictWriter(fp, fieldnames=fieldnames)
            w.writeheader()
            for r in rows:
                w.writerow(r)

    fail = sum(1 for r in rows if r["passed"] == "no")
    err = sum(1 for r in rows if r["passed"] == "error")
    for r in rows:
        if r["passed"] not in ("yes",):
            extra = f" err={r['error']}" if r.get("error") else ""
            print(
                f"[{r['passed']}] {r['factor']} {r['symbol']} {r['end_date']} "
                f"max_diff={r['max_abs_diff']} threshold={r['threshold']}{extra}"
            )

    ok = sum(1 for r in rows if r["passed"] == "yes")
    relaxed = sum(1 for r in rows if r["passed"] == "relaxed")
    skip = sum(1 for r in rows if r["passed"] == "skip")
    print(
        f"summary: ok={ok} relaxed={relaxed} fail={fail} error={err} "
        f"skip={skip} total={len(rows)}",
        file=sys.stderr,
    )
    return 1 if (fail or err) else 0


if __name__ == "__main__":
    raise SystemExit(main())
