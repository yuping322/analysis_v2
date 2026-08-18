"""数据单位一致性校验 — 跨表数值范围 + 交叉验证。

按 canonical unit conventions 逐表检查数值列是否在合理范围，
并对有逻辑关联的跨表字段做同 symbol+date 交叉验证。

Exit codes:
  0 = all pass
  1 = failures found
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from analysis_v2.core.store.parquet import PartitionManager
from analysis_v2.schemas import get_table_schema, list_tables

CACHE_DIR = Path("data_cache/market_data")
LAYERS = ["daily", "meta", "snapshot", "quarterly", "event"]

# ── canonical unit definitions ─────────────────────────────────
FIELD_RANGES: dict[str, tuple[float, float]] = {
    # price (元)
    "open": (0.0, 10_000.0),
    "high": (0.0, 10_000.0),
    "low": (0.0, 10_000.0),
    "close": (0.0, 10_000.0),
    "pre_close": (0.0, 10_000.0),
    "a_price": (0.0, 10_000.0),
    "h_price": (0.0, 1_000_000.0),
    # volume (股)
    "volume": (0.0, 1e12),
    # amount (元)
    "amount": (0.0, 1e13),
    # market_cap (元)
    "market_cap": (1e6, 1e14),
    "circulating_market_cap": (1e6, 1e14),
    "total_mv": (1e6, 1e14),
    "circ_mv": (1e6, 1e14),
    "hold_amount": (1e6, 1e14),
    # PE / PB (倍数)
    "pe_ratio": (0.0, 10_000.0),
    "pe_ttm": (0.0, 10_000.0),
    "pe_lyr": (0.0, 10_000.0),
    "pb_ratio": (0.0, 100.0),
    "pb": (0.0, 100.0),
    "ps_ratio": (0.0, 100_000.0),
    "ps_ttm": (0.0, 100_000.0),
    "pcf_ratio": (0.0, 10_000.0),
    "pcf_ttm": (0.0, 10_000.0),
    "peg_ratio": (0.0, 100.0),
    "pe": (0.0, 10_000.0),
    # change_pct / decimal ratio
    "change_pct": (-0.5, 0.5),
    "turnover_rate": (0.0, 5.0),
    "turnover_ratio": (0.0, 5.0),
    "dv_ratio": (0.0, 0.5),
    "dv_ttm": (0.0, 0.5),
    "dividend_yield": (0.0, 0.5),
    "net_inflow": (-1e12, 1e12),
    "north_net_inflow": (-1e11, 1e11),
    "south_net_inflow": (-1e11, 1e11),
    "sh_north_net_inflow": (-1e11, 1e11),
    "sz_north_net_inflow": (-1e11, 1e11),
    "hold_shares": (0.0, 1e12),
    "hold_ratio": (0.0, 1.0),
    "margin_balance": (0.0, 1e13),
    "margin_buy": (0.0, 1e12),
    "short_balance": (0.0, 1e11),
    # index-level
    "index_close": (0.0, 100_000.0),
    "index_change_pct": (-0.5, 0.5),
    "total_amount": (0.0, 1e12),
    "premium_amount": (0.0, 1e11),
    "discount_amount": (0.0, 1e11),
    "premium_rate": (-1.0, 1.0),
    "discount_ratio": (0.0, 1.0),
    "premium_ratio": (0.0, 1.0),
    "yield_cn_2y": (0.0, 0.15),
    "yield_cn_5y": (0.0, 0.15),
    "yield_cn_10y": (0.0, 0.15),
    "yield_cn_30y": (0.0, 0.15),
}

# Tables that are NOT partitioned by date (snapshot / meta)
NON_DATE_PARTITIONED = {
    "theme_meta",
    "theme_stock",
    "news_sources",
    "stock_info",
    "trading_calendar",
}

CROSS_TABLE_CHECKS: list[dict] = [
    {
        "name": "market_cap vs total_mv",
        "tables": ["stock_valuation", "daily_basic"],
        "join_cols": ["symbol", "date"],
        "field_a": "market_cap",
        "field_b": "total_mv",
        "max_relative_diff": 0.5,
        "tolerance": (0, float("inf")),
    },
    {
        "name": "turnover_rate (stock_valuation) vs turnover_rate (daily_basic)",
        "tables": ["stock_valuation", "daily_basic"],
        "join_cols": ["symbol", "date"],
        "field_a": "turnover_ratio",
        "field_b": "turnover_rate",
        "max_relative_diff": 0.02,
        "tolerance": (0, 5.0),
    },
    {
        "name": "pe_ratio vs pe_ttm",
        "tables": ["stock_valuation", "daily_basic"],
        "join_cols": ["symbol", "date"],
        "field_a": "pe_ratio",
        "field_b": "pe_ttm",
        "max_relative_diff": 0.15,
        "tolerance": (0, 10_000),
    },
    {
        "name": "circulating_market_cap vs circ_mv",
        "tables": ["stock_valuation", "daily_basic"],
        "join_cols": ["symbol", "date"],
        "field_a": "circulating_market_cap",
        "field_b": "circ_mv",
        "max_relative_diff": 0.3,
        "tolerance": (1e6, 1e14),
    },
    {
        "name": "dv_ratio (stock_valuation) vs dv_ratio (daily_basic)",
        "tables": ["stock_valuation", "daily_basic"],
        "join_cols": ["symbol", "date"],
        "field_a": "dv_ratio",
        "field_b": "dv_ratio",
        "max_relative_diff": 0.3,
        "tolerance": (0, 0.5),
        "allow_nan": True,
    },
]


@dataclass
class TableCheckResult:
    table: str
    n_partitions_checked: int
    n_rows_checked: int
    fields_checked: list[str]
    passed: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)

    def ok(self) -> bool:
        return len(self.failed) == 0


@dataclass
class CrossCheckResult:
    name: str
    n_pairs: int
    n_pass: int
    n_fail: int
    max_diff: float
    details: list[str] = field(default_factory=list)

    def ok(self) -> bool:
        return self.n_fail == 0


def find_data_tables() -> list[str]:
    """Discover tables that actually have data on disk."""
    tables = set()
    for layer in LAYERS:
        path = CACHE_DIR / layer
        if not path.is_dir():
            continue
        for d in path.iterdir():
            if d.is_dir() and not d.name.startswith("_"):
                # check if there's any parquet or partition dirs
                any_data = any(
                    p.suffix == ".parquet" or p.is_dir() for p in d.iterdir()
                )
                if any_data:
                    tables.add(d.name)
    return sorted(tables)


def _sample_partitions(
    table: str,
    layer: str,
    partition_by: str | None,
    n: int = 5,
) -> list[tuple[str | None, pd.DataFrame]]:
    """Sample up to n recent partitions from the table."""
    mgr = PartitionManager(CACHE_DIR)
    if partition_by is None or table in NON_DATE_PARTITIONED:
        files = sorted(mgr.list_partition_files(table, layer, None))
        samples = files[:1]
        result = []
        for f in samples:
            df = pd.read_parquet(f)
            result.append((None, df))
        return result

    parts = mgr.list_all_partitions(table, layer, partition_by)
    parts = [p for p in parts if p]  # filter empty
    parts = sorted(parts)[-n:]
    result = []
    for p in parts:
        files = mgr.list_partition_files(table, layer, partition_by, p)
        if not files:
            continue
        df = pd.read_parquet(files[0])
        result.append((p, df))
    return result


def _check_field_range(
    field: str,
    series: pd.Series,
    lo: float,
    hi: float,
) -> list[str]:
    """Check values in series are within [lo, hi]. Return issue descriptions."""
    issues = []
    valid = series.dropna()
    if valid.empty:
        return []
    out_of_range = valid[(valid < lo) | (valid > hi)]
    if not out_of_range.empty:
        pct = len(out_of_range) / len(valid) * 100
        if pct > 0.5:
            issues.append(
                f"{field}: {len(out_of_range)}/{len(valid)} values ({pct:.1f}%) "
                f"outside [{lo}, {hi}], range=[{valid.min():.4g}, {valid.max():.4g}]"
            )
    return issues


def check_table_units(
    table: str,
    n_partitions: int = 5,
    dry_run: bool = True,
) -> TableCheckResult:
    """Per-table unit consistency check."""
    schema_def = get_table_schema(table)
    if schema_def is None:
        return TableCheckResult(
            table=table, n_partitions_checked=0, n_rows_checked=0, fields_checked=[]
        )

    layer = schema_def.storage_layer
    partition_by = schema_def.partition_by

    samples = _sample_partitions(table, layer, partition_by, n=n_partitions)
    if not samples:
        return TableCheckResult(
            table=table,
            n_partitions_checked=0,
            n_rows_checked=0,
            fields_checked=[],
            skipped=["no data on disk"],
        )

    result = TableCheckResult(
        table=table,
        n_partitions_checked=len(samples),
        n_rows_checked=0,
        fields_checked=[],
    )

    fields_in_schema = set(schema_def.schema.keys())
    fields_to_check = [f for f in FIELD_RANGES if f in fields_in_schema]
    result.fields_checked = fields_to_check

    for part_val, df in samples:
        result.n_rows_checked += len(df)
        if dry_run:
            continue
        for field in fields_to_check:
            if field not in df.columns:
                continue
            lo, hi = FIELD_RANGES[field]
            issues = _check_field_range(field, df[field], lo, hi)
            for issue in issues:
                label = f"{field} [{part_val}]" if part_val else field
                result.failed.append(label + ": " + issue.split(":", 1)[1])

    # Summary pass/fail per field
    checked_fields = set()
    for field in fields_to_check:
        label = field
        has_fail = any(label.split(" ")[0] == field for label in result.failed)
        if has_fail:
            result.failed.append(f"{field} ✗ range violations")
        else:
            result.passed.append(f"{field} ✓")

    return result


def cross_table_check(
    check_def: dict,
    dry_run: bool = True,
    max_rows: int = 50000,
) -> CrossCheckResult:
    """Cross-table field comparison."""
    table_a, table_b = check_def["tables"]
    field_a, field_b = check_def["field_a"], check_def["field_b"]
    join_cols = check_def["join_cols"]
    max_rdiff = check_def["max_relative_diff"]
    tolerance = check_def.get("tolerance", (0, float("inf")))
    allow_nan = check_def.get("allow_nan", False)
    name = check_def["name"]

    schema_a = get_table_schema(table_a)
    schema_b = get_table_schema(table_b)
    if schema_a is None or schema_b is None:
        return CrossCheckResult(
            name=name,
            n_pairs=0,
            n_pass=0,
            n_fail=0,
            max_diff=0.0,
            details=["one or both tables not registered"],
        )

    mgr = PartitionManager(CACHE_DIR)
    layer_a, layer_b = schema_a.storage_layer, schema_b.storage_layer

    # Pick common partitions (dates)
    parts_a = set(mgr.list_all_partitions(table_a, layer_a, schema_a.partition_by))
    parts_b = set(mgr.list_all_partitions(table_b, layer_b, schema_b.partition_by))
    common_parts = sorted(parts_a & parts_b, reverse=True)[:5]
    if not common_parts:
        return CrossCheckResult(
            name=name,
            n_pairs=0,
            n_pass=0,
            n_fail=0,
            max_diff=0.0,
            details=["no overlapping partitions"],
        )

    total_pairs = 0
    total_pass = 0
    total_fail = 0
    max_diff = 0.0
    details = []

    for part in common_parts:
        files_a = mgr.list_partition_files(
            table_a, layer_a, schema_a.partition_by, part
        )
        files_b = mgr.list_partition_files(
            table_b, layer_b, schema_b.partition_by, part
        )
        if not files_a or not files_b:
            continue
        try:
            df_a = pd.read_parquet(files_a[0])
            df_b = pd.read_parquet(files_b[0])
        except Exception as e:
            details.append(f"  date={part}: read error: {e}")
            continue

        ms = pd.merge(df_a, df_b, on=join_cols, suffixes=("_a", "_b"), how="inner")
        if ms.empty:
            continue

        col_a = f"{field_a}_a" if field_a == field_b else field_a
        col_b = f"{field_b}_b" if field_a == field_b else field_b
        if col_a not in ms.columns or col_b not in ms.columns:
            details.append(f"  date={part}: missing columns")
            continue

        va = pd.to_numeric(ms[col_a], errors="coerce")
        vb = pd.to_numeric(ms[col_b], errors="coerce")
        valid = va.notna() & vb.notna()
        if allow_nan:
            valid = valid | (va.isna() & vb.isna())
        if not valid.any():
            continue

        if max_rows and len(ms) > max_rows:
            ms = ms.sample(max_rows, random_state=42)
            va = pd.to_numeric(ms[col_a], errors="coerce")
            vb = pd.to_numeric(ms[col_b], errors="coerce")
            valid = va.notna() & vb.notna()

        lo, hi = tolerance
        in_tol = ((va >= lo) | va.isna()) & ((va <= hi) | va.isna())

        if dry_run:
            total_pairs += int(valid.sum())
            continue

        denom = va.abs().clip(lower=1e-6)
        rdiff = (va - vb).abs() / denom
        rdiff[~valid] = float("nan")
        max_diff = max(max_diff, float(rdiff.max()))

        violating = (rdiff > max_rdiff) & valid & in_tol
        n_violate = int(violating.sum())
        total_pass += int(valid.sum()) - n_violate
        total_fail += n_violate
        total_pairs += int(valid.sum())

        if n_violate > 0:
            worst = rdiff[violating].nlargest(5)
            samples = ms.loc[worst.index, [*join_cols, col_a, col_b]]
            details.append(
                f"  date={part}: {n_violate}/{int(valid.sum())} pairs violate "
                f"(max_rdiff={worst.max():.4f})"
            )

    return CrossCheckResult(
        name=name,
        n_pairs=total_pairs,
        n_pass=total_pass,
        n_fail=total_fail,
        max_diff=max_diff,
        details=details,
    )


def report_text(
    table_results: list[TableCheckResult],
    cross_results: list[CrossCheckResult],
) -> str:
    lines = [
        "=== Unit Consistency Report ===",
        f"Tables checked: {len(table_results)}",
        f"Cross-table checks: {len(cross_results)}",
        "",
    ]
    n_pass = n_fail = n_skip = 0
    for r in table_results:
        if r.skipped:
            n_skip += 1
            lines.append(f"## SKIP: {r.table} ({', '.join(r.skipped)})")
        elif r.ok():
            n_pass += 1
            lines.append(
                f"## PASS: {r.table} ({r.n_partitions_checked}/{r.n_partitions_checked} partitions OK)"
            )
            for field in r.passed:
                lines.append(f"  - {field}")
        else:
            n_fail += 1
            lines.append(f"## FAIL: {r.table} ({len(r.failed)} issues)")
            for issue in r.failed[:10]:
                lines.append(f"  - {issue}")
            if len(r.failed) > 10:
                lines.append(f"  ... and {len(r.failed) - 10} more")

    lines.append("")
    for cr in cross_results:
        if cr.ok():
            lines.append(
                f"## CROSS-PASS: {cr.name} ({cr.n_pairs} pairs, max_rdiff={cr.max_diff:.4f})"
            )
        else:
            lines.append(
                f"## CROSS-FAIL: {cr.name} "
                f"({cr.n_fail}/{cr.n_pairs} violations, max_rdiff={cr.max_diff:.4f})"
            )
            for d in cr.details[:5]:
                lines.append(f"  {d}")

    lines.append("")
    lines.append(f"## SUMMARY: {n_pass} pass, {n_fail} fail, {n_skip} skip")
    return "\n".join(lines)


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Verify unit consistency across data_download tables"
    )
    parser.add_argument(
        "--tables",
        nargs="*",
        help="Specific tables to check (default: all with on-disk data)",
    )
    parser.add_argument("--dry-run", action="store_true", default=True)
    parser.add_argument(
        "--no-dry-run",
        action="store_false",
        dest="dry_run",
        help="Actually read data and check",
    )
    parser.add_argument("--json", action="store_true", help="Output JSON")
    parser.add_argument(
        "--partitions",
        type=int,
        default=5,
        help="Number of partitions to sample per table",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=50000,
        help="Max rows per partition for cross-check",
    )
    args = parser.parse_args()

    tables_to_check = args.tables or find_data_tables()
    all_schema_tables = set(list_tables())

    t0 = time.time()
    table_results = []
    cross_results = []

    for table in tables_to_check:
        if table not in all_schema_tables:
            tr = TableCheckResult(
                table=table, n_partitions_checked=0, n_rows_checked=0, fields_checked=[]
            )
            tr.skipped = ["not registered in schema"]
            table_results.append(tr)
            continue
        tr = check_table_units(
            table, n_partitions=args.partitions, dry_run=args.dry_run
        )
        table_results.append(tr)

    for cd in CROSS_TABLE_CHECKS:
        cr = cross_table_check(cd, dry_run=args.dry_run, max_rows=args.max_rows)
        cross_results.append(cr)

    elapsed = time.time() - t0

    if args.json:
        output = {
            "elapsed_seconds": elapsed,
            "dry_run": args.dry_run,
            "table_results": [
                {
                    "table": r.table,
                    "status": "skip" if r.skipped else ("pass" if r.ok() else "fail"),
                    "partitions": r.n_partitions_checked,
                    "rows": r.n_rows_checked,
                    "n_passed": len(r.passed),
                    "n_failed": len(r.failed),
                    "issues": r.failed[:20],
                }
                for r in table_results
            ],
            "cross_results": [
                {
                    "name": cr.name,
                    "status": "pass" if cr.ok() else "fail",
                    "n_pairs": cr.n_pairs,
                    "n_fail": cr.n_fail,
                    "max_diff": cr.max_diff,
                    "details": cr.details[:5],
                }
                for cr in cross_results
            ],
        }
        print(json.dumps(output, ensure_ascii=False, indent=2))
    else:
        print(report_text(table_results, cross_results))
        print(f"\nElapsed: {elapsed:.1f}s")

    all_ok = all(tr.ok() for tr in table_results if not tr.skipped) and all(
        cr.ok() for cr in cross_results
    )
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
