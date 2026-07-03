"""Comprehensive data quality audit for analysis_v2/data_cache.

Reads every table under market_data/daily/, compares against the schema defined
in core/schemas/, and reports:
  - Schema deviations per file
  - Source-tag distribution
  - All-null columns
  - Date coverage gaps
  - Outlier / sanity values

Outputs a JSON summary.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

PROJECT_ROOT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
sys.path.insert(0, str(PROJECT_ROOT))

from analysis_v2.core.config import MARKET_DATA_DIR  # noqa: E402
from analysis_v2.core.schemas import TABLES  # noqa: E402

OUT_DIR = PROJECT_ROOT / "data_cache" / "temp" / "diag"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DAILY_ROOT = MARKET_DATA_DIR / "daily"


def _read_one_parquet(path: Path) -> pd.DataFrame | None:
    try:
        # Read as a single ParquetFile (not dataset) so we don't trip over
        # per-file schema drift like timestamp[us] vs dictionary<string>.
        return pq.ParquetFile(path).read().to_pandas()
    except Exception as e:  # pragma: no cover
        print(f"  ! corrupt {path}: {e}", file=sys.stderr)
        return None


def _column_null_ratio(df: pd.DataFrame) -> dict[str, float]:
    n = len(df)
    if n == 0:
        return {c: 1.0 for c in df.columns}
    return {c: float(df[c].isna().sum()) / n for c in df.columns}


def _source_counter(df: pd.DataFrame) -> dict[str, int]:
    if "_source" not in df.columns:
        return {"__no_source_col__": len(df)}
    counts = df["_source"].fillna("__null__").astype(str).value_counts().to_dict()
    return {k: int(v) for k, v in counts.items()}


def _check_schema_deviation(file_cols, expected_cols):
    expected = set(expected_cols)
    actual = set(file_cols)
    return {
        "missing_in_file": sorted(expected - actual),
        "extra_in_file": sorted(actual - expected),
    }


def _date_range(df: pd.DataFrame):
    if "date" not in df.columns or len(df) == 0:
        return None, None
    d = pd.to_datetime(df["date"], errors="coerce").dropna()
    if d.empty:
        return None, None
    return d.min().strftime("%Y-%m-%d"), d.max().strftime("%Y-%m-%d")


def _outlier_sanity(df: pd.DataFrame) -> list[str]:
    issues: list[str] = []
    if "change_pct" in df.columns:
        s = pd.to_numeric(df["change_pct"], errors="coerce").dropna()
        if not s.empty:
            extreme = (s.abs() > 50).sum()
            if extreme:
                issues.append(f"change_pct |x|>50: {int(extreme)} rows (max={s.abs().max():.1f}%)")
    if "close" in df.columns and "pre_close" in df.columns:
        diff = (pd.to_numeric(df["close"], errors="coerce")
                - pd.to_numeric(df["pre_close"], errors="coerce")).abs()
        if not diff.empty:
            big = (diff > 1e6).sum()
            if big:
                issues.append(f"|close-pre_close|>1e6: {int(big)} rows")
    return issues


def audit_table(table_name: str) -> dict:
    schema = TABLES.get_or_none(table_name)
    table_dir = DAILY_ROOT / table_name
    if not table_dir.exists():
        return {"table": table_name, "skipped": True, "reason": "no data dir"}
    parts = sorted(p for p in table_dir.iterdir() if p.is_dir())
    if not schema:
        return {"table": table_name, "skipped": True, "reason": "no schema"}

    expected_cols = list(schema.schema.keys())
    file_schemas: Counter = Counter()
    null_columns: dict[str, float] = {}
    source_counter: Counter = Counter()
    date_min = None
    date_max = None
    row_count = 0
    partition_dates: list[str] = []
    schema_deviations: list[dict] = []
    outliers: list[str] = []
    bad_files: list[str] = []

    for p in parts:
        date_str = p.name.replace("date=", "")
        partition_dates.append(date_str)
        f = p / "data.parquet"
        if not f.exists():
            bad_files.append(f"missing {f}")
            continue
        df = _read_one_parquet(f)
        if df is None or len(df) == 0:
            bad_files.append(str(f))
            continue
        cols = list(df.columns)
        file_schemas[tuple(cols)] += 1
        dev = _check_schema_deviation(cols, expected_cols)
        if dev["missing_in_file"] or dev["extra_in_file"]:
            schema_deviations.append({"file": str(f.relative_to(PROJECT_ROOT)), **dev})
        for c, r in _column_null_ratio(df).items():
            null_columns[c] = null_columns.get(c, 0.0) + r * len(df)
        for k, v in _source_counter(df).items():
            source_counter[k] += v
        dmin, dmax = _date_range(df)
        if dmin and (date_min is None or dmin < date_min):
            date_min = dmin
        if dmax and (date_max is None or dmax > date_max):
            date_max = dmax
        row_count += len(df)
        outliers.extend(_outlier_sanity(df))

    if row_count:
        null_columns = {c: round(v / row_count, 4) for c, v in null_columns.items()}

    date_gaps = None
    if schema.partition_by == "date" and partition_dates:
        s = pd.to_datetime(sorted(partition_dates), errors="coerce").dropna()
        if not s.empty:
            full = pd.date_range(s.min(), s.max(), freq="B")
            actual = set(pd.to_datetime(partition_dates).normalize())
            missing = sorted([d.strftime("%Y-%m-%d") for d in full if d not in actual])
            date_gaps = {
                "present_count": len(partition_dates),
                "expected_business_days": len(full),
                "missing_business_days": missing[:30],
                "missing_count": len(missing),
            }

    return {
        "table": table_name,
        "expected_columns": expected_cols,
        "partition_by": schema.partition_by,
        "partitions": len(parts),
        "rows": row_count,
        "date_range": [date_min, date_max],
        "schema_signatures": [{"cols": list(c), "n_files": n} for c, n in file_schemas.most_common()],
        "schema_deviations": schema_deviations[:10],
        "schema_deviation_count": len(schema_deviations),
        "null_ratio_by_column": dict(sorted(null_columns.items(), key=lambda x: -x[1])),
        "source_distribution": dict(source_counter.most_common()),
        "outliers": outliers[:5],
        "date_gaps": date_gaps,
        "bad_files": bad_files[:10],
    }


def main():
    tables = sorted(p.name for p in DAILY_ROOT.iterdir() if p.is_dir())
    full_report = {"tables": [], "summary": {}}
    for t in tables:
        rep = audit_table(t)
        full_report["tables"].append(rep)
        print(f"  {t}: parts={rep.get('partitions')} rows={rep.get('rows')} "
              f"date_range={rep.get('date_range')} "
              f"schema_devs={rep.get('schema_deviation_count')}")

    summary = {
        "tables_audited": len(full_report["tables"]),
        "tables_with_schema_deviations": sum(
            1 for r in full_report["tables"] if r.get("schema_deviation_count", 0) > 0),
        "tables_with_null_heavy_columns": [],
        "tables_with_source_issues": [],
        "tables_with_date_gaps": [],
    }
    for r in full_report["tables"]:
        if r.get("null_ratio_by_column"):
            heavy = [c for c, ratio in r["null_ratio_by_column"].items() if ratio >= 0.99]
            if heavy:
                summary["tables_with_null_heavy_columns"].append({"table": r["table"], "cols": heavy})
        src = r.get("source_distribution", {})
        if src and ("__null__" in src or "__no_source_col__" in src):
            summary["tables_with_source_issues"].append({"table": r["table"], "src": src})
        if r.get("date_gaps") and r["date_gaps"].get("missing_count", 0) > 0:
            summary["tables_with_date_gaps"].append({
                "table": r["table"],
                "missing": r["date_gaps"]["missing_count"],
                "first_missing": r["date_gaps"]["missing_business_days"][:5],
            })
    full_report["summary"] = summary

    out_json = OUT_DIR / "data_audit_v2.json"
    out_json.write_text(json.dumps(full_report, ensure_ascii=False, indent=2, default=str))
    print(f"\nWritten: {out_json}")
    print("\nSUMMARY:")
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
