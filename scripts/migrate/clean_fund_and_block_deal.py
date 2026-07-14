"""修复 fund_list / fund_portfolio / block_deal_summary 表的列漂移问题。

对每张表：
1. 从 analysis_v2.core.schemas 取该表的 CacheTable schema 列清单
2. 遍历 data_cache/market_data/<layer>/<table>/ 下所有分区 parquet
3. 用与 normalizers 一致的列映射规则重命名上游列名（如 ts_code -> fund_code）
4. 丢弃 schema 之外的列
5. 按需要补 _source（缺失时填默认源）
6. 按 schema 列顺序重新整理
7. 原地写回同一文件路径
幂等可重入；ThreadPoolExecutor 并发 8 线程。
"""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from analysis_v2.core.schemas import TABLES

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
MARKET_DATA = REPO_ROOT / "data_cache" / "market_data"

TABLE_CONFIG = {
    "fund_list": {
        "storage_layer": "meta",
        "default_source": "tushare",
        "col_map": {
            "ts_code": "fund_code",
            "symbol": "fund_code",
            "fund_code": "fund_code",
            "name": "name",
            "type": "fund_type",
            "fund_type": "fund_type",
            "management": "management",
            "custodian": "custodian",
            "issue_date": "issue_date",
            "found_date": "found_date",
            "invest_type": "invest_type",
        },
    },
    "fund_portfolio": {
        "storage_layer": "daily",
        "default_source": "tushare",
        "col_map": {
            "ts_code": "fund_code",
            "fund_code": "fund_code",
            "end_date": "date",
            "ann_date": "date",
            "hold_ratio": "weight",
            "stk_mkv_ratio": "weight",
            "stk_float_ratio": "weight",
            "ratio": "weight",
            "hold_amount": "market_value",
            "amount": "market_value",
            "hold_shares": "shares",
            "share": "shares",
            "holding_shares": "shares",
        },
    },
    "block_deal_summary": {
        "storage_layer": "daily",
        "default_source": "akshare",
        "col_map": {
            "交易日期": "date",
            "上证指数": "index_close",
            "指数": "index_close",
            "close": "index_close",
            "上证涨跌幅": "index_change_pct",
            "涨跌幅": "index_change_pct",
            "change_pct": "index_change_pct",
            "成交总额": "total_amount",
            "成交笔数": "total_amount",
            "amount": "total_amount",
            "溢价成交总额": "premium_amount",
            "溢价成交总额占比": "premium_ratio",
            "premium_rate": "premium_ratio",
            "折价成交总额": "discount_amount",
            "折价成交总额占比": "discount_ratio",
        },
    },
}


def _find_partitions(table_name: str, storage_layer: str) -> list[Path]:
    base = MARKET_DATA / storage_layer / table_name
    if not base.exists():
        return []
    return sorted(p for p in base.rglob("data.parquet") if ".bak" not in str(p))


def _clean_partition(
    path: Path, schema_cols: list[str], cfg: dict
) -> tuple[Path, str, int, int]:
    """Returns (path, status, before_cols, after_cols)"""
    try:
        df = pd.read_parquet(path)
        before = list(df.columns)
        col_map = cfg["col_map"]
        df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

        # Dedup any dup-named cols (rename collisions) — keep first
        if df.columns.duplicated().any():
            df = df.loc[:, ~df.columns.duplicated()]

        if "_source" not in df.columns:
            df["_source"] = cfg["default_source"]

        present = [c for c in schema_cols if c in df.columns]
        df = df[present]

        # Reset index if date is the index but needs to be a column
        if "date" in schema_cols and "date" not in df.columns:
            if "date" in df.index.names:
                df = df.reset_index()

        # Coerce date column to datetime if present
        if "date" in df.columns and not pd.api.types.is_datetime64_any_dtype(
            df["date"]
        ):
            df["date"] = pd.to_datetime(df["date"], errors="coerce")

        df.to_parquet(path, index=False)
        return path, "ok", len(before), len(df.columns)
    except Exception as e:
        return path, f"error: {e}", 0, 0


def main() -> None:
    results: dict[str, list[tuple]] = {}
    for table_name, cfg in TABLE_CONFIG.items():
        ct = TABLES.get(table_name)
        if ct is None:
            print(f"[skip] table {table_name!r} not registered in TABLES")
            continue
        schema_cols = list(ct.schema.keys())
        paths = _find_partitions(table_name, cfg["storage_layer"])
        results[table_name] = []
        if not paths:
            print(
                f"[{table_name}] no partitions found at {cfg['storage_layer']}/{table_name}/"
            )
            continue
        with ThreadPoolExecutor(max_workers=8) as ex:
            futures = [ex.submit(_clean_partition, p, schema_cols, cfg) for p in paths]
            for fut in as_completed(futures):
                results[table_name].append(fut.result())
        ok = sum(1 for r in results[table_name] if r[1] == "ok")
        err = sum(1 for r in results[table_name] if r[1] != "ok")
        print(
            f"[{table_name}] cleaned {ok}/{len(paths)} partitions "
            f"(errors={err}); schema_cols={schema_cols}"
        )
        for r in results[table_name]:
            if r[1] != "ok":
                print(f"  ERROR {r[0]}: {r[1]}")


if __name__ == "__main__":
    main()
