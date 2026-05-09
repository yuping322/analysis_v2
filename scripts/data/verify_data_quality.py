#!/usr/bin/env python3
"""数据质量验证脚本

两阶段方案：
  阶段1: 从缓存 parquet 读取全量数据，统计覆盖率（秒级）
  阶段2: 抽 5 只股票用 API 实时交叉验证，比对数值一致性

用法:
    python scripts/data/verify_data_quality.py --symbols 90 --output report.json
    python scripts/data/verify_data_quality.py --symbols 30 --tolerance 0.05
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Any, Set

import pandas as pd

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE))

for _var in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"]:
    os.environ.pop(_var, None)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("verify_data_quality")

from analysis_v2.data.akshare_adapter import AKShareDataSource
from analysis_v2.data.eastmoney_adapter import EastMoneyDataSource

TABLES = ["income", "balance", "cashflow"]
TABLE_LABELS = {"income": "利润表", "balance": "资产负债表", "cashflow": "现金流量表"}
TABLE_DIRS = {
    "income": "financial_income",
    "balance": "financial_balance",
    "cashflow": "financial_cashflow",
}

ALL_FIELDS = {
    "income": [
        "total_revenue", "operating_revenue", "total_operating_cost", "operating_cost",
        "sale_expense", "admin_expense", "financial_expense", "research_expense",
        "operating_profit", "total_profit", "income_tax_expense",
        "net_profit", "net_profit_parent", "adjusted_net_profit", "minority_interest",
        "eps", "diluted_eps", "asset_impairment_loss", "invest_income",
        "non_operating_income", "non_operating_expense",
        "interest_expense", "interest_income", "fair_value_change_income",
    ],
    "balance": [
        "total_assets", "total_current_assets", "total_non_current_assets",
        "total_liabilities", "total_current_liabilities", "total_non_current_liabilities",
        "total_equity", "equity_parent", "current_assets", "current_liabilities",
        "cash_equivalents", "notes_receivable", "accounts_receivable", "inventory",
        "prepayments", "fixed_assets", "construction_in_progress", "intangible_assets",
        "long_term_debt", "short_term_loan", "bonds_payable", "total_shares",
        "capital_reserve", "surplus_reserve", "undistributed_profit",
    ],
    "cashflow": [
        "operating_cf", "investing_cf", "financing_cf",
        "goods_service_cash", "net_increase_cash",
        "employee_cash", "tax_cash",
    ],
}

@dataclass
class SourceResult:
    source: str
    symbol: str
    table: str
    success: bool
    row_count: int = 0
    available_fields: List[str] = field(default_factory=list)
    field_coverage: Dict[str, float] = field(default_factory=dict)
    error: Optional[str] = None
    data: Optional[pd.DataFrame] = field(default_factory=list, repr=False)

@dataclass
class FieldComparison:
    field: str
    sources: List[str]
    values: Dict[str, float]
    agreement: float
    max_diff_pct: float
    within_tolerance: bool

@dataclass
class SymbolResult:
    symbol: str
    results: Dict[str, Dict[str, SourceResult]] = field(default_factory=dict)
    comparisons: Dict[str, List[FieldComparison]] = field(default_factory=dict)

@dataclass
class VerificationReport:
    timestamp: str
    total_symbols: int
    sampled_symbols: int
    tolerance: float
    sources: List[str]
    tables: List[str]
    coverage: Dict[str, Dict[str, float]] = field(default_factory=dict)
    field_coverage_detail: Dict[str, Dict[str, float]] = field(default_factory=dict)
    field_agreement: Dict[str, Dict[str, float]] = field(default_factory=dict)
    cross_source_agreement: Dict[str, Dict[str, float]] = field(default_factory=dict)
    symbol_results: List[Dict] = field(default_factory=list)
    summary: Dict[str, Any] = field(default_factory=dict)


class CacheSource:
    """从 parquet 缓存读取数据，避免 API 调用"""

    CACHE_DIR = BASE / "data_cache" / "market_data" / "quarterly"

    def __init__(self):
        self._cache: Dict[str, Optional[pd.DataFrame]] = {}
        self._load_all()

    def _load_all(self):
        for table, dirname in TABLE_DIRS.items():
            path = self.CACHE_DIR / dirname
            if not path.exists():
                logger.warning("缓存目录不存在: %s", path)
                self._cache[table] = None
                continue
            try:
                if (path / "data.parquet").exists():
                    df = pd.read_parquet(path / "data.parquet")
                else:
                    dfs = []
                    for p in path.glob("report_date=*/data.parquet"):
                        dfs.append(pd.read_parquet(p))
                    df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
                self._cache[table] = df
            except Exception as e:
                logger.warning("读取缓存 %s 失败: %s", dirname, e)
                self._cache[table] = None

    def get_data(self, table: str) -> Optional[pd.DataFrame]:
        return self._cache.get(table)

    def get_symbol_data(self, symbol: str, table: str) -> Optional[pd.DataFrame]:
        df = self._cache.get(table)
        if df is None or df.empty:
            return None
        sym_str = str(symbol).replace(".SH", "").replace(".SZ", "")
        sub = df[df["symbol"] == sym_str]
        return sub if not sub.empty else None

    def get_symbol_list(self, table: str) -> List[str]:
        df = self._cache.get(table)
        if df is None or df.empty:
            return []
        return sorted(df["symbol"].unique())

    def get_coverage_report(self, tables: List[str]) -> Dict[str, dict]:
        result = {}
        for table in tables:
            df = self._cache.get(table)
            if df is None or df.empty:
                result[table] = {"symbols": 0, "rows": 0, "fields": {}}
                continue
            fields = ALL_FIELDS.get(table, [])
            available = [f for f in fields if f in df.columns]
            cov = {}
            for f in fields:
                if f in df.columns:
                    pct = 100.0 * df[f].notna().sum() / len(df)
                else:
                    pct = 0.0
                cov[f] = round(pct, 1)
            result[table] = {
                "symbols": df["symbol"].nunique(),
                "rows": len(df),
                "fields": cov,
            }
        return result


# ── 阶段2: API 交叉验证（仅 5 只） ──────────────────────────────────────────────

def cross_validate_api(symbols: List[str], tables: List[str],
                        tolerance: float = 0.05) -> Dict[str, Any]:
    """用 AKShare + EastMoney API 实时获取数据进行交叉验证"""
    from analysis_v2.data.akshare_adapter import AKShareDataSource
    from analysis_v2.data.eastmoney_adapter import EastMoneyDataSource

    sources = {}
    for name, cls in [("AKShare", AKShareDataSource), ("EastMoney", EastMoneyDataSource)]:
        try:
            sources[name] = cls()
        except Exception as e:
            logger.warning("初始化 %s 失败: %s", name, e)

    if len(sources) < 2:
        logger.warning("可用 API 数据源不足, 跳过交叉验证")
        return {}

    results: Dict[str, SymbolResult] = {}

    for symbol in symbols:
        sr = SymbolResult(symbol=symbol)
        for table in tables:
            sr.results[table] = {}
            for src_name, ds in sources.items():
                res = SourceResult(source=src_name, symbol=symbol, table=table, success=False)
                try:
                    df = ds.get_financial(symbol, table, "quarterly")
                    if df is not None and not df.empty:
                        res.success = True
                        res.row_count = len(df)
                        res.data = df
                        std_fields = [c for c in ALL_FIELDS.get(table, []) if c in df.columns]
                        res.available_fields = std_fields
                except Exception as e:
                    res.error = f"{type(e).__name__}: {e}"
                sr.results[table][src_name] = res
        results[symbol] = sr

    field_agreement: Dict[str, List[float]] = {}
    source_pairs: Dict[str, List[float]] = {}

    for symbol, sr in results.items():
        for table in tables:
            table_results = sr.results.get(table, {})
            valid = {s: r for s, r in table_results.items() if r.success and r.data is not None}
            if len(valid) < 2:
                continue
            common = set.intersection(
                *[set(r.available_fields) for r in valid.values()]
            )
            key_fields = [f for f in common if f in ALL_FIELDS.get(table, [])]
            for field in key_fields:
                values = {}
                for src_name, r in valid.items():
                    s = r.data[field].dropna()
                    if not s.empty:
                        v = float(s.iloc[-1])
                        if v != 0:
                            values[src_name] = v
                if len(values) < 2:
                    continue
                src_list = list(values.keys())
                max_v, min_v = max(values.values()), min(values.values())
                if max_v == 0:
                    continue
                max_diff = abs(max_v - min_v) / abs(max_v)
                agree = 0
                total = 0
                for i in range(len(src_list)):
                    for j in range(i + 1, len(src_list)):
                        total += 1
                        v1, v2 = values[src_list[i]], values[src_list[j]]
                        if max(abs(v1), abs(v2)) == 0:
                            continue
                        if abs(v1 - v2) / max(abs(v1), abs(v2)) <= tolerance:
                            agree += 1
                if field not in field_agreement:
                    field_agreement[field] = []
                field_agreement[field].append(agree / total if total > 0 else 0)
                for i, s1 in enumerate(src_list):
                    for s2 in src_list[i+1:]:
                        pk = f"{s1}|{s2}"
                        if pk not in source_pairs:
                            source_pairs[pk] = []
                        v1, v2 = values[s1], values[s2]
                        if max(abs(v1), abs(v2)) != 0:
                            source_pairs[pk].append(
                                1.0 if abs(v1 - v2) / max(abs(v1), abs(v2)) <= tolerance else 0.0
                            )

    return {
        "field_agreement": {f: round(sum(r)/len(r)*100, 1) for f, r in field_agreement.items()},
        "source_pairs": {p: round(sum(r)/len(r)*100, 1) for p, r in source_pairs.items()},
    }


def print_report(report: VerificationReport):
    print("\n" + "=" * 70)
    print("  数据质量验证报告")
    print("=" * 70)
    print(f"  时间: {report.timestamp}")
    print(f"  采样: {report.sampled_symbols} 只股票")
    print(f"  容差: {report.tolerance * 100:.0f}%")
    print(f"  报表类型: {', '.join(report.tables)}")
    print("-" * 70)

    print("\n  【字段覆盖率】(缓存全量统计)")
    for table in report.tables:
        label = TABLE_LABELS.get(table, table)
        cov = report.coverage.get(table, {})
        if not cov:
            continue
        print(f"\n  {label}:")
        sorted_f = sorted(cov.items(), key=lambda x: x[1], reverse=True)
        for field, rate in sorted_f:
            bar = "#" * int(rate / 10) + "." * (10 - int(rate / 10))
            status = "✓" if rate >= 90 else ("!" if rate >= 50 else "✗")
            print(f"    {field:<30} [{bar}] {rate:5.1f}% {status}")

    print("\n  【API 交叉验证】(5% 容差)")
    for table in report.tables:
        agreements = report.field_agreement.get(table, {})
        if not agreements:
            continue
        print(f"\n  {TABLE_LABELS.get(table, table)} 字段一致性:")
        for field, rate in sorted(agreements.items(), key=lambda x: x[1], reverse=True):
            bar = "#" * int(rate / 10) + "." * (10 - int(rate / 10))
            status = "✓" if rate >= 80 else "✗"
            print(f"    {field:<30} [{bar}] {rate:5.1f}% {status}")

    for table in report.tables:
        pairs = report.cross_source_agreement.get(table, {})
        if not pairs:
            continue
        print(f"\n  {TABLE_LABELS.get(table, table)} 跨源一致性:")
        for pair, rate in sorted(pairs.items(), key=lambda x: x[1], reverse=True):
            bar = "#" * int(rate / 10) + "." * (10 - int(rate / 10))
            status = "✓" if rate >= 80 else "✗"
            print(f"    {pair:<25} [{bar}] {rate:5.1f}% {status}")

    print("\n" + "-" * 70)
    s = report.summary
    print(f"  总计: {s.get('total_symbols', 0)} 只股票, "
          f"{s.get('total_records', 0)} 条记录")
    print(f"  低覆盖率字段 (<50%): {s.get('low_coverage_count', 0)}")
    print(f"  交叉验证字段: {s.get('cross_validated_fields', 0)} 个")
    print(f"  耗时: {s.get('elapsed_seconds', 0):.1f}秒")
    print("=" * 70 + "\n")


def save_report(report: VerificationReport, output_path: str):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_dict = {
        "timestamp": report.timestamp,
        "total_symbols": report.total_symbols,
        "sampled_symbols": report.sampled_symbols,
        "tolerance": report.tolerance,
        "tables": report.tables,
        "coverage": report.coverage,
        "field_coverage_detail": report.field_coverage_detail,
        "field_agreement": report.field_agreement,
        "cross_source_agreement": report.cross_source_agreement,
        "symbol_results": report.symbol_results,
        "summary": report.summary,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report_dict, f, ensure_ascii=False, indent=2)
    logger.info("报告已保存至: %s", output_path)


def main():
    parser = argparse.ArgumentParser(
        description="数据质量验证：缓存分析 + API 交叉验证",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python scripts/data/verify_data_quality.py --symbols 90 --output report.json
  python scripts/data/verify_data_quality.py --symbols 30 --tolerance 0.05
        """,
    )
    parser.add_argument("--symbols", "-n", type=int, default=90, help="采样股票数量")
    parser.add_argument("--tolerance", "-t", type=float, default=0.05, help="比对容差")
    parser.add_argument(
        "--tables", nargs="+", choices=["income", "balance", "cashflow"],
        default=["income", "balance", "cashflow"],
    )
    parser.add_argument("--output", "-o", type=str, default=None)
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    t0 = time.time()
    logger.info("=" * 60)
    logger.info("数据质量验证 (采样 %d 只)", args.symbols)
    logger.info("=" * 60)

    # ── 阶段1: 缓存分析 ──
    logger.info("阶段1: 读取缓存数据...")
    cache = CacheSource()

    coverage_report = cache.get_coverage_report(args.tables)

    # 采样符号
    master_symbols = set()
    for table in args.tables:
        sl = cache.get_symbol_list(table)
        master_symbols.update(sl)
    master_symbols = sorted(master_symbols)
    logger.info("  缓存中共 %d 个唯一符号", len(master_symbols))

    random.seed(42)
    sampled = master_symbols[:min(args.symbols, len(master_symbols))]
    random.shuffle(sampled)
    logger.info("  采样 %d 只", len(sampled))

    # 构建覆盖率报告
    report = VerificationReport(
        timestamp=datetime.now().isoformat(),
        total_symbols=len(master_symbols),
        sampled_symbols=len(sampled),
        tolerance=args.tolerance,
        sources=[],
        tables=args.tables,
    )

    for table in args.tables:
        detail = coverage_report.get(table, {})
        report.field_coverage_detail[table] = detail.get("fields", {})
        avg = sum(detail.get("fields", {}).values()) / max(len(detail.get("fields", {})), 1)
        report.coverage[table] = {"Cache": round(avg, 1)}

    low_cov_count = 0
    for table in args.tables:
        for field, rate in report.field_coverage_detail.get(table, {}).items():
            if rate < 50:
                low_cov_count += 1

    # ── 阶段2: API 交叉验证 ──
    logger.info("阶段2: API 交叉验证...")
    cross_symbols = sampled[:5]
    logger.info("  选取 %d 只进行 API 交叉验证: %s", len(cross_symbols), cross_symbols)
    cross_results = cross_validate_api(cross_symbols, args.tables, args.tolerance)

    for table in args.tables:
        report.field_agreement[table] = cross_results.get("field_agreement", {})
        report.cross_source_agreement[table] = cross_results.get("source_pairs", {})

    elapsed = time.time() - t0
    report.summary = {
        "elapsed_seconds": round(elapsed, 1),
        "total_symbols": len(master_symbols),
        "sampled_symbols": len(sampled),
        "total_records": sum(
            coverage_report.get(t, {}).get("rows", 0) for t in args.tables
        ),
        "low_coverage_count": low_cov_count,
        "cross_validated_fields": sum(
            len(cross_results.get("field_agreement", {})) for _ in args.tables
        ),
    }

    print_report(report)

    if args.output:
        save_report(report, args.output)

    cov_ok = all(
        report.coverage.get(t, {}).get("Cache", 0) >= 70
        for t in args.tables
    )
    return 0 if cov_ok else 1


if __name__ == "__main__":
    sys.exit(main())
