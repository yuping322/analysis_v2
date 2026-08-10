"""数据质量验证 — 缓存覆盖率分析 + API 交叉验证"""

from __future__ import annotations

import logging
import random
import time
from datetime import datetime
from typing import Any

import pandas as pd

from analysis_v2.core.config import CACHE_DIR

logger = logging.getLogger(__name__)

TABLE_DIRS = {
    "income": "financial_income",
    "balance": "financial_balance",
    "cashflow": "financial_cashflow",
}

TABLE_LABELS = {"income": "利润表", "balance": "资产负债表", "cashflow": "现金流量表"}

ALL_FIELDS = {
    "income": [
        "total_revenue",
        "operating_revenue",
        "total_operating_cost",
        "operating_cost",
        "sale_expense",
        "admin_expense",
        "financial_expense",
        "research_expense",
        "operating_profit",
        "total_profit",
        "income_tax_expense",
        "net_profit",
        "net_profit_parent",
        "adjusted_net_profit",
        "minority_interest",
        "eps",
        "diluted_eps",
        "asset_impairment_loss",
        "invest_income",
        "non_operating_income",
        "non_operating_expense",
        "interest_expense",
        "interest_income",
        "fair_value_change_income",
    ],
    "balance": [
        "total_assets",
        "total_current_assets",
        "total_non_current_assets",
        "total_liabilities",
        "total_current_liabilities",
        "total_non_current_liabilities",
        "total_equity",
        "equity_parent",
        "current_assets",
        "current_liabilities",
        "cash_equivalents",
        "notes_receivable",
        "accounts_receivable",
        "inventory",
        "prepayments",
        "fixed_assets",
        "construction_in_progress",
        "intangible_assets",
        "long_term_debt",
        "short_term_loan",
        "bonds_payable",
        "total_shares",
        "capital_reserve",
        "surplus_reserve",
        "undistributed_profit",
    ],
    "cashflow": [
        "operating_cf",
        "investing_cf",
        "financing_cf",
        "goods_service_cash",
        "net_increase_cash",
        "employee_cash",
        "tax_cash",
    ],
}


class CacheSource:
    CACHE_DIR = CACHE_DIR / "market_data" / "quarterly"

    def __init__(self):
        self._cache: dict[str, pd.DataFrame | None] = {}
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

    def get_symbol_list(self, table: str) -> list[str]:
        df = self._cache.get(table)
        if df is None or df.empty:
            return []
        return sorted(df["symbol"].unique())

    def get_coverage_report(self, tables: list[str]) -> dict[str, dict]:
        result = {}
        for table in tables:
            df = self._cache.get(table)
            if df is None or df.empty:
                result[table] = {"symbols": 0, "rows": 0, "fields": {}}
                continue
            fields = ALL_FIELDS.get(table, [])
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


def cross_validate_api(
    symbols: list[str], tables: list[str], tolerance: float = 0.05
) -> dict[str, Any]:
    """2026-08-10：曾用的 AKShare/EastMoney 交叉验证源
    （akshare_adapter.py/eastmoney_adapter.py）按用户指示直接删除，
    不迁移——新栈 `data/sources/` 目前没有对应的 get_financial 实时抓取
    实现。跟原来"可用 API 数据源不足"分支复用同一个空结果返回值，
    上游 `run_verify_data_quality` 不需要改动。需要交叉验证时再补。
    """
    del symbols, tables, tolerance
    logger.warning("AKShare/EastMoney 交叉验证源已删除, 跳过交叉验证")
    return {}


def run_verify_data_quality(
    sample_symbols: int = 90,
    tolerance: float = 0.05,
    tables: list[str] | None = None,
    output: str | None = None,
):
    if tables is None:
        tables = ["income", "balance", "cashflow"]

    t0 = time.time()
    logger.info("数据质量验证 (采样 %d 只)", sample_symbols)

    cache = CacheSource()
    coverage_report = cache.get_coverage_report(tables)

    master_symbols = set()
    for table in tables:
        sl = cache.get_symbol_list(table)
        master_symbols.update(sl)
    master_symbols = sorted(master_symbols)
    logger.info("缓存中共 %d 个唯一符号", len(master_symbols))

    random.seed(42)
    sampled = master_symbols[: min(sample_symbols, len(master_symbols))]
    random.shuffle(sampled)
    logger.info("采样 %d 只", len(sampled))

    field_coverage_detail = {}
    coverage_summary = {}
    for table in tables:
        detail = coverage_report.get(table, {})
        field_coverage_detail[table] = detail.get("fields", {})
        avg = sum(detail.get("fields", {}).values()) / max(
            len(detail.get("fields", {})), 1
        )
        coverage_summary[table] = round(avg, 1)

    low_cov_count = 0
    for table in tables:
        for field, rate in field_coverage_detail.get(table, {}).items():
            if rate < 50:
                low_cov_count += 1

    cross_symbols = sampled[:5]
    logger.info("选取 %d 只进行 API 交叉验证: %s", len(cross_symbols), cross_symbols)
    cross_results = cross_validate_api(cross_symbols, tables, tolerance)

    field_agreement = {}
    cross_source_agreement = {}
    for table in tables:
        field_agreement[table] = cross_results.get("field_agreement", {})
        cross_source_agreement[table] = cross_results.get("source_pairs", {})

    elapsed = time.time() - t0
    summary = {
        "elapsed_seconds": round(elapsed, 1),
        "total_symbols": len(master_symbols),
        "sampled_symbols": len(sampled),
        "total_records": sum(coverage_report.get(t, {}).get("rows", 0) for t in tables),
        "low_coverage_count": low_cov_count,
    }

    result = {
        "timestamp": datetime.now().isoformat(),
        "tables": tables,
        "tolerance": tolerance,
        "coverage": coverage_summary,
        "field_coverage_detail": field_coverage_detail,
        "field_agreement": field_agreement,
        "cross_source_agreement": cross_source_agreement,
        "summary": summary,
    }

    if output:
        import json

        with open(output, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        logger.info("报告已保存至: %s", output)

    return result
