"""
全接口测试脚本 - 跨数据源对比

对所有数据接口在所有可用数据源上进行测试，比较返回数据的
列名、行数、数据类型，生成对比报告。

用法:
    python3 test_all_interfaces.py

Note: This is a standalone script, not a pytest test module.
"""

import sys
import os
import time
import types as pytypes
import importlib.util
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from analysis_v2.core.config import DEFAULT_DATA_SOURCE
from analysis_v2.data.abstract_data_source import AbstractDataSource, DataSourceContext
from analysis_v2.data.mock_adapter import MockDataSource
from analysis_v2.data.baostock_adapter import BaoStockDataSource
from analysis_v2.data.efinance_adapter import EFinanceDataSource
from analysis_v2.data.tushare_adapter import TushareDataSource

import pytest
pytestmark = pytest.mark.skip(reason="Standalone script, not a pytest test module")

ADAPTERS = {"mock": MockDataSource}

try:
    ADAPTERS["baostock"] = BaoStockDataSource
    print(f"  已加载数据源: baostock (BaoStockDataSource)")
except Exception as e:
    print(f"  跳过数据源: baostock ({type(e).__name__}: {e})")

try:
    ADAPTERS["efinance"] = EFinanceDataSource
    print(f"  已加载数据源: efinance (EFinanceDataSource)")
except Exception as e:
    print(f"  跳过数据源: efinance ({type(e).__name__}: {e})")

try:
    ADAPTERS["tushare"] = TushareDataSource
    print(f"  已加载数据源: tushare (TushareDataSource)")
except Exception as e:
    print(f"  跳过数据源: tushare ({type(e).__name__}: {e})")


# ============================================================================
# 配置
# ============================================================================

TEST_SYMBOL = "000001"
TEST_INDEX = "000300"
TEST_INDUSTRY = "银行"
TEST_DATE = "2024-06-15"
TEST_START = "2024-01-01"
TEST_END = "2024-06-30"
TEST_COUNT = 10
TEST_SYMBOLS = ["000001", "000002", "600000"]


@dataclass
class TestResult:
    interface: str
    source: str
    status: str = "pending"
    error: str = ""
    rows: int = 0
    columns: List[str] = field(default_factory=list)
    dtypes: Dict[str, str] = field(default_factory=dict)
    elapsed_ms: float = 0
    sample: str = ""


@dataclass
class ComparisonReport:
    interface: str
    results: List[TestResult] = field(default_factory=list)

    @property
    def column_sets(self) -> Dict[str, set]:
        return {r.source: set(r.columns) for r in self.results if r.status == "success"}

    @property
    def common_columns(self) -> set:
        sets = self.column_sets.values()
        if not sets:
            return set()
        result = set(next(iter(sets)))
        for s in sets:
            result &= s
        return result

    @property
    def all_columns(self) -> set:
        result = set()
        for s in self.column_sets.values():
            result |= s
        return result


# ============================================================================
# 接口定义
# ============================================================================

def build_interface_tests():
    tests = []

    # --- 行情数据 (4个) ---
    tests.append(("get_stock_daily",
        lambda ds: ds.get_stock_daily(TEST_SYMBOL, start_date=TEST_START, end_date=TEST_END, count=TEST_COUNT)))

    tests.append(("get_stock_daily",
        lambda ds: ds.get_stock_daily(TEST_SYMBOLS, count=TEST_COUNT)))

    tests.append(("get_stock_minute",
        lambda ds: ds.get_stock_minute(TEST_SYMBOL, date="2024-06-14", freq="5min")))

    tests.append(("get_call_auction",
        lambda ds: ds.get_call_auction(TEST_SYMBOL, date="2024-06-14")))

    # --- 估值数据 (3个) ---
    tests.append(("get_valuation",
        lambda ds: ds.get_valuation(TEST_SYMBOL, start_date=TEST_START, end_date=TEST_END)))

    tests.append(("get_valuation",
        lambda ds: ds.get_valuation(TEST_SYMBOLS, start_date=TEST_START, end_date=TEST_END)))

    tests.append(("get_index_valuation",
        lambda ds: ds.get_index_valuation(TEST_INDEX, start_date=TEST_START, end_date=TEST_END)))

    # --- 财务数据 (5个) ---
    tests.append(("get_financial_income",
        lambda ds: ds.get_financial(TEST_SYMBOL, table="income", period="quarterly")))

    tests.append(("get_financial_balance",
        lambda ds: ds.get_financial(TEST_SYMBOL, table="balance", period="quarterly")))

    tests.append(("get_financial_cashflow",
        lambda ds: ds.get_financial(TEST_SYMBOL, table="cashflow", period="quarterly")))

    tests.append(("get_finance_indicators",
        lambda ds: ds.get_finance_indicators(TEST_SYMBOL, start_date=TEST_START, end_date=TEST_END)))

    tests.append(("get_dividend",
        lambda ds: ds.get_dividend(TEST_SYMBOL)))

    # --- 指数与行业 (5个) ---
    tests.append(("get_index_daily",
        lambda ds: ds.get_index_daily(TEST_INDEX, start_date=TEST_START, end_date=TEST_END, count=TEST_COUNT)))

    tests.append(("get_index_components",
        lambda ds: ds.get_index_components(TEST_INDEX, date="2024-06-14")))

    tests.append(("get_industry_daily",
        lambda ds: ds.get_industry_daily(TEST_INDUSTRY, start_date=TEST_START, end_date=TEST_END)))

    tests.append(("get_industry_list",
        lambda ds: ds.get_industry_list(level="sw_l1")))

    tests.append(("get_industry_classification",
        lambda ds: ds.get_industry_classification(TEST_SYMBOLS, level="sw_l1")))

    # --- 宏观与情绪 (7个) ---
    tests.append(("get_bond_yield",
        lambda ds: ds.get_bond_yield(start_date=TEST_START, end_date=TEST_END)))

    tests.append(("get_market_spot",
        lambda ds: ds.get_market_spot(date="2024-06-14")))

    tests.append(("get_money_flow",
        lambda ds: ds.get_money_flow(TEST_SYMBOL, start_date=TEST_START, end_date=TEST_END)))

    tests.append(("get_north_money",
        lambda ds: ds.get_north_money(start_date=TEST_START, end_date=TEST_END)))

    tests.append(("get_north_money_holdings",
        lambda ds: ds.get_north_money_holdings(TEST_SYMBOL, start_date=TEST_START, end_date=TEST_END)))

    tests.append(("get_analyst_forecast",
        lambda ds: ds.get_analyst_forecast(TEST_SYMBOL, start_date=TEST_START, end_date=TEST_END)))

    tests.append(("get_shareholder_data",
        lambda ds: ds.get_shareholder_data(TEST_SYMBOL, start_date=TEST_START, end_date=TEST_END)))

    # --- 辅助数据 (5个) ---
    tests.append(("get_trading_calendar",
        lambda ds: ds.get_trading_calendar(start_date=TEST_START, end_date=TEST_END)))

    tests.append(("get_stock_info",
        lambda ds: ds.get_stock_info(TEST_SYMBOL)))

    tests.append(("get_ah_premium",
        lambda ds: ds.get_ah_premium(TEST_SYMBOL, start_date=TEST_START, end_date=TEST_END)))

    tests.append(("get_margin_trading",
        lambda ds: ds.get_margin_trading(TEST_SYMBOL, start_date=TEST_START, end_date=TEST_END)))

    tests.append(("get_limit_list",
        lambda ds: ds.get_limit_list(TEST_SYMBOL, start_date=TEST_START, end_date=TEST_END)))

    # --- 交易事件 (7个) ---
    tests.append(("get_dragon_tiger_list",
        lambda ds: ds.get_dragon_tiger_list(date="2024-06-14")))

    tests.append(("get_dragon_tiger_summary",
        lambda ds: ds.get_dragon_tiger_summary(TEST_SYMBOL, start_date=TEST_START, end_date=TEST_END)))

    tests.append(("get_limit_up_pool",
        lambda ds: ds.get_limit_up_pool(date="2024-06-14")))

    tests.append(("get_limit_down_pool",
        lambda ds: ds.get_limit_down_pool(date="2024-06-14")))

    tests.append(("get_limit_stats",
        lambda ds: ds.get_limit_stats(start_date=TEST_START, end_date=TEST_END)))

    tests.append(("get_block_deal",
        lambda ds: ds.get_block_deal(TEST_SYMBOL, start_date=TEST_START, end_date=TEST_END)))

    tests.append(("get_block_deal_summary",
        lambda ds: ds.get_block_deal_summary(date="2024-06-14")))

    # --- 公司事件 (7个) ---
    tests.append(("get_equity_pledge",
        lambda ds: ds.get_equity_pledge(TEST_SYMBOL, start_date=TEST_START, end_date=TEST_END)))

    tests.append(("get_restricted_release",
        lambda ds: ds.get_restricted_release(start_date=TEST_START, end_date=TEST_END)))

    tests.append(("get_goodwill_data",
        lambda ds: ds.get_goodwill_data(TEST_SYMBOL, start_date=TEST_START, end_date=TEST_END)))

    tests.append(("get_repurchase_data",
        lambda ds: ds.get_repurchase_data(TEST_SYMBOL, start_date=TEST_START, end_date=TEST_END)))

    tests.append(("get_performance_forecast",
        lambda ds: ds.get_performance_forecast(TEST_SYMBOL, start_date=TEST_START, end_date=TEST_END)))

    tests.append(("get_performance_express",
        lambda ds: ds.get_performance_express(TEST_SYMBOL, start_date=TEST_START, end_date=TEST_END)))

    tests.append(("get_institutional_research",
        lambda ds: ds.get_institutional_research(TEST_SYMBOL, start_date=TEST_START, end_date=TEST_END)))

    # --- 板块与概念 (5个) ---
    tests.append(("get_concept_list",
        lambda ds: ds.get_concept_list()))

    tests.append(("get_concept_constituents",
        lambda ds: ds.get_concept_constituents("885602")))

    tests.append(("get_stock_industry",
        lambda ds: ds.get_stock_industry(TEST_SYMBOL)))

    tests.append(("get_name_history",
        lambda ds: ds.get_name_history(TEST_SYMBOL)))

    tests.append(("get_st_stocks",
        lambda ds: ds.get_st_stocks()))

    # --- 基金与可转债 (7个) ---
    tests.append(("get_etf_list",
        lambda ds: ds.get_etf_list()))

    tests.append(("get_etf_hist",
        lambda ds: ds.get_etf_hist("510300", start_date=TEST_START, end_date=TEST_END)))

    tests.append(("get_fund_nav",
        lambda ds: ds.get_fund_nav("000001", start_date=TEST_START, end_date=TEST_END)))

    tests.append(("get_convert_bond_list",
        lambda ds: ds.get_convert_bond_list()))

    tests.append(("get_convert_bond_hist",
        lambda ds: ds.get_convert_bond_hist("127045", start_date=TEST_START, end_date=TEST_END)))

    tests.append(("get_fund_portfolio",
        lambda ds: ds.get_fund_portfolio("000001")))

    tests.append(("get_lof_list",
        lambda ds: ds.get_lof_list()))

    # --- 宏观扩展 (12个) ---
    tests.append(("get_macro_indicator_shibor",
        lambda ds: ds.get_macro_indicator("shibor", start_date=TEST_START, end_date=TEST_END)))

    tests.append(("get_cpi_data",
        lambda ds: ds.get_cpi_data(start_date="2023-01-01", end_date=TEST_END)))

    tests.append(("get_ppi_data",
        lambda ds: ds.get_ppi_data(start_date="2023-01-01", end_date=TEST_END)))

    tests.append(("get_pmi_index",
        lambda ds: ds.get_pmi_index(start_date="2023-01-01", end_date=TEST_END)))

    tests.append(("get_m2_supply",
        lambda ds: ds.get_m2_supply(start_date="2023-01-01", end_date=TEST_END)))

    tests.append(("get_gdp",
        lambda ds: ds.get_gdp(start_date="2023-01-01", end_date=TEST_END)))

    tests.append(("get_gold_price",
        lambda ds: ds.get_gold_price(start_date=TEST_START, end_date=TEST_END)))

    tests.append(("get_crude_oil",
        lambda ds: ds.get_crude_oil(start_date=TEST_START, end_date=TEST_END)))

    tests.append(("get_shibor_rate",
        lambda ds: ds.get_shibor_rate(start_date=TEST_START, end_date=TEST_END)))

    tests.append(("get_social_financing",
        lambda ds: ds.get_social_financing(start_date="2023-01-01", end_date=TEST_END)))

    tests.append(("get_foreign_trade",
        lambda ds: ds.get_foreign_trade(start_date="2023-01-01", end_date=TEST_END)))

    tests.append(("get_currency_exchange_rate",
        lambda ds: ds.get_currency_exchange_rate(start_date=TEST_START, end_date=TEST_END)))

    tests.append(("get_macro_series",
        lambda ds: ds.get_macro_series(["cpi", "pmi"], start_date="2023-01-01", end_date=TEST_END)))

    # --- 股东深度 (4个) ---
    tests.append(("get_top_shareholders",
        lambda ds: ds.get_top_shareholders(TEST_SYMBOL, start_date=TEST_START, end_date=TEST_END)))

    tests.append(("get_top10_float_shareholders",
        lambda ds: ds.get_top10_float_shareholders(TEST_SYMBOL, start_date=TEST_START, end_date=TEST_END)))

    tests.append(("get_institution_holdings",
        lambda ds: ds.get_institution_holdings(TEST_SYMBOL, start_date=TEST_START, end_date=TEST_END)))

    tests.append(("get_shareholder_changes",
        lambda ds: ds.get_shareholder_changes(TEST_SYMBOL, start_date=TEST_START, end_date=TEST_END)))

    return tests


# ============================================================================
# 测试执行
# ============================================================================

def safe_str(val, max_len=120):
    s = str(val)
    if len(s) > max_len:
        return s[:max_len] + "..."
    return s


def test_interface(interface_name, test_fn, source_name, source):
    result = TestResult(interface=interface_name, source=source_name)

    t0 = time.time()
    try:
        data = test_fn(source)
        result.elapsed_ms = (time.time() - t0) * 1000

        if isinstance(data, pd.DataFrame):
            result.status = "success"
            result.rows = len(data)
            result.columns = list(data.columns)
            result.dtypes = {col: str(dtype) for col, dtype in data.dtypes.items()}
            if len(data) > 0:
                result.sample = safe_str(data.head(1).to_dict(orient="records")[0])

        elif isinstance(data, dict):
            result.status = "success"
            result.rows = 1
            result.columns = list(data.keys())
            result.dtypes = {k: str(type(v).__name__) for k, v in data.items()}
            result.sample = safe_str(data)

        elif isinstance(data, list):
            result.status = "success"
            result.rows = len(data)
            result.columns = ["items"]
            if len(data) > 0:
                result.sample = safe_str(data[:3])

        elif isinstance(data, pd.DatetimeIndex):
            result.status = "success"
            result.rows = len(data)
            result.columns = ["date"]
            if len(data) > 0:
                result.sample = safe_str(data[:3].tolist())

        elif isinstance(data, pd.Series):
            result.status = "success"
            result.rows = len(data)
            result.columns = ["value"]
            result.sample = safe_str(data.head(3).to_dict())

        else:
            result.status = "success"
            result.rows = 1
            result.columns = ["value"]
            result.sample = safe_str(data)

    except NotImplementedError as e:
        result.status = "not_implemented"
        result.error = str(e)
        result.elapsed_ms = (time.time() - t0) * 1000

    except Exception as e:
        result.status = "error"
        result.error = f"{type(e).__name__}: {e}"
        result.elapsed_ms = (time.time() - t0) * 1000

    return result


def run_tests(sources):
    interface_tests = build_interface_tests()
    reports = {}

    for iface_name, test_fn in interface_tests:
        if iface_name not in reports:
            reports[iface_name] = ComparisonReport(interface=iface_name)

    total = len(interface_tests) * len(sources)
    current = 0

    for source_name in sources:
        print(f"\n{'='*70}")
        print(f"  数据源: {source_name}")
        print(f"{'='*70}")

        try:
            if source_name not in ADAPTERS:
                raise RuntimeError(f"数据源 {source_name} 不可用")
            source_cls = ADAPTERS[source_name]
            source = source_cls()
        except Exception as e:
            print(f"  [跳过] 无法初始化数据源 {source_name}: {e}")
            for iface_name in reports:
                r = TestResult(interface=iface_name, source=source_name,
                               status="error", error=f"初始化失败: {e}")
                reports[iface_name].results.append(r)
            continue

        for iface_name, test_fn in interface_tests:
            current += 1
            r = test_interface(iface_name, test_fn, source_name, source)
            reports[iface_name].results.append(r)

            status_icon = {
                "success": "OK",
                "error": "ERR",
                "not_implemented": "N/A",
            }.get(r.status, "???")

            info = ""
            if r.status == "success":
                info = f"{r.rows} rows, {len(r.columns)} cols"
            elif r.status == "error":
                info = r.error[:80]

            print(f"  [{current}/{total}] {status_icon:4s} {iface_name:35s} {info}")

    return reports


# ============================================================================
# 报告生成
# ============================================================================

def generate_summary(reports, sources):
    lines = []
    lines.append("=" * 80)
    lines.append("  全接口跨数据源测试报告")
    lines.append(f"  时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"  数据源: {', '.join(sources)}")
    lines.append(f"  测试接口数: {len(reports)}")
    lines.append("=" * 80)

    # 统计概览
    success_counts = {s: 0 for s in sources}
    error_counts = {s: 0 for s in sources}
    nimpl_counts = {s: 0 for s in sources}

    for report in reports.values():
        for r in report.results:
            if r.source not in success_counts:
                success_counts[r.source] = 0
                error_counts[r.source] = 0
                nimpl_counts[r.source] = 0
            if r.status == "success":
                success_counts[r.source] += 1
            elif r.status == "error":
                error_counts[r.source] += 1
            elif r.status == "not_implemented":
                nimpl_counts[r.source] += 1

    lines.append("\n--- 数据源覆盖概览 ---\n")
    header = f"{'数据源':<15} {'成功':>8} {'未实现':>8} {'错误':>8} {'覆盖接口':>10}"
    lines.append(header)
    lines.append("-" * 55)
    for s in sources:
        total = success_counts.get(s, 0) + error_counts.get(s, 0) + nimpl_counts.get(s, 0)
        lines.append(f"{s:<15} {success_counts.get(s, 0):>8} {nimpl_counts.get(s, 0):>8} {error_counts.get(s, 0):>8} {total:>10}")

    # 按分类统计
    categories = {
        "行情数据 (4)": ["get_stock_daily", "get_stock_minute", "get_call_auction"],
        "估值数据 (2)": ["get_valuation", "get_index_valuation"],
        "财务数据 (5)": ["get_financial_income", "get_financial_balance", "get_financial_cashflow",
                         "get_finance_indicators", "get_dividend"],
        "指数与行业 (5)": ["get_index_daily", "get_index_components", "get_industry_daily",
                          "get_industry_list", "get_industry_classification"],
        "宏观与情绪 (7)": ["get_bond_yield", "get_market_spot", "get_money_flow", "get_north_money",
                           "get_north_money_holdings", "get_analyst_forecast", "get_shareholder_data"],
        "辅助数据 (5)": ["get_trading_calendar", "get_stock_info", "get_ah_premium",
                         "get_margin_trading", "get_limit_list"],
        "交易事件 (7)": ["get_dragon_tiger_list", "get_dragon_tiger_summary", "get_limit_up_pool",
                         "get_limit_down_pool", "get_limit_stats", "get_block_deal", "get_block_deal_summary"],
        "公司事件 (7)": ["get_equity_pledge", "get_restricted_release", "get_goodwill_data",
                         "get_repurchase_data", "get_performance_forecast", "get_performance_express",
                         "get_institutional_research"],
        "板块与概念 (5)": ["get_concept_list", "get_concept_constituents", "get_stock_industry",
                           "get_name_history", "get_st_stocks"],
        "基金与可转债 (7)": ["get_etf_list", "get_etf_hist", "get_fund_nav",
                             "get_convert_bond_list", "get_convert_bond_hist",
                             "get_fund_portfolio", "get_lof_list"],
        "宏观扩展 (13)": ["get_macro_indicator_shibor", "get_cpi_data", "get_ppi_data",
                          "get_pmi_index", "get_m2_supply", "get_gdp", "get_gold_price",
                          "get_crude_oil", "get_shibor_rate", "get_social_financing",
                          "get_foreign_trade", "get_currency_exchange_rate", "get_macro_series"],
        "股东深度 (4)": ["get_top_shareholders", "get_top10_float_shareholders",
                         "get_institution_holdings", "get_shareholder_changes"],
    }

    lines.append("\n--- 按分类详细结果 ---\n")
    for cat_name, cat_interfaces in categories.items():
        lines.append(f"\n{'='*70}")
        lines.append(f"  {cat_name}")
        lines.append(f"{'='*70}")

        for iface_name in cat_interfaces:
            if iface_name not in reports:
                continue
            report = reports[iface_name]
            lines.append(f"\n  接口: {iface_name}")

            for r in report.results:
                status = {
                    "success": "SUCCESS",
                    "error": "ERROR",
                    "not_implemented": "NOT_IMPL",
                }.get(r.status, r.status)

                line = f"    [{r.source:<12}] {status}"
                if r.status == "success":
                    line += f"  ({r.rows} rows, {len(r.columns)} cols, {r.elapsed_ms:.0f}ms)"
                    if r.columns:
                        cols_display = ', '.join(r.columns[:12])
                        if len(r.columns) > 12:
                            cols_display += f" ... (+{len(r.columns) - 12})"
                        line += f"\n      列: {cols_display}"
                    if r.sample:
                        line += f"\n      示例: {r.sample[:150]}"
                elif r.status == "error":
                    line += f"  {r.error[:120]}"

                lines.append(line)

            # 列名对比 (当有多个源成功时)
            successful = [r for r in report.results if r.status == "success"]
            if len(successful) >= 2:
                col_sets = {r.source: set(r.columns) for r in successful}
                common = set.intersection(*col_sets.values())
                all_cols = set.union(*col_sets.values())
                unique = all_cols - common

                lines.append(f"    列名对比:")
                lines.append(f"      共有列 ({len(common)}): {', '.join(sorted(common))[:200]}")
                if unique:
                    for src in sorted(col_sets.keys()):
                        cols = col_sets[src]
                        src_unique = cols - common
                        if src_unique:
                            lines.append(f"      [{src}] 独有: {', '.join(sorted(src_unique))}")

    # 错误汇总
    lines.append("\n\n--- 错误汇总 ---\n")
    error_found = False
    for report in reports.values():
        for r in report.results:
            if r.status == "error":
                error_found = True
                lines.append(f"  [{r.source:<12}] {r.interface}: {r.error[:150]}")
    if not error_found:
        lines.append("  无错误")

    # 耗时统计
    lines.append("\n\n--- 各接口耗时对比 (ms) ---\n")
    src_header = " ".join(f"{s:>12}" for s in sources)
    lines.append(f"{'接口':<35} {src_header}")
    lines.append("-" * (35 + 13 * len(sources)))
    for iface_name, report in sorted(reports.items()):
        times = {}
        for r in report.results:
            if r.status == "success":
                times[r.source] = f"{r.elapsed_ms:.0f}"
            else:
                times[r.source] = "-"
        time_str = " ".join(f"{times.get(s, '-'):>12}" for s in sources)
        lines.append(f"{iface_name:<35} {time_str}")

    # 数据一致性分析
    lines.append("\n\n--- 数据一致性分析 ---\n")
    lines.append("(比较不同数据源返回数据的列名一致性)\n")
    for iface_name, report in sorted(reports.items()):
        successful = [r for r in report.results if r.status == "success"]
        if len(successful) < 2:
            continue
        col_sets = {r.source: set(r.columns) for r in successful}
        common = set.intersection(*col_sets.values())
        all_cols = set.union(*col_sets.values())
        consistency = len(common) / len(all_cols) * 100 if all_cols else 0
        if consistency < 100:
            lines.append(f"  {iface_name}: {consistency:.0f}% 一致")
            lines.append(f"    共有: {len(common)} / 全部: {len(all_cols)}")
            for src in sorted(col_sets.keys()):
                src_unique = col_sets[src] - common
                if src_unique:
                    lines.append(f"    {src} 独有: {', '.join(sorted(src_unique))[:100]}")

    return "\n".join(lines)


# ============================================================================
# 主函数
# ============================================================================

def main():
    import argparse
    parser = argparse.ArgumentParser(description="全接口跨数据源测试")
    parser.add_argument("--sources", nargs="+", default=None,
                        help="要测试的数据源 (默认测试所有可用源)")
    args = parser.parse_args()

    available = list(ADAPTERS.keys())
    print(f"\n可用数据源: {', '.join(available)}")

    sources = args.sources if args.sources else available
    # Filter to only available
    sources = [s for s in sources if s in ADAPTERS]
    if not sources:
        print("错误: 没有可用的数据源")
        return

    print(f"开始测试 {len(sources)} 个数据源: {', '.join(sources)}")
    reports = run_tests(sources)

    summary = generate_summary(reports, sources)
    print("\n")
    print(summary)

    # 保存报告
    output_path = str(PROJECT_ROOT / "interface_test_report.txt")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(summary)
    print(f"\n报告已保存到: {output_path}")


if __name__ == "__main__":
    main()
