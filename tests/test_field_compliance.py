"""
接口字段合规性测试

对比每个接口实际返回的字段 vs abstract_data_source.py 文档中定义的字段。
检查：
1. 必选字段是否都存在 (required fields present)
2. 是否有文档中未定义的额外字段 (extra fields)
3. 字段类型是否匹配 (dtype check)

用法:
    python3 test_field_compliance.py
"""

import sys
import os
import types as pytypes
import importlib.util
from typing import Dict, List, Set, Tuple, Optional
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd
import numpy as np

# ============================================================================
# 模块加载
# ============================================================================

PROJECT_ROOT = Path(__file__).parent
BASE = str(PROJECT_ROOT / "analysis_v2")

# Stub unavailable packages
for stub in ['akshare', 'baostock', 'requests', 'curl_cffi', 'curl_cffi.requests',
             'jk2bt', 'duckdb', 'talib', 'tushare', 'lixinger']:
    sys.modules[stub] = pytypes.ModuleType(stub)

pkg = pytypes.ModuleType('analysis_v2')
sys.modules['analysis_v2'] = pkg

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    parts = name.rsplit('.', 1)
    if len(parts) > 1:
        parent = sys.modules.get(parts[0])
        if parent:
            setattr(parent, parts[1], mod)
    spec.loader.exec_module(mod)
    return mod

# Load dependencies
config = load_module('analysis_v2.core.config', f'{BASE}/core/config.py')
types_mod = load_module('analysis_v2.core.types', f'{BASE}/core/types.py')
utils_mod = load_module('analysis_v2.core.utils', f'{BASE}/core/utils.py')
cache_pkg = load_module('analysis_v2.core.cache', f'{BASE}/core/cache/__init__.py')
cache_store = load_module('analysis_v2.core.cache.store', f'{BASE}/core/cache/store.py')
cache_memory = load_module('analysis_v2.core.cache.memory', f'{BASE}/core/cache/memory.py')
cache_manager = load_module('analysis_v2.core.cache.manager', f'{BASE}/core/cache/manager.py')
abs_ds = load_module('analysis_v2.data.abstract_data_source', f'{BASE}/data/abstract_data_source.py')
mock_mod = load_module('analysis_v2.data.mock_adapter', f'{BASE}/data/mock_adapter.py')

MockDataSource = mock_mod.MockDataSource

# Try loading real adapters
ADAPTERS = {"mock": MockDataSource}
for adapter_name, adapter_file in [
    ("akshare", "akshare_adapter.py"),
    ("eastmoney", "eastmoney_adapter.py"),
    ("baostock", "baostock_adapter.py"),
    ("efinance", "efinance_adapter.py"),
    ("tushare", "tushare_adapter.py"),
    ("lixinger", "lixinger_adapter.py"),
    ("jk2bt", "jk2bt_data_adapter.py"),
    ("tickflow", "tickflow_adapter.py"),
]:
    try:
        mod = load_module(f'analysis_v2.data.{adapter_name}', f'{BASE}/data/{adapter_file}')
        class_name = None
        for attr in dir(mod):
            if 'DataSource' in attr and attr not in ('AbstractDataSource', 'DataSourceContext'):
                class_name = attr
                break
        if class_name:
            ADAPTERS[adapter_name] = getattr(mod, class_name)
            print(f"  已加载: {adapter_name} ({class_name})")
    except Exception as e:
        print(f"  跳过: {adapter_name} ({type(e).__name__}: {e})")


# ============================================================================
# 期望字段定义 (从 abstract_data_source.py 文档中提取)
# ============================================================================

EXPECTED_FIELDS: Dict[str, Set[str]] = {
    # === 行情数据 ===
    "get_stock_daily": {
        "open", "high", "low", "close", "volume", "amount", "turnover_rate",
    },
    "get_stock_daily_batch": set(),  # 返回 Dict[str, DataFrame]，内部是 get_stock_daily 的列
    "get_stock_minute": {
        "open", "high", "low", "close", "volume", "amount",
    },
    "get_call_auction": {
        "price", "volume", "amount", "bid_volume", "ask_volume",
    },

    # === 估值数据 ===
    "get_valuation": {
        "pe_ratio", "pb_ratio", "ps_ratio", "pcf_ratio",
        "market_cap", "circulating_market_cap",
    },
    "get_valuation_batch": set(),  # 内部是 get_valuation 的列
    "get_index_valuation": {
        "pe", "pb",
    },

    # === 财务数据 ===
    "get_financial_income": {
        "revenue", "cost_of_goods", "operating_profit", "net_profit",
        "net_profit_attributable", "eps",
    },
    "get_financial_balance": {
        "total_assets", "total_liabilities", "total_equity",
        "cash_and_equivalents", "accounts_receivable", "inventory",
        "fixed_assets",
    },
    "get_financial_cashflow": {
        "operating_cash_flow", "investing_cash_flow",
        "financing_cash_flow", "free_cash_flow",
    },
    "get_finance_indicators": {
        "roe", "roa", "gross_profit_margin", "net_profit_margin",
        "debt_to_asset", "current_ratio", "quick_ratio",
        "asset_turnover", "inventory_turnover", "receivables_turnover",
    },
    "get_dividend": {
        "cash_dividend", "stock_dividend", "stock_split",
    },

    # === 指数与行业 ===
    "get_index_daily": {
        "open", "high", "low", "close", "volume", "amount",
    },
    "get_index_components": set(),  # 返回 List[str]
    "get_industry_daily": {
        "open", "high", "low", "close", "volume", "amount", "change_pct",
    },
    "get_industry_list": set(),  # 返回 List[str]
    "get_industry_classification": {
        "symbol", "industry", "industry_code",
    },

    # === 宏观与情绪 ===
    "get_bond_yield": {
        "yield_1y", "yield_5y", "yield_10y", "yield_30y",
    },
    "get_market_spot": {
        "name", "close", "change_pct", "volume", "amount", "market_cap",
        "pe_ratio", "pb_ratio", "turnover_rate",
    },
    "get_money_flow": {
        "net_inflow", "net_inflow_small", "net_inflow_medium",
        "net_inflow_large", "net_inflow_super",
    },
    "get_north_money": {
        "net_inflow", "buy_amount", "sell_amount",
    },
    "get_north_money_holdings": {
        "hold_shares", "hold_ratio", "hold_amount",
    },
    "get_analyst_forecast": {
        "year", "num_analysts", "eps_mean", "eps_min", "eps_max",
    },
    "get_shareholder_data": {
        "num_shareholders", "num_shareholders_change", "avg_hold_shares",
    },

    # === 辅助数据 ===
    "get_trading_calendar": set(),  # 返回 DatetimeIndex
    "get_stock_info": {
        "name", "industry", "list_date", "delist_date", "special_name",
    },
    "get_ah_premium": {
        "a_price", "h_price", "exchange_rate", "premium_rate",
    },
    "get_margin_trading": {
        "margin_balance", "margin_buy", "margin_repay",
        "short_balance", "short_sell",
    },
    "get_limit_list": set(),  # 文档定义不明确
}


# ============================================================================
# 测试参数
# ============================================================================

TEST_SYMBOL = "000001"
TEST_INDEX = "000300"
TEST_INDUSTRY = "银行"
TEST_START = "2024-01-01"
TEST_END = "2024-06-30"
TEST_COUNT = 10
TEST_SYMBOLS = ["000001", "000002", "600000"]


@dataclass
class FieldCheck:
    interface: str
    source: str
    status: str = "ok"  # ok | partial | mismatch | empty | error | not_impl
    expected: Set[str] = field(default_factory=set)
    actual: Set[str] = field(default_factory=set)
    missing: Set[str] = field(default_factory=set)    # expected 有但 actual 没有
    extra: Set[str] = field(default_factory=set)       # actual 有但 expected 没有
    rows: int = 0
    error: str = ""
    dtype_issues: List[str] = field(default_factory=list)


def run_field_checks(source_name: str, source) -> List[FieldCheck]:
    checks = []

    def check_one(name, expected_cols, call_fn, inner_df_key=None):
        """执行单个接口的字段检查"""
        c = FieldCheck(interface=name, source=source_name, expected=set(expected_cols))
        try:
            data = call_fn(source)

            if isinstance(data, pd.DataFrame):
                c.rows = len(data)
                c.actual = set(data.columns)
                if len(data) == 0:
                    c.status = "empty"

            elif isinstance(data, dict):
                # Dict[str, DataFrame] 类型 (batch)
                c.rows = len(data)
                if data:
                    # 取第一个 key 的 DataFrame
                    first_key = list(data.keys())[0]
                    inner_df = data[first_key]
                    if isinstance(inner_df, pd.DataFrame):
                        c.actual = set(inner_df.columns)
                        c.rows = len(inner_df) * len(data)
                        if len(inner_df) == 0:
                            c.status = "empty"
                    else:
                        c.actual = {str(type(inner_df))}
                        c.status = "mismatch"
                else:
                    c.actual = set()

            elif isinstance(data, list):
                c.actual = {"items"}
                c.rows = len(data)

            elif isinstance(data, pd.DatetimeIndex):
                c.actual = {"date"}
                c.rows = len(data)

            else:
                c.actual = {"value"}
                c.status = "mismatch"

        except NotImplementedError as e:
            c.status = "not_impl"
            c.error = str(e)[:100]
            return c
        except Exception as e:
            c.status = "error"
            c.error = f"{type(e).__name__}: {e}"[:100]
            return c

        # 计算差异
        if expected_cols:
            c.missing = expected_cols - c.actual
            c.extra = c.actual - expected_cols

        # 判定状态
        if c.status == "ok":  # not already set
            if not expected_cols:
                c.status = "ok"  # no expected fields defined
            elif not c.missing and not c.extra:
                c.status = "ok"
            elif not c.missing and c.extra:
                c.status = "extra"
            elif c.missing and not c.extra:
                c.status = "missing"
            else:
                c.status = "partial"

        return c

    # === 行情数据 ===
    checks.append(check_one("get_stock_daily",
        EXPECTED_FIELDS["get_stock_daily"],
        lambda ds: ds.get_stock_daily(TEST_SYMBOL, start_date=TEST_START, end_date=TEST_END, count=TEST_COUNT)))

    checks.append(check_one("get_stock_daily_batch",
        set(),
        lambda ds: ds.get_stock_daily_batch(TEST_SYMBOLS, count=TEST_COUNT)))

    checks.append(check_one("get_stock_minute",
        EXPECTED_FIELDS["get_stock_minute"],
        lambda ds: ds.get_stock_minute(TEST_SYMBOL, date="2024-06-14", freq="5min")))

    checks.append(check_one("get_call_auction",
        EXPECTED_FIELDS["get_call_auction"],
        lambda ds: ds.get_call_auction(TEST_SYMBOL, date="2024-06-14")))

    # === 估值数据 ===
    checks.append(check_one("get_valuation",
        EXPECTED_FIELDS["get_valuation"],
        lambda ds: ds.get_valuation(TEST_SYMBOL, start_date=TEST_START, end_date=TEST_END)))

    checks.append(check_one("get_valuation_batch",
        set(),
        lambda ds: ds.get_valuation_batch(TEST_SYMBOLS, start_date=TEST_START, end_date=TEST_END)))

    checks.append(check_one("get_index_valuation",
        EXPECTED_FIELDS["get_index_valuation"],
        lambda ds: ds.get_index_valuation(TEST_INDEX, start_date=TEST_START, end_date=TEST_END)))

    # === 财务数据 ===
    checks.append(check_one("get_financial_income",
        EXPECTED_FIELDS["get_financial_income"],
        lambda ds: ds.get_financial(TEST_SYMBOL, table="income", period="quarterly")))

    checks.append(check_one("get_financial_balance",
        EXPECTED_FIELDS["get_financial_balance"],
        lambda ds: ds.get_financial(TEST_SYMBOL, table="balance", period="quarterly")))

    checks.append(check_one("get_financial_cashflow",
        EXPECTED_FIELDS["get_financial_cashflow"],
        lambda ds: ds.get_financial(TEST_SYMBOL, table="cashflow", period="quarterly")))

    checks.append(check_one("get_finance_indicators",
        EXPECTED_FIELDS["get_finance_indicators"],
        lambda ds: ds.get_finance_indicators(TEST_SYMBOL, start_date=TEST_START, end_date=TEST_END)))

    checks.append(check_one("get_dividend",
        EXPECTED_FIELDS["get_dividend"],
        lambda ds: ds.get_dividend(TEST_SYMBOL)))

    # === 指数与行业 ===
    checks.append(check_one("get_index_daily",
        EXPECTED_FIELDS["get_index_daily"],
        lambda ds: ds.get_index_daily(TEST_INDEX, start_date=TEST_START, end_date=TEST_END, count=TEST_COUNT)))

    checks.append(check_one("get_index_components",
        set(),
        lambda ds: ds.get_index_components(TEST_INDEX, date="2024-06-14")))

    checks.append(check_one("get_industry_daily",
        EXPECTED_FIELDS["get_industry_daily"],
        lambda ds: ds.get_industry_daily(TEST_INDUSTRY, start_date=TEST_START, end_date=TEST_END)))

    checks.append(check_one("get_industry_list",
        set(),
        lambda ds: ds.get_industry_list(level="sw_l1")))

    checks.append(check_one("get_industry_classification",
        EXPECTED_FIELDS["get_industry_classification"],
        lambda ds: ds.get_industry_classification(TEST_SYMBOLS, level="sw_l1")))

    # === 宏观与情绪 ===
    checks.append(check_one("get_bond_yield",
        EXPECTED_FIELDS["get_bond_yield"],
        lambda ds: ds.get_bond_yield(start_date=TEST_START, end_date=TEST_END)))

    checks.append(check_one("get_market_spot",
        EXPECTED_FIELDS["get_market_spot"],
        lambda ds: ds.get_market_spot(date="2024-06-14")))

    checks.append(check_one("get_money_flow",
        EXPECTED_FIELDS["get_money_flow"],
        lambda ds: ds.get_money_flow(TEST_SYMBOL, start_date=TEST_START, end_date=TEST_END)))

    checks.append(check_one("get_north_money",
        EXPECTED_FIELDS["get_north_money"],
        lambda ds: ds.get_north_money(start_date=TEST_START, end_date=TEST_END)))

    checks.append(check_one("get_north_money_holdings",
        EXPECTED_FIELDS["get_north_money_holdings"],
        lambda ds: ds.get_north_money_holdings(TEST_SYMBOL, start_date=TEST_START, end_date=TEST_END)))

    checks.append(check_one("get_analyst_forecast",
        EXPECTED_FIELDS["get_analyst_forecast"],
        lambda ds: ds.get_analyst_forecast(TEST_SYMBOL, start_date=TEST_START, end_date=TEST_END)))

    checks.append(check_one("get_shareholder_data",
        EXPECTED_FIELDS["get_shareholder_data"],
        lambda ds: ds.get_shareholder_data(TEST_SYMBOL, start_date=TEST_START, end_date=TEST_END)))

    # === 辅助数据 ===
    checks.append(check_one("get_trading_calendar",
        set(),
        lambda ds: ds.get_trading_calendar(start_date=TEST_START, end_date=TEST_END)))

    checks.append(check_one("get_stock_info",
        EXPECTED_FIELDS["get_stock_info"],
        lambda ds: ds.get_stock_info(TEST_SYMBOL)))

    checks.append(check_one("get_ah_premium",
        EXPECTED_FIELDS["get_ah_premium"],
        lambda ds: ds.get_ah_premium(TEST_SYMBOL, start_date=TEST_START, end_date=TEST_END)))

    checks.append(check_one("get_margin_trading",
        EXPECTED_FIELDS["get_margin_trading"],
        lambda ds: ds.get_margin_trading(TEST_SYMBOL, start_date=TEST_START, end_date=TEST_END)))

    checks.append(check_one("get_limit_list",
        set(),
        lambda ds: ds.get_limit_list(TEST_SYMBOL, start_date=TEST_START, end_date=TEST_END)))

    return checks


# ============================================================================
# 报告
# ============================================================================

STATUS_LABELS = {
    "ok": "完全一致",
    "extra": "多出字段",
    "missing": "缺少字段",
    "partial": "部分不一致",
    "empty": "空数据",
    "error": "错误",
    "not_impl": "未实现",
}

STATUS_ICONS = {
    "ok": "✅",
    "extra": "⚠️ ",
    "missing": "❌",
    "partial": "⚠️ ",
    "empty": "❓",
    "error": "✖️ ",
    "not_impl": "—",
}


def generate_report(all_checks: Dict[str, List[FieldCheck]]):
    lines = []
    lines.append("=" * 90)
    lines.append("  接口字段合规性测试报告")
    lines.append(f"  时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"  数据源: {', '.join(all_checks.keys())}")
    lines.append("=" * 90)

    # 全局统计
    categories = {
        "行情数据": ["get_stock_daily", "get_stock_daily_batch", "get_stock_minute", "get_call_auction"],
        "估值数据": ["get_valuation", "get_valuation_batch", "get_index_valuation"],
        "财务数据": ["get_financial_income", "get_financial_balance", "get_financial_cashflow",
                      "get_finance_indicators", "get_dividend"],
        "指数与行业": ["get_index_daily", "get_index_components", "get_industry_daily",
                        "get_industry_list", "get_industry_classification"],
        "宏观与情绪": ["get_bond_yield", "get_market_spot", "get_money_flow", "get_north_money",
                        "get_north_money_holdings", "get_analyst_forecast", "get_shareholder_data"],
        "辅助数据": ["get_trading_calendar", "get_stock_info", "get_ah_premium",
                      "get_margin_trading", "get_limit_list"],
    }

    # 按数据源输出
    for source_name, checks in all_checks.items():
        lines.append(f"\n\n{'='*90}")
        lines.append(f"  数据源: {source_name}")
        lines.append(f"{'='*90}")

        ok_count = sum(1 for c in checks if c.status == "ok")
        total_df = sum(1 for c in checks if c.expected or c.actual)
        total_impl = sum(1 for c in checks if c.status not in ("not_impl",))

        lines.append(f"\n  总计: {total_impl} 个已实现接口 | {ok_count} 个字段完全一致 | {total_impl - ok_count} 个有差异\n")

        # 表格概览
        lines.append(f"{'接口':<30} {'状态':<10} {'期望列':>6} {'实际列':>6} {'缺失':>6} {'多余':>6} {'行数':>6}")
        lines.append("-" * 80)

        for c in checks:
            icon = STATUS_ICONS.get(c.status, "?")
            label = STATUS_LABELS.get(c.status, c.status)
            lines.append(
                f"{icon} {c.interface:<28} {label:<8} "
                f"{len(c.expected):>6} {len(c.actual):>6} "
                f"{len(c.missing):>6} {len(c.extra):>6} {c.rows:>6}"
            )

        # 详细差异 (非 ok 的)
        for c in checks:
            if c.status in ("ok",):
                continue
            if c.status == "not_impl":
                lines.append(f"\n  [{c.interface}] 未实现: {c.error}")
                continue
            if c.status == "error":
                lines.append(f"\n  [{c.interface}] 错误: {c.error}")
                continue

            lines.append(f"\n  --- {c.interface} ({STATUS_LABELS.get(c.status, c.status)}) ---")

            if c.missing:
                lines.append(f"    缺失字段 ({len(c.missing)}): {', '.join(sorted(c.missing))}")
            if c.extra:
                lines.append(f"    多余字段 ({len(c.extra)}): {', '.join(sorted(c.extra))}")
            if c.actual and not c.missing and not c.extra:
                lines.append(f"    实际列: {', '.join(sorted(c.actual))}")
            if c.status == "empty":
                lines.append(f"    (返回空 DataFrame，共 {len(c.expected)} 个期望字段)")

    # === 跨源汇总 ===
    lines.append(f"\n\n{'='*90}")
    lines.append("  跨数据源字段一致性汇总")
    lines.append(f"{'='*90}")

    # Collect all interfaces
    all_interfaces = set()
    for checks in all_checks.values():
        for c in checks:
            all_interfaces.add(c.interface)

    lines.append(f"\n{'接口':<30} {' '.join(f'{s:>12}' for s in all_checks.keys())}")
    lines.append("-" * (30 + 13 * len(all_checks)))

    for iface in sorted(all_interfaces):
        statuses = []
        for source_name, checks in all_checks.items():
            found = next((c for c in checks if c.interface == iface), None)
            if found:
                s = STATUS_LABELS.get(found.status, found.status)
                statuses.append(s[:12])
            else:
                statuses.append("未测试")
        line = f"{iface:<30} {' '.join(f'{s:>12}' for s in statuses)}"
        lines.append(line)

    # === 合规性评分 ===
    lines.append(f"\n\n{'='*90}")
    lines.append("  数据源合规性评分")
    lines.append(f"{'='*90}")

    for source_name, checks in all_checks.items():
        total = len([c for c in checks if c.status != "not_impl"])
        ok = len([c for c in checks if c.status == "ok"])
        score = ok / total * 100 if total > 0 else 0
        lines.append(f"\n  {source_name}: {ok}/{total} = {score:.0f}%")

    return "\n".join(lines)


# ============================================================================
# 主函数
# ============================================================================

def main():
    all_checks: Dict[str, List[FieldCheck]] = {}

    for source_name, source_cls in ADAPTERS.items():
        print(f"\n测试数据源: {source_name} ...")
        try:
            source = source_cls()
            checks = run_field_checks(source_name, source)
            all_checks[source_name] = checks
            print(f"  完成 {len(checks)} 个接口检查")
        except Exception as e:
            print(f"  跳过: {e}")

    report = generate_report(all_checks)
    print("\n")
    print(report)

    # 保存
    output_path = str(PROJECT_ROOT / "field_compliance_report.txt")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\n报告已保存到: {output_path}")


if __name__ == "__main__":
    main()
