"""Factor category → data source dependency mapper.

Usage:
    uv run python scripts/debug/factor_data_deps.py

Outputs a JSON file with per-category data table & column dependencies.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

FACTORS_DIR = Path(__file__).resolve().parent.parent.parent / "analysis_v2" / "factors"

# ── Static analysis of source files ──────────────────────────────

_KNOWN_DATA_SOURCE_METHODS: dict[str, str] = {
    "get_stock_daily": "stock_daily",
    "get_stock_minute": "stock_minute",
    "get_valuation": "stock_valuation",
    "get_index_daily": "index_daily",
    "get_money_flow": "money_flow",
    "get_north_money_holdings": "north_holdings",
    "get_north_holdings": "north_holdings",
    "get_daily_basic": "stock_valuation",
    "get_financial": "financial_*",
    "get_finance_indicators": "finance_indicators",
    "get_financial_income": "financial_income",
    "get_financial_balance": "financial_balance",
    "get_financial_cashflow": "financial_cashflow",
    "get_bond_yield": "bond_yield",
    "get_macro_indicator": "macro_indicator",
    "get_dividend": "dividend",
    "get_performance_forecast": "performance_forecast",
    "get_equity_pledge": "equity_pledge",
    "get_repurchase": "repurchase",
    "get_restricted_release": "restricted_release",
    "get_limit_data": "limit_data",
    "get_industry": "industry",
    "get_index_components": "index_components",
    "get_analyst_forecast": "analyst_forecast",
    "get_shareholder": "shareholder",
    "get_concept": "concept",
    "get_stock_info": "stock_info",
    "get_trading_calendar": "trading_calendar",
}


def _find_source_file(category: str) -> Path | None:
    """Map category to its likely source file."""
    file_map = {
        "return_derived": "return_derived.py",
        "industry": "industry.py",
        "volume": "volume.py",
        "events": "events.py",
        "expression": "expression/evaluator.py",
        "custom": "custom.py",
        "barra": "barra.py",
        "talib": "technical_talib.py",
        "momentum": "momentum.py",
        "guosheng": "guosheng.py",
        "quality": ["style_quality.py", "commercial/financial_ratios.py"],
        "gs_quant": "gs_quant_factors.py",
        "volatility": "volatility_extended.py",
        "alpha191": None,
        "money_flow": "money_flow.py",
        "ai_gen": "ai_gen_factors.py",
        "financial": "financials.py",
        "macro": "macro.py",
        "candlestick": "candlestick.py",
        "northbound": "northbound.py",
        "sentiment": "sentiment.py",
        "signal": "signal_factors.py",
        "risk_factors": "risk.py",
        "trend_efficiency": "trend_efficiency.py",
        "valuation": "style_value.py",
        "price_position": "price_position.py",
        "alpha101": None,
        "intraday": "intraday.py",
        "champion": "champion_factors.py",
        "qlib": ["qlib_alpha.py", "qlib_factors.py"],
        "technical": "technical.py",
        "growth": "style_growth.py",
    }
    raw = file_map.get(category)
    if raw is None:
        return None
    if isinstance(raw, list):
        for r in raw:
            p = FACTORS_DIR / r
            if p.exists():
                return p
        return None
    return FACTORS_DIR / raw


_RE_DATA_SOURCE_CALL = re.compile(
    r"self\.data_source\.(get_\w+)\s*\(", re.MULTILINE
)
_RE_DF_COL_ACCESS = re.compile(r'd[fF]\s*\[\s*["\'](\w+)["\']\s*\]')
_RE_DF_COL_ATTR = re.compile(r"\.(\w+)\s*$", re.MULTILINE)

# OHLCV-related column names commonly used by indicators
_KNOWN_COLUMNS = {
    "close", "open", "high", "low", "volume", "amount",
    "avg_price", "turnover", "turnover_rate", "turnover_ratio",
    "vwap", "pe", "pb", "ps", "pcf", "market_cap", "circulating_market_cap",
    "total_shares", "circulating_shares",
}


def _parse_compute_method(source: str) -> dict:
    """Parse compute() method for data source calls and column references."""
    tables = set()
    columns = set()

    # Find self.data_source.get_* calls
    for m in _RE_DATA_SOURCE_CALL.finditer(source):
        method = m.group(1)
        table = _KNOWN_DATA_SOURCE_METHODS.get(method, method)
        if isinstance(table, str):
            tables.add(table)

    # Find column references: df["close"], df['close']
    for m in _RE_DF_COL_ACCESS.finditer(source):
        col = m.group(1)
        if col in _KNOWN_COLUMNS:
            columns.add(col)

    return {
        "tables": sorted(tables) if tables else ["stock_daily"],
        "columns": sorted(columns) if columns else ["close"],
    }


def _static_analyze(category: str) -> dict:
    """Statically analyze a category's source file for data dependencies."""
    src = _find_source_file(category)
    if src is None or not src.exists():
        # For alpha191, alpha101, check if detail mentions data source
        return {"tables": ["stock_daily (推测)"], "columns": ["open,high,low,close,volume,amount (推测)"]}

    source_text = src.read_text(encoding="utf-8")
    result = _parse_compute_method(source_text)

    # If no columns found, try harder
    if not result["columns"]:
        # Check for common column keywords
        all_cols = set()
        for col in _KNOWN_COLUMNS:
            if col in source_text:
                all_cols.add(col)
        if all_cols:
            result["columns"] = sorted(all_cols)

    # If no tables found, apply heuristics
    if not result["tables"]:
        result["tables"] = ["stock_daily"]

    return result


# ── Runtime analysis via FactorRegistry ──────────────────────────


def _get_details(category: str) -> list[str]:
    """Get detail field of each factor in a category by analyzing source file."""
    src = _find_source_file(category)
    if src is None or not src.exists():
        return []

    source = src.read_text(encoding="utf-8")
    details = re.findall(r'detail\s*=\s*["\'](.*?)["\']', source, re.DOTALL)
    return details


# ── Aggregated mapping with manual overrides ─────────────────────

_KNOWN_MAP: dict[str, dict] = {
    "return_derived": {"tables": ["stock_daily"], "columns": ["close"]},
    "industry": {"tables": ["industry", "index_components"], "columns": ["industry_l1", "industry_l2", "industry_l3", "symbol", "index_code"]},
    "volume": {"tables": ["stock_daily"], "columns": ["volume", "amount"]},
    "events": {"tables": ["performance_forecast", "equity_pledge", "repurchase", "restricted_release", "limit_data", "dividend"], "columns": ["change_ratio_lower", "change_ratio_upper", "total_pledge_ratio", "repurchase_amount", "release_ratio", "limit_type", "limit_times", "cash_dividend"]},
    "expression": {"tables": ["stock_daily / 任意已注册因子"], "columns": ["open,high,low,close,volume + 任意已注册因子"]},
    "custom": {"tables": ["stock_daily + 其他已注册因子"], "columns": ["自定义"]},
    "barra": {"tables": ["stock_daily", "stock_valuation"], "columns": ["close", "volume", "market_cap", "pe", "pb"]},
    "talib": {"tables": ["stock_daily"], "columns": ["close/hlc/hlcv/ohlc (按函数)"], "note": "factory.py _inputs 定义: close 仅, high,low 仅, hlc, hlcv, ohlc, close,volume"},
    "momentum": {"tables": ["stock_daily"], "columns": ["close", "high", "low", "volume"]},
    "guosheng": {"tables": ["stock_daily"], "columns": ["close", "high", "low", "volume", "amount"]},
    "quality": {"tables": ["stock_daily", "financial_income", "financial_balance", "financial_cashflow", "finance_indicators"], "columns": ["多表财务字段"]},
    "gs_quant": {"tables": ["stock_daily"], "columns": ["close", "high", "low", "volume"]},
    "volatility": {"tables": ["stock_daily"], "columns": ["close"]},
    "alpha191": {"tables": ["stock_daily"], "columns": ["open,high,low,close,volume,amount"], "note": "部分因子需 stock_minute"},
    "money_flow": {"tables": ["stock_daily"], "columns": ["close", "high", "low", "volume"]},
    "ai_gen": {"tables": ["CSV文件 (AI_GEN_OUTPUT_DIR)"], "columns": ["外部预计算数值"]},
    "financial": {"tables": ["financial_income", "financial_balance", "financial_cashflow", "finance_indicators", "stock_valuation"], "columns": ["~80+ 财务字段"]},
    "macro": {"tables": ["bond_yield", "cpi", "ppi", "pmi", "m2_supply", "gdp", "shibor", "gold", "crude_oil", "currency", "social_financing", "foreign_trade"], "columns": ["宏观指标字段"]},
    "candlestick": {"tables": ["stock_daily"], "columns": ["open", "high", "low", "close"]},
    "northbound": {"tables": ["north_holdings"], "columns": ["hold_shares", "hold_amount"]},
    "sentiment": {"tables": ["stock_daily"], "columns": ["open", "high", "low", "close", "volume"]},
    "signal": {"tables": ["组合已计算因子"], "columns": ["信号合成"]},
    "risk_factors": {"tables": ["stock_daily (部分需 minute)"], "columns": ["close"]},
    "trend_efficiency": {"tables": ["stock_daily"], "columns": ["close"]},
    "valuation": {"tables": ["stock_valuation"], "columns": ["market_cap", "pe", "pb", "pcf", "ps", "circulating_market_cap"]},
    "price_position": {"tables": ["stock_daily"], "columns": ["close", "high", "low"]},
    "alpha101": {"tables": ["stock_daily"], "columns": ["open,high,low,close,volume,amount"]},
    "intraday": {"tables": ["stock_minute"], "columns": ["open,high,low,close,volume,amount"]},
    "champion": {"tables": ["stock_daily + 任意因子"], "columns": ["组合"]},
    "qlib": {"tables": ["stock_daily"], "columns": ["close,high,low,volume,amount,turnover_rate"]},
    "technical": {"tables": ["stock_daily"], "columns": ["close (open,high,low for boll)"]},
    "growth": {"tables": ["financial_income", "finance_indicators"], "columns": ["revenue_yoy", "profit_yoy", "roe"]},
}


def generate_mapping(output_path: str | None = None) -> dict:
    """Generate factor category → data source mapping.

    Uses FactorRegistry runtime information when possible, falls back to
    static analysis and known mapping.
    """
    # Try runtime import
    try:
        from analysis_v2.factors import FactorRegistry

        cats = FactorRegistry.list_categories()
        # For each category, try to get factor details
        for cat in cats:
            factors = FactorRegistry.list_factors(category=cat)
            inputs_found = set()
            tables_found = set()
            cols_found = set()
            for name in factors:
                try:
                    f = FactorRegistry.get(name)
                    # Check _inputs for IndicatorFactor
                    if hasattr(f, "_inputs") and f._inputs:
                        inputs_found.update(f._inputs)
                    # Check detail for data source hints
                    if f.detail:
                        if "stock_daily" in f.detail:
                            tables_found.add("stock_daily")
                        if "stock_valuation" in f.detail:
                            tables_found.add("stock_valuation")
                        if "stock_minute" in f.detail:
                            tables_found.add("stock_minute")
                except Exception:
                    pass
            if cat in _KNOWN_MAP:
                if inputs_found:
                    _KNOWN_MAP[cat]["_inputs"] = sorted(inputs_found)
                if tables_found:
                    _KNOWN_MAP[cat]["_runtime_tables"] = sorted(tables_found)

    except ImportError:
        pass
    except Exception as e:
        print(f"Runtime analysis error: {e}", file=sys.stderr)

    # Build aggregated output
    result = {}
    for cat, info in sorted(_KNOWN_MAP.items()):
        result[cat] = {
            "tables": info["tables"],
            "columns": info["columns"],
        }
        if "_inputs" in info:
            result[cat]["indicator_inputs"] = info["_inputs"]
        if "_runtime_tables" in info:
            result[cat]["runtime_tables"] = info["_runtime_tables"]
        if "note" in info:
            result[cat]["note"] = info["note"]

    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"Mapping written to {output_path}")

    return result


def print_markdown(result: dict) -> None:
    """Print as markdown table."""
    print("| 类别 | 因子数 | 数据表 | 关键列 |")
    print("|------|--------|--------|--------|")
    for cat, info in sorted(result.items()):
        tables = ", ".join(info["tables"])
        cols = info.get("columns", ["-"])
        cols_str = ", ".join(cols) if isinstance(cols, list) else cols
        count = info.get("count", "-")
        print(f"| {cat} | {count} | {tables} | {cols_str} |")


if __name__ == "__main__":
    result = generate_mapping(output_path=None)

    # Print as formatted text
    print(f"\nFactor categories ({len(result)}):")
    for cat, info in sorted(result.items()):
        tables = ", ".join(info["tables"])
        cols = info.get("columns", "-")
        cols_str = ", ".join(cols) if isinstance(cols, list) else cols
        print(f"\n  {cat}:")
        print(f"    数据表: {tables}")
        print(f"    关键列: {cols_str}")
