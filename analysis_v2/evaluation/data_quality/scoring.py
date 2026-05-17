"""
数据质量评分卡 — 从完整性、准确性、时效性、一致性、可用性五个维度评分。

评分维度:
  1. 完整性 (25%):  数据覆盖率 (股票数 / 预期股票数, 空值率)
  2. 准确性 (35%):  多源交叉比对一致率
  3. 时效性 (20%):  最新数据日期距今天数
  4. 一致性 (10%):  连续交易日无跳跃, 涨跌幅正常范围
  5. 可用性 (10%):  源 API 响应成功率
"""

from __future__ import annotations

import os
import time
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent.parent)
DEFAULT_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data_cache", "temp", "validation")

from analysis_v2.core.schemas import get_table_schema

from .comparator import ALL_CONFIGS, compare_sources
from .source_registry import registry
from .sources import fetch_from_sources
from .symbols import get_random_symbols


def _color(val: str, color: str) -> str:
    codes = {
        "red": "31",
        "green": "32",
        "yellow": "33",
        "blue": "34",
        "cyan": "36",
        "bold": "1",
        "magenta": "35",
    }
    c = codes.get(color, "0")
    return f"\033[{c}m{val}\033[m"


_KNOWN_STALE: dict[str, str] = {
    "north_holdings": "East Money free API stopped updating individual stock holdings after 2024-08-16",
}


def _get_field_categories(
    table_name: str, parquet_columns: list[str]
) -> tuple[set[str], set[str], set[str]]:
    """Return (required_fields, optional_fields, missing_fields) based on schema definition.

    - required: fields in both schema and parquet (should have values)
    - optional: fields in parquet but not in schema (data source extension)
    - missing: fields in schema but not in parquet (not fetched)
    """
    table_schema = get_table_schema(table_name)
    if table_schema is None:
        # No schema definition - all fields are optional
        return set(), set(parquet_columns), set()

    schema_fields = set(table_schema.schema.keys())
    parquet_cols = set(parquet_columns)

    required = schema_fields & parquet_cols  # 必填：schema中有且parquet中也有
    optional = parquet_cols - schema_fields  # 可选：parquet中有但schema中没有
    missing = schema_fields - parquet_cols  # 缺失：schema中有但parquet中没有

    return required, optional, missing


def _score_bar(score: float, width: int = 20) -> str:
    filled = int(round(score * width))
    bar = "█" * filled + "░" * (width - filled)
    color = "green" if score >= 0.9 else ("yellow" if score >= 0.7 else "red")
    return _color(bar, color)


# ---------------------------------------------------------------------------
# Dimension scorers
# ---------------------------------------------------------------------------


def score_completeness() -> dict[str, Any]:
    """Score 1: 完整性 — 检查本地 Parquet 存储的覆盖率.

    数据来源: 读取本地缓存文件 (data_cache/market_data/)
    """
    from analysis_v2.core.config import MARKET_DATA_DIR

    base = Path(MARKET_DATA_DIR)

    results: dict[str, Any] = {}

    # Collect tables and their stats
    table_stats: dict[str, dict] = {}

    # Table primary keys mapping - 尽量覆盖所有表
    _PRIMARY_KEYS = {
        # 日线表
        "stock_daily": "symbol, date",
        "stock_valuation": "symbol, date",
        "index_daily": "index_code, date",
        "index_valuation": "index_code, date",
        "index_weekly": "index_code, date",
        "index_monthly": "index_code, date",
        "industry_daily": "industry_code, date",
        "stock_minute": "symbol, date, time",
        "stock_weekly": "symbol, date",
        "stock_monthly": "symbol, date",
        # 每日基础
        "adj_factor": "symbol, date",
        "money_flow": "symbol, date",
        "margin_trading": "symbol, date",
        # 龙虎榜
        "dragon_tiger": "symbol, date",
        "dragon_tiger_detail": "symbol, date",
        # 北向资金
        "north_holdings": "symbol, date",
        "north_money": "date",
        # 宏观
        "bond_yield": "bond_code, date",
        "crude_oil": "date",
        "gold_price": "date",
        "shibor_rate": "date",
        "cpi_data": "date",
        "ppi_data": "date",
        "gdp_data": "date",
        "m2_supply": "date",
        "social_financing": "date",
        "foreign_trade": "date",
        "macro_indicator": "date, indicator",
        "currency_exchange_rate": "date",
        "ah_premium": "symbol, date",
        # 封板数据
        "limit_data": "symbol, date",
        "limit_up_pool": "symbol, date",
        "limit_down_pool": "symbol, date",
        "limit_stats": "date",
        "block_trade": "date",
        # 实时行情
        "market_spot": "symbol, date",
        # Meta 表
        "stock_info": "symbol",
        "trading_calendar": "calendar_date",
        "industry": "symbol",
        "concept_list": "concept_code",
        "etf_list": "etf_code",
        "lof_list": "lof_code",
        "convert_bond_list": "bond_code",
        "name_history": "symbol, effective_date",
        "st_history": "symbol, date",
        "dividend": "symbol, ex_date",
        # 季度表
        "analyst_forecast": "symbol, report_date",
        "finance_indicators": "symbol, report_date",
        "financial_income": "symbol, report_date",
        "financial_balance": "symbol, report_date",
        "financial_cashflow": "symbol, report_date",
        "goodwill": "symbol, report_date",
        "institution_holdings": "symbol, report_date, institution_code",
        "shareholder": "symbol, report_date",
        "top_shareholders": "symbol, report_date",
        "top10_float_shareholders": "symbol, report_date",
    }

    # 补充命令映射 - 根据表名和数据来源映射到正确的命令
    # phase1/phase2 的 --end 默认是今天，不需要写死日期
    _FILL_CMD_MAP = {
        # Phase 1 (Tushare) - 指数月线、ETF历史等
        "stock_monthly": "uv run analysis-v2 data phase1 --batch 1",
        "index_weekly": "uv run analysis-v2 data phase1 --batch 0",
        "index_monthly": "uv run analysis-v2 data phase1 --batch 0",
        "block_trade": "uv run analysis-v2 data phase1 --batch 0",
        # Phase 2 (Lixinger) - 宏观数据、股东数据等
        "gold_price": "uv run analysis-v2 data phase2 --batch 1",
        "crude_oil": "uv run analysis-v2 data phase2 --batch 1",
        "cpi_data": "uv run analysis-v2 data phase2 --batch 1",
        "ppi_data": "uv run analysis-v2 data phase2 --batch 1",
        "gdp_data": "uv run analysis-v2 data phase2 --batch 1",
        "m2_supply": "uv run analysis-v2 data phase2 --batch 1",
        "social_financing": "uv run analysis-v2 data phase2 --batch 1",
        "foreign_trade": "uv run analysis-v2 data phase2 --batch 1",
        "currency_exchange_rate": "uv run analysis-v2 data phase2 --batch 1",
        "macro_indicator": "uv run analysis-v2 data phase2 --batch 1",
        "top10_float_shareholders": "uv run analysis-v2 data phase2 --batch 2",
        # Staged (东方财富等) - 日线、资金流、封板、Meta表等
        "stock_daily": "uv run analysis-v2 data staged",
        "stock_valuation": "uv run analysis-v2 data staged",
        "stock_weekly": "uv run analysis-v2 data staged",
        "stock_minute": "uv run analysis-v2 data staged",
        "adj_factor": "uv run analysis-v2 data staged",
        "index_daily": "uv run analysis-v2 data staged",
        "index_valuation": "uv run analysis-v2 data staged",
        "industry_daily": "uv run analysis-v2 data staged",
        "money_flow": "uv run analysis-v2 data staged",
        "margin_trading": "uv run analysis-v2 data staged",
        "north_holdings": "uv run analysis-v2 data staged",
        "north_money": "uv run analysis-v2 data staged",
        "dragon_tiger": "uv run analysis-v2 data staged",
        "dragon_tiger_detail": "uv run analysis-v2 data staged",
        "bond_yield": "uv run analysis-v2 data staged",
        "shibor_rate": "uv run analysis-v2 data staged",
        "limit_data": "uv run analysis-v2 data staged",
        "limit_up_pool": "uv run analysis-v2 data staged",
        "limit_down_pool": "uv run analysis-v2 data staged",
        "limit_stats": "uv run analysis-v2 data staged",
        "ah_premium": "uv run analysis-v2 data staged",
        "market_spot": "uv run analysis-v2 data staged",
        # Meta 表
        "stock_info": "uv run analysis-v2 data staged",
        "trading_calendar": "uv run analysis-v2 data staged",
        "industry": "uv run analysis-v2 data staged",
        "concept_list": "uv run analysis-v2 data staged",
        "etf_list": "uv run analysis-v2 data staged",
        "lof_list": "uv run analysis-v2 data staged",
        "convert_bond_list": "uv run analysis-v2 data staged",
        "name_history": "uv run analysis-v2 data staged",
        "st_history": "uv run analysis-v2 data staged",
        "dividend": "uv run analysis-v2 data staged",
        # 财务数据 (staged 中通过 fetch_staged 批量下载)
        "analyst_forecast": "uv run analysis-v2 data staged",
        "finance_indicators": "uv run analysis-v2 data staged",
        "financial_income": "uv run analysis-v2 data staged",
        "financial_balance": "uv run analysis-v2 data staged",
        "financial_cashflow": "uv run analysis-v2 data staged",
        "goodwill": "uv run analysis-v2 data staged",
        "institution_holdings": "uv run analysis-v2 data staged",
        "shareholder": "uv run analysis-v2 data staged",
        "top_shareholders": "uv run analysis-v2 data staged",
    }

    # 数据源参数 - 从 registry 获取 token 配置
    def _check_token(env_var: str) -> bool:
        return bool(os.environ.get(env_var))

    _SOURCE_PARAMS = {
        "tushare": (registry.get_token_env("tushare") or "", "环境变量"),
        "eastmoney": (None, "无需 Token，公开 API"),
        "lixinger": (registry.get_token_env("lixinger") or "", "环境变量"),
        "akshare": (None, "无需 Token，公开 API"),
        "baostock": (None, "无需 Token，公开 API"),
        "NBS": (None, "国家统计局，公开数据"),
    }

    # 检测 token 是否配置
    source_available = {}
    for src, (env_var, desc) in _SOURCE_PARAMS.items():
        if env_var:
            source_available[src] = _check_token(env_var)
        else:
            source_available[src] = True  # 不需要 token 的默认可用

    # Daily partitioned tables
    daily_dir = base / "daily"
    if daily_dir.exists():
        for table_dir in sorted(daily_dir.iterdir()):
            if not table_dir.is_dir():
                continue
            table_name = table_dir.name
            date_dirs = sorted(table_dir.glob("date=*"))
            total_dates = len(date_dirs)
            total_symbols = set()
            total_rows = 0
            min_date = None
            max_date = None
            all_columns: list[str] = []
            null_rates: dict[str, float] = {}

            # Sample dates for speed: read first 5 + last 5
            sample_dates = (
                date_dirs[:5] + date_dirs[-5:] if len(date_dirs) > 10 else date_dirs
            )
            sample_files = []
            for dd in sample_dates:
                try:
                    parts = list(dd.glob("*.parquet"))
                    if not parts:
                        continue
                    p = parts[0]
                    sample_files.append(p)
                    cols = ["symbol", "date"] if "stock" in table_name else ["date"]
                    df = pd.read_parquet(p, columns=cols)
                    total_rows += len(df)
                    if "symbol" in df.columns:
                        total_symbols.update(df["symbol"].dropna().unique())
                    if "date" in df.columns:
                        dates = pd.to_datetime(df["date"], errors="coerce").dropna()
                        if len(dates):
                            d_min = dates.min()
                            d_max = dates.max()
                            if min_date is None or d_min < min_date:
                                min_date = d_min
                            if max_date is None or d_max > max_date:
                                max_date = d_max
                except Exception:
                    pass

            # Calculate null rates and collect all columns from sample files
            if sample_files:
                try:
                    for pf in sample_files[:3]:  # Sample up to 3 files for null rates
                        sample_df = pd.read_parquet(pf)
                        if not all_columns:
                            all_columns = list(sample_df.columns)

                        # Determine field categories based on schema
                        required_fields, optional_fields, missing_fields = (
                            _get_field_categories(table_name, list(sample_df.columns))
                        )

                        for col in sample_df.columns:
                            null_count = sample_df[col].isna().sum()
                            rate = round(null_count / len(sample_df) * 100, 2)
                            is_optional = col in optional_fields
                            # Aggregate null rates across files (keep the higher rate for consistency)
                            if col in null_rates:
                                existing = null_rates[col]["rate"]
                                null_rates[col] = {
                                    "rate": max(existing, rate),
                                    "optional": is_optional,
                                }
                            else:
                                null_rates[col] = {
                                    "rate": rate,
                                    "optional": is_optional,
                                }
                except Exception:
                    pass

            table_stats[table_name] = {
                "type": "daily",
                "dates": total_dates,
                "symbols": len(total_symbols),
                "rows": total_rows,
                "min_date": str(min_date.date()) if min_date else None,
                "max_date": str(max_date.date()) if max_date else None,
                "primary_key": _PRIMARY_KEYS.get(table_name, "-"),
                "null_rates": null_rates,
                "columns": all_columns,
                "fill_cmd": _FILL_CMD_MAP.get(
                    table_name, "uv run analysis-v2 data staged"
                ),
                "cache_path": str(table_dir.relative_to(base)),
            }

    # Meta tables (supports both flat files and partitioned directories)
    meta_dir = base / "meta"
    if meta_dir.exists():
        for f in sorted(meta_dir.glob("*.parquet")):
            table_name = f.stem
            try:
                df = pd.read_parquet(f)
                null_rates = {}
                required_fields, optional_fields, missing_fields = (
                    _get_field_categories(table_name, list(df.columns))
                )
                for col in df.columns:
                    null_count = df[col].isna().sum()
                    rate = round(null_count / len(df) * 100, 2)
                    is_optional = col in optional_fields
                    null_rates[col] = {"rate": rate, "optional": is_optional}
                table_stats[table_name] = {
                    "type": "meta",
                    "rows": len(df),
                    "cols": len(df.columns),
                    "null_rates": null_rates,
                    "columns": list(df.columns),
                    "primary_key": _PRIMARY_KEYS.get(table_name, "-"),
                    "min_date": None,
                    "max_date": None,
                    "fill_cmd": _FILL_CMD_MAP.get(
                        table_name, "uv run analysis-v2 data staged"
                    ),
                    "cache_path": str(f.relative_to(base)),
                }
            except Exception:
                pass
        for table_dir in sorted(meta_dir.iterdir()):
            if not table_dir.is_dir():
                continue
            table_name = table_dir.name
            if table_name in table_stats:
                continue
            partition_dirs = sorted(table_dir.glob("*=*"))
            total_rows = 0
            null_rates = {}
            all_columns = []
            for d in partition_dirs[:3]:
                try:
                    parts = list(d.glob("*.parquet"))
                    if parts:
                        df = pd.read_parquet(parts[0])
                        total_rows += len(df)
                        if not all_columns:
                            all_columns = list(df.columns)
                        if not null_rates:
                            required_fields, optional_fields, missing_fields = (
                                _get_field_categories(table_name, list(df.columns))
                            )
                            for col in df.columns:
                                null_count = df[col].isna().sum()
                                rate = round(null_count / len(df) * 100, 2)
                                is_optional = col in optional_fields
                                null_rates[col] = {
                                    "rate": rate,
                                    "optional": is_optional,
                                }
                except Exception:
                    pass
            table_stats[table_name] = {
                "type": "meta",
                "rows": total_rows,
                "partitions": len(partition_dirs),
                "null_rates": null_rates,
                "columns": all_columns,
                "primary_key": _PRIMARY_KEYS.get(table_name, "-"),
                "min_date": None,
                "max_date": None,
                "fill_cmd": _FILL_CMD_MAP.get(
                    table_name, "uv run analysis-v2 data staged"
                ),
                "cache_path": str(table_dir.relative_to(base)),
            }

    # Quarterly tables (partitioned: quarterly/{table}/report_date=YYYY-MM-DD/data.parquet)
    q_dir = base / "quarterly"
    if q_dir.exists():
        for table_dir in sorted(q_dir.iterdir()):
            if not table_dir.is_dir():
                continue
            table_name = table_dir.name
            date_dirs = sorted(table_dir.glob("report_date=*"))
            total_dates = len(date_dirs)
            total_symbols = set()
            total_rows = 0
            min_date = None
            max_date = None
            null_rates: dict[str, float] = {}
            all_columns: list[str] = []

            sample_dates = (
                date_dirs[:5] + date_dirs[-5:] if len(date_dirs) > 10 else date_dirs
            )
            for dd in sample_dates:
                try:
                    parts = list(dd.glob("*.parquet"))
                    if not parts:
                        continue
                    p = parts[0]
                    df = pd.read_parquet(p)
                    total_rows += len(df)
                    if "symbol" in df.columns:
                        total_symbols.update(df["symbol"].dropna().unique())
                    if "report_date" in df.columns:
                        dates = pd.to_datetime(
                            df["report_date"], errors="coerce"
                        ).dropna()
                        if len(dates):
                            d_min = dates.min()
                            d_max = dates.max()
                            if min_date is None or d_min < min_date:
                                min_date = d_min
                            if max_date is None or d_max > max_date:
                                max_date = d_max
                    if not all_columns:
                        all_columns = list(df.columns)
                    if not null_rates:
                        required_fields, optional_fields, missing_fields = (
                            _get_field_categories(table_name, list(df.columns))
                        )
                        for col in df.columns:
                            null_count = df[col].isna().sum()
                            rate = round(null_count / len(df) * 100, 2)
                            is_optional = col in optional_fields
                            null_rates[col] = {"rate": rate, "optional": is_optional}
                except Exception:
                    pass
            table_stats[table_name] = {
                "type": "quarterly",
                "dates": total_dates,
                "symbols": len(total_symbols),
                "rows": total_rows,
                "min_date": str(min_date.date()) if min_date else None,
                "max_date": str(max_date.date()) if max_date else None,
                "primary_key": _PRIMARY_KEYS.get(table_name, "-"),
                "null_rates": null_rates,
                "columns": all_columns,
                "fill_cmd": _FILL_CMD_MAP.get(
                    table_name, "uv run analysis-v2 data phase2 --batch 2"
                ),
                "cache_path": str(table_dir.relative_to(base)),
            }

    # Store source params and fill cmd map in results
    results["source_params"] = {k: v[1] for k, v in _SOURCE_PARAMS.items()}
    results["source_params_available"] = source_available

    # Score calculation
    # Completeness = how many tables have data
    expected_tables = {
        "stock_daily",
        "stock_valuation",
        "index_daily",
        "stock_info",
        "trading_calendar",
        "finance_indicators",
        "financial_income",
        "financial_balance",
        "financial_cashflow",
        "analyst_forecast",
        "north_holdings",
        "money_flow",
        "margin_trading",
        "dragon_tiger",
        "bond_yield",
        "industry_daily",
        "index_valuation",
        "north_money",
    }
    found_tables = set(table_stats.keys())
    coverage = len(found_tables & expected_tables) / len(expected_tables)

    # Daily data freshness: how many dates have stock_daily
    stock_daily_dates = table_stats.get("stock_daily", {}).get("dates", 0)
    date_score = min(stock_daily_dates / 252, 1.0)  # 252 trading days = full score

    score = 0.6 * coverage + 0.4 * date_score

    return {
        "score": round(score, 4),
        "weight": 0.25,
        "coverage": coverage,
        "date_score": date_score,
        "tables": table_stats,
        "source_params": results.get("source_params", {}),
        "source_params_available": results.get("source_params_available", {}),
    }


def score_accuracy(
    n_samples: int = 10,
) -> dict[str, Any]:
    """Score 2: 准确性 — 多源交叉比对.

    数据来源: 实时请求 API (akshare, eastmoney, tushare 等)
    原理: 同一只股票同一时期从多个数据源获取数据，验证字段值是否一致
    """
    sources = registry.get_qa_sources("stock_daily")
    if len(sources) < 2:
        return {"score": 0.5, "weight": 0.35, "error": "数据源不足，无法交叉比对"}

    symbols = get_random_symbols(n_samples, seed=42)
    if not symbols:
        return {"score": 0.0, "weight": 0.35, "error": "无法获取股票列表"}

    total_checks = 0
    total_passed = 0
    all_discrepancies: list[dict] = []
    config = ALL_CONFIGS["stock_daily"]()

    for sym in symbols[:n_samples]:
        results = fetch_from_sources(
            sources,
            config.method,
            sym,
            end_date=datetime.now().strftime("%Y-%m-%d"),
            count=5,
            per_source_timeout=20,
        )
        summary = compare_sources(results, config, symbol=sym)
        total_checks += summary.total_checks - summary.missing_data_count
        total_passed += summary.passed_checks
        # Collect field-level discrepancies
        for d in summary.discrepancies:
            if not d.within_tolerance:  # Only collect actual failures
                all_discrepancies.append(
                    {
                        "symbol": d.symbol,
                        "date": d.date,
                        "field": d.field,
                        "field_label": d.field_label,
                        "source_a": d.source_a,
                        "source_b": d.source_b,
                        "value_a": d.value_a,
                        "value_b": d.value_b,
                        "abs_diff": d.abs_diff,
                        "rel_diff": d.rel_diff,
                    }
                )

    score = total_passed / total_checks if total_checks else 0.0
    return {
        "score": round(score, 4),
        "weight": 0.35,
        "total_checks": total_checks,
        "total_passed": total_passed,
        "samples": len(symbols),
        "sources_used": sources,
        "discrepancies": all_discrepancies,
        "note": "无可用数据源对(需要至少2个源同时返回有效数据)"
        if total_checks == 0
        else "",
    }


def score_freshness() -> dict[str, Any]:
    """Score 3: 时效性 — 最新数据日期.

    数据来源: 读取本地缓存文件的分区目录名 (date=YYYY-MM-DD, report_date=YYYY-MM-DD)
    """
    from analysis_v2.core.config import MARKET_DATA_DIR

    base = Path(MARKET_DATA_DIR)
    daily_dir = base / "daily"

    today = datetime.now().date()
    latest_dates: dict[str, date] = {}

    if daily_dir.exists():
        for table_dir in sorted(daily_dir.iterdir()):
            if not table_dir.is_dir():
                continue
            date_dirs = table_dir.glob("date=*")
            dates = []
            for dd in date_dirs:
                try:
                    d_str = dd.name.replace("date=", "")
                    dates.append(datetime.strptime(d_str, "%Y-%m-%d").date())
                except ValueError:
                    pass
            if dates:
                latest_dates[table_dir.name] = max(dates)

    # Quarterly tables (partitioned by report_date=YYYY-MM-DD)
    q_dir = base / "quarterly"
    if q_dir.exists():
        for table_dir in sorted(q_dir.iterdir()):
            if not table_dir.is_dir():
                continue
            table_name = table_dir.name
            dates = []
            for dd in table_dir.glob("report_date=*"):
                try:
                    d_str = dd.name.replace("report_date=", "")
                    dates.append(datetime.strptime(d_str, "%Y-%m-%d").date())
                except ValueError:
                    pass
            if dates:
                latest_dates[table_name] = max(dates)

    if not latest_dates:
        return {"score": 0.0, "weight": 0.20, "error": "无日期数据"}

    # Score based on days since latest date
    scores = {}
    for table, ld in latest_dates.items():
        days_ago = (today - ld).days
        if table in _KNOWN_STALE:
            # Known data source limitation: don't penalize, mark as neutral
            scores[table] = 0.5
        elif days_ago <= 2:
            scores[table] = 1.0
        elif days_ago <= 7:
            scores[table] = 0.8
        elif days_ago <= 30:
            scores[table] = 0.5
        elif days_ago <= 90:
            scores[table] = 0.2
        else:
            scores[table] = 0.0

    # Weight stock_daily more heavily
    weights = defaultdict(lambda: 0.1)
    weights["stock_daily"] = 0.3
    weights["stock_valuation"] = 0.2
    weights["index_daily"] = 0.15

    weighted_score = sum(
        scores.get(t, 0) * weights.get(t, 0.1)
        for t in set(list(scores.keys()) + list(weights.keys()))
    ) / sum(
        weights.get(t, 0.1) for t in set(list(scores.keys()) + list(weights.keys()))
    )

    return {
        "score": round(weighted_score, 4),
        "weight": 0.20,
        "latest_dates": {k: str(v) for k, v in latest_dates.items()},
        "days_ago": {k: (today - v).days for k, v in latest_dates.items()},
    }


def score_consistency(n_symbols: int = 30) -> dict[str, Any]:
    """Score 4: 一致性 — 检查连续交易日是否有异常跳变.

    数据来源: 本地缓存 (通过 DataSourceContext.get_data_source().get_stock_daily())
    原理: 读取本地日线数据，检查相邻交易日涨跌幅是否超过 20%（异常跳变）
    """
    from analysis_v2.data import DataSourceContext

    symbols = get_random_symbols(n_symbols, seed=47)
    if not symbols:
        return {"score": 0.0, "weight": 0.10, "error": "无法获取股票"}

    total_checks = 0
    abnormal_count = 0
    no_data_count = 0
    checked_symbols = 0

    try:
        ds = DataSourceContext.get_data_source()
        end_date = datetime.now().strftime("%Y-%m-%d")
        for sym in symbols:
            df = ds.get_stock_daily(str(sym), end_date=end_date, count=30)
            if df is None or df.empty or len(df) < 2:
                no_data_count += 1
                continue
            checked_symbols += 1
            closes = df["close"].values
            for i in range(1, len(closes)):
                total_checks += 1
                prev, curr = closes[i - 1], closes[i]
                if prev > 0 and curr > 0:
                    pct_change = abs(curr - prev) / prev
                    if pct_change > 0.2:  # > 20% is abnormal
                        abnormal_count += 1
    except Exception:
        pass

    score = 1.0 - (abnormal_count / total_checks) if total_checks else 0.5
    return {
        "score": round(max(score, 0.0), 4),
        "weight": 0.10,
        "total_checks": total_checks,
        "abnormal_jumps": abnormal_count,
        "checked_symbols": checked_symbols,
        "no_data_symbols": no_data_count,
    }


def score_availability() -> dict[str, Any]:
    """Score 5: 可用性 — 测试各数据源 API 响应成功率.

    数据来源: 实时请求 API (所有可用数据源)
    原理: 对每个数据源发送请求，成功响应计 1 分
    """

    # 用 registry 获取所有可用源（排除 hanging，但不排除缺 token 的——记录它们的失败）
    sources = registry.get_all_sources(
        available_only=True, exclude_hanging=True, exclude_missing_token=False
    )
    if not sources:
        return {"score": 0.0, "weight": 0.10, "error": "无可用数据源"}

    success = 0
    timing = []
    config = ALL_CONFIGS["stock_daily"]()
    test_symbol = "000001.SZ"
    end = datetime.now().strftime("%Y-%m-%d")

    from concurrent.futures import ThreadPoolExecutor, TimeoutError, as_completed

    def _test(src_name: str) -> tuple:
        t0 = time.monotonic()
        try:
            results = fetch_from_sources(
                [src_name], config.method, test_symbol, end_date=end, count=1
            )
            elapsed = time.monotonic() - t0
            fr = results.get(src_name)
            if fr and fr.data is not None and not fr.data.empty:
                return src_name, elapsed, True
            return src_name, elapsed, False
        except Exception:
            elapsed = time.monotonic() - t0
            return src_name, elapsed, False

    with ThreadPoolExecutor(max_workers=len(sources)) as pool:
        fut_map = {pool.submit(_test, s): s for s in sources}
        try:
            for fut in as_completed(fut_map, timeout=25):
                src_name, elapsed, ok = fut.result()
                timing.append((src_name, elapsed if ok else None))
                if ok:
                    success += 1
        except TimeoutError:
            # Mark remaining as timeout
            for s in sources:
                if not any(t[0] == s for t in timing):
                    timing.append((s, None))

    total = len(sources)
    score = success / total if total else 0.0
    avg_time = (
        np.mean([t for _, t in timing if t is not None])
        if any(t for _, t in timing if t is not None)
        else 0
    )

    return {
        "score": round(score, 4),
        "weight": 0.10,
        "success": success,
        "total": total,
        "avg_response_time": round(avg_time, 3),
        "source_timing": timing,
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def generate_quality_report(
    samples: int = 10,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    no_cache: bool = False,
) -> str:
    """五维数据质量评分卡，返回 Markdown 格式报告"""
    from analysis_v2.data import DataSourceContext

    if no_cache:
        ds = DataSourceContext.get_data_source()
        if hasattr(ds, "invalidate_cache"):
            ds.invalidate_cache()
            print("已清除数据源缓存")

    print("=" * 60)
    print("  数据质量评分卡")
    print(f"  样本数: {samples}")
    print("=" * 60)

    scorers = [
        ("completeness", score_completeness),
        ("accuracy", lambda: score_accuracy(samples)),
        ("freshness", score_freshness),
        ("consistency", lambda: score_consistency(max(samples, 30))),
        ("availability", score_availability),
    ]

    dim_names = {
        "completeness": "完整性",
        "accuracy": "准确性",
        "freshness": "时效性",
        "consistency": "一致性",
        "availability": "可用性",
    }

    dim_weights = {
        "completeness": 0.25,
        "accuracy": 0.35,
        "freshness": 0.20,
        "consistency": 0.10,
        "availability": 0.10,
    }

    overall = 0.0
    all_results: dict[str, Any] = {}

    for key, scorer_fn in scorers:
        print(f"\n  ▸ {dim_names[key]}")
        t0 = time.monotonic()
        result = scorer_fn()
        elapsed = time.monotonic() - t0
        score = result.get("score", 0)
        weight = dim_weights[key]
        contribution = score * weight
        overall += contribution

        bar = _score_bar(score)
        pct = _color(
            f"{score:.1%}",
            "green" if score >= 0.9 else ("yellow" if score >= 0.7 else "red"),
        )
        print(
            f"    {bar}  {pct}  (权重 {weight:.0%}, 贡献 {contribution:.1%}, {elapsed:.1f}s)"
        )

        all_results[key] = result

    # Overall score
    print(f"\n{'=' * 60}")
    bar = _score_bar(overall, width=30)
    pct = _color(
        f"{overall:.1%}",
        "green" if overall >= 0.9 else ("yellow" if overall >= 0.7 else "red"),
    )
    print(f"  综合质量评分: {bar}  {pct}")
    print(f"{'=' * 60}")

    # Write report
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"data_quality_score_{timestamp}.md"

    lines: list[str] = []
    lines.append("# 数据质量评分卡报告")
    lines.append(f"\n- 生成时间: {timestamp}")
    lines.append(f"- 样本数: {samples}")
    lines.append(f"\n## 综合评分: {overall:.1%}")

    lines.append("\n| 维度 | 权重 | 得分 | 贡献 | 数据来源 |")
    lines.append("|------|------|------|------|----------|")
    _data_source_map = {
        "completeness": "本地缓存 (Parquet)",
        "accuracy": "实时 API 请求",
        "freshness": "本地缓存 (目录名)",
        "consistency": "本地缓存 (Parquet)",
        "availability": "实时 API 请求",
    }
    for key, _ in scorers:
        r = all_results.get(key, {})
        s = r.get("score", 0)
        w = dim_weights[key]
        ds = _data_source_map.get(key, "")
        lines.append(f"| {dim_names[key]} | {w:.0%} | {s:.1%} | {s * w:.1%} | {ds} |")

    # 维度详细说明
    lines.append("\n---\n")
    lines.append("## 评分维度说明")
    lines.append("\n| 维度 | 含义 | 评分逻辑 | 数据来源 |")
    lines.append("|------|------|----------|----------|")
    lines.append(
        "| 完整性 | 本地存储了多少表、数据覆盖多广 | (覆盖表数/预期表数)×60% + (交易日数/252)×40% | 本地缓存 |"
    )
    lines.append("| 准确性 | 多源数据是否一致 | 通过项/总检查项 | 实时请求 |")
    lines.append(
        "| 时效性 | 数据有多新 | ≤2天=100%, 3-7天=80%, 8-30天=50%, 31-90天=20%, >90天=0% | 本地缓存 |"
    )
    lines.append(
        "| 一致性 | 连续交易日涨跌是否异常 | 1 - (异常跳变数/总检查数)，涨跌幅>20%视为异常 | 本地缓存 |"
    )
    lines.append("| 可用性 | 上游API是否可用 | 成功数/总数 | 实时请求 |")

    for key, _ in scorers:
        r = all_results.get(key, {})
        lines.append("\n---\n")
        ds = _data_source_map.get(key, "")
        lines.append(f"## {dim_names[key]} (得分: {r.get('score', 0):.1%})")
        lines.append(f"\n**数据来源**: {ds}")

        if "error" in r:
            lines.append(f"\n⚠️  {r['error']}")
            continue

        if key == "completeness":
            lines.append("\n**评分公式**: 综合评分 = 表覆盖率×60% + 交易日覆盖×40%")
            lines.append("\n- **表覆盖率**: 发现多少张预期表 / 共17张预期表")
            lines.append("- **交易日覆盖**: stock_daily 分区数 / 252 (年化交易日)")
            lines.append("\n### 数据源参数")
            lines.append("\n| 数据源 | 参数要求 | 状态 |")
            lines.append("|--------|----------|------|")
            source_params = r.get("source_params", {})
            source_available = r.get("source_params_available", {})
            for src_name, param_desc in source_params.items():
                available = source_available.get(src_name, False)
                status = "✅ 已配置" if available else "⚠️ 未配置"
                lines.append(f"| {src_name} | {param_desc} | {status} |")

            lines.append("\n### 数据表覆盖 (本地缓存)")
            lines.append(
                "\n| 表名 | 类型 | 记录数 | 行数 | 字段列表 | 主键 | 时间范围 | 缓存路径 | 补充命令 |"
            )
            lines.append(
                "|------|------|--------|------|----------|------|----------|----------|----------|"
            )
            for tname, tinfo in r.get("tables", {}).items():
                t = tinfo.get("type", "")
                fill_cmd = tinfo.get("fill_cmd", "data staged")
                pk = tinfo.get("primary_key", "-")
                cols = tinfo.get("columns", [])
                # Show column names as comma-separated
                cols_str = ", ".join(cols) if cols else "-"
                min_d = tinfo.get("min_date", "-")
                max_d = tinfo.get("max_date", "-")
                time_range = f"{min_d} ~ {max_d}" if min_d and max_d else "-"
                # Get cache path
                cache_path = tinfo.get("cache_path", "-")
                rows = tinfo.get("rows", 0)
                symbols = tinfo.get("symbols", 0)
                record_count = tinfo.get("dates", "-")

                if t == "daily":
                    lines.append(
                        f"| {tname} | {t} | {record_count} | {rows:,} | {cols_str} | {pk} | {time_range} | `{cache_path}` | `{fill_cmd}` |"
                    )
                elif t == "meta":
                    lines.append(
                        f"| {tname} | {t} | - | {rows:,} | {cols_str} | {pk} | - | `{cache_path}` | `{fill_cmd}` |"
                    )
                elif t == "quarterly":
                    lines.append(
                        f"| {tname} | {t} | {record_count} 期 | {rows:,} | {cols_str} | {pk} | {time_range} | `{cache_path}` | `{fill_cmd}` |"
                    )

            # Full null rate details - show all columns, but skip tables with 0 rows
            lines.append("\n### 空值率详情 (每个字段)")
            lines.append("\n| 表名 | 字段 | 空值率 |")
            lines.append("|------|------|--------|")
            for tname, tinfo in r.get("tables", {}).items():
                rows = tinfo.get("rows", 0)
                null_rates = tinfo.get("null_rates", {})
                if rows == 0:
                    # Skip tables with no data
                    continue
                if null_rates:
                    # Show all columns sorted by null rate (highest first)
                    # Handle both old format (dict[str, float]) and new format (dict[str, dict])
                    sorted_nulls = []
                    for col, info in null_rates.items():
                        if isinstance(info, dict):
                            sorted_nulls.append(
                                (col, info["rate"], info.get("optional", False))
                            )
                        else:
                            sorted_nulls.append((col, info, False))
                    sorted_nulls.sort(key=lambda x: x[1], reverse=True)

                    for col, rate, is_optional in sorted_nulls:
                        # Highlight high null rates only for required fields
                        if is_optional:
                            marker = "🔵 [可选]"
                        else:
                            marker = "⚠️" if rate > 50 else ""
                        lines.append(f"| {tname} | {col} | {rate}% {marker} |")
                else:
                    lines.append(f"| {tname} | - | - |")

        elif key == "accuracy":
            lines.append("\n**评分公式**: 通过项数 / 总检查项数")
            lines.append("\n**验证方法**:")
            lines.append("1. 随机抽取 N 只股票")
            lines.append("2. 同时从多个数据源获取最近 5 天日线数据")
            lines.append("3. 对比各源的开收盘价、成交量等字段是否一致")
            lines.append(f"\n- 验证样本: {r.get('samples', 0)} 只股票")
            lines.append(f"- 检查项: {r.get('total_checks', 0)}")
            lines.append(f"- 通过: {r.get('total_passed', 0)}")
            lines.append(f"- 数据源: {', '.join(r.get('sources_used', []))}")
            if r.get("note"):
                lines.append(f"\n⚠️  {r['note']}")

            # Show field-level discrepancies
            discrepancies = r.get("discrepancies", [])
            if discrepancies:
                # Group by field to see which fields have most differences
                field_counts: dict[str, int] = defaultdict(int)
                for d in discrepancies:
                    field_counts[d["field"]] += 1

                lines.append("\n### 字段级差异分析")
                lines.append("\n**不同步字段统计** (按差异次数排序):")
                lines.append("\n| 字段 | 中文名 | 差异次数 |")
                lines.append("|------|--------|----------|")
                for field_name, count in sorted(
                    field_counts.items(), key=lambda x: -x[1]
                ):
                    # Try to get field label from discrepancies
                    label = next(
                        (
                            d["field_label"]
                            for d in discrepancies
                            if d["field"] == field_name
                        ),
                        field_name,
                    )
                    lines.append(f"| {field_name} | {label} | {count} |")

                lines.append("\n### 详细差异记录")
                lines.append(
                    "\n| 股票 | 日期 | 字段 | 数据源A | 数据源B | 值A | 值B | 绝对差 | 相对差 |"
                )
                lines.append(
                    "|------|------|------|--------|--------|-----|-----|--------|--------|"
                )
                for d in discrepancies[:50]:  # Limit to 50 rows
                    lines.append(
                        f"| {d['symbol']} | {d['date']} | {d['field']} | "
                        f"{d['source_a']} | {d['source_b']} | "
                        f"{d['value_a']:.4f} | {d['value_b']:.4f} | "
                        f"{d['abs_diff']:.4f} | {d['rel_diff']:.2%} |"
                    )
                if len(discrepancies) > 50:
                    lines.append(f"\n*...还有 {len(discrepancies) - 50} 条差异记录*")
            else:
                lines.append("\n### 字段级差异: 无")
                lines.append("\n所有对比字段在各数据源间一致。")

        elif key == "freshness":
            lines.append("\n**评分公式**: 按时区间的分段函数")
            lines.append("\n| 距今天数 | 得分 |")
            lines.append("|----------|------|")
            lines.append("| ≤2 天 | 100% |")
            lines.append("| 3-7 天 | 80% |")
            lines.append("| 8-30 天 | 50% |")
            lines.append("| 31-90 天 | 20% |")
            lines.append("| >90 天 | 0% |")
            lines.append("\n**时间范围**: 取各表中最新分区的日期")
            lines.append("\n| 表名 | 最新数据日期 | 距今天数 | 得分 | 备注 |")
            lines.append("|------|--------------|----------|------|------|")
            for tname, ld in r.get("latest_dates", {}).items():
                days = r.get("days_ago", {}).get(tname, "?")
                if isinstance(days, int):
                    if days <= 2:
                        score_str = "100%"
                    elif days <= 7:
                        score_str = "80%"
                    elif days <= 30:
                        score_str = "50%"
                    elif days <= 90:
                        score_str = "20%"
                    else:
                        score_str = "0%"
                else:
                    score_str = "?"
                note = _KNOWN_STALE.get(tname, "")
                lines.append(f"| {tname} | {ld} | {days} 天 | {score_str} | {note} |")

        elif key == "consistency":
            lines.append("\n**评分公式**: 1 - 异常跳变数 / 总检查数")
            lines.append("\n**检查逻辑**:")
            lines.append("- 读取本地日线数据")
            lines.append("- 对每只股票计算相邻交易日涨跌幅")
            lines.append("- 涨跌幅 > 20% 视为异常跳变（可能数据缺失或错误）")
            lines.append(f"\n- 检查项: {r.get('total_checks', 0)}")
            lines.append(f"- 异常跳变 (>20%): {r.get('abnormal_jumps', 0)}")
            lines.append(
                f"- 有数据股票: {r.get('checked_symbols', 0)}/{r.get('checked_symbols', 0) + r.get('no_data_symbols', 0)} 只"
            )
            if r.get("no_data_symbols", 0) > 0:
                lines.append(
                    f"\n⚠️  {r.get('no_data_symbols', 0)} 只股票无本地日线数据，请检查数据下载覆盖范围"
                )

        elif key == "availability":
            lines.append("\n**评分公式**: 成功响应数 / 总数据源数")
            lines.append(
                "\n**测试方法**: 对每个数据源发送 `get_stock_daily` 请求，20秒超时"
            )
            lines.append(f"\n- 数据源: {r.get('success', 0)}/{r.get('total', 0)} 可用")
            lines.append(f"- 平均响应时间: {r.get('avg_response_time', 0):.3f}s")
            lines.append("\n| 数据源 | 状态 | 响应时间 |")
            lines.append("|--------|------|----------|")
            for src_name, elapsed in r.get("source_timing", []):
                status = "✅ 正常" if elapsed is not None else "❌ 失败"
                t = f"{elapsed:.3f}s" if elapsed else "超时/错误"
                lines.append(f"| {src_name} | {status} | {t} |")

    path = Path(str(report_path))
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n报告已保存: {path}")

    return str(path)
