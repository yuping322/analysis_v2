from __future__ import annotations

import logging
import os
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.core.config import TEMP_VALIDATION_DIR
from analysis_v2.schemas import get_table_schema

from ._terminal import colorize as _color
from .availability import check_sources
from .comparison_runner import run_comparison
from .freshness import get_freshness, score_for_days_since
from .source_registry import registry
from .symbols import get_random_symbols

logger = logging.getLogger(__name__)

DEFAULT_OUTPUT_DIR = str(TEMP_VALIDATION_DIR)

_KNOWN_STALE: dict[str, str] = {
    "north_holdings": "East Money free API stopped updating individual stock holdings after 2024-08-16",
}

EXPECTED_TABLES: frozenset[str] = frozenset(
    {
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
)

_PRIMARY_KEYS: dict[str, str] = {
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
    "adj_factor": "symbol, date",
    "money_flow": "symbol, date",
    "margin_trading": "symbol, date",
    "dragon_tiger": "symbol, date",
    "dragon_tiger_detail": "symbol, date",
    "north_holdings": "symbol, date",
    "north_money": "date",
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
    "limit_data": "symbol, date",
    "limit_up_pool": "symbol, date",
    "limit_down_pool": "symbol, date",
    "limit_stats": "date",
    "block_trade": "date",
    "market_spot": "symbol, date",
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

_FILL_CMD_MAP: dict[str, str] = {
    "stock_monthly": "uv run analysis-v2 data phase1 --batch 1",
    "index_weekly": "uv run analysis-v2 data phase1 --batch 0",
    "index_monthly": "uv run analysis-v2 data phase1 --batch 0",
    "block_trade": "uv run analysis-v2 data phase1 --batch 0",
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
}


def _get_field_categories(
    table_name: str, parquet_columns: list[str]
) -> tuple[set[str], set[str], set[str]]:
    """Return (required_fields, optional_fields, missing_fields) based on schema definition."""
    table_schema = get_table_schema(table_name)
    if table_schema is None:
        return set(), set(parquet_columns), set()

    schema_fields = set(table_schema.schema.keys())
    parquet_cols = set(parquet_columns)
    return (
        schema_fields & parquet_cols,
        parquet_cols - schema_fields,
        schema_fields - parquet_cols,
    )


def _score_bar(score: float, width: int = 20) -> str:
    filled = max(0, min(width, round(score * width)))
    bar = "█" * filled + "░" * (width - filled)
    color = "green" if score >= 0.9 else ("yellow" if score >= 0.7 else "red")
    return _color(bar, color)


def _compute_null_rates(
    table_name: str,
    df: pd.DataFrame,
    existing: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute per-column null rate safely (guards empty DataFrames)."""
    rates: dict[str, dict[str, Any]] = dict(existing) if existing else {}
    n_rows = len(df)
    if n_rows == 0:
        return rates
    _required, optional_fields, _missing = _get_field_categories(
        table_name, list(df.columns)
    )
    for col in df.columns:
        null_count = int(df[col].isna().sum())
        rate = round(null_count / n_rows * 100, 2)
        is_optional = col in optional_fields
        if col in rates:
            rates[col] = {
                "rate": max(rates[col]["rate"], rate),
                "optional": is_optional,
            }
        else:
            rates[col] = {"rate": rate, "optional": is_optional}
    return rates


def _scan_partitioned_layer(
    layer_dir: Path,
    base: Path,
    *,
    layer_type: str,
    partition_glob: str,
    date_col: str,
    default_fill_cmd: str,
) -> dict[str, dict[str, Any]]:
    stats: dict[str, dict[str, Any]] = {}
    if not layer_dir.exists():
        return stats
    for table_dir in sorted(layer_dir.iterdir()):
        if not table_dir.is_dir() or table_dir.name.startswith("_"):
            continue
        table_name = table_dir.name
        date_dirs = sorted(table_dir.glob(partition_glob))
        coarse_files = sorted(
            f for f in table_dir.glob("*.parquet") if f.is_file() and not f.name.endswith(".tmp")
        )
        total_dates = len(date_dirs)
        total_symbols: set[str] = set()
        sampled_rows = 0
        min_date = None
        max_date = None
        all_columns: list[str] = []
        null_rates: dict[str, dict[str, Any]] = {}

        if coarse_files and not date_dirs:
            unique_dates: set[str] = set()
            total_rows_exact = 0
            for idx_cf, cf in enumerate(coarse_files):
                try:
                    df = pd.read_parquet(cf)
                except Exception as exc:
                    logger.debug("Skipping unreadable parquet %s: %s", cf, exc)
                    continue
                total_rows_exact += len(df)
                sampled_rows += len(df)
                if not all_columns:
                    all_columns = list(df.columns)
                if idx_cf < 3:
                    null_rates = _compute_null_rates(table_name, df, null_rates)
                if "symbol" in df.columns:
                    total_symbols.update(df["symbol"].dropna().astype(str).unique())
                if date_col in df.columns:
                    dates = pd.to_datetime(df[date_col], errors="coerce").dropna()
                    if len(dates):
                        d_min, d_max = dates.min(), dates.max()
                        min_date = d_min if min_date is None else min(min_date, d_min)
                        max_date = d_max if max_date is None else max(max_date, d_max)
                        unique_dates.update(dates.dt.strftime("%Y-%m-%d").unique())
            total_dates = len(unique_dates)
            est_rows = total_rows_exact
        else:
            sample_dates = (
                date_dirs[:5] + date_dirs[-5:] if len(date_dirs) > 10 else date_dirs
            )
            sampled_count = 0
            for dd in sample_dates:
                parts = sorted(dd.glob("*.parquet"))
                if not parts:
                    continue
                try:
                    df = pd.read_parquet(parts[0])
                except Exception as exc:
                    logger.debug("Skipping unreadable parquet %s: %s", parts[0], exc)
                    continue
                sampled_rows += len(df)
                sampled_count += 1
                if not all_columns:
                    all_columns = list(df.columns)
                if sampled_count <= 3:
                    null_rates = _compute_null_rates(table_name, df, null_rates)
                if "symbol" in df.columns:
                    total_symbols.update(df["symbol"].dropna().astype(str).unique())
                if date_col in df.columns:
                    dates = pd.to_datetime(df[date_col], errors="coerce").dropna()
                    if len(dates):
                        d_min, d_max = dates.min(), dates.max()
                        min_date = d_min if min_date is None else min(min_date, d_min)
                        max_date = d_max if max_date is None else max(max_date, d_max)

            est_rows = (
                int(sampled_rows / sampled_count * total_dates)
                if sampled_count > 0 and total_dates > 0
                else 0
            )
        stats[table_name] = {
            "type": layer_type,
            "dates": total_dates,
            "symbols": len(total_symbols),
            "rows": est_rows,
            "sampled_rows": sampled_rows,
            "min_date": str(min_date.date()) if min_date is not None else None,
            "max_date": str(max_date.date()) if max_date is not None else None,
            "primary_key": _PRIMARY_KEYS.get(table_name, "-"),
            "null_rates": null_rates,
            "columns": all_columns,
            "fill_cmd": _FILL_CMD_MAP.get(table_name, default_fill_cmd),
            "cache_path": str(table_dir.relative_to(base)),
        }
    return stats


def _scan_meta_layer(meta_dir: Path, base: Path) -> dict[str, dict[str, Any]]:
    stats: dict[str, dict[str, Any]] = {}
    if not meta_dir.exists():
        return stats
    for f in sorted(meta_dir.glob("*.parquet")):
        table_name = f.stem
        try:
            df = pd.read_parquet(f)
        except Exception as exc:
            logger.debug("Skipping unreadable meta parquet %s: %s", f, exc)
            continue
        stats[table_name] = {
            "type": "meta",
            "rows": len(df),
            "cols": len(df.columns),
            "null_rates": _compute_null_rates(table_name, df),
            "columns": list(df.columns),
            "primary_key": _PRIMARY_KEYS.get(table_name, "-"),
            "min_date": None,
            "max_date": None,
            "fill_cmd": _FILL_CMD_MAP.get(table_name, "uv run analysis-v2 data staged"),
            "cache_path": str(f.relative_to(base)),
        }

    for table_dir in sorted(meta_dir.iterdir()):
        if not table_dir.is_dir() or table_dir.name.startswith("_"):
            continue
        table_name = table_dir.name
        if table_name in stats:
            continue
        partition_dirs = sorted(table_dir.glob("*=*"))
        total_rows = 0
        null_rates: dict[str, dict[str, Any]] = {}
        all_columns: list[str] = []
        for d in partition_dirs[:3]:
            parts = sorted(d.glob("*.parquet"))
            if not parts:
                continue
            try:
                df = pd.read_parquet(parts[0])
            except Exception as exc:
                logger.debug("Skipping unreadable meta partition %s: %s", parts[0], exc)
                continue
            total_rows += len(df)
            if not all_columns:
                all_columns = list(df.columns)
            if not null_rates:
                null_rates = _compute_null_rates(table_name, df)
        stats[table_name] = {
            "type": "meta",
            "rows": total_rows,
            "partitions": len(partition_dirs),
            "null_rates": null_rates,
            "columns": all_columns,
            "primary_key": _PRIMARY_KEYS.get(table_name, "-"),
            "min_date": None,
            "max_date": None,
            "fill_cmd": _FILL_CMD_MAP.get(table_name, "uv run analysis-v2 data staged"),
            "cache_path": str(table_dir.relative_to(base)),
        }
    return stats


def score_completeness() -> dict[str, Any]:
    """Score 1: 完整性 — 检查本地 Parquet 存储的覆盖率."""
    from analysis_v2.core.config import MARKET_DATA_DIR

    base = Path(MARKET_DATA_DIR)
    source_params_cfg = {
        "tushare": (registry.get_token_env("tushare") or "", "环境变量"),
        "eastmoney": (None, "无需 Token，公开 API"),
        "akshare": (None, "无需 Token，公开 API"),
        "NBS": (None, "国家统计局，公开数据"),
    }
    source_available = {
        src: (bool(os.environ.get(env_var, "").strip()) if env_var else True)
        for src, (env_var, _desc) in source_params_cfg.items()
    }

    table_stats: dict[str, dict[str, Any]] = {}
    table_stats.update(
        _scan_partitioned_layer(
            base / "daily",
            base,
            layer_type="daily",
            partition_glob="date=*",
            date_col="date",
            default_fill_cmd="uv run analysis-v2 data staged",
        )
    )
    table_stats.update(_scan_meta_layer(base / "meta", base))
    table_stats.update(
        _scan_partitioned_layer(
            base / "quarterly",
            base,
            layer_type="quarterly",
            partition_glob="report_date=*",
            date_col="report_date",
            default_fill_cmd="uv run analysis-v2 data phase2 --batch 2",
        )
    )

    found_tables = set(table_stats.keys())
    coverage = len(found_tables & EXPECTED_TABLES) / len(EXPECTED_TABLES)

    stock_daily_dates = table_stats.get("stock_daily", {}).get("dates", 0)
    date_score = min(stock_daily_dates / 252, 1.0)
    score = 0.6 * coverage + 0.4 * date_score

    return {
        "score": round(score, 4),
        "weight": 0.25,
        "coverage": coverage,
        "expected_table_count": len(EXPECTED_TABLES),
        "date_score": date_score,
        "tables": table_stats,
        "source_params": {k: v[1] for k, v in source_params_cfg.items()},
        "source_params_available": source_available,
    }


def score_accuracy(n_samples: int = 10) -> dict[str, Any]:
    """Score 2: 准确性 — 多源交叉比对."""
    sources = registry.get_qa_sources("stock_daily")
    if len(sources) < 2:
        return {"score": 0.5, "weight": 0.35, "error": "数据源不足，无法交叉比对"}

    symbols = get_random_symbols(n_samples, seed=42)
    if not symbols:
        return {"score": 0.0, "weight": 0.35, "error": "无法获取股票列表"}

    total_checks = 0
    total_passed = 0
    all_discrepancies: list[dict[str, Any]] = []

    now_utc = datetime.now(timezone.utc)
    end_str = now_utc.strftime("%Y-%m-%d")
    start_str = (now_utc - timedelta(days=15)).strftime("%Y-%m-%d")

    summaries = run_comparison(
        "stock_daily",
        symbols[:n_samples],
        sources,
        start_date=start_str,
        end_date=end_str,
        count=5,
        per_source_timeout=20,
    )
    for summary in summaries:
        total_checks += summary.total_checks - summary.missing_data_count
        total_passed += summary.passed_checks
        all_discrepancies.extend(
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
            for d in summary.discrepancies
            if not d.within_tolerance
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


def _score_freshness_for_layer(days_since: int, layer: str) -> float:
    """Layer-aware freshness score: quarterly tables have natural 90-120d reporting lag."""
    if layer == "quarterly":
        if days_since <= 120:
            return 1.0
        if days_since <= 180:
            return 0.8
        if days_since <= 270:
            return 0.5
        if days_since <= 365:
            return 0.2
        return 0.0
    return score_for_days_since(days_since)


def score_freshness() -> dict[str, Any]:
    """Score 3: 时效性 — 最新数据日期."""
    from analysis_v2.core.config import MARKET_DATA_DIR

    base = Path(MARKET_DATA_DIR)
    latest_dates: dict[str, str] = {}
    days_ago: dict[str, int] = {}
    scores: dict[str, float] = {}
    layers: dict[str, str] = {}

    for layer, layer_dir in (
        ("daily", base / "daily"),
        ("quarterly", base / "quarterly"),
    ):
        if not layer_dir.exists():
            continue
        for table_dir in sorted(layer_dir.iterdir()):
            if not table_dir.is_dir() or table_dir.name.startswith("_"):
                continue
            info = get_freshness(table_dir, layer=layer)
            if info.latest_date is None or info.days_since is None:
                continue
            table = table_dir.name
            if table in latest_dates:
                continue
            latest_dates[table] = info.latest_date
            days_ago[table] = info.days_since
            layers[table] = layer
            scores[table] = (
                0.5
                if table in _KNOWN_STALE
                else _score_freshness_for_layer(info.days_since, layer)
            )

    if not latest_dates:
        return {"score": 0.0, "weight": 0.20, "error": "无日期数据"}

    weights = defaultdict(lambda: 0.1)
    weights["stock_daily"] = 0.3
    weights["stock_valuation"] = 0.2
    weights["index_daily"] = 0.15

    all_keys = set(scores.keys()) | set(weights.keys())
    weighted_score = sum(scores.get(t, 0.0) * weights[t] for t in all_keys) / sum(
        weights[t] for t in all_keys
    )

    return {
        "score": round(weighted_score, 4),
        "weight": 0.20,
        "latest_dates": latest_dates,
        "days_ago": days_ago,
        "scores": scores,
        "layers": layers,
    }


def _jump_threshold_for_symbol(sym: str) -> float:
    """Return abnormal daily jump threshold accounting for China A-share board limits."""
    code = sym.split(".", 1)[0]
    if code.startswith(("8", "4", "92")):  # BSE 30% limit
        return 0.31
    if code.startswith(("300", "301", "688", "689")):  # ChiNext / STAR 20% limit
        return 0.21
    return 0.20


def score_consistency(n_symbols: int = 30) -> dict[str, Any]:
    """Score 4: 一致性 — 检查连续交易日是否有异常跳变."""
    from analysis_v2.data.context import DataSourceContext

    symbols = get_random_symbols(n_symbols, seed=47)
    if not symbols:
        return {"score": 0.0, "weight": 0.10, "error": "无法获取股票"}

    total_checks = 0
    abnormal_count = 0
    no_data_count = 0
    checked_symbols = 0

    try:
        ds = DataSourceContext.get_data_source()
    except Exception as exc:
        logger.warning("Cannot initialize data source for consistency check: %s", exc)
        return {"score": 0.0, "weight": 0.10, "error": f"数据源初始化失败: {exc}"}

    end_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    for sym in symbols:
        try:
            df = ds.get_stock_daily(str(sym), end_date=end_date, count=30)
            if df is None or df.empty or len(df) < 2 or "close" not in df.columns:
                no_data_count += 1
                continue
            if "date" in df.columns:
                df = df.sort_values("date")
            else:
                df = df.sort_index()
            checked_symbols += 1
            closes = pd.to_numeric(df["close"], errors="coerce").to_numpy()
            threshold = _jump_threshold_for_symbol(str(sym))
            for i in range(1, len(closes)):
                prev, curr = closes[i - 1], closes[i]
                if not (np.isfinite(prev) and np.isfinite(curr)) or prev <= 0 or curr <= 0:
                    continue
                total_checks += 1
                if abs(curr - prev) / prev > threshold:
                    abnormal_count += 1
        except Exception as exc:
            logger.debug("Consistency check skipped for %s: %s", sym, exc)
            no_data_count += 1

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
    """Score 5: 可用性 — 测试各数据源 API 响应成功率."""
    sources = registry.get_all_sources(
        available_only=True, exclude_hanging=True, exclude_missing_token=False
    )
    if not sources:
        return {"score": 0.0, "weight": 0.10, "error": "无可用数据源"}

    statuses = check_sources(
        sources,
        per_source_timeout=25.0,
        max_workers=len(sources),
        timeout=30.0,
        fetch_test=True,
    )
    success = sum(1 for s in statuses.values() if s.fetch_pass)
    timing = [
        (name, s.elapsed if s.fetch_pass else None) for name, s in statuses.items()
    ]

    total = len(sources)
    score = success / total if total else 0.0
    valid_times = [t for _, t in timing if t is not None]
    avg_time = float(np.mean(valid_times)) if valid_times else 0.0

    return {
        "score": round(score, 4),
        "weight": 0.10,
        "success": success,
        "total": total,
        "avg_response_time": round(avg_time, 3),
        "source_timing": timing,
    }
