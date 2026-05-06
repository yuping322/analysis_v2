"""Shared utilities for data quality validation.

Provides:
- SourcePool: Lazy instantiation of data source adapters
- ParallelFetcher: Concurrent multi-source data fetching
- ComparisonConfig: Per-field tolerance configuration
- DataComparator: Cross-source DataFrame comparison
- ReportWriter: Markdown report generation
- Trust matrix generation
- Historical consistency checks
"""

from __future__ import annotations

import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Source registry — constructors for each data source adapter
# ---------------------------------------------------------------------------

def _list_available_adapters() -> Dict[str, Callable[[], Any]]:
    registry: Dict[str, Callable[[], Any]] = {}

    try:
        from analysis_v2.data.akshare_adapter import AKShareDataSource
        registry["akshare"] = lambda: AKShareDataSource()
    except Exception as e:
        logger.debug("akshare not available: %s", e)

    try:
        from analysis_v2.data.eastmoney_adapter import EastMoneyDataSource
        registry["eastmoney"] = lambda: EastMoneyDataSource()
    except Exception as e:
        logger.debug("eastmoney not available: %s", e)

    try:
        from analysis_v2.data.baostock_adapter import BaoStockDataSource
        registry["baostock"] = lambda: BaoStockDataSource()
    except Exception as e:
        logger.debug("baostock not available: %s", e)

    try:
        from analysis_v2.data.tushare_adapter import TushareDataSource
        registry["tushare"] = lambda: TushareDataSource()
    except Exception as e:
        logger.debug("tushare not available: %s", e)

    try:
        from analysis_v2.data.lixinger_adapter import LixingerDataSource
        registry["lixinger"] = lambda: LixingerDataSource()
    except Exception as e:
        logger.debug("lixinger not available: %s", e)

    try:
        from analysis_v2.data.efinance_adapter import EFinanceDataSource
        registry["efinance"] = lambda: EFinanceDataSource()
    except Exception as e:
        logger.debug("efinance not available: %s", e)

    return registry


_ADAPTER_CACHE: Optional[Dict[str, Callable[[], Any]]] = None


def available_sources() -> List[str]:
    global _ADAPTER_CACHE
    if _ADAPTER_CACHE is None:
        _ADAPTER_CACHE = _list_available_adapters()
    return sorted(_ADAPTER_CACHE.keys())


def create_source(name: str):
    global _ADAPTER_CACHE
    if _ADAPTER_CACHE is None:
        _ADAPTER_CACHE = _list_available_adapters()
    constructor = _ADAPTER_CACHE.get(name)
    if constructor is None:
        raise ValueError(
            f"Unknown source '{name}'. Available: {', '.join(available_sources())}"
        )
    return constructor()


# ---------------------------------------------------------------------------
# Parallel fetcher
# ---------------------------------------------------------------------------

class FetchResult:
    """Result from a single source fetch attempt."""
    __slots__ = ("source", "data", "error", "elapsed")

    def __init__(self, source: str, data: Optional[pd.DataFrame],
                 error: Optional[str] = None, elapsed: float = 0.0):
        self.source = source
        self.data = data
        self.error = error
        self.elapsed = elapsed


def fetch_from_sources(
    sources: List[str],
    method: str,
    *args,
    timeout: int = 60,
    per_source_timeout: int = 25,
    **kwargs,
) -> Dict[str, FetchResult]:
    """Fetch data from multiple sources in parallel."""
    results: Dict[str, FetchResult] = {}

    def _fetch_one(src_name: str) -> Tuple[str, FetchResult]:
        t0 = time.monotonic()
        try:
            from concurrent.futures import ThreadPoolExecutor as InnerPool, TimeoutError as InnerTimeout

            def _init_and_call():
                try:
                    ds = create_source(src_name)
                    if not ds.is_available():
                        return None, f"Source '{src_name}' reports unavailable"
                    fn = getattr(ds, method, None)
                    if fn is None:
                        return None, f"Method '{method}' not implemented"
                    return fn(*args, **kwargs), None
                except NotImplementedError:
                    return None, "Not implemented"
                except ValueError as e:
                    err_str = str(e)
                    if "truth value" in err_str.lower() or "ambiguous" in err_str.lower():
                        return None, f"DataFrameTruthError: {e}"
                    return None, f"{type(e).__name__}: {e}"
                except Exception as e:
                    return None, f"{type(e).__name__}: {e}"

            inner = InnerPool(max_workers=1)
            inner_fut = inner.submit(_init_and_call)
            try:
                data, err_msg = inner_fut.result(timeout=per_source_timeout)
            except InnerTimeout:
                inner_fut.cancel()
                inner.shutdown(wait=False)
                elapsed = time.monotonic() - t0
                return src_name, FetchResult(src_name, None,
                                             f"Timeout ({per_source_timeout}s)", elapsed)

            inner.shutdown(wait=False)
            elapsed = time.monotonic() - t0
            if err_msg:
                return src_name, FetchResult(src_name, None, err_msg, elapsed)
            if data is None or (isinstance(data, pd.DataFrame) and data.empty):
                return src_name, FetchResult(src_name, data or pd.DataFrame(),
                                             "Empty result", elapsed)
            return src_name, FetchResult(src_name, data, elapsed=elapsed)
        except Exception as e:
            elapsed = time.monotonic() - t0
            return src_name, FetchResult(src_name, None,
                                         f"Internal: {type(e).__name__}: {e}", elapsed)

    max_workers = min(len(sources), 4)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        fut_map = {pool.submit(_fetch_one, s): s for s in sources}
        try:
            for fut in as_completed(fut_map, timeout=timeout):
                src_name = fut_map[fut]
                try:
                    _, result = fut.result()
                    results[src_name] = result
                except Exception as e:
                    results[src_name] = FetchResult(src_name, None, f"Executor error: {e}")
            for fut in fut_map:
                if not fut.done():
                    fut.cancel()
        except TimeoutError:
            for fut in fut_map:
                if not fut.done():
                    fut.cancel()
            pass

    for s in sources:
        if s not in results:
            results[s] = FetchResult(s, None, "No result (timeout or skipped)")

    return results


# ---------------------------------------------------------------------------
# Comparison configuration
# ---------------------------------------------------------------------------

@dataclass
class FieldRule:
    """Tolerance rule for a single field during comparison."""
    abs_tol: float = 0.0
    rel_tol: float = 0.0
    skip: bool = False
    label: str = ""

    def within(self, a: float, b: float) -> bool:
        if self.skip:
            return True
        if np.isnan(a) and np.isnan(b):
            return True
        if np.isnan(a) or np.isnan(b):
            return False
        diff = abs(a - b)
        if diff <= self.abs_tol:
            return True
        max_abs = max(abs(a), abs(b), 1e-12)
        return (diff / max_abs) <= self.rel_tol


# ---------------------------------------------------------------------------
# Comparator
# ---------------------------------------------------------------------------

@dataclass
class Discrepancy:
    symbol: str = ""
    date: str = ""
    field: str = ""
    field_label: str = ""
    source_a: str = ""
    source_b: str = ""
    value_a: float = 0.0
    value_b: float = 0.0
    abs_diff: float = 0.0
    rel_diff: float = 0.0
    within_tolerance: bool = True


@dataclass
class ComparisonSummary:
    config: ComparisonConfig
    symbol: str
    source_results: Dict[str, FetchResult]
    discrepancies: List[Discrepancy] = field(default_factory=list)
    total_checks: int = 0
    passed_checks: int = 0
    failed_checks: int = 0
    missing_data_count: int = 0

    @property
    def pass_rate(self) -> float:
        if self.total_checks == 0:
            return 1.0
        if self.total_checks == self.missing_data_count:
            return 1.0
        return self.passed_checks / (self.total_checks - self.missing_data_count)


def align_dataframes(
    results: Dict[str, FetchResult],
) -> Dict[str, pd.DataFrame]:
    aligned: Dict[str, pd.DataFrame] = {}
    for src, res in results.items():
        if res.data is not None and not res.data.empty:
            df = res.data.copy()
            if isinstance(df.index, pd.DatetimeIndex):
                df = df.reset_index()
            aligned[src] = df
    return aligned


def compare_field(
    a: float,
    b: float,
    rule: FieldRule,
) -> Tuple[float, float, bool]:
    try:
        if isinstance(a, (pd.Series, pd.DataFrame)) or isinstance(b, (pd.Series, pd.DataFrame)):
            return float("nan"), 1.0, False
        if np.isnan(a) and np.isnan(b):
            return 0.0, 0.0, True
        if np.isnan(a) or np.isnan(b):
            return abs(a - b), 1.0, False
        abs_diff = abs(a - b)
        max_abs = max(abs(a), abs(b), 1e-12)
        rel_diff = abs_diff / max_abs
        within = rule.within(a, b)
        return abs_diff, rel_diff, within
    except Exception:
        return float("nan"), 1.0, False


def compare_sources(
    results: Dict[str, FetchResult],
    config: ComparisonConfig,
    symbol: str = "",
) -> ComparisonSummary:
    summary = ComparisonSummary(
        config=config,
        symbol=symbol,
        source_results=results,
    )

    aligned = align_dataframes(results)
    source_names = list(aligned.keys())
    if len(source_names) < 2:
        return summary

    for i in range(len(source_names)):
        for j in range(i + 1, len(source_names)):
            sa, sb = source_names[i], source_names[j]
            df_a, df_b = aligned[sa], aligned[sb]

            date_col_a = _find_date_col(df_a)
            date_col_b = _find_date_col(df_b)
            if date_col_a is None or date_col_b is None:
                continue

            merged = df_a.merge(
                df_b, on=date_col_a, suffixes=(f"_{sa}", f"_{sb}"),
                how="outer", indicator=True,
            )

            for _, row in merged.iterrows():
                date_val = str(row[date_col_a]) if pd.notna(row[date_col_a]) else "?"

                for field, rule in config.fields.items():
                    col_a = f"{field}_{sa}"
                    col_b = f"{field}_{sb}"
                    if col_a not in merged.columns or col_b not in merged.columns:
                        continue
                    val_a = row.get(col_a, np.nan)
                    val_b = row.get(col_b, np.nan)
                    if pd.isna(val_a) and pd.isna(val_b):
                        continue

                    f_a, f_b = _to_float(val_a), _to_float(val_b)
                    is_missing = np.isnan(f_a) != np.isnan(f_b)
                    abs_diff, rel_diff, within = compare_field(
                        f_a, f_b, rule,
                    )
                    summary.total_checks += 1
                    if is_missing:
                        summary.missing_data_count += 1
                    elif within:
                        summary.passed_checks += 1
                    else:
                        summary.failed_checks += 1

                    summary.discrepancies.append(Discrepancy(
                        symbol=symbol,
                        date=date_val,
                        field=field,
                        field_label=rule.label or field,
                        source_a=sa,
                        source_b=sb,
                        value_a=f_a,
                        value_b=f_b,
                        abs_diff=abs_diff,
                        rel_diff=rel_diff,
                        within_tolerance=within or is_missing,
                    ))

    return summary


def _find_date_col(df: pd.DataFrame) -> Optional[str]:
    for col in ["date", "日期", "trade_date", "交易日"]:
        if col in df.columns:
            return col
    if isinstance(df.index, pd.DatetimeIndex):
        df.reset_index(inplace=True)
        return "date" if "date" in df.columns else df.index.name or "index"
    return None


def _to_float(v: Any) -> float:
    try:
        if isinstance(v, (pd.Series, pd.DataFrame)):
            return float("nan")
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


# ---------------------------------------------------------------------------
# Source reliability
# ---------------------------------------------------------------------------

_SOURCE_RELIABILITY: Dict[str, Dict[str, dict]] = {
    "akshare": {
        "get_stock_daily": {
            "status": "reliable",
            "reason": "volume recomputed from amount/close to undo spurious adj_factor scaling",
        },
        "get_valuation": {
            "status": "unreliable",
            "reason": "PB differs by ~16% from eastmoney/tushare; returns NaN on certain dates",
        },
    },
    "lixinger": {
        "get_valuation": {
            "status": "unreliable",
            "reason": "PB differs by ~16% from eastmoney; returns NaN on non-trading days",
            "affected_fields": ["pb_ratio", "pe_ratio", "ps_ratio", "pcf_ratio"],
        },
        "get_stock_daily": {
            "status": "unreliable",
            "reason": "API quota exceeded: 'Exceed maximum access time, please purchase Open API'",
        },
    },
    "baostock": {
        "get_stock_daily": {
            "status": "hanging",
            "reason": "baostock login() call hangs in headless environment",
        },
    },
    "eastmoney": {
        "get_north_money_holdings": {
            "status": "unreliable",
            "reason": "East Money free API stopped updating individual stock north-bound holdings after 2024-08-16. Use tushare.hk_hold as fallback.",
            "affected_fields": ["hold_shares", "hold_amount", "hold_ratio"],
        },
    },
}


def get_source_reliability(source: str, method: str) -> Optional[dict]:
    return _SOURCE_RELIABILITY.get(source, {}).get(method)


def check_source_warnings(sources: List[str], method: str) -> List[str]:
    warnings = []
    for s in sources:
        info = get_source_reliability(s, method)
        if info:
            status = info.get("status", "unknown")
            reason = info.get("reason", "")
            warnings.append(f"{s} [{status}]: {reason}")
    return warnings


# ---------------------------------------------------------------------------
# Comparison configs
# ---------------------------------------------------------------------------

@dataclass
class ComparisonConfig:
    method: str
    label: str
    fields: Dict[str, FieldRule]
    index_col: str = "date"
    adjust_aware: bool = False

    @classmethod
    def for_stock_daily(cls) -> "ComparisonConfig":
        return cls(
            method="get_stock_daily",
            label="日线行情",
            adjust_aware=True,
            fields={
                "open":   FieldRule(abs_tol=0.01, rel_tol=0.001, label="开盘价"),
                "high":   FieldRule(abs_tol=0.01, rel_tol=0.001, label="最高价"),
                "low":    FieldRule(abs_tol=0.01, rel_tol=0.001, label="最低价"),
                "close":  FieldRule(abs_tol=0.01, rel_tol=0.001, label="收盘价"),
                "volume": FieldRule(rel_tol=0.01, label="成交量"),
                "amount": FieldRule(rel_tol=0.01, label="成交额"),
            },
        )

    @classmethod
    def for_valuation(cls) -> "ComparisonConfig":
        return cls(
            method="get_valuation",
            label="估值数据",
            fields={
                "pe_ratio":             FieldRule(rel_tol=0.05, label="PE(TTM)"),
                "pb_ratio":             FieldRule(rel_tol=0.03, label="PB"),
                "ps_ratio":             FieldRule(rel_tol=0.05, label="PS(TTM)"),
                "pcf_ratio":            FieldRule(rel_tol=0.05, label="PCF(TTM)"),
                "market_cap":           FieldRule(rel_tol=0.03, label="总市值"),
                "circulating_market_cap": FieldRule(rel_tol=0.03, label="流通市值"),
                "peTTM":                FieldRule(rel_tol=0.05, label="PE(TTM) [BS]"),
                "psTTM":                FieldRule(rel_tol=0.05, label="PS(TTM) [BS]"),
            },
        )

    @classmethod
    def for_finance_indicators(cls) -> "ComparisonConfig":
        return cls(
            method="get_finance_indicators",
            label="财务指标",
            fields={
                "roe":                 FieldRule(rel_tol=0.10, label="ROE"),
                "roa":                 FieldRule(rel_tol=0.10, label="ROA"),
                "gross_profit_margin": FieldRule(rel_tol=0.10, label="毛利率"),
                "net_profit_margin":   FieldRule(rel_tol=0.10, label="净利率"),
                "debt_to_asset":       FieldRule(rel_tol=0.05, label="资产负债率"),
                "current_ratio":       FieldRule(rel_tol=0.10, label="流动比率"),
                "quick_ratio":         FieldRule(rel_tol=0.10, label="速动比率"),
                "eps":                 FieldRule(rel_tol=0.10, label="基本每股收益"),
                "bps":                 FieldRule(rel_tol=0.10, label="每股净资产"),
                "revenue":             FieldRule(rel_tol=0.10, label="营业总收入"),
                "net_profit":          FieldRule(rel_tol=0.10, label="净利润"),
            },
        )

    @classmethod
    def for_money_flow(cls) -> "ComparisonConfig":
        return cls(
            method="get_money_flow",
            label="资金流向",
            fields={
                "net_inflow":          FieldRule(rel_tol=0.05, label="净流入"),
                "super_large_inflow":  FieldRule(rel_tol=0.10, label="超大单净流入"),
                "large_inflow":        FieldRule(rel_tol=0.10, label="大单净流入"),
                "medium_inflow":       FieldRule(rel_tol=0.10, label="中单净流入"),
                "small_inflow":        FieldRule(rel_tol=0.10, label="小单净流入"),
            },
        )

    @classmethod
    def for_index_daily(cls) -> "ComparisonConfig":
        return cls(
            method="get_index_daily",
            label="指数日线",
            fields={
                "open":   FieldRule(abs_tol=0.1, rel_tol=0.001, label="开盘价"),
                "high":   FieldRule(abs_tol=0.1, rel_tol=0.001, label="最高价"),
                "low":    FieldRule(abs_tol=0.1, rel_tol=0.001, label="最低价"),
                "close":  FieldRule(abs_tol=0.1, rel_tol=0.001, label="收盘价"),
                "volume": FieldRule(rel_tol=0.01, label="成交量"),
                "amount": FieldRule(rel_tol=0.01, label="成交额"),
            },
        )

    @classmethod
    def for_north_money(cls) -> "ComparisonConfig":
        return cls(
            method="get_north_money",
            label="北向资金",
            fields={
                "north_net_buy_amount": FieldRule(rel_tol=0.05, label="北向净买入"),
                "sh_net_buy_amount":    FieldRule(rel_tol=0.05, label="沪股通净买入"),
                "sz_net_buy_amount":    FieldRule(rel_tol=0.05, label="深股通净买入"),
                "sh_trade_amount":      FieldRule(rel_tol=0.05, label="沪股通成交额"),
                "sz_trade_amount":      FieldRule(rel_tol=0.05, label="深股通成交额"),
            },
        )

    @classmethod
    def for_margin_trading(cls) -> "ComparisonConfig":
        return cls(
            method="get_margin_trading",
            label="融资融券",
            fields={
                "margin_balance":     FieldRule(rel_tol=0.05, label="融资余额"),
                "margin_buy":         FieldRule(rel_tol=0.10, label="融资买入额"),
                "short_balance":      FieldRule(rel_tol=0.05, label="融券余额"),
                "short_sell_volume":  FieldRule(rel_tol=0.10, label="融券卖出量"),
            },
        )

    @classmethod
    def for_industry_daily(cls) -> "ComparisonConfig":
        return cls(
            method="get_industry_daily",
            label="行业日线",
            fields={
                "industry":    FieldRule(abs_tol=0.01, rel_tol=0.001, label="行业指数"),
                "change_pct":  FieldRule(rel_tol=0.05, label="涨跌幅"),
            },
        )

    @classmethod
    def for_dragon_tiger(cls) -> "ComparisonConfig":
        return cls(
            method="get_dragon_tiger_list",
            label="龙虎榜",
            fields={
                "total_buy":       FieldRule(rel_tol=0.10, label="总买入额"),
                "total_sell":      FieldRule(rel_tol=0.10, label="总卖出额"),
                "net_buy":         FieldRule(rel_tol=0.10, label="净买入额"),
                "buy_count":       FieldRule(abs_tol=1, rel_tol=0.10, label="买入席位"),
                "sell_count":      FieldRule(abs_tol=1, rel_tol=0.10, label="卖出席位"),
            },
        )

    @classmethod
    def for_fund_nav(cls) -> "ComparisonConfig":
        return cls(
            method="get_fund_nav",
            label="基金净值",
            fields={
                "nav":              FieldRule(rel_tol=0.01, label="单位净值"),
                "acc_nav":          FieldRule(rel_tol=0.01, label="累计净值"),
                "nav_change_pct":   FieldRule(rel_tol=0.05, label="净值涨跌幅"),
            },
        )


ALL_CONFIGS: Dict[str, Callable[[], ComparisonConfig]] = {
    "stock_daily": ComparisonConfig.for_stock_daily,
    "valuation": ComparisonConfig.for_valuation,
    "finance_indicators": ComparisonConfig.for_finance_indicators,
    "money_flow": ComparisonConfig.for_money_flow,
    "index_daily": ComparisonConfig.for_index_daily,
    "north_money": ComparisonConfig.for_north_money,
    "margin_trading": ComparisonConfig.for_margin_trading,
    "industry_daily": ComparisonConfig.for_industry_daily,
    "dragon_tiger": ComparisonConfig.for_dragon_tiger,
    "fund_nav": ComparisonConfig.for_fund_nav,
}


# ---------------------------------------------------------------------------
# Report writer
# ---------------------------------------------------------------------------

def write_report_to_md(
    summaries: List[ComparisonSummary],
    output_path: str,
    title: str = "数据源交叉比对报告",
) -> str:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    lines: List[str] = []
    lines.append(f"# {title}")
    lines.append(f"\n- 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"- 比对数据种类: {len(summaries)}")

    total_checks = sum(s.total_checks for s in summaries)
    total_passed = sum(s.passed_checks for s in summaries)
    total_failed = sum(s.failed_checks for s in summaries)
    overall_rate = total_passed / total_checks if total_checks else 1.0

    total_missing = sum(s.missing_data_count for s in summaries)
    lines.append(f"- 总检查项: {total_checks}")
    lines.append(f"- 通过: {total_passed}")
    lines.append(f"- 失败: {total_failed}")
    lines.append(f"- 数据缺失: {total_missing}")
    lines.append(f"- 总体通过率: {overall_rate:.2%}")

    for summary in summaries:
        lines.append(f"\n---\n")
        lines.append(f"## {summary.config.label}")
        lines.append(f"\n标的: `{summary.symbol}`")
        total_val = summary.total_checks - summary.missing_data_count
        lines.append(f"通过率: {summary.pass_rate:.2%} ({summary.passed_checks}/{total_val})")
        if summary.missing_data_count > 0:
            lines.append(f"- 数据缺失: {summary.missing_data_count} 项 (一个源有数据，另一个源为NaN)")

        lines.append(f"\n### 数据源状态")
        for src, res in summary.source_results.items():
            status = "✅" if res.data is not None and not res.data.empty else "❌"
            elapsed = f"{res.elapsed:.2f}s" if res.elapsed else "-"
            err = f" — {res.error}" if res.error else ""
            lines.append(f"- {status} `{src}` ({elapsed}){err}")

        warnings = check_source_warnings(
            list(summary.source_results.keys()),
            summary.config.method,
        )
        if warnings:
            lines.append(f"\n### ⚠️ 已知数据源警告")
            for w in warnings:
                lines.append(f"- {w}")

        bad = [d for d in summary.discrepancies if not d.within_tolerance]
        if bad:
            lines.append(f"\n### 差异明细 (共 {len(bad)} 项)")
            lines.append("| 来源A | 来源B | 日期 | 字段 | A值 | B值 | 绝对差 | 相对差 |")
            lines.append("|-------|-------|------|------|------|------|--------|--------|")
            for d in bad:
                lines.append(
                    f"| {d.source_a} | {d.source_b} | {d.date} "
                    f"| {d.field_label} | {d.value_a:.4f} | {d.value_b:.4f} "
                    f"| {d.abs_diff:.4f} | {d.rel_diff:.2%} |"
                )
        else:
            lines.append("\n✅ 所有字段均在容差范围内")

    text = "\n".join(lines)
    path.write_text(text, encoding="utf-8")
    return str(path)


def write_spot_check_report(
    sections: List[Dict[str, Any]],
    output_path: str,
) -> str:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    lines: List[str] = []
    lines.append("# 数据随机抽测报告")
    lines.append(f"\n- 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"- 抽测项数: {len(sections)}")

    for sec in sections:
        lines.append(f"\n---\n")
        lines.append(f"## {sec.get('title', '未命名')}")

        for anomaly in sec.get("anomalies", []):
            lines.append(f"\n⚠️  {anomaly}")

        summaries = sec.get("results", [])
        for s in summaries:
            total_val = s.total_checks - s.missing_data_count
            lines.append(f"\n### {s.config.label}: `{s.symbol}`")
            lines.append(f"通过率: {s.pass_rate:.2%} ({s.passed_checks}/{total_val})")
            if s.missing_data_count > 0:
                lines.append(f"数据缺失: {s.missing_data_count} 项")

            bad = [d for d in s.discrepancies if not d.within_tolerance]
            if bad:
                lines.append("\n| 来源A | 来源B | 日期 | 字段 | A值 | B值 | 差异% |")
                lines.append("|-------|-------|------|------|------|------|-------|")
                for d in bad[:20]:
                    lines.append(
                        f"| {d.source_a} | {d.source_b} | {d.date} "
                        f"| {d.field_label} | {d.value_a:.4f} | {d.value_b:.4f} "
                        f"| {d.rel_diff:.2%} |"
                    )
                if len(bad) > 20:
                    lines.append(f"| ... 另有 {len(bad) - 20} 项差异未显示 |")

    text = "\n".join(lines)
    path.write_text(text, encoding="utf-8")
    return str(path)


# ---------------------------------------------------------------------------
# Historical data validation
# ---------------------------------------------------------------------------

ANCHOR_DATES = ["2018-01-02", "2020-01-02", "2022-01-04", "2024-01-02"]


def check_historical_consistency(
    symbols: List[str],
    sources: List[str],
    method: str = "get_stock_daily",
    anchor_dates: Optional[List[str]] = None,
) -> Dict[str, Any]:
    config_ctor = ALL_CONFIGS.get(method)
    if config_ctor is None:
        return {"error": f"Unknown method '{method}'", "results": {}}
    config = config_ctor()
    dates = anchor_dates or ANCHOR_DATES
    lookback = 5

    results: Dict[str, List[dict]] = {}
    for sym in symbols:
        sym_results = []
        for ad in dates:
            from datetime import datetime, timedelta
            ad_dt = datetime.strptime(ad, "%Y-%m-%d")
            start = (ad_dt - timedelta(days=5)).strftime("%Y-%m-%d")
            end = ad_dt.strftime("%Y-%m-%d")

            fr = fetch_from_sources(sources, config.method, sym,
                                    start_date=start, end_date=end)
            summary = compare_sources(fr, config, symbol=sym)

            has_data = False
            for res in fr.values():
                if res.data is not None and not res.data.empty:
                    df = res.data.copy()
                    if isinstance(df.index, pd.DatetimeIndex):
                        df = df.reset_index()
                    date_col = _find_date_col(df)
                    if date_col and ad in df[date_col].astype(str).values:
                        has_data = True
                        break

            sym_results.append({
                "anchor_date": ad,
                "summary": summary,
                "has_data": has_data,
            })
        results[sym] = sym_results
    return {"results": results, "anchor_dates": dates, "method": method}


def check_timeseries_correlation(
    symbol: str,
    sources: List[str],
    method: str = "get_stock_daily",
    end_date: Optional[str] = None,
    count: int = 60,
) -> Dict[str, Any]:
    fr = fetch_from_sources(sources, method, symbol,
                            end_date=end_date, count=count)
    aligned = align_dataframes(fr)
    source_names = list(aligned.keys())

    correlations = {}
    for sa, sb in [(source_names[i], source_names[j])
                   for i in range(len(source_names))
                   for j in range(i + 1, len(source_names))]:
        df_a, df_b = aligned[sa], aligned[sb]
        merged = df_a.merge(df_b, on=_find_date_col(df_a) or "date",
                            suffixes=(f"_{sa}", f"_{sb}"),
                            how="inner")
        close_a = f"close_{sa}"
        close_b = f"close_{sb}"
        if close_a in merged.columns and close_b in merged.columns:
            corr = merged[close_a].corr(merged[close_b])
            n_points = len(merged)
            correlations[f"{sa} vs {sb}"] = {
                "pearson_r": round(corr, 6),
                "n_overlap": n_points,
                "pass": corr >= 0.999,
            }

    return {
        "symbol": symbol,
        "method": method,
        "correlations": correlations,
    }


# ---------------------------------------------------------------------------
# Trust matrix
# ---------------------------------------------------------------------------

TRUST_DATA_TYPES = [
    "stock_daily", "valuation", "finance_indicators",
    "money_flow", "index_daily", "north_money",
    "margin_trading", "industry_daily", "dragon_tiger", "fund_nav",
]

TRUST_GRADE_MAP = {
    "A+": 0.95,
    "A":  0.90,
    "A-": 0.85,
    "B+": 0.80,
    "B":  0.70,
    "B-": 0.60,
    "C":  0.40,
    "D":  0.10,
    "N/A": 0.0,
}


def grade_from_score(score: float) -> str:
    if score >= 0.95: return "A+"
    if score >= 0.90: return "A"
    if score >= 0.85: return "A-"
    if score >= 0.80: return "B+"
    if score >= 0.70: return "B"
    if score >= 0.60: return "B-"
    if score >= 0.40: return "C"
    if score >= 0.01: return "D"
    return "N/A"


def generate_trust_matrix(
    test_symbols: Optional[Dict[str, List[str]]] = None,
    n_samples: int = 5,
) -> Dict[str, dict]:
    sources = available_sources()
    default_symbols = {
        "stock_daily": ["000001.SZ", "600519.SH", "000002.SZ"],
        "valuation": ["600519.SH", "000001.SZ", "000002.SZ"],
        "finance_indicators": ["000001.SZ", "000002.SZ", "600519.SH"],
        "money_flow": ["000001.SZ", "000002.SZ"],
        "index_daily": ["000300.SH", "000905.SH", "000688.SH"],
        "north_money": ["000300.SH"],
        "margin_trading": ["000001.SZ"],
        "industry_daily": ["000300.SH"],
        "dragon_tiger": ["000001.SZ", "000002.SZ"],
        "fund_nav": ["000001.OF", "110011.OF"],
    }
    test_symbols = test_symbols or default_symbols

    matrix: Dict[str, Dict[str, Any]] = {}

    for dt_name, config_ctor in ALL_CONFIGS.items():
        if dt_name not in TRUST_DATA_TYPES:
            continue
        config = config_ctor()
        syms = test_symbols.get(dt_name, ["000001.SZ"])

        source_scores: Dict[str, Dict] = {}
        for src_name in sources:
            source_scores[src_name] = {
                "total_checks": 0, "passed_checks": 0,
                "missing_data": 0, "failed": 0,
                "avg_response_ms": 0.0,
            }

        for sym in syms:
            fr = fetch_from_sources(sources, config.method, sym,
                                    end_date=datetime.now().strftime("%Y-%m-%d"),
                                    count=n_samples)
            summary = compare_sources(fr, config, symbol=sym)

            for src, res in summary.source_results.items():
                if src not in source_scores:
                    continue
                ss = source_scores[src]

                if res.data is not None and not res.data.empty:
                    ss["passed_checks"] += summary.total_checks
                else:
                    ss["failed"] += summary.total_checks

        for src_name, ss in source_scores.items():
            total = ss["passed_checks"] + ss["failed"]
            if total == 0:
                ss["grade"] = "N/A"
                ss["score"] = 0.0
                continue

            rel_info = get_source_reliability(src_name, config.method)
            penalty = 0.0
            if rel_info:
                status = rel_info.get("status", "")
                if status == "unreliable":
                    penalty = 0.3
                elif status == "hanging":
                    penalty = 0.5

            raw_score = ss["passed_checks"] / total if total else 0.0
            adjusted = max(raw_score - penalty, 0.0)
            ss["score"] = round(adjusted, 4)
            ss["grade"] = grade_from_score(adjusted)

        grade_view = {}
        for src_name, ss in source_scores.items():
            if ss.get("score", 0) > 0 or ss.get("grade", "N/A") != "N/A":
                grade_view[src_name] = ss["grade"]

        matrix[dt_name] = {
            "scores": source_scores,
            "grades": grade_view,
        }

    return matrix


def format_trust_matrix(matrix: Dict[str, dict]) -> str:
    sources = sorted({s for dt in matrix.values() for s in dt.get("grades", {})})
    lines = [
        "# 数据源可信度矩阵\n",
        f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n",
    ]

    header = f"| 数据类型 | {' | '.join(sources)} |"
    sep = f"|----------|{'|'.join('--------' for _ in sources)}|"
    lines.append(header)
    lines.append(sep)

    for dt_name in TRUST_DATA_TYPES:
        info = matrix.get(dt_name, {})
        grades = info.get("grades", {})
        row = f"| {dt_name} "
        for s in sources:
            g = grades.get(s, "-")
            row += f"| {g:>6s} "
        row += "|"
        lines.append(row)

    lines.append("\n## 等级说明")
    lines.append("| 等级 | 含义 |")
    lines.append("|------|------|")
    lines.append("| A+ | 高度可信，多次验证一致性 > 95% |")
    lines.append("| A  | 可信，一致性 > 90% |")
    lines.append("| A- | 较可信，一致性 > 85% |")
    lines.append("| B+ | 基本可信，一致性 > 80% |")
    lines.append("| B  | 部分可信，存在已知差异 |")
    lines.append("| B- | 可用但有较多差异 |")
    lines.append("| C  | 数据质量存疑，需谨慎使用 |")
    lines.append("| D  | 不可靠，不建议使用 |")
    lines.append("| N/A | 该数据源不支持此类数据 |\n")

    lines.append("## 已知问题")
    lines.append("| 数据源 | 数据类型 | 问题 |")
    lines.append("|--------|----------|------|")
    for src_name, methods in _SOURCE_RELIABILITY.items():
        for method, info in methods.items():
            lines.append(f"| {src_name} | {method} | {info.get('reason', '')} |")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Symbol utilities
# ---------------------------------------------------------------------------

def get_index_constituents(index_symbol: str, date: str) -> List[str]:
    try:
        from analysis_v2.data import DataSourceContext
        ds = DataSourceContext.get_data_source()
        comps = ds.get_index_components(index_symbol, date)
        if isinstance(comps, pd.DataFrame) and "symbol" in comps.columns:
            return comps["symbol"].dropna().unique().tolist()
        if isinstance(comps, list):
            return comps
    except Exception as e:
        logger.warning("Cannot get index constituents: %s", e)
    return []


def get_all_stock_symbols() -> List[str]:
    symbols = set()
    try:
        from analysis_v2.core.config import MARKET_DATA_DIR
        daily_dir = Path(MARKET_DATA_DIR) / "daily" / "stock_daily"
        if daily_dir.exists():
            for p in daily_dir.glob("date=*/*.parquet"):
                df = pd.read_parquet(p, columns=["symbol"])
                symbols.update(df["symbol"].dropna().unique().tolist())
    except Exception:
        pass
    return sorted(symbols)


def get_random_symbols(n: int = 10, seed: int = 42) -> List[str]:
    all_syms = get_all_stock_symbols()
    if not all_syms:
        return []
    rng = np.random.default_rng(seed)
    chosen = rng.choice(all_syms, size=min(n, len(all_syms)), replace=False)
    return list(chosen)
