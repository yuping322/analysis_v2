"""analysis_v2/api — Unified API for agents and researchers.

用法（按优先级）：
    from analysis_v2.api import do      # 只需一个函数入口
    from analysis_v2.api import *        # 或逐个导入

do() 是统一入口，Agent 只需记住一个函数名：

    avail  = do("factor_availability", start="2026-06-01")
    result = do("assess_market", preset="4d", start="2026-06-01")
    ic     = do("eval_ic", factors=["pb_ratio"], start="2026-06-01")
    decay  = do("eval_ic_decay", factor_panel=..., close_panel=...)
    presets = do("list_presets")

可用 task 名（按 do() task_map 顺序）：
  基础        factor_availability, assess_market, eval_ic, eval_ic_decay,
              evaluate_factors, conditional_ic,
              load_factors, load_market_data, compute_factors,
              list_dimensions, list_presets,
  自定义因子  custom_factor, neutralize,
  评估        walkforward, data_quality, group_returns, factor_pipeline,
  事件数据    fetch_event, list_event_tables,
  因子生命周期  factor_ingest, factor_graduate, strategy_certify, strategy_decay,
  API facade v1  screen_factors, walk_forward_ic, fdr_select, certify_factor,
                  backtest_weights, eval_expression, factor_manifest
                  （这七个签名由 tests/api/test_api_contract.py 锁，是 ADR-0006
                  对外承诺的稳定面；变更须同步 bump __api_version__ major）
  全量认证       certify_factor_full —— 跑 UnifiedEvaluator 的完整 Gate 组合
                  （quality_gate/dsr/pbo/neutralized_ic/lookahead/oos/fdr 等），
                  是因子"是否真的认证通过"的权威结论；certify_factor 只跑
                  OOS 一项，不要把它当成完整认证的替代（不在上面签名锁定
                  集合内，暂未冻结）

具体函数（do() 内部调用它们）：

    load_factors(dims, start, end)              # 加载缓存因子面板
    run_assessment(preset, start, end, mode)    # 市场评估
    quick_eval(factors, start, end, min_dates)  # 快速 IC 评估
    eval_ic_decay(factor_panel, close_panel, ...)  # IC 衰减分析
    factor_availability(start, end, dims)       # 因子可用性检查
    load_market_data(start, end)                # 加载原始行情
    compute_factors(start, end)                 # 从行情算因子
    evaluate_factors(factor_panels, close, ...)  # 全面因子评估

外部消费方（如 qsearch 项目）稳定面 — 见 ADR-0006：
仅上述 task 集合（通过 do() 或直接 import）对外承诺签名稳定，签名变更
须同步 bump __api_version__（见 tests/api/test_api_contract.py）。门面
之外的模块（analysis_v2 内部实现细节）不承诺稳定。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from analysis_v2.core import FactorCache
from analysis_v2.data.event_live import fetch as _event_fetch
from analysis_v2.data.event_live import supported_tables as _event_tables

logger = logging.getLogger(__name__)

__api_version__ = "1.0.0"


def _load_specific_factors(
    factor_names: list[str],
    start: str,
    end: str,
    cache_dir: str = "data_cache",
) -> dict[str, pd.DataFrame]:
    """Load only specific factor columns using parquet column projection.

    Much faster than loading all factors and filtering.
    For pe_ratio, pb_ratio in factors_financial.parquet: typically <5s for 1 day.
    """
    base = Path(cache_dir) / "factors"
    if not base.exists():
        logger.warning("Factor cache not found at %s", base)
        return {}

    s_dt = pd.to_datetime(start)
    e_dt = pd.to_datetime(end)

    # Collect date directories in range
    date_dirs: list[Path] = []
    for yr in range(s_dt.year, e_dt.year + 1):
        year_dir = base / str(yr)
        if not year_dir.is_dir():
            continue
        for subdir in sorted(year_dir.iterdir()):
            if not subdir.is_dir():
                continue
            try:
                dt = pd.to_datetime(subdir.name)
                if s_dt <= dt <= e_dt:
                    date_dirs.append(subdir)
            except Exception:
                pass

    if not date_dirs:
        return {}

    # Scan the date dir with the most parquet files for schema discovery
    # (earliest dates may not have all factor files yet)
    needed = set(factor_names)
    scan_dir = max(date_dirs, key=lambda d: len(list(d.glob("factors_*.parquet"))))
    factor_file_map: dict[str, str] = {}
    # Case-insensitive fallback: API name (pb_ratio) vs parquet column (PBRATIO)
    actual_column_map: dict[str, str] = {}

    def _norm_col(name: str) -> str:
        """Normalize column name: lowercase + strip underscores."""
        return name.lower().replace("_", "")

    for fp in sorted(scan_dir.glob("factors_*.parquet")):
        schema = pq.read_schema(fp)
        col_set = set(schema.names)

        # Exact matches first — remove from needed so remaining gets case-insensitive fallback
        exact_matches = needed & col_set
        for fname in exact_matches:
            factor_file_map[fname] = fp.name
            needed.discard(fname)

        # Case-insensitive + underscore-stripped fallback for remaining unmatched names
        if needed:
            lower_map = {n.lower(): n for n in schema.names}
            norm_map = {_norm_col(n): n for n in schema.names}
            for api_name in list(needed):
                if api_name in lower_map:
                    actual_col = lower_map[api_name]
                elif api_name.lower() in lower_map:
                    actual_col = lower_map[api_name.lower()]
                elif _norm_col(api_name) in norm_map:
                    actual_col = norm_map[_norm_col(api_name)]
                else:
                    continue
                factor_file_map[api_name] = fp.name
                actual_column_map[api_name] = actual_col
                needed.discard(api_name)

    if not factor_file_map:
        logger.warning("No parquet files contain factors: %s", factor_names)
        return {}

    # Group factors by source file
    file_factors: dict[str, set[str]] = {}
    for fname, fpath in factor_file_map.items():
        file_factors.setdefault(fpath, set()).add(fname)

    # Load data for each date
    all_records: list[pd.DataFrame] = []
    for d in date_dirs:
        date_parts: list[pd.DataFrame] = []
        for fpath, fnames in file_factors.items():
            fp = d / fpath
            if not fp.exists():
                continue
            cols_to_read = ["symbol", *sorted(actual_column_map.get(f, f) for f in fnames)]
            try:
                df = pd.read_parquet(fp, columns=cols_to_read)
                # Rename actual columns back to API names
                rename_map = {
                    v: k for k, v in actual_column_map.items() if v in df.columns
                }
                if rename_map:
                    df = df.rename(columns=rename_map)
                df["symbol"] = df["symbol"].astype(str).str.lower()
                df["date"] = pd.to_datetime(d.name)
                date_parts.append(df)
            except Exception:
                continue

        if not date_parts:
            continue

        merged = date_parts[0]
        for df in date_parts[1:]:
            merged = pd.merge(merged, df, on=["symbol", "date"], how="outer")
        all_records.append(merged)

    if not all_records:
        return {}

    raw = pd.concat(all_records, ignore_index=True)

    # Pivot into {factor_name: date x symbol} panels
    panels: dict[str, pd.DataFrame] = {}
    factor_cols = [c for c in raw.columns if c not in ("date", "symbol")]
    for col in factor_cols:
        try:
            panel = raw.pivot_table(
                index="date", columns="symbol", values=col, aggfunc="first"
            )
            panel = panel.sort_index()
            panels[col] = panel
        except Exception:
            continue
    return panels


def load_factors(
    start: str = "2026-01-01",
    end: str = "2026-07-01",
    cache_dir: str = "data_cache",
    dims: list[str] | None = None,
) -> dict[str, dict[str, pd.DataFrame]]:
    """Load cached factor panels.

    Returns {dim_name: {factor_name: DataFrame(date x symbol)}}.

    If dims is set, only those dimensions are loaded with their factor mapping.
    Otherwise returns all factor columns as raw panels in a "raw" key.
    """
    if dims:
        from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
            load_dimensions,
        )

        return load_dimensions(
            dims, start_date=start, end_date=end, cache_dir=cache_dir
        )

    from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
        _load_factor_panels_cached,
    )

    panels = _load_factor_panels_cached(
        cache_dir=cache_dir, start_date=start, end_date=end
    )
    return {"raw": panels} if panels else {}


def run_assessment(
    preset: str = "4d",
    start: str = "2026-05-01",
    end: str = "2026-07-01",
    mode: str = "assess",
) -> dict[str, Any]:
    """Run market assessment (same as `analysis-v2 assess-run`).

    Args:
        preset: "4d", "8d", or "15d"
        start, end: date range
        mode: "assess" for full eval, "avail" for factor availability

    Returns:
        dict with keys: dim_alpha, significance, availability, etc.
    """
    from analysis_v2.evaluation.reporting.market_assessment.run_all import run

    return run(preset=preset, start_date=start, end_date=end, mode=mode)


def quick_eval(
    factors: list[str] | None = None,
    start: str = "2026-06-01",
    end: str = "2026-07-01",
    min_dates: int = 10,
) -> pd.DataFrame:
    """Quick factor IC evaluation — returns IC summary DataFrame.

    Uses the existing factor cache and market data close prices.
    Uses column projection to only load the needed factor columns
    (much faster than loading all factors).

    If factors is not specified, falls back to loading all factor panels
    (slower but comprehensive).

    Args:
        factors: list of factor names to evaluate, or None for all
        start, end: date range
        min_dates: minimum dates for IC calculation (default: 10)

    Returns:
        DataFrame with columns: factor, ic_mean, ic_std, ic_ir, etc.
        Empty if close data unavailable or no min_dates overlap.
    """
    from analysis_v2.evaluation.statistics.enhanced_metrics import (
        compute_enhanced_metrics,
    )

    raw_panels: dict[str, pd.DataFrame] = {}

    if isinstance(factors, dict):
        # Pre-loaded factor panels: {dim: {name: DataFrame}} — flatten
        for dim_or_name, sub in factors.items():
            if isinstance(sub, dict):
                for name, panel in sub.items():
                    if isinstance(panel, pd.DataFrame) and name not in raw_panels:
                        raw_panels[name] = panel
            elif isinstance(sub, pd.DataFrame):
                raw_panels[dim_or_name] = sub
    elif isinstance(factors, list):
        raw_panels = _load_specific_factors(factors, start=start, end=end)
    elif factors is None:
        panels = load_factors(start=start, end=end)
        raw_panels = panels.get("raw", {})
    else:
        return pd.DataFrame()

    if not raw_panels:
        logger.warning("No factor data found for %s -> %s", start, end)
        return pd.DataFrame()

    # Load close prices from market data
    market = load_market_data(start=start, end=end)
    close_panel = market.get("close")
    if close_panel is None or close_panel.empty:
        logger.warning("No close prices available; cannot compute enhanced metrics")
        return pd.DataFrame()

    # Adaptive min_dates: warm if too strict for available data
    first_name = next(iter(raw_panels))
    first_panel = raw_panels[first_name]
    common_dates = first_panel.index.intersection(close_panel.index)
    if len(common_dates) < min_dates:
        n_dates = len(common_dates)
        relaxed = max(5, n_dates - 2)
        logger.warning(
            "Only %d common dates between factor and close data (need %d). "
            "Auto-relaxing min_dates from %d to %d.",
            n_dates,
            min_dates,
            min_dates,
            relaxed,
        )
        min_dates = relaxed
        if min_dates < 1:
            return pd.DataFrame()

    return compute_enhanced_metrics(raw_panels, close_panel, min_dates=min_dates)


def factor_availability(
    start: str = "2026-01-01",
    end: str = "2026-07-01",
    dims: list[str] | None = None,
) -> dict[str, dict[str, int | list[str]]]:
    """Check per-factor availability for given dimensions.

    Returns {dim_name: {matched, wanted, matched_factors, missing_factors}}.
    Uses lightweight column-name scanning (fast, no data loading).
    Only requires the schema metadata, ~100x faster than loading panels.

    If dims is None, uses the 4D preset (Defense, Alpha, SMB, Theme).
    """
    from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
        DIMENSION_FACTOR_MAP,
        _scan_factor_columns,
    )

    if dims is None:
        dims = ["Defense", "Alpha", "SMB", "Theme"]

    available_cols = _scan_factor_columns(start_date=start, end_date=end)

    result: dict[str, dict[str, int | list[str]]] = {}
    for dim in dims:
        if dim not in DIMENSION_FACTOR_MAP:
            continue
        wanted = DIMENSION_FACTOR_MAP[dim]["factors"]
        matched_factors = [f for f in wanted if f in available_cols]
        missing_factors = [f for f in wanted if f not in available_cols]
        result[dim] = {
            "matched": len(matched_factors),
            "wanted": len(wanted),
            "matched_factors": matched_factors,
            "missing_factors": missing_factors,
        }

    return result


def load_market_data(
    start: str = "2026-01-01",
    end: str = "2026-07-01",
    cache_dir: str = "data_cache",
    columns: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Load raw OHLCV market data as panels.

    Returns {column_name: DataFrame(date x symbol)} dict with
    standard columns: open, high, low, close, volume, amount, change_pct.
    """
    base = Path(cache_dir) / "market_data" / "daily" / "stock_daily"
    if not base.exists():
        logger.warning("Market data not found at %s", base)
        return {}

    s_dt = pd.to_datetime(start)
    e_dt = pd.to_datetime(end)

    default_cols = [
        "symbol",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
        "change_pct",
        "pre_close",
    ]
    cols = list(columns or default_cols)
    if "symbol" not in cols:
        cols = ["symbol", *cols]

    records: list[pd.DataFrame] = []
    for pdir in sorted(base.glob("date=*")):
        dt_str = pdir.name.replace("date=", "")
        try:
            dt = pd.to_datetime(dt_str)
        except Exception:
            continue
        if dt < s_dt or dt > e_dt:
            continue

        parquets = list(pdir.glob("*.parquet"))
        for fp in parquets:
            try:
                # Only load columns that exist
                avail_cols = pq.read_schema(fp).names
                use_cols = [c for c in cols if c in avail_cols]
                if "symbol" not in use_cols:
                    use_cols = ["symbol", *use_cols]
                df = pd.read_parquet(fp, columns=use_cols)
                df["date"] = dt
                df["symbol"] = df["symbol"].str.lower()
                records.append(df)
                break
            except Exception:
                continue

    if not records:
        logger.warning("No market data loaded from %s (%s -> %s)", base, start, end)
        return {}

    raw = pd.concat(records, ignore_index=True)

    panels: dict[str, pd.DataFrame] = {}
    data_cols = [c for c in raw.columns if c not in ("date", "symbol")]
    for col in data_cols:
        try:
            panel = raw.pivot_table(
                index="date", columns="symbol", values=col, aggfunc="first"
            )
            panel = panel.sort_index()
            panels[col] = panel
        except Exception:
            continue

    logger.info(
        "Loaded %d market data panels (%s -> %s, %d dates)",
        len(panels),
        start,
        end,
        len(raw["date"].unique()),
    )
    return panels


def compute_factors(
    symbols: list[str] | None = None,
    start: str = "2026-01-01",
    end: str = "2026-07-01",
    categories: list[str] | None = None,
) -> dict[str, Any]:
    """Compute factors using factor_batch pipeline.

    Returns dict with status, counts, and phase timings.
    """
    from analysis_v2.factor_batch.pipeline import run
    from analysis_v2.factor_batch.types import BatchConfig

    config = BatchConfig(
        symbols=symbols or [],
        start_date=start,
        end_date=end,
        categories=categories,
    )

    result = run(config)
    return {
        "status": result.status,
        "dates_processed": result.dates_processed,
        "dates_total": result.dates_total,
        "factors_total": result.factors_total,
        "elapsed_seconds": result.elapsed_seconds,
    }


def evaluate_factors(
    factor_panels: dict[str, pd.DataFrame],
    close_panel: pd.DataFrame | None = None,
    top_n: int = 20,
    min_dates: int = 10,
    skip_deep: bool = True,
) -> dict[str, Any]:
    """Batch factor metrics: IC, group returns, correlation, deep analysis.

    Despite the name, this does **not** produce a certification verdict —
    no PASS/WEAK/FAIL, no gates, nothing written to the research ledger.
    It's a metrics dump (IC/decay/group-return/correlation numbers) for
    quick comparison across many factors at once. For an actual pass/fail
    certificate use :func:`certify_factor_full` (or :func:`screen_factors`
    for a fast IC-only pre-screen, or :func:`certify_factor` for OOS
    walk-forward specifically).

    Args:
        factor_panels: {factor_name: DataFrame(date x symbol)}
        close_panel: daily close prices panel (date x symbol), used to compute forward returns
        top_n: top N factors for deep analysis
        min_dates: minimum dates for IC calculation (default: 10)
        skip_deep: skip expensive deep analysis

    Returns:
        dict with phases: enhanced_metrics, factor_returns, correlation, deep
    """
    from analysis_v2.evaluation.statistics.enhanced_metrics import (
        compute_enhanced_metrics,
    )
    from analysis_v2.evaluation.statistics.ic.factor_returns import (
        compute_factor_returns as _compute_factor_returns,
    )

    result: dict[str, Any] = {}

    # Phase 1: Enhanced metrics (IC, decay, group returns)
    em = (
        compute_enhanced_metrics(
            factor_panels, close_panel=close_panel, min_dates=min_dates
        )
        if close_panel is not None
        else pd.DataFrame()
    )
    result["enhanced_metrics"] = em

    # Phase 2: Long-short returns (compute returns from close prices)
    if close_panel is not None:
        _returns_panel = (
            close_panel.pct_change(fill_method=None).shift(-1).dropna(how="all")
        )
        fr = _compute_factor_returns(factor_panels, _returns_panel)
        result["factor_returns"] = fr

    # Phase 3: Factor correlation (top N)
    top_factors = list(factor_panels.keys())[:top_n]
    if len(top_factors) >= 2:
        from analysis_v2.evaluation.statistics.ic.factor_correlation import (
            compute_factor_correlation,
        )

        corr = compute_factor_correlation(
            {k: v for k, v in factor_panels.items() if k in top_factors}
        )
        result["correlation"] = corr

    return result


def conditional_ic(
    factors: list[str] | None = None,
    start: str = "2020-01-01",
    end: str = "2026-06-30",
    reference: str | None = "vpt20",
    fdr_alpha: float = 0.05,
    return_csv: str | None = None,
) -> pd.DataFrame:
    """Beta+Alpha W1.2 行业内条件 IC 全库扫描（API 层入口）。

    在 Beta 层选中行业 ∩ HS300 PIT 截面上对候选因子算条件 IC，FDR 多重检验校正，
    按 |IC IR| 降序返回榜单。复用 cli_commands.eval_cmds._cmd_conditional_ic 逻辑。

    Args:
        factors: 候选因子名列表；省略则用 FactorCache.list_available 扫全库
        start, end: YYYY-MM-DD 评估区间
        reference: 参照因子名（默认 vpt20，与 W1.2 榜单口径一致）；None 跳过
        fdr_alpha: FDR 显著性阈值（默认 0.05）
        return_csv: 若给定，将榜单 CSV 落到该路径

    Returns:
        DataFrame: 列 = factor, ic_mean, ic_ir, n_dates, t_stat, p_value,
                   corr_with_reference, p_value_fdr, fdr_significant，
        按 |ic_ir| 降序。

    Examples:
        ranking = do("conditional_ic", start="2020-01-01", end="2026-06-30")
        ranking = do("conditional_ic", factors=["pe_ratio", "pb_ratio", "vpt20"])
    """
    import argparse

    # 复用 CLI handler 的全流程；构造一个最小 Namespace 走 defaults
    from analysis_v2.cli_commands.eval_cmds import _cmd_conditional_ic

    args = argparse.Namespace(
        start=start,
        end=end,
        factor_list=",".join(factors) if factors else None,
        reference=reference or "none",
        fdr_alpha=fdr_alpha,
        output=return_csv,
    )
    rc = _cmd_conditional_ic(args)
    if rc != 0:
        raise RuntimeError(f"conditional_ic failed (exit {rc})")

    # 拉回 CSV（_cmd_conditional_ic 落盘了）
    import pathlib

    from analysis_v2.core.config import TEMP_EVALUATION_DIR
    from analysis_v2.core.run_context import get_run_context

    ctx = get_run_context()
    csv_path = (
        pathlib.Path(return_csv)
        if return_csv
        else ctx.output_dir(TEMP_EVALUATION_DIR) / "conditional_ic_ranking.csv"
    )
    return pd.read_csv(csv_path)


def eval_ic_decay(
    factor_panel: pd.DataFrame,
    close_panel: pd.DataFrame,
    max_lag: int = 5,
    min_stocks: int = 5,
) -> pd.DataFrame:
    """IC decay analysis: forward IC for each lag period.

    Args:
        factor_panel: DataFrame(date x symbol)
        close_panel: daily close prices (date x symbol), forward return = close.pct_change(-lag)
        max_lag: max forward lag days (default: 5)
        min_stocks: minimum stocks per cross-section (default: 5)

    Returns:
        DataFrame(index=1..max_lag, columns=[ic_mean, ic_std, ic_pos_pct, n_days])
    """
    from analysis_v2.evaluation.statistics.facade import FactorEval

    eval = FactorEval()
    return eval.ic_decay(
        factor_panel, close_panel, max_lag=max_lag, min_stocks=min_stocks
    )


def list_dimensions() -> list[str]:
    """List all registered dimension names."""
    from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
        DIMENSION_FACTOR_MAP,
    )

    return sorted(DIMENSION_FACTOR_MAP.keys())


def fetch_event(
    table: str,
    *,
    date: str | None = None,
    write_cache: bool = False,
    **kwargs: Any,
) -> pd.DataFrame:
    """按需实时拉取事件驱动数据（涨停跌停/龙虎榜/集合竞价/经济日历等）.

    默认仅在内存中返回 DataFrame，不落本地缓存（事件数据时效性高）。
    需要跨进程复用时设 write_cache=True。

    Usage:
        df = fetch_event("dragon_tiger", date="2026-07-08")
        df = fetch_event("limit_up_pool", date="2026-07-08", write_cache=True)

    Unsupported tables raise NotImplementedError (见 analysis_v2.data.event_live)。
    """
    return _event_fetch(table, date=date, write_cache=write_cache, **kwargs)


def list_event_tables() -> list[str]:
    """列出 fetch_event 当前支持的表（实时拉取，不依赖本地缓存）"""
    return _event_tables()


def list_presets() -> dict[str, list[str]]:
    """List all available presets and their dimensions."""
    from analysis_v2.evaluation.reporting.market_assessment.factor_loader import PRESETS

    return {k: list(v) for k, v in PRESETS.items()}


# ── Strategy risk / champion flow wrappers for do() ──────────────────


def _api_factor_ingest(name, *, start, end, champions_dir=None):
    """v2 ingestion for one champion."""
    import pandas as pd

    from analysis_v2.core import FactorCache
    from analysis_v2.factors import (
        DEFAULT_CHAMPIONS_DIR,
        ChampionRegistry,
        enrich_champion_certificate,
    )

    storage = champions_dir or DEFAULT_CHAMPIONS_DIR
    registry = ChampionRegistry(storage_path=storage)
    cache = FactorCache()
    close_panel = cache.load_market_panel(start, end).get("close")
    factor_panel = pd.DataFrame(
        0.0, index=close_panel.index, columns=close_panel.columns
    )
    result = enrich_champion_certificate(
        name,
        factor_panel=factor_panel,
        close_panel=close_panel,
        registry=registry,
    )
    return {
        "champion_name": result.champion_name,
        "graduation_status": result.graduation_status,
        "passed_gates": result.passed_gates,
        "missing_gates": result.missing_gates,
    }


def _api_factor_graduate(
    name, *, target_module=None, factors_dir=None, tests_dir=None, champions_dir=None
):
    """Graduate a certified champion."""
    from pathlib import Path

    from analysis_v2.factors import DEFAULT_CHAMPIONS_DIR, ChampionRegistry
    from analysis_v2.factors.champions.graduation import graduate_champion

    storage = champions_dir or DEFAULT_CHAMPIONS_DIR
    registry = ChampionRegistry(storage_path=storage)
    result = graduate_champion(
        name,
        target_module=target_module,
        factors_dir=Path(factors_dir) if factors_dir else None,
        tests_dir=Path(tests_dir) if tests_dir else None,
        registry=registry,
    )
    return {
        "champion_name": result.champion_name,
        "target_module": result.target_module,
        "target_path": str(result.target_path),
        "test_path": str(result.test_path),
        "graduation_status": result.graduation_status,
    }


def _api_strategy_certify(name, *, start, end, cert_dir=None):
    """Generate OOS deploy certificate for a strategy."""
    from pathlib import Path

    from analysis_v2.core import FactorCache
    from analysis_v2.strategies import (
        ALL_STRATEGIES,
        compile_weighted_composite,
        dump_strategy_oos_certificate,
        generate_strategy_oos_certificate,
    )

    meta = ALL_STRATEGIES.get(name)
    if meta is None:
        raise ValueError(f"strategy {name!r} not in ALL_STRATEGIES")
    cache = FactorCache()
    close = cache.load_market_panel(start, end).get("close")
    strategy = compile_weighted_composite(meta)
    cert = generate_strategy_oos_certificate(strategy, {}, close)
    cert_dir_p = (
        Path(cert_dir) if cert_dir else Path("data_cache/strategy_certificates")
    )
    out_path = dump_strategy_oos_certificate(name, cert, certificate_dir=cert_dir_p)
    return {"path": str(out_path), **cert.to_dict()}


def _api_strategy_decay(name, *, current_oos_sharpe, cert_dir=None, state_dir=None):
    """Run decay monitor against a strategy value."""
    from pathlib import Path

    from analysis_v2.strategies.registry import ALL_STRATEGIES
    from analysis_v2.strategies.risk.decay_monitor import DecayMonitor

    meta = ALL_STRATEGIES.get(name)
    if meta is None:
        raise ValueError(f"strategy {name!r} not in ALL_STRATEGIES")
    monitor = DecayMonitor(
        certificate_dir=Path(cert_dir)
        if cert_dir
        else Path("data_cache/strategy_certificates"),
        state_dir=Path(state_dir) if state_dir else Path("data_cache/temp/decay_state"),
    )
    verdict = monitor.evaluate_against_value(meta, current_oos_sharpe)
    return {
        "strategy_name": verdict.strategy_name,
        "should_retire": verdict.should_retire,
        "ratio": verdict.ratio,
        "streak": verdict.streak,
        "reason": verdict.reason,
    }


def ml_train(spec: Any, run_id: str = "api_local") -> dict[str, Any]:
    """Train the causal ML mainline from a TrainingSpec or JSON-compatible dict."""
    from analysis_v2.ml import MLService, TrainingSpec

    parsed = (
        spec if isinstance(spec, TrainingSpec) else TrainingSpec.model_validate(spec)
    )
    return MLService().train(parsed, run_id=run_id).model_dump(mode="json")


def ml_predict(
    name: str,
    version: str = "champion",
    start: str = "1900-01-01",
    end: str = "2100-01-01",
    as_of: str | None = None,
) -> pd.DataFrame:
    """Generate a registered ML score panel with strict schema validation."""
    from analysis_v2.ml import MLInference

    return MLInference().predict(name, version, start, end, as_of)


def ml_publish_score(
    panel: pd.DataFrame,
    name: str,
    version: str,
    base_dir: str | None = None,
) -> str:
    """Publish a versioned ML score panel for evaluation/backtesting."""
    from analysis_v2.factor_batch.publisher import publish_ml_score

    return str(publish_ml_score(panel, name, version, base_dir=base_dir))


def ml_promote(name: str, version: str) -> dict[str, str]:
    """Point a model name at a validated candidate version."""
    from analysis_v2.ml import ModelRegistry
    from analysis_v2.ml.promotion import validate_promotion

    registry = ModelRegistry()
    entry = registry.get_entry(name, version)
    validate_promotion(entry.metrics)
    registry.promote(name, version)
    return {"name": name, "version": version, "status": "champion"}


def do(what: str, **kwargs: Any) -> Any:
    """Unified execution entry — Agent 只需记住这一个函数名。

    Examples:
        do("factor_availability", start="2026-06-01")
        do("assess_market", preset="4d", start="2026-06-01")
        do("eval_ic", factors=["pe_ratio"], start="2026-06-01")
        do("list_presets")
        do("load_market_data", start="2026-06-01", end="2026-07-03")

    Raises ValueError with all available task names if task unknown.
    """
    task_map = {
        "factor_availability": factor_availability,
        "assess_market": run_assessment,
        "eval_ic": quick_eval,
        "eval_ic_decay": eval_ic_decay,
        "evaluate_factors": evaluate_factors,
        "conditional_ic": conditional_ic,
        "load_factors": load_factors,
        "load_market_data": load_market_data,
        "compute_factors": compute_factors,
        "list_dimensions": list_dimensions,
        "list_presets": list_presets,
        "custom_factor": custom_factor,
        "neutralize": neutralize,
        "walkforward": walkforward,
        "data_quality": data_quality,
        "group_returns": group_returns,
        "fetch_event": fetch_event,
        "list_event_tables": list_event_tables,
        "factor_pipeline": factor_pipeline,
        "factor_ingest": _api_factor_ingest,
        "factor_graduate": _api_factor_graduate,
        "strategy_certify": _api_strategy_certify,
        "strategy_decay": _api_strategy_decay,
        "screen_factors": screen_factors,
        "walk_forward_ic": run_walk_forward_ic,
        "fdr_select": fdr_select,
        "certify_factor": certify_factor,
        "certify_factor_full": certify_factor_full,
        "backtest_weights": backtest_weights,
        "eval_expression": eval_expression,
        "factor_manifest": factor_manifest,
        "ml_train": ml_train,
        "ml_predict": ml_predict,
        "ml_publish_score": ml_publish_score,
        "ml_promote": ml_promote,
    }
    fn = task_map.get(what)
    if fn is None:
        raise ValueError(f"Unknown task: {what!r}. Available: {list(task_map.keys())}")
    return fn(**kwargs)


def custom_factor(
    formula: str,
    name: str,
    start: str,
    end: str,
    overwrite: bool = False,
    **kwargs: Any,
) -> pd.DataFrame:
    """Compute a custom factor from an expression formula and cache the result.

    If the name already exists and *overwrite* is False, returns the cached
    factor directly without recomputing.

    Args:
        formula: Expression string (e.g. ``"(high - low) / close"``).
            Supports operators, pandas methods, and registered expression
            functions (``rank``, ``zscore``, ``RSI``, ``SMA``, etc.).
        name: Factor name used for caching (``data_cache/factors/custom/<name>/``).
        start, end: Date range in ``YYYY-MM-DD`` format.
        overwrite: If True, recompute and overwrite the cache even if it exists.
        **kwargs: Extra arguments forwarded to :class:`BatchConfig`.

    Returns:
        DataFrame(date × symbol) of the computed factor values.

    Raises:
        NotImplementedError: If the expression engine has not been wired
            (``compile_formula`` not available).
    """
    from analysis_v2.factors.base import FactorRegistry

    if not overwrite:
        cache = FactorCache()
        cached = cache.get(name, start, end)
        if not cached.empty:
            logger.info("Custom factor '%s' found in cache, skipping compute", name)
            return cached

    FactorRegistry.register_expression(
        name=name,
        expression=formula,
        description=f"Custom expression: {formula}",
        category="custom",
    )

    from analysis_v2.factor_batch.pipeline import run
    from analysis_v2.factor_batch.types import BatchConfig

    config = BatchConfig(
        factors=[name],
        start_date=start,
        end_date=end,
        force=overwrite,
        **kwargs,
    )
    result = run(config)
    logger.info(
        "Custom factor '%s': status=%s, elapsed=%.1fs",
        name,
        result.status,
        result.elapsed_seconds,
    )

    cache = FactorCache()
    return cache.get(name, start, end)


def neutralize(
    factor: str | pd.DataFrame,
    by: str = "industry",
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    """Neutralize a factor against a meta grouping column.

    For each date, the factor values are demeaned within each group defined
    by the meta table (e.g., industry), removing the group-mean effect.

    Args:
        factor: Factor name (str) or a DataFrame(date × symbol) panel.
        by: Meta table name used for grouping. ``"industry"`` and ``"sector"``
            both resolve to the ``industry`` meta table.
        start, end: Date range required when *factor* is a name.

    Returns:
        DataFrame(date × symbol) of the neutralized factor values.

    Raises:
        ValueError: If *by* is not a supported meta table.
    """
    cache = FactorCache()

    if isinstance(factor, str):
        if start is None or end is None:
            msg = "start and end required when factor is a name"
            raise ValueError(msg)
        factor_panel = cache.get(factor, start, end)
    else:
        factor_panel = factor

    group_table = "industry" if by in ("industry", "sector") else by
    meta = cache.load_meta_panel(group_table, end)

    if isinstance(meta, pd.DataFrame) and "symbol" in meta.columns:
        meta = meta.set_index("symbol")
    if isinstance(meta, dict):
        meta = next(iter(meta.values()))

    # Bug 5: 生产表列名是 industry_l1/l2/l3 而非 industry
    industry_cols = ["industry_l1", "industry_l2", "industry_l3"]
    industry_col = next((c for c in industry_cols if c in meta.columns), None)
    if industry_col is None:
        raise ValueError(
            f"Meta table '{group_table}' has no industry column; "
            f"available: {list(meta.columns)}"
        )

    symbol_to_group = meta[industry_col].to_dict()

    result = factor_panel.copy()
    for dt in result.index:
        row = result.loc[dt]
        valid = row.dropna()
        groups = pd.Series({sym: symbol_to_group.get(sym, None) for sym in valid.index})
        for grp in groups.unique():
            if pd.isna(grp):
                continue
            members = groups[groups == grp].index
            sub = valid[members]
            result.loc[dt, members] = sub - sub.mean()

    return result


def walkforward(
    factor: str,
    train_start: str,
    train_end: str,
    test_start: str,
    test_end: str,
    periods: tuple[int, ...] = (1, 5, 20),
    **kwargs: Any,
) -> dict[str, Any]:
    """Walkforward evaluation: train IC summary → test IC measurement.

    Computes the factor panel over the union of train + test dates, then
    evaluates IC on each period separately.

    Args:
        factor: Factor name.
        train_start, train_end: Training period bounds (``YYYY-MM-DD``).
        test_start, test_end: Testing period bounds (``YYYY-MM-DD``).
        periods: Forward return periods in days (default: 1, 5, 20).
        **kwargs: Extra arguments passed to :class:`FactorCache.get`.

    Returns:
        dict with keys:
            ``periods``: dict of {period: {train_ic, test_ic, ...}} per period
            ``train_ic_daily``: train-period daily IC per period
            ``test_ic_daily``: test-period daily IC per period
    """
    from analysis_v2.evaluation.statistics.facade import FactorEval

    cache = FactorCache()
    factor_panel = cache.get(factor, train_start, test_end, **kwargs)
    close_panels = cache.load_market_panel(train_start, test_end, columns=["close"])
    returns = close_panels.get("close", pd.DataFrame())

    common_dates = factor_panel.index.intersection(returns.index)
    common_symbols = factor_panel.columns.intersection(returns.columns)
    factor_panel = factor_panel.loc[common_dates, common_symbols]
    returns = returns.loc[common_dates, common_symbols]

    train_mask = (factor_panel.index >= pd.to_datetime(train_start)) & (
        factor_panel.index <= pd.to_datetime(train_end)
    )
    test_mask = (factor_panel.index >= pd.to_datetime(test_start)) & (
        factor_panel.index <= pd.to_datetime(test_end)
    )

    result: dict[str, Any] = {"periods": {}}
    for p in periods:
        fwd_ret = returns.shift(-p) / returns - 1.0
        train_ic = FactorEval.ic(factor_panel[train_mask], fwd_ret[train_mask])
        test_ic = FactorEval.ic(factor_panel[test_mask], fwd_ret[test_mask])
        result["periods"][f"period_{p}d"] = {
            "train": FactorEval.ic_summary(train_ic),
            "test": FactorEval.ic_summary(test_ic),
        }
        result.setdefault("train_ic_daily", {})[p] = train_ic
        result.setdefault("test_ic_daily", {})[p] = test_ic

    return result


def data_quality(
    start: str,
    end: str,
    factors: list[str] | None = None,
    check_missing: bool = True,
    check_nan: bool = True,
    check_outliers: bool = True,
) -> dict[str, Any]:
    """Check data quality and completeness for factors.

    For each factor, returns availability details and quality metrics
    (coverage, NaN ratio, outlier percentage, etc.).

    Args:
        start, end: Date range in ``YYYY-MM-DD`` format.
        factors: Factor names to check. If None, all available factors
            are scanned (warning: this may be slow for many factors).
        check_missing: Whether to compute missing-date coverage.
        check_nan: Whether to compute NaN ratio.
        check_outliers: Whether to compute IQR-based outlier percentage.

    Returns:
        dict of ``{factor_name: {avail_info, quality_metrics}}``.
    """
    from analysis_v2.evaluation.statistics.facade import FactorEval

    cache = FactorCache()

    if factors is None:
        factors = cache.list_available(start, end)
        if not factors:
            logger.warning("No factors available in %s → %s", start, end)
            return {}

    result: dict[str, Any] = {}
    for name in factors:
        entry: dict[str, Any] = {}

        if check_missing:
            entry["availability"] = cache.availability([name], start, end).get(name, {})

        panel = cache.get(name, start, end)
        if panel.empty:
            entry["quality"] = {"coverage": 0.0, "nan_ratio": 1.0}
        else:
            q = FactorEval.quality(panel)
            entry["quality"] = q if check_nan or check_outliers else {}

        result[name] = entry

    return result


def factor_pipeline(
    factor: str,
    start: str,
    end: str,
    formula: str | None = None,
    baseline: str | None = "P6_SecondSalaryV1",
    thresholds: dict[str, Any] | None = None,
    *,
    save_report: bool = True,
) -> dict[str, Any]:
    """因子「生成 → 评测 → 合成」流水线，一次调用跑完 CLAUDE.md 速查表步骤 1-5.

    阶段：IC 初筛 → 逐年稳定 → Walk-Forward → 单因子多空回测 →
    冗余度（vs 基准组合因子）→ 组合对比（替换最弱因子 / 直接加入）。
    核心判定在 :func:`analysis_v2.backtesting.factor_gauntlet.run_factor_gauntlet`，
    本函数只负责名称解析与数据加载。

    Args:
        factor: 因子名（缓存中已有），或配合 *formula* 使用的新因子名。
        start, end: 日期范围 ``YYYY-MM-DD``。
        formula: 表达式公式（如 ``"rank(-1 * ts_std(close, 20))"``）。
            提供时先经 :func:`custom_factor` 计算并缓存（= 生成阶段）。
        baseline: 基准策略名（``ALL_STRATEGIES`` 注册名，默认 P6）。
            None 则跳过冗余度/组合对比，只跑评测。
        thresholds: 覆盖默认阈值的 dict，键见
            :class:`~analysis_v2.backtesting.factor_gauntlet.GauntletThresholds`。
        save_report: 是否把 Markdown 报告写入 ``TEMP_EVALUATION_DIR``。

    Returns:
        dict — ``verdict``、``stages``、``markdown``、（可选）``report_path``。
    """
    from analysis_v2.backtesting.factor_gauntlet import (
        GauntletThresholds,
        run_factor_gauntlet,
    )

    cache = FactorCache()

    # 生成：有公式先算并缓存，否则直接从缓存取
    if formula:
        factor_panel = custom_factor(formula, factor, start, end)
    else:
        factor_panel = cache.get(factor, start, end)
    if factor_panel.empty:
        msg = (
            f"Factor '{factor}' has no data in {start} → {end}. "
            "检查 `analysis-v2 factor list` 或提供 formula 参数。"
        )
        raise ValueError(msg)

    returns = cache.daily_returns(start, end)

    baseline_panels: dict[str, pd.DataFrame] | None = None
    baseline_weights: dict[str, float] | None = None
    if baseline:
        from analysis_v2.strategies.registry import ALL_STRATEGIES

        meta = ALL_STRATEGIES.get(baseline)
        if meta is None:
            msg = (
                f"Unknown baseline strategy: {baseline!r}. "
                f"Available: {sorted(ALL_STRATEGIES)}"
            )
            raise ValueError(msg)
        panels = cache.get_many(meta.factors_needed, start, end)
        if not isinstance(panels, dict):  # get_many 默认 return_format="dict"
            panels = {}
        missing = [f for f in meta.factors_needed if f not in panels]
        if missing:
            logger.warning("基准组合缺少因子（已跳过）: %s", missing)
        baseline_panels = panels or None
        baseline_weights = dict(meta.weights)

    th = GauntletThresholds(**thresholds) if thresholds else None
    report = run_factor_gauntlet(
        factor_panel,
        returns,
        factor_name=factor,
        baseline_panels=baseline_panels,
        baseline_weights=baseline_weights,
        baseline_name=baseline or "",
        thresholds=th,
    )

    result = report.to_dict()
    result["markdown"] = report.to_markdown()
    if save_report:
        from analysis_v2.core.config import TEMP_EVALUATION_DIR

        out_dir = Path(TEMP_EVALUATION_DIR)
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        path = out_dir / f"factor_pipeline_{factor}_{ts}.md"
        path.write_text(result["markdown"], encoding="utf-8")
        result["report_path"] = str(path)
    return result


def group_returns(
    factor: str | pd.DataFrame,
    returns: pd.DataFrame | None = None,
    start: str | None = None,
    end: str | None = None,
    n_groups: int = 5,
) -> pd.DataFrame:
    """Group-return analysis, accepting factor name or panel directly.

    Convenience wrapper around :meth:`FactorEval.group_returns`.

    Args:
        factor: Factor name (str) or a DataFrame(date × symbol) panel.
        returns: Daily return panel (date × symbol). If None, loaded
            automatically via :meth:`FactorCache.daily_returns`.
        start, end: Date range required when *factor* is a name or
            *returns* is None.
        n_groups: Number of groups (default: 5 = quintiles).

    Returns:
        DataFrame(group × metrics) with ``mean``, ``std``, ``sharpe``,
        ``n_dates``, ``cum_return``, ``monotonicity``.
    """
    from analysis_v2.evaluation.statistics.facade import FactorEval

    cache = FactorCache()

    if isinstance(factor, str):
        if start is None or end is None:
            msg = "start and end required when factor is a name"
            raise ValueError(msg)
        factor_panel = cache.get(factor, start, end)
    else:
        factor_panel = factor

    if returns is None:
        if start is None or end is None:
            msg = "start and end required when returns is None"
            raise ValueError(msg)
        returns = cache.daily_returns(start, end)

    return FactorEval.group_returns(factor_panel, returns, n_groups=n_groups)


# ═══════════════════════════════════════════════════════════════════════
# API facade v1 — the seven tasks external consumers (e.g. the qsearch
# project) may rely on for stability. See ADR-0006 and
# docs/design/foundation_consolidation_plan_20260717.md.
#
# Contract guarantees (locked by tests/api/test_api_contract.py):
#   * Parameter *names* and which are required vs optional are frozen —
#     adding a new optional kwarg with a default is allowed; removing
#     or renaming one is a breaking change (bump __api_version__ major).
#   * Each facade task raises ValueError on invalid input instead of
#     returning a sentinel (None / empty DataFrame) — a caller across
#     the api boundary needs an explicit failure signal.
#   * Public API surface of these seven is *parameters in, dict/Series
#     out*. They do not read or write to data_cache on their own; the
#     caller passes in pre-loaded panels.
#
# Side-channel note: other public API functions (custom_factor,
# factor_pipeline, compute_factors) DO read/write the factor cache by
# design — they are convenience wrappers, not facade tasks. The seven
# facade tasks are the only stable surface for cross-project calls.
# ═══════════════════════════════════════════════════════════════════════
def screen_factors(
    factors: dict[str, pd.DataFrame],
    returns: pd.DataFrame,
    *,
    min_dates: int = 20,
    min_stocks: int = 50,
    top_k: int | None = None,
    min_abs_ic_ir: float | None = None,
) -> pd.DataFrame:
    """Fast batch IC screening — the first-stage funnel for factor search.

    Designed for throughput: evaluates hundreds of candidate factor panels
    in memory with no disk I/O. Intended consumer: an external search
    process (e.g. qsearch) narrowing thousands of candidates down to a
    shortlist before requesting the slower, authoritative checks
    (:func:`run_walk_forward_ic`, :func:`certify_factor`).

    Args:
        factors: {factor_name: date x symbol DataFrame}.
        returns: Forward-return panel (date x symbol), same shape family.
        min_dates: Minimum valid dates required for a factor to be scored.
        min_stocks: Minimum stocks required per date.
        top_k: If set, keep only the top-K rows by score (post-filter).
        min_abs_ic_ir: If set, drop rows with |ic_ir| below this threshold.

    Returns:
        DataFrame, one row per factor, columns include ``factor``,
        ``ic_mean``, ``ic_ir``, ``ic_pvalue``, ``ic_decay``,
        ``spread_return``, ``turnover``, ``score`` — sorted by score
        descending. Empty DataFrame if no factor passes the coverage
        thresholds.

    Raises:
        ValueError: If ``factors`` is empty or ``returns`` is empty.
    """
    from analysis_v2.core.fast_ic import fast_ic_eval

    if not factors:
        msg = "factors must be non-empty"
        raise ValueError(msg)
    if returns.empty:
        msg = "returns must be non-empty"
        raise ValueError(msg)

    result = fast_ic_eval(factors, returns, min_dates=min_dates, min_stocks=min_stocks)

    if min_abs_ic_ir is not None and not result.empty:
        result = result[result["ic_ir"].abs() >= min_abs_ic_ir]
    if top_k is not None:
        result = result.head(top_k)
    return result.reset_index(drop=True)


def run_walk_forward_ic(
    factor: pd.DataFrame,
    returns: pd.DataFrame,
    *,
    n_splits: int = 3,
    train_days: int = 252,
    test_days: int = 126,
    embargo_days: int = 0,
    gates: dict[str, float] | None = None,
) -> dict[str, Any]:
    """IC-level walk-forward validation — factor-selection-grade rigor.

    Delegates to the canonical
    :func:`analysis_v2.evaluation.statistics.robustness.walk_forward_ic.run_walk_forward_ic`.
    Unlike :func:`walkforward` (which loads a cached factor by name), this
    task operates directly on in-memory panels — the shape an external
    caller like qsearch already has after its own search step.

    Args:
        factor: date x symbol wide factor panel.
        returns: date x symbol forward-return panel, same shape family.
        n_splits, train_days, test_days, embargo_days: splitter sizing.
        gates: optional overrides for ``min_ic_ir`` / ``max_ic_drop`` /
            ``consistency_threshold`` (unrecognized keys are ignored).

    Returns:
        dict — see ``WalkForwardICReport.to_dict()``: ``n_splits``,
        ``avg_train_ic_ir``, ``avg_test_ic_ir``, ``overall_score``,
        ``consistency``, ``passed``, ``windows_adjusted``, ``splits``,
        ``error``.

    Raises:
        ValueError: If either panel is empty or they share no common
            dates/symbols.
    """
    from analysis_v2.evaluation.statistics.robustness.walk_forward_ic import (
        run_walk_forward_ic as _run_wf_ic,
    )

    gate_kwargs = {
        k: v
        for k, v in (gates or {}).items()
        if k in ("min_ic_ir", "max_ic_drop", "consistency_threshold")
    }
    report = _run_wf_ic(
        factor,
        returns,
        n_splits=n_splits,
        train_days=train_days,
        test_days=test_days,
        embargo_days=embargo_days,
        **gate_kwargs,  # type: ignore[arg-type]  # heterogeneous dict unpack, values filtered by key above
    )
    return report.to_dict()


def fdr_select(
    results: pd.DataFrame,
    *,
    alpha: float = 0.1,
    pvalue_col: str = "ic_pvalue",
) -> pd.DataFrame:
    """False Discovery Rate multiple-testing correction over a factor pool.

    Intended to run on the output of :func:`screen_factors` (or any
    DataFrame with a p-value column) before promoting factors to
    :func:`certify_factor`.

    Args:
        results: DataFrame containing at least ``pvalue_col``.
        alpha: FDR significance level (Benjamini-Hochberg).
        pvalue_col: Column name holding raw p-values in [0, 1].

    Returns:
        Copy of ``results`` with two columns appended: ``fdr_pvalue``
        (corrected) and ``fdr_passed`` (bool).

    Raises:
        ValueError: If ``results`` is empty or missing ``pvalue_col``.
    """
    from analysis_v2.evaluation.statistics.significance.fdr import FDRController

    if results.empty:
        msg = "results must be non-empty"
        raise ValueError(msg)
    if pvalue_col not in results.columns:
        raise ValueError(f"results missing required column {pvalue_col!r}")

    controller = FDRController(config={"alpha": alpha})
    fdr_result = controller.correct_multiple_testing(results[pvalue_col].to_numpy())

    out = results.copy()
    out["fdr_pvalue"] = fdr_result.corrected_pvalues
    out["fdr_passed"] = fdr_result.rejected
    return out


def certify_factor(
    factor: pd.DataFrame,
    close: pd.DataFrame,
    *,
    horizon: int = 1,
    gates: dict[str, float] | None = None,
) -> dict[str, Any]:
    """OOS certification — runs *only* the OOS walk-forward check.

    Delegates to :func:`analysis_v2.evaluation.reporting.oos_certificate.generate_oos_certificate`,
    which runs a purged walk-forward backtest internally. This is the slow,
    rigorous counterpart to :func:`screen_factors`: run it only on factors
    that already survived the fast screen (+ optional FDR selection).

    Despite the name, this is **not** full certification: it is exactly one
    of the ~8 gates :class:`analysis_v2.evaluation.reporting.unified.
    UnifiedEvaluator` runs (quality_gate/dsr/pbo/neutralized_ic/lookahead/
    adversarial/anti_overfit/fdr are not evaluated here). For a factor's
    real, complete pass/fail verdict — the one that actually gets written
    to the research ledger and is what a certificate means everywhere else
    in this codebase — use :func:`certify_factor_full`. This function's
    signature and return shape are ADR-0006 contract-locked (see
    ``tests/api/test_api_contract.py``); it is kept as-is, not merged with
    ``certify_factor_full``, to avoid a breaking change to that contract.

    Args:
        factor: date x symbol wide factor panel.
        close: date x symbol close-price panel (NOT returns — the
            certificate needs price levels to run its own backtest).
        horizon: Forward-return horizon in trading days used for the IC
            side of the certificate.
        gates: optional overrides for ``min_windows`` / ``min_oos_sharpe`` /
            ``max_decay`` / ``min_direction_consistency`` (unrecognized
            keys are ignored).

    Returns:
        dict — see ``OOSCertificate.to_dict()``: ``pass_gate``,
        ``n_windows``, ``oos_sharpe``, ``oos_return``, ``is_sharpe``,
        ``sharpe_decay_rate``, ``oos_rank_ic``, ``ic_decay_rate``,
        ``direction_consistency``, ``failure_reasons``, ``window_results``.
    """
    from analysis_v2.evaluation.reporting.oos_certificate import (
        OOSGateConfig,
        OOSValidationConfig,
        generate_oos_certificate,
    )

    gate_kwargs = {
        k: v
        for k, v in (gates or {}).items()
        if k
        in (
            "min_windows",
            "min_oos_sharpe",
            "max_decay",
            "min_direction_consistency",
        )
    }
    config = OOSValidationConfig(
        horizon=horizon,
        gate_config=OOSGateConfig(**gate_kwargs),  # type: ignore[arg-type]  # heterogeneous dict unpack, values filtered by key above
    )
    cert = generate_oos_certificate(factor, close, config=config)
    return cert.to_dict()


def certify_factor_full(
    factor: pd.DataFrame,
    close: pd.DataFrame,
    *,
    name: str = "factor",
    universe: str = "csi500",
    horizon: int = 1,
    record: bool = False,
) -> dict[str, Any]:
    """Full certification — runs every enabled gate via UnifiedEvaluator,
    the actual single source of truth for a factor's pass/fail verdict.

    Unlike :func:`certify_factor` (OOS walk-forward only), this runs the
    complete gate suite (quality_gate/dsr/pbo/neutralized_ic/lookahead/
    oos/adversarial/anti_overfit/fdr — whichever are enabled by protocol
    default) and returns the same certificate shape every other entry
    point in this codebase produces
    (:meth:`analysis_v2.evaluation.unified_types.FactorCertificate.to_dict`).
    Use this when you need the real verdict; use ``certify_factor`` only
    when you specifically want the OOS check in isolation and nothing
    else.

    Not part of the ADR-0006 contract-locked API-facade-v1 set (see module
    docstring) — new, so not yet signature-frozen.

    Args:
        factor: date x symbol wide factor panel.
        close: date x symbol close-price panel.
        name: factor name recorded on the certificate / ledger.
        universe: stock pool identifier (see protocol/v1.yaml pool config).
        horizon: forward-return horizon in trading days.
        record: if True, writes this evaluation to the research ledger
            (counts toward DSR's N — see UnifiedEvaluator.evaluate's
            docstring). Defaults to False: exploratory API calls should
            not silently pollute the audit trail; pass True for a formal
            submission.

    Returns:
        dict — ``FactorCertificate.to_dict()``: ``factor_name``,
        ``status`` (PASS/WEAK/FAIL), ``grade``, ``score``, ``gates``
        (per-gate passed/score/warnings), ``recommendations``,
        ``warnings``, ``failure_reasons``.
    """
    from analysis_v2.evaluation.reporting.unified import UnifiedEvaluator
    from analysis_v2.evaluation.unified_types import FactorSpec, UnifiedConfig

    spec = FactorSpec(name=name, panel=factor, universe=universe, horizon=horizon)
    evaluator = UnifiedEvaluator(config=UnifiedConfig.from_protocol())
    cert = evaluator.evaluate(spec, close_data=close, record=record)
    return cert.to_dict()


def backtest_weights(
    weights: pd.DataFrame,
    returns: pd.DataFrame,
    *,
    costs: dict[str, float] | None = None,
    execution_lag: int = 1,
) -> dict[str, Any]:
    """The single source of truth for backtest returns — delegates to the
    shared execution core.

    Wraps :func:`analysis_v2.backtesting.strategy_runner.execute_weights`
    (ADR-0005's single low-level execution primitive underlying every
    backtest engine in this repo). Any backtest number an external caller
    needs must come from here, not a re-implementation.

    Args:
        weights: date x symbol decision-day target weights.
        returns: date x symbol simple returns realized on the same date as
            each row (e.g. ``close.pct_change()``) — not forward returns.
        costs: optional overrides for ``commission`` / ``slippage`` /
            ``stamp_tax`` / ``stamp_tax_direction`` / ``risk_free_rate``
            (unrecognized keys are ignored). ``None`` uses
            ``DEFAULT_COSTS``.
        execution_lag: bars to delay a decision before it can trade
            (``1`` reproduces historical ``enforce_t_plus_1=True``).

    Returns:
        dict with ``gross_returns``, ``net_returns``, ``cost``,
        ``turnover`` (each a ``{iso_date: value}`` dict), ``executed_weights``
        (``{iso_date: {symbol: value}}``), and a ``metrics`` summary dict
        with ``ann_return``, ``sharpe``, ``max_dd``, ``turnover_ann``.
    """
    from analysis_v2.backtesting.cost_model import DEFAULT_COSTS, TradingCosts
    from analysis_v2.backtesting.strategy_runner import execute_weights

    cost_fields = (
        "commission",
        "slippage",
        "stamp_tax",
        "stamp_tax_direction",
        "risk_free_rate",
    )
    cost_kwargs = {k: v for k, v in (costs or {}).items() if k in cost_fields}
    trading_costs = (
        TradingCosts(**cost_kwargs)  # type: ignore[arg-type]  # heterogeneous dict unpack, values filtered by key above
        if cost_kwargs
        else DEFAULT_COSTS
    )

    result = execute_weights(
        weights,
        returns,
        costs=trading_costs,
        execution_lag=execution_lag,
    )

    net = result.net_returns.dropna()
    ann_return = float(net.mean() * 252) if len(net) else 0.0
    ann_vol = float(net.std() * (252**0.5)) if len(net) > 1 else 0.0
    sharpe = ann_return / ann_vol if ann_vol > 1e-12 else 0.0
    cum = (1.0 + net).cumprod()
    max_dd = float((cum / cum.cummax() - 1.0).min()) if len(cum) else 0.0
    turnover_ann = float(result.turnover.mean() * 252) if len(result.turnover) else 0.0

    def _series_to_dict(s: pd.Series) -> dict[str, float]:
        return {d.isoformat(): float(v) for d, v in s.items()}

    return {
        "gross_returns": _series_to_dict(result.gross_returns),
        "net_returns": _series_to_dict(result.net_returns),
        "cost": _series_to_dict(result.cost),
        "turnover": _series_to_dict(result.turnover),
        "executed_weights": {
            d.isoformat(): row.dropna().to_dict()
            for d, row in result.executed_weights.iterrows()
        },
        "metrics": {
            "ann_return": ann_return,
            "sharpe": sharpe,
            "max_dd": max_dd,
            "turnover_ann": turnover_ann,
        },
    }


def eval_expression(
    expression: str,
    panel: pd.DataFrame,
    *,
    raw_columns: dict[str, pd.DataFrame] | None = None,
) -> pd.Series:
    """Evaluate a factor expression against a MultiIndex (date, symbol) panel.

    Delegates to the single canonical expression engine
    (:func:`analysis_v2.factors.expression.evaluator.evaluate_panel_expression`).
    Unlike the internal engine (which returns all-NaN on an unsafe
    expression), this facade raises — a caller across the api boundary
    should get an explicit failure, not a silently empty result.

    Args:
        expression: Factor expression string (whitelisted grammar only —
            see ``factors/expression/evaluator.py::is_safe``).
        panel: MultiIndex (date, symbol) DataFrame with the columns the
            expression references.
        raw_columns: Optional extra {name: DataFrame} columns available to
            the expression beyond what's already in ``panel``.

    Returns:
        Series indexed like ``panel`` with the evaluated factor values.

    Raises:
        ValueError: If ``expression`` fails the safety whitelist check.
    """
    from analysis_v2.factors.expression.evaluator import (
        evaluate_panel_expression,
        is_safe,
    )

    if not is_safe(expression):
        raise ValueError(f"unsafe or invalid expression: {expression!r}")
    return evaluate_panel_expression(expression, panel, raw_columns=raw_columns)


def factor_manifest(start: str, end: str) -> dict[str, Any]:
    """因子清单 — per-factor coverage over a date range, no data loaded.

    Delegates to :meth:`FactorCache.list_available_with_dates` (a schema-only
    scan — reads parquet column names, not values). This is the in-memory
    counterpart to ``analysis-v2 data manifest``, which calls the same
    underlying scan and additionally writes the result to
    ``data_cache/factors/manifest.json``.

    Args:
        start, end: Date range in ``YYYY-MM-DD`` format.

    Returns:
        dict with ``schema_version``, ``generated_at`` (UTC ISO8601),
        ``factors`` ({name: {first_date, last_date, n_dates}}), and
        ``n_factors``.
    """
    from datetime import datetime, timezone

    cache = FactorCache()
    factors = cache.list_available_with_dates(start, end)
    return {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "factors": factors,
        "n_factors": len(factors),
    }


# ══ W6-MVP: Industry signal output ══
# ══ W6-MVP: Human stock pick import ══
from analysis_v2.api.human_picks import (
    HumanPick,
    HybridPortfolio,
    PickValidation,
    build_hybrid_portfolio,
    load_human_picks,
    validate_picks,
)
from analysis_v2.api.industry_signal import (
    IndustrySignal,
    export_signals_csv,
    generate_industry_signals,
)

__all__ = [
    # ── 统一入口 ──
    "do",
    # ── 数据加载 ──
    "load_factors",
    "load_market_data",
    "factor_availability",
    "fetch_event",
    "list_event_tables",
    # ── 因子计算 ──
    "compute_factors",
    "custom_factor",
    "neutralize",
    # ── 因子评估 ──
    "quick_eval",
    "evaluate_factors",
    "eval_ic_decay",
    "conditional_ic",
    "group_returns",
    "walkforward",
    "data_quality",
    "factor_pipeline",
    # ── 因果 ML 主线 ──
    "ml_train",
    "ml_predict",
    "ml_publish_score",
    "ml_promote",
    # ── 市场评估 ──
    "run_assessment",
    "list_dimensions",
    "list_presets",
    # ── API facade v1（ADR-0006 稳定契约，签名由 test_api_contract.py 锁） ──
    "screen_factors",
    "run_walk_forward_ic",
    "fdr_select",
    "certify_factor",
    "backtest_weights",
    "eval_expression",
    "factor_manifest",
    # ── 全量认证（不在上面的契约锁定集合内，签名未冻结）──
    "certify_factor_full",
    # ── W6-MVP: 行业信号 ──
    "IndustrySignal",
    "export_signals_csv",
    "generate_industry_signals",
    # ── W6-MVP: 人工选股 ──
    "HumanPick",
    "HybridPortfolio",
    "PickValidation",
    "build_hybrid_portfolio",
    "load_human_picks",
    "validate_picks",
]
