"""因子批量计算主流水线

提供 run() 作为统一入口。分 5 个阶段执行：

- Phase 0: 初始化 & 因子分类
- Phase 1: 路径 A 向量化因子
- Phase 2: 路径 B 逐文件组逐日期并发
- Phase 3: raw_ 展开 + 表达式因子
- Phase 4: 最终合并 & 归一化写入
"""

from __future__ import annotations

import gc
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import numpy as np
import pandas as pd

from . import config as _cfg
from .batch_engine import compute_batch_factors
from .config import classify_factors
from .data_normalize import normalize_ohlcv, normalize_output, resolve_trading_dates
from .types import BatchConfig, BatchResult

logger = logging.getLogger(__name__)


def run(config: BatchConfig) -> BatchResult:
    """统一入口。自动识别单日/批量模式。

    Parameters
    ----------
    config : BatchConfig
        计算配置。

    Returns
    -------
    BatchResult
        计算结果摘要。
    """
    start_time = time.time()
    result = BatchResult()

    try:
        _run_impl(config, result)
    except Exception as e:
        logger.exception("Fatal error in pipeline")
        result.status = "error"
        result.errors.append(str(e))

    result.elapsed_seconds = time.time() - start_time
    return result


def _run_impl(config: BatchConfig, result: BatchResult) -> None:
    """流水线内部实现。"""
    # ── Phase 0: 初始化 ──
    t0 = time.time()
    _validate_config(config)

    data_dir = str(config.data_dir or _cfg.DEFAULT_DATA_DIR)
    output_dir = str(config.output_dir or _cfg.DEFAULT_OUTPUT_DIR)

    # 交易日
    dates = resolve_trading_dates(data_dir, config.start_date, config.end_date)
    if not dates:
        logger.warning("No trading dates found in range %s ~ %s", config.start_date, config.end_date)
        result.status = "error"
        result.dates_total = 0
        return
    result.dates_total = len(dates)

    # 因子分类
    all_factors = _resolve_factors(config)
    result.factors_total = len(all_factors)
    batch_factors, file_groups = classify_factors(all_factors)
    result.factors_batch = len(batch_factors)
    result.factors_individual = sum(len(v) for v in file_groups.values())

    # 未知 category 校验
    _check_unknown_categories(file_groups)

    logger.info(
        "Phase 0 done: %d dates, %d batch factors, %d individual factors (%.1fs)",
        len(dates), len(batch_factors), result.factors_individual, time.time() - t0,
    )
    result.phase_timings["phase0_init"] = time.time() - t0

    # ── Phase 1: 路径 A — 向量化因子 ──
    t1 = time.time()
    if batch_factors:
        _phase1_batch(config, batch_factors, dates, result, data_dir)
    result.phase_timings["phase1_batch"] = time.time() - t1
    gc.collect()

    # ── Phase 2: 路径 B — 逐文件组逐日期 ──
    t2 = time.time()
    if file_groups:
        _phase2_individual(config, file_groups, dates, result, output_dir)
    result.phase_timings["phase2_individual"] = time.time() - t2
    gc.collect()

    # ── Phase 3: raw_ 展开 + 表达式因子 ──
    t3 = time.time()
    _phase3_raw_and_expr(config, dates, result, output_dir)
    result.phase_timings["phase3_raw_expr"] = time.time() - t3
    gc.collect()

    # ── Phase 4: 最终归一化 & 写入 ──
    t4 = time.time()
    _phase4_normalize_write(config, dates, result, output_dir)
    result.phase_timings["phase4_normalize"] = time.time() - t4

    result.status = "ok" if not result.errors else "partial"
    logger.info(
        "Pipeline done: status=%s, %d/%d dates, %d errors in %.1fs",
        result.status, result.dates_processed, result.dates_total,
        len(result.errors), result.elapsed_seconds,
    )


def _validate_config(config: BatchConfig) -> None:
    """验证配置参数。"""
    if not config.symbols:
        raise ValueError("symbols must not be empty")
    if not config.start_date or not config.end_date:
        raise ValueError("start_date and end_date are required")
    if config.start_date > config.end_date:
        raise ValueError(
            f"start_date {config.start_date} > end_date {config.end_date}"
        )


def _resolve_factors(config: BatchConfig) -> list[str]:
    """解析最终因子列表。

    如果 config.factors 未指定，则从 FactorRegistry 获取全量因子。
    如果 config.categories 指定，只保留匹配的因子。
    """
    if config.factors:
        factors = list(config.factors)
    else:
        from ..factors import FactorRegistry

        factors = FactorRegistry.list_factors()
        exclude = set(config.exclude_categories or ())
        factors = [
            f for f in factors
            if _get_category(f) not in exclude
        ]

    if config.categories:
        cat_set = set(config.categories)
        factors = [f for f in factors if _get_category(f) in cat_set]

    return factors


def _get_category(name: str) -> str | None:
    """获取因子的 category。"""
    try:
        from ..factors import FactorRegistry
        return FactorRegistry.get(name).category
    except Exception:
        return None


def _check_unknown_categories(file_groups: dict[str, list[str]]) -> None:
    """检查是否有大量因子落入 'other' 文件组。"""
    other = file_groups.get("other", [])
    if len(other) > 5:
        logger.warning(
            "%d factors in 'other' file group — update CATEGORY_TO_FILE_GROUP",
            len(other),
        )


# ═══════════════════════════════════════════════════════════════
# Phase 1: 路径 A — 向量化因子
# ═══════════════════════════════════════════════════════════════


def _phase1_batch(
    config: BatchConfig,
    batch_factors: list[str],
    dates: list[str],
    result: BatchResult,
    data_dir: str,
) -> None:
    """路径 A：一次性加载 OHLCV，向量化计算所有 batch 因子。

    加载 OHLCV 数据时，用 config.lookback_days 扩展起始日期来满足滚动窗口。

    Parameters
    ----------
    config : BatchConfig
        计算配置。
    batch_factors : list[str]
        路径 A 的因子列表。
    dates : list[str]
        需要计算的日期列表。
    result : BatchResult
        用于收集执行结果。
    data_dir : str
        OHLCV 数据目录。
    """
    # 用回溯扩展起始日期
    import datetime

    lookback = config.lookback_days
    min_date = (datetime.datetime.strptime(dates[0], "%Y-%m-%d")
                - datetime.timedelta(days=int(lookback * 1.5)))
    load_start = min_date.strftime("%Y-%m-%d")
    load_end = dates[-1]

    # 加载 OHLCV
    daily = _load_ohlcv(data_dir, config.symbols, load_start, load_end, config.adjust)
    if daily.empty:
        logger.warning("No OHLCV data loaded for range %s ~ %s", load_start, load_end)
        result.errors.append("No OHLCV data loaded for Phase 1")
        return

    daily = normalize_ohlcv(daily)

    # 计算 batch 因子
    batch_df, batch_errors = compute_batch_factors(daily, batch_factors)
    for group_name, err_msg in batch_errors:
        result.errors.append(f"[Phase 1] Group '{group_name}': {err_msg}")

    if batch_df.empty:
        logger.warning("Batch computation returned empty result")
        return

    # 逐日期切片写入
    batch_df["date_str"] = batch_df["date"].astype(str)
    for date in dates:
        day_df = batch_df[batch_df["date_str"] == date].copy()
        if day_df.empty:
            continue

        day_df = day_df.drop(columns=["date_str"], errors="ignore")
        day_df = normalize_output(day_df)

        _write_factors(day_df, date, "factors", config.force, result)

    result.dates_processed += len(dates)
    logger.info("Phase 1 done: %d dates x %d batch factors", len(dates), len(batch_factors))


def _load_ohlcv(
    data_dir: str,
    symbols: list[str],
    start: str,
    end: str,
    adjust: str,
) -> pd.DataFrame:
    """从 parquet / DuckDB 加载 OHLCV 数据。"""
    import glob

    parquet_files = glob.glob(os.path.join(data_dir, "*.parquet"))
    if not parquet_files:
        logger.warning("No parquet files found in %s", data_dir)
        return pd.DataFrame()

    import duckdb
    con = duckdb.connect(":memory:")
    try:
        symbol_list = ", ".join(repr(s) for s in symbols)
        query = f"""
            SELECT date, symbol, open, high, low, close, volume, amount, adjust
            FROM read_parquet({data_dir + '/*.parquet'!r}, union_by_name=true)
            WHERE symbol IN ({symbol_list})
              AND date BETWEEN '{start}' AND '{end}'
            ORDER BY symbol, date
        """
        if adjust and adjust != "none":
            query += f" AND adjust = '{adjust}'"
        df = con.execute(query).fetchdf()
        return df
    finally:
        con.close()


# ═══════════════════════════════════════════════════════════════
# Phase 2: 路径 B — 逐文件组逐日期并发
# ═══════════════════════════════════════════════════════════════


def _phase2_individual(
    config: BatchConfig,
    file_groups: dict[str, list[str]],
    dates: list[str],
    result: BatchResult,
    output_dir: str,
) -> None:
    """路径 B：按文件组顺序，组内日期并发。

    每个文件组内部用 ThreadPoolExecutor 并发处理日期。
    文件组之间顺序执行（组间无依赖，但避免同时加载过多数据源）。
    """
    from ..factors import FactorRegistry

    for fg_name, fg_factors in file_groups.items():
        logger.info("Phase 2: computing file group '%s' (%d factors)", fg_name, len(fg_factors))
        fg_start = time.time()
        fg_ok = 0
        fg_fail = 0

        with ThreadPoolExecutor(max_workers=config.workers) as ex:
            def compute_one_date(date: str):
                try:
                    ds = _create_session_ds(config.symbols, date)
                    res = FactorRegistry.compute_factors_batch(
                        fg_factors, config.symbols, date,
                    )
                    merged = _merge_results(res, date, config.symbols)
                    _write_factors(merged, date, fg_name, config.force, result)
                    return date, "ok", None
                except Exception as e:
                    return date, "fail", str(e)

            futures = {ex.submit(compute_one_date, d): d for d in dates}
            for future in as_completed(futures):
                date, status, err = future.result()
                if status == "ok":
                    fg_ok += 1
                    result.dates_processed += 1
                else:
                    fg_fail += 1
                    result.errors.append(f"[Phase 2] {fg_name} {date}: {err}")
                    result.dates_failed += 1

        elapsed = time.time() - fg_start
        result.category_results.append({
            "category": fg_name,
            "dates": len(dates),
            "ok": fg_ok,
            "fail": fg_fail,
            "elapsed": round(elapsed, 1),
        })
        logger.info(
            "File group '%s' done: %d/%d ok, %d fail (%.1fs)",
            fg_name, fg_ok, len(dates), fg_fail, elapsed,
        )


def _create_session_ds(symbols: list[str], date: str):
    """创建按日期加载的 SessionDataSource。"""
    from ..data import get_data_source
    from ..data.session_cache import SessionDataSource
    base_ds = get_data_source()
    return SessionDataSource(base_ds, symbols, end_date=date)


def _merge_results(
    results: dict[str, pd.DataFrame],
    date: str,
    symbols: list[str],
) -> pd.DataFrame:
    """将 FactorRegistry.compute_factors_batch 结果合并为长格式 DataFrame。

    输入: {factor_name: DataFrame(index=Date, columns=Symbols)}
    输出: DataFrame(date, symbol, factor1, factor2, ...)
    """
    rows = []
    for factor_name, panel in results.items():
        if panel is None or panel.empty:
            continue
        # panel: index=Date (or single row), columns=Symbols
        panel = panel.ffill().iloc[-1:]  # 取最后一个有效值
        for symbol in symbols:
            val = panel[symbol].values[0] if symbol in panel.columns else np.nan
            rows.append({"date": date, "symbol": symbol, factor_name: val})

    if not rows:
        return pd.DataFrame({"date": [date], "symbol": [symbols[0]]}) if symbols else pd.DataFrame()

    result_df = pd.DataFrame(rows)
    return result_df


# ═══════════════════════════════════════════════════════════════
# Phase 3: raw_ 展开 + 表达式因子
# ═══════════════════════════════════════════════════════════════


def _phase3_raw_and_expr(
    config: BatchConfig,
    dates: list[str],
    result: BatchResult,
    output_dir: str,
) -> None:
    """Phase 3: 解析因子依赖 → 展开 raw_ 列 → 求值表达式因子。

    如今还没有 FactorRegistry 的运行时依赖图，做简化实现：
    对于每个日期，调用 raw_formatter 展开 raw_ 列，再在已有因子 df 上求值表达式因子。
    """
    try:
        from ..factor_compute.raw_formatter import format_raw_data
    except ImportError:
        logger.debug("raw_formatter not available, skipping Phase 3")
        return

    # 收集所有日期需计算的表达式因子
    expr_factors = _get_expr_factors(config)

    for date in dates:
        try:
            raw_df = format_raw_data(date, config.symbols)
            result.factors_raw += len(raw_df.columns) - 2  # minus date/symbol
        except Exception as e:
            logger.warning("raw_ expand failed for %s: %s", date, e)
            result.errors.append(f"[Phase 3] raw_ expand {date}: {e}")
            continue

        if expr_factors:
            try:
                _evaluate_expressions(date, config.symbols, expr_factors, output_dir)
                result.factors_expr += len(expr_factors)
            except Exception as e:
                logger.warning("Expression eval failed for %s: %s", date, e)
                result.errors.append(f"[Phase 3] expr {date}: {e}")


def _get_expr_factors(config: BatchConfig) -> list[Any]:
    """获取表达式因子列表。"""
    from ..factors import FactorRegistry
    from ..factors.base import ExpressionFactor

    factors = config.factors or FactorRegistry.list_factors()
    exprs = []
    for name in factors:
        try:
            f = FactorRegistry.get(name)
            if isinstance(f, ExpressionFactor):
                exprs.append(f)
        except Exception:
            continue
    return exprs


def _evaluate_expressions(
    date: str,
    symbols: list[str],
    expr_factors: list[Any],
    output_dir: str,
) -> None:
    """在已有因子 df 上求值表达式因子。"""
    from ..factors import FactorRegistry

    for expr_factor in expr_factors:
        try:
            result_df = FactorRegistry.compute_batch(
                expr_factor.name, symbols, end_date=date,
            )
            if result_df is not None and not result_df.empty:
                # 写入表达式因子到对应的文件组
                cat = getattr(expr_factor, "category", None)
                fg = _cfg.CATEGORY_TO_FILE_GROUP.get(cat, "factors") if cat else "factors"
                long_df = result_df.reset_index().melt(
                    id_vars=["index"], var_name="symbol", value_name=expr_factor.name,
                )
                long_df.columns = ["date", "symbol", expr_factor.name]
                _write_factors(long_df, date, fg, force=False, result=None)
        except Exception as e:
            logger.debug("Expression factor %s failed for %s: %s", expr_factor.name, date, e)


# ═══════════════════════════════════════════════════════════════
# Phase 4: 最终归一化 & 写入
# ═══════════════════════════════════════════════════════════════


def _phase4_normalize_write(
    config: BatchConfig,
    dates: list[str],
    result: BatchResult,
    output_dir: str,
) -> None:
    """Phase 4: 确保所有输出文件格式统一。"""
    import glob

    for date in dates:
        date_dir = os.path.join(output_dir, date[:4], date)
        if not os.path.isdir(date_dir):
            continue

        for parquet_file in glob.glob(os.path.join(date_dir, "*.parquet")):
            try:
                df = pd.read_parquet(parquet_file)
                if "date" not in df.columns or "symbol" not in df.columns:
                    continue
                normalized = normalize_output(df)
                normalized.to_parquet(parquet_file, index=False)
            except Exception as e:
                logger.warning("Normalize failed for %s: %s", parquet_file, e)

    logger.info("Phase 4 done: normalized %d date directories", len(dates))


# ═══════════════════════════════════════════════════════════════
# 写入工具
# ═══════════════════════════════════════════════════════════════


def _write_factors(
    df: pd.DataFrame,
    date: str,
    category: str,
    force: bool,
    result: BatchResult | None,
) -> None:
    """将因子 DataFrame 写入 parquet 文件。

    Parameters
    ----------
    df : pd.DataFrame
        归一化后的因子数据。
    date : str
        日期 "YYYY-MM-DD"。
    category : str
        文件组名 (如 "factors", "financial", "alpha")。
    force : bool
        是否覆盖已有文件。
    result : BatchResult | None
        用于累加写入统计。
    """

    from ..core.config import FACTOR_CACHE_DIR

    output_base = str(FACTOR_CACHE_DIR)
    year = date[:4]
    date_dir = os.path.join(output_base, year, date)
    os.makedirs(date_dir, exist_ok=True)

    file_name = f"{category}.parquet"
    file_path = os.path.join(date_dir, file_name)

    if os.path.exists(file_path) and not force:
        if result:
            result.dates_skipped += 1
        return

    try:
        normalized = normalize_output(df)
        normalized.to_parquet(file_path, index=False)
        if result:
            result.rows_written += len(normalized)
    except Exception as e:
        logger.warning("Write failed for %s: %s", file_path, e)
        if result:
            result.errors.append(f"Write {file_path}: {e}")


# ── 默认路径配置（在 config.py 中覆盖）──
_cfg.DEFAULT_DATA_DIR = _cfg.DEFAULT_DATA_DIR if hasattr(_cfg, "DEFAULT_DATA_DIR") else None
_cfg.DEFAULT_OUTPUT_DIR = _cfg.DEFAULT_OUTPUT_DIR if hasattr(_cfg, "DEFAULT_OUTPUT_DIR") else None

# 设置默认值
from ..core.config import FACTOR_CACHE_DIR, MARKET_DATA_DIR

_cfg.DEFAULT_DATA_DIR = str(MARKET_DATA_DIR)
_cfg.DEFAULT_OUTPUT_DIR = str(FACTOR_CACHE_DIR)
