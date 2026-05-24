#!/usr/bin/env python
"""
计算 guosheng 类别因子并输出到临时目录
简化版本，直接计算并存储
"""

import gc
import logging
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from analysis_v2.core.cache.store import FactorStore
from analysis_v2.core.config import CACHE_DIR
from analysis_v2.core.symbols import get_commercial_symbols
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.data.session_cache import SessionDataSource
from analysis_v2.factor_batch import init_data_source
from analysis_v2.factors.base import FactorRegistry

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def compute_guosheng_factors(
    start_date: str,
    end_date: str,
    output_dir: Path,
    batch_size: int = 100,
):
    """计算 guosheng 因子到指定目录"""
    # 获取 guosheng 因子
    all_cats = FactorRegistry.list_categories()
    guosheng_cats = [c for c in all_cats if "guosheng" in c]
    guosheng_factors = []
    for cat in guosheng_cats:
        guosheng_factors.extend(FactorRegistry.list_factors(category=cat))
    guosheng_factors = list(set(guosheng_factors))
    # 过滤掉计算特别慢的因子
    SKIP_SLOW = {"mom_1y", "return_max_1m"}
    guosheng_factors = [f for f in guosheng_factors if f not in SKIP_SLOW]
    logger.info(f"因子数量: {len(guosheng_factors)}")

    # 初始化数据源
    symbols = get_commercial_symbols()
    logger.info(f"股票数量: {len(symbols)}")

    base_ds = init_data_source(str(CACHE_DIR / "market_data"))
    store = FactorStore(output_dir)

    # 按批次处理股票
    sym_batches = [
        symbols[i : i + batch_size] for i in range(0, len(symbols), batch_size)
    ]
    logger.info(f"分成 {len(sym_batches)} 批处理，每批 {batch_size} 支股票")

    total_start = time.time()
    processed_batches = 0

    for bi, syms in enumerate(sym_batches):
        batch_start = time.time()
        logger.info(f"处理批次 {bi + 1}/{len(sym_batches)}: {len(syms)} 支股票")

        # 为每批股票创建独立的 session
        session = SessionDataSource(base_ds, syms, end_date=end_date)
        DataSourceContext.set_data_source(session)

        # 计算每个因子并收集结果
        batch_results = {}
        for fi, factor_name in enumerate(sorted(guosheng_factors)):
            t0 = time.time()
            try:
                factor = FactorRegistry.get(factor_name)
                df = factor.compute_batch(syms, end_date=end_date)
                if df is not None and not df.empty:
                    latest = df.iloc[-1] if hasattr(df, "iloc") else None
                    if latest is not None:
                        batch_results[factor_name] = latest
                    elapsed = time.time() - t0
                    if (fi + 1) % 10 == 0:
                        logger.info(
                            f"  [{fi + 1}/{len(guosheng_factors)}] {factor_name}: {df.shape} ({elapsed:.1f}s)"
                        )
            except Exception as e:
                logger.warning(f"  {factor_name} failed: {e}")

        # 存储本批次结果
        if batch_results:
            df_out = pd.DataFrame(batch_results).T
            df_out.index.name = "factor"
            df_out = df_out.reset_index()
            df_long = df_out.melt(
                id_vars="factor", var_name="symbol", value_name="value"
            ).dropna()
            df_long["date"] = end_date
            df_pivot = df_long.pivot_table(
                index=["date", "symbol"], columns="factor", values="value"
            ).reset_index()
            merged, _ = store.merge_and_write(end_date, df_pivot, force=True)
            logger.info(f"  批次 {bi + 1} 存储完成: {merged.shape}")

        batch_time = time.time() - batch_start
        logger.info(f"批次 {bi + 1} 完成，耗时 {batch_time:.1f}s")
        processed_batches += 1

        # 清理内存
        DataSourceContext.set_data_source(base_ds)
        gc.collect()

    total_time = time.time() - total_start
    logger.info(
        f"全部完成: {processed_batches} 批，耗时 {total_time:.1f}s ({total_time / 60:.1f}分钟)"
    )

    # 输出文件统计
    output_files = list(output_dir.rglob("factors.parquet"))
    logger.info(f"输出文件数: {len(output_files)}")
    if output_files:
        for f in output_files[:5]:
            logger.info(f"  - {f}")

    return {"batches": processed_batches, "total_time": total_time}


def main():
    today = datetime.now()
    start_date = (today - timedelta(days=30)).strftime("%Y-%m-%d")
    end_date = today.strftime("%Y-%m-%d")

    output_dir = CACHE_DIR / "temp" / "guosheng_factors"
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"计算日期范围: {start_date} 至 {end_date}")
    logger.info(f"输出目录: {output_dir}")

    result = compute_guosheng_factors(
        start_date=start_date,
        end_date=end_date,
        output_dir=output_dir,
        batch_size=100,
    )
    logger.info(f"计算完成: {result}")


if __name__ == "__main__":
    main()
