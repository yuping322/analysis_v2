#!/usr/bin/env python
"""
计算 guosheng 因子 - 快速版本
跳过慢因子
"""

import logging
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from analysis_v2.core.config import CACHE_DIR
from analysis_v2.core.symbols import get_commercial_symbols
from analysis_v2.core.cache.store import FactorStore
from analysis_v2.data.session_cache import SessionDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.factor_compute.data import init_data_source
from analysis_v2.factors.base import FactorRegistry

import analysis_v2.factors.guosheng

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    force=True,
)
logger = logging.getLogger(__name__)


def main():
    today = datetime.now()
    end_date = today.strftime("%Y-%m-%d")

    output_dir = CACHE_DIR / "temp" / "guosheng_factors"
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"计算日期: {end_date}")
    logger.info(f"输出目录: {output_dir}")

    symbols = get_commercial_symbols()
    logger.info(f"股票数量: {len(symbols)}")

    base_ds = init_data_source(str(CACHE_DIR / "market_data"))
    session = SessionDataSource(base_ds, symbols, end_date=end_date)
    DataSourceContext.set_data_source(session)

    # 获取 guosheng 因子
    all_cats = FactorRegistry.list_categories()
    guosheng_cats = [c for c in all_cats if "guosheng" in c]
    guosheng_factors = []
    for cat in guosheng_cats:
        guosheng_factors.extend(FactorRegistry.list_factors(category=cat))
    guosheng_factors = list(set(guosheng_factors))

    # 跳过慢因子（需要大量历史数据，计算时间>10s）
    SKIP = {
        "mom_1y", "return_max_1m",  # 超时
        "amt_1m_3m", "clo_5d_60d", "close_max_div_min_1m",  # 慢表达式因子
        "ln_volume_mean_1m", "turnover_mean_1m",  # 慢表达式因子
    }
    guosheng_factors = [f for f in guosheng_factors if f not in SKIP]
    logger.info(f"因子数量: {len(guosheng_factors)} (跳过 {len(SKIP)} 个慢因子)")

    store = FactorStore(output_dir)
    total_start = time.time()
    all_results = {}

    for fi, name in enumerate(sorted(guosheng_factors)):
        t0 = time.time()
        try:
            factor = FactorRegistry.get(name)
            df = factor.compute_batch(symbols, end_date=end_date)
            elapsed = time.time() - t0

            if df is not None and not df.empty:
                latest = df.iloc[-1] if hasattr(df, 'iloc') else None
                if latest is not None:
                    all_results[name] = latest
                    n_valid = latest.notna().sum()
                    logger.info(f"[{fi+1}/{len(guosheng_factors)}] {name}: OK ({elapsed:.1f}s, {n_valid}/{len(symbols)})")
                else:
                    logger.info(f"[{fi+1}/{len(guosheng_factors)}] {name}: empty ({elapsed:.1f}s)")
            else:
                logger.info(f"[{fi+1}/{len(guosheng_factors)}] {name}: None ({elapsed:.1f}s)")
        except Exception as e:
            logger.warning(f"[{fi+1}/{len(guosheng_factors)}] {name}: ERROR - {e}")

    if all_results:
        df_out = pd.DataFrame(all_results).T
        df_out.index.name = 'factor'
        df_out = df_out.reset_index()
        df_out['date'] = end_date
        merged, _ = store.merge_and_write(end_date, df_out, force=True)
        logger.info(f"存储完成: {merged.shape}")

    total_time = time.time() - total_start
    logger.info(f"总耗时: {total_time:.1f}s ({total_time/60:.1f}分钟)")
    logger.info("完成!")


if __name__ == "__main__":
    main()