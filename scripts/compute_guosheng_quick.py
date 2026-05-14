#!/usr/bin/env python
"""
计算 guosheng 因子 - 快速版本
跳过慢因子，支持多日期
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
    # 配置
    today = datetime.now()
    end_date = "2026-05-13"  # 最新有数据的日期

    # 计算5月份所有交易日
    import duckdb
    con = duckdb.connect()
    try:
        path_glob = str(CACHE_DIR / "market_data" / "daily" / "stock_daily" / "**")
        sql = f"""
        SELECT DISTINCT date::VARCHAR FROM '{path_glob}/*.parquet'
        WHERE date >= '2026-05-01' AND date <= '{end_date}'
        ORDER BY date
        """
        dates = [r[0] for r in con.execute(sql).fetchall()]
    finally:
        con.close()

    logger.info(f"计算日期: {dates}")
    logger.info(f"日期数量: {len(dates)}")

    output_dir = CACHE_DIR / "temp" / "guosheng_factors"
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"输出目录: {output_dir}")

    symbols = get_commercial_symbols()
    logger.info(f"股票数量: {len(symbols)}")

    # 初始化数据源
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

    # 跳过慢因子
    SKIP = {
        "mom_1y", "return_max_1m",  # 超时
        "amt_1m_3m", "clo_5d_60d", "close_max_div_min_1m",  # 慢表达式因子
        "ln_volume_mean_1m", "turnover_mean_1m",  # 慢表达式因子
    }
    guosheng_factors = [f for f in guosheng_factors if f not in SKIP]
    logger.info(f"因子数量: {len(guosheng_factors)} (跳过 {len(SKIP)} 个慢因子)")

    store = FactorStore(output_dir)
    total_start = time.time()

    # 按日期计算
    for di, date in enumerate(dates):
        logger.info(f"\n=== 日期 {di+1}/{len(dates)}: {date} ===")
        date_start = time.time()

        # 为每个日期创建独立的 session
        session = SessionDataSource(base_ds, symbols, end_date=date)
        DataSourceContext.set_data_source(session)

        all_results = {}
        for fi, name in enumerate(sorted(guosheng_factors)):
            t0 = time.time()
            try:
                factor = FactorRegistry.get(name)
                df = factor.compute_batch(symbols, end_date=date)
                elapsed = time.time() - t0

                if df is not None and not df.empty:
                    latest = df.iloc[-1] if hasattr(df, 'iloc') else None
                    if latest is not None:
                        all_results[name] = latest
                        n_valid = latest.notna().sum()
                        if (fi + 1) % 10 == 0:
                            logger.info(f"[{fi+1}/{len(guosheng_factors)}] {name}: OK ({elapsed:.1f}s)")
                    else:
                        logger.info(f"[{fi+1}/{len(guosheng_factors)}] {name}: empty")
                else:
                    logger.info(f"[{fi+1}/{len(guosheng_factors)}] {name}: None")
            except Exception as e:
                logger.warning(f"[{fi+1}/{len(guosheng_factors)}] {name}: ERROR - {e}")

        # 转换为长格式并存储
        if all_results:
            df_out = pd.DataFrame(all_results).T
            df_out = df_out.reset_index().melt(
                id_vars='factor',
                var_name='symbol',
                value_name='value'
            )
            df_out['date'] = date
            df_out = df_out[['date', 'symbol', 'factor', 'value']]
            df_out = df_out.pivot_table(
                index=['date', 'symbol'],
                columns='factor',
                values='value'
            ).reset_index()

            merged, _ = store.merge_and_write(date, df_out, force=True)
            logger.info(f"[{date}] 存储完成: {merged.shape}")

        date_elapsed = time.time() - date_start
        logger.info(f"[{date}] 本日耗时: {date_elapsed:.1f}s")

    total_time = time.time() - total_start
    logger.info(f"\n总耗时: {total_time:.1f}s ({total_time/60:.1f}分钟)")
    logger.info("完成!")


if __name__ == "__main__":
    main()