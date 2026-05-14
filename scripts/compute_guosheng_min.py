#!/usr/bin/env python
"""
计算 guosheng 因子 - 极简版
每次只计算一个因子，立即存储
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
)
logger = logging.getLogger(__name__)


def main():
    # 配置
    output_dir = CACHE_DIR / "temp" / "guosheng_factors"
    output_dir.mkdir(parents=True, exist_ok=True)

    end_date = datetime.now().strftime("%Y-%m-%d")
    logger.info(f"计算日期: {end_date}")

    # 初始化数据源 - 只取100支股票测试
    symbols = get_commercial_symbols()[:100]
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
    SKIP_SLOW = {"mom_1y", "return_max_1m"}
    guosheng_factors = [f for f in guosheng_factors if f not in SKIP_SLOW]
    logger.info(f"因子数量: {len(guosheng_factors)}")

    # 创建存储
    store = FactorStore(output_dir)

    # 计算并存储每个因子
    results = {}
    for fi, name in enumerate(sorted(guosheng_factors)):
        t0 = time.time()
        try:
            factor = FactorRegistry.get(name)
            df = factor.compute_batch(symbols, end_date=end_date)
            elapsed = time.time() - t0

            if df is not None and not df.empty:
                # 取最新值
                latest = df.iloc[-1] if hasattr(df, 'iloc') else None
                if latest is not None:
                    results[name] = latest
                    logger.info(f"[{fi+1}/{len(guosheng_factors)}] {name}: OK ({elapsed:.1f}s, {latest.notna().sum()} values)")
                else:
                    logger.info(f"[{fi+1}/{len(guosheng_factors)}] {name}: empty ({elapsed:.1f}s)")
            else:
                logger.info(f"[{fi+1}/{len(guosheng_factors)}] {name}: None ({elapsed:.1f}s)")
        except Exception as e:
            logger.warning(f"[{fi+1}/{len(guosheng_factors)}] {name}: ERROR - {e}")

    # 写入存储
    if results:
        df_out = pd.DataFrame(results).T
        df_out.index.name = 'factor'
        df_out = df_out.reset_index()
        df_out['date'] = end_date
        df_out['symbol'] = df_out.apply(lambda x: x.name if hasattr(x, 'name') else '', axis=1)

        merged, _ = store.merge_and_write(end_date, df_out, force=True)
        logger.info(f"写入 {len(results)} 个因子到 {output_dir}")

    logger.info("完成!")


if __name__ == "__main__":
    main()