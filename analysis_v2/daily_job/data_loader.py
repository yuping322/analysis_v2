"""批量数据加载器 - 最小化 API 请求次数

核心策略:
1. 用 get_stock_daily_batch() 一次拉所有股票的日线
2. 用 get_market_spot() 一次拉所有股票的估值快照
3. 用 get_index_daily() 拉指数数据
4. 拉到的数据缓存到 data_cache/raw/，后续计算直接从缓存读
"""

import logging
import os
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import pandas as pd

from ..data import (
    get_stock_daily_batch,
    get_valuation,
    get_index_daily,
    get_market_spot,
)
from .config import RAW_CACHE_DIR, LOOKBACK_DAYS

logger = logging.getLogger(__name__)


class DataLoader:
    """批量数据加载器

    加载一次，缓存到本地，后续计算从缓存读取。
    """

    def __init__(self, cache_dir: Optional[str] = None):
        self.cache_dir = Path(cache_dir) if cache_dir else RAW_CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def load_all(self, date: str, symbols: List[str]) -> dict:
        """加载所有需要的数据

        Returns:
            {
                "daily": DataFrame,       # 所有股票日线 (symbol, date, open, high, low, close, volume, amount, turnover_rate)
                "valuation": DataFrame,   # 所有股票估值 (symbol, date, pe_ratio, pb_ratio, market_cap, ...)
                "index_daily": DataFrame, # 指数日线
            }
        """
        # 1. 加载日线行情 - 一次批量请求
        daily = self._load_daily(date, symbols)

        # 2. 加载估值数据 - 用 market_spot 一次拉全部
        valuation = self._load_valuation(date, symbols)

        # 3. 加载指数数据
        index_daily = self._load_index_daily(date)

        return {
            "daily": daily,
            "valuation": valuation,
            "index_daily": index_daily,
        }

    def _load_daily(self, date: str, symbols: List[str]) -> pd.DataFrame:
        """加载日线行情，批量请求"""
        cache_path = self.cache_dir / "daily" / f"{date}.parquet"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        if cache_path.exists():
            logger.info("Daily data cache hit: %s", cache_path)
            return pd.read_parquet(cache_path)

        logger.info("Loading daily data for %d symbols, lookback=%d days", len(symbols), LOOKBACK_DAYS)
        try:
            # 批量请求 - 一次 API 调用
            result = get_stock_daily_batch(symbols, count=LOOKBACK_DAYS)
        except Exception as e:
            logger.error("Failed to load daily data: %s", e)
            return pd.DataFrame()

        # 合并为统一 DataFrame
        rows = []
        for symbol, df in result.items():
            if df is None or df.empty:
                continue
            df = df.copy()
            df["symbol"] = symbol
            rows.append(df)

        if not rows:
            logger.warning("No daily data returned")
            return pd.DataFrame()

        combined = pd.concat(rows, ignore_index=True)

        # 确保 date 列存在
        if combined.index.name == "date" or "date" not in combined.columns:
            combined = combined.reset_index()
            if "date" not in combined.columns and combined.columns[0] == "index":
                combined = combined.rename(columns={"index": "date"})

        # 缓存
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_parquet(cache_path, index=False, compression="snappy")
        logger.info("Cached daily data: %d rows -> %s", len(combined), cache_path)

        return combined

    def _load_valuation(self, date: str, symbols: List[str]) -> pd.DataFrame:
        """加载估值数据，优先用 market_spot 一次拉全部"""
        cache_path = self.cache_dir / "valuation" / f"{date}.parquet"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        if cache_path.exists():
            logger.info("Valuation data cache hit: %s", cache_path)
            return pd.read_parquet(cache_path)

        logger.info("Loading valuation data for %d symbols", len(symbols))

        # 尝试用 market_spot 一次拉全部
        try:
            spot = get_market_spot(date=date)
            if spot is not None and not spot.empty:
                # market_spot 返回的 index 是 symbol
                spot = spot.reset_index()
                if "symbol" not in spot.columns and "index" in spot.columns:
                    spot = spot.rename(columns={"index": "symbol"})
                spot["date"] = date
                spot.to_parquet(cache_path, index=False, compression="snappy")
                logger.info("Cached valuation data (from market_spot): %d rows -> %s", len(spot), cache_path)
                return spot
        except Exception as e:
            logger.warning("market_spot failed, falling back to individual requests: %s", e)

        # 回退：逐个请求估值
        rows = []
        for symbol in symbols:
            try:
                df = get_valuation(symbol, end_date=date)
                if df is not None and not df.empty:
                    df = df.copy()
                    df["symbol"] = symbol
                    rows.append(df)
            except Exception as e:
                logger.debug("Failed to load valuation for %s: %s", symbol, e)

        if not rows:
            return pd.DataFrame()

        combined = pd.concat(rows, ignore_index=True)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_parquet(cache_path, index=False, compression="snappy")
        logger.info("Cached valuation data (individual): %d rows -> %s", len(combined), cache_path)

        return combined

    def _load_index_daily(self, date: str) -> pd.DataFrame:
        """加载指数日线"""
        cache_path = self.cache_dir / "index_daily" / f"{date}.parquet"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        if cache_path.exists():
            return pd.read_parquet(cache_path)

        logger.info("Loading index daily data")
        indices = ["000300.XSHG", "000905.XSHG", "000001.XSHG"]
        rows = []
        for idx in indices:
            try:
                df = get_index_daily(idx, count=LOOKBACK_DAYS)
                if df is not None and not df.empty:
                    df = df.copy()
                    df["index_symbol"] = idx
                    rows.append(df)
            except Exception as e:
                logger.debug("Failed to load index %s: %s", idx, e)

        if not rows:
            return pd.DataFrame()

        combined = pd.concat(rows, ignore_index=True)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_parquet(cache_path, index=False, compression="snappy")
        logger.info("Cached index daily data: %d rows", len(combined))

        return combined

    def get_cached(self, date: str, data_type: str) -> pd.DataFrame:
        """直接从缓存读取"""
        cache_path = self.cache_dir / data_type / f"{date}.parquet"
        if cache_path.exists():
            return pd.read_parquet(cache_path)
        return pd.DataFrame()

    def is_cached(self, date: str, data_type: str) -> bool:
        """检查缓存是否存在"""
        return (self.cache_dir / data_type / f"{date}.parquet").exists()

    def clear_cache(self, date: Optional[str] = None):
        """清理缓存"""
        if date:
            for d in (self.cache_dir / "daily", self.cache_dir / "valuation", self.cache_dir / "index_daily"):
                f = d / f"{date}.parquet"
                if f.exists():
                    f.unlink()
        else:
            import shutil
            if self.cache_dir.exists():
                shutil.rmtree(self.cache_dir)
                self.cache_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Cache cleared for date=%s", date)
