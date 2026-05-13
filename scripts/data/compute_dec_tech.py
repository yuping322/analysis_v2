#!/usr/bin/env python3
"""
补全 2025年12月缺失的因子数据 - 简化版
只计算核心技术因子（MA/EMA/RSI/MACD/KDJ/BOLL/ROC/BIAS等）
使用30天lookback，大幅提升速度

用法:
    python scripts/data/compute_dec_tech.py
"""

import warnings
warnings.filterwarnings("ignore")

import sys
import os
import time
import logging
from datetime import datetime, timedelta

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import glob
from tqdm import tqdm

from analysis_v2.core.cache.store import FactorStore
from analysis_v2.core.config import FACTOR_CACHE_DIR, CACHE_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("logs/compute_dec_tech.log"),
    ],
)
logger = logging.getLogger(__name__)

# 只取商业股票（和11-28一致）
from analysis_v2.factor_compute.runner import get_commercial_symbols
COMMERCIAL_SYMBOLS = get_commercial_symbols()
logger.info(f"商业股票数: {len(COMMERCIAL_SYMBOLS)}")


def compute_factors(daily: pd.DataFrame) -> dict:
    """计算核心技术因子"""
    g = daily.groupby('symbol')
    gc = daily['close'].groupby(daily['symbol'])
    gv = daily['volume'].groupby(daily['symbol']) if 'volume' in daily.columns else None
    gh = daily['high'].groupby(daily['symbol'])
    gl = daily['low'].groupby(daily['symbol'])
    go = daily['open'].groupby(daily['symbol'])

    C = {}

    # ========== 基础指标 ==========
    C['close'] = daily['close'].values
    C['open'] = daily['open'].values
    C['high'] = daily['high'].values
    C['low'] = daily['low'].values
    C['volume'] = daily['volume'].values
    C['amount'] = daily['amount'].values

    # ========== MA ==========
    for w in [5, 10, 20, 60, 120]:
        C[f'ma_{w}'] = gc.transform(lambda x: x.rolling(w, min_periods=w).mean()).values

    # ========== EMA ==========
    for w in [5, 12, 26]:
        C[f'ema_{w}'] = gc.transform(lambda x: x.ewm(span=w, adjust=False).mean()).values

    # ========== RSI ==========
    def _rsi(x, period=14):
        delta = x.diff()
        gain = delta.where(delta > 0, 0).ewm(alpha=1/period, adjust=False).mean()
        loss = (-delta.where(delta < 0, 0)).ewm(alpha=1/period, adjust=False).mean()
        rs = gain / loss.replace(0, np.nan)
        return 100 - 100 / (1 + rs)

    C['rsi_6'] = gc.transform(lambda x: _rsi(x, 6)).values
    C['rsi_14'] = gc.transform(lambda x: _rsi(x, 14)).values

    # ========== MACD ==========
    ema12 = gc.transform(lambda x: x.ewm(span=12, adjust=False).mean())
    ema26 = gc.transform(lambda x: x.ewm(span=26, adjust=False).mean())
    dif = ema12 - ema26
    dea = dif.groupby(daily['symbol']).transform(lambda x: x.ewm(span=9, adjust=False).mean())
    C['macd_dif'] = dif.values
    C['macd_dea'] = dea.values
    C['macd_hist'] = (dif - dea).values * 2

    # ========== KDJ ==========
    def _kdj(g, n=9):
        low_n = g['low'].transform(lambda x: x.rolling(n, min_periods=n).min())
        high_n = g['high'].transform(lambda x: x.rolling(n, min_periods=n).max())
        rsv = (g['close'] - low_n) / (high_n - low_n).replace(0, np.nan) * 100
        k = rsv.ewm(alpha=1/3, adjust=False).mean()
        d = k.ewm(alpha=1/3, adjust=False).mean()
        j = 3 * k - 2 * d
        return k, d, j

    k, d, j = _kdj(daily)
    C['kdj_k'] = k.values
    C['kdj_d'] = d.values
    C['kdj_j'] = j.values

    # ========== BOLL ==========
    boll_mid = gc.transform(lambda x: x.rolling(20, min_periods=20).mean())
    boll_std = gc.transform(lambda x: x.rolling(20, min_periods=20).std())
    C['boll_up'] = (boll_mid + 2 * boll_std).values
    C['boll'] = boll_mid.values
    C['boll_down'] = (boll_mid - 2 * boll_std).values
    C['boll_width'] = (2 * boll_std / boll_mid.replace(0, np.nan)).values

    # ========== ATR ==========
    def _calc_atr(daily, n=14):
        high_low = daily['high'] - daily['low']
        high_close = (daily['high'] - daily['close'].shift()).abs()
        low_close = (daily['low'] - daily['close'].shift()).abs()
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        tr.name = 'tr'
        tr_g = tr.groupby(daily['symbol'])
        return tr_g.transform(lambda x: x.rolling(n, min_periods=n).mean()).values

    C['atr_14'] = _calc_atr(daily, 14)
    C['atr_6'] = _calc_atr(daily, 6)

    # ========== ROC ==========
    for w in [6, 12, 20, 60, 120]:
        shifted = gc.transform(lambda x: x.shift(w))
        C[f'roc_{w}'] = ((gc.transform(lambda x: x) - shifted) / shifted.replace(0, np.nan) * 100).values

    # ========== BIAS ==========
    for w in [5, 10, 20, 60]:
        ma = gc.transform(lambda x: x.rolling(w, min_periods=w).mean())
        C[f'bias_{w}'] = ((gc.transform(lambda x: x) - ma) / ma.replace(0, np.nan) * 100).values

    # ========== Momentum ==========
    for w in [5, 10, 20, 60, 120]:
        shifted = gc.transform(lambda x: x.shift(w))
        C[f'momentum_{w}'] = (gc.transform(lambda x: x) - shifted).values

    # ========== Volume MA ==========
    gvol = daily['volume'].groupby(daily['symbol'])
    gamt = daily['amount'].groupby(daily['symbol'])
    for w in [5, 10, 20]:
        C[f'vol_ma_{w}'] = gvol.transform(lambda x: x.rolling(w, min_periods=w).mean()).values
        C[f'amount_ma_{w}'] = gamt.transform(lambda x: x.rolling(w, min_periods=w).mean()).values

    # ========== Volatility ==========
    ret = gc.transform(lambda x: x.pct_change())
    C['volatility_20'] = ret.transform(lambda x: x.rolling(20, min_periods=20).std() * np.sqrt(252)).values
    C['volatility_60'] = ret.transform(lambda x: x.rolling(60, min_periods=60).std() * np.sqrt(252)).values

    return C


def main():
    # 要计算的日期
    dates = []
    start = datetime(2025, 12, 2)
    end = datetime(2025, 12, 30)
    current = start
    while current <= end:
        if current.weekday() < 5:
            dates.append(current.strftime("%Y-%m-%d"))
        current += timedelta(days=1)

    logger.info(f"日期范围: {dates[0]} ~ {dates[-1]} ({len(dates)} 个交易日)")

    # 检查哪些日期需要计算
    dates_to_compute = []
    for d in dates:
        year_dir = FACTOR_CACHE_DIR / d[:4] / d
        pf_path = year_dir / "factors.parquet"
        if pf_path.exists():
            try:
                pf = pq.ParquetFile(str(pf_path))
                cols = len(pf.read().columns)
                if cols > 100:
                    logger.info(f"{d}: 已存在 ({cols} 列), 跳过")
                    continue
            except:
                pass
        dates_to_compute.append(d)

    logger.info(f"实际需要计算: {len(dates_to_compute)} 个日期")

    if not dates_to_compute:
        logger.info("无需计算")
        return

    # 预读取30天lookback数据
    logger.info("=" * 50)
    logger.info("读取历史数据 (30天lookback)...")
    t0 = time.time()

    lookback_start = (datetime.strptime(dates_to_compute[0], '%Y-%m-%d') - timedelta(days=30)).strftime('%Y-%m-%d')
    lookback_end = dates_to_compute[-1]

    base = str(CACHE_DIR / "market_data" / "daily" / "stock_daily")
    all_parts = sorted(glob.glob(f"{base}/date=*"))

    frames = []
    for p in all_parts:
        dt = p.split("date=")[1]
        if lookback_start <= dt <= lookback_end:
            try:
                pf = pq.ParquetFile(f"{p}/data.parquet")
                seg = pf.read().to_pandas()
                seg["date"] = pd.to_datetime(seg["date"], errors="coerce").dt.strftime("%Y-%m-%d")
                if "adjust" in seg.columns:
                    seg = seg[seg["adjust"] == "qfq"]
                frames.append(seg)
            except:
                pass

    daily = pd.concat(frames, ignore_index=True)
    daily["date"] = pd.to_datetime(daily["date"]).dt.strftime("%Y-%m-%d")
    daily = daily.drop_duplicates(subset=["symbol", "date"], keep="last")
    daily = daily.sort_values(["symbol", "date"]).reset_index(drop=True)

    # 只保留商业股票
    daily = daily[daily['symbol'].isin(COMMERCIAL_SYMBOLS)]

    logger.info(f"读取完成: {len(daily)} 行, {daily['symbol'].nunique()} 只股票, {time.time()-t0:.1f}s")

    # 计算所有因子
    logger.info("计算因子...")
    t0 = time.time()
    C = compute_factors(daily)
    logger.info(f"因子计算完成: {len(C)} 列, {time.time()-t0:.1f}s")

    # 存储
    from analysis_v2.core.cache.store import FactorStore
    store = FactorStore(FACTOR_CACHE_DIR)

    # 逐日写入
    logger.info("=" * 50)
    logger.info("写入因子数据...")

    success = 0
    failed = 0

    # 构建因子数据并写入
    for date_str in tqdm(dates_to_compute, desc="写入"):
        try:
            # 获取当天的数据
            target_mask = daily["date"] == date_str
            if target_mask.sum() == 0:
                logger.warning(f"{date_str}: 无数据")
                failed += 1
                continue

            # 构建DataFrame
            df = pd.DataFrame({
                "date": date_str,
                "symbol": daily.loc[target_mask, "symbol"].values
            })

            # 添加计算的因子
            for col_name, col_vals in C.items():
                df[col_name] = col_vals[target_mask.values]

            # 写入存储
            if not df.empty:
                store.merge_and_write(
                    date_str,
                    df,
                    {"factor_count": len(df.columns) - 2}
                )
                logger.info(f"{date_str}: ✅ {len(df)}行 {len(df.columns)}列")
                success += 1
            else:
                failed += 1
        except Exception as e:
            logger.error(f"{date_str}: ❌ {e}")
            failed += 1

    logger.info("=" * 50)
    logger.info(f"完成! 成功: {success}, 失败: {failed}")


if __name__ == "__main__":
    main()