"""补充 market_spot 数据到900只股票 - 直接使用 akshare API"""
import os
import sys
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("dl_market_spot")

for _var in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"]:
    os.environ.pop(_var, None)

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

BASE = Path(__file__).resolve().parents[2]

import akshare as ak

TARGET_SYMBOLS_FILE = BASE / "data_cache/ml_data/factors/commercial_symbols.txt"
with open(TARGET_SYMBOLS_FILE) as f:
    target_symbols = [l.strip() for l in f if l.strip()]

logger.info(f"Target symbols from file: {len(target_symbols)}")

DATE = "2026-05-08"

logger.info("Fetching full market snapshot via akshare...")
df = ak.stock_zh_a_spot_em()
logger.info(f"akshare returned: {len(df)} stocks")
logger.info(f"Columns: {list(df.columns)}")

if df is not None and not df.empty:
    col_map = {
        "代码": "symbol",
        "名称": "name",
        "最新价": "close",
        "涨跌幅": "change_pct",
        "涨跌额": "change",
        "成交量": "volume",
        "成交额": "amount",
        "振幅": "amplitude",
        "最高": "high",
        "最低": "low",
        "今开": "open",
        "昨收": "prev_close",
        "量比": "volume_ratio",
        "换手率": "turnover_rate",
        "市盈率-动态": "pe_ratio",
        "市净率": "pb_ratio",
        "总市值": "market_cap",
        "流通市值": "circulating_market_cap",
        "涨速": "speed",
        "5分钟涨跌": "change_5min",
        "60日涨跌幅": "change_60d",
        "年初至今涨跌幅": "change_ytd",
    }

    df = df.rename(columns=col_map)

    def normalize_symbol(code):
        code = str(code)
        if code.startswith(("6", "9")):
            return code + ".SH"
        elif code.startswith(("0", "3")):
            return code + ".SZ"
        return code

    df["symbol"] = df["symbol"].apply(normalize_symbol)

    numeric_cols = ["close", "change_pct", "change", "volume", "amount", "amplitude", "high", "low", "open", "prev_close", "volume_ratio", "turnover_rate", "market_cap", "pe_ratio", "pb_ratio", "circulating_market_cap", "speed", "change_5min", "change_60d", "change_ytd"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["date"] = pd.Timestamp(DATE)

    output_dir = BASE / f"data_cache/market_data/daily/market_spot/date={DATE}"
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_dir / "data.parquet", index=False)

    logger.info(f"Saved {len(df)} stocks to date={DATE}")
    logger.info(f"Symbols sample: {df['symbol'].head(10).tolist()}")

    target_set = set(target_symbols)
    matched = df[df['symbol'].isin(target_set)]
    logger.info(f"Matched {len(matched)} symbols from target list")
    logger.info(f"Sample matched: {matched['symbol'].head(10).tolist() if len(matched) > 0 else 'None'}")
else:
    logger.error("Failed to fetch market_spot data")