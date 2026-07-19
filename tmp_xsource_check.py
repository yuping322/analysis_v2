"""跨源同表拉取对比：akshare vs tushare"""
import os
import sys
import json
import pandas as pd

os.environ.setdefault("ANALYSIS_LOG_LEVEL", "WARNING")

from analysis_v2.data.akshare_adapter import AKShareDataSource
from analysis_v2.data.tushare_adapter import TushareDataSource

DATE = "2026-07-01"
SYMBOL = "000001.SZ"

def desc(name, df):
    return {
        "name": name,
        "type": type(df).__name__,
        "shape": list(df.shape) if hasattr(df, "shape") else None,
        "index_type": type(df.index).__name__ if hasattr(df, "index") else None,
        "index_name": getattr(df.index, "name", None) if hasattr(df, "index") else None,
        "columns": sorted(df.columns.tolist()) if hasattr(df, "columns") else None,
        "first_row": df.iloc[0].to_dict() if not df.empty and hasattr(df, "iloc") else None,
    }

ak = AKShareDataSource()
ts = TushareDataSource()
print(f"AKShare available: {ak.is_available()}, Tushare available: {ts.is_available()}", flush=True)

results = {}

try:
    df_ak = ak.get_stock_daily(SYMBOL, DATE, DATE, adjust="qfq")
    results["get_stock_daily.akshare"] = desc("akshare.stock_daily", df_ak)
except Exception as e:
    results["get_stock_daily.akshare"] = {"error": str(e)[:200]}

try:
    df_ts = ts.get_stock_daily(SYMBOL, DATE, DATE, adjust="qfq")
    results["get_stock_daily.tushare"] = desc("tushare.stock_daily", df_ts)
except Exception as e:
    results["get_stock_daily.tushare"] = {"error": str(e)[:200]}

try:
    df_ak = ak.get_limit_up_pool(DATE, pool_type="today")
    results["get_limit_up_pool.akshare"] = desc("akshare.limit_up_pool", df_ak)
except Exception as e:
    results["get_limit_up_pool.akshare"] = {"error": str(e)[:200]}

try:
    df_ts = ts.get_limit_up_pool(DATE, pool_type="today")
    results["get_limit_up_pool.tushare"] = desc("tushare.limit_up_pool", df_ts)
except Exception as e:
    results["get_limit_up_pool.tushare"] = {"error": str(e)[:200]}

try:
    df_ak = ak.get_index_components("000300.SH", DATE)
    results["get_index_components.akshare"] = {"type": type(df_ak).__name__, "len": len(df_ak), "first3": list(df_ak[:3])}
except Exception as e:
    results["get_index_components.akshare"] = {"error": str(e)[:200]}

try:
    df_ts = ts.get_index_components("000300.SH", DATE)
    results["get_index_components.tushare"] = {"type": type(df_ts).__name__, "len": len(df_ts), "first3": list(df_ts[:3])}
except Exception as e:
    results["get_index_components.tushare"] = {"error": str(e)[:200]}

try:
    df_ak = ak.get_daily_basic(SYMBOL, DATE, DATE)
    results["get_daily_basic.akshare"] = desc("akshare.daily_basic", df_ak)
except Exception as e:
    results["get_daily_basic.akshare"] = {"error": str(e)[:200]}

try:
    df_ts = ts.get_daily_basic(SYMBOL, DATE, DATE)
    results["get_daily_basic.tushare"] = desc("tushare.daily_basic", df_ts)
except Exception as e:
    results["get_daily_basic.tushare"] = {"error": str(e)[:200]}

out = "/Users/fengzhi/Downloads/git2/analysis_v2/tmp_xsource_result.json"
with open(out, "w") as f:
    json.dump(results, f, indent=2, default=str)
print(f"\nWritten to {out}", flush=True)
print(json.dumps(results, indent=2, default=str)[:5000], flush=True)
