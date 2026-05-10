"""
Batch factor compute test - storage mode, 2025随机一天
"""
import random, time, os, glob
from datetime import date, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed

from analysis_v2.core import config
config.DEFAULT_DATA_SOURCE = "storage"
from analysis_v2.core.config import CACHE_DIR
from analysis_v2.data import _ensure_initialized
from analysis_v2.factor_compute.computer import FactorComputer

# 随机日期（2025-01-01 ~ 2025-12-31，确保在storage范围内）
random_day = date(2025, 1, 1) + timedelta(days=random.randint(0, 364))
random_date_str = random_day.strftime("%Y-%m-%d")

# 30只有效股票
STOCKS = [
    "000001.SZ","000002.SZ","000004.SZ","000006.SZ","000007.SZ",
    "000008.SZ","000009.SZ","000010.SZ","000011.SZ","000012.SZ",
    "000014.SZ","000016.SZ","000017.SZ","000019.SZ","000020.SZ",
    "000021.SZ","000025.SZ","000026.SZ","000027.SZ","000028.SZ",
    "000029.SZ","000030.SZ","000031.SZ","000032.SZ","000034.SZ",
    "000035.SZ","000036.SZ","000037.SZ","000039.SZ","000040.SZ",
]

# 30个因子
FACTORS = [
    "ma_5","ma_10","ma_20","ma_60","ma_120",
    "rsi_6","rsi_14",
    "macd_dif","macd_dea","macd_hist",
    "kdj_k","kdj_d","kdj_j",
    "boll_up","boll","boll_down","boll_width",
    "atr_14","atr_6","atr_norm",
    "volatility_20","volatility_60",
    "momentum_10","momentum_20","momentum_60",
    "roc_20","bias_20",
    "volume_ratio","vol_ratio",
    "sharpe_ratio_20",
]

AGENTS = 5
STOCKS_PER_AGENT = len(STOCKS) // AGENTS

def compute_batch(agent_id, stock_list):
    start = time.time()
    print(f"[Agent-{agent_id}] computing {len(stock_list)} stocks x {len(FACTORS)} factors on {random_date_str} ...")
    try:
        _ensure_initialized()
        computer = FactorComputer(factor_names=FACTORS, lookback_days=100)
        result = computer.compute(random_date_str, stock_list)
        elapsed = time.time() - start

        valid = 0
        for sym in stock_list:
            row = result.df[result.df["symbol"] == sym]
            if not row.empty:
                nonzero = sum(1 for c in FACTORS if c in result.df.columns and not (hasattr(row[c].iloc[0],'isna') and row[c].iloc[0]!=row[c].iloc[0]))
                if nonzero > 0:
                    valid += 1

        print(f"[Agent-{agent_id}] done: {valid}/{len(stock_list)} stocks, {len(result.df.columns)} cols ({elapsed:.1f}s)")
        return {"agent_id": agent_id, "stocks": len(stock_list), "valid": valid, "elapsed": elapsed, "errors": result.errors[:3] if result.errors else []}
    except Exception as e:
        return {"agent_id": agent_id, "stocks": len(stock_list), "valid": 0, "elapsed": time.time()-start, "error": str(e)}

def main():
    print(f"\n{'='*60}")
    print(f"Storage批量因子计算")
    print(f"日期: {random_date_str}  |  stocks: {len(STOCKS)}  |  factors: {len(FACTORS)}  |  agents: {AGENTS}")
    print(f"{'='*60}")

    # 检查数据可用性
    available = check_data()
    print(f"Storage可用: {available[0]} ~ {available[1]} ({available[2]}天)")
    in_range = available[0] <= random_date_str <= available[1]
    print(f"日期在范围: {'是' if in_range else '否'}")

    t0 = time.time()
    results = []
    with ThreadPoolExecutor(max_workers=AGENTS) as ex:
        futures = {}
        for i in range(AGENTS):
            chunk = STOCKS[i*STOCKS_PER_AGENT:(i+1)*STOCKS_PER_AGENT]
            futures[ex.submit(compute_batch, i, chunk)] = i
        for f in as_completed(futures):
            results.append(f.result())

    results.sort(key=lambda x: x["agent_id"])
    total_stocks = sum(r["stocks"] for r in results)
    total_valid = sum(r["valid"] for r in results)
    total_elapsed = time.time() - t0

    print(f"\n{'='*60}")
    print(f"结果: {total_valid}/{total_stocks} stocks ({total_elapsed:.1f}s)")
    print(f"{'='*60}")
    for r in results:
        icon = "✓" if r.get("valid",0) == r.get("stocks",0) else "✗"
        print(f"  {icon} Agent-{r['agent_id']}: {r.get('valid',0)}/{r.get('stocks',0)} ({r.get('elapsed',0):.1f}s)")
        if "error" in r:
            print(f"      Error: {r['error']}")
        if r.get("errors"):
            for e in r["errors"]:
                print(f"      {e}")

def check_data():
    d = str(CACHE_DIR / "market_data" / "daily" / "stock_daily")
    dates = sorted(set(os.path.basename(x).replace("date=","") for x in glob.glob(os.path.join(d,"date=*")) if len(os.path.basename(x))==15))
    return (dates[0], dates[-1], len(dates)) if dates else ("N/A","N/A",0)

if __name__ == "__main__":
    main()