"""
10个子agent并行计算因子 - 2026年随机一天
Each agent computes 10 factors for 1 stock
"""
import sys
sys.path.insert(0, '/Users/fengzhi/Downloads/git2/analysis_v2')

import random
import time
import os
import glob
from datetime import date, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError as FutureTimeout

# 设置数据源为 storage
from analysis_v2.core import config
config.DEFAULT_DATA_SOURCE = "storage"

from analysis_v2.core.config import CACHE_DIR
from analysis_v2.data import _ensure_initialized
from analysis_v2.factor_compute.computer import FactorComputer

# 生成2026年随机一天
random_day = date(2026, 1, 1) + timedelta(days=random.randint(0, 364))
random_date_str = random_day.strftime("%Y-%m-%d")
print(f"随机日期: {random_date_str}")

# 10只股票
STOCKS = [
    "000001.SZ", "000002.SZ", "000004.SZ", "000005.SZ", "000006.SZ",
    "000007.SZ", "000008.SZ", "000009.SZ", "000010.SZ", "000011.SZ",
]

# 10个因子 (仅使用已注册的)
FACTORS = [
    "ma_5", "ma_10", "ma_20",
    "rsi_6", "rsi_14",
    "macd_dif", "macd_dea",
    "boll_up",
    "atr_14",
    "volume_ratio",
]

# 检查storage中有哪些日期的数据
def check_data_availability():
    data_dir = str(CACHE_DIR / "market_data" / "daily" / "stock_daily")
    available_dates = set()
    if os.path.isdir(data_dir):
        for d in sorted(glob.glob(os.path.join(data_dir, "date=*"))):
            try:
                available_dates.add(os.path.basename(d).replace("date=", ""))
            except Exception:
                pass
    return available_dates

def compute_single_stock(stock_code, stock_index):
    """单个agent计算一只股票的10个因子"""
    start_time = time.time()
    print(f"[Agent-{stock_index}] 开始计算 {stock_code} 在 {random_date_str} 的因子...")

    try:
        _ensure_initialized()

        computer = FactorComputer(
            factor_names=FACTORS,
            lookback_days=100,
        )

        result = computer.compute(random_date_str, [stock_code])

        elapsed = time.time() - start_time

        if result.df.empty:
            print(f"[Agent-{stock_index}] {stock_code} - 结果为空 ({elapsed:.1f}s)")
            return {
                "agent_id": stock_index,
                "stock": stock_code,
                "status": "empty",
                "elapsed": elapsed,
                "error": "no_data"
            }

        # 提取该股票的因子值
        stock_row = result.df[result.df["symbol"] == stock_code]
        factor_values = {}
        if not stock_row.empty:
            for factor in FACTORS:
                if factor in stock_row.columns:
                    val = stock_row[factor].iloc[0]
                    if val is not None and not (hasattr(val, 'isna') and val.isna()):
                        factor_values[factor] = float(val)
                    else:
                        factor_values[factor] = None
                else:
                    factor_values[factor] = None

        print(f"[Agent-{stock_index}] {stock_code} 完成 - {len(result.df.columns)} 列, {len(result.df)} 行 ({elapsed:.1f}s)")

        return {
            "agent_id": stock_index,
            "stock": stock_code,
            "status": "success",
            "elapsed": elapsed,
            "factors": factor_values,
            "errors": result.errors[:5] if result.errors else []
        }

    except ImportError as e:
        elapsed = time.time() - start_time
        print(f"[Agent-{stock_index}] {stock_code} 导入失败: {e} ({elapsed:.1f}s)")
        return {
            "agent_id": stock_index,
            "stock": stock_code,
            "status": "error",
            "elapsed": elapsed,
            "error": f"ImportError: {e}"
        }
    except Exception as e:
        elapsed = time.time() - start_time
        print(f"[Agent-{stock_index}] {stock_code} 失败: {e} ({elapsed:.1f}s)")
        return {
            "agent_id": stock_index,
            "stock": stock_code,
            "status": "error",
            "elapsed": elapsed,
            "error": str(e)
        }

def main():
    print("=" * 70)
    print(f"10个子Agent并行计算因子 - 日期: {random_date_str}")
    print(f"数据源: storage (本地Parquet文件)")
    print(f"股票列表: {STOCKS}")
    print(f"因子列表: {FACTORS}")
    print("=" * 70)

    # 检查数据可用性
    available_dates = check_data_availability()
    if available_dates:
        min_date = min(available_dates)
        max_date = max(available_dates)
        print(f"\n存储中可用日期: {min_date} ~ {max_date} ({len(available_dates)}天)")
        if random_date_str < min_date or random_date_str > max_date:
            print(f"⚠️  随机日期 {random_date_str} 不在存储范围内!")
    else:
        print(f"\n⚠️  storage中没有任何数据!")

    overall_start = time.time()
    results = []

    # 使用ThreadPoolExecutor并行启动10个agent
    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = {
            executor.submit(compute_single_stock, stock, i): i
            for i, stock in enumerate(STOCKS)
        }

        for future in as_completed(futures, timeout=120):
            agent_id = futures[future]
            try:
                result = future.result(timeout=120)
                results.append(result)
            except FutureTimeout:
                print(f"[Agent-{agent_id}] 任务超时 (>120s)")
                results.append({
                    "agent_id": agent_id,
                    "status": "timeout",
                    "error": "timeout > 120s"
                })
            except Exception as e:
                print(f"[Agent-{agent_id}] 任务执行失败: {e}")
                results.append({
                    "agent_id": agent_id,
                    "status": "error",
                    "error": str(e)
                })

    overall_elapsed = time.time() - overall_start

    # 汇总结果
    print("\n" + "=" * 70)
    print("执行结果汇总")
    print("=" * 70)

    success_count = sum(1 for r in results if r["status"] == "success")
    error_count = sum(1 for r in results if r["status"] == "error")
    empty_count = sum(1 for r in results if r["status"] == "empty")
    timeout_count = sum(1 for r in results if r["status"] == "timeout")

    print(f"\n成功: {success_count}  失败: {error_count}  空数据: {empty_count}  超时: {timeout_count}")
    print(f"总耗时: {overall_elapsed:.1f}s")

    print("\n详细结果:")
    for r in sorted(results, key=lambda x: x["agent_id"]):
        icon = {"success": "✓", "error": "✗", "empty": "?", "timeout": "⏱"}.get(r["status"], "?")
        print(f"  {icon} Agent-{r['agent_id']} {r.get('stock', '?')}: {r['status']} ({r.get('elapsed', 0):.1f}s)")
        if r["status"] == "success" and r.get("factors"):
            for factor, value in r["factors"].items():
                if value is not None:
                    print(f"      {factor}: {value:.6f}")
                else:
                    print(f"      {factor}: N/A")
        if r.get("error"):
            print(f"      Error: {r['error']}")

    print("\n" + "=" * 70)
    print("遇到的问题")
    print("=" * 70)

    # 分析问题
    errors_by_type = {}
    for r in results:
        if r["status"] in ("error", "timeout"):
            err = r.get("error", "unknown")
            errors_by_type[err] = errors_by_type.get(err, 0) + 1

    if errors_by_type:
        print("错误类型统计:")
        for err, count in sorted(errors_by_type.items(), key=lambda x: -x[1]):
            print(f"  - {err}: {count}次")

    if empty_count > 0:
        print(f"  - 数据为空: {empty_count}只股票 (storage中无{random_date_str}数据)")

if __name__ == "__main__":
    main()