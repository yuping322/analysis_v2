"""
10个子agent并行计算因子 - 2025年随机一天
100只股票 x 100个因子
"""
import sys
sys.path.insert(0, '/Users/fengzhi/Downloads/git2/analysis_v2')

import random
import time
import os
import glob
from datetime import date, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError as FutureTimeout

from analysis_v2.core import config
config.DEFAULT_DATA_SOURCE = "storage"

from analysis_v2.core.config import CACHE_DIR
from analysis_v2.data import _ensure_initialized
from analysis_v2.factor_compute.computer import FactorComputer
from analysis_v2.factors.base import FactorRegistry

random.seed()
random_day = date(2025, 1, 1) + timedelta(days=random.randint(0, 364))
random_date_str = random_day.strftime("%Y-%m-%d")
print(f"随机日期: {random_date_str}")

all_symbols_path = '/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/core/all_symbols.txt'
with open(all_symbols_path) as f:
    STOCKS = [line.strip() for line in f if line.strip()][:100]

all_factors = FactorRegistry.list_factors()
FACTORS = [f for f in all_factors if not f.startswith('alpha') and not f.startswith('ai_') and not f.startswith('qlib_alpha')][:100]

print(f"股票数: {len(STOCKS)}, 因子数: {len(FACTORS)}")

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

def compute_batch(stock_codes, agent_id, factors):
    start_time = time.time()
    results = []

    try:
        _ensure_initialized()
        computer = FactorComputer(
            factor_names=factors,
            lookback_days=100,
        )

        for i, stock_code in enumerate(stock_codes):
            stock_start = time.time()
            print(f"[Agent-{agent_id}] 计算 {stock_code} ({i+1}/{len(stock_codes)})...")

            try:
                result = computer.compute(random_date_str, [stock_code])
                elapsed = time.time() - stock_start

                if result.df.empty:
                    print(f"[Agent-{agent_id}] {stock_code} - 空数据 ({elapsed:.1f}s)")
                    results.append({
                        "agent_id": agent_id,
                        "stock": stock_code,
                        "status": "empty",
                        "elapsed": elapsed,
                    })
                    continue

                stock_row = result.df[result.df["symbol"] == stock_code]
                factor_values = {}
                if not stock_row.empty:
                    for factor in factors:
                        if factor in stock_row.columns:
                            val = stock_row[factor].iloc[0]
                            if val is not None and not (hasattr(val, 'isna') and val.isna()):
                                factor_values[factor] = float(val)
                            else:
                                factor_values[factor] = None
                        else:
                            factor_values[factor] = None

                na_count = sum(1 for v in factor_values.values() if v is None)
                print(f"[Agent-{agent_id}] {stock_code} 完成 - {len(result.df.columns)}列 {na_count}个N/A ({elapsed:.1f}s)")

                results.append({
                    "agent_id": agent_id,
                    "stock": stock_code,
                    "status": "success",
                    "elapsed": elapsed,
                    "factors": factor_values,
                    "errors": result.errors[:3] if result.errors else [],
                    "total_cols": len(result.df.columns),
                })

            except Exception as e:
                elapsed = time.time() - stock_start
                print(f"[Agent-{agent_id}] {stock_code} 失败: {e} ({elapsed:.1f}s)")
                results.append({
                    "agent_id": agent_id,
                    "stock": stock_code,
                    "status": "error",
                    "elapsed": elapsed,
                    "error": str(e),
                })

    except ImportError as e:
        print(f"[Agent-{agent_id}] 导入失败: {e}")
        for stock_code in stock_codes:
            results.append({
                "agent_id": agent_id,
                "stock": stock_code,
                "status": "error",
                "elapsed": 0,
                "error": f"ImportError: {e}",
            })
    except Exception as e:
        print(f"[Agent-{agent_id}] 初始化失败: {e}")
        for stock_code in stock_codes:
            results.append({
                "agent_id": agent_id,
                "stock": stock_code,
                "status": "error",
                "elapsed": 0,
                "error": str(e),
            })

    total_elapsed = time.time() - start_time
    print(f"[Agent-{agent_id}] 批次完成: {len(stock_codes)}只股票, 总耗时: {total_elapsed:.1f}s")
    return results

def main():
    print("=" * 70)
    print(f"10个子Agent并行计算因子 - 日期: {random_date_str}")
    print(f"数据源: storage (本地Parquet文件)")
    print(f"股票数: {len(STOCKS)}只 (每agent 10只)")
    print(f"因子数: {len(FACTORS)}个/股")
    print("=" * 70)

    available_dates = check_data_availability()
    if available_dates:
        min_date = min(available_dates)
        max_date = max(available_dates)
        print(f"\n存储中可用日期: {min_date} ~ {max_date} ({len(available_dates)}天)")
        if random_date_str < min_date or random_date_str > max_date:
            print(f"⚠️  随机日期 {random_date_str} 不在存储范围内!")
    else:
        print(f"\n⚠️  storage中没有任何数据!")

    stocks_per_agent = 10
    batches = [STOCKS[i:i+stocks_per_agent] for i in range(0, len(STOCKS), stocks_per_agent)]

    overall_start = time.time()
    all_results = []

    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = {
            executor.submit(compute_batch, batch, i, FACTORS): i
            for i, batch in enumerate(batches)
        }

        for future in as_completed(futures, timeout=600):
            agent_id = futures[future]
            try:
                batch_results = future.result(timeout=600)
                all_results.extend(batch_results)
            except FutureTimeout:
                print(f"[Agent-{agent_id}] 批次超时 (>600s)")
                for stock in batches[agent_id]:
                    all_results.append({
                        "agent_id": agent_id,
                        "stock": stock,
                        "status": "timeout",
                        "elapsed": 600,
                        "error": "timeout > 600s",
                    })
            except Exception as e:
                print(f"[Agent-{agent_id}] 批次执行失败: {e}")
                for stock in batches[agent_id]:
                    all_results.append({
                        "agent_id": agent_id,
                        "stock": stock,
                        "status": "error",
                        "elapsed": 0,
                        "error": str(e),
                    })

    overall_elapsed = time.time() - overall_start

    print("\n" + "=" * 70)
    print("执行结果汇总")
    print("=" * 70)

    success_count = sum(1 for r in all_results if r["status"] == "success")
    error_count = sum(1 for r in all_results if r["status"] == "error")
    empty_count = sum(1 for r in all_results if r["status"] == "empty")
    timeout_count = sum(1 for r in all_results if r["status"] == "timeout")

    print(f"\n成功: {success_count}  失败: {error_count}  空数据: {empty_count}  超时: {timeout_count}")
    print(f"总耗时: {overall_elapsed:.1f}s")
    print(f"平均每只: {overall_elapsed/len(all_results):.1f}s")

    na_by_factor = {f: 0 for f in FACTORS}
    for r in all_results:
        if r["status"] == "success" and "factors" in r:
            for f, v in r["factors"].items():
                if v is None:
                    na_by_factor[f] += 1

    print(f"\n各因子N/A统计 (前20):")
    for f, na_count in sorted(na_by_factor.items(), key=lambda x: -x[1])[:20]:
        print(f"  {f}: {na_count}个N/A ({na_count/len(all_results)*100:.1f}%)")

    print("\n" + "=" * 70)
    print("遇到的问题")
    print("=" * 70)

    errors_by_type = {}
    for r in all_results:
        if r["status"] in ("error", "timeout"):
            err = r.get("error", "unknown")
            errors_by_type[err] = errors_by_type.get(err, 0) + 1

    if errors_by_type:
        print("错误类型统计:")
        for err, count in sorted(errors_by_type.items(), key=lambda x: -x[1]):
            print(f"  - {err}: {count}次")

    if empty_count > 0:
        print(f"  - 数据为空: {empty_count}只股票")

    print("\n详细结果 (每只股票):")
    for r in sorted(all_results, key=lambda x: (x["agent_id"], x["stock"])):
        icon = {"success": "✓", "error": "✗", "empty": "?", "timeout": "⏱"}.get(r["status"], "?")
        print(f"  {icon} Agent-{r['agent_id']} {r['stock']}: {r['status']} ({r.get('elapsed', 0):.1f}s)")
        if r["status"] == "success" and r.get("factors"):
            na_vals = [f for f, v in r["factors"].items() if v is None]
            if na_vals:
                print(f"      N/A: {len(na_vals)}个")

if __name__ == "__main__":
    main()