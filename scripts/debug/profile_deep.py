"""Profile: 阶段耗时拆分"""
import time
import logging

logging.basicConfig(level=logging.WARNING)

SYMBOLS = ["000001.SZ", "002415.SZ", "002594.SZ", "600519.SH", "000858.SZ"]
DATE = "2026-05-13"

from analysis_v2.factor_compute.data import init_data_source

init_data_source()
from analysis_v2.data.session_cache import SessionDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext

base_ds = DataSourceContext.get_data_source()
session = SessionDataSource(base_ds, SYMBOLS, end_date=DATE)
DataSourceContext.set_data_source(session)

from analysis_v2.factors.base import FactorRegistry as FR
from analysis_v2.factor_compute.computer import FactorComputer, _BATCH_COMPUTABLE_FACTORS, _SIZE_DERIVED_FACTORS

# 1. 先拿分类列表
all_f = FR.list_factors()
batch_n = [n for n in all_f if n in _BATCH_COMPUTABLE_FACTORS]
size_n = [n for n in all_f if n in _SIZE_DERIVED_FACTORS]
indi_n, expr_n = [], []
for n in all_f:
    if n in batch_n or n in size_n:
        continue
    try:
        f = FR.get(n)
    except ValueError:
        continue
    if hasattr(f, "expression") and f.expression and f.expression.strip():
        expr_n.append(n)
    else:
        indi_n.append(n)

print(f"batch={len(batch_n)}, size={len(size_n)}, expr={len(expr_n)}, individual={len(indi_n)}")

# 2. 分段计时 — batch
from analysis_v2.factor_compute.computer import FactorComputer as FC

computer = FactorComputer()
comp = computer

# 单独跑 batch
t0 = time.perf_counter()
batch_df = comp._compute_batch_factors(batch_n, SYMBOLS, DATE)
t_batch = time.perf_counter() - t0
print(f"\nbatch: {t_batch*1000:.0f}ms")

# 单独跑 individual (串行，避免线程竞争干扰)
factor_times = {}
for i, name in enumerate(indi_n):
    t0 = time.perf_counter()
    try:
        f = FR.get(name)
        df = f.compute_batch(SYMBOLS, end_date=DATE, serial=True)  # serial=True 排除线程开销
    except Exception as e:
        df = None
    elapsed = time.perf_counter() - t0
    factor_times[name] = elapsed
    if elapsed >= 0.5:
        print(f"  [{i+1}/{len(indi_n)}] {name}: {elapsed*1000:.0f}ms")

# 按耗时排序，只显示 >= 500ms 的
slow = [(n, s) for n, s in factor_times.items() if s >= 0.5]
quick = [(n, s) for n, s in factor_times.items() if 0 < s < 0.5]
zero = sum(1 for s in factor_times.values() if s == 0)

print(f"\n{'='*60}")
print(f"  Individual 因子纯计算耗时 (serial, 无竞争)")
print(f"{'='*60}")
print(f"{'因子名':45s} {'耗时(ms)':>8s} {'类别':12s}")
print("-" * 67)
cat_total = {}
for name, sec in sorted(slow, key=lambda x: -x[1]):
    try:
        cat = FR.get(name).category
    except ValueError:
        cat = "?"
    cat_total[cat] = cat_total.get(cat, 0) + sec
    print(f"{name:45s} {sec*1000:8.0f} {cat:12s}")

if quick:
    quick_total = sum(s for _, s in quick)
    print(f"\n快速因子 (<500ms): {len(quick)} factors, total {quick_total*1000:.0f}ms")
if zero:
    print(f"0ms 因子: {zero}")

total = sum(factor_times.values())
print(f"\n{'='*60}")
print(f"总计: {total*1000:.0f}ms")

print(f"\n类别汇总:")
for cat, sec in sorted(cat_total.items(), key=lambda x: -x[1]):
    cnt = sum(1 for n in factor_times if FR.get(n).category == cat)
    avg = sec / cnt * 1000 if cnt > 0 else 0
    pct = sec / total * 100 if total > 0 else 0
    print(f"  {cat:25s} {sec*1000:8.0f}ms  ({cnt:3d}f, {avg:6.0f}ms/f, {pct:4.0f}%)")
