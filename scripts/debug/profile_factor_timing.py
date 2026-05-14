"""Profile: 验证 events 因子加速效果"""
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
t_load = time.perf_counter()
session = SessionDataSource(base_ds, SYMBOLS, end_date=DATE)
DataSourceContext.set_data_source(session)
load_time = time.perf_counter() - t_load

factor_times: dict[str, float] = {}

from analysis_v2.factors.base import FactorBase

_orig = FactorBase.compute_batch


def _timed(self, symbols, end_date=None, serial=False, **kwargs):
    t0 = time.perf_counter()
    result = _orig(self, symbols, end_date, serial, **kwargs)
    elapsed = time.perf_counter() - t0
    factor_times[self.name] = elapsed
    return result


FactorBase.compute_batch = _timed

from analysis_v2.factor_compute.computer import FactorComputer

computer = FactorComputer()
print("正在计算...")
t_start = time.perf_counter()
result = computer.compute(DATE, SYMBOLS)
wall = time.perf_counter() - t_start

events_times = {n: s for n, s in factor_times.items() if "repurchase" in n or "pledge" in n}
print(f"\nSessionDataSource 加载: {load_time*1000:.0f}ms")
print(f"计算总计: {wall*1000:.0f}ms")
for n, s in sorted(events_times.items(), key=lambda x: -x[1]):
    print(f"  {n}: {s*1000:.1f}ms")
print(f"\n优化前: repurchase_intensity=40597ms, pledge_risk_score=34979ms")
