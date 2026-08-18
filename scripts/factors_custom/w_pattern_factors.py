"""
W 底形态因子 — 把事件研究固化为可批量跑 IC 的横截面因子

4 个核心因子:
  1. range_compress_60: 60 日横盘强度（越小=越紧）
  2. vol_expand_5_60: 短期波动率相对扩张（越大=放量）
  3. double_bottom: 双底形态（>= 0 表明有支撑）
  4. pullback_breakout: 突破一浪高点确认信号

注册后会被 factor_batch 自动发现并每日计算。
"""

from __future__ import annotations

from analysis_v2.factors import FactorRegistry
from analysis_v2.factors.base import ExpressionFactor

# 1) 横盘强度因子
# 60 日 (high-low)/close_median，越小越横盘
# 取负数使得"越大=越好"（横盘越紧 = 越好）
range_compress_60 = ExpressionFactor(
    name="wpattern_range_compress_60",
    expression="-(HHV(high, 60) - LLV(low, 60)) / MA(close, 60)",
    category="wpattern",
    description="60 日区间/中位数 收盘中位数 — 横盘强度，越大=越紧",
)
FactorRegistry.register(range_compress_60, aliases=["range_compress_60"])

# 2) 波动率扩张因子
# STD(close, 5) / STD(close, 60) — 越大=短期波动相对放大
# 归一化到 0~1（除以 2.0，clip 0~1）
vol_expand_5_60 = ExpressionFactor(
    name="wpattern_vol_expand_5_60",
    expression="MIN(STD(close, 5) / STD(close, 60) / 2.0, 1.0)",
    category="wpattern",
    description="5日波动/60日波动（已归一化 0~1），越大=短期波动扩张",
)
FactorRegistry.register(vol_expand_5_60, aliases=["vol_expand_5_60"])

# 3) 双底支撑因子
# (近 30 日最低 - 前 30 日最低) / 前 30 日最低
# 负数表示双底抬高（不破前低），越大=支撑越强
double_bottom = ExpressionFactor(
    name="wpattern_double_bottom",
    expression="-(LLV(low, 30) - REF(LLV(low, 30), 30)) / REF(LLV(low, 30), 30)",
    category="wpattern",
    description="后低/前低 的相对差 — 双底支撑强度（正值=后底比前底高）",
)
FactorRegistry.register(double_bottom, aliases=["double_bottom"])

# 4) 突破信号因子
# 收盘价 / 60 日最高 — 接近/突破前期高点
pullback_breakout = ExpressionFactor(
    name="wpattern_pullback_breakout",
    expression="close / HHV(high, 60) - 1",
    category="wpattern",
    description="当前价/60日最高 - 1，越大=越接近或已突破高点",
)
FactorRegistry.register(pullback_breakout, aliases=["pullback_breakout"])

if __name__ == "__main__":
    print("Registered 4 W-pattern factors:")
    for name in [
        "range_compress_60",
        "vol_expand_5_60",
        "double_bottom",
        "pullback_breakout",
    ]:
        f = FactorRegistry.get(name)
        print(f"  {name}: {f.category} — {f.description}")
