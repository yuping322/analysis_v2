#!/usr/bin/env python3
"""检查成交量因子的数据完整性"""

import sys
sys.path.insert(0, '/Users/fengzhi/Downloads/git2/analysis_v2')

from analysis_v2.data.fetcher import get_stock_daily
from analysis_v2.factors.volume import (
    VOL5Factor, VOL10Factor, VOL20Factor, VOL60Factor,
    DAVOL5Factor, DAVOL10Factor, DAVOL20Factor,
    VSTD10Factor, VSTD20Factor,
    VROC6Factor, VROC12Factor,
    VEMA5Factor, VEMA10Factor, VEMA12Factor, VEMA26Factor,
    VOSCFactor,
    TVMA6Factor, TVMA20Factor,
    TVSTD6Factor, TVSTD20Factor,
)
from analysis_v2.factors.volume_extended import VolumeZScore20Factor, VolumeMARatioFactor

STOCKS = ["000001.XSHE", "600519.XSHG", "000002.XSHE", "600036.XSHG", "000858.XSHE"]
END_DATE = "2026-04-25"
COUNT = 250

FACTORIES = [
    ("VOL5", VOL5Factor),
    ("VOL10", VOL10Factor),
    ("VOL20", VOL20Factor),
    ("VOL60", VOL60Factor),
    ("DAVOL5", DAVOL5Factor),
    ("DAVOL10", DAVOL10Factor),
    ("DAVOL20", DAVOL20Factor),
    ("VSTD10", VSTD10Factor),
    ("VSTD20", VSTD20Factor),
    ("VROC6", VROC6Factor),
    ("VROC12", VROC12Factor),
    ("VEMA5", VEMA5Factor),
    ("VEMA10", VEMA10Factor),
    ("VEMA12", VEMA12Factor),
    ("VEMA26", VEMA26Factor),
    ("VOSC", VOSCFactor),
    ("TVMA6", TVMA6Factor),
    ("TVMA20", TVMA20Factor),
    ("TVSTD6", TVSTD6Factor),
    ("TVSTD20", TVSTD20Factor),
    ("VOL_ZSCORE_20", VolumeZScore20Factor),
    ("VOL_MA_RATIO", VolumeMARatioFactor),
]

def check_factor(name, factor_cls, symbol, end_date, count):
    try:
        factor = factor_cls()
        result = factor.compute(symbol, end_date=end_date, count=count)
        if result.empty:
            return "EMPTY", "返回空结果"
        valid_count = result.dropna().shape[0]
        return "OK", f"有效数据{valid_count}条"
    except Exception as e:
        return "ERROR", str(e)[:60]


print("=" * 80)
print("成交量因子数据检查报告")
print("=" * 80)
print(f"测试股票: {STOCKS}")
print(f"时间范围: ~{END_DATE} (获取最近{COUNT}天)")
print()

results_by_factor = {}
for name, factor_cls in FACTORIES:
    results_by_factor[name] = {"OK": 0, "EMPTY": 0, "ERROR": 0, "errors": []}

for symbol in STOCKS:
    print(f"\n--- {symbol} ---")
    print("-" * 60)

    raw_df = get_stock_daily(symbol, count=COUNT)
    has_volume = "volume" in raw_df.columns if not raw_df.empty else False
    has_money = "money" in raw_df.columns or "amount" in raw_df.columns
    print(f"原始数据: {len(raw_df)}行, volume列: {has_volume}, money/amount列: {has_money}")

    for name, factor_cls in FACTORIES:
        status, msg = check_factor(name, factor_cls, symbol, END_DATE, COUNT)
        results_by_factor[name][status] += 1
        if status == "ERROR":
            results_by_factor[name]["errors"].append(f"{symbol}: {msg}")

print("\n" + "=" * 80)
print("因子计算汇总")
print("=" * 80)
print(f"{'因子名':<18} {'OK':>6} {'EMPTY':>6} {'ERROR':>6} {'状态'}")
print("-" * 60)
for name in results_by_factor:
    r = results_by_factor[name]
    total = sum([r["OK"], r["EMPTY"], r["ERROR"]])
    if r["ERROR"] > 0:
        status = "❌ ERROR"
    elif r["EMPTY"] > 0:
        status = "⚠️  EMPTY"
    else:
        status = "✅ OK"
    print(f"{name:<18} {r['OK']:>6} {r['EMPTY']:>6} {r['ERROR']:>6}  {status}")

print("\n" + "=" * 80)
print("错误详情")
print("=" * 80)
for name in results_by_factor:
    r = results_by_factor[name]
    if r["ERROR"] > 0:
        print(f"\n{name}:")
        for e in r["errors"]:
            print(f"  - {e}")