"""扫描所有 factors/2026/ 日期，列出每个日期缺哪些文件 + 哪些文件大小异常(空文件)。"""
from pathlib import Path

ROOT = Path("/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/factors/2026")
EMPTY_THRESHOLD = 2000  # bytes

# 25 个标准文件 (1 个 _ohlcv + 24 category)
STD_FILES = [
    "_ohlcv_backfill.parquet",
    "factors_a_univ_computed.parquet",
    "factors_alpha.parquet",
    "factors_candlestick.parquet",
    "factors_compound.parquet",
    "factors_cross_sectional.parquet",
    "factors_defense_event.parquet",
    "factors_defense_value.parquet",
    "factors_financial.parquet",
    "factors_gs_quant.parquet",
    "factors_industry.parquet",
    "factors_macro.parquet",
    "factors_momentum.parquet",
    "factors_portfolio_composite.parquet",
    "factors_raw.parquet",
    "factors_return_derived.parquet",
    "factors_risk_factors.parquet",
    "factors_sentiment.parquet",
    "factors_strategy_a.parquet",
    "factors_synergy.parquet",
    "factors_talib.parquet",
    "factors_technical.parquet",
    "factors_valuation.parquet",
    "factors_volatility.parquet",
    "factors_volume.parquet",
]

dates = sorted([d.name for d in ROOT.iterdir() if d.is_dir()])
print(f"=== 总共 {len(dates)} 个日期 ===\n")

total_missing = 0
total_empty = 0

for d in dates:
    p = ROOT / d
    existing = set(f.name for f in p.iterdir() if f.is_file())
    missing = [f for f in STD_FILES if f not in existing]
    empty = []
    for f in existing:
        sz = (p / f).stat().st_size
        if sz < EMPTY_THRESHOLD and not f.startswith("_"):
            empty.append(f"{f}({sz}B)")
    if missing or empty:
        print(f"[{d}] 文件数={len(existing)}")
        if missing:
            print(f"  缺: {', '.join(missing)}")
            total_missing += len(missing)
        if empty:
            print(f"  空: {', '.join(empty)}")
            total_empty += len(empty)
        print()

print(f"=== 汇总 ===")
print(f"总缺失文件数: {total_missing}")
print(f"总空文件数: {total_empty}")
