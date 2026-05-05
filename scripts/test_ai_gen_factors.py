#!/usr/bin/env python3
"""
AI-Gen 插件因子 — 随机化端到端验证脚本

用法:
    python scripts/test_ai_gen_factors.py
    python scripts/test_ai_gen_factors.py --mock-dir /path/to/mock_data
"""

import argparse
import os
import sys
from pathlib import Path

# 允许外部指定 mock 目录，否则默认
_DEFAULT_MOCK = str(Path(__file__).parent.parent / "data_cache" / "ai_gen_plugin_data")

import pandas as pd

from analysis_v2.factors import FactorAPI, FactorRegistry


def _discover_symbols(mock_dir: str, date: str = "") -> list[str]:
    """从 mock CSV 中读取全部股票代码"""
    csv_dir = Path(mock_dir)
    if not csv_dir.exists():
        return []
    subdirs = sorted(csv_dir.iterdir())
    if not subdirs:
        return []
    target_date = date or subdirs[0].name
    first_csv = csv_dir / target_date / "valuation.csv"
    if not first_csv.exists():
        return []
    df = pd.read_csv(first_csv, dtype={"symbol": str})
    return df["symbol"].dropna().unique().tolist()


def step1_verify_mock(mock_dir: str):
    print("\n═══ Mock Data Discovery ═══")
    symbols = _discover_symbols(mock_dir)
    assert len(symbols) > 0, f"No symbols found in {mock_dir}!"
    dates = sorted(d.name for d in Path(mock_dir).iterdir() if d.is_dir())
    print(f"  Mock dir: {mock_dir}")
    print(f"  Symbols:  {len(symbols)} (e.g. {symbols[0]}, {symbols[1]}, ...)")
    print(f"  Dates:    {len(dates)} ({dates[0]} ~ {dates[-1]})")
    return symbols, dates


def step2_list_factors():
    factors = FactorRegistry.list_factors(category="ai_gen")
    print(f"\n═══ AI-Gen Factors ({len(factors)} registered) ═══")
    for f in sorted(factors):
        inst = FactorRegistry.get(f)
        alias_info = f"  [{', '.join(inst.aliases)}]" if inst.aliases else ""
        print(f"  {f:40s}  {inst.description}{alias_info}")
    assert len(factors) == 28, f"Expected 28 factors, got {len(factors)}"
    print(f"\n✓ All 28 factors registered correctly")
    return factors


def step3_compute_factors(symbols, dates):
    print("\n═══ FactorAPI Query ═══")
    # 取前 3 个 symbol（含 1 个不存在的验证）
    existing = symbols[:2]
    non_existent = "999999.XX"
    query_syms = existing + [non_existent]
    factor_names = [
        "ai_val_upside_pct", "ai_val_confidence",
        "ai_reg_state_id", "ai_reg_confidence",
        "ai_foren_fragility", "ai_flow_quality",
        "ai_earn_continuation",
    ]
    target_date = dates[len(dates) // 2]

    api = FactorAPI()
    print(f"  Symbols: {query_syms}")
    print(f"  Factors: {factor_names}")
    print(f"  Date:    {target_date}")

    result = api.get_factors(
        securities=query_syms, factors=factor_names,
        start_date=target_date, end_date=target_date,
    )
    df = result.to_long()
    print(f"\n  === Long Format ===")
    print(df.to_string())

    # 验证：不存在的 symbol 无数据
    non_existent_rows = df[df["security"] == non_existent]
    assert len(non_existent_rows) == 0, f"Non-existent symbol {non_existent} returned!"
    print(f"\n  ✓ {non_existent} not in results (correct)")

    # 验证：存在的 symbol 有数据
    existing_rows = df[df["security"].isin(existing) & (df["factor"] == "ai_val_upside_pct")]
    non_nan = [r for _, r in existing_rows.iterrows() if pd.notna(r["value"])]
    assert len(non_nan) == len(existing), f"Expected {len(existing)} values, got {len(non_nan)}"
    print(f"  ✓ ai_val_upside_pct has values for {len(non_nan)}/{len(existing)} existing symbols")


def step4_sparse_factors(symbols, dates):
    print("\n═══ Sparse Factor Verification ═══")
    # 取最多 6 个 symbol 检查稀疏性
    first_date = dates[0]
    test_syms = symbols[:min(6, len(symbols))]
    api = FactorAPI()
    result = api.get_factors(
        securities=test_syms, factors=["ai_earn_continuation", "ai_earn_surprise"],
        start_date=first_date, end_date=first_date,
    )
    df = result.to_long()
    present = df[df["factor"] == "ai_earn_continuation"]
    print(f"  Date: {first_date}")
    print(f"  Symbols queried: {len(test_syms)}")
    print(f"  Symbols with earnings data: {len(present)}")
    for _, row in present.iterrows():
        sv = "✓" if pd.notna(row["value"]) else "·"
        print(f"    {sv} {row['security']}: {row['value']}")
    assert present["value"].notna().all(), "All returned values should be non-NaN"
    print(f"  ✓ Sparse factor: {len(present)}/{len(test_syms)} symbols have events (correct)")


def step5_multi_date(symbols, dates):
    print("\n═══ Multi-Date Verification ═══")
    api = FactorAPI()
    test_sym = symbols[0]
    test_dates = dates[:min(3, len(dates))]

    vals = []
    for d in test_dates:
        result = api.get_factors(
            securities=[test_sym],
            factors=["ai_val_upside_pct"],
            start_date=d, end_date=d,
        )
        df = result.to_long()
        val = df.loc[df["factor"] == "ai_val_upside_pct", "value"].values[0]
        vals.append(val)
        print(f"  {d}: {test_sym} ai_val_upside_pct = {val:.4f}")

    unique = len(set(round(v, 4) for v in vals))
    print(f"  {'✓ Values differ across dates (correct)' if unique > 1 else '⚠ All same (unlikely with random data)'}")


def step6_cli_integration():
    print("\n═══ CLI Integration Check ═══")
    api = FactorAPI()

    for fn in ["ai_val_upside_pct", "ai_foren_fragility", "ai_flow_quality"]:
        info = api.get_factor_info(fn)
        neg = " [NEGATIVE]" if fn in [
            "ai_foren_fragility", "ai_foren_band_id",
            "ai_foren_receivables_risk", "ai_foren_ocf_risk",
            "ai_foren_goodwill_risk", "ai_foren_pledge_risk",
            "ai_flow_crowding_risk", "ai_flow_fragility_risk",
        ] else ""
        print(f"  {fn:40s} category={info['category']:20s}{neg}")

    categories = {}
    for f in FactorRegistry.list_factors():
        inst = FactorRegistry.get(f)
        cat = inst.category if inst else "unknown"
        categories[cat] = categories.get(cat, 0) + 1
    print(f"\n  Factor category distribution:")
    for cat, cnt in sorted(categories.items()):
        marker = " ← NEW" if cat == "ai_gen" else ""
        print(f"    {cat:25s} {cnt}{marker}")
    assert "ai_gen" in categories, "ai_gen category not found!"
    assert categories["ai_gen"] == 28, f"Expected 28 ai_gen factors, got {categories['ai_gen']}"


def main():
    parser = argparse.ArgumentParser(description="AI-Gen Factors randomized E2E test")
    parser.add_argument("--mock-dir", default=_DEFAULT_MOCK, help="Mock data directory")
    args = parser.parse_args()

    mock_dir = str(Path(args.mock_dir).resolve())

    # 在导入 analysis_v2 之前设置环境变量
    os.environ.setdefault("ANALYSIS_AI_GEN_DIR", mock_dir)

    print(f"ANALYSIS_AI_GEN_DIR = {mock_dir}")

    symbols, dates = step1_verify_mock(mock_dir)
    step2_list_factors()
    step3_compute_factors(symbols, dates)
    step4_sparse_factors(symbols, dates)
    step5_multi_date(symbols, dates)
    step6_cli_integration()

    print("\n" + "=" * 60)
    print("✅ All ai_gen factor bridge tests passed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
