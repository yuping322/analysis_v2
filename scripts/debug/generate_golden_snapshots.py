#!/usr/bin/env python
"""生成 golden snapshot：对每个已实现因子调 compute()，保存前 N 行到 tests/golden/。

用法::

    python scripts/debug/generate_golden_snapshots.py --smoke   # 仅冒烟集 (~20)
    python scripts/debug/generate_golden_snapshots.py --all      # 全量
    python scripts/debug/generate_golden_snapshots.py --tier ohlcv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.factors import FactorRegistry
from analysis_v2.factors.migration_mocks import make_migration_mock_data_source
from analysis_v2.factors.migration_scope import (
    InputTier,
    iter_implemented_factors,
    iter_smoke_factors,
)

GOLDEN_DIR = Path(__file__).resolve().parents[2] / "tests" / "golden"


def generate_one(
    name: str,
    *,
    sym: str = "000001.SZ",
    end_date: str = "2024-03-15",
    count: int = 100,
) -> tuple[bool, str]:
    """生成单个因子的 golden snapshot。返回 (ok, reason)。"""
    try:
        fac = FactorRegistry.get(name)
    except ValueError as e:
        return False, f"registry miss: {e}"

    entry = None
    for e in iter_implemented_factors():
        if e.name == name:
            entry = e
            break
    if entry is None:
        return False, "not in implemented factors"

    fetch_count = max(count, 280) if entry.input_tier == "gs_quant" else count

    try:
        mock = make_migration_mock_data_source(entry.input_tier, symbols=[sym])
        with patch.object(DataSourceContext, "get_data_source", return_value=mock):
            single = fac.compute(sym, end_date=end_date, count=fetch_count)
    except Exception as e:
        return False, f"compute error: {e}"

    values = single.dropna().to_numpy(dtype=np.float64)
    if len(values) == 0:
        return False, "empty result"

    actual_count = min(len(values), count)
    values = values[:actual_count]

    npy_path = GOLDEN_DIR / f"{name}.npy"
    meta_path = GOLDEN_DIR / f"{name}_meta.json"

    np.save(npy_path, values)
    meta = {
        "name": name,
        "symbol": sym,
        "end_date": end_date,
        "count": actual_count,
        "input_tier": entry.input_tier,
        "threshold": entry.threshold,
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    return True, f"{actual_count} rows"


def main() -> None:
    p = argparse.ArgumentParser(description="生成 golden snapshots")
    p.add_argument("--smoke", action="store_true", help="仅冒烟集")
    p.add_argument("--all", action="store_true", help="全量已实现因子")
    p.add_argument("--tier", type=str, help="按 input_tier 过滤")
    p.add_argument("--count", type=int, default=100, help="保存行数")
    args = p.parse_args()

    if not any([args.smoke, args.all, args.tier]):
        p.print_help()
        sys.exit(1)

    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        entries = iter_smoke_factors()
    elif args.tier:
        entries = iter_implemented_factors(input_tier=args.tier)
    else:
        entries = iter_implemented_factors()

    ok = 0
    fail: list[tuple[str, str]] = []
    for entry in entries:
        if entry.skip_reason:
            fail.append((entry.name, f"skip: {entry.skip_reason}"))
            continue
        passed, reason = generate_one(entry.name, count=args.count)
        if passed:
            ok += 1
        else:
            fail.append((entry.name, reason))

    print(f"Generated: {ok} golden snapshots")
    if fail:
        print(f"Failed:    {len(fail)}")
        for name, reason in fail[:15]:
            print(f"  {name}: {reason}")
        if len(fail) > 15:
            print(f"  ... and {len(fail) - 15} more")

    sys.exit(0 if len(fail) == 0 else 1)


if __name__ == "__main__":
    main()
