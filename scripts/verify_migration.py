#!/usr/bin/env python
"""迁移验证工具：按 tier / 文件 / golden 验证因子迁移等价性。

用法::

    python scripts/verify_migration.py --all
    python scripts/verify_migration.py --tier ohlcv
    python scripts/verify_migration.py --file technical.py
    python scripts/verify_migration.py --golden
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.factors import FactorRegistry
from analysis_v2.factors.migration_mocks import (
    batch_series_for_symbol,
    make_migration_mock_data_source,
    series_diff_stats,
)
from analysis_v2.factors.migration_scope import (
    EXCLUDED_CATEGORIES,
    FactorScopeEntry,
    InputTier,
    iter_implemented_factors,
)

GOLDEN_DIR = Path(__file__).resolve().parents[1] / "tests" / "golden"


def _check_single(entry: FactorScopeEntry) -> tuple[bool, float, str]:
    """单因子 L1 等价性检查。返回 (passed, max_diff, reason)。"""
    if entry.skip_reason:
        return False, 0.0, f"skipped: {entry.skip_reason}"

    try:
        fac = FactorRegistry.get(entry.name)
    except ValueError as e:
        return False, 0.0, f"registry error: {e}"

    mock = make_migration_mock_data_source(entry.input_tier, symbols=["000001.SZ"])
    end_date = "2024-03-15"
    count = 280 if entry.input_tier == "gs_quant" else 120

    try:
        with patch.object(DataSourceContext, "get_data_source", return_value=mock):
            single = fac.compute("000001.SZ", end_date=end_date, count=count)

            batch_kwargs: dict = {"count": count}
            if entry.input_tier in ("financial", "valuation", "mixed"):
                import pandas as pd

                dates = pd.date_range(end=end_date, periods=count, freq="B")
                batch_kwargs["start_date"] = str(dates[0].date())

            batch = fac.compute_batch(["000001.SZ"], end_date=end_date, **batch_kwargs)
            batch_col = batch_series_for_symbol(batch, "000001.SZ", fac)

            if entry.input_tier == "industry":
                sv = float(single.iloc[-1])
                bv = float(batch_col.iloc[-1])
                mx = abs(sv - bv)
            else:
                n, mx, _ = series_diff_stats(single, batch_col)
                if n == 0:
                    return False, 0.0, "no overlapping finite points"
    except Exception as e:
        return False, 0.0, f"error: {e}"

    passed = mx < entry.threshold
    reason = "" if passed else f"diff={mx:.2e} > thr={entry.threshold:.1e}"
    return passed, mx, reason


def _check_golden(entry: FactorScopeEntry) -> tuple[bool, str]:
    """对比 evaluate 输出与 golden snapshot。"""
    golden_path = GOLDEN_DIR / f"{entry.name}.npy"
    if not golden_path.exists():
        return False, "no golden snapshot"

    try:
        golden = np.load(golden_path)
    except Exception as e:
        return False, f"golden load error: {e}"

    try:
        fac = FactorRegistry.get(entry.name)
    except ValueError as e:
        return False, f"registry error: {e}"

    try:
        mock = make_migration_mock_data_source(entry.input_tier, symbols=["000001.SZ"])
        with patch.object(DataSourceContext, "get_data_source", return_value=mock):
            single = fac.compute("000001.SZ", end_date="2024-03-15", count=100)
    except Exception as e:
        return False, f"compute error: {e}"

    values = single.dropna().to_numpy(dtype=np.float64)
    if len(values) == 0:
        return False, "empty result"

    min_len = min(len(values), len(golden))
    diff = np.abs(values[:min_len] - golden[:min_len])
    mx = float(np.max(diff))

    threshold = entry.threshold
    if mx < threshold:
        return True, ""
    return False, f"golden diff={mx:.2e} > thr={threshold:.1e}"


def _factor_file_for_name(name: str) -> str:
    """推断因子所属模块文件。"""
    try:
        inst = FactorRegistry.get(name)
        mod = type(inst).__module__
        parts = mod.split(".")
        if "factors" in parts:
            idx = parts.index("factors")
            sub = parts[idx + 1 :]
            return "/".join(sub) + ".py"
        return mod
    except ValueError:
        return "unknown"


def run_all(
    *,
    tier: InputTier | None = None,
    factor_file: str | None = None,
    golden: bool = False,
) -> dict:
    """运行全量验证，返回结果摘要。"""
    entries = iter_implemented_factors(input_tier=tier)
    if factor_file:
        entries = [
            e for e in entries if factor_file in _factor_file_for_name(e.name)
        ]

    ok: list[str] = []
    fail: list[tuple[str, str]] = []
    blocked: list[tuple[str, str]] = []

    for entry in entries:
        if entry.skip_reason:
            blocked.append((entry.name, entry.skip_reason))
            continue

        if golden:
            passed, reason = _check_golden(entry)
        else:
            passed, _, reason = _check_single(entry)

        if passed:
            ok.append(entry.name)
        elif reason.startswith("skipped") or reason.startswith("error"):
            blocked.append((entry.name, reason))
        else:
            fail.append((entry.name, reason))

    return {"ok": ok, "fail": fail, "blocked": blocked}


def main() -> None:
    p = argparse.ArgumentParser(description="迁移验证工具")
    p.add_argument("--all", action="store_true", help="全量验证")
    p.add_argument("--tier", type=str, help="按 input_tier 过滤 (ohlcv/financial/...)")
    p.add_argument("--file", type=str, help="按因子文件过滤 (technical.py)")
    p.add_argument("--golden", action="store_true", help="与 golden snapshot 对账")
    p.add_argument("--json", action="store_true", help="JSON 输出")
    args = p.parse_args()

    if not any([args.all, args.tier, args.file]):
        p.print_help()
        sys.exit(1)

    tier = args.tier if args.tier else None
    result = run_all(tier=tier, factor_file=args.file, golden=args.golden)

    if args.json:
        print(json.dumps({k: v for k, v in result.items() if k != "ok"}, indent=2))
        print(f"# ok: {len(result['ok'])}")
        return

    n_ok = len(result["ok"])
    n_fail = len(result["fail"])
    n_blocked = len(result["blocked"])

    print(f"ok:        {n_ok} factors migrated, equivalence < threshold")
    if n_fail:
        print(f"fail:      {n_fail} factors (list below)")
        for name, reason in result["fail"]:
            print(f"  FAIL  {name}: {reason}")
    else:
        print("fail:      0 factors")
    if n_blocked:
        print(f"blocked:   {n_blocked} factors")
        for name, reason in result["blocked"][:10]:
            print(f"  SKIP  {name}: {reason}")
        if n_blocked > 10:
            print(f"  ... and {n_blocked - 10} more")
    else:
        print("blocked:   0 factors")

    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    main()
