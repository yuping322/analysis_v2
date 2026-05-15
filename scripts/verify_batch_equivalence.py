#!/usr/bin/env python
r"""
验证 FactorComputer.compute() 和 FactorRegistry.compute_batch() 数值一致性。

对每个 _BATCH_COMPUTABLE_FACTORS 中在 FactorRegistry 也有注册的因子，
分别走 batch 路径 (FactorComputer) 和 individual 路径 (FactorRegistry.compute_batch)，
比较目标日期的值是否一致。

Usage:
    uv run python scripts/verify_batch_equivalence.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ── 项目路径 ──
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "analysis_v2"))

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
)
logger = logging.getLogger(__name__)


def main():
    # 1. 初始化数据源
    from analysis_v2.factor_compute.data import init_data_source

    ds = init_data_source()
    logger.info("Data source initialized: %s", type(ds).__name__)

    # 2. 获取所有 batch 因子
    from analysis_v2.factor_compute.computer import _BATCH_COMPUTABLE_FACTORS
    from analysis_v2.factors import FactorRegistry

    # 3. 找到同时有 FactorRegistry 注册的 batch 因子
    registered = set(FactorRegistry.list_factors())
    candidates = sorted(
        name for name in _BATCH_COMPUTABLE_FACTORS if name in registered
    )

    if not candidates:
        logger.info("No candidates found. Checking intersection...")
        logger.info("  _BATCH_COMPUTABLE_FACTORS: %d", len(_BATCH_COMPUTABLE_FACTORS))
        logger.info("  FactorRegistry factors: %d", len(registered))
        return

    logger.info("Found %d batch-computable factors with FactorRegistry entry", len(candidates))
    for c in candidates:
        logger.info("  - %s", c)

    # 4. 测试参数
    test_date = "2026-05-08"
    test_symbols = ["000001.SZ", "600519.SH", "000002.SZ", "600036.SH", "002415.SZ"]
    rtol = 1e-10
    atol = 1e-12

    # 5. 逐因子比较
    mismatches = []
    match_count = 0
    error_count = 0

    for name in candidates:
        try:
            # Path A: FactorComputer.compute() → batch path
            from analysis_v2.factor_compute.computer import FactorComputer

            computer = FactorComputer(
                factor_names=[name],
                postprocess={},
                lookback_days=300,
            )
            result_a = computer.compute(date=test_date, symbols=test_symbols)
            if result_a.df.empty or name not in result_a.df.columns:
                logger.warning("  [SKIP] %s: FactorComputer returned empty", name)
                continue

            # Path B: FactorRegistry.compute_batch() → individual path
            # (with batch dispatch, this might also go through batch path)
            result_b = FactorRegistry.compute_batch(
                name, test_symbols, end_date=test_date, serial=True
            )
            if result_b.empty:
                logger.warning("  [SKIP] %s: FactorRegistry returned empty", name)
                continue

            # 对齐两个结果
            df_a = (
                result_a.df[["date", "symbol", name]]
                .dropna(subset=[name])
                .set_index("symbol")
            )
            df_a.index = df_a.index.map(str)

            # result_b is index=Date, columns=Symbols
            if test_date not in result_b.index:
                logger.warning("  [SKIP] %s: test_date not in result_b index", name)
                continue
            row_b = result_b.loc[test_date].dropna()

            common_symbols = set(df_a.index) & set(row_b.index)
            if not common_symbols:
                logger.warning("  [SKIP] %s: no common symbols", name)
                continue

            vals_a = df_a.loc[list(common_symbols), name].astype(float)
            vals_b = row_b[list(common_symbols)].astype(float)

            # 比较
            equal = np.allclose(vals_a.values, vals_b.values, rtol=rtol, atol=atol)
            if equal:
                match_count += 1
                logger.info("  [OK] %s ✓", name)
            else:
                diffs = np.abs(vals_a.values - vals_b.values)
                max_diff = diffs.max()
                mismatches.append((name, max_diff, list(common_symbols)[:3]))
                logger.warning(
                    "  [MISMATCH] %s: max_diff=%g", name, max_diff
                )

        except Exception as e:
            logger.error("  [ERROR] %s: %s", name, e)
            error_count += 1

    # 6. 报告
    divider = "━" * 50
    logger.info("")
    logger.info(divider)
    logger.info("Verification Results")
    logger.info(divider)
    logger.info("  Match:      %d", match_count)
    logger.info("  Mismatch:   %d", len(mismatches))
    logger.info("  Error:      %d", error_count)

    if mismatches:
        logger.info("")
        logger.info("Mismatched factors:")
        for name, max_diff, samples in mismatches:
            logger.info("  %-25s max_diff=%-12g samples=%s", name, max_diff, samples)

    logger.info(divider)

    return len(mismatches)


if __name__ == "__main__":
    sys.exit(main())
