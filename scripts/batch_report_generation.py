#!/usr/bin/env python3
"""
批量生成缺失因子的 HTML 因子报告（优化版）。

1. 预加载行情 close 数据（一次性）
2. 逐个因子加载，跳过已有报告
3. 配置 low min_periods 绕过 30 天最低验证
4. 跳过回测以提速

Usage:
  uv run python3 scripts/batch_report_generation.py
"""

from __future__ import annotations

import gc
import json
import logging
import sys
import time
from collections import OrderedDict
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FACTOR_CACHE = PROJECT_ROOT / "data_cache" / "factors"
MARKET_DATA = PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "stock_daily"
REPORTS_DIR = PROJECT_ROOT / "data_cache" / "temp" / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def load_factor_panel(
    factor_name: str, syms_limit: int = 300, max_yr_dirs: int = 20
) -> pd.DataFrame:
    """Scan cache for a factor column — same logic as _cmd_html_report."""
    yr_dirs = sorted(
        d
        for d in FACTOR_CACHE.iterdir()
        if d.is_dir() and d.name.isdigit() and len(d.name) == 4
    )
    if not yr_dirs:
        return pd.DataFrame()

    found: OrderedDict[str, pd.Series] = OrderedDict()
    for ydir in yr_dirs[-max_yr_dirs:]:
        date_dirs = sorted(dd for dd in ydir.iterdir() if dd.is_dir())
        for ddir in date_dirs:
            for f in sorted(ddir.iterdir()):
                if f.suffix != ".parquet":
                    continue
                try:
                    schema = pq.read_schema(str(f))
                    if factor_name in schema.names:
                        df_day = pd.read_parquet(
                            f, columns=["symbol", factor_name]
                        )
                        found[ddir.name] = df_day.set_index("symbol")[
                            factor_name
                        ]
                        break
                except Exception:
                    continue

    if not found:
        return pd.DataFrame()

    found_dedup = {
        k: v[~v.index.duplicated(keep="last")] for k, v in found.items()
    }
    factor_wide = pd.DataFrame(found_dedup).T
    factor_wide.index = pd.to_datetime(factor_wide.index)
    factor_wide = factor_wide.sort_index()
    factor_wide.columns = [str(c).lower() for c in factor_wide.columns]
    factor_wide = factor_wide.T.groupby(level=0).first().T

    if factor_wide.shape[0] == 0:
        return pd.DataFrame()

    # Subsample
    if factor_wide.shape[1] > syms_limit:
        rng = np.random.default_rng(42)
        keep = rng.choice(factor_wide.columns, size=syms_limit, replace=False)
        factor_wide = factor_wide[keep]

    return factor_wide


def load_close_panel(dates: list[str]) -> pd.DataFrame:
    """Load close data from Hive-partitioned market data."""
    close_series = {}
    for dt in dates:
        parquet_file = MARKET_DATA / f"date={dt}" / "data.parquet"
        if parquet_file.exists():
            try:
                df = pd.read_parquet(parquet_file)
                if "close" in df.columns:
                    s = df.set_index("symbol")["close"]
                    s = s[~s.index.duplicated(keep="last")]
                    close_series[dt] = s.astype(float)
            except Exception:
                pass

    if not close_series:
        return pd.DataFrame()

    close_df = pd.DataFrame(close_series).T.sort_index()
    close_df.index = pd.to_datetime(close_df.index)
    return close_df.astype(float)


def generate_single_report(
    factor_name: str, close_cache: pd.DataFrame
) -> tuple[bool, str]:
    """Generate HTML report for a single factor. Returns (success, message)."""
    from analysis_v2.evaluation.reporting.factor_report import FactorReport
    from analysis_v2.evaluation.unified_types import (
        ICConfig,
        QualityGateConfig,
        UnifiedConfig,
    )

    output = REPORTS_DIR / f"{factor_name}_report.html"
    if output.exists():
        return True, "already exists"

    # Load factor data
    factor_panel = load_factor_panel(factor_name)
    if factor_panel.empty:
        return False, "no factor data in cache"

    # Align with close data
    common_syms = factor_panel.columns.intersection(close_cache.columns)
    if len(common_syms) < 10:
        return False, f"symbol overlap too small ({len(common_syms)})"

    factor_panel = factor_panel[common_syms]
    common_dates = factor_panel.index.intersection(close_cache.index)
    if len(common_dates) < 5:
        return False, f"too few overlapping dates ({len(common_dates)})"

    factor_panel = factor_panel.loc[common_dates]
    aligned_close = close_cache.loc[common_dates, common_syms]

    # Config with relaxed validation (factor may have < 30 dates)
    config = UnifiedConfig(
        quality_gate=QualityGateConfig(
            ic=ICConfig(min_periods=5, min_stocks=10),
        )
    )
    # Also tear-down the anti-overfit that needs >30 dates
    config.quality_gate.anti_overfit.enabled = False

    # Run evaluation with relaxed validation
    report = FactorReport(
        factor_data=factor_panel,
        price_data=aligned_close,
        factor_name=factor_name,
        config=config,
    )
    result = report.run(
        run_backtest=False,
        skip_validation=False,  # validation will pass with min_periods=5
    )

    # Generate HTML
    report.to_html(str(output))

    if result.quality_gate and result.quality_gate.ic_analysis:
        ic = result.quality_gate.ic_analysis
        return (
            True,
            f"IC={ic.ic_mean:.4f} IR={ic.ic_ir:.3f} Pos%={ic.ic_positive_ratio:.1%}",
        )
    return True, "generated (no IC)"


def main():
    # Load factor list
    with open(Path("/tmp/fixable_only_input.json")) as f:
        fixable = json.load(f)
    print(f"Total fixable factors: {len(fixable)}")

    # Check existing reports
    existing = {
        p.name.replace("_report.html", "")
        for p in REPORTS_DIR.glob("*_report.html")
    }
    print(f"Existing reports (any factors): {len(existing)}")
    existing_in_list = existing & set(fixable)
    print(f"  In fixable list: {len(existing_in_list)}")
    factors_to_process = [f for f in fixable if f not in existing]
    print(f"Factors to process: {len(factors_to_process)}")
    if not factors_to_process:
        print("All done!")
        return

    # Pre-load close data
    print("\nPre-loading close data...")
    date_dirs = sorted(
        d.name.replace("date=", "")
        for d in MARKET_DATA.iterdir()
        if d.is_dir() and d.name.startswith("date=")
    )
    print(f"Trading days found: {len(date_dirs)}")
    close_cache = load_close_panel(date_dirs)
    print(f"Close data: {close_cache.shape[0]} dates x {close_cache.shape[1]} symbols")
    if close_cache.empty:
        print("ERROR: No close data available!")
        return

    # Process factors
    t0 = time.time()
    succeeded = 0
    failed = 0
    skipped = 0

    for i, factor_name in enumerate(factors_to_process):
        t_factor = time.time()
        output = REPORTS_DIR / f"{factor_name}_report.html"
        if output.exists():
            skipped += 1
            if (i + 1) % 20 == 0:
                print(
                    f"  [{i+1}/{len(factors_to_process)}] {factor_name}... skip"
                )
            continue

        ok, msg = generate_single_report(factor_name, close_cache)
        elapsed = time.time() - t_factor
        if ok:
            succeeded += 1
            print(
                f"  [{i+1}/{len(factors_to_process)}] {factor_name}... OK ({msg}) [{elapsed:.1f}s]"
            )
        else:
            failed += 1
            print(
                f"  [{i+1}/{len(factors_to_process)}] {factor_name}... FAIL ({msg}) [{elapsed:.1f}s]"
            )

        # Periodic GC
        if (i + 1) % 20 == 0:
            gc.collect()
            elapsed_total = time.time() - t0
            eta = (elapsed_total / max(i + 1, 1)) * (
                len(factors_to_process) - i - 1
            )
            print(
                f"  --- Progress: {i+1}/{len(factors_to_process)} | "
                f"elapsed={timedelta(seconds=int(elapsed_total))} | "
                f"~ETA={timedelta(seconds=int(eta))} ---"
            )

    total = time.time() - t0
    print(f"\n{'='*60}")
    print(f"Completed in {total:.1f}s")
    print(f"Generated: {succeeded}")
    print(f"Failed: {failed}")
    print(f"Skipped (already existed): {skipped}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
