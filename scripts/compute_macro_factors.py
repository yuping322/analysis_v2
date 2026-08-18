"""
计算所有宏观因子（34个）并输出到 data_cache/temp/macro_factors/
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from analysis_v2.core.config import INDICES
from analysis_v2.factors import FactorRegistry

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("compute_macro")

OUTPUT_DIR = PROJECT_ROOT / "data_cache" / "temp" / "macro_factors"
END_DATE = "2026-12-31"

PURE_FACTORS = [
    "shibor_overnight",
    "shibor_1w",
    "shibor_3m",
    "bond_yield_10y",
    "bond_yield_1y",
    "cpi_yoy",
    "cpi_mom",
    "ppi_yoy",
    "cpi_ppi_gap",
    "pmi_manufacturing",
    "pmi_non_manufacturing",
    "m2_yoy",
    "m1_yoy",
    "m1_m2_gap",
    "social_financing_yoy",
    "usd_cny",
    "gold_change_pct",
    "crude_oil_change_pct",
    "export_yoy",
    "import_yoy",
    "trade_balance",
    "gdp_yoy",
    "yield_spread_10y_1y",
]

REGIME_FACTORS = [
    "growth_regime",
    "inflation_regime",
    "liquidity_regime",
    "cycle_phase",
    "macro_stress_index",
]

SENSITIVITY_FACTORS = [
    "rate_beta",
    "gold_beta",
    "oil_beta",
    "fx_beta",
    "liquidity_beta",
]

TARGET_SYMBOLS = INDICES


def _safe_compute(name: str, symbol: str = "", **kw) -> pd.Series:
    factor = FactorRegistry.get(name)
    try:
        return factor.compute(symbol, end_date=END_DATE, **kw)
    except Exception as e:
        logger.debug("[SKIP] %s %s: %s", name, symbol or "", e)
        return pd.Series(dtype=float)


def compute_batch(factors: list[str], out_dir: Path, prefix: str = "") -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for name in factors:
        path = out_dir / f"{name}.parquet"
        if path.exists():
            continue

        logger.info("  [%s] %s ...", prefix or name, name)
        series = _safe_compute(name)

        if series.empty:
            logger.warning("  [EMPTY] %s", name)
            continue

        df = series.to_frame(name=name)
        df.index.name = "date"
        # 只保留 2026 年数据
        mask = df.index >= "2026-01-01"
        if mask.any():
            df[mask].to_parquet(path)
            rows = mask.sum()
            logger.info("  [OK] %s -> %d rows", name, rows)
            count += 1
        else:
            logger.warning("  [NO2026] %s has data but not in 2026", name)

    return count


def compute_sensitivity() -> int:
    base_dir = OUTPUT_DIR / "layer3_sensitivity"
    base_dir.mkdir(parents=True, exist_ok=True)
    total = 0

    for name in SENSITIVITY_FACTORS:
        factor_dir = base_dir / name
        factor_dir.mkdir(exist_ok=True)
        done = 0

        for sym in TARGET_SYMBOLS:
            safe_sym = sym.replace(".", "_")
            path = factor_dir / f"{name}_{safe_sym}.parquet"
            if path.exists():
                done += 1
                continue

            series = _safe_compute(name, symbol=sym, window=60)
            if series.empty:
                continue

            df = series.to_frame(name=name)
            df.index.name = "date"
            mask = df.index >= "2026-01-01"
            if mask.any():
                df[mask].to_parquet(path)
                done += 1

        logger.info("  [OK] %s: %d/%d symbols done", name, done, len(TARGET_SYMBOLS))
        total += done

    return total


def main():
    logger.info("Output → %s", OUTPUT_DIR)
    logger.info("Date range: 2026-01-01 ~ %s", END_DATE)

    c1 = compute_batch(PURE_FACTORS, OUTPUT_DIR / "layer1_pure", "Layer1")
    c2 = compute_batch(REGIME_FACTORS, OUTPUT_DIR / "layer2_regime", "Layer2")
    c3 = compute_sensitivity()

    total = sum(1 for _ in OUTPUT_DIR.rglob("*.parquet"))
    logger.info("=" * 50)
    logger.info("Done! New: Layer1=%d, Layer2=%d, Layer3=%d", c1, c2, c3)
    logger.info("Total parquet files: %d", total)


if __name__ == "__main__":
    main()
