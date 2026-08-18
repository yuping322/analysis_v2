"""
Compute macro factors in traditional day-per-file format.

Output: data_cache/temp/macro_factors/by_date/YYYY/YYYY-MM-DD/macro_factors.parquet

Handles storage data quirks: narrow format, NaN values, Chinese column names.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from analysis_v2.core.config import INDICES
from analysis_v2.data.context import DataSourceContext

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger("macro")

OUTPUT_DIR = PROJECT_ROOT / "data_cache" / "temp" / "macro_factors" / "by_date"
TARGET_INDICES = INDICES
END_DATE = "2026-12-31"


def _read_col_wide(df: pd.DataFrame, col: str) -> pd.Series:
    """Extract column from wide-format DataFrame"""
    if df is None or df.empty:
        return pd.Series(dtype=float)
    if col in df.columns:
        return df[col].sort_index().dropna()
    return pd.Series(dtype=float)


# ── Indicator-level data fetchers ──────────────────────────────────────


def fetch_shibor():
    """Returns shibor_overnight rate (%)"""
    ds = DataSourceContext.get_data_source()
    df = ds.get_shibor_rate()
    s = _read_col_wide(df, "shibor_overnight")
    s.name = "shibor_overnight"
    return s


def fetch_bond_yield():
    """Returns bond yields and spread"""
    ds = DataSourceContext.get_data_source()
    df = ds.get_bond_yield()
    results = {}
    for col in ["yield_10y", "yield_1y"]:
        s = _read_col_wide(df, col)
        if not s.empty:
            results[col] = s
    if "yield_10y" in results and "yield_1y" in results:
        spread = (results["yield_10y"] - results["yield_1y"]).dropna()
        spread.name = "yield_spread_10y_1y"
        results["yield_spread_10y_1y"] = spread
    return results


def fetch_gdp():
    """GDP yoy (%) - use storage wide table"""
    ds = DataSourceContext.get_data_source()
    df = ds.get_gdp()
    if df is not None and not df.empty and "gdp_yoy" in df.columns:
        s = df["gdp_yoy"].sort_index().dropna()
        s.name = "gdp_yoy"
        return s
    return pd.Series(dtype=float, name="gdp_yoy")


def fetch_m2():
    """M2 yoy - use storage wide table (now has m2_yoy column)"""
    ds = DataSourceContext.get_data_source()
    df = ds.get_m2_supply()
    if df is not None and not df.empty and "m2_yoy" in df.columns:
        s = df["m2_yoy"].sort_index().dropna()
        s.name = "m2_yoy"
        return {"m2_yoy": s}
    return {}


def fetch_pmi():
    """PMI - use storage wide table (now has pmi_manufacturing column)"""
    ds = DataSourceContext.get_data_source()
    df = ds.get_pmi_index()
    if df is None or df.empty:
        return {}
    result = {}
    if "pmi_manufacturing" in df.columns:
        s = df["pmi_manufacturing"].sort_index().dropna()
        s.name = "pmi_manufacturing"
        result["pmi_manufacturing"] = s
    if "pmi_non_manufacturing" in df.columns:
        s = df["pmi_non_manufacturing"].sort_index().dropna()
        s.name = "pmi_non_manufacturing"
        result["pmi_non_manufacturing"] = s
    return result


def fetch_cpi():
    """CPI yoy - use storage wide table"""
    ds = DataSourceContext.get_data_source()
    df = ds.get_cpi_data()
    if df is not None and not df.empty and "cpi_yoy" in df.columns:
        s = df["cpi_yoy"].sort_index().dropna()
        s.name = "cpi_yoy"
        return s
    return pd.Series(dtype=float, name="cpi_yoy")


def fetch_ppi():
    """PPI yoy - use storage wide table"""
    ds = DataSourceContext.get_data_source()
    df = ds.get_ppi_data()
    if df is not None and not df.empty and "ppi_yoy" in df.columns:
        s = df["ppi_yoy"].sort_index().dropna()
        s.name = "ppi_yoy"
        return s
    return pd.Series(dtype=float, name="ppi_yoy")


def fetch_foreign_trade():
    """Export/import/balance - use storage wide table"""
    ds = DataSourceContext.get_data_source()
    df = ds.get_foreign_trade()
    if df is not None and not df.empty:
        result = {}
        for col in ["export_yoy", "import_yoy", "trade_balance"]:
            if col in df.columns:
                result[col] = df[col].sort_index().dropna()
        if result:
            return result
    return {}


def fetch_gold():
    """Gold price change % - use storage wide table"""
    ds = DataSourceContext.get_data_source()
    df = ds.get_gold_price()
    if df is not None and not df.empty:
        if "gold_change_pct" in df.columns:
            s = df["gold_change_pct"].sort_index().dropna()
            s.name = "gold_change_pct"
            return s
        if "gold_price_usd" in df.columns:
            chg = (
                df["gold_price_usd"].sort_index().dropna().pct_change(fill_method=None)
                * 100
            )
            chg.name = "gold_change_pct"
            return chg.dropna()
    return pd.Series(dtype=float, name="gold_change_pct")


def fetch_crude_oil():
    """Crude oil price change % - use storage wide table"""
    ds = DataSourceContext.get_data_source()
    df = ds.get_crude_oil()
    if df is not None and not df.empty:
        if "crude_oil_change_pct" in df.columns:
            s = df["crude_oil_change_pct"].sort_index().dropna()
            s.name = "crude_oil_change_pct"
            return s
        if "crude_oil_price" in df.columns:
            chg = (
                df["crude_oil_price"].sort_index().dropna().pct_change(fill_method=None)
                * 100
            )
            chg.name = "crude_oil_change_pct"
            return chg.dropna()
    return pd.Series(dtype=float, name="crude_oil_change_pct")


def fetch_social_financing():
    """Social financing (社融) - use storage wide table"""
    ds = DataSourceContext.get_data_source()
    df = ds.get_social_financing()
    if df is not None and not df.empty and "total_amount" in df.columns:
        s = df["total_amount"].sort_index().dropna().astype(float)
        s.name = "social_financing"
        return s
    return pd.Series(dtype=float, name="social_financing")


def fetch_currency():
    """USD/CNY exchange rate"""
    ds = DataSourceContext.get_data_source()
    df = ds.get_currency_exchange_rate()
    if df is not None and not df.empty:
        # date is already the index for EastMoney data
        idx_name = df.index.name or ""
        if "usd_cny" in df.columns:
            return df["usd_cny"].sort_index().dropna()
        if "middle_rate" in df.columns:
            s = df["middle_rate"].sort_index().dropna()
            s.name = "usd_cny"
            return s
        return pd.Series(dtype=float, name="usd_cny")
    return pd.Series(dtype=float, name="usd_cny")


def compute_regime(pure: pd.DataFrame) -> pd.DataFrame:
    """Regime factors from pure macro data"""
    res = {}
    if "cpi_yoy" in pure.columns:
        cpi = pure["cpi_yoy"]
        reg = pd.Series(1, index=cpi.index)
        reg[cpi > 0.03] = 2
        reg[cpi < 0.0] = 0
        reg.name = "inflation_regime"
        res["inflation_regime"] = reg.dropna()
    if "pmi_manufacturing" in pure.columns:
        pmi = pure["pmi_manufacturing"]
        if len(pmi) >= 13:
            pmi_3m = pmi.rolling(3).mean()
            pmi_12m = pmi.rolling(12).mean()
            reg = pd.Series(1, index=pmi.index)
            reg[(pmi > 50) & (pmi_3m > pmi_12m)] = 2
            reg[(pmi < 50) & (pmi_3m < pmi_12m)] = 0
            reg.name = "growth_regime"
            res["growth_regime"] = reg.dropna()
    if "m2_yoy" in pure.columns:
        m2 = pure["m2_yoy"]
        reg = pd.Series(1, index=m2.index)
        reg[m2 >= 0.10] = 2
        reg[m2 < 0.08] = 0
        reg.name = "liquidity_regime"
        res["liquidity_regime"] = reg.dropna()
    if "growth_regime" in res and "inflation_regime" in res:
        g, i = res["growth_regime"], res["inflation_regime"]
        common = g.index.intersection(i.index)
        ph = pd.Series(0, index=common)
        ph[(g[common] == 1) & (i[common] == 0)] = 1
        ph[(g[common] == 1) & (i[common] == 1)] = 2
        ph[(g[common] == 0) & (i[common] == 1)] = 3
        ph.name = "cycle_phase"
        res["cycle_phase"] = ph
    return pd.DataFrame(res)


def write_factor_files(pure: pd.DataFrame, regime: pd.DataFrame):
    """Write in two formats:
    1. data_cache/factors/YYYY/YYYY-MM-DD/macro_factors.parquet — symbol-less, one row per date
    2. data_cache/temp/macro_factors/by_date/YYYY/YYYY-MM-DD/macro_factors.parquet — temp view with symbol=""
    """
    all_dates = pure.index.unique()
    logger.info("Writing %d date files ...", len(all_dates))

    from analysis_v2.core.config import FACTOR_CACHE_DIR

    count = 0
    for dt in sorted(all_dates):
        date_str = dt.strftime("%Y-%m-%d")

        # === Production: symbol-less global file ===
        prod_dir = FACTOR_CACHE_DIR / date_str[:4] / date_str
        prod_dir.mkdir(parents=True, exist_ok=True)
        prod_path = prod_dir / "macro_factors.parquet"

        row = {"date": date_str}
        for col in pure.columns:
            if dt in pure.index and pd.notna(pure.loc[dt, col]):
                row[col] = float(pure.loc[dt, col])
        for col in regime.columns:
            if dt in regime.index and pd.notna(regime.loc[dt, col]):
                row[col] = int(regime.loc[dt, col])

        # Symbol-less: just date + factor columns (NO symbol column)
        pd.DataFrame([row]).to_parquet(prod_path, index=False, compression="snappy")

        # === Temp: with symbol="" for manual inspection ===
        temp_dir = OUTPUT_DIR / date_str[:4] / date_str
        temp_dir.mkdir(parents=True, exist_ok=True)
        temp_path = temp_dir / "macro_factors.parquet"

        row_with_sym = {"date": date_str, "symbol": ""}
        row_with_sym.update({k: v for k, v in row.items() if k != "date"})
        pd.DataFrame([row_with_sym]).to_parquet(
            temp_path, index=False, compression="snappy"
        )

        count += 1

    logger.info("  %d day files written to %s", count, FACTOR_CACHE_DIR)
    logger.info("  %d day files written to %s (temp)", count, OUTPUT_DIR)


def main():
    logger.info("=" * 50)
    logger.info("Macro factor compute (traditional format)")
    logger.info("=" * 50)

    all_factors = {}

    for _name, fn in [
        ("shibor", fetch_shibor),
        ("bond_yield", fetch_bond_yield),
        ("gdp", fetch_gdp),
        ("m2", fetch_m2),
        ("pmi", fetch_pmi),
        ("cpi", fetch_cpi),
        ("ppi", fetch_ppi),
        ("foreign_trade", fetch_foreign_trade),
        ("social_financing", fetch_social_financing),
        ("gold", fetch_gold),
        ("crude_oil", fetch_crude_oil),
        ("currency", fetch_currency),
    ]:
        result = fn()
        if isinstance(result, dict):
            for k, v in result.items():
                if not v.empty:
                    all_factors[k] = v
                    logger.info("  %s -> %d rows", k, len(v))
        elif isinstance(result, pd.Series) and not result.empty:
            all_factors[result.name] = result
            logger.info("  %s -> %d rows", result.name, len(result))

    if not all_factors:
        logger.error("No data!")
        return

    pure = pd.DataFrame(all_factors)
    pure = pure[~pure.index.duplicated(keep="last")]

    # Forward-fill monthly factors to daily frequency to avoid NaN gaps
    # Do this BEFORE filtering dates, so old data can be filled forward
    trading_days = pd.DatetimeIndex([])
    try:
        trading_days = DataSourceContext.get_data_source().get_trading_calendar()
        trading_days = trading_days[~trading_days.duplicated(keep="last")]
    except Exception:
        trading_days = pd.bdate_range("2000-01-01", END_DATE, freq="B")

    # Trim trading days to the maximum date that actually has any data
    max_data_date = pure.index.max()
    if max_data_date is not pd.NaT:
        trading_days = trading_days[trading_days <= max_data_date]
        logger.info(
            "  Trimmed trading days to latest data date: %s", max_data_date.date()
        )

    if len(trading_days) > 0:
        rebuilt = {}
        for col in pure.columns:
            s = pure[col].dropna()
            if len(s) > 0:
                s = s[~s.index.duplicated(keep="last")]
                try:
                    s.index = pd.to_datetime(s.index)
                    rebuilt[col] = s.reindex(trading_days, method="ffill")
                except (ValueError, TypeError):
                    rebuilt[col] = s
        if rebuilt:
            pure = pd.DataFrame(rebuilt, index=trading_days)
        pure.index.name = "date"

    # Now filter for 2023+
    pure = pure[pure.index >= "2010-01-01"]

    logger.info(
        "\nCombined pure macro: %d factors x %d dates", len(pure.columns), len(pure)
    )
    logger.info("  Factors: %s", list(pure.columns))
    logger.info("  Period: %s ~ %s", pure.index.min().date(), pure.index.max().date())

    regime = compute_regime(pure)
    if not regime.empty:
        logger.info("Regime factors: %s", list(regime.columns))
        pure = pure.join(regime, how="outer")

    write_factor_files(pure, regime)

    logger.info("\n" + "=" * 50)
    logger.info("DONE")
    logger.info("=" * 50)


if __name__ == "__main__":
    main()
