"""Full commercial factor implementation — batch + individual paths with real data.

Usage:
    python3 analysis_factors/scripts/run_commercial_full.py

What it does:
    1. Loads daily OHLCV + valuation + financial data from Parquet cache
    2. Creates FullDataSource that serves ALL data types via real data
    3. Builds a commercial-only factor list (256 factors)
    4. Calls FactorComputer.compute() → batch (OHLCV) + individual (financial) paths
    5. Applies CamelCase alias mapping for commercial column names
    6. Writes to parquet store
    7. Compares with commercial CSV
"""
import glob, logging, sys, time
from pathlib import Path

_proj = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_proj))

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger('commercial_full')
logger.setLevel(logging.INFO)

import numpy as np
import pandas as pd

from analysis_factors.new_factors.full_data_source import FullDataSource
from analysis_v2.core.config import CACHE_DIR
from analysis_v2.core.cache import FactorStore
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.factor_compute.computer import FactorComputer, _BATCH_COMPUTABLE_FACTORS, _SIZE_DERIVED_FACTORS
from analysis_v2.factor_compute.config import POSTPROCESS

DATE = "2026-04-30"
YEAR = DATE[:4]
CHUNK_SIZE = 100


def build_commercial_factor_list() -> list:
    """Build list of our-side factor names that map to commercial factors."""
    from analysis_factors.factor_mapping import ALL_MAPPINGS
    names = set()
    for m in ALL_MAPPINGS:
        if m.our_name is not None and m.our_name.strip():
            names.add(m.our_name)
    return sorted(names)


def load_daily_data(symbols: list, date: str) -> pd.DataFrame:
    """Load daily OHLCV data from parquet with history for shift(252)."""
    base = "data_cache/market_data/daily/stock_daily"
    all_parts = sorted(glob.glob(f"{base}/date=*"))
    start = (pd.Timestamp(date) - pd.Timedelta(days=600)).strftime("%Y-%m-%d")
    frames = []
    for p in all_parts:
        dt = p.split("date=")[1]
        if start <= dt <= date:
            seg = pd.read_parquet(f"{p}/data.parquet")
            seg = seg[seg["adjust"] == "qfq"] if "adjust" in seg.columns else seg
            seg = seg[seg["symbol"].isin(symbols)]
            if not seg.empty:
                frames.append(seg)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df = df.drop_duplicates(subset=["symbol", "date"], keep="last")
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    for col in ["date", "symbol", "open", "high", "low", "close", "volume", "amount", "turnover_rate"]:
        if col not in df.columns:
            df[col] = np.nan
    return df


def apply_commercial_alias_mapping(result: pd.DataFrame) -> pd.DataFrame:
    """Map our snake_case factor names → CamelCase commercial names.

    Uses BATCH_ALIAS_MAP from batch_extension.py + semantic mappings.
    """
    from analysis_factors.new_factors.batch_extension import BATCH_ALIAS_MAP

    updates = {}
    for our_name, comm_name in BATCH_ALIAS_MAP.items():
        if our_name == comm_name:
            continue
        if our_name in result.columns and comm_name not in result.columns:
            updates[comm_name] = result[our_name]

    # Semantic mappings: commercial name → our name (for financial/semantic factors)
    semantic_map = {
        # Valuation
        "book_to_price_ratio": "book_to_price",
        "earnings_to_price_ratio": "earnings_yield",
        "profit_margin_ttm": "net_profit_margin_pct",
        "daily_standard_deviation": "historical_sigma",
        "equity_to_asset_ratio": "equity_ratio",
        "market_leverage": "MLEV",
        # Cash flow
        "net_operate_cash_flow_to_operate_income": "ocf_to_op_profit",
        # Growth
        "sales_growth": "revenue_growth",
        "operating_revenue_growth_rate": "revenue_growth",
        "net_profit_growth_rate": "earnings_growth",
        "np_parent_company_owners_growth_rate": "np_parent_growth",
        # Leverage
        "book_leverage": "debt_to_asset_ratio",
        "debt_to_assets": "debt_to_asset_ratio",
        # Liquidity
        "liquidity": "liquidity_barra",
        # Quality
        "MFI14": "talib_MFI_14",
        # Finance indicators (same name often works)
        "roe_ttm": "roe_ttm",
        "roa_ttm": "roa_ttm",
        "roic_ttm": "roic_ttm",
    }
    for comm_name, our_name in semantic_map.items():
        if our_name in result.columns and comm_name not in result.columns:
            updates[comm_name] = result[our_name]

    if updates:
        result = pd.concat([result, pd.DataFrame(updates, index=result.index)], axis=1)
    return result


def main():
    t0 = time.time()

    # 1. Load commercial symbols from closest CSV
    comm_files = sorted(glob.glob(f"data_cache/ml_data/factors/{YEAR}/factors_*.csv"))
    if not comm_files:
        logger.error("No commercial CSVs found")
        return
    target_ymd = DATE.replace("-", "")
    closest_file = None
    for f in comm_files:
        fdate = f.split("_")[-1].replace(".csv", "")
        if fdate == target_ymd and closest_file is None:
            closest_file = f
        elif fdate <= target_ymd or closest_file is None:
            closest_file = f
    # Take the latest before or equal
    closest_file = [f for f in comm_files if f.split("_")[-1].replace(".csv", "") <= target_ymd][-1]

    logger.info("Commercial CSV: %s", Path(closest_file).name)
    comm_df = pd.read_csv(closest_file)
    syms = sorted(set(comm_df["instrument"].str.replace(".XSHE", ".SZ").str.replace(".XSHG", ".SH")))
    logger.info("Symbols: %d", len(syms))

    # 2. Load daily OHLCV data
    logger.info("Loading daily data...")
    daily_all = load_daily_data(syms, DATE)
    if daily_all.empty:
        logger.error("No daily data")
        return
    logger.info("Daily: %d rows, %d days", len(daily_all), daily_all["date"].nunique())

    # 3. Build commercial factor list
    comm_factors = build_commercial_factor_list()
    logger.info("Commercial factors: %d", len(comm_factors))

    # 4. Process in chunks, each chunk with FullDataSource
    store = FactorStore(CACHE_DIR / "factors")
    total_ok = 0
    total_nan = 0
    total_missing = set()

    for i in range(0, len(syms), CHUNK_SIZE):
        chunk = syms[i:i + CHUNK_SIZE]
        tc = time.time()
        daily_chunk = daily_all[daily_all["symbol"].isin(chunk)].copy()

        ds = FullDataSource(daily_chunk, DATE, chunk)
        DataSourceContext.set_data_source(ds)

        computer = FactorComputer(
            factor_names=comm_factors,
            lookback_days=250,
            postprocess=POSTPROCESS,
        )
        factor_result = computer.compute(date=DATE, symbols=chunk)

        if factor_result.df is not None and not factor_result.df.empty:
            result = factor_result.df
            result = apply_commercial_alias_mapping(result)

            # Drop raw_ cols
            raw_cols = [c for c in result.columns if c.startswith("raw_")]
            if raw_cols:
                result = result.drop(columns=raw_cols)

            store.merge_and_write(
                DATE, result,
                meta={"source": "commercial_full", "chunk": i // CHUNK_SIZE},
                force=False, on=["date", "symbol"],
            )

            non_nan = sum(1 for c in comm_factors if c in result.columns and not result[c].isna().all())
            nan_in = sum(1 for c in comm_factors if c in result.columns and result[c].isna().all())
            missing = [c for c in comm_factors if c not in result.columns]
            total_missing.update(missing)
            total_ok += non_nan
            total_nan += nan_in
            logger.info(
                "Chunk %d: %d syms, %d OK, %d NaN, %d missing [%ds]",
                i // CHUNK_SIZE + 1, len(chunk), non_nan, nan_in, len(missing),
                time.time() - tc,
            )
        else:
            logger.warning("Chunk %d: FAILED, errors: %s", i // CHUNK_SIZE + 1, factor_result.errors[:3])

    # 5. Final verification
    elapsed = time.time() - t0
    final_path = CACHE_DIR / "factors" / YEAR / DATE / "factors.parquet"
    if not final_path.exists():
        logger.error("No output!")
        return

    final = pd.read_parquet(final_path)
    our_cols = set(final.columns) - {"date", "symbol"}

    # Compare with commercial CSV
    comm_sample = pd.read_csv(closest_file)
    comm_sample["instrument"] = comm_sample["instrument"].str.replace(".XSHE", ".SZ").str.replace(".XSHG", ".SH")
    comm_sample = comm_sample.set_index("instrument")

    raw_comm = {"open","high","low","close","volume","amount","trade_date",
                "future_return_1d","is_suspended","is_st","risk_flag","is_limit",
                "operating_revenue_ttm","net_profit_ttm","operating_profit_ttm","total_operating_revenue_ttm"}
    comm_derived = sorted(set(comm_sample.columns) - raw_comm)

    our_present = [c for c in comm_derived if c in our_cols]
    our_nan_in = [c for c in comm_derived if c in our_cols and final[c].isna().all()]
    our_ok = [c for c in comm_derived if c in our_cols and not final[c].isna().all()]
    still_missing_comm = sorted(set(comm_derived) - set(our_present))

    # Check which of total_missing have comm_name equivalents
    from analysis_factors.factor_mapping import ALL_MAPPINGS
    our_to_comm = {m.our_name: m.comm_name for m in ALL_MAPPINGS if m.our_name}
    missing_with_comm = [(c, our_to_comm.get(c, "?")) for c in sorted(total_missing)]

    # Print report
    print("\n" + "=" * 70)
    print("  商业因子在我方实现 — 结果报告")
    print("=" * 70)
    print(f"  日期:             {DATE}")
    print(f"  商业CSV:          {Path(closest_file).name}")
    print(f"  商业因子总数:     {len(comm_derived)}")
    print(f"  ─────────────────────────────────────────")
    print(f"  我方已覆盖:       {len(our_ok)} + {len(our_nan_in)} NaN = {len(our_present)}")
    print(f"  仍缺失:           {len(still_missing_comm)}")
    print(f"  我方总列数:       {len(our_cols)}")
    print(f"  总耗时:           {elapsed:.0f}s ({elapsed/60:.1f}min)")
    print(f"  Errors:           {len(factor_result.errors) if hasattr(factor_result, 'errors') else 0}")

    if still_missing_comm:
        print(f"\n  仍缺失的因子 ({len(still_missing_comm)}):")
        for c in still_missing_comm[:25]:
            print(f"    {c}")
        if len(still_missing_comm) > 25:
            print(f"    ... 还有 {len(still_missing_comm) - 25} 个")

    if our_nan_in:
        print(f"\n  我方有列但全NaN ({len(our_nan_in)}):")
        for c in sorted(our_nan_in)[:15]:
            print(f"    {c}")
        if len(our_nan_in) > 15:
            print(f"    ... 还有 {len(our_nan_in) - 15} 个")

    if missing_with_comm:
        print(f"\n  完全未计算的因子 ({len(missing_with_comm)}):")
        for oname, cname in missing_with_comm[:10]:
            print(f"    our={oname:30s}  comm={cname}")
        if len(missing_with_comm) > 10:
            print(f"    ... 还有 {len(missing_with_comm) - 10} 个")


if __name__ == "__main__":
    main()
