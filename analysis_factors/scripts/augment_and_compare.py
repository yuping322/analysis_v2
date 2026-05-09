"""Augment existing factor parquet files with commercial aliases and new factors,
then run comparison with commercial data for 1 month.

Usage:
    python3 analysis_factors/scripts/augment_and_compare.py
"""
import sys, os, logging, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger('augment')
logger.setLevel(logging.INFO)

import numpy as np
import pandas as pd

# ─── Configuration ────────────────────────────────────────────
COMM_DIR = Path("data_cache/ml_data/factors/2026")
OUR_DIR = Path("data_cache/factors/2026")
OUTPUT_DIR = Path("data_cache/factors/2026")

# 1 month: 2026-04 (all available dates)
TARGET_DATES = sorted([
    d.name for d in OUR_DIR.iterdir()
    if d.is_dir() and d.name >= "2026-04-01" and d.name <= "2026-05-31"
])

# ─── Alias mapping (from computer.py _ALIAS_MAP) ──────────────
ALIAS_MAP = {
    "vol_5": "VOL5", "vol_10": "VOL10", "vol_20": "VOL20",
    "vol_60": "VOL60", "vol_120": "VOL120", "vol_240": "VOL240",
    "davol_5": "DAVOL5", "davol_10": "DAVOL10", "davol_20": "DAVOL20",
    "vroc_6": "VROC6", "vroc_12": "VROC12",
    "vstd_10": "VSTD10", "vstd_20": "VSTD20",
    "vstd_6": "VSTD6",
    "vema_5": "VEMA5", "vema_10": "VEMA10", "vema_12": "VEMA12", "vema_26": "VEMA26",
    "vosc": "VOSC",
    "tvma_6": "TVMA6", "tvma_20": "TVMA20",
    "tvstd_6": "TVSTD6", "tvstd_20": "TVSTD20",
    "trix_5": "TRIX5", "trix_10": "TRIX10",
    "mass": "MASS", "psy": "PSY", "vr": "VR",
    "rank_1m": "Rank1M",
    "price_1m": "Price1M", "price_3m": "Price3M", "price_1y": "Price1Y",
    "variance_20": "Variance20", "variance_60": "Variance60", "variance_120": "Variance120",
    "skewness_20": "Skewness20", "skewness_60": "Skewness60", "skewness_120": "Skewness120",
    "kurtosis_20": "Kurtosis20", "kurtosis_60": "Kurtosis60", "kurtosis_120": "Kurtosis120",
    "sharpe_ratio_20": "sharpe_ratio_20",
    "sharpe_ratio_60": "sharpe_ratio_60",
    "sharpe_ratio_120": "sharpe_ratio_120",
    "bear_power": "bear_power", "bull_power": "bull_power",
    "boll_up_ratio": "boll_up_ratio", "boll_down_ratio": "boll_down_ratio",
    "bbic": "BBIC", "macdc": "MACDC",
    "emac_5": "EMAC5",
    "emac_10": "EMAC10", "emac_12": "EMAC12",
    "emac_20": "EMAC20", "emac_26": "EMAC26",
    "emac_60": "EMAC60", "emac_120": "EMAC120",
    "fifty_two_week_close_rank": "fifty_two_week_close_rank",
    "money_flow_20": "money_flow_20",
    "average_share_turnover_annual": "average_share_turnover_annual",
    "share_turnover_monthly": "share_turnover_monthly",
    "single_day_vpt": "single_day_VPT",
    "single_day_vpt_6": "single_day_VPT_6",
    "single_day_vpt_12": "single_day_VPT_12",
    "volume_1m": "Volume1M",
    "aroon_up_25": "arron_up_25",
    "aroon_down_25": "arron_down_25",
    "boll_up": "boll_up", "boll_down": "boll_down",
    "bias_5": "BIAS5", "bias_10": "BIAS10",
    "bias_20": "BIAS20", "bias_60": "BIAS60",
    "roc_6": "ROC6", "roc_12": "ROC12",
    "roc_20": "ROC20", "roc_60": "ROC60", "roc_120": "ROC120",
    "cci_10": "CCI10", "cci_15": "CCI15",
    "cci_20": "CCI20", "cci_88": "CCI88",
    "ar": "AR", "br": "BR", "arbr": "ARBR",
    "cr_20": "CR20",
    "plrc_6": "PLRC6", "plrc_12": "PLRC12", "plrc_24": "PLRC24",
    "mawvad": "MAWVAD",
    "vdea": "VDEA", "vdiff": "VDIFF", "vmacd": "VMACD",
    "wvad": "WVAD",
    "atr_norm": "atr_norm",
    "emac_5": "EMA5",
    "volatility_120": "volatility_120", "volatility_250": "volatility_250",
    "turnover_volatility": "turnover_volatility",
    "cumulative_range": "cumulative_range",
    "historical_sigma": "historical_sigma",
    "momentum": "momentum",
    "close": "close", "open": "open", "high": "high", "low": "low",
    "volume": "volume", "amount": "amount",
}

COMMERCIAL_ALIAS_MAP = {
    "earnings_to_price_ratio": "earnings_yield",
    "book_leverage": "leverage",
    "debt_to_assets": "debt_to_asset_ratio",
    "daily_standard_deviation": "historical_sigma",
    "equity_to_asset_ratio": "equity_ratio",
    "market_leverage": "MLEV",
    "net_profit_growth_rate": "earnings_growth",
    "operating_revenue_growth_rate": "revenue_growth",
    "sales_growth": "revenue_growth",
    "np_parent_company_owners_growth_rate": "np_parent_growth",
}

# Commercial-only factors that can be derived from existing columns
FINANCIAL_ALIAS_MAP = {
    "book_to_price_ratio": "book_to_price",
    "earnings_to_price_ratio": "earnings_yield",
    "profit_margin_ttm": "net_profit_margin_pct",
    "net_operate_cash_flow_to_operate_income": "ocf_to_op_profit",
    "liquidity": "liquidity_barra",
}

def load_ohlcv_history(date_str: str, symbols: list, lookback_days: int = 375):
    """Load OHLCV history from daily parquet files."""
    base = "data_cache/market_data/daily/stock_daily"
    start = (pd.Timestamp(date_str) - pd.Timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    all_parts = sorted(Path(base).glob("date=*"))
    frames = []
    for p in all_parts:
        dt = p.name.split("date=")[1]
        if start <= dt <= date_str:
            seg = pd.read_parquet(f"{p}/data.parquet")
            seg = seg[seg["symbol"].isin(symbols)] if symbols else seg
            if "adjust" in seg.columns:
                seg = seg[seg["adjust"] == "qfq"]
            if not seg.empty:
                frames.append(seg)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=["symbol", "date"], keep="last")
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    for col in ["date", "symbol", "open", "high", "low", "close", "volume", "amount", "turnover_rate"]:
        if col not in df.columns:
            df[col] = np.nan
    return df


def compute_new_factors(daily: pd.DataFrame, date_str: str) -> pd.DataFrame:
    """Compute new batch factors (MAC, ATR_raw) and return them for the target date."""
    result = pd.DataFrame({"date": date_str, "symbol": daily[daily["date"] == date_str]["symbol"].unique()})
    result = result.set_index("symbol")

    # MAC ratio: MA/close
    for w in [5, 10, 20, 60, 120]:
        ma_val = daily.groupby("symbol")["close"].transform(
            lambda x, ww=w: x.rolling(ww, min_periods=ww).mean()
        )
        target = daily["date"] == date_str
        result[f"MAC{w}"] = (ma_val[target] / daily.loc[target, "close"]).values

    # ATR raw (EMA-based, matching commercial)
    def _atr_raw_ema(group, window):
        h, l, c = group["high"], group["low"], group["close"]
        prev_c = c.shift(1)
        tr = pd.concat([
            (h - l).abs(), (h - prev_c).abs(), (l - prev_c).abs()
        ], axis=1).max(axis=1)
        return tr.ewm(alpha=1/window, adjust=False, min_periods=window).mean()
    for w, name in [(14, "ATR14_raw"), (6, "ATR6_raw")]:
        col = daily.groupby("symbol", group_keys=False).apply(
            lambda g, ww=w: _atr_raw_ema(g, ww), include_groups=False
        ).squeeze()
        target = daily["date"] == date_str
        result[name] = col[target].values

    # ATR (commercial: EMA-based, NOT SMA)
    for w, name in [(14, "ATR14"), (6, "ATR6")]:
        col = daily.groupby("symbol", group_keys=False).apply(
            lambda g, ww=w: _atr_raw_ema(g, ww), include_groups=False
        ).squeeze()
        target = daily["date"] == date_str
        result[name] = col[target].values

    result = result.reset_index()
    return result


def augment_factor_parquet(date_str: str) -> dict:
    """Augment a single date's factor parquet with aliases."""
    parquet_path = OUR_DIR / date_str / "factors.parquet"
    if not parquet_path.exists():
        return {"date": date_str, "status": "no_parquet"}

    df = pd.read_parquet(parquet_path)
    before_cols = set(df.columns)
    added = 0

    # 1. Apply alias mapping: copy our internal columns to commercial names
    for our_name, comm_name in ALIAS_MAP.items():
        if our_name in df.columns and comm_name not in df.columns:
            df[comm_name] = df[our_name]
            added += 1

    # 2. Apply financial alias mapping
    for our_name, comm_name in FINANCIAL_ALIAS_MAP.items():
        if our_name in df.columns and comm_name not in df.columns:
            df[comm_name] = df[our_name]
            added += 1

    # 3. Handle commercial aliases (e.g., earnings_to_price_ratio -> earnings_yield)
    for comm_name, our_name in COMMERCIAL_ALIAS_MAP.items():
        if our_name in df.columns and comm_name not in df.columns:
            df[comm_name] = df[our_name]
            added += 1

    # 4. Check if we need to compute MAC/ATR_raw (new factors not in parquet)
    missing_new = [c for c in ["MAC5", "MAC10", "MAC20", "MAC60", "MAC120",
                                 "ATR14_raw", "ATR6_raw", "ATR14", "ATR6"]
                   if c not in df.columns]
    if missing_new:
        try:
            symbols = df["symbol"].unique().tolist()
            daily = load_ohlcv_history(date_str, symbols)
            if not daily.empty:
                new_factors = compute_new_factors(daily, date_str)
                for col in new_factors.columns:
                    if col not in ("date", "symbol") and col not in df.columns:
                        # Merge on symbol
                        merge_map = new_factors.set_index("symbol")[col].to_dict()
                        df[col] = df["symbol"].map(merge_map)
                        added += 1
        except Exception as e:
            logger.warning(f"  Failed to compute new factors: {e}")

    # 5. Save augmented parquet
    df.to_parquet(parquet_path, index=False)
    after_cols = set(df.columns)

    return {
        "date": date_str,
        "status": "ok",
        "before_cols": len(before_cols),
        "after_cols": len(after_cols),
        "added": added,
        "new_cols": sorted(after_cols - before_cols),
    }


def compare_with_commercial(date_str: str) -> dict:
    """Compare our factor parquet with commercial CSV for a single date."""
    comm_path = COMM_DIR / f"factors_{date_str.replace('-', '')}.csv"
    our_path = OUR_DIR / date_str / "factors.parquet"

    if not comm_path.exists() or not our_path.exists():
        return {"date": date_str, "status": "missing_data"}

    comm = pd.read_csv(comm_path)
    comm["symbol"] = comm["instrument"].str.replace(".XSHE", ".SZ").str.replace(".XSHG", ".SH")
    our = pd.read_parquet(our_path)

    comm_cols = set(comm.columns) - {"instrument", "trade_date", "symbol", "is_suspended", "is_st", "risk_flag", "future_return_1d", "label"}
    our_cols = set(our.columns) - {"date", "symbol"}

    common_symbols = set(comm["symbol"]) & set(our["symbol"])
    matched_cols = comm_cols & our_cols

    comm_idx = comm.set_index("symbol")
    our_idx = our.set_index("symbol")

    # Per-factor comparison
    factor_results = {}
    for col in sorted(matched_cols):
        c_vals = comm_idx[col].replace([np.inf, -np.inf], np.nan).astype(float)
        o_vals = our_idx[col].replace([np.inf, -np.inf], np.nan).astype(float)
        valid = c_vals.notna() & o_vals.notna()
        n_valid = valid.sum()
        if n_valid < 10:
            continue

        c_v = c_vals[valid].values
        o_v = o_vals[valid].values

        max_abs = np.maximum(np.abs(c_v), np.abs(o_v)).clip(min=1e-12)
        rel_diff = np.abs(c_v - o_v) / max_abs

        match_1pct = (rel_diff <= 0.01).sum()
        match_5pct = (rel_diff <= 0.05).sum()
        corr = np.corrcoef(c_v, o_v)[0, 1] if n_valid >= 10 else 0

        factor_results[col] = {
            "n": int(n_valid),
            "match_1pct": float(match_1pct / n_valid),
            "match_5pct": float(match_5pct / n_valid),
            "corr": float(corr),
            "mean_rel_diff": float(rel_diff.mean()),
            "our_mean": float(o_v.mean()),
            "comm_mean": float(c_v.mean()),
        }

    return {
        "date": date_str,
        "status": "ok",
        "comm_factors": len(comm_cols),
        "our_factors": len(our_cols),
        "common_symbols": len(common_symbols),
        "matched_cols": len(matched_cols),
        "missing_from_our": sorted(comm_cols - our_cols),
        "factor_results": factor_results,
    }


def main():
    print("=" * 70)
    print("  Factor Augmentation & Comparison — 1 Month (April 2026)")
    print("=" * 70)

    # Phase 1: Augment all parquet files
    print(f"\n{'─'*70}")
    print("  Phase 1: Augmenting factor parquet files with commercial aliases")
    print(f"{'─'*70}")

    augment_results = []
    for date_str in TARGET_DATES:
        t0 = time.time()
        result = augment_factor_parquet(date_str)
        dt = time.time() - t0
        if result["status"] == "ok":
            print(f"  {date_str}: +{result['added']} cols ({result['before_cols']}→{result['after_cols']}) [{dt:.1f}s]")
        else:
            print(f"  {date_str}: {result['status']}")
        augment_results.append(result)

    total_added = sum(r.get("added", 0) for r in augment_results)
    print(f"\n  Total: {total_added} alias columns added across {len(TARGET_DATES)} dates")

    # Phase 2: Run comparison for each date
    print(f"\n{'─'*70}")
    print("  Phase 2: Comparing with commercial data")
    print(f"{'─'*70}")

    all_results = []
    for date_str in TARGET_DATES:
        t0 = time.time()
        result = compare_with_commercial(date_str)
        dt = time.time() - t0
        all_results.append(result)

        if result["status"] == "ok":
            fr = result["factor_results"]
            match_90 = sum(1 for v in fr.values() if v["match_1pct"] >= 0.9)
            match_50 = sum(1 for v in fr.values() if v["match_1pct"] >= 0.5)
            corr_95 = sum(1 for v in fr.values() if v["corr"] >= 0.95)
            missing = len(result["missing_from_our"])

            print(f"  {date_str}: {result['matched_cols']} matched, "
                  f"{match_90}≥90% 1pct, {corr_95} corr≥0.95, "
                  f"{missing} missing [{dt:.1f}s]")
        else:
            print(f"  {date_str}: {result['status']}")

    # Summary across all dates
    print(f"\n{'='*70}")
    print("  SUMMARY")
    print(f"{'='*70}")

    valid_results = [r for r in all_results if r["status"] == "ok"]
    if valid_results:
        # Aggregate factor-level stats across all dates
        all_factor_stats = {}
        for r in valid_results:
            for fname, stats in r.get("factor_results", {}).items():
                if fname not in all_factor_stats:
                    all_factor_stats[fname] = []
                all_factor_stats[fname].append(stats)

        # Grade each factor across dates
        print(f"\n  Factor Alignment Grades (across {len(valid_results)} dates)")
        print(f"  {'Factor':35s} {'AvgMatch':>9s} {'AvgCorr':>8s} {'Dates':>6s} {'Grade':>6s}")
        print(f"  {'─'*64}")

        grades = {"A": [], "B": [], "C": [], "D": [], "F": []}
        for fname in sorted(all_factor_stats.keys()):
            stats_list = all_factor_stats[fname]
            avg_match = np.mean([s["match_1pct"] for s in stats_list])
            avg_corr = np.mean([s["corr"] for s in stats_list if s["corr"] != 0])
            n_dates = len(stats_list)

            if avg_match >= 0.95 and avg_corr >= 0.99:
                grade = "A"
            elif avg_match >= 0.80 and avg_corr >= 0.95:
                grade = "B"
            elif avg_match >= 0.50:
                grade = "C"
            elif avg_match >= 0.10:
                grade = "D"
            else:
                grade = "F"

            grades[grade].append(fname)
            print(f"  {fname:35s} {avg_match:>8.1%} {avg_corr:>7.4f} {n_dates:>4d}  {grade:>5s}")

        print(f"\n  Grade Distribution:")
        for g in ["A", "B", "C", "D", "F"]:
            print(f"    {g}: {len(grades[g])} factors")

        # Missing factors summary
        all_missing = set()
        for r in valid_results:
            all_missing.update(r.get("missing_from_our", []))
        print(f"\n  Factors consistently missing from our output: {len(all_missing)}")
        if all_missing:
            for c in sorted(all_missing)[:30]:
                print(f"    {c}")

    # Save detailed report
    report = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dates_processed": len(valid_results),
        "augment_summary": {r["date"]: {"added": r.get("added", 0)} for r in augment_results},
        "factor_grades": {g: sorted(fs) for g, fs in grades.items()},
        "consistently_missing": sorted(all_missing) if valid_results else [],
    }
    report_path = "analysis_factors/comparison_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n  Detailed report saved to {report_path}")
    print(f"\n  Done!")


if __name__ == "__main__":
    main()
