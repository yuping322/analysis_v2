"""Phase 2: Export our parquet factors to CSV format matching commercial data."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

FACTOR_NAMES = [
    # MA/EMA
    "ma_5", "ma_10", "ma_20", "ma_60", "ma_120",
    "ema_5", "ema_12", "ema_26",
    # ROC
    "roc_6", "roc_12", "roc_20", "roc_60", "roc_120",
    # BIAS
    "bias_5", "bias_10", "bias_20", "bias_60",
    # CCI
    "cci_10", "cci_15", "cci_20", "cci_88",
    # ATR
    "atr_6", "atr_14", "atr_norm",
    # Volume SMAs
    "vol_5", "vol_10", "vol_20", "vol_60", "vol_120", "vol_240",
    "vroc_6", "vroc_12", "vstd_10", "vstd_20",
    # Price
    "price_1m", "price_3m", "price_1y", "rank_1m",
    # Statistics
    "sharpe_ratio_20", "sharpe_ratio_60", "sharpe_ratio_120",
    "variance_20", "variance_60", "variance_120",
    "skewness_20", "skewness_60", "skewness_120",
    "kurtosis_20", "kurtosis_60", "kurtosis_120",
    # MACD
    "macd_dif", "macd_dea", "macd_hist",
    # Value
    "market_cap", "circulating_market_cap",
    "natural_log_of_market_cap", "cube_of_size",
    # Market data
    "bear_power", "bull_power", "money_flow_20",
    "fifty_two_week_close_rank", "cumulative_range",
    "historical_sigma", "momentum",
    # Volume (extra)
    "volume_1m", "average_share_turnover_annual",
    "share_turnover_monthly",
    # Turnover
    "turnover_volatility",
]

COMM_CSV = PROJECT_ROOT / "data_cache/ml_data/factors/2024/factors_20240604.csv"
PARQUET_DIR = PROJECT_ROOT / "data_cache/factors/2024/2024-06-04"
PARQUET_FILE = PARQUET_DIR / "factors.parquet"
TEMP_CSV = PROJECT_ROOT / "data_cache/ml_data/factors/2024/factors_20240604_ours.csv"

def main():
    print("=" * 60)
    print("Step 1: Read commercial CSV to get symbol list")
    print("=" * 60)
    comm = pd.read_csv(COMM_CSV)
    symbols = sorted(comm["instrument"].unique())
    print(f"  Symbols in commercial CSV: {len(symbols)}")

    print("\n" + "=" * 60)
    print("Step 2: Read our parquet factors")
    print("=" * 60)
    ours = pd.read_parquet(PARQUET_FILE)
    print(f"  Parquet shape: {ours.shape}")
    print(f"  Parquet columns: {list(ours.columns)}")

    available = [f for f in FACTOR_NAMES if f in ours.columns]
    missing = [f for f in FACTOR_NAMES if f not in ours.columns]
    print(f"  Available factors: {len(available)}/{len(FACTOR_NAMES)}")
    if missing:
        print(f"  MISSING from parquet: {missing}")

    print("\n" + "=" * 60)
    print("Step 3: Rename & build export CSV")
    print("=" * 60)

    out = ours[["date", "symbol"] + available].copy()
    out = out.rename(columns={"date": "trade_date", "symbol": "instrument"})
    out["trade_date"] = pd.to_datetime(out["trade_date"]).dt.strftime("%Y-%m-%d")

    out = out[out["trade_date"] == "2024-06-04"].copy()
    print(f"  Rows for 2024-06-04: {len(out)}")

    out["close"] = np.nan
    out["volume"] = np.nan
    out["is_suspended"] = 0
    out["is_st"] = 0
    out["risk_flag"] = 0
    out["future_return_1d"] = np.nan
    out["label"] = np.nan

    required_cols = [
        "trade_date", "instrument", "close", "volume",
        "is_suspended", "is_st", "risk_flag",
        "future_return_1d", "label",
    ]
    out = out[required_cols + available]

    out = out.sort_values(["trade_date", "instrument"])
    out.to_csv(TEMP_CSV, index=False, float_format="%.15g")
    print(f"\n  Saved to {TEMP_CSV}")
    print(f"  Shape: {out.shape}")
    print(f"  Columns: {list(out.columns)}")
    print("\nDone! Export complete.")


if __name__ == "__main__":
    main()
