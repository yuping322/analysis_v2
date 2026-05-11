"""
FactorHub Integration Demo — showcases all 6 integrated modules.
"""

import numpy as np
import pandas as pd

from analysis_v2 import (
    FactorGenerator,
    MomentumStrategy,
    calculate_industry_exposure,
    compute_formula,
    single_factor_backtest,
    validate_formula,
)


def sample_data():
    rng = np.random.default_rng(42)
    symbols = ["S0001", "S0002", "S0003", "S0004", "S0005"]
    dates = pd.bdate_range("2024-01-01", periods=100)
    records = []
    for sym in symbols:
        price = 100.0
        for d in dates:
            close = price * (1 + rng.normal(0.001, 0.02))
            high = close * (1 + abs(rng.normal(0, 0.01)))
            low = close * (1 - abs(rng.normal(0, 0.01)))
            o = low + rng.uniform(0, 1) * (high - low)
            vol = rng.integers(100000, 10000000)
            records.append(
                {
                    "date": d,
                    "symbol": sym,
                    "open": o,
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": vol,
                }
            )
    return pd.DataFrame(records).set_index(["date", "symbol"])


def demo_backtesting(ohlcv):
    df_panel = ohlcv.pivot_table(index="date", columns="symbol", values="close")
    momentum = df_panel.pct_change(5).rank(axis=1)
    result = single_factor_backtest(
        ohlcv, momentum, factor_name="momentum", n_quantiles=5
    )
    print(
        f"Backtest — total_return={result.total_return:.4f}, sharpe={result.sharpe_ratio:.2f}"
    )


def demo_formula(ohlcv):
    valid, errors, _ = validate_formula("SMA(CLOSE, 5)")
    assert valid, f"Validation failed: {errors}"
    values = compute_formula("SMA(CLOSE, 5)", ohlcv)
    print(f"Formula — SMA(5) computed, last={values.iloc[-1]:.4f}")


def demo_generator():
    gen = FactorGenerator()
    exprs = gen.generate_binary_combinations(
        ["close", "volume"], max_depth=2, max_combinations=5
    )
    print(f"Generator — {len(exprs)} expressions: {exprs}")


def demo_portfolio():
    positions = pd.DataFrame(
        {
            "stock": ["A", "B", "C"],
            "weight": [0.5, 0.3, 0.2],
            "industry": ["Tech", "Finance", "Tech"],
        }
    )
    exp = calculate_industry_exposure(positions)
    print(f"Portfolio — Tech exposure: {exp['Tech']:.2f}")


def demo_strategies():
    factor = pd.Series({"A": 0.1, "B": -0.05, "C": 0.03, "D": -0.02})
    s = MomentumStrategy(top_n=2)
    signals = s.generate_signals(factor)
    selected = [k for k, v in signals.items() if v == 1]
    print(f"Strategy — Momentum selected: {selected}")


if __name__ == "__main__":
    ohlcv = sample_data()
    demo_backtesting(ohlcv)
    demo_formula(ohlcv)
    demo_generator()
    demo_portfolio()
    demo_strategies()
    print("\nAll demos completed successfully.")
