"""Shared fixtures for ml/platform tests.

Provides mock panel data with controlled correlation structure:
- factor_col_1  → positively correlated with future_return_1d
- factor_col_2  → negatively correlated with future_return_1d
- factor_col_3  → near-zero correlation (noise)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from analysis_v2.ml.platform.protocols.context import Context, PanelMeta


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_panel(
    n_symbols: int = 6,
    n_days: int = 120,
    seed: int = 42,
) -> pd.DataFrame:
    """Return a MultiIndex (date × symbol) DataFrame with controlled columns.

    Columns
    -------
    factor_col_1 : ∼ 0.5*z + 0.5*e1  (z is shared latent return)
    factor_col_2 : ∼ -0.5*z + 0.5*e2
    factor_col_3 : ∼ e3  (pure noise)
    future_return_1d : ∼ 0.2*z + 0.05*e_ret
    market_cap : random log-uniform
    close : cumulative 1 + daily_return
    """
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    symbols = [chr(ord("A") + i) for i in range(n_symbols)]
    idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])

    z = rng.randn(n_days * n_symbols)                             # latent signal
    e1 = rng.randn(n_days * n_symbols) * 0.1
    e2 = rng.randn(n_days * n_symbols) * 0.1
    e3 = rng.randn(n_days * n_symbols)
    e_ret = rng.randn(n_days * n_symbols) * 0.03

    factor_col_1 = 0.5 * z + 0.5 * e1
    factor_col_2 = -0.5 * z + 0.5 * e2
    factor_col_3 = e3
    future_return_1d = 0.2 * z + e_ret

    # market_cap: log-uniform between 1e9 and 1e11
    market_cap = np.exp(rng.uniform(np.log(1e9), np.log(1e11), n_days * n_symbols))

    # close: start at 100, cumulate daily returns
    daily_ret = 0.1 * z.reshape(n_days, n_symbols) + rng.randn(n_days, n_symbols) * 0.02
    cum_ret = np.cumprod(1 + daily_ret, axis=0) * 100
    close = cum_ret.ravel()

    df = pd.DataFrame(
        {
            "factor_col_1": factor_col_1,
            "factor_col_2": factor_col_2,
            "factor_col_3": factor_col_3,
            "future_return_1d": future_return_1d,
            "market_cap": market_cap,
            "close": close,
        },
        index=idx,
    )
    return df


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def panel_data() -> dict[str, pd.DataFrame]:
    """Full panel dict ready to slice into fixture variants."""
    fp = _make_panel()
    return {"full": fp}


@pytest.fixture
def mock_factor_panel() -> pd.DataFrame:
    """MultiIndex (date × symbol) with all factor columns (6 symbols)."""
    return _make_panel()


@pytest.fixture
def mock_returns_panel(mock_factor_panel: pd.DataFrame) -> pd.DataFrame:
    """Subset with only future_return_1d."""
    return mock_factor_panel[["future_return_1d"]]


@pytest.fixture
def mock_close_panel(mock_factor_panel: pd.DataFrame) -> pd.DataFrame:
    """Subset with only close."""
    return mock_factor_panel[["close"]]


@pytest.fixture
def pipeline_context(
    mock_factor_panel: pd.DataFrame,
    mock_returns_panel: pd.DataFrame,
    mock_close_panel: pd.DataFrame,
) -> Context:
    """Pre-built Context with all three panels + metadata."""
    ctx = Context(run_id="test_alpha_lab")
    ctx = ctx.with_panel("factor_panel", mock_factor_panel, frequency="1d")
    ctx = ctx.with_panel("returns_panel", mock_returns_panel, frequency="1d")
    ctx = ctx.with_panel("close_panel", mock_close_panel, frequency="1d")
    ctx.metadata["output_dir"] = "/tmp/test_alpha_lab"
    return ctx


@pytest.fixture(autouse=True)
def clear_registry() -> None:
    """Auto-clean the component registry before each test."""
    from analysis_v2.ml.platform import registry
    registry.clear()
