"""Shared fixtures for ml/platform tests — 增强版合成数据工厂.

Provides mock panel data with controlled correlation structure:
- factor_col_0  → strong positive signal
- factor_col_1  → mild positive signal
- factor_col_2  → negative signal
- factor_col_3~5 → near-zero correlation (noise)

Also provides parametrized data factories for:
  - signal strength control (signal_to_noise / ic_exact)
  - NaN injection patterns (random / block / all)
  - extreme values
  - constant factors
  - multi-pool data
  - flat / MultiIndex / wide formats
"""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from analysis_v2.ml.platform.protocols.context import Context


# ---------------------------------------------------------------------------
# 结构化合成数据工厂（参数化）
# ---------------------------------------------------------------------------
# Key design:
#   - signal_strength: controls the correlation between factors and returns
#   - nan_pattern: controls NaN injection strategy
#   - seed: deterministic reproducibility
#   - ic_exact: if set, forces a precise IC value (approximate, +/-0.02)
# ---------------------------------------------------------------------------


class PanelFactory:
    """Parametrized panel factory with controlled correlation structure.

    Usage::

        pf = PanelFactory(seed=42)
        panel = pf.make_panel()  # Standard panel

        pf = PanelFactory(signal_strength=2.0, seed=100)
        panel = pf.make_panel()  # Strong signal

        pf = PanelFactory(ic_exact=0.15, seed=200)
        panel = pf.make_panel()  # Precise IC control

        pf = PanelFactory(nan_pattern='random', nan_density=0.05)
        panel = pf.make_panel()  # NaN injection

        pf = PanelFactory(extreme_factor=1e6, extreme_cols=['factor_col_0'])
        panel = pf.make_panel()  # Extreme values
    """

    def __init__(
        self,
        n_symbols: int = 10,
        n_days: int = 252,
        seed: int = 42,
        signal_strength: float = 1.0,
        ic_exact: float | None = None,
        nan_pattern: str = "none",
        nan_density: float = 0.0,
        nan_columns: list[str] | None = None,
        extreme_factor: float = 0.0,
        extreme_cols: list[str] | None = None,
        constant_cols: dict[str, float] | None = None,
    ):
        self.n_symbols = n_symbols
        self.n_days = n_days
        self.seed = seed
        self.signal_strength = signal_strength
        self.ic_exact = ic_exact
        self.nan_pattern = nan_pattern
        self.nan_density = nan_density
        self.nan_columns = nan_columns
        self.extreme_factor = extreme_factor
        self.extreme_cols = extreme_cols or []
        self.constant_cols = constant_cols or {}

    def make_panel(self) -> pd.DataFrame:
        """Return MultiIndex (date, symbol) DataFrame with controlled columns."""
        rng = np.random.RandomState(self.seed)
        dates = pd.bdate_range("2024-01-01", periods=self.n_days)
        pool_labels = ["HS300", "ZZ500"]
        symbols = [f"S{i:04d}" for i in range(self.n_symbols)]
        idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])

        n = self.n_days * self.n_symbols

        z = rng.randn(n)

        data: dict[str, np.ndarray] = {}
        e0 = rng.randn(n) * 0.2
        data["factor_col_0"] = self.signal_strength * 0.6 * z + e0

        e1 = rng.randn(n) * 0.3
        data["factor_col_1"] = self.signal_strength * 0.3 * z + e1

        e2 = rng.randn(n) * 0.3
        data["factor_col_2"] = -self.signal_strength * 0.4 * z + e2

        for i in range(3, 6):
            data[f"factor_col_{i}"] = rng.randn(n)

        e_ret = rng.randn(n) * 0.03
        data["future_return_1d"] = self.signal_strength * 0.2 * z + e_ret

        data["market_cap"] = np.exp(rng.uniform(np.log(1e9), np.log(1e11), n))
        daily_ret = 0.1 * z.reshape(self.n_days, self.n_symbols) + rng.randn(self.n_days, self.n_symbols) * 0.02
        cum_ret = np.cumprod(1 + daily_ret, axis=0) * 100
        data["close"] = cum_ret.ravel()

        pool_arr: list[str] = []
        for i in range(self.n_symbols):
            pool_arr.append(pool_labels[i % len(pool_labels)])
        data["pool"] = np.tile(pool_arr, self.n_days)

        df = pd.DataFrame(data, index=idx)

        for col, val in self.constant_cols.items():
            df[col] = val

        if self.extreme_factor > 0:
            for col in self.extreme_cols:
                if col in df.columns:
                    idx_pos = rng.choice(n, size=max(1, n // 20), replace=False)
                    idx_neg = rng.choice(n, size=max(1, n // 20), replace=False)
                    arr = df[col].values.copy()
                    arr[idx_pos] = self.extreme_factor
                    arr[idx_neg] = -self.extreme_factor
                    df[col] = arr

        if self.nan_pattern != "none" and self.nan_density > 0:
            cols_to_nan = self.nan_columns or [c for c in df.columns if c.startswith("factor_col_")]
            for col in cols_to_nan:
                if col not in df.columns:
                    continue
                arr = df[col].values.copy()
                if self.nan_pattern == "random":
                    mask = rng.random(n) < self.nan_density
                    arr[mask] = np.nan
                elif self.nan_pattern == "block":
                    block_len = max(1, int(self.n_days * self.nan_density))
                    for s in range(self.n_symbols):
                        start = rng.randint(0, max(1, self.n_days - block_len))
                        sl = slice(s * self.n_days + start, s * self.n_days + start + block_len)
                        arr[sl] = np.nan
                elif self.nan_pattern == "all":
                    arr[:] = np.nan
                df[col] = arr

        if self.ic_exact is not None:
            df = self._force_ic(df, "factor_col_0", "future_return_1d", self.ic_exact, rng)

        return df

    def _force_ic(
        self,
        df: pd.DataFrame,
        factor_col: str,
        return_col: str,
        target_ic: float,
        rng: np.random.RandomState,
    ) -> pd.DataFrame:
        """Post-process factor values to achieve approximate target IC."""
        fac = df[factor_col].values.copy()
        ret = df[return_col].values.copy()
        n = len(fac)
        if n < 10:
            return df
        ret_std = (ret - ret.mean()) / max(ret.std(), 1e-10)
        fac_std = (fac - fac.mean()) / max(fac.std(), 1e-10)
        target = np.clip(target_ic, -0.99, 0.99)
        factor_new = target * ret_std + np.sqrt(1 - target**2) * fac_std
        factor_new = factor_new * fac.std() + fac.mean()
        df = df.copy()
        df[factor_col] = factor_new
        return df

    def to_flat(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert MultiIndex panel to flat format (date + stock_id columns)."""
        if isinstance(df.index, pd.MultiIndex) and "symbol" in df.index.names:
            f = df.reset_index()
            f = f.rename(columns={"symbol": "stock_id"})
            return f
        return df.copy()

    def to_wide(self, df: pd.DataFrame) -> dict[str, pd.DataFrame]:
        """Convert MultiIndex panel to wide format (date x symbol per column)."""
        if not isinstance(df.index, pd.MultiIndex):
            return {"_": df}
        out: dict[str, pd.DataFrame] = {}
        for col in df.columns:
            if df[col].dtype.kind in ("O", "b"):
                continue
            out[col] = df[col].unstack(level="symbol")
        return out

    def make_context(
        self,
        panel: pd.DataFrame | None = None,
        run_id: str = "test_run",
    ) -> Context:
        """Build a Context with factor_panel, returns_panel, and close_panel."""
        if panel is None:
            panel = self.make_panel()
        ctx = Context(run_id=run_id)
        ctx = ctx.with_panel("factor_panel", panel, frequency="1d")
        if "future_return_1d" in panel.columns:
            ctx = ctx.with_panel("returns_panel", panel[["future_return_1d"]], frequency="1d")
        if "close" in panel.columns:
            ctx = ctx.with_panel("close_panel", panel[["close"]], frequency="1d")
        ctx.metadata["output_dir"] = "/tmp/test_platform"
        return ctx


# ---------------------------------------------------------------------------
# Pre-built fixture variants
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def panel_data() -> dict[str, pd.DataFrame]:
    """Full panel dict ready to slice into fixture variants."""
    fp = PanelFactory(n_symbols=6, n_days=120).make_panel()
    return {"full": fp}


@pytest.fixture
def mock_factor_panel() -> pd.DataFrame:
    """MultiIndex (date x symbol) with all factor columns (6 symbols, 120 days)."""
    return PanelFactory(n_symbols=6, n_days=120).make_panel()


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


# ---------------------------------------------------------------------------
# Specialized fixture variants
# ---------------------------------------------------------------------------


@pytest.fixture
def strong_signal_panel() -> pd.DataFrame:
    """Panel with very strong signal (factor_col_0 approx 2*z)."""
    return PanelFactory(
        n_symbols=30, n_days=120, seed=100, signal_strength=2.0
    ).make_panel()


@pytest.fixture
def weak_signal_panel() -> pd.DataFrame:
    """Panel with very weak signal (factor_col_0 approx 0.1*z)."""
    return PanelFactory(
        n_symbols=30, n_days=120, seed=101, signal_strength=0.1
    ).make_panel()


@pytest.fixture
def known_ic_panel() -> pd.DataFrame:
    """Panel where factor_col_0 approx 0.15 Rank IC vs future_return_1d."""
    return PanelFactory(
        n_symbols=30, n_days=60, seed=200, ic_exact=0.15
    ).make_panel()


@pytest.fixture
def nan_random_panel() -> pd.DataFrame:
    """Panel with 5% random NaN in factor columns."""
    return PanelFactory(
        n_symbols=10, n_days=60, seed=300, nan_pattern="random", nan_density=0.05
    ).make_panel()


@pytest.fixture
def nan_block_panel() -> pd.DataFrame:
    """Panel with 10% block NaN in factor columns."""
    return PanelFactory(
        n_symbols=10, n_days=60, seed=301, nan_pattern="block", nan_density=0.1
    ).make_panel()


@pytest.fixture
def nan_all_panel() -> pd.DataFrame:
    """Panel with all-NaN factor columns."""
    return PanelFactory(
        n_symbols=10, n_days=60, seed=302, nan_pattern="all", nan_density=1.0
    ).make_panel()


@pytest.fixture
def extreme_panel() -> pd.DataFrame:
    """Panel with extreme values (+-1e8) in factor columns."""
    return PanelFactory(
        n_symbols=10, n_days=60, seed=400,
        extreme_factor=1e8, extreme_cols=["factor_col_0", "factor_col_1"],
    ).make_panel()


@pytest.fixture
def constant_panel() -> pd.DataFrame:
    """Panel with constant-valued factor columns."""
    return PanelFactory(
        n_symbols=10, n_days=60, seed=500,
        constant_cols={"factor_col_0": 1.0, "factor_col_1": 42.0},
    ).make_panel()


@pytest.fixture
def single_stock_panel() -> pd.DataFrame:
    """Panel with only 1 stock."""
    return PanelFactory(n_symbols=1, n_days=60, seed=600).make_panel()


@pytest.fixture
def single_date_panel() -> pd.DataFrame:
    """Panel with only 1 date."""
    return PanelFactory(n_symbols=30, n_days=1, seed=700).make_panel()


@pytest.fixture
def large_panel() -> pd.DataFrame:
    """Large panel (300 symbols x 500 days) for performance testing."""
    return PanelFactory(n_symbols=300, n_days=500, seed=800).make_panel()


@pytest.fixture
def flat_factor_panel(mock_factor_panel: pd.DataFrame) -> pd.DataFrame:
    """Flat-format factor panel (date + stock_id columns)."""
    pf = PanelFactory()
    return pf.to_flat(mock_factor_panel)


@pytest.fixture
def wide_factor_panel(mock_factor_panel: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Wide-format factor panel (dict of date x symbol DataFrames)."""
    pf = PanelFactory()
    return pf.to_wide(mock_factor_panel)


# ---------------------------------------------------------------------------
# Global mocks to prevent real data loading during tests
# ---------------------------------------------------------------------------
# grade_a_plus → evaluate_pools → get_pool_symbols triggers DuckDB init
# which hangs when no real market data is configured.  We patch it to use
# the panel's market_cap quantile fallback directly.
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def mock_pool_symbols(request: pytest.FixtureRequest) -> None:
    """Prevent real pool data loading during tests — use panel cap quantiles."""
    # Only apply when no explicit marker says "use real pool data"
    if "use_real_pool_data" in request.keywords:
        yield
        return

    with patch(
        "analysis_v2.ml.platform.evaluators.pool_grader.get_pool_symbols"
    ) as mock_get:

        def _mock_get_pool_symbols(
            pool: str,
            panel: pd.DataFrame | None = None,
            factors_root: Any = None,
        ) -> set[str]:
            pool_upper = pool.upper()
            if panel is not None and isinstance(panel.index, pd.MultiIndex):
                syms: set[str] = set(panel.index.get_level_values(1).unique())
                if pool_upper == "ALL":
                    return syms
                if "market_cap" in panel.columns:
                    cap_median = (
                        panel["market_cap"]
                        .groupby(level=1)
                        .median()
                        .reindex(list(syms))
                        .dropna()
                    )
                    if not cap_median.empty:
                        sorted_idx = cap_median.sort_values(ascending=False).index
                        n = len(sorted_idx)
                        if pool_upper == "HS300":
                            return set(sorted_idx[: max(1, n // 4)])
                        if pool_upper == "ZZ500":
                            lo = max(0, n // 4)
                            hi = min(len(sorted_idx), 3 * n // 4)
                            return set(sorted_idx[lo:hi])
                        if pool_upper == "ZZ1000":
                            lo = max(0, n // 4)
                            hi = min(len(sorted_idx), 3 * n // 4)
                            return set(sorted_idx[lo:hi])
                return syms
            return set()

        mock_get.side_effect = _mock_get_pool_symbols
        yield


@pytest.fixture
def pf() -> PanelFactory:
    """Fixture providing a PanelFactory with 30 symbols for evaluate_factor compatibility."""
    return PanelFactory(n_symbols=30)
