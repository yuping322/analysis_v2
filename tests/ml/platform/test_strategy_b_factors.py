"""Factor computation parity tests for strategy_b factors.

Each test verifies that the migrated platform factor computes the exact same
values as the original inline computation in scripts/strategy_b/compute_factors.py.

Reference implementations (old_*) mirror the exact computation logic from the
original script — including ddof choices for rolling std.
"""

from __future__ import annotations

import numpy as np
import inspect
import pandas as pd
import pytest

from analysis_v2.ml.platform.components.factors.strategy_b_factors import (
    factor_corr_c10_amt20,
    factor_val_pb_amt_corr,
    factor_xa_qvix500_mom10_amt_corr,
    factor_val_pb_corr_only,
    factor_corr_c10_only,
    factor_corr_c10_vol60,
    factor_llr_low_corr_amt,
    factor_v34a_simple,
    STRATEGY_B_FACTORS,
)


def _factor_kwargs(fn, all_panels):
    """Return only the kwargs that the given factor function actually accepts."""
    sig = inspect.signature(fn)
    return {k: all_panels[k] for k in sig.parameters if k in all_panels}


# ═══════════════════════════════════════════════════════════════════════
#  Reference helpers — exact copies from old scripts/strategy_b/compute_factors.py
# ═══════════════════════════════════════════════════════════════════════


def old_cross_zscore(p: pd.DataFrame) -> pd.DataFrame:
    return p.subtract(p.mean(axis=1), axis=0).div(
        p.std(axis=1).replace(0, np.nan), axis=0
    )


def old_cross_rank(p: pd.DataFrame) -> pd.DataFrame:
    return p.rank(axis=1, pct=True, na_option="keep")


def old_negate(p: pd.DataFrame) -> pd.DataFrame:
    return -p


def old_factor_corr_c10_amt20(close, volume, amount) -> pd.DataFrame:
    # analysis_v2.factors.cross_section_ops.rolling_corr 修复了
    # a.T.rolling(w).corr(b.T).T 不算逐 symbol 滚动相关性的 bug
    # (见 tests/test_edge_case_20260724.py::TestRollingCorrBehavior)，
    # 这里的参考实现同步改为正确算法，保持与 production 平价。
    ts_corr = close.rolling(10).corr(volume)
    ts_amt_std = np.log(amount + 1).T.rolling(20).std().T
    val = old_cross_zscore(old_negate(ts_corr)) + old_cross_zscore(
        old_negate(ts_amt_std)
    )
    return old_cross_rank(val).fillna(0.5)


def old_factor_val_pb_amt_corr(close, volume, amount, pb) -> pd.DataFrame:
    # analysis_v2.factors.cross_section_ops.rolling_corr 修复了
    # a.T.rolling(w).corr(b.T).T 不算逐 symbol 滚动相关性的 bug
    # (见 tests/test_edge_case_20260724.py::TestRollingCorrBehavior)，
    # 这里的参考实现同步改为正确算法，保持与 production 平价。
    ts_corr = close.rolling(10).corr(volume)
    ts_amt_std = np.log(amount + 1).T.rolling(20).std().T
    val = (
        old_cross_zscore(old_negate(pb))
        + old_cross_zscore(old_negate(ts_amt_std))
        + old_cross_zscore(old_negate(ts_corr))
    )
    return old_cross_rank(val).fillna(0.5)


def old_factor_xa_qvix500_mom10_amt_corr(
    close, volume, amount, close_index
) -> pd.DataFrame:
    ret = close_index.pct_change().fillna(0)
    rv20 = ret.rolling(20).std(ddof=0) * np.sqrt(252)
    rv20 = rv20.reindex(close.index).ffill()
    ts_mom = close - close.shift(10)
    qvix_term = ts_mom.mul(-rv20, axis=0)
    # analysis_v2.factors.cross_section_ops.rolling_corr 修复了
    # a.T.rolling(w).corr(b.T).T 不算逐 symbol 滚动相关性的 bug
    # (见 tests/test_edge_case_20260724.py::TestRollingCorrBehavior)，
    # 这里的参考实现同步改为正确算法，保持与 production 平价。
    ts_corr = close.rolling(10).corr(volume)
    ts_amt_std = np.log(amount + 1).T.rolling(20).std().T
    val = (
        old_cross_zscore(qvix_term)
        + old_cross_zscore(old_negate(ts_amt_std))
        + old_cross_zscore(old_negate(ts_corr))
    )
    return old_cross_rank(val).fillna(0.5)


def old_factor_val_pb_corr_only(close, volume, pb) -> pd.DataFrame:
    # analysis_v2.factors.cross_section_ops.rolling_corr 修复了
    # a.T.rolling(w).corr(b.T).T 不算逐 symbol 滚动相关性的 bug
    # (见 tests/test_edge_case_20260724.py::TestRollingCorrBehavior)，
    # 这里的参考实现同步改为正确算法，保持与 production 平价。
    ts_corr = close.rolling(10).corr(volume)
    val = old_cross_zscore(old_negate(pb)) + old_cross_zscore(old_negate(ts_corr))
    return old_cross_rank(val).fillna(0.5)


def old_factor_corr_c10_only(close, volume) -> pd.DataFrame:
    # analysis_v2.factors.cross_section_ops.rolling_corr 修复了
    # a.T.rolling(w).corr(b.T).T 不算逐 symbol 滚动相关性的 bug
    # (见 tests/test_edge_case_20260724.py::TestRollingCorrBehavior)，
    # 这里的参考实现同步改为正确算法，保持与 production 平价。
    ts_corr = close.rolling(10).corr(volume)
    val = old_cross_zscore(old_negate(ts_corr))
    return old_cross_rank(val).fillna(0.5)


def old_factor_corr_c10_vol60(close, volume) -> pd.DataFrame:
    # analysis_v2.factors.cross_section_ops.rolling_corr 修复了
    # a.T.rolling(w).corr(b.T).T 不算逐 symbol 滚动相关性的 bug
    # (见 tests/test_edge_case_20260724.py::TestRollingCorrBehavior)，
    # 这里的参考实现同步改为正确算法，保持与 production 平价。
    ts_corr = close.rolling(10).corr(volume)
    ts_vol_std = np.log(volume + 1).T.rolling(60).std().T
    val = old_cross_zscore(old_negate(ts_corr)) + old_cross_zscore(
        old_negate(ts_vol_std)
    )
    return old_cross_rank(val).fillna(0.5)


def old_factor_llr_low_corr_amt(close, volume, amount) -> pd.DataFrame:
    ts_mean = close.T.rolling(60).mean().T
    ts_std = close.T.rolling(60).std(ddof=0).T
    ts_z = (close - ts_mean) / ts_std.replace(0, np.nan)
    # analysis_v2.factors.cross_section_ops.rolling_corr 修复了
    # a.T.rolling(w).corr(b.T).T 不算逐 symbol 滚动相关性的 bug
    # (见 tests/test_edge_case_20260724.py::TestRollingCorrBehavior)，
    # 这里的参考实现同步改为正确算法，保持与 production 平价。
    ts_corr = close.rolling(10).corr(volume)
    ts_amt_std = np.log(amount + 1).T.rolling(20).std().T
    val = (
        old_cross_zscore(old_negate(ts_z))
        + old_cross_zscore(old_negate(ts_corr))
        + old_cross_zscore(old_negate(ts_amt_std))
    )
    return old_cross_rank(val).fillna(0.5)


def old_ind_neutralize(factor: pd.DataFrame, industry_df: pd.DataFrame) -> pd.DataFrame:
    ind_map = dict(
        zip(
            industry_df["symbol"].str.lower(),
            industry_df["industry_code"],
            strict=False,
        )
    )
    result = factor.copy() * np.nan
    for date, row in factor.iterrows():
        valid = row.dropna()
        if len(valid) < 50:
            result.loc[date] = row
            continue
        symbols = valid.index
        ind_codes = [ind_map.get(s, "OTHER") for s in symbols]
        unique_inds = sorted(set(ind_codes))
        if len(unique_inds) <= 1:
            result.loc[date, symbols] = valid.values
            continue
        Y = valid.values
        dummies = pd.get_dummies(ind_codes).drop(
            columns=[unique_inds[0]], errors="ignore"
        )
        X = dummies.values.astype(float)
        try:
            beta = np.linalg.lstsq(X, Y, rcond=None)[0]
            resid = Y - X @ beta
            result.loc[date, symbols] = resid
        except np.linalg.LinAlgError:
            result.loc[date, symbols] = valid.values
    return result


def old_factor_v34a_simple(
    close,
    volume,
    amount,
    high,
    low,
    circ_mv,
    turnover_rate_f,
    large_net_inflow,
    industry_df=None,
) -> pd.DataFrame:
    # analysis_v2.factors.cross_section_ops.rolling_corr 修复了
    # a.T.rolling(w).corr(b.T).T 不算逐 symbol 滚动相关性的 bug
    # (见 tests/test_edge_case_20260724.py::TestRollingCorrBehavior)，
    # 这里的参考实现同步改为正确算法，保持与 production 平价。
    ts_corr = close.rolling(10).corr(volume)
    narrow = ((high - low) / close).T.rolling(20).mean().T
    ts_mean = close.T.rolling(60).mean().T
    ts_std = close.T.rolling(60).std(ddof=0).T
    llr = (close - ts_mean) / ts_std.replace(0, np.nan)
    comp_a = (
        old_cross_zscore(old_negate(ts_corr)) * 0.40
        + old_cross_zscore(old_negate(narrow)) * 0.30
        + old_cross_zscore(old_negate(llr)) * 0.30
    )
    val = (
        old_cross_zscore(comp_a) * 0.55
        + old_cross_zscore(old_negate(circ_mv)) * 0.15
        + old_cross_zscore(old_negate(turnover_rate_f)) * 0.15
        + old_cross_zscore(old_negate(large_net_inflow)) * 0.15
    )
    raw = old_cross_rank(val).fillna(0.5)
    if industry_df is not None and not industry_df.empty:
        raw = old_ind_neutralize(raw, industry_df)
        raw = raw.fillna(0.5)
    return raw


# ═══════════════════════════════════════════════════════════════════════
#  Test: every factor matches its reference implementation
# ═══════════════════════════════════════════════════════════════════════

RTOL = 1e-10  # Floating-point tolerance — should be near-exact


@pytest.fixture(scope="module")
def panels(
    close_panel,
    volume_panel,
    amount_panel,
    high_panel,
    low_panel,
    pb_panel,
    circ_mv_panel,
    turnover_panel,
    large_net_inflow_panel,
    industry_df,
    close_index_panel,
) -> dict:
    return {
        "close": close_panel,
        "volume": volume_panel,
        "amount": amount_panel,
        "high": high_panel,
        "low": low_panel,
        "pb": pb_panel,
        "circ_mv": circ_mv_panel,
        "turnover_rate_f": turnover_panel,
        "large_net_inflow": large_net_inflow_panel,
        "industry_df": industry_df,
        "close_index": close_index_panel,
    }


@pytest.mark.parametrize("factor_name", sorted(STRATEGY_B_FACTORS.keys()))
def test_factor_against_reference(factor_name: str, panels: dict):
    """Each platform factor matches its old-code reference to 1e-10.

    Runs both old and new implementations on identical synthetic data, then compares
    the full (date × symbol) panels elementwise.
    """
    p = panels

    # ── Old reference computation ────────────────────────────────────
    OLD_FN = {
        "corr_c10_amt20": lambda: old_factor_corr_c10_amt20(
            p["close"], p["volume"], p["amount"]
        ),
        "val_pb_amt_corr": lambda: old_factor_val_pb_amt_corr(
            p["close"], p["volume"], p["amount"], p["pb"]
        ),
        "xa_qvix500_mom10_amt_corr": lambda: old_factor_xa_qvix500_mom10_amt_corr(
            p["close"], p["volume"], p["amount"], p["close_index"]
        ),
        "val_pb_corr_only": lambda: old_factor_val_pb_corr_only(
            p["close"], p["volume"], p["pb"]
        ),
        "corr_c10_only": lambda: old_factor_corr_c10_only(p["close"], p["volume"]),
        "corr_c10_vol60": lambda: old_factor_corr_c10_vol60(p["close"], p["volume"]),
        "llr_low_corr_amt": lambda: old_factor_llr_low_corr_amt(
            p["close"], p["volume"], p["amount"]
        ),
        "v34a_simple": lambda: old_factor_v34a_simple(
            p["close"],
            p["volume"],
            p["amount"],
            p["high"],
            p["low"],
            p["circ_mv"],
            p["turnover_rate_f"],
            p["large_net_inflow"],
            industry_df=p["industry_df"],
        ),
    }
    old_result = OLD_FN[factor_name]()

    # ── New platform computation ─────────────────────────────────────
    NEW_FN = {
        "corr_c10_amt20": lambda: factor_corr_c10_amt20(
            p["close"], p["volume"], p["amount"]
        ),
        "val_pb_amt_corr": lambda: factor_val_pb_amt_corr(
            p["close"], p["volume"], p["amount"], p["pb"]
        ),
        "xa_qvix500_mom10_amt_corr": lambda: factor_xa_qvix500_mom10_amt_corr(
            p["close"], p["volume"], p["amount"], p["close_index"]
        ),
        "val_pb_corr_only": lambda: factor_val_pb_corr_only(
            p["close"], p["volume"], p["pb"]
        ),
        "corr_c10_only": lambda: factor_corr_c10_only(p["close"], p["volume"]),
        "corr_c10_vol60": lambda: factor_corr_c10_vol60(p["close"], p["volume"]),
        "llr_low_corr_amt": lambda: factor_llr_low_corr_amt(
            p["close"], p["volume"], p["amount"]
        ),
        "v34a_simple": lambda: factor_v34a_simple(
            p["close"],
            p["volume"],
            p["amount"],
            p["high"],
            p["low"],
            p["circ_mv"],
            p["turnover_rate_f"],
            p["large_net_inflow"],
            industry_df=p["industry_df"],
        ),
    }
    new_result = NEW_FN[factor_name]()

    # ── Assertion ────────────────────────────────────────────────────
    assert old_result.shape == new_result.shape, (
        f"Shape mismatch: old={old_result.shape} new={new_result.shape}"
    )
    assert old_result.index.equals(new_result.index), "Index mismatch"
    assert old_result.columns.equals(new_result.columns), "Columns mismatch"

    # Elementwise comparison with tolerance
    diff = (old_result - new_result).abs().max().max()
    assert diff < RTOL, (
        f"Factor '{factor_name}' max diff = {diff:.2e} exceeds rtol={RTOL:.0e}\n"
        f"  old_result: mean={old_result.mean().mean():.6f}, "
        f"nan={old_result.isna().sum().sum()}\n"
        f"  new_result: mean={new_result.mean().mean():.6f}, "
        f"nan={new_result.isna().sum().sum()}"
    )


# ═══════════════════════════════════════════════════════════════════════
#  Additional consistency checks
# ═══════════════════════════════════════════════════════════════════════


def test_factor_registry_keys_match_defined_functions():
    """STRATEGY_B_FACTORS contains all 8 expected keys."""
    expected = {
        "corr_c10_amt20",
        "val_pb_amt_corr",
        "xa_qvix500_mom10_amt_corr",
        "val_pb_corr_only",
        "corr_c10_only",
        "corr_c10_vol60",
        "llr_low_corr_amt",
        "v34a_simple",
    }
    assert set(STRATEGY_B_FACTORS.keys()) == expected, (
        f"Registry keys mismatch: expected {expected}, got {set(STRATEGY_B_FACTORS.keys())}"
    )


def test_factor_panel_deps_complete(panels: dict):
    """FACTOR_PANEL_DEPS keys match STRATEGY_B_FACTORS keys, and every
    required panel is present in the test fixture."""
    from analysis_v2.factors.strategy_b import (
        FACTOR_PANEL_DEPS,
    )

    assert set(k for k in FACTOR_PANEL_DEPS if not k.endswith("_cached")) == set(
        STRATEGY_B_FACTORS.keys()
    ), (
        "FACTOR_PANEL_DEPS keys (excluding _cached variants) don't match STRATEGY_B_FACTORS keys"
    )
    # Verify all panels exist for a representative factor
    for fname in STRATEGY_B_FACTORS:
        for dep in FACTOR_PANEL_DEPS[fname]:
            assert dep in panels, (
                f"Factor '{fname}' requires panel '{dep}' but it's not in test fixtures"
            )


def test_factor_output_range(panels: dict):
    """All 8 factors produce values in [0, 1] (percentile ranks)."""
    for fname in STRATEGY_B_FACTORS:
        fn = STRATEGY_B_FACTORS[fname]
        kwargs = _factor_kwargs(fn, panels)
        result = fn(**kwargs)
        min_val = result.min().min()
        max_val = result.max().max()
        assert min_val >= -0.01, f"Factor '{fname}' min={min_val:.4f} < 0"
        assert max_val <= 1.01, f"Factor '{fname}' max={max_val:.4f} > 1"
        # Most values should be between 0 and 1 (some NaNs are fine)
        valid = result.dropna(how="all")
        nan_frac = result.isna().sum().sum() / result.size if result.size > 0 else 0
        assert nan_frac < 0.5, f"Factor '{fname}' {nan_frac:.1%} NaN values"
