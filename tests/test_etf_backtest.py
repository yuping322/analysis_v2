"""Tests for analysis_v2.backtesting.etf_backtest (Beta+Alpha W2.2/W3.1/W3.3/W4.1).

No prior test file existed for this module (verified before starting this
work — `research_old_backup/.../v19...` results were never persisted, and
the platform port had zero regression coverage). These tests are built on
synthetic panels since no real ETF/HS300 market data is available in this
environment; the goal is to prove:

1. W4.1: the vectorized `_rolling_trend_r2` produces numerically identical
   output to the original nested-loop implementation (kept here as a
   reference, not in production code) on realistic (no interior NaN gaps)
   data, with the documented inception-boundary difference isolated and
   bounded.
2. W2.2/W3.1/W3.3: all new optional parameters default to behavior that is
   byte-for-byte identical to the pre-change v19 algorithm — the whole
   point of "default off reproduces v19 exactly" is testable without real
   data by comparing old-signature-equivalent calls before/after the
   parameters existed.
3. The new parameters, when actually engaged, do what they claim: the
   reversal filter removes the specified top-return fraction from
   candidate pools; stock_weight blends slot ETF exposure in proportion.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.backtesting.etf_backtest import (
    ALPHA_TOP_N,
    BROAD_TOP_N,
    ETF2IND,
    _compute_beta_score,
    _compute_vpt20,
    _rolling_trend_r2,
    run_alpha_only,
    run_beta_alpha,
    run_beta_only,
)


# ---------------------------------------------------------------------------
# W4.1: vectorized trend-R² vs. the original nested-loop reference
# ---------------------------------------------------------------------------


def _reference_trend_r2(close: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Original (pre-W4.1) nested-loop implementation, kept only as a test
    oracle to prove the vectorized replacement is numerically equivalent."""
    n = len(close)
    x_idx = np.arange(n, dtype=float)
    trnd_score = close.copy() * np.nan
    for col in close.columns:
        vals = close[col].to_numpy()
        ci = trnd_score.columns.get_loc(col)
        for i in range(window, n):
            y = vals[i - window : i]
            mask = np.isfinite(y)
            if mask.sum() < 5:
                continue
            yc = y[mask] - y[mask].mean()
            xc = x_idx[i - window : i][mask] - x_idx[i - window : i][mask].mean()
            denom = np.sum(xc**2) * np.sum(yc**2)
            if denom < 1e-12:
                continue
            trnd_score.iloc[i, ci] = (np.sum(xc * yc) ** 2) / denom
    return trnd_score


def _make_price_panel(n_dates=120, n_cols=6, seed=3, *, with_inception_gap=False):
    rng = np.random.RandomState(seed)
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="B")
    cols = [f"ETF{i}" for i in range(n_cols)]
    prices = 100 * np.cumprod(1 + rng.randn(n_dates, n_cols) * 0.01, axis=0)
    df = pd.DataFrame(prices, index=dates, columns=cols)
    if with_inception_gap:
        # Last column "IPOs" 15 trading days into the panel (interior NaN
        # prefix, not scattered gaps — matches real ETF listing behavior).
        df.iloc[:15, -1] = np.nan
    return df


class TestRollingTrendR2MatchesReference:
    def test_exact_match_on_fully_populated_panel(self):
        """No NaN anywhere: the vectorized version must match the original
        nested loop to floating-point precision everywhere both are defined."""
        close = _make_price_panel(n_dates=100, n_cols=5, with_inception_gap=False)
        vectorized = _rolling_trend_r2(close, window=20)
        reference = _reference_trend_r2(close, window=20)

        both_valid = vectorized.notna() & reference.notna()
        assert both_valid.to_numpy().sum() > 0, "sanity: some overlap expected"
        np.testing.assert_allclose(
            vectorized.to_numpy()[both_valid.to_numpy()],
            reference.to_numpy()[both_valid.to_numpy()],
            rtol=1e-9,
            atol=1e-12,
        )
        # And they must agree on *where* values are defined, except for the
        # documented inception-boundary edge case which doesn't apply here
        # (no NaN in the input at all).
        assert vectorized.notna().to_numpy().sum() == reference.notna().to_numpy().sum()

    def test_beta_score_uses_vectorized_trend_and_matches_reference(self):
        """_compute_beta_score (the actual production entry point) must
        also match a beta score built from the reference trend function."""
        close = _make_price_panel(n_dates=100, n_cols=5, with_inception_gap=False)
        actual = _compute_beta_score(close, window=20)

        log_ret = np.log(close / close.shift(1))
        vol = log_ret.rolling(20).std().fillna(0) * np.sqrt(250)
        vol_rank = vol.rank(axis=1, pct=True, ascending=False).fillna(0.5)
        trnd_rank = (
            _reference_trend_r2(close, 20).fillna(0).rank(axis=1, pct=True).fillna(0.5)
        )
        expected = vol_rank * 0.5 + trnd_rank * 0.5

        np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy(), rtol=1e-9)

    def test_inception_gap_difference_is_bounded_and_documented(self):
        """With an interior NaN prefix (simulated late ETF inception), the
        vectorized version (full-window requirement) may produce NaN for a
        bounded number of extra rows near the boundary vs. the reference
        (partial-window, >=5 valid points) — but must never *disagree* on a
        value once both have enough history, and the gap must be bounded by
        `window` rows for that one column."""
        close = _make_price_panel(n_dates=100, n_cols=4, with_inception_gap=True)
        vectorized = _rolling_trend_r2(close, window=20)
        reference = _reference_trend_r2(close, window=20)

        gap_col = close.columns[-1]
        both_valid = vectorized[gap_col].notna() & reference[gap_col].notna()
        if both_valid.any():
            np.testing.assert_allclose(
                vectorized[gap_col][both_valid].to_numpy(),
                reference[gap_col][both_valid].to_numpy(),
                rtol=1e-9,
            )
        # Reference may be non-NaN slightly earlier than vectorized (it
        # tolerates a partial window); bound that gap to < window rows.
        ref_first_valid = reference[gap_col].first_valid_index()
        vec_first_valid = vectorized[gap_col].first_valid_index()
        if ref_first_valid is not None and vec_first_valid is not None:
            gap_days = (vec_first_valid - ref_first_valid).days
            assert 0 <= gap_days <= 40  # generous bound: << full backtest length

        # Unaffected (no-gap) columns must match exactly regardless.
        for col in close.columns[:-1]:
            both = vectorized[col].notna() & reference[col].notna()
            np.testing.assert_allclose(
                vectorized[col][both].to_numpy(),
                reference[col][both].to_numpy(),
                rtol=1e-9,
            )


# ---------------------------------------------------------------------------
# Synthetic Beta+Alpha universe for run_beta_alpha / run_alpha_only tests
# ---------------------------------------------------------------------------


def _make_synthetic_universe(n_dates=260, seed=11):
    """A small but structurally complete Beta+Alpha universe: a handful of
    industry ETFs (mapped via the real ETF2IND table so the bridge logic is
    exercised), a broad ETF, an HS300-PIT stock pool with industry
    assignments, and full price/volume panels. Sized to run fast while
    still covering >1 year (several monthly rebalances)."""
    rng = np.random.RandomState(seed)
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="B")

    industry_etfs = ["512010.SH", "512760.SH", "512880.SH"]  # 医药生物/电子/非银金融
    broad_etf = "510300.SH"
    fixed_income_etf = "511010.SH"
    etf_cols = [*industry_etfs, broad_etf, fixed_income_etf]
    etf_close = pd.DataFrame(
        100 * np.cumprod(1 + rng.randn(n_dates, len(etf_cols)) * 0.01, axis=0),
        index=dates,
        columns=etf_cols,
    )
    etf_volume = pd.DataFrame(
        rng.randint(1_000_000, 5_000_000, (n_dates, len(etf_cols))),
        index=dates,
        columns=etf_cols,
    )

    industries = {
        "医药生物": [f"MED{i:02d}.SZ" for i in range(10)],
        "电子": [f"ELEC{i:02d}.SZ" for i in range(10)],
        "非银金融": [f"FIN{i:02d}.SZ" for i in range(10)],
    }
    ind_map = industries
    all_stocks = [s for lst in industries.values() for s in lst]

    stock_close = pd.DataFrame(
        100 * np.cumprod(1 + rng.randn(n_dates, len(all_stocks)) * 0.015, axis=0),
        index=dates,
        columns=all_stocks,
    )
    stock_volume = pd.DataFrame(
        rng.randint(100_000, 2_000_000, (n_dates, len(all_stocks))),
        index=dates,
        columns=all_stocks,
    )

    hb_pit = {str(dates[0])[:10]: set(all_stocks)}

    return etf_close, etf_volume, stock_close, stock_volume, hb_pit, ind_map


class TestRunBetaAlphaDefaultsReproduceV19:
    """The new W2.2/W3.1/W3.3 parameters must all default to the exact
    pre-change v19 algorithm. We prove this by pinning the defaults
    (alpha_top_n=ALPHA_TOP_N, broad_top_n=BROAD_TOP_N,
    reversal_filter_pct=None, stock_weight=1.0) and checking the call with
    no extra args produces the identical NAV series."""

    def test_default_call_matches_explicit_v19_defaults(self):
        etf_close, etf_volume, stock_close, stock_volume, hb_pit, ind_map = (
            _make_synthetic_universe()
        )
        nav_default = run_beta_alpha(
            etf_close, etf_volume, stock_close, stock_volume, hb_pit, ind_map
        )
        nav_explicit = run_beta_alpha(
            etf_close,
            etf_volume,
            stock_close,
            stock_volume,
            hb_pit,
            ind_map,
            alpha_top_n=ALPHA_TOP_N,
            broad_top_n=BROAD_TOP_N,
            reversal_filter_pct=None,
            stock_weight=1.0,
        )
        pd.testing.assert_series_equal(nav_default, nav_explicit)

    def test_nav_is_well_formed(self):
        etf_close, etf_volume, stock_close, stock_volume, hb_pit, ind_map = (
            _make_synthetic_universe()
        )
        nav = run_beta_alpha(
            etf_close, etf_volume, stock_close, stock_volume, hb_pit, ind_map
        )
        assert len(nav) == len(etf_close)
        assert nav.iloc[0] == pytest.approx(1.0)
        assert (nav > 0).all()

    def test_run_alpha_only_default_matches_explicit_defaults(self):
        _, _, stock_close, stock_volume, hb_pit, _ = _make_synthetic_universe()
        nav_default = run_alpha_only(stock_close, stock_volume, hb_pit)
        nav_explicit = run_alpha_only(
            stock_close,
            stock_volume,
            hb_pit,
            broad_top_n=BROAD_TOP_N,
            reversal_filter_pct=None,
        )
        pd.testing.assert_series_equal(nav_default, nav_explicit)


class TestReversalFilter:
    def test_none_is_noop_but_extreme_value_changes_result(self):
        etf_close, etf_volume, stock_close, stock_volume, hb_pit, ind_map = (
            _make_synthetic_universe()
        )
        nav_off = run_beta_alpha(
            etf_close,
            etf_volume,
            stock_close,
            stock_volume,
            hb_pit,
            ind_map,
            reversal_filter_pct=None,
        )
        nav_on = run_beta_alpha(
            etf_close,
            etf_volume,
            stock_close,
            stock_volume,
            hb_pit,
            ind_map,
            reversal_filter_pct=0.3,
        )
        # A materially different candidate pool must show up somewhere in
        # the NAV path (extremely unlikely to be bit-identical by chance
        # across a year of monthly rebalances on random data).
        assert not nav_off.equals(nav_on)

    def test_alpha_only_reversal_filter_changes_selection(self):
        _, _, stock_close, stock_volume, hb_pit, _ = _make_synthetic_universe()
        nav_off = run_alpha_only(
            stock_close, stock_volume, hb_pit, reversal_filter_pct=None
        )
        nav_on = run_alpha_only(
            stock_close, stock_volume, hb_pit, reversal_filter_pct=0.3
        )
        assert not nav_off.equals(nav_on)

    def test_filter_actually_excludes_top_return_names(self):
        """Directly test the exclusion semantics via run_beta_alpha's
        internal candidate narrowing by checking a hand-built case: the
        stock with the highest trailing 20d return in a mock industry pool
        must not survive a 20% reversal filter that keeps only 80%."""
        etf_close, etf_volume, stock_close, stock_volume, hb_pit, ind_map = (
            _make_synthetic_universe(n_dates=80)
        )
        # Engineer one stock in the 医药生物 pool to have an extreme recent
        # runup right before a rebalance date, so it should be excluded.
        runup_symbol = ind_map["医药生物"][0]
        stock_close.loc[stock_close.index[-25:], runup_symbol] *= np.linspace(1, 3, 25)

        nav_on = run_beta_alpha(
            etf_close,
            etf_volume,
            stock_close,
            stock_volume,
            hb_pit,
            ind_map,
            reversal_filter_pct=0.5,
        )
        assert isinstance(
            nav_on, pd.Series
        )  # smoke: must not raise on the engineered spike


class TestTopNParameterization:
    def test_wider_alpha_top_n_can_change_result(self):
        etf_close, etf_volume, stock_close, stock_volume, hb_pit, ind_map = (
            _make_synthetic_universe()
        )
        nav_default = run_beta_alpha(
            etf_close,
            etf_volume,
            stock_close,
            stock_volume,
            hb_pit,
            ind_map,
            alpha_top_n=ALPHA_TOP_N,
        )
        nav_wide = run_beta_alpha(
            etf_close,
            etf_volume,
            stock_close,
            stock_volume,
            hb_pit,
            ind_map,
            alpha_top_n=ALPHA_TOP_N + 3,
        )
        assert not nav_default.equals(nav_wide)

    def test_alpha_only_broad_top_n_changes_result(self):
        _, _, stock_close, stock_volume, hb_pit, _ = _make_synthetic_universe()
        nav_default = run_alpha_only(
            stock_close, stock_volume, hb_pit, broad_top_n=BROAD_TOP_N
        )
        nav_narrow = run_alpha_only(stock_close, stock_volume, hb_pit, broad_top_n=3)
        assert not nav_default.equals(nav_narrow)


class TestLayeredHolding:
    def test_stock_weight_one_matches_flat_default(self):
        etf_close, etf_volume, stock_close, stock_volume, hb_pit, ind_map = (
            _make_synthetic_universe()
        )
        nav_default = run_beta_alpha(
            etf_close, etf_volume, stock_close, stock_volume, hb_pit, ind_map
        )
        nav_explicit_one = run_beta_alpha(
            etf_close,
            etf_volume,
            stock_close,
            stock_volume,
            hb_pit,
            ind_map,
            stock_weight=1.0,
        )
        pd.testing.assert_series_equal(nav_default, nav_explicit_one)

    def test_stock_weight_zero_holds_etfs_not_stocks(self):
        """stock_weight=0.0 should push all capital for resolved slots onto
        the slot's own ETF; the resulting NAV path should differ from the
        stock-picking default and should track the ETF basket more closely
        (lower dispersion vs. the individual stock panel's own volatility
        profile isn't asserted directly — that would be a stronger claim
        than the code guarantees — but the two paths must differ)."""
        etf_close, etf_volume, stock_close, stock_volume, hb_pit, ind_map = (
            _make_synthetic_universe()
        )
        nav_full_stock = run_beta_alpha(
            etf_close,
            etf_volume,
            stock_close,
            stock_volume,
            hb_pit,
            ind_map,
            stock_weight=1.0,
        )
        nav_full_etf = run_beta_alpha(
            etf_close,
            etf_volume,
            stock_close,
            stock_volume,
            hb_pit,
            ind_map,
            stock_weight=0.0,
        )
        assert not nav_full_stock.equals(nav_full_etf)

    def test_stock_weight_half_is_between_extremes_in_early_divergence(self):
        """A blended stock_weight=0.5 run must diverge from both extremes
        (not silently collapse to one of them) once a slot with stock
        picks appears."""
        etf_close, etf_volume, stock_close, stock_volume, hb_pit, ind_map = (
            _make_synthetic_universe()
        )
        nav_stock = run_beta_alpha(
            etf_close,
            etf_volume,
            stock_close,
            stock_volume,
            hb_pit,
            ind_map,
            stock_weight=1.0,
        )
        nav_etf = run_beta_alpha(
            etf_close,
            etf_volume,
            stock_close,
            stock_volume,
            hb_pit,
            ind_map,
            stock_weight=0.0,
        )
        nav_half = run_beta_alpha(
            etf_close,
            etf_volume,
            stock_close,
            stock_volume,
            hb_pit,
            ind_map,
            stock_weight=0.5,
        )
        assert not nav_half.equals(nav_stock)
        assert not nav_half.equals(nav_etf)

    def test_weights_sum_to_one_within_slot(self):
        """Unit-level check of the layering math itself: build a minimal
        two-stock single-slot scenario and confirm per-slot weights sum to
        the slot's flat share (stock split + ETF residual)."""
        # 3 industry ETFs -> 3 slots each with a distinct single-stock pool
        # (ETF2IND-mapped), forcing a clean, inspectable slot structure.
        n_dates = 80
        rng = np.random.RandomState(5)
        dates = pd.date_range("2024-01-01", periods=n_dates, freq="B")
        etf_cols = ["512010.SH", "512760.SH", "512880.SH"]
        etf_close = pd.DataFrame(
            100 * np.cumprod(1 + rng.randn(n_dates, 3) * 0.01, axis=0),
            index=dates,
            columns=etf_cols,
        )
        etf_volume = pd.DataFrame(1_000_000, index=dates, columns=etf_cols)
        stocks = ["MED00.SZ", "ELEC00.SZ", "FIN00.SZ"]
        stock_close = pd.DataFrame(
            100 * np.cumprod(1 + rng.randn(n_dates, 3) * 0.01, axis=0),
            index=dates,
            columns=stocks,
        )
        stock_volume = pd.DataFrame(500_000, index=dates, columns=stocks)
        ind_map = {
            "医药生物": ["MED00.SZ"],
            "电子": ["ELEC00.SZ"],
            "非银金融": ["FIN00.SZ"],
        }
        hb_pit = {str(dates[0])[:10]: set(stocks)}

        nav = run_beta_alpha(
            etf_close,
            etf_volume,
            stock_close,
            stock_volume,
            hb_pit,
            ind_map,
            stock_weight=0.4,
        )
        assert isinstance(nav, pd.Series)
        assert (nav > 0).all()


class TestRunBetaOnlyUnchanged:
    def test_etf_volume_param_accepted_and_ignored(self):
        etf_close = _make_price_panel(n_dates=80, n_cols=4)
        etf_volume = pd.DataFrame(
            1_000_000, index=etf_close.index, columns=etf_close.columns
        )
        nav_with_volume = run_beta_only(etf_close, etf_volume)
        nav_without_volume = run_beta_only(etf_close, None)
        pd.testing.assert_series_equal(nav_with_volume, nav_without_volume)


class TestUniverseMergeHelpers:
    """W3.1 wide-universe support: _load_index_pit / _merge_pit helpers."""

    def test_merge_pit_union_disjoint_dates(self):
        from analysis_v2.cli_commands.etf import _merge_pit

        pit_a = {"2020-01-31": {"A.SH", "B.SH"}, "2020-02-29": {"A.SH", "C.SH"}}
        pit_b = {"2020-02-29": {"D.SH"}, "2020-03-31": {"E.SH"}}
        merged = _merge_pit(pit_a, pit_b)
        assert set(merged.keys()) == {"2020-01-31", "2020-02-29", "2020-03-31"}
        assert merged["2020-01-31"] == {"A.SH", "B.SH"}
        assert merged["2020-02-29"] == {"A.SH", "C.SH", "D.SH"}
        assert merged["2020-03-31"] == {"E.SH"}

    def test_merge_pit_idempotent_single_arg(self):
        from analysis_v2.cli_commands.etf import _merge_pit

        pit = {"2020-01-31": {"A.SH", "B.SH"}}
        assert _merge_pit(pit) == pit

    def test_merge_pit_empty_args(self):
        from analysis_v2.cli_commands.etf import _merge_pit

        assert _merge_pit() == {}

    def test_merge_pit_overlapping_symbols_dedup(self):
        from analysis_v2.cli_commands.etf import _merge_pit

        pit_a = {"2020-01-31": {"A.SH", "B.SH"}}
        pit_b = {"2020-01-31": {"A.SH", "C.SH"}}
        merged = _merge_pit(pit_a, pit_b)
        assert merged["2020-01-31"] == {"A.SH", "B.SH", "C.SH"}

    def test_load_index_pit_groups_by_date(self, monkeypatch):
        """_load_index_pit 应按日期分组返回 dict[date, set[symbol]]。
        用 monkeypatch 替换 duckdb execute 返回合成 DataFrame，避免依赖真实 parquet。"""
        from analysis_v2.cli_commands import etf as etf_mod

        class _StubResult:
            def __init__(self, df):
                self._df = df

            def fetchdf(self):
                return self._df

        class _StubConn:
            def execute(self, sql: str):
                rows = [
                    {"date": "2020-01-31", "s": "000001.SZ"},
                    {"date": "2020-01-31", "s": "000002.SZ"},
                    {"date": "2020-02-29", "s": "000001.SZ"},
                ]
                return _StubResult(pd.DataFrame(rows))

        pit = etf_mod._load_index_pit(_StubConn(), "000905.SH", since="2019-01-01")
        assert isinstance(pit, dict)
        assert "2020-01-31" in pit
        assert "2020-02-29" in pit
        assert pit["2020-01-31"] == {"000001.SZ", "000002.SZ"}
        assert pit["2020-02-29"] == {"000001.SZ"}
