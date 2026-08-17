"""Component and edge-case tests for ETF adapters."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from analysis_v2.domain.etf import (
    DecisionContext,
    ETFInstrument,
    ExecutionSpec,
    FeatureBundle,
    GateDecision,
    GateState,
    MarketDataBundle,
    MarketDataRequest,
    PortfolioState,
    RankingResult,
    TargetPortfolio,
    UniverseSpec,
)
from analysis_v2.domain.etf.adapters.features import (
    BBIDistanceFeature,
    CumulativeReturnFeature,
    PremiumDiscountFeature,
    R2MomentumFeature,
    StandardETFFeatureProvider,
    VolatilityFeature,
)
from analysis_v2.domain.etf.adapters.instruments import InMemoryInstrumentRepository
from analysis_v2.domain.etf.adapters.market_data import (
    InMemoryMarketDataProvider,
    ParquetETFMarketDataProvider,
)
from analysis_v2.domain.etf.adapters.portfolio import (
    EPOAllocator,
    ETFExecutionPlanner,
    EqualWeightAllocator,
    GateRiskOverlay,
    InverseVolAllocator,
    PeriodicRebalancePolicy,
    ScoreWeightAllocator,
    StopRiskOverlay,
)
from analysis_v2.domain.etf.adapters.signals import (
    AlwaysOnGate,
    CorrectedRSRSGate,
    LowCorrelationSelector,
    TopKSelector,
    WeightedFeatureRanker,
)
from analysis_v2.domain.etf.adapters.universe import (
    FixedETFUniverse,
    LiquidityRepresentativeSelector,
    StandardETFEligibility,
)


def _record(
    symbol: str,
    *,
    exposure: str | None = None,
    listing: date = date(2010, 1, 1),
    category: str = "broad",
) -> ETFInstrument:
    return ETFInstrument(
        symbol=symbol,
        name=symbol,
        exchange="XSHG" if symbol.endswith("SH") else "XSHE",
        listing_date=listing,
        delisting_date=None,
        fund_type="ETF",
        asset_class="equity",
        sleeve="industry" if category == "industry" else "broad",
        category=category,
        tracking_index=None,
        exposure_key=exposure or symbol,
    )


def _context(as_of: str = "2024-06-28") -> DecisionContext:
    timestamp = pd.Timestamp(as_of)
    return DecisionContext(
        run_id="adapter-test",
        as_of=timestamp,
        decision_time=timestamp,
        execution_time=timestamp + pd.Timedelta(days=1),
        mode="backtest",
    )


def _ranking(scores: dict[str, float]) -> RankingResult:
    values = pd.Series(scores, dtype=float)
    return RankingResult(
        scores=values,
        ranks=values.rank(ascending=False, method="first"),
        component_contributions=pd.DataFrame({"score": values}),
        eligible_mask=values.notna(),
    )


def _state(weights: dict[str, float] | None = None) -> PortfolioState:
    return PortfolioState(
        as_of=pd.Timestamp("2024-06-27"),
        nav=100_000.0,
        cash=100_000.0,
        current_weights=pd.Series(weights or {}, dtype=float),
    )


def test_instrument_repository_is_point_in_time_and_rejects_duplicates() -> None:
    repo = InMemoryInstrumentRepository([_record("A"), _record("B")])
    assert repo.get("A", pd.Timestamp("2024-01-01")).symbol == "A"
    assert repo.get("A", pd.Timestamp("2000-01-01")) is None
    assert {item.symbol for item in repo.list(pd.Timestamp("2024-01-01"))} == {"A", "B"}
    with pytest.raises(ValueError, match="duplicate"):
        InMemoryInstrumentRepository([_record("A"), _record("A")])


def test_stable_value_objects_reject_invalid_contracts() -> None:
    with pytest.raises(ValueError, match="decision_time"):
        DecisionContext(
            run_id="bad",
            as_of=pd.Timestamp("2024-01-02"),
            decision_time=pd.Timestamp("2024-01-03"),
            execution_time=pd.Timestamp("2024-01-02"),
        )
    with pytest.raises(ValueError, match="start"):
        MarketDataRequest(
            symbols=("A",),
            fields=("close",),
            start=pd.Timestamp("2024-01-02"),
            end=pd.Timestamp("2024-01-01"),
        )
    with pytest.raises(ValueError, match="max_participation"):
        ExecutionSpec(max_participation=1.5)
    with pytest.raises(ValueError, match="cash_weight"):
        TargetPortfolio(
            pd.Timestamp("2024-01-01"),
            pd.Series({"A": 0.5}),
            0.0,
            pd.Series({"A": 1.0}),
            "bad",
        )


def test_market_data_cutoff_and_parquet_adapter(tmp_path) -> None:
    dates = pd.bdate_range("2024-06-24", periods=3)
    close = pd.DataFrame({"A": [1.0, 2.0, 3.0]}, index=dates)
    provider = InMemoryMarketDataProvider({"close": close})
    context = _context("2024-06-26")
    request = MarketDataRequest(
        symbols=("A",),
        fields=("close",),
        start=dates[0],
        end=dates[-1] + pd.Timedelta(days=1),
    )
    with pytest.raises(ValueError, match="decision cutoff"):
        provider.load(context, request)

    parquet = pd.DataFrame(
        {
            "date": dates,
            "etf_code": ["A", "A", "B"],
            "close": [1.0, 2.0, 3.0],
            "amount": [10.0, 20.0, 30.0],
        }
    )
    parquet.to_parquet(tmp_path / "bars.parquet")
    bundle = ParquetETFMarketDataProvider(tmp_path).load(
        _context("2024-06-26"),
        MarketDataRequest(
            symbols=("A", "B"),
            fields=("close", "amount", "open"),
            start=dates[0],
            end=dates[1],
        ),
    )
    assert bundle.panels["close"].loc[dates[1], "A"] == 2.0
    assert "open" not in bundle.panels
    assert bundle.source_map["amount"] == str(tmp_path)


def test_universe_eligibility_and_representative_selection() -> None:
    records = [_record("A", exposure="X"), _record("B", exposure="X"), _record("C")]
    repo = InMemoryInstrumentRepository(records)
    context = _context()
    dates = pd.bdate_range("2024-06-03", periods=20)
    close = pd.DataFrame(1.0, index=dates, columns=["A", "B", "C"])
    amount = pd.DataFrame({"A": 10.0, "B": 100.0, "C": 1.0}, index=dates)
    data = MarketDataBundle(
        panels={"close": close, "amount": amount},
        availability=close.notna(),
    )
    spec = UniverseSpec(
        name="clones",
        include_symbols=("A", "B", "C"),
        dedup_key="none",
        min_adv_amount=50.0,
        required_history=5,
    )
    universe = FixedETFUniverse(spec).build(context, repository=repo)
    capped = FixedETFUniverse(
        UniverseSpec(
            name="capped",
            include_symbols=("A", "B", "C"),
            dedup_key="exposure_key",
            max_per_exposure=2,
            min_listing_days=0,
        )
    ).build(context, repository=repo)
    assert set(capped.eligible_symbols) == {"A", "B", "C"}
    chosen = LiquidityRepresentativeSelector(lookback=5).choose_representatives(
        context, universe, data
    )
    assert chosen.exposure_to_symbol["X"] == "B"
    volume_only = MarketDataBundle(
        panels={"close": close, "volume": amount / close},
        availability=close.notna(),
    )
    chosen_from_volume = LiquidityRepresentativeSelector(
        lookback=5
    ).choose_representatives(context, universe, volume_only)
    assert chosen_from_volume.exposure_to_symbol["X"] == "B"
    assert LiquidityRepresentativeSelector().required_fields() == {
        "close",
        "amount",
        "volume",
    }
    eligible = StandardETFEligibility(spec).apply(context, chosen, data)
    assert eligible.eligible_symbols == ("B",)

    tracked = _record("T")
    tracked = ETFInstrument(
        **{**tracked.__dict__, "tracking_index": "IDX", "metadata": {"aum": 100.0}}
    )
    tracked_data = MarketDataBundle(
        panels={
            "close": pd.DataFrame({"T": [1.0, 1.0]}, index=dates[:2]),
            "nav": pd.DataFrame({"T": [1.0, 1.0]}, index=dates[:2]),
        },
        availability=pd.DataFrame(),
    )
    strict_spec = UniverseSpec(
        name="strict",
        include_symbols=("T",),
        min_listing_days=0,
        required_history=2,
        require_tracking_index=True,
        min_aum=50.0,
        max_abs_premium=0.1,
        min_adv_amount=0.0,
    )
    strict_universe = FixedETFUniverse(strict_spec).build(
        context, repository=InMemoryInstrumentRepository([tracked])
    )
    assert StandardETFEligibility(strict_spec).apply(
        context, strict_universe, tracked_data
    ).eligible_symbols == ("T",)

    missing_amount = MarketDataBundle(
        panels={"close": close}, availability=close.notna()
    )
    excluded = StandardETFEligibility(spec).apply(context, universe, missing_amount)
    assert set(excluded.eligible_symbols) == set()
    assert set(excluded.exclusions["reason_code"]) == {"missing_liquidity"}


def test_stop_overlay_moves_freed_weight_to_cash_after_trailing_stop() -> None:
    context = _context()
    records = [_record("A"), _record("B"), _record("CASH")]
    universe = FixedETFUniverse(
        UniverseSpec(
            name="risk-test",
            include_symbols=("A", "B"),
            min_listing_days=0,
            dedup_key="none",
        )
    ).build(context, repository=InMemoryInstrumentRepository(records))
    data = MarketDataBundle(
        panels={
            "close": pd.DataFrame(
                {"A": [101.0], "B": [100.0], "CASH": [1.0]},
                index=[context.as_of],
            )
        },
        availability=pd.DataFrame(),
    )
    state = PortfolioState(
        as_of=context.as_of - pd.Timedelta(days=1),
        nav=100_000.0,
        cash=0.0,
        current_weights=pd.Series({"A": 0.5, "B": 0.5}),
        entry_prices={"A": 100.0, "B": 100.0},
        high_water_prices={"A": 120.0, "B": 100.0},
    )
    neutral_gate = GateDecision(
        state=GateState.NEUTRAL,
        exposure_scale=0.5,
        eligible_mask=None,
        effective_at=context.as_of,
    )

    decision = StopRiskOverlay(
        cash_symbol="CASH",
        hard_stop_pct=None,
        trailing_activation=0.03,
        trailing_distance=0.02,
        portfolio_drawdown_pct=None,
    ).apply(
        context,
        pd.Series({"A": 0.5, "B": 0.5}),
        universe,
        data,
        [neutral_gate],
        state,
    )

    assert decision.blocked_symbols == ("A",)
    assert decision.target_weights["A"] == 0.0
    assert decision.target_weights["B"] == pytest.approx(0.25)
    assert decision.target_weights["CASH"] == pytest.approx(0.75)
    assert decision.target_weights.sum() == pytest.approx(1.0)


def test_features_are_point_in_time_and_directionally_correct() -> None:
    dates = pd.bdate_range("2024-06-03", periods=8)
    close = pd.DataFrame(
        {
            "UP": np.arange(1.0, 9.0),
            "DOWN": np.arange(8.0, 0.0, -1.0),
            "FLAT": np.ones(8),
        },
        index=dates,
    )
    nav = pd.DataFrame(1.0, index=dates, columns=close.columns)
    trend_close = close.copy()
    close.loc[dates[-1], "UP"] = 0.95
    data = MarketDataBundle(
        panels={"close": close, "nav": nav}, availability=close.notna()
    )
    universe = FixedETFUniverse(
        UniverseSpec(
            name="features", include_symbols=tuple(close.columns), min_listing_days=0
        )
    ).build(
        _context(str(dates[-1].date())),
        repository=InMemoryInstrumentRepository([_record(c) for c in close.columns]),
    )
    context = _context(str(dates[-1].date()))
    trend_data = MarketDataBundle(
        panels={"close": trend_close, "nav": nav}, availability=trend_close.notna()
    )
    assert (
        R2MomentumFeature(5)
        .compute(context, universe, trend_data)
        .loc[context.as_of, "UP"]
        > 0
    )
    assert (
        R2MomentumFeature(5)
        .compute(context, universe, trend_data)
        .loc[context.as_of, "DOWN"]
        < 0
    )
    trailing = CumulativeReturnFeature(3).compute(context, universe, data)
    assert trailing.loc[context.as_of, "DOWN"] < 0
    assert (
        VolatilityFeature(3).compute(context, universe, data).loc[context.as_of, "FLAT"]
        == 0
    )
    assert BBIDistanceFeature((2, 3, 4, 5)).compute(context, universe, data).shape == (
        1,
        3,
    )

    premium = PremiumDiscountFeature().compute(context, universe, data)
    assert premium.loc[context.as_of, "UP"] < 0
    bundle = StandardETFFeatureProvider().compute(
        context, universe, data, [R2MomentumFeature(5), VolatilityFeature(3)]
    )
    assert set(bundle.values) == {"etf_r2_momentum", "volatility_3"}
    assert bundle.lineage["etf_r2_momentum"]["spec"]["version"] == "1"


def test_gates_rankers_and_selectors() -> None:
    records = [
        _record("A", category="industry"),
        _record("B", category="industry"),
        _record("C"),
    ]
    universe = FixedETFUniverse(
        UniverseSpec(
            name="signals", include_symbols=("A", "B", "C"), min_listing_days=0
        )
    ).build(_context(), repository=InMemoryInstrumentRepository(records))
    features = FeatureBundle(
        values={"score": pd.DataFrame([[0.9, 0.8, 0.7]], columns=["A", "B", "C"])},
        effective_at={"score": pd.Timestamp("2024-06-28")},
        valid_mask={},
    )
    on = AlwaysOnGate().evaluate(
        _context(), universe, MarketDataBundle({}, pd.DataFrame()), features, _state()
    )
    assert on.state == GateState.RISK_ON
    assert on.exposure_scale == 1.0
    ranker = WeightedFeatureRanker({"score": 1.0})
    ranked = ranker.rank(_context(), universe, features, [on])
    assert TopKSelector(top_k=2, max_per_category=1).select(
        _context(), universe, ranked
    ) == (
        "A",
        "C",
    )
    off = GateDecision(
        state=GateState.RISK_OFF,
        exposure_scale=0.0,
        eligible_mask=None,
        effective_at=pd.Timestamp("2024-06-28"),
    )
    assert ranker.rank(_context(), universe, features, [off]).scores.isna().all()
    missing = ranker.rank(
        _context(),
        universe,
        FeatureBundle(values={}, effective_at={}, valid_mask={}),
        [on],
    )
    assert missing.scores.isna().all()


def test_rsrs_and_low_correlation_selector() -> None:
    dates = pd.bdate_range("2023-01-01", periods=80)
    base = np.linspace(10.0, 20.0, len(dates))
    high = pd.DataFrame({"REF": base * 1.01}, index=dates)
    low = pd.DataFrame({"REF": base * 0.99}, index=dates)
    gate = CorrectedRSRSGate("REF", n=5, m=20)
    data = MarketDataBundle({"high": high, "low": low}, pd.DataFrame())
    universe = FixedETFUniverse(
        UniverseSpec(name="rsrs", include_symbols=("REF",), min_listing_days=0)
    ).build(
        _context(str(dates[-1].date())),
        repository=InMemoryInstrumentRepository([_record("REF")]),
    )
    decision = gate.evaluate(
        _context(str(dates[-1].date())),
        universe,
        data,
        FeatureBundle({}, {}, {}),
        _state(),
    )
    assert decision.state in set(GateState)
    assert 0.0 <= decision.exposure_scale <= 1.0
    missing_decision = gate.evaluate(
        _context(str(dates[-1].date())),
        universe,
        MarketDataBundle({}, pd.DataFrame()),
        FeatureBundle({}, {}, {}),
        _state(),
    )
    assert missing_decision.reason_codes == ("insufficient_rsrs_history",)

    rng = np.random.default_rng(42)
    independent = np.cumsum(rng.normal(0, 0.01, len(dates)))
    returns = pd.DataFrame(
        {"A": base / base[0], "B": base / base[0] * 1.01, "C": np.exp(independent)},
        index=dates,
    )
    provider = InMemoryMarketDataProvider({"close": returns})
    corr_universe = FixedETFUniverse(
        UniverseSpec(name="corr", include_symbols=("A", "B", "C"), min_listing_days=0)
    ).build(
        _context(str(dates[-1].date())),
        repository=InMemoryInstrumentRepository([_record(x) for x in returns.columns]),
    )
    selected = LowCorrelationSelector(
        market_data_provider=provider, top_k=2, lookback=50, correlation_cap=0.8
    ).select(
        _context(str(dates[-1].date())),
        corr_universe,
        _ranking({"A": 3.0, "B": 2.0, "C": 1.0}),
    )
    assert selected == ("A", "C")


def test_allocators_risk_rebalance_and_execution() -> None:
    dates = pd.bdate_range("2024-01-01", periods=80)
    close = pd.DataFrame(
        {
            "A": np.linspace(10, 20, len(dates)),
            "B": np.linspace(10, 10.5, len(dates)),
            "C": np.linspace(10, 30, len(dates)),
        },
        index=dates,
    )
    volume = pd.DataFrame(100_000.0, index=dates, columns=close.columns)
    data = MarketDataBundle(
        {"close": close, "open": close, "volume": volume}, pd.DataFrame()
    )
    ranking = _ranking({"A": 0.9, "B": 0.7, "C": 0.5})
    state = _state()
    equal = EqualWeightAllocator(exposure=0.8).allocate(
        _context(), ("A", "B"), ranking, data, state
    )
    assert equal.sum() == pytest.approx(0.8)
    score = ScoreWeightAllocator(power=2, exposure=0.8).allocate(
        _context(), ("A", "B"), ranking, data, state
    )
    assert score["A"] > score["B"]
    assert score.sum() == pytest.approx(0.8)
    inverse = InverseVolAllocator(lookback=30, max_weight=0.4).allocate(
        _context(), ("A", "B", "C"), ranking, data, state
    )
    assert inverse.max() <= 0.4 + 1e-9
    assert inverse.sum() <= 1.0 + 1e-9
    epo = EPOAllocator(lookback=30, max_weight=0.5).allocate(
        _context(), ("A", "B", "C"), ranking, data, state
    )
    assert epo.max() <= 0.5 + 1e-9
    assert np.isfinite(epo).all()

    risk = GateRiskOverlay(cash_symbol="CASH").apply(
        _context(),
        pd.Series({"A": 1.0}),
        universe=None,
        data=data,
        gates=[],
        state=state,
    )
    assert risk.target_weights["CASH"] == pytest.approx(0.0)
    off = GateDecision(GateState.RISK_OFF, 0.0, None, pd.Timestamp("2024-06-28"))
    risk_off = GateRiskOverlay(cash_symbol="CASH").apply(
        _context(), pd.Series({"A": 1.0}), None, data, [off], state
    )
    assert risk_off.target_weights["CASH"] == pytest.approx(1.0)
    stopped = StopRiskOverlay(cash_symbol="CASH", hard_stop_pct=0.05).apply(
        _context(),
        pd.Series({"A": 1.0}),
        None,
        MarketDataBundle({"close": pd.DataFrame({"A": [8.0]})}, pd.DataFrame()),
        [],
        PortfolioState(
            as_of=pd.Timestamp("2024-06-27"),
            nav=100_000.0,
            cash=100_000.0,
            current_weights=pd.Series({"A": 1.0}),
            entry_prices={"A": 10.0},
        ),
    )
    assert stopped.target_weights["CASH"] == pytest.approx(1.0)

    policy = PeriodicRebalancePolicy(frequency="weekly")
    assert policy.evaluate(
        _context(), pd.Series({"A": 0.0}), pd.Series({"A": 1.0}), ranking, state
    )[0]
    target = TargetPortfolio(
        pd.Timestamp("2024-06-29"), pd.Series({"A": 0.25}), 0.75, ranking.scores, "hash"
    )
    plan = ETFExecutionPlanner(
        ExecutionSpec(min_trade_value=1.0), lot_sizes={"A": 100}
    ).plan(_context(), target, _state(), data)
    assert plan.orders.loc[0, "quantity"] == 1_200
    assert plan.orders.loc[0, "side"] == "BUY"
    assert plan.expected_cost > 0
    empty_target = TargetPortfolio(
        pd.Timestamp("2024-06-29"),
        pd.Series(dtype=float),
        1.0,
        pd.Series(dtype=float),
        "empty",
    )
    empty_plan = ETFExecutionPlanner().plan(_context(), empty_target, _state(), data)
    assert list(empty_plan.orders.columns) == [
        "symbol",
        "side",
        "weight_delta",
        "target_weight",
        "reference_price",
        "quantity",
        "notional",
        "unfilled_notional",
        "estimated_cost",
        "execute_at",
    ]
