"""Small in-memory contracts for the ETF domain hand-off framework."""

from datetime import date
import json

import numpy as np
import pandas as pd
import pytest

from analysis_v2.domain.etf import (
    DecisionContext,
    ETFInstrument,
    PortfolioState,
    create_strategy,
    export_run_manifest,
    list_strategies,
)
from analysis_v2.domain.etf.adapters import (
    ETFExecutionPlanner,
    InMemoryInstrumentRepository,
    InMemoryMarketDataProvider,
)
from analysis_v2.domain.etf.registry import ETFStrategyRegistry
from analysis_v2.domain.etf.strategies import MomentumRotationStrategy


def _fixture() -> tuple[
    InMemoryInstrumentRepository,
    InMemoryMarketDataProvider,
    DecisionContext,
    PortfolioState,
]:
    symbols = ("510300.SH", "159915.SZ", "512100.SH", "511880.SH", "000300.SH")
    records = [
        ETFInstrument(
            symbol=symbol,
            name=symbol,
            exchange="XSHG" if symbol.endswith("SH") else "XSHE",
            listing_date=date(2010, 1, 1),
            delisting_date=None,
            fund_type="ETF",
            asset_class="cash" if symbol == "511880.SH" else "equity",
            sleeve="defensive" if symbol == "511880.SH" else "broad",
            category="cash" if symbol == "511880.SH" else "broad",
            tracking_index=None,
            exposure_key=symbol,
        )
        for symbol in symbols
    ]
    repo = InMemoryInstrumentRepository(records)
    dates = pd.bdate_range("2023-01-01", "2024-04-30")
    rng = np.random.default_rng(7)
    close = pd.DataFrame(
        np.exp(np.cumsum(rng.normal(0, 0.01, (len(dates), len(symbols))), axis=0)),
        index=dates,
        columns=symbols,
    )
    close["511880.SH"] = 1.0
    panels = {
        "close": close,
        "high": close * 1.01,
        "low": close * 0.99,
        "amount": close * 1e8,
        "nav": close * 1.02,
    }
    provider = InMemoryMarketDataProvider(panels)
    context = DecisionContext(
        run_id="contract",
        as_of=dates[-1],
        decision_time=dates[-1],
        execution_time=dates[-1] + pd.Timedelta(days=1),
        mode="backtest",
    )
    state = PortfolioState(
        as_of=dates[-2],
        nav=1_000_000,
        cash=1_000_000,
        current_weights=pd.Series(dtype=float),
    )
    return repo, provider, context, state


def test_builtin_strategies_run_complete_decision_lifecycle() -> None:
    repo, provider, context, state = _fixture()
    symbols = ("510300.SH", "159915.SZ", "512100.SH")

    for name, params in (
        ("etf_momentum_rotation", {"symbols": symbols}),
        ("etf_momentum_return", {"symbols": symbols}),
        (
            "etf_momentum_rsrs",
            {"symbols": symbols, "reference": "000300.SH", "rsrs_m": 60},
        ),
        ("etf_broad_bbi", {"symbols": symbols}),
        ("etf_industry_rotation", {"symbols": symbols}),
        ("etf_low_corr_epo", {"symbols": symbols, "correlation_lookback": 60}),
        ("etf_premium_discount", {"symbols": symbols, "max_premium": 0.03}),
    ):
        strategy = create_strategy(
            name,
            instrument_repository=repo,
            market_data_provider=provider,
            execution_planner=ETFExecutionPlanner(),
            **params,
        )
        target = strategy.decide(context, state)
        assert target.decision_hash
        assert target.weights.ge(0).all()
        assert float(target.weights.sum()) <= 1.0 + 1e-9
        plan = strategy.execution_planner.plan(
            context,
            target,
            state,
            provider.load(
                context,
                strategy.required_data(
                    context,
                    strategy.universe_provider().build(context, repository=repo),
                ),
            ),
        )
        assert plan.expected_turnover >= 0.0
        assert not strategy.validate()


def test_strategy_names_and_manifest_are_python_only(tmp_path) -> None:
    assert set(list_strategies()) == {
        "etf_broad_bbi",
        "etf_industry_rotation",
        "etf_low_corr_epo",
        "etf_momentum_return",
        "etf_momentum_rotation",
        "etf_momentum_rsrs",
        "etf_premium_discount",
    }
    repo, provider, _, _ = _fixture()
    strategy = create_strategy(
        "etf_momentum_rotation",
        instrument_repository=repo,
        market_data_provider=provider,
        execution_planner=ETFExecutionPlanner(),
        symbols=("510300.SH",),
    )
    path = export_run_manifest(
        strategy,
        start="2018-01-01",
        end="2025-12-31",
        output=tmp_path,
        strategy_params={"symbols": ["510300.SH"]},
        parameter_grid={"top_k": [1, 2]},
    )
    content = path.read_text(encoding="utf-8")
    manifest = json.loads(content)
    assert '"strategy_params"' in content
    assert '"runner_contract"' in content
    assert manifest["strategy"]["name"] == "etf_momentum_rotation"
    assert manifest["parameter_grid"] == {"top_k": [1, 2]}
    explicit = export_run_manifest(
        strategy,
        start="2018-01-01",
        end="2018-12-31",
        output=tmp_path / "explicit.json",
    )
    assert explicit.name == "explicit.json"
    assert explicit.exists()


def test_registry_rejects_unknown_and_duplicate_names() -> None:
    registry = ETFStrategyRegistry()
    with pytest.raises(TypeError, match="BaseETFStrategy"):
        registry.register(object)  # type: ignore[arg-type]
    registry.register(MomentumRotationStrategy)
    with pytest.raises(KeyError, match="unknown ETF strategy"):
        registry.get("missing")
    duplicate = type("DuplicateMomentum", (MomentumRotationStrategy,), {})
    with pytest.raises(ValueError, match="duplicate"):
        registry.register(duplicate)
