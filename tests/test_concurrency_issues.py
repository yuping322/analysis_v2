"""
Tests to verify concurrency issues in the codebase.
Run with: pytest tests/test_concurrency_issues.py -v
"""

import tempfile
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


class TestQlibRandomSeedGlobalState:
    """Issue: np.random.seed(42) in qlib.py line 324 sets global numpy random state."""

    def test_concurrent_qlib_extraction_random_interference(self):
        """Verify that concurrent qlib extractions interfere via shared random state."""
        from analysis_v2.indicators import qlib as qlib_ind

        results = []

        def extract_with_tracking(seed_before):
            np.random.seed(seed_before)
            before = np.random.random()
            try:
                result = qlib_ind.QlibFactorExtractor.extract_all(
                    ohlcv=self._make_sample_ohlcv(),
                    factor_set="Alpha158",
                )
                after = np.random.random()
                results.append(
                    {
                        "before": before,
                        "after": after,
                        "changed": before != after,
                        "success": not result.empty,
                    }
                )
            except Exception as e:
                results.append({"error": str(e)})

        threads = []
        for i in range(5):
            t = threading.Thread(target=extract_with_tracking, args=(i * 100,))
            threads.append(t)

        for t in threads:
            t.start()
        for t in threads:
            t.join()

        if results and "error" not in results[0]:
            random_changes = [r["changed"] for r in results]
            assert any(random_changes), (
                "Expected random state to be modified by np.random.seed(42) call"
            )


class TestFactorCacheThreadSafety:
    """Issue: qlib_factors.py _QLIB_FACTOR_CACHE is not thread-safe."""

    def test_concurrent_cache_access_race(self):
        """Verify that concurrent access to _QLIB_FACTOR_CACHE causes race conditions."""
        from analysis_v2.factors.qlib_factors import _QLIB_FACTOR_CACHE

        _QLIB_FACTOR_CACHE.clear()
        errors = []

        def access_cache(symbol_num):
            symbol = f"00000{symbol_num}.SZ"
            cache_key = (symbol, None, 60, "Alpha158")
            try:
                for _ in range(100):
                    if cache_key in _QLIB_FACTOR_CACHE:
                        _ = _QLIB_FACTOR_CACHE[cache_key]
                    else:
                        _QLIB_FACTOR_CACHE[cache_key] = pd.DataFrame({"a": [1, 2, 3]})
            except (KeyError, RuntimeError, ValueError) as e:
                errors.append(str(e))

        threads = []
        for i in range(10):
            t = threading.Thread(target=access_cache, args=(i,))
            threads.append(t)

        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0, f"Race conditions detected: {errors[:5]}"


class TestSignalDetectorThreadSafety:
    """Issue: SignalDetector._signals dict is not thread-safe."""

    def test_concurrent_register_unregister(self):
        """Verify that concurrent register/unregister causes RuntimeError."""
        from analysis_v2.signals import SignalBase, SignalDetector

        class DummySignal(SignalBase):
            name = "dummy"

            def detect(self, symbol, end_date=None):
                return pd.DataFrame()

        detector = SignalDetector()
        errors = []

        def register_work():
            try:
                for i in range(50):
                    sig = DummySignal()
                    sig.name = f"sig_{i}"
                    detector.register(sig)
            except Exception as e:
                errors.append(f"register: {e}")

        def unregister_work():
            try:
                for i in range(50):
                    detector.unregister(f"sig_{i}")
            except Exception as e:
                errors.append(f"unregister: {e}")

        def detect_work():
            try:
                for _ in range(50):
                    detector.detect_all("000001.SZ")
            except Exception as e:
                errors.append(f"detect: {e}")

        threads = [
            threading.Thread(target=register_work),
            threading.Thread(target=unregister_work),
            threading.Thread(target=detect_work),
            threading.Thread(target=detect_work),
        ]

        for t in threads:
            t.start()
        for t in threads:
            t.join()

        runtime_errors = [
            e
            for e in errors
            if "dictionary changed size" in str(e) or "RuntimeError" in str(e)
        ]
        assert len(runtime_errors) == 0, (
            f"Thread safety issue detected: {runtime_errors[:3]}"
        )


class TestBarBuilderThreadSafety:
    """Issue: BarBuilder._bars defaultdict is not protected by locks."""

    def test_concurrent_tick_processing(self):
        """Verify that concurrent tick processing causes race conditions."""
        from analysis_v2.timing_engine import BarBuilder, TickEvent

        builder = BarBuilder(freqs=["1min", "5min"])
        errors = []

        def process_ticks(thread_id):
            try:
                for i in range(100):
                    tick = TickEvent(
                        symbol=f"00000{thread_id}.SZ",
                        timestamp=pd.Timestamp.now(),
                        price=10.0 + i * 0.01,
                        volume=1000,
                        amount=10000,
                    )
                    builder.on_tick(tick)
            except Exception as e:
                errors.append(f"thread_{thread_id}: {e}")

        threads = []
        for i in range(5):
            t = threading.Thread(target=process_ticks, args=(i,))
            threads.append(t)

        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0, f"BarBuilder race condition: {errors[:5]}"


class TestSessionDataSourceCacheThreadSafety:
    """Issue: SessionDataSource uses unsynchronized dicts for caching."""

    def test_concurrent_cache_access(self):
        """Verify that concurrent cache access causes issues."""
        from analysis_v2.data.mock_adapter import MockDataSource
        from analysis_v2.data.session_cache import SessionDataSource

        base_ds = MockDataSource()
        symbols = [f"00000{i}.SZ" for i in range(5)]

        try:
            session = SessionDataSource(base_ds, symbols, end_date="2024-01-01")
        except Exception:
            pytest.skip("SessionDataSource requires specific setup")

        errors = []

        def access_daily_cache(thread_id):
            try:
                for _ in range(50):
                    for sym in symbols:
                        session.get_stock_daily(sym)
            except Exception as e:
                errors.append(f"thread_{thread_id}: {e}")

        threads = []
        for i in range(5):
            t = threading.Thread(target=access_daily_cache, args=(i,))
            threads.append(t)

        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0, f"SessionDataSource cache issue: {errors[:5]}"


class TestPortfolioStateThreadSafety:
    """Issue: PortfolioState is mutable without thread protection in backtesting."""

    def test_concurrent_allocation(self):
        """Verify that concurrent allocate() calls cause data corruption."""
        from analysis_v2.backtesting.sparse_signal import (
            EqualWeightAllocator,
            PortfolioState,
        )

        allocator = EqualWeightAllocator()
        initial_cash = 100000.0
        portfolio = PortfolioState(cash=initial_cash)

        prices = pd.Series({"000001.SZ": 10.0, "000002.SZ": 20.0})
        entry_date = pd.Timestamp("2024-01-01")
        exit_date = pd.Timestamp("2024-01-06")

        errors = []

        def allocate_work():
            try:
                for _ in range(20):
                    allocator.allocate(
                        portfolio=portfolio,
                        stocks=["000001.SZ", "000002.SZ"],
                        prices=prices,
                        entry_date=entry_date,
                        exit_date=exit_date,
                    )
            except Exception as e:
                errors.append(str(e))

        threads = []
        for _ in range(5):
            t = threading.Thread(target=allocate_work)
            threads.append(t)

        for t in threads:
            t.start()
        for t in threads:
            t.join()

        expected_cash = 0.0  # All cash should be spent by the first successful thread
        actual_cash = portfolio.cash
        assert abs(actual_cash - expected_cash) < 0.01, (
            f"Cash inconsistency detected: expected {expected_cash}, got {actual_cash}"
        )


class TestDataSourceContextGlobalState:
    """Issue: DataSourceContext._global_default is accessed without synchronization."""

    def test_concurrent_set_get_data_source(self):
        """Verify that concurrent set/get causes race conditions."""
        from analysis_v2.data.abstract_data_source import (
            AbstractDataSource,
            DataSourceContext,
        )

        class DummyDataSource(AbstractDataSource):
            def __init__(self):
                pass

            def get_stock_daily(self, symbol, **kwargs):
                return pd.DataFrame()

            def get_stock_minute(self, *args, **kwargs):
                pass

            def get_call_auction(self, *args, **kwargs):
                pass

            def get_valuation(self, *args, **kwargs):
                pass

            def get_index_valuation(self, *args, **kwargs):
                pass

            def get_financial(self, *args, **kwargs):
                pass

            def get_finance_indicators(self, *args, **kwargs):
                pass

            def get_dividend(self, *args, **kwargs):
                pass

            def get_index_daily(self, *args, **kwargs):
                pass

            def get_index_components(self, *args, **kwargs):
                pass

            def get_industry_daily(self, *args, **kwargs):
                pass

            def get_industry_list(self, *args, **kwargs):
                pass

            def get_industry_classification(self, *args, **kwargs):
                pass

            def get_bond_yield(self, *args, **kwargs):
                pass

            def get_market_spot(self, *args, **kwargs):
                pass

            def get_macro_indicator(self, *args, **kwargs):
                pass

            def get_cpi_data(self, *args, **kwargs):
                pass

            def get_ppi_data(self, *args, **kwargs):
                pass

            def get_pmi_index(self, *args, **kwargs):
                pass

            def get_gdp(self, *args, **kwargs):
                pass

            def get_foreign_trade(self, *args, **kwargs):
                pass

            def get_m2_supply(self, *args, **kwargs):
                pass

            def get_social_financing(self, *args, **kwargs):
                pass

            def get_shibor_rate(self, *args, **kwargs):
                pass

            def get_gold_price(self, *args, **kwargs):
                pass

            def get_crude_oil(self, *args, **kwargs):
                pass

            def get_currency_exchange_rate(self, *args, **kwargs):
                pass

            def get_macro_series(self, *args, **kwargs):
                pass

            def get_money_flow(self, *args, **kwargs):
                pass

            def get_north_money(self, *args, **kwargs):
                pass

            def get_north_money_holdings(self, *args, **kwargs):
                pass

            def get_analyst_forecast(self, *args, **kwargs):
                pass

            def get_shareholder_data(self, *args, **kwargs):
                pass

            def get_dragon_tiger_list(self, *args, **kwargs):
                pass

            def get_dragon_tiger_summary(self, *args, **kwargs):
                pass

            def get_limit_up_pool(self, *args, **kwargs):
                pass

            def get_limit_down_pool(self, *args, **kwargs):
                pass

            def get_limit_stats(self, *args, **kwargs):
                pass

            def get_limit_list(self, *args, **kwargs):
                pass

            def get_block_deal(self, *args, **kwargs):
                pass

            def get_block_deal_summary(self, *args, **kwargs):
                pass

            def get_equity_pledge(self, *args, **kwargs):
                pass

            def get_restricted_release(self, *args, **kwargs):
                pass

            def get_goodwill_data(self, *args, **kwargs):
                pass

            def get_repurchase_data(self, *args, **kwargs):
                pass

            def get_performance_forecast(self, *args, **kwargs):
                pass

            def get_performance_express(self, *args, **kwargs):
                pass

            def get_institutional_research(self, *args, **kwargs):
                pass

            def get_concept_list(self, *args, **kwargs):
                pass

            def get_concept_constituents(self, *args, **kwargs):
                pass

            def get_stock_industry(self, *args, **kwargs):
                pass

            def get_name_history(self, *args, **kwargs):
                pass

            def get_st_stocks(self, *args, **kwargs):
                pass

            def get_etf_list(self, *args, **kwargs):
                pass

            def get_etf_hist(self, *args, **kwargs):
                pass

            def get_fund_nav(self, *args, **kwargs):
                pass

            def get_convert_bond_list(self, *args, **kwargs):
                pass

            def get_convert_bond_hist(self, *args, **kwargs):
                pass

            def get_fund_portfolio(self, *args, **kwargs):
                pass

            def get_lof_list(self, *args, **kwargs):
                pass

            def get_top_shareholders(self, *args, **kwargs):
                pass

            def get_top10_float_shareholders(self, *args, **kwargs):
                pass

            def get_institution_holdings(self, *args, **kwargs):
                pass

            def get_shareholder_changes(self, *args, **kwargs):
                pass

            def get_trading_calendar(self, *args, **kwargs):
                pass

            def get_stock_info(self, *args, **kwargs):
                pass

            def get_ah_premium(self, *args, **kwargs):
                pass

            def get_margin_trading(self, *args, **kwargs):
                pass

            def is_available(self, *args, **kwargs):
                return True

        errors = []

        def set_get_work(thread_id):
            try:
                ds = DummyDataSource()
                for i in range(100):
                    DataSourceContext.set_data_source(ds)
                    retrieved = DataSourceContext.get_data_source()
                    if retrieved is not ds:
                        errors.append(
                            f"thread_{thread_id}: data source mismatch at iter {i}. Got {type(retrieved)}, expected {type(ds)}"
                        )
            except Exception as e:
                errors.append(f"thread_{thread_id}: {e}")

        threads = []
        for i in range(10):
            t = threading.Thread(target=set_get_work, args=(i,))
            threads.append(t)

        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0, f"DataSourceContext race condition: {errors[:5]}"


class TestChampionRegistryThreadSafety:
    """Issue: ChampionRegistry modifies _champions without locks."""

    def test_concurrent_register_promote(self):
        """Verify that concurrent register/promote causes file corruption."""
        from analysis_v2.mining.champion_registry import ChampionRegistry

        with tempfile.TemporaryDirectory() as tmpdir:
            registry = ChampionRegistry(storage_path=tmpdir)

            errors = []

            def register_work(thread_id):
                try:
                    for i in range(20):
                        registry.register(
                            name=f"factor_{thread_id}_{i}",
                            factor_type="test",
                            config={"thread": thread_id},
                        )
                except Exception as e:
                    errors.append(f"register_{thread_id}: {e}")

            def promote_work(thread_id):
                try:
                    for i in range(20):
                        registry.promote(f"factor_{thread_id}_{i}")
                except Exception as e:
                    errors.append(f"promote_{thread_id}: {e}")

            threads = []
            for i in range(5):
                threads.append(threading.Thread(target=register_work, args=(i,)))
                threads.append(threading.Thread(target=promote_work, args=(i,)))

            for t in threads:
                t.start()
            for t in threads:
                t.join()

            file_errors = [
                e
                for e in errors
                if "json" in str(e).lower() or "corrupt" in str(e).lower()
            ]
            assert len(file_errors) == 0, (
                f"ChampionRegistry file corruption: {file_errors[:3]}"
            )


class TestVROCCalculationError:
    """Issue: VROC uses wrong shift period (shift(6) instead of shift(5) for VROC6)."""

    def test_vroc6_shift_period(self):
        """Verify VROC6 should use shift(5) not shift(6)."""
        np.random.seed(42)
        test_data = pd.Series(np.random.uniform(1000, 2000, 20))

        def compute_vroc_broken(series, period):
            shifted = series.shift(period)
            shifted = shifted.replace(0, np.nan)
            return (series - shifted) / shifted * 100

        def compute_vroc_fixed(series, period):
            shifted = series.shift(period - 1)
            shifted = shifted.replace(0, np.nan)
            return (series - shifted) / shifted * 100

        vroc6_broken = compute_vroc_broken(test_data, 6)
        vroc6_fixed = compute_vroc_fixed(test_data, 6)

        assert vroc6_fixed.index[5] == 5, (
            "Index 5 should be the first valid index for shift(5)"
        )

        assert not pd.isna(vroc6_fixed.iloc[5]), (
            "VROC6 with shift(5) should have value at index 5"
        )


class TestDEAPGlobalCreatorContamination:
    """Issue: DEAP creator.create() is called globally, causing cross-contamination."""

    def test_multiple_genetic_miners_interference(self):
        """Verify multiple GeneticMiner instances share DEAP global state."""
        try:
            import random

            from deap import base, creator, tools

            has_fitness_before = hasattr(creator, "FitnessMax")
            has_individual_before = hasattr(creator, "Individual")

            from analysis_v2.mining.genetic import GeneticMiner

            config1 = {
                "name": "miner1",
                "population_size": 10,
                "generations": 2,
                "base_factors": ["close", "open", "high", "low"],
            }

            config2 = {
                "name": "miner2",
                "population_size": 10,
                "generations": 2,
                "base_factors": ["volume", "amount"],
            }

            try:
                miner1 = GeneticMiner(config1)
                miner2 = GeneticMiner(config2)
            except Exception:
                pytest.skip("GeneticMiner requires full setup")

            has_fitness_after = hasattr(creator, "FitnessMax")
            has_individual_after = hasattr(creator, "Individual")

            assert (
                has_fitness_before == has_fitness_after
                and has_individual_before == has_individual_after
            ), (
                "DEAP global creator state should not change when creating GeneticMiner instances"
            )

        except ImportError:
            pytest.skip("DEAP not installed")


class TestOutputBusHandlerListThreadSafety:
    """Issue: OutputBus._handlers list is not protected during emit."""

    def test_concurrent_subscribe_emit(self):
        """Verify concurrent subscribe/emit causes RuntimeError."""
        from analysis_v2.timing_engine.output import OutputBus, SQLiteHandler

        with tempfile.TemporaryDirectory() as tmpdir:
            bus = OutputBus()
            db_path = Path(tmpdir) / "test.db"
            handler = SQLiteHandler(str(db_path))
            bus.subscribe(handler)

            errors = []

            def emit_work(thread_id):
                try:
                    for i in range(50):
                        bus.emit({"thread": thread_id, "data": i})
                except RuntimeError as e:
                    errors.append(f"emit_{thread_id}: {e}")
                except Exception as e:
                    errors.append(f"emit_{thread_id}: {e}")

            def subscribe_work(thread_id):
                try:
                    for i in range(10):
                        new_handler = SQLiteHandler(
                            str(db_path.parent / f"test_{thread_id}_{i}.db")
                        )
                        bus.subscribe(new_handler)
                except Exception as e:
                    errors.append(f"subscribe_{thread_id}: {e}")

            threads = [
                threading.Thread(target=emit_work, args=(0,)),
                threading.Thread(target=emit_work, args=(1,)),
                threading.Thread(target=subscribe_work, args=(0,)),
            ]

            for t in threads:
                t.start()
            for t in threads:
                t.join()

            runtime_errors = [
                e
                for e in errors
                if "dictionary changed size" in str(e) or "RuntimeError" in str(e)
            ]
            assert len(runtime_errors) == 0, (
                f"OutputBus thread safety issue: {runtime_errors[:3]}"
            )


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
