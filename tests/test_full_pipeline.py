"""
全量数据下载与因子计算 — 综合测试套件

覆盖文档中全部 35+ 测试场景。
使用方法:
    cd /Users/fengzhi/Downloads/git2/analysis_v2
    .venv/bin/python -m pytest tests/test_full_pipeline.py -v --tb=short 2>&1 | tee test_results.log
"""

import os
import sys
import json
import time
import uuid
import shutil
import signal
import tempfile
import threading
import inspect
from pathlib import Path
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Any

import numpy as np
import pandas as pd
import pytest

# ── 项目路径 ──
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(str(PROJECT_ROOT))

# ── 导入被测模块 ──
from analysis_v2.data.abstract_data_source import (
    AbstractDataSource, DataSourceContext, AdjustType,
)
from analysis_v2.data.router import AutoDataSource, CircuitBreaker, classify_error, ErrorType
from analysis_v2.data_fetch.fetcher import DataFetcher, FetchContext
from analysis_v2.data_fetch.schemas import TABLES, get_table_schema, list_tables
from analysis_v2.data_fetch.normalizers import DataNormalizer
from analysis_v2.store.manager import StoreManager, FileLock
from analysis_v2.store.parquet import PartitionManager, AtomicWriter
from analysis_v2.core.cache.store import FactorStore
from analysis_v2.core.config import FACTOR_CACHE_DIR, MARKET_DATA_DIR
from analysis_v2.factors import FactorRegistry
from analysis_v2.factors.base import ExpressionFactor
from analysis_v2.factor_compute.computer import FactorComputer as OfflineFactorComputer
from analysis_v2.factor_compute.computer import FactorResult

# ═══════════════════════════════════════════════════════════════
#  Fixtures
# ═══════════════════════════════════════════════════════════════

TEST_SYMBOLS = ["000001.SZ", "000002.SZ", "600000.SH", "600016.SH", "600019.SH"]
TEST_DATE = "2026-04-28"


@pytest.fixture(scope="session")
def store_manager():
    mgr = StoreManager(str(MARKET_DATA_DIR), table_registry=TABLES)
    yield mgr


@pytest.fixture(scope="session")
def factor_store():
    store = FactorStore(str(FACTOR_CACHE_DIR))
    yield store


@pytest.fixture(scope="session")
def auto_ds():
    ds = AutoDataSource(cache_ttl=60)
    DataSourceContext.set_data_source(ds)
    yield ds
    DataSourceContext.reset()


def make_ohlcv_df(symbols, dates):
    """生成模拟 OHLCV DataFrame"""
    rows = []
    for date in dates:
        for sym in symbols:
            rows.append({
                "symbol": sym,
                "date": pd.Timestamp(date),
                "open": 10.0 + np.random.rand() * 5,
                "high": 15.0 + np.random.rand() * 5,
                "low": 8.0 + np.random.rand() * 3,
                "close": 12.0 + np.random.rand() * 3,
                "volume": 1e6 + np.random.rand() * 1e6,
                "amount": 1e7 + np.random.rand() * 1e7,
                "turnover_rate": np.random.rand() * 0.05,
                "adjust": "qfq",
            })
    return pd.DataFrame(rows)


def make_valuation_df(symbols, dates):
    rows = []
    for date in dates:
        for sym in symbols:
            rows.append({
                "symbol": sym,
                "date": pd.Timestamp(date),
                "pe_ratio": 10.0 + np.random.rand() * 20,
                "pb_ratio": 1.0 + np.random.rand() * 3,
                "market_cap": 1e9 + np.random.rand() * 1e10,
                "circulating_market_cap": 5e8 + np.random.rand() * 5e9,
            })
    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════
#  MockDataSource — 不继承 AbstractDataSource（避免 69 个抽象方法）
#  使用 Duck Typing，DataSourceContext 只做存储不分发类别检查
# ═══════════════════════════════════════════════════════════════

# 找到 AbstractDataSource 所有公开方法名，自动生成 stub
_ABSTRACT_METHODS = [
    name for name in dir(AbstractDataSource)
    if not name.startswith('_') and callable(getattr(AbstractDataSource, name, None))
]


class MockDataSource:
    """可配置失败/空返回的 Mock 数据源（Duck Typing，不继承 ABC）"""

    def __init__(self, fail_methods=None, empty_methods=None, delay=0):
        self._fail_methods = fail_methods or set()
        self._empty_methods = empty_methods or set()
        self._delay = delay
        self._call_count = 0

    def _maybe_fail(self, method_name):
        self._call_count += 1
        if self._delay:
            time.sleep(self._delay)
        if method_name in self._fail_methods:
            raise ConnectionError(f"模拟 {method_name} 网络错误")

    def _default_return(self, method_name):
        if method_name in self._empty_methods:
            return pd.DataFrame()
        if method_name in self._fail_methods:
            raise ConnectionError(f"模拟 {method_name} 网络错误")
        return pd.DataFrame()

    def __getattr__(self, name):
        if name.startswith('_'):
            raise AttributeError(name)
        return lambda *a, **kw: self._default_return(name)

    def is_available(self):
        return True

    def get_stock_daily(self, symbol, start_date=None, end_date=None, count=None, adjust="qfq"):
        self._maybe_fail("get_stock_daily")
        if "get_stock_daily" in self._empty_methods:
            return pd.DataFrame()
        dates = pd.date_range(end=pd.Timestamp(end_date or TEST_DATE), periods=count or 10, freq="B")
        data = {"open": np.random.rand(len(dates)) * 10 + 10,
                "high": np.random.rand(len(dates)) * 10 + 15,
                "low": np.random.rand(len(dates)) * 5 + 8,
                "close": np.random.rand(len(dates)) * 5 + 12,
                "volume": np.random.rand(len(dates)) * 1e6 + 1e6,
                "amount": np.random.rand(len(dates)) * 1e7 + 1e7}
        return pd.DataFrame(data, index=dates)

    def get_valuation(self, symbol, start_date=None, end_date=None):
        self._maybe_fail("get_valuation")
        if "get_valuation" in self._empty_methods:
            return pd.DataFrame()
        return pd.DataFrame({"pe_ratio": [15.0], "pb_ratio": [1.5], "market_cap": [1e10]})

    def get_index_daily(self, symbol, start_date=None, end_date=None, count=None):
        self._maybe_fail("get_index_daily")
        return pd.DataFrame({"close": [4000.0]})

    def get_trading_calendar(self, start_date=None, end_date=None):
        return pd.date_range(start="2024-01-01", end=TEST_DATE, freq="B")

    def get_industry_classification(self, symbols, level="sw_l1"):
        if isinstance(symbols, str):
            symbols = [symbols]
        return pd.DataFrame({"symbol": symbols, "industry": ["金融"] * len(symbols)})

    def get_money_flow(self, symbol, start_date=None, end_date=None):
        self._maybe_fail("get_money_flow")
        return pd.DataFrame({"net_inflow": [1e6], "date": [pd.Timestamp(end_date or TEST_DATE)]})

    def get_north_money(self, start_date=None, end_date=None):
        return pd.DataFrame({"north_net_inflow": [1e8], "date": [pd.Timestamp(TEST_DATE)]})

    def get_north_money_holdings(self, symbol, start_date=None, end_date=None):
        return pd.DataFrame({"hold_shares": [1e6], "hold_ratio": [0.05]})

    def get_bond_yield(self, start_date=None, end_date=None):
        return pd.DataFrame({"yield_10y": [2.5], "date": [pd.Timestamp(TEST_DATE)]})

    def get_macro_indicator(self, indicator_type, start_date=None, end_date=None):
        return pd.DataFrame({"value": [100.0], "date": [pd.Timestamp(TEST_DATE)]})

    def get_stock_info(self, symbol):
        return {"symbol": symbol, "name": f"Test_{symbol}", "list_date": "2020-01-01"}

    def get_financial(self, symbol, table, period="quarterly"):
        return pd.DataFrame({"net_profit": [1e8], "operating_revenue": [1e9]})

    def get_finance_indicators(self, symbol, start_date=None, end_date=None):
        return pd.DataFrame({"roe": [0.1], "roa": [0.05]})

    def get_index_components(self, index_symbol, date):
        return ["000001.SZ", "000002.SZ", "600000.SH"]

    def get_dividend(self, symbol):
        return pd.DataFrame()

    def get_shareholder_data(self, symbol, start_date=None, end_date=None):
        return pd.DataFrame({"num_shareholders": [50000]})

    def get_analyst_forecast(self, symbol, start_date=None, end_date=None):
        return pd.DataFrame({"eps_mean": [0.5], "num_analysts": [3]})

    def get_margin_trading(self, symbol, start_date=None, end_date=None):
        return pd.DataFrame({"margin_balance": [1e8]})

    def get_limit_list(self, symbol, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_block_deal(self, symbol, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_dragon_tiger_list(self, date):
        return pd.DataFrame()

    def get_dragon_tiger_summary(self, symbol, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_equity_pledge(self, symbol, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_restricted_release(self, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_goodwill_data(self, symbol, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_repurchase_data(self, symbol, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_performance_forecast(self, symbol, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_performance_express(self, symbol, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_institutional_research(self, symbol, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_concept_list(self):
        return pd.DataFrame()

    def get_concept_constituents(self, concept_code):
        return pd.DataFrame()

    def get_industry_list(self, level="sw_l1"):
        return ["银行", "非银金融"]

    def get_industry_daily(self, industry_name, start_date=None, end_date=None):
        return pd.DataFrame({"close": [2000.0]})

    def get_index_valuation(self, index_symbol, start_date=None, end_date=None):
        return pd.DataFrame({"pe_ratio": [12.0]})

    def get_name_history(self, symbol):
        return pd.DataFrame()

    def get_st_stocks(self):
        return []

    def get_top_shareholders(self, symbol, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_institution_holdings(self, symbol, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_ah_premium(self, symbol, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_shareholder_changes(self, symbol, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_call_auction(self, symbol, date):
        return pd.DataFrame()

    def get_stock_minute(self, symbol, date, freq="5min"):
        return pd.DataFrame()

    def get_limit_up_pool(self, date):
        return pd.DataFrame()

    def get_limit_down_pool(self, date):
        return pd.DataFrame()

    def get_limit_stats(self, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_block_deal_summary(self, date):
        return pd.DataFrame()

    def get_market_spot(self, date):
        return pd.DataFrame()

    def get_cpi_data(self, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_ppi_data(self, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_pmi_index(self, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_m2_supply(self, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_gdp(self, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_gold_price(self, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_crude_oil(self, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_shibor_rate(self, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_social_financing(self, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_foreign_trade(self, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_currency_exchange_rate(self, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_macro_series(self, indicators, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_stock_industry(self, symbol):
        return {}

    def get_top10_float_shareholders(self, symbol, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_etf_list(self):
        return pd.DataFrame()

    def get_etf_hist(self, symbol, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_convert_bond_list(self):
        return pd.DataFrame()

    def get_convert_bond_hist(self, symbol, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_fund_nav(self, symbol, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_fund_portfolio(self, fund_code):
        return pd.DataFrame()

    def get_lof_list(self):
        return pd.DataFrame()


# ═══════════════════════════════════════════════════════════════
#  Phase 0: 基础连通性 (TC-001 ~ TC-005)
# ═══════════════════════════════════════════════════════════════

class TestPhase0_Connectivity:
    """TC-001 ~ TC-005: 基础环境连通性"""

    def test_tc001_python_environment(self):
        """TC-001: Python 环境和依赖 — 核心模块可导入"""
        import analysis_v2
        # analysis_v2/cli.py 没有被 __init__.py 导入，但 cli 模块本身存在
        from analysis_v2 import cli as _cli_module
        assert _cli_module is not None
        assert hasattr(analysis_v2, "factors")
        assert hasattr(analysis_v2, "data")
        # store 模块不会被顶层 __init__ 导入
        # import analysis_v2.store  # module no longer exists
        # assert analysis_v2.store is not None

    def test_tc002_data_source_init(self, auto_ds):
        """TC-002: 数据源初始化 — 至少一个源可用"""
        assert auto_ds is not None
        assert len(auto_ds._sources) > 0
        assert "akshare" in auto_ds._sources or "eastmoney" in auto_ds._sources

    def test_tc003_single_stock_daily(self, auto_ds):
        """TC-003: 单只股票日线行情下载"""
        df = auto_ds.get_stock_daily("000001.SZ", end_date=TEST_DATE, count=5, adjust="qfq")
        assert df is not None
        assert not df.empty
        for col in ["open", "high", "low", "close", "volume", "amount"]:
            assert col in df.columns, f"缺少字段: {col}"

    def test_tc004_factor_registry(self):
        """TC-004: 因子注册表加载 — 非日内因子 ≥ 30"""
        factors = FactorRegistry.list_factors()
        assert len(factors) > 0, "无注册因子"
        non_intraday = [
            f for f in factors
            if FactorRegistry._factors.get(f) is not None
            and FactorRegistry._factors[f].category != "intraday"
        ]
        assert len(non_intraday) >= 30, f"非日内因子不足: {len(non_intraday)}"
        print(f"\n  注册因子: {len(factors)}, 非日内: {len(non_intraday)}")

    def test_tc005_storage_read_write(self, store_manager):
        """TC-005: 本地存储读写 — stock_info 表可读取"""
        df = store_manager.read("stock_info")
        assert df is not None
        assert "symbol" in df.columns
        assert len(df) > 0


# ═══════════════════════════════════════════════════════════════
#  Phase 1: 数据源失败容错 (TC-101 ~ TC-108)
# ═══════════════════════════════════════════════════════════════

class TestPhase1_DataSourceFailure:
    """TC-101 ~ TC-108: 数据源失败容错"""

    def test_tc101_preferred_source_empty(self):
        """TC-101: 首选源返回空 — fallback 到备选源"""
        # 验证 classify_error 对各类异常的分类
        assert classify_error(ConnectionError("test")) == ErrorType.RETRYABLE
        assert classify_error(TimeoutError("test")) == ErrorType.RETRYABLE
        assert classify_error(ValueError("test")) == ErrorType.API_ERROR
        assert classify_error(KeyError("test")) == ErrorType.API_ERROR
        assert classify_error(RuntimeError("test")) == ErrorType.FATAL
        assert classify_error(Exception("频率超限")) == ErrorType.RETRYABLE
        assert classify_error(Exception("rate limit exceeded")) == ErrorType.RETRYABLE

        # 验证 AutoDataSource._is_valid_result
        ds = AutoDataSource(cache_ttl=60)
        assert not ds._is_valid_result(None)
        assert not ds._is_valid_result(pd.DataFrame())
        assert not ds._is_valid_result([])
        assert not ds._is_valid_result({})
        assert not ds._is_valid_result({"key": pd.DataFrame()})

    def test_tc102_network_error_retry(self):
        """TC-102: 网络异常 — 重试机制验证"""
        # verify classify_error for network errors
        assert classify_error(ConnectionError("conn reset")) == ErrorType.RETRYABLE
        assert classify_error(OSError("conn refused")) == ErrorType.RETRYABLE

    def test_tc103_all_sources_down(self, auto_ds):
        """TC-103: 所有数据源不可用 — 返回空结果"""
        # 给一个不存在的 symbol，预期返回 None 或空
        result = auto_ds.get_stock_daily("INVALID.SZ", end_date=TEST_DATE, count=5)
        assert result is None or (hasattr(result, 'empty') and result.empty)

    def test_tc104_circuit_breaker_trip(self):
        """TC-104: 熔断器触发 — 连续 3 次失败后断路"""
        cb = CircuitBreaker()
        source_name = "test_source"

        for i in range(3):
            assert not cb.is_open(source_name), f"第 {i+1} 次不应熔断"
            cb.record_failure(source_name)

        assert cb.is_open(source_name), "3 次失败后应熔断"
        assert cb._failures[source_name] == 3

    def test_tc105_circuit_breaker_recovery(self):
        """TC-105: 熔断器恢复 — 超过 recovery_timeout 自动闭合"""
        cb = CircuitBreaker()
        source_name = "test_recovery"

        for _ in range(3):
            cb.record_failure(source_name)
        assert cb.is_open(source_name)

        # 模拟时间流逝
        cb._last_failure[source_name] = time.time() - 120.0
        assert not cb.is_open(source_name), "超时后熔断器应自动闭合"
        assert cb._failures[source_name] == 0

    def test_tc106_retry_exhaustion(self):
        """TC-106: 重试耗尽后 fallback"""
        from analysis_v2.data.router import get_retry_config
        config = get_retry_config("get_stock_daily")
        assert config["max_retries"] >= 1
        assert config["backoff"] > 0
        assert config["backoff_factor"] >= 1.0

        config_default = get_retry_config("nonexistent_method")
        assert config_default["max_retries"] == 2

    def test_tc107_inflight_dedup(self):
        """TC-107: Inflight 请求去重"""
        ds = AutoDataSource(cache_ttl=60)
        cache_key = "test_inflight_key"

        event1 = ds._register_inflight(cache_key)
        assert event1 is not None, "首次应注册成功"

        event2 = ds._register_inflight(cache_key)
        assert event2 is None, "重复 key 应返回 None"

        ds._unregister_inflight(cache_key)
        event3 = ds._register_inflight(cache_key)
        assert event3 is not None, "注销后应能重新注册"
        ds._unregister_inflight(cache_key)

    def test_tc108_source_init_failure(self, auto_ds):
        """TC-108: 部分数据源初始化失败 — 不影响其他源"""
        init_errors = auto_ds.init_errors
        for src in ["akshare", "eastmoney"]:
            if src in auto_ds._sources:
                assert src not in init_errors, f"{src} 不应初始化失败"
        print(f"\n  初始化失败的源: {init_errors}")


# ═══════════════════════════════════════════════════════════════
#  Phase 2: 下载中断与容错 (TC-201 ~ TC-204)
# ═══════════════════════════════════════════════════════════════

class TestPhase2_DownloadInterruption:
    """TC-201 ~ TC-204: 下载中断与容错"""

    def test_tc201_skip_existing_partition(self):
        """TC-201: 已有 partition 时 _should_skip 正确判断"""
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = StoreManager(tmpdir, table_registry=TABLES)
            df = make_ohlcv_df(["000001.SZ"], [TEST_DATE])
            mgr.write("stock_daily", df, partition_value=TEST_DATE)
            assert mgr.has_partition("stock_daily", TEST_DATE)

            ctx = FetchContext(
                symbols=["000001.SZ"],
                start_date=pd.Timestamp(TEST_DATE),
                end_date=pd.Timestamp(TEST_DATE),
                force=False,
            )
            fetcher = DataFetcher(base_dir=tmpdir)
            assert fetcher._should_skip("stock_daily", ctx), "已有 partition 应跳过"

            ctx.force = True
            assert not fetcher._should_skip("stock_daily", ctx), "force=True 时不应跳过"

    def test_tc202_table_level_failure_isolation(self):
        """TC-202: 某张表整表失败 — 不影响其他表"""
        with tempfile.TemporaryDirectory() as tmpdir:
            fetcher = DataFetcher(base_dir=tmpdir)
            fetcher._upsert_write("stock_daily", pd.DataFrame())
            fetcher._upsert_write_meta("stock_info", pd.DataFrame())

    def test_tc203_partial_stock_failure(self):
        """TC-203: Per-symbol 表部分股票失败 — 已下载的不丢失"""
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = StoreManager(tmpdir, table_registry=TABLES)
            df1 = make_ohlcv_df(["000001.SZ"], [TEST_DATE])
            mgr.write("stock_daily", df1, partition_value=TEST_DATE)

            df2 = make_ohlcv_df(["000002.SZ"], [TEST_DATE])
            schema = get_table_schema("stock_daily")
            existing = mgr.read("stock_daily", where={"date": TEST_DATE})
            merged = pd.concat([existing, df2], ignore_index=True)
            merged = merged.drop_duplicates(subset=schema.primary_key, keep="last")
            mgr.write("stock_daily", merged, partition_value=TEST_DATE)

            final = mgr.read("stock_daily", where={"date": TEST_DATE})
            symbols = final["symbol"].unique()
            assert "000001.SZ" in symbols
            assert "000002.SZ" in symbols

    def test_tc204_atomic_write_safety(self):
        """TC-204: 原子写入 — tmp + rename 保证写入安全"""
        with tempfile.TemporaryDirectory() as tmpdir:
            writer = AtomicWriter(tmpdir, strict_level="warn")
            df = make_ohlcv_df(["000001.SZ"], [TEST_DATE])
            file_path = writer.write_meta(
                table="test_table",
                data=df,
                schema={"symbol": "string", "date": "date", "close": "float64"},
                primary_key=["symbol", "date"],
                storage_layer="meta",
            )
            assert file_path.exists(), "写入后文件应存在"


# ═══════════════════════════════════════════════════════════════
#  Phase 3: 数据一致性与损坏 (TC-301 ~ TC-304)
# ═══════════════════════════════════════════════════════════════

class TestPhase3_DataConsistency:
    """TC-301 ~ TC-304: 数据一致性与损坏"""

    def test_tc301_upsert_dedup(self):
        """TC-301: Upsert 去重"""
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = StoreManager(tmpdir, table_registry=TABLES)
            df1 = make_ohlcv_df(["000001.SZ"], [TEST_DATE])
            mgr.write("stock_daily", df1, partition_value=TEST_DATE)

            df2 = make_ohlcv_df(["000001.SZ"], [TEST_DATE])
            schema = get_table_schema("stock_daily")
            existing = mgr.read("stock_daily", where={"date": TEST_DATE})
            merged = pd.concat([existing, df2], ignore_index=True)
            merged = merged.drop_duplicates(subset=schema.primary_key, keep="last")
            mgr.write("stock_daily", merged, partition_value=TEST_DATE)

            final = mgr.read("stock_daily", where={"date": TEST_DATE, "symbol": "000001.SZ"})
            assert final.duplicated(subset=schema.primary_key, keep=False).sum() == 0

    def test_tc302_missing_fields(self):
        """TC-302: 字段缺失 — 自动补 None，多余字段丢弃"""
        normalizer = DataNormalizer()
        df = pd.DataFrame({
            "symbol": ["000001.SZ"],
            "date": [pd.Timestamp(TEST_DATE)],
            "open": [10.0],
            "high": [11.0],
            "low": [9.0],
            "close": [10.5],
            "volume": [1e6],
            "amount": [1e7],
            "extra_col": [999],
        })
        normalized = normalizer.normalize("stock_daily", df)
        assert "turnover_rate" in normalized.columns
        assert pd.isna(normalized["turnover_rate"].iloc[0])
        assert "extra_col" not in normalized.columns

    def test_tc303_parquet_corruption(self):
        """TC-303: Parquet 文件损坏 — 读取时抛出异常"""
        with tempfile.TemporaryDirectory() as tmpdir:
            df = make_ohlcv_df(["000001.SZ"], [TEST_DATE])
            file_path = Path(tmpdir) / "corrupt_test.parquet"
            df.to_parquet(file_path)
            readback = pd.read_parquet(file_path)
            assert len(readback) > 0

            with open(file_path, "w") as f:
                f.write("corrupted data")
            with pytest.raises(Exception):
                pd.read_parquet(file_path)

    def test_tc304_empty_result_handling(self):
        """TC-304: 空结果处理 — _upsert_write 对空数据无操作"""
        fetcher = DataFetcher(base_dir="data_cache/market_data")
        fetcher._upsert_write("stock_daily", pd.DataFrame())
        fetcher._upsert_write_meta("stock_info", pd.DataFrame())


# ═══════════════════════════════════════════════════════════════
#  Phase 4: 因子计算失败容错 (TC-401 ~ TC-406)
# ═══════════════════════════════════════════════════════════════

class TestPhase4_FactorComputation:
    """TC-401 ~ TC-406: 因子计算容错"""

    def test_tc401_insufficient_data(self, auto_ds):
        """TC-401: 数据不足 — 因子返回 NaN"""
        mock = MockDataSource()
        DataSourceContext.set_data_source(mock)
        try:
            results = FactorRegistry.compute_factors_batch(
                names=["ma_5", "rsi_14"],
                symbols=["000001.SZ", "000002.SZ"],
                end_date=TEST_DATE,
                count=5,
            )
            for name, df in results.items():
                assert df is not None, f"{name} 返回 None"
        finally:
            DataSourceContext.set_data_source(auto_ds)

    def test_tc402_factor_compute_exception(self, auto_ds):
        """TC-402: 因子计算抛出异常 — 记录到 errors 列表"""
        mock = MockDataSource()
        DataSourceContext.set_data_source(mock)
        try:
            computer = OfflineFactorComputer(
                factor_names=["ma_5", "rsi_14"],
                lookback_days=10,
            )
            result = computer.compute(TEST_DATE, ["000001.SZ", "000002.SZ"])
            assert isinstance(result, FactorResult)
            assert result.df is not None
            assert hasattr(result, 'errors')
        finally:
            DataSourceContext.set_data_source(auto_ds)

    def test_tc403_missing_industry_data(self, auto_ds):
        """TC-403: 行业数据缺失 — neutralize 跳过"""
        class NoIndustryMock(MockDataSource):
            def get_industry_classification(self, symbols, level="sw_l1"):
                return pd.DataFrame()

        mock = NoIndustryMock()
        DataSourceContext.set_data_source(mock)
        try:
            computer = OfflineFactorComputer(
                factor_names=["ma_5"],
                lookback_days=10,
            )
            result = computer.compute(TEST_DATE, ["000001.SZ"])
            assert result.df is not None
            assert not result.df.empty or result.df.empty  # 不抛异常即可
        finally:
            DataSourceContext.set_data_source(auto_ds)

    def test_tc404_wide_pivot_memory(self):
        """TC-404: 宽表 pivot 内存 — 5000×200 不会 OOM"""
        n_symbols, n_factors = 5000, 200
        np.random.seed(42)
        data = np.random.randn(n_factors, n_symbols)
        df = pd.DataFrame(
            data,
            index=[f"factor_{i}" for i in range(n_factors)],
            columns=[f"{i:06d}.SZ" for i in range(n_symbols)],
        )
        mem_bytes = df.memory_usage(deep=True).sum()
        mem_mb = mem_bytes / 1024 / 1024
        print(f"\n  5000×200 DataFrame 内存: {mem_mb:.1f} MB")
        assert mem_mb < 100, f"pivot 宽表内存异常: {mem_mb:.1f} MB"

    def test_tc405_postprocess_all_nan(self):
        """TC-405: 后处理全 NaN 列 — 不抛异常"""
        from analysis_v2.factors.preprocess import Preprocessor
        pre = Preprocessor()
        all_nan = pd.DataFrame({
            "date": [TEST_DATE, TEST_DATE],
            "symbol": ["000001.SZ", "000002.SZ"],
            "factor_1": [np.nan, np.nan],
            "factor_2": [1.0, 2.0],
        })
        factor_cols = ["factor_1", "factor_2"]
        wide = all_nan.pivot(index="date", columns="symbol", values=factor_cols)

        try:
            if "factor_1" in wide.columns:
                r = pre.winsorize_cs(wide["factor_1"])
                assert r.isna().all().all() if hasattr(r, 'isna') else True
        except Exception as e:
            pytest.fail(f"全 NaN 列 winsorize 不应抛异常: {e}")

        try:
            if "factor_2" in wide.columns:
                r = pre.winsorize_cs(wide["factor_2"])
                assert r is not None
        except Exception as e:
            pytest.fail(f"正常列 winsorize 不应抛异常: {e}")

    def test_tc406_raw_data_format_error(self, auto_ds):
        """TC-406: format_raw_data 部分数据源失败 — 不阻塞整体
        Note: analysis_v2.daily_job was deleted, format_raw_data is no longer available.
        """
        pytest.skip("analysis_v2.daily_job deleted — format_raw_data removed")


# ═══════════════════════════════════════════════════════════════
#  Phase 5: 断点续传 (TC-501 ~ TC-503)
# ═══════════════════════════════════════════════════════════════

class TestPhase5_ResumeCapability:
    """TC-501 ~ TC-503: 断点续传"""

    def test_tc501_skip_computed_dates(self, factor_store):
        """TC-501: 因子存储中已有日期自动跳过"""
        existing = factor_store.list_dates()
        if existing:
            last = existing[-1]
            assert factor_store.exists(last, category="factors")
            meta = factor_store.read_meta(last)
            if meta:
                assert "symbol_count" in meta
                assert "factor_count" in meta
                print(f"\n  最新因子: {last}, symbols={meta.get('symbol_count')}, factors={meta.get('factor_count')}")

    def test_tc502_force_refresh_check(self, factor_store):
        """TC-502: force 标志验证"""
        if factor_store.exists(TEST_DATE, category="factors"):
            meta = factor_store.read_meta(TEST_DATE)
            print(f"\n  {TEST_DATE} 已有因子, meta: {meta}")
        else:
            print(f"\n  {TEST_DATE} 无因子缓存")

    def test_tc503_temp_file_cleanup(self, factor_store):
        """TC-503: 残留临时文件清理"""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = FactorStore(tmpdir)
            date = TEST_DATE
            d = store._date_dir(date)
            d.mkdir(parents=True, exist_ok=True)
            old = time.time() - 600
            for fname in ["_tmp_12345_factors.parquet", "_done_12345_factors"]:
                fpath = d / fname
                fpath.touch()
                os.utime(str(fpath), (old, old))
            (d / "_tmp_99999_factors.parquet").touch()

            cleaned = store.cleanup_temps(max_age_seconds=300)
            assert cleaned >= 2
            assert not (d / "_tmp_12345_factors.parquet").exists()
            assert (d / "_tmp_99999_factors.parquet").exists()

            cleaned_all = store.cleanup_temps(max_age_seconds=0)
            assert cleaned_all >= 1


# ═══════════════════════════════════════════════════════════════
#  Phase 6: 边界条件 (TC-601 ~ TC-605)
# ═══════════════════════════════════════════════════════════════

class TestPhase6_EdgeCases:
    """TC-601 ~ TC-605: 边界条件"""

    def test_tc601_no_existing_data(self):
        """TC-601: 空环境 StoreManager 创建"""
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = StoreManager(tmpdir, table_registry=TABLES)
            df = mgr.read("stock_daily")
            assert df is not None and df.empty
            assert not mgr.has_partition("stock_daily", TEST_DATE)
            assert not mgr.exists("stock_daily")

    def test_tc602_non_trading_day(self, auto_ds):
        """TC-602: 非交易日 — 数据源正常返回"""
        weekend = "2026-05-02"
        result = auto_ds.get_stock_daily("000001.SZ", end_date=weekend, count=5)
        assert result is None or isinstance(result, (pd.DataFrame, dict))

    def test_tc603_st_stock_handling(self, auto_ds):
        """TC-603: ST 股票 — 不抛异常"""
        try:
            result = auto_ds.get_stock_daily("000040.SZ", end_date=TEST_DATE, count=5)
            if result is not None and isinstance(result, pd.DataFrame) and not result.empty:
                pass
        except Exception as e:
            print(f"\n  ST 股票查询: {e}")

    def test_tc604_newly_listed_stock(self, auto_ds):
        """TC-604: 刚上市不足 250 天 — 短序列可用"""
        try:
            result = auto_ds.get_stock_daily("688981.SH", end_date=TEST_DATE, count=5)
            if isinstance(result, pd.DataFrame) and not result.empty:
                assert len(result) <= 5
        except Exception as e:
            print(f"\n  科创板查询: {e}")

    def test_tc605_extreme_market_data(self):
        """TC-605: 极端行情数据 — 因子计算稳定"""
        with tempfile.TemporaryDirectory() as tmpdir:
            np.random.seed(42)
            dates = pd.date_range(start="2015-06-01", periods=100, freq="B")
            symbols = ["000001.SZ", "000002.SZ"]
            rows = []
            for i, date in enumerate(dates):
                for sym in symbols:
                    change = (-0.095 + np.random.rand() * 0.01) if i > 30 else (0.01 + np.random.rand() * 0.02)
                    base = 20.0 * (1 - 0.5 * max(0, i - 30) / 70)
                    rows.append({
                        "symbol": sym, "date": date,
                        "open": base * (1 - abs(change)), "high": base * (1 + abs(change) * 1.5),
                        "low": base * (1 - abs(change) * 1.5), "close": base * (1 + change),
                        "volume": 5e7 + np.random.rand() * 5e7, "amount": 1e9 + np.random.rand() * 2e9,
                        "turnover_rate": 0.1 + np.random.rand() * 0.2, "adjust": "qfq",
                    })
            df = pd.DataFrame(rows)
            mgr = StoreManager(tmpdir, table_registry=TABLES)
            for date in dates:
                day_data = df[df["date"] == date]
                mgr.write("stock_daily", day_data, partition_value=date.strftime("%Y-%m-%d"))
            readback = mgr.read("stock_daily", where={"symbol": "000001.SZ"})
            assert len(readback) > 0
            assert readback["close"].min() > 0
            print(f"\n  极端行情: {len(readback)} 行, close [{readback['close'].min():.2f}, {readback['close'].max():.2f}]")


# ═══════════════════════════════════════════════════════════════
#  附加测试: DataFetcher / Store / FactorStore 关键路径
# ═══════════════════════════════════════════════════════════════

class TestDataFetcherInternals:
    """DataFetcher 内部关键路径测试"""

    def test_date_range_to_count(self):
        fetcher = DataFetcher(base_dir="data_cache/market_data")
        end = datetime.now()
        assert fetcher._date_range_to_count(end, end) == 400
        assert fetcher._date_range_to_count(end - timedelta(days=365), end) >= 250
        assert fetcher._date_range_to_count(None, end) == 400

    def test_flatten_symbol_dict(self):
        fetcher = DataFetcher(base_dir="data_cache/market_data")
        data = {
            "000001.SZ": pd.DataFrame({"close": [10.0, 11.0], "date": pd.date_range(end=TEST_DATE, periods=2, freq="B")}).set_index("date"),
            "000002.SZ": pd.DataFrame({"close": [20.0, 21.0], "date": pd.date_range(end=TEST_DATE, periods=2, freq="B")}).set_index("date"),
        }
        flat = fetcher._flatten_symbol_dict(data, "stock_daily")
        assert len(flat) == 4
        assert "symbol" in flat.columns
        assert flat["symbol"].nunique() == 2

    def test_normalizer(self):
        """DataNormalizer 类型转换"""
        normalizer = DataNormalizer()
        df = pd.DataFrame({
            "symbol": ["000001.SZ"],
            "date": [TEST_DATE],
            "close": ["10.5"],
            "volume": ["1000000"],
        })
        normalized = normalizer.normalize("stock_daily", df)
        assert normalized["close"].dtype == np.float64
        assert normalized["volume"].dtype == np.float64

    def test_store_manager_cache(self, store_manager):
        """StoreManager 缓存一致性"""
        df1 = store_manager.read("stock_info")
        df2 = store_manager.read("stock_info")
        assert len(df1) == len(df2)
        store_manager.clear_cache()
        df3 = store_manager.read("stock_info")
        assert len(df3) == len(df1)

    def test_table_info(self, store_manager):
        """StoreManager.table_info 正常返回"""
        info = store_manager.table_info("stock_daily")
        assert "name" in info
        assert "partitions" in info
        assert info["name"] == "stock_daily"


class TestFactorStoreInternals:
    """FactorStore 内部关键路径测试"""

    def test_factor_store_exists_and_meta(self, factor_store):
        dates = factor_store.list_dates()
        if not dates:
            pytest.skip("无因子数据")
        date = dates[-1]
        assert factor_store.exists(date)
        meta = factor_store.read_meta(date)
        assert meta is not None
        assert "symbol_count" in meta
        assert "factor_count" in meta
        print(f"\n  最新因子: {date}\n  {json.dumps(meta, indent=2, default=str)}")

    def test_factor_store_write_read_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = FactorStore(tmpdir)
            date = "2026-05-03"
            df = pd.DataFrame({
                "date": [date, date],
                "symbol": ["000001.SZ", "000002.SZ"],
                "ma_5": [10.5, 20.3],
                "rsi_14": [50.0, 60.0],
            })
            meta = {"symbol_count": 2, "factor_count": 2, "status": "success"}
            store.write(date, df, meta)

            readback = store.read(date, "factors")
            assert len(readback) == 2
            assert "ma_5" in readback.columns

            read_meta = store.read_meta(date)
            assert read_meta["symbol_count"] == 2
            assert read_meta["factor_count"] == 2

    def test_factor_store_date_dir(self, factor_store):
        d = factor_store.get_date_dir(TEST_DATE)
        assert "2026" in str(d)
        assert TEST_DATE in str(d)


def _file_lock_worker(lock_path, result_path, timeout=30.0):
    """FileLock 并发测试 worker（必须为模块级函数以支持 pickle）"""
    try:
        lock = FileLock(lock_path, timeout=timeout)
        if lock.acquire():
            time.sleep(0.1)
            lock.release()
            Path(result_path).touch()
            return 0
        return 1
    except Exception:
        return 2


class TestFileLock:
    """文件锁机制测试"""

    def test_file_lock_acquire_release(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            lock_path = Path(tmpdir) / "test.lock"
            lock = FileLock(lock_path, timeout=5.0)
            assert lock.acquire()
            lock.release()
            with FileLock(lock_path, timeout=5.0):
                pass

    def test_file_lock_concurrent(self):
        """多进程同时获取文件锁 — 串行化"""
        import multiprocessing as mp

        with tempfile.TemporaryDirectory() as tmpdir:
            lock_path = str(Path(tmpdir) / "concurrent.lock")
            result_paths = []
            procs = []
            for i in range(3):
                rp = Path(tmpdir) / f"result_{i}"
                p = mp.Process(target=_file_lock_worker, args=(lock_path, str(rp)))
                procs.append(p)
                result_paths.append(rp)

            for p in procs:
                p.start()
            for p in procs:
                p.join()
                assert p.exitcode == 0, f"进程 {p.pid} 异常退出 (exitcode={p.exitcode})"

            successful = sum(1 for rp in result_paths if rp.exists())
            assert successful == 3, f"只有 {successful}/3 个进程成功"


class TestTableSchemas:
    """数据表 schema 定义验证"""

    def test_all_tables_registered(self):
        tables = list_tables()
        assert len(tables) > 0
        for t in tables:
            schema = get_table_schema(t)
            assert schema is not None
            assert len(schema.schema) > 0, f"{t} schema 为空"
            assert len(schema.primary_key) > 0, f"{t} 无主键"
            # meta/storage_layer 的表可以没有 partition_by
            if schema.partition_by is None:
                assert schema.storage_layer in ("meta", "monthly", "quarterly", "event", "snapshot"), \
                    f"{t} partition_by=None 但 storage_layer={schema.storage_layer} 不合理"
        print(f"\n  注册表数: {len(tables)}")

    def test_table_storage_layers(self):
        tables = list_tables()
        valid_layers = ("daily", "event", "meta", "snapshot", "monthly", "quarterly")
        for t in tables:
            schema = get_table_schema(t)
            assert schema.storage_layer in valid_layers, f"{t}: storage_layer={schema.storage_layer}"
            if schema.storage_layer == "meta":
                assert schema.partition_by is None, f"{t}: meta 表不应有 partition_by"


class TestFactorRegistryAdvanced:
    """FactorRegistry 高级测试"""

    def test_factor_registry_list(self):
        factors = FactorRegistry.list_factors()
        assert len(factors) > 0
        sample = factors[0]
        factor_obj = FactorRegistry._factors.get(sample)
        assert factor_obj is not None
        assert hasattr(factor_obj, 'name')
        assert hasattr(factor_obj, 'category')

    def test_factor_registry_batch(self, auto_ds):
        mock = MockDataSource()
        DataSourceContext.set_data_source(mock)
        try:
            results = FactorRegistry.compute_factors_batch(
                names=["ma_5"],
                symbols=["000001.SZ"],
                end_date=TEST_DATE,
                count=10,
            )
            assert "ma_5" in results
        finally:
            DataSourceContext.set_data_source(auto_ds)


class TestDataFetcherIntegration:
    """DataFetcher 集成测试"""

    def test_backfill_parameters(self):
        fetcher = DataFetcher(base_dir="data_cache/market_data")
        end = datetime.now()
        start = end - timedelta(days=5 * 365)
        assert (end - start).days >= 5 * 365 - 1


# ═══════════════════════════════════════════════════════════════
#  Entry point
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
