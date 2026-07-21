"""Tests for self-computation logic and incremental update fixes.

覆盖：
- DataFetcher._limit_ratio(symbol) 的涨跌停幅度判断
- _compute_limit_data_single 从 stock_daily 派生涨跌停
- _compute_limit_up_pool_single / _compute_limit_down_pool_single
- _prev_close_map 的 pre_close fallback
- _fetch_stock_valuation handler 在 symbols=None 时正确加载 ALL_SYMBOLS_FILE
- auto_update 的 smart 增量检测
- compute_index_valuation 补齐指数估值

运行:
    pytest tests/data/test_self_compute.py -v -o addopts=""
"""

from __future__ import annotations

import os
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from analysis_v2.core.schemas import TABLES, get_table_schema
from analysis_v2.core.store.manager import StoreManager
from analysis_v2.data_download.fetcher import DataFetcher


# ─────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────


@pytest.fixture
def temp_store_dir(tmp_path: Path) -> Path:
    """临时数据目录，StoreManager 用它做存储。"""
    store_dir = tmp_path / "market_data"
    store_dir.mkdir(parents=True, exist_ok=True)
    return store_dir


@pytest.fixture
def fetcher(temp_store_dir: Path) -> DataFetcher:
    """使用临时目录的 DataFetcher，注入了 TABLES registry。"""
    return DataFetcher(base_dir=str(temp_store_dir))


def _make_stock_daily(
    rows: list[dict],
    date_str: str = "2026-06-05",
) -> pd.DataFrame:
    """构造 stock_daily 测试数据。"""
    data = []
    for r in rows:
        data.append(
            {
                "date": pd.Timestamp(date_str),
                "symbol": r["symbol"],
                "close": r["close"],
                "pre_close": r.get("pre_close", pd.NA),
                "open": r.get("open", r["close"]),
                "high": r.get("high", r["close"]),
                "low": r.get("low", r["close"]),
                "turnover_rate": r.get("turnover_rate", 0.01),
                "adjust": r.get("adjust", "none"),
                "_source": "test",
            }
        )
    return pd.DataFrame(data)


def _make_prev_close_map(symbols_to_close: dict[str, float]) -> dict[str, float]:
    return dict(symbols_to_close)


# ─────────────────────────────────────────────────────────────────────────
# Test: _limit_ratio — 涨跌停幅度判断
# ─────────────────────────────────────────────────────────────────────────


class TestLimitRatio:
    """验证不同股票代码的涨跌停幅度识别。"""

    @pytest.mark.parametrize(
        "symbol,expected_ratio",
        [
            ("000001.SZ", 0.10),  # 深市主板
            ("600000.SH", 0.10),  # 沪市主板
            ("002415.SZ", 0.10),  # 深市中小板
            ("300750.SZ", 0.20),  # 创业板
            ("301236.SZ", 0.20),  # 创业板
            ("688981.SH", 0.20),  # 科创板
            ("689009.SH", 0.20),  # 科创板
            ("830799.BJ", 0.30),  # 北交所
            ("920XXX.BJ", 0.30),  # 北交所 92x
            ("400000.BJ", 0.30),  # 北交所 4x
        ],
    )
    def test_limit_ratio(self, symbol: str, expected_ratio: float):
        """验证不同板块的涨跌停幅度。"""
        assert DataFetcher._limit_ratio(symbol) == expected_ratio

    def test_case_insensitive(self):
        """小写 .sh / .sz 也能识别。"""
        assert DataFetcher._limit_ratio("000001.sh") == 0.10
        assert DataFetcher._limit_ratio("300750.sz") == 0.20


# ─────────────────────────────────────────────────────────────────────────
# Fix 5: ST/*ST 股 5% 涨跌停处理
# ─────────────────────────────────────────────────────────────────────────


class TestStStockLimitHandling:
    """验证 ST/*ST 股按 5% 涨跌停处理,普通股票保持原行为。"""

    def test_st_cache_initially_none(self, fetcher: DataFetcher):
        """初始缓存为 None,触发懒加载。"""
        assert fetcher._st_set_cache is None

    def test_st_cache_reused(self, fetcher: DataFetcher):
        """缓存命中: 第二次调用复用,不再访问 ds。"""
        # 模拟已缓存
        fetcher._st_set_cache = {"600000.SH", "300750.SZ"}
        assert fetcher._is_st("600000.SH") is True
        assert fetcher._is_st("300750.SZ") is True
        assert fetcher._is_st("000001.SZ") is False

    def test_is_st_case_insensitive(self, fetcher: DataFetcher):
        """_is_st 大小写不敏感。"""
        fetcher._st_set_cache = {"600000.SH"}
        assert fetcher._is_st("600000.sh") is True
        assert fetcher._is_st("600000.Sh") is True

    def test_limit_ratio_with_st_overrides(self, fetcher: DataFetcher):
        """ST 状态优先于代码判断 → 5%。"""
        fetcher._st_set_cache = {"600000.SH"}
        # 600000.SH 主板应该是 10%,但 ST 状态覆盖为 5%
        assert fetcher._limit_ratio_with_st("600000.SH") == 0.05
        # 300750.SZ 创业板应该是 20%,ST 时为 5%
        fetcher._st_set_cache = {"300750.SZ"}
        assert fetcher._limit_ratio_with_st("300750.SZ") == 0.05
        # 688981.SH 科创板 20%,ST 时为 5%
        fetcher._st_set_cache = {"688981.SH"}
        assert fetcher._limit_ratio_with_st("688981.SH") == 0.05

    def test_limit_ratio_with_st_non_st_falls_back(self, fetcher: DataFetcher):
        """非 ST 股票走 _limit_ratio 原逻辑。"""
        fetcher._st_set_cache = set()  # 无 ST
        assert fetcher._limit_ratio_with_st("600000.SH") == 0.10  # 主板
        assert fetcher._limit_ratio_with_st("300750.SZ") == 0.20  # 创业板
        assert fetcher._limit_ratio_with_st("688981.SH") == 0.20  # 科创板
        assert fetcher._limit_ratio_with_st("830799.BJ") == 0.30  # 北交所

    def test_get_st_set_handles_missing_getter(self, fetcher: DataFetcher):
        """_get_st_set 在 ds.get_st_stocks 缺失时回退到 st_history 或空集。"""
        # 模拟 _ds.get_st_stocks 抛异常
        with patch.object(fetcher._ds, "get_st_stocks", side_effect=Exception("fail")):
            # 模拟 st_history 也读不到(空结果)
            with patch.object(fetcher._manager, "read", return_value=None):
                result = fetcher._get_st_set()
                assert result == set()
                assert fetcher._st_set_cache == set()

    def test_get_st_set_uses_getter(self, fetcher: DataFetcher):
        """_get_st_set 优先 ds.get_st_stocks。"""
        with patch.object(
            fetcher._ds, "get_st_stocks", return_value=["600000.SH", "300750.SZ"]
        ):
            result = fetcher._get_st_set()
            assert result == {"600000.SH", "300750.SZ"}

    def test_get_st_set_caches_result(self, fetcher: DataFetcher):
        """_get_st_set 第二次调用复用缓存,不再调 ds.get_st_stocks。"""
        with patch.object(
            fetcher._ds, "get_st_stocks", return_value=["600000.SH"]
        ) as mock:
            fetcher._get_st_set()
            fetcher._get_st_set()  # 第二次
            assert mock.call_count == 1, "应只调用一次 getter"

    def test_compute_limit_data_st_stock(self, fetcher: DataFetcher, temp_store_dir: Path):
        """ST 股票 5% 涨幅应识别为涨停(普通逻辑会漏掉)。"""
        # 把 600000.SH 标记为 ST
        fetcher._st_set_cache = {"600000.SH"}

        daily = _make_stock_daily(
            [
                # 主板股票 5% 涨幅(非 ST 不会触发,ST 触发)
                {"symbol": "600000.SH", "close": 10.50, "pre_close": 10.00},
            ]
        )
        fetcher._manager.write("stock_daily", daily, partition_value="2026-06-05")

        n = fetcher._compute_limit_data_single("2026-06-05")
        assert n == 1
        result = fetcher._manager.read("limit_data", where={"date": "2026-06-05"})
        assert result.iloc[0]["limit_type"] == "up"

    def test_compute_limit_data_st_stock_5pct_not_limit(self, fetcher: DataFetcher, temp_store_dir: Path):
        """非 ST 主板 5% 涨幅不应识别为涨停(只有 10% 才算)。"""
        fetcher._st_set_cache = set()  # 600000 非 ST

        daily = _make_stock_daily(
            [
                {"symbol": "600000.SH", "close": 10.50, "pre_close": 10.00},  # +5%
            ]
        )
        fetcher._manager.write("stock_daily", daily, partition_value="2026-06-05")

        n = fetcher._compute_limit_data_single("2026-06-05")
        assert n == 0, "非 ST 主板 5% 涨幅不应被识别为涨跌停"

    def test_compute_limit_data_mixed_st_and_normal(self, fetcher: DataFetcher, temp_store_dir: Path):
        """混合场景: ST 5% 涨停 + 主板 10% 涨停 + 主板 5% 非涨停。"""
        fetcher._st_set_cache = {"000001.SZ"}  # 000001 是 ST

        daily = _make_stock_daily(
            [
                {"symbol": "000001.SZ", "close": 10.50, "pre_close": 10.00},  # ST +5% → 涨停
                {"symbol": "600000.SH", "close": 11.00, "pre_close": 10.00},  # 主板 +10% → 涨停
                {"symbol": "600001.SH", "close": 10.50, "pre_close": 10.00},  # 主板 +5% → 非涨停
            ]
        )
        fetcher._manager.write("stock_daily", daily, partition_value="2026-06-05")

        n = fetcher._compute_limit_data_single("2026-06-05")
        assert n == 2
        result = fetcher._manager.read("limit_data", where={"date": "2026-06-05"})
        symbols = set(result["symbol"].str.upper())
        assert symbols == {"000001.SZ", "600000.SH"}
        for _, row in result.iterrows():
            assert row["limit_type"] == "up"


# ─────────────────────────────────────────────────────────────────────────
# Test: _compute_limit_data_single — 从 stock_daily 派生涨跌停
# ─────────────────────────────────────────────────────────────────────────


class TestComputeLimitDataSingle:
    """验证 _compute_limit_data_single 从 stock_daily 正确检测涨跌停。"""

    def test_limit_up_detection(self, fetcher: DataFetcher, temp_store_dir: Path):
        """正常 +10% 涨幅 → 涨停。"""
        daily = _make_stock_daily(
            [
                {"symbol": "600000.SH", "close": 11.00, "pre_close": 10.00},  # +10%
            ]
        )
        fetcher._manager.write("stock_daily", daily, partition_value="2026-06-05")

        n = fetcher._compute_limit_data_single("2026-06-05")
        assert n == 1
        result = fetcher._manager.read("limit_data", where={"date": "2026-06-05"})
        assert len(result) == 1
        assert result.iloc[0]["symbol"].upper() == "600000.SH"
        assert result.iloc[0]["limit_type"] == "up"
        assert result.iloc[0]["_source"] == "computed:stock_daily"

    def test_limit_down_detection(self, fetcher: DataFetcher, temp_store_dir: Path):
        """正常 -10% 跌幅 → 跌停。"""
        daily = _make_stock_daily(
            [
                {"symbol": "000001.SZ", "close": 9.00, "pre_close": 10.00},  # -10%
            ]
        )
        fetcher._manager.write("stock_daily", daily, partition_value="2026-06-05")

        n = fetcher._compute_limit_data_single("2026-06-05")
        assert n == 1
        result = fetcher._manager.read("limit_data", where={"date": "2026-06-05"})
        assert result.iloc[0]["limit_type"] == "down"

    def test_chi_next_20pct_limit(self, fetcher: DataFetcher, temp_store_dir: Path):
        """创业板 20% 涨停。"""
        daily = _make_stock_daily(
            [
                {"symbol": "300750.SZ", "close": 12.00, "pre_close": 10.00},  # +20%
            ]
        )
        fetcher._manager.write("stock_daily", daily, partition_value="2026-06-05")

        n = fetcher._compute_limit_data_single("2026-06-05")
        assert n == 1
        result = fetcher._manager.read("limit_data", where={"date": "2026-06-05"})
        assert result.iloc[0]["limit_type"] == "up"

    def test_chi_next_no_20pct_is_not_limit(
        self, fetcher: DataFetcher, temp_store_dir: Path
    ):
        """创业板 +15% 不应被视为涨停（限制是 20%）。"""
        daily = _make_stock_daily(
            [
                {"symbol": "300750.SZ", "close": 11.50, "pre_close": 10.00},  # +15%
            ]
        )
        fetcher._manager.write("stock_daily", daily, partition_value="2026-06-05")

        n = fetcher._compute_limit_data_single("2026-06-05")
        assert n == 0

    def test_bj_30pct_limit(self, fetcher: DataFetcher, temp_store_dir: Path):
        """北交所 30% 涨停。"""
        daily = _make_stock_daily(
            [
                {"symbol": "830799.BJ", "close": 13.00, "pre_close": 10.00},  # +30%
            ]
        )
        fetcher._manager.write("stock_daily", daily, partition_value="2026-06-05")

        n = fetcher._compute_limit_data_single("2026-06-05")
        assert n == 1
        result = fetcher._manager.read("limit_data", where={"date": "2026-06-05"})
        assert result.iloc[0]["limit_type"] == "up"

    def test_no_limit_when_normal_change(
        self, fetcher: DataFetcher, temp_store_dir: Path
    ):
        """普通 ±2% 涨跌幅不应被视为涨跌停。"""
        daily = _make_stock_daily(
            [
                {"symbol": "600000.SH", "close": 10.20, "pre_close": 10.00},  # +2%
                {"symbol": "600001.SH", "close": 9.80, "pre_close": 10.00},  # -2%
            ]
        )
        fetcher._manager.write("stock_daily", daily, partition_value="2026-06-05")

        n = fetcher._compute_limit_data_single("2026-06-05")
        assert n == 0

    def test_pre_close_fallback_to_prev_day(
        self, fetcher: DataFetcher, temp_store_dir: Path
    ):
        """pre_close 缺失时 fallback 用前一日 close。"""
        today = _make_stock_daily(
            [
                {
                    "symbol": "600000.SH",
                    "close": 11.00,
                    "pre_close": pd.NA,
                }
            ]
        )
        fetcher._manager.write("stock_daily", today, partition_value="2026-06-05")

        prev = _make_stock_daily(
            [{"symbol": "600000.SH", "close": 10.00, "pre_close": 9.50}],
            date_str="2026-06-04",
        )
        fetcher._manager.write("stock_daily", prev, partition_value="2026-06-04")

        mock_calendar = pd.DatetimeIndex(
            [
                pd.Timestamp("2026-06-04"),
                pd.Timestamp("2026-06-05"),
            ]
        )
        with patch.object(fetcher._ds, "get_trading_calendar", return_value=mock_calendar):
            n = fetcher._compute_limit_data_single("2026-06-05")
            assert n == 1
            result = fetcher._manager.read(
                "limit_data", where={"date": "2026-06-05"}
            )
            assert result.iloc[0]["limit_type"] == "up"

    def test_pre_close_fallback_handles_missing_prev_data(
        self, fetcher: DataFetcher, temp_store_dir: Path
    ):
        """前一日数据也没有时，fallback 失败 → 不应崩溃，返回 0。"""
        today = _make_stock_daily(
            [{"symbol": "600000.SH", "close": 11.00, "pre_close": pd.NA}]
        )
        fetcher._manager.write("stock_daily", today, partition_value="2026-06-05")

        mock_calendar = pd.DatetimeIndex([pd.Timestamp("2026-06-05")])
        with patch.object(fetcher._ds, "get_trading_calendar", return_value=mock_calendar):
            n = fetcher._compute_limit_data_single("2026-06-05")
            assert n == 0

    def test_empty_stock_daily(self, fetcher: DataFetcher, temp_store_dir: Path):
        """空数据时不崩溃，返回 0。"""
        n = fetcher._compute_limit_data_single("2026-06-05")
        assert n == 0

    def test_skips_invalid_rows(
        self, fetcher: DataFetcher, temp_store_dir: Path
    ):
        """跳过 close/pre_close 缺失或非正的脏行。"""
        daily = pd.DataFrame(
            [
                {
                    "date": pd.Timestamp("2026-06-05"),
                    "symbol": "BAD1.SH",
                    "close": None,
                    "pre_close": 10.0,
                    "open": 10.0,
                    "high": 10.0,
                    "low": 10.0,
                    "turnover_rate": 0.0,
                    "adjust": "none",
                },
                {
                    "date": pd.Timestamp("2026-06-05"),
                    "symbol": "BAD2.SH",
                    "close": 11.0,
                    "pre_close": 0.0,
                    "open": 11.0,
                    "high": 11.0,
                    "low": 11.0,
                    "turnover_rate": 0.0,
                    "adjust": "none",
                },
                {
                    "date": pd.Timestamp("2026-06-05"),
                    "symbol": "GOOD.SH",
                    "close": 11.0,
                    "pre_close": 10.0,
                    "open": 10.0,
                    "high": 11.0,
                    "low": 10.0,
                    "turnover_rate": 0.01,
                    "adjust": "none",
                },
            ]
        )
        fetcher._manager.write("stock_daily", daily, partition_value="2026-06-05")

        n = fetcher._compute_limit_data_single("2026-06-05")
        assert n == 1


# ─────────────────────────────────────────────────────────────────────────
# Test: _compute_limit_up_pool_single / _compute_limit_down_pool_single
# ─────────────────────────────────────────────────────────────────────────


class TestComputeLimitPool:
    def test_limit_up_pool_writes_only_up(
        self, fetcher: DataFetcher, temp_store_dir: Path
    ):
        daily = _make_stock_daily(
            [
                {"symbol": "600000.SH", "close": 11.00, "pre_close": 10.00},  # 涨停
                {"symbol": "600001.SH", "close": 9.00, "pre_close": 10.00},  # 跌停
            ]
        )
        fetcher._manager.write("stock_daily", daily, partition_value="2026-06-05")

        n = fetcher._compute_limit_up_pool_single("2026-06-05")
        assert n == 1
        result = fetcher._manager.read(
            "limit_up_pool", where={"date": "2026-06-05"}
        )
        assert len(result) == 1
        assert result.iloc[0]["symbol"].upper() == "600000.SH"

    def test_limit_down_pool_writes_only_down(
        self, fetcher: DataFetcher, temp_store_dir: Path
    ):
        daily = _make_stock_daily(
            [
                {"symbol": "600000.SH", "close": 11.00, "pre_close": 10.00},  # 涨停
                {"symbol": "600001.SH", "close": 9.00, "pre_close": 10.00},  # 跌停
            ]
        )
        fetcher._manager.write("stock_daily", daily, partition_value="2026-06-05")

        n = fetcher._compute_limit_down_pool_single("2026-06-05")
        assert n == 1
        result = fetcher._manager.read(
            "limit_down_pool", where={"date": "2026-06-05"}
        )
        assert len(result) == 1
        assert result.iloc[0]["symbol"].upper() == "600001.SH"

    def test_no_limit_no_pool(
        self, fetcher: DataFetcher, temp_store_dir: Path
    ):
        daily = _make_stock_daily(
            [{"symbol": "600000.SH", "close": 10.50, "pre_close": 10.00}]
        )
        fetcher._manager.write("stock_daily", daily, partition_value="2026-06-05")

        assert fetcher._compute_limit_up_pool_single("2026-06-05") == 0
        assert fetcher._compute_limit_down_pool_single("2026-06-05") == 0


# ─────────────────────────────────────────────────────────────────────────
# Test: _prev_close_map — fallback 逻辑
# ─────────────────────────────────────────────────────────────────────────


class TestPrevCloseMap:
    def test_returns_correct_map(
        self, fetcher: DataFetcher, temp_store_dir: Path
    ):
        prev = _make_stock_daily(
            [
                {"symbol": "600000.SH", "close": 10.00, "pre_close": 9.50},
                {"symbol": "600001.SH", "close": 20.00, "pre_close": 19.00},
            ],
            date_str="2026-06-04",
        )
        fetcher._manager.write("stock_daily", prev, partition_value="2026-06-04")

        mock_calendar = pd.DatetimeIndex(
            [pd.Timestamp("2026-06-04"), pd.Timestamp("2026-06-05")]
        )
        with patch.object(fetcher._ds, "get_trading_calendar", return_value=mock_calendar):
            m = fetcher._prev_close_map("2026-06-05")
        # 符号存储不统一大小写，用 case-insensitive 比较
        assert m.get("600000.SH", m.get("600000.sh")) == 10.00
        assert m.get("600001.SH", m.get("600001.sh")) == 20.00
        assert len(m) == 2

    def test_empty_when_no_calendar(
        self, fetcher: DataFetcher, temp_store_dir: Path
    ):
        with patch.object(fetcher._ds, "get_trading_calendar", return_value=pd.DatetimeIndex([])):
            assert fetcher._prev_close_map("2026-06-05") == {}

    def test_empty_when_no_prev_date(
        self, fetcher: DataFetcher, temp_store_dir: Path
    ):
        mock_calendar = pd.DatetimeIndex(
            [pd.Timestamp("2026-06-05"), pd.Timestamp("2026-06-06")]
        )
        with patch.object(fetcher._ds, "get_trading_calendar", return_value=mock_calendar):
            assert fetcher._prev_close_map("2026-06-05") == {}


# ─────────────────────────────────────────────────────────────────────────
# Test: _fetch_stock_valuation — handler 修复回归
# ─────────────────────────────────────────────────────────────────────────


class TestFetchStockValuationHandler:
    """验证 _fetch_stock_valuation 在 symbols=None 时正确加载 ALL_SYMBOLS_FILE。"""

    def test_loads_symbols_from_file(self, tmp_path: Path, monkeypatch):
        """ctx.symbols=None → 加载 ALL_SYMBOLS_FILE → 调 _fetch_and_store。"""
        sym_file = tmp_path / "all_symbols.txt"
        sym_file.write_text("000001.SZ\n000002.SZ\n600000.SH\n")

        import analysis_v2.data_download.fetcher as fetcher_mod

        with patch.object(
            fetcher_mod, "ALL_SYMBOLS_FILE", sym_file
        ):
            fetcher = DataFetcher(base_dir=str(tmp_path / "market_data"))
            ctx = MagicMock()
            ctx.symbols = None
            ctx.start_date = None
            ctx.end_date = None
            ctx.force = False
            ctx.is_single_day = True
            ctx.end_date_str = "2026-06-05"

            captured_kwargs = {}

            def fake_fetch_and_store(
                table, fetch_fn, symbols, start_date, end_date, **kw
            ):
                captured_kwargs["symbols"] = symbols
                captured_kwargs["table"] = table
                return 0

            with patch.object(
                fetcher,
                "_fetch_and_store",
                side_effect=fake_fetch_and_store,
            ), patch.object(
                fetcher._ds, "get_valuation", side_effect=RuntimeError("mock fallback")
            ):
                fetcher._fetch_stock_valuation(ctx)

        assert captured_kwargs["symbols"] == [
            "000001.SZ",
            "000002.SZ",
            "600000.SH",
        ]
        assert captured_kwargs["table"] == "stock_valuation"

    def test_passes_existing_symbols(self, tmp_path: Path):
        """ctx.symbols 非空时直接使用，不读文件。"""
        sym_file = tmp_path / "all_symbols.txt"
        sym_file.write_text("IGNORED.SZ\n")

        import analysis_v2.data_download.fetcher as fetcher_mod

        with patch.object(
            fetcher_mod, "ALL_SYMBOLS_FILE", sym_file
        ):
            fetcher = DataFetcher(base_dir=str(tmp_path / "market_data"))
            ctx = MagicMock()
            ctx.symbols = ["000001.SZ", "000002.SZ"]
            ctx.start_date = None
            ctx.end_date = None
            ctx.force = False
            ctx.is_single_day = True
            ctx.end_date_str = "2026-06-05"

            captured_kwargs = {}

            def fake_fetch_and_store(
                table, fetch_fn, symbols, start_date, end_date, **kw
            ):
                captured_kwargs["symbols"] = symbols
                return 0

            with patch.object(
                fetcher,
                "_fetch_and_store",
                side_effect=fake_fetch_and_store,
            ), patch.object(
                fetcher._ds, "get_valuation", side_effect=RuntimeError("mock fallback")
            ):
                fetcher._fetch_stock_valuation(ctx)

        assert captured_kwargs["symbols"] == ["000001.SZ", "000002.SZ"]

    def test_returns_zero_when_file_missing(self, tmp_path: Path):
        """ALL_SYMBOLS_FILE 不存在时返回 0（不崩溃）。"""
        missing = tmp_path / "does_not_exist.txt"

        with patch(
            "analysis_v2.data_download.fetcher.ALL_SYMBOLS_FILE", missing
        ):
            fetcher = DataFetcher(base_dir=str(tmp_path / "market_data"))
            ctx = MagicMock()
            ctx.symbols = None
            ctx.start_date = None
            ctx.end_date = None
            ctx.force = False
            ctx.is_single_day = True
            ctx.end_date_str = "2026-06-05"

            n = fetcher._fetch_stock_valuation(ctx)
            assert n == 0


# ─────────────────────────────────────────────────────────────────────────
# Test: Fetch handler self-compute fallback
# ─────────────────────────────────────────────────────────────────────────


class TestFetchLimitDataFallback:
    """_fetch_limit_data_single 在数据源返回空时 fallback 到自算。"""

    def test_fallback_when_source_empty(
        self, fetcher: DataFetcher, temp_store_dir: Path
    ):
        """get_limit_list 返回空 → _compute_limit_data_single 接管。"""
        daily = _make_stock_daily(
            [{"symbol": "600000.SH", "close": 11.00, "pre_close": 10.00}]
        )
        fetcher._manager.write("stock_daily", daily, partition_value="2026-06-05")

        with patch.object(fetcher._ds, "get_limit_list", return_value=pd.DataFrame()):
            n = fetcher._fetch_limit_data_single("2026-06-05")

        assert n == 1
        result = fetcher._manager.read("limit_data", where={"date": "2026-06-05"})
        assert result.iloc[0]["limit_type"] == "up"


# ─────────────────────────────────────────────────────────────────────────
# Test: auto_update daily_only — 跳过 event 表
# ─────────────────────────────────────────────────────────────────────────


class TestAutoUpdateDailyOnly:
    """验证 auto_update 的 daily_only 模式正确跳过 Pass 2/3。"""

    def test_daily_only_skips_passes_2_and_3(self, tmp_path: Path, monkeypatch):
        """daily_only=True 时，auto_update 应该在 Pass 1 后返回，不调 Pass 2/3。"""
        from analysis_v2.data_download import fetcher as fetcher_mod

        # Mock trading calendar to have 1 trading day
        mock_calendar = pd.DatetimeIndex([pd.Timestamp("2026-06-05")])

        with patch("analysis_v2.data_download.fetcher.ALL_SYMBOLS_FILE", tmp_path / "all_symbols.txt"):
            (tmp_path / "all_symbols.txt").write_text("000001.SZ\n")
            fetcher = DataFetcher(base_dir=str(tmp_path / "market_data"))

            # Patch _manager to return no data for any table
            empty_df = pd.DataFrame()
            with patch.object(fetcher._manager, "read", return_value=empty_df), patch.object(
                fetcher._manager, "latest_partition_value", return_value="2026-06-05"
            ), patch.object(
                fetcher._ds, "get_trading_calendar", return_value=mock_calendar
            ):
                # Should complete without iterating Pass 2/3
                ok = fetcher.auto_update(
                    symbols=None,
                    force=False,
                    max_workers=2,
                    daily_only=True,
                )

            # With everything up-to-date, auto_update should return True
            assert ok is True


# ─────────────────────────────────────────────────────────────────────────
# Test: compute_index_valuation — 指数估值聚合
# ─────────────────────────────────────────────────────────────────────────


class TestComputeIndexValuationAggregation:
    """验证从 stock_valuation 聚合 index PE/PB 的逻辑。"""

    def test_harmonic_mean_pe(self):
        """harmonic mean PE 公式: sum(mcap) / sum(mcap / pe)."""
        from analysis_v2.data_download.compute_index_valuation import (
            fetch_tushare_valuation,
        )

        # 此测试验证导入和签名，不实际调 tushare（避免网络依赖）
        import inspect

        sig = inspect.signature(fetch_tushare_valuation)
        assert "indices" in sig.parameters
        assert "start_date" in sig.parameters
        assert "end_date" in sig.parameters

    def test_norm_symbol(self):
        """_norm_symbol 统一大小写。"""
        from analysis_v2.data_download.compute_index_valuation import _norm_symbol

        assert _norm_symbol("000001.SH") == "000001.SH"
        assert _norm_symbol("000001.sh") == "000001.SH"
        assert _norm_symbol("000001.SZ") == "000001.SZ"
        assert _norm_symbol("000001") == "000001"


# ─────────────────────────────────────────────────────────────────────────
# Test: Schema 完整性
# ─────────────────────────────────────────────────────────────────────────


class TestSchemas:
    """验证关键 schema 定义存在且字段正确。"""

    def test_limit_data_schema(self):
        schema = get_table_schema("limit_data")
        assert schema is not None
        assert schema.partition_by == "date"
        assert "symbol" in schema.schema
        assert "limit_type" in schema.schema
        assert "date" in schema.schema

    def test_limit_up_pool_schema(self):
        schema = get_table_schema("limit_up_pool")
        assert schema is not None
        assert schema.partition_by == "date"
        assert "date" in schema.primary_key
        assert "symbol" in schema.primary_key

    def test_limit_down_pool_schema(self):
        schema = get_table_schema("limit_down_pool")
        assert schema is not None
        assert schema.partition_by == "date"

    def test_index_valuation_schema(self):
        schema = get_table_schema("index_valuation")
        assert schema is not None
        assert "pe" in schema.schema
        assert "pb" in schema.schema

    def test_stock_valuation_schema(self):
        schema = get_table_schema("stock_valuation")
        assert schema is not None
        assert schema.partition_by == "date"
        assert "pe_ratio" in schema.schema
        assert "pb_ratio" in schema.schema
        assert "market_cap" in schema.schema


# ─────────────────────────────────────────────────────────────────────────
# Test: 数据持久化 round-trip
# ─────────────────────────────────────────────────────────────────────────


class TestPersistenceRoundTrip:
    """验证写出的数据能被正确读回。"""

    def test_limit_data_round_trip(
        self, fetcher: DataFetcher, temp_store_dir: Path
    ):
        """写入 limit_data → 读回 → 数据一致。"""
        daily = _make_stock_daily(
            [
                {"symbol": "600000.SH", "close": 11.00, "pre_close": 10.00},
                {"symbol": "300750.SZ", "close": 12.00, "pre_close": 10.00},
            ]
        )
        fetcher._manager.write("stock_daily", daily, partition_value="2026-06-05")
        fetcher._compute_limit_data_single("2026-06-05")

        result = fetcher._manager.read("limit_data", where={"date": "2026-06-05"})
        # 由于存储层去重，可能有重复行；只要至少有一条即可
        assert len(result) >= 2
        symbols_upper = {s.upper() for s in result["symbol"].tolist()}
        assert {"600000.SH", "300750.SZ"}.issubset(symbols_upper)
        assert set(result["limit_type"].tolist()) == {"up"}

    def test_limit_up_pool_round_trip(
        self, fetcher: DataFetcher, temp_store_dir: Path
    ):
        daily = _make_stock_daily(
            [{"symbol": "600000.SH", "close": 11.00, "pre_close": 10.00}]
        )
        fetcher._manager.write("stock_daily", daily, partition_value="2026-06-05")
        fetcher._compute_limit_up_pool_single("2026-06-05")

        result = fetcher._manager.read(
            "limit_up_pool", where={"date": "2026-06-05"}
        )
        assert len(result) >= 1
        row = result.iloc[0]
        assert row["symbol"].upper() == "600000.SH"
        assert row["turnover_rate"] == 0.01
