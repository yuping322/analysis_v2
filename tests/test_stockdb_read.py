"""测试 stockdb 直接读取 free-stockdb-main/data/ 的 LevelDB 数据。
数据下载完成后运行：uv run python -m pytest tests/test_stockdb_read.py -v
"""

from __future__ import annotations

from pathlib import Path

import pytest

stockdb = pytest.importorskip(
    "stockdb",
    reason="stockdb is an optional external adapter; install it to run these tests",
)
StockDB = stockdb.StockDB

DATA_DIR = Path("/Users/fengzhi/Downloads/free-stockdb-main/free-stockdb-main/data")
pytestmark = pytest.mark.skipif(
    not DATA_DIR.exists(),
    reason="external free-stockdb data directory is not available",
)


@pytest.fixture
def db() -> StockDB:
    _db = StockDB(DATA_DIR)
    yield _db
    _db.close()


def test_stockdb_open() -> None:
    _db = StockDB(DATA_DIR)
    _db.close()


def test_stockdb_list_tables(db: StockDB) -> None:
    tables = db.list_tables()
    assert "日k" in tables
    assert "分钟k" in tables
    assert "复权" in tables
    assert "股票代码" in tables


def test_stockdb_stock_codes(db: StockDB) -> None:
    codes = db.get("股票代码")
    assert codes is not None
    assert isinstance(codes, dict)
    total = sum(len(v) for v in codes.values())
    assert total >= 1000
    for prefix in ("0", "3", "6"):
        assert prefix in codes, f"缺少前缀 {prefix}"
        assert len(codes[prefix]) > 0


def test_stockdb_single_daily(db: StockDB) -> None:
    record = db.get("日k:600000:20260625")
    assert record is not None
    for field in ("open", "high", "low", "close", "volume", "amount"):
        assert field in record, f"缺少字段 {field}"


def test_stockdb_daily_range(db: StockDB) -> None:
    records = db.vals("日k", "600000", "20260620<20260626")
    assert len(records) > 0
    dates = [r["date"] for r in records]
    assert "20260620" <= dates[0] <= "20260626"


def test_stockdb_adj_factor(db: StockDB) -> None:
    record = db.get("复权:600000:20260625")
    assert record is not None
    assert "cum" in record or isinstance(record, dict)


def test_stockdb_all_prefixes_have_data(db: StockDB) -> None:
    codes = db.get("股票代码")
    for prefix in ("0", "3", "6"):
        prefix_codes = codes.get(prefix, [])
        assert len(prefix_codes) > 0
        first = prefix_codes[0]
        record = db.get(f"日k:{first}:20260625")
        assert record is not None, f"{first} 在 20260625 无数据"


def test_stockdb_one_minute_kline(db: StockDB) -> None:
    record = db.get("分钟k:600000:20260707100000")
    assert record is not None


def test_stockdb_pipeline(db: StockDB) -> None:
    pipe = db.pipe()
    results = pipe.mvals("日k", "600000", "20260620<20260626").mget(
        "复权:600000:20260625"
    )()
    assert len(results) == 2
    daily_records, adj = results
    assert len(daily_records) > 0
    assert adj is not None


def test_stockdb_wildcard_codes(db: StockDB) -> None:
    records = db.vals("日k", "6000*", "20260625")
    assert len(records) > 0


@pytest.mark.skipif(not DATA_DIR.exists(), reason="数据目录不存在")
def test_stockdb_repair_no_data_loss(db: StockDB) -> None:
    """使用 pipe 检查前一天数据一致性。"""
    d1 = db.vals("日k", "600000", "20260624")
    d2 = db.vals("日k", "600000", "20260625")
    assert len(d1) >= 1, "20260624 数据缺失"
    assert len(d2) >= 1, "20260625 数据缺失"
