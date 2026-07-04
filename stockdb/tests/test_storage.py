"""StockDB storage layer tests."""
from __future__ import annotations

import shutil
import tempfile
from typing import Any

import pytest

from stockdb.client import StockDBClient
from stockdb.fq import apply_fq
from stockdb.query import QueryRange, parse_k1, parse_k2
from stockdb.resample import merge_minutes_to_period, merge_to_period
from stockdb.server import StockDBHandler
from stockdb.storage import StockDB


@pytest.fixture
def db() -> StockDB:
    tmpdir = tempfile.mkdtemp()
    db = StockDB(tmpdir)
    yield db
    db.close()
    shutil.rmtree(tmpdir)


@pytest.fixture
def sample_data(db: StockDB) -> None:
    items: dict[str, Any] = {}
    for code in ("600633", "000001"):
        for date in ("20260620", "20260621", "20260622", "20260623", "20260624", "20260625"):
            key = f"日k:{code}:{date}"
            items[key] = {
                "date": int(date),
                "code": code,
                "open": 10.0,
                "high": 11.0,
                "low": 9.0,
                "close": 10.5,
                "pre_close": 10.0,
                "volume": 100000,
                "amount": 1050000.0,
            }
    db.put_many(items)
    db.put("股票代码", {"0": ["000001"], "6": ["600633"]})


class TestStockDB:
    def test_put_get(self, db: StockDB):
        db.put("日k:600633:20260625", {"close": 10.5})
        v = db.get("日k:600633:20260625")
        assert v["close"] == 10.5

    def test_get_missing(self, db: StockDB):
        v = db.get("日k:999999:99999999")
        assert v is None

    def test_get_three_arg(self, db: StockDB):
        db.put("日k:600633:20260625", {"close": 10.5})
        v = db.get("日k", "600633", "20260625")
        assert v["close"] == 10.5

    def test_get_one(self, db: StockDB):
        db.put("日k:600633:20260625", {"close": 10.5})
        v = db.get_one("日k", "600633", "20260625")
        assert v["close"] == 10.5

    def test_vals(self, db: StockDB, sample_data):
        vals = db.vals("日k", "600633", "*")
        assert len(vals) == 6
        assert all(v["code"] == "600633" for v in vals)

    def test_vals_range(self, db: StockDB, sample_data):
        vals = db.vals("日k", "600633", "20260621<20260624")
        assert len(vals) == 4
        dates = [v["date"] for v in vals]
        assert min(dates) == 20260621
        assert max(dates) == 20260624

    def test_vals_desc(self, db: StockDB, sample_data):
        vals = db.vals("日k", "600633", "20260624>20260621")
        assert len(vals) == 4
        dates = [v["date"] for v in vals]
        assert dates == sorted(dates, reverse=True)

    def test_vals_all(self, db: StockDB, sample_data):
        vals = db.vals("日k", "all:", "*")
        assert len(vals) == 12

    def test_keys(self, db: StockDB, sample_data):
        keys = db.keys("日k", "600633", "*")
        assert len(keys) == 6
        assert all(k.startswith("日k:600633:") for k in keys)

    def test_len(self, db: StockDB, sample_data):
        assert db.len("日k", "600633", "*") == 6
        assert db.len("日k", "all:", "*") == 12

    def test_delete(self, db: StockDB, sample_data):
        db.delete("日k:600633:20260625")
        v = db.get("日k:600633:20260625")
        assert v is None
        assert db.len("日k", "600633", "*") == 5

    def test_pipe(self, db: StockDB, sample_data):
        p = db.pipe()
        p.mget("日k", "600633", "20260625").mvals("日k", "600633", "20260625")
        r = p()
        assert len(r) == 2
        assert r[0]["close"] == 10.5
        assert len(r[1]) == 1

    def test_iter_prefix(self, db: StockDB, sample_data):
        items = db.iter_prefix("日k:600633:")
        assert len(items) == 6
        assert all(k.startswith("日k:600633:") for k, _ in items)

    def test_list_tables(self, db: StockDB, sample_data):
        tables = db.list_tables()
        assert "日k" in tables
        assert tables["日k"] == 12
        assert "股票代码" in tables

    def test_put_many(self, db: StockDB):
        items = {"test:a:1": {"v": 1}, "test:a:2": {"v": 2}}
        db.put_many(items)
        assert db.get("test:a:1")["v"] == 1
        assert db.get("test:a:2")["v"] == 2

    def test_msgpack_roundtrip(self, db: StockDB):
        complex_val = {"date": 20260625, "code": "600633", "close": 10.5, "arr": [1, 2, 3]}
        db.put("test:complex", complex_val)
        v = db.get("test:complex")
        assert v == complex_val


class TestQuery:
    def test_parse_k1_key(self):
        assert parse_k1("key:600633") == "600633"

    def test_parse_k1_all(self):
        assert parse_k1("all:") is None
        assert parse_k1("*") is None

    def test_parse_k1_wildcard(self):
        assert parse_k1("6*") == "6*"

    def test_parse_k2_star(self):
        q = parse_k2("*")
        assert q.start is None and q.end is None

    def test_parse_k2_range(self):
        q = parse_k2("20260621<20260624")
        assert q.start == "20260621" and q.end == "20260624"
        assert not q.desc

    def test_parse_k2_desc(self):
        q = parse_k2("20260624>20260621")
        assert q.start == "20260621" and q.end == "20260624"
        assert q.desc

    def test_parse_k2_key(self):
        q = parse_k2("key:20260625")
        assert q.start == "20260625" and q.end == "20260625"

    def test_parse_k2_fwd(self):
        q = parse_k2("fwd:20260620,20260626")
        assert q.start == "20260620" and q.end == "20260626"

    def test_iter_prefix_matches(self, db: StockDB, sample_data):
        from stockdb.query import iter_prefix_matches
        prefix = "日k:".encode()
        matches = list(iter_prefix_matches(db._db, prefix, "日k", "600633", QueryRange("20260621", "20260624", False)))
        assert len(matches) == 4


class TestResample:
    def test_merge_to_weekly(self):
        daily = [
            {"date": 20260601, "open": 10, "high": 11, "low": 9, "close": 10.5, "volume": 100, "amount": 1000},
            {"date": 20260602, "open": 10.5, "high": 12, "low": 10, "close": 11, "volume": 150, "amount": 1600},
        ]
        weekly = merge_to_period(daily, "1w")
        assert len(weekly) == 1
        assert weekly[0]["high"] == 12
        assert weekly[0]["low"] == 9
        assert weekly[0]["volume"] == 250

    def test_merge_to_monthly(self):
        daily = [
            {"date": 20260601, "open": 10, "high": 11, "low": 9, "close": 10.5, "volume": 100, "amount": 1000},
            {"date": 20260615, "open": 10.5, "high": 12, "low": 10, "close": 11, "volume": 150, "amount": 1600},
        ]
        monthly = merge_to_period(daily, "1M")
        assert len(monthly) == 1
        assert monthly[0]["close"] == 11

    def test_merge_minutes(self):
        mins = [
            {"date": 20260625093000, "open": 10, "high": 11, "low": 9, "close": 10.5, "volume": 100, "amount": 1000},
            {"date": 20260625093100, "open": 10.5, "high": 12, "low": 10, "close": 11, "volume": 150, "amount": 1600},
            {"date": 20260625093200, "open": 11, "high": 13, "low": 10.5, "close": 12, "volume": 200, "amount": 2200},
            {"date": 20260625093300, "open": 12, "high": 14, "low": 11, "close": 13, "volume": 250, "amount": 3000},
            {"date": 20260625093400, "open": 13, "high": 15, "low": 12, "close": 14, "volume": 300, "amount": 3800},
            {"date": 20260625093500, "open": 14, "high": 16, "low": 13, "close": 15, "volume": 350, "amount": 4800},
        ]
        merged = merge_minutes_to_period(mins, "5m")
        assert len(merged) == 2
        assert merged[1]["high"] == 16
        assert merged[0]["low"] == 9


class TestFQ:
    def test_apply_qfq(self):
        records = [
            {"date": "20260620", "close": 10.0, "open": 9.8, "high": 10.2, "low": 9.7, "pre_close": 9.9},
            {"date": "20260621", "close": 11.0, "open": 10.5, "high": 11.2, "low": 10.3, "pre_close": 10.0},
        ]
        factors = {"20260620": 1.0, "20260621": 1.1}
        result = apply_fq(records, factors, "qfq", "600633")
        assert len(result) == 2
        assert result[0]["close"] == round(10.0 / 1.1, 2)
        assert result[1]["close"] == 11.0

    def test_apply_hfq(self):
        records = [
            {"date": "20260620", "close": 10.0, "open": 9.8, "high": 10.2, "low": 9.7, "pre_close": 9.9},
            {"date": "20260621", "close": 11.0, "open": 10.5, "high": 11.2, "low": 10.3, "pre_close": 10.0},
        ]
        factors = {"20260620": 1.0, "20260621": 1.1}
        result = apply_fq(records, factors, "hfq", "600633")
        assert result[0]["close"] == pytest.approx(10.0, rel=0.1)


class TestClient:
    @pytest.fixture
    def server_db(self):
        tmpdir = tempfile.mkdtemp()
        db = StockDB(tmpdir)
        db.put_many({
            "日k:600633:20260625": {"date": 20260625, "code": "600633", "close": 10.5, "open": 10.0, "high": 11.0, "low": 9.0, "pre_close": 10.0, "volume": 100000, "amount": 1050000},
            "日k:600633:20260624": {"date": 20260624, "code": "600633", "close": 10.0, "open": 9.8, "high": 10.2, "low": 9.5, "pre_close": 9.9, "volume": 90000, "amount": 900000},
        })
        db.put("股票代码", {"6": ["600633"]})
        yield db, tmpdir
        db.close()
        shutil.rmtree(tmpdir)

    def test_get_data_basic(self, server_db):
        import threading
        import time

        db, tmpdir = server_db

        StockDBHandler._db = db
        port = 17999

        def serve():
            from http.server import HTTPServer
            srv = HTTPServer(("127.0.0.1", port), StockDBHandler)
            srv.serve_forever()

        t = threading.Thread(target=serve, daemon=True)
        t.start()
        time.sleep(0.5)

        try:
            client = StockDBClient(port=port)
            data = client.get_data("600633", start="20260624", end="20260625", frequency="1d")
            assert len(data) == 2
            assert data[0]["code"] == "600633"
        finally:
            import ctypes
            for tid, tobj in threading._active.copy().items():
                if tobj is t:
                    ctypes.pythonapi.PyThreadState_SetAsyncExc(tid, ctypes.py_object(SystemExit))
