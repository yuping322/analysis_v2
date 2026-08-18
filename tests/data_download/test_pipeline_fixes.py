"""Test pipeline fixes: write_atomic_parquet type normalization, compute_missing_derived_fields."""

from __future__ import annotations
import math
import pandas as pd
import pytest


class TestWriteAtomicParquetNormalization:
    """write_atomic_parquet type normalization"""

    def test_dictionary_string_to_string(self, tmp_path):
        from analysis_v2.core.store.parquet import write_atomic_parquet
        import pyarrow as pa
        import pyarrow.parquet as pq

        dict_arr = pa.array(["000001.SZ", "600000.SH"]).dictionary_encode()
        assert pa.types.is_dictionary(dict_arr.type)
        table = pa.table({"symbol": dict_arr, "close": [10.0, 12.0]})
        target = tmp_path / "t.parquet"
        write_atomic_parquet(
            table.to_pandas(), target, schema={"symbol": "string", "close": "float64"}
        )
        result = pq.read_table(target)
        assert pa.types.is_string(result.field("symbol").type), (
            f"Expected string, got {result.field('symbol').type}"
        )

    def test_dictionary_date_to_date32(self, tmp_path):
        from analysis_v2.core.store.parquet import write_atomic_parquet
        import pyarrow as pa
        import pyarrow.parquet as pq

        dict_arr = pa.array(["2026-01-02", "2026-01-03"]).dictionary_encode()
        table = pa.table({"s": pa.array(["a", "b"]), "date": dict_arr, "c": [1.0, 2.0]})
        target = tmp_path / "t.parquet"
        write_atomic_parquet(
            table.to_pandas(),
            target,
            schema={"s": "string", "date": "date", "c": "float64"},
        )
        dt = pq.read_table(target).field("date").type
        assert pa.types.is_date32(dt), f"Expected date32, got {dt}"

    def test_timestamp_to_date32(self, tmp_path):
        from analysis_v2.core.store.parquet import write_atomic_parquet
        import pyarrow as pa
        import pyarrow.parquet as pq

        ts = pa.array([pd.Timestamp("2026-01-02")], type=pa.timestamp("us"))
        table = pa.table({"s": pa.array(["a"]), "date": ts, "c": [1.0]})
        target = tmp_path / "t.parquet"
        write_atomic_parquet(
            table.to_pandas(),
            target,
            schema={"s": "string", "date": "date", "c": "float64"},
        )
        dt = pq.read_table(target).field("date").type
        assert pa.types.is_date32(dt), f"Expected date32, got {dt}"

    def test_large_string_to_string(self, tmp_path):
        from analysis_v2.core.store.parquet import write_atomic_parquet
        import pyarrow as pa
        import pyarrow.parquet as pq

        table = pa.table(
            {"s": pa.array(["a", "b"], type=pa.large_string()), "c": [1.0, 2.0]}
        )
        target = tmp_path / "t.parquet"
        write_atomic_parquet(
            table.to_pandas(), target, schema={"s": "string", "c": "float64"}
        )
        assert pa.types.is_string(pq.read_table(target).field("s").type)

    def test_null_to_string(self, tmp_path):
        from analysis_v2.core.store.parquet import write_atomic_parquet
        import pyarrow as pa
        import pyarrow.parquet as pq

        df = pd.DataFrame({"s": ["a"], "n": [None]})
        target = tmp_path / "t.parquet"
        write_atomic_parquet(df, target, schema={"s": "string", "n": "string"})
        assert pa.types.is_string(pq.read_table(target).field("n").type)

    def test_write_roundtrip(self, tmp_path):
        from analysis_v2.core.store.parquet import write_atomic_parquet

        df = pd.DataFrame(
            {"s": ["000001.SZ"], "date": ["2026-01-02"], "c": [1.0], "src": ["t"]}
        )
        target = tmp_path / "t.parquet"
        write_atomic_parquet(
            df,
            target,
            schema={"s": "string", "date": "date", "c": "float64", "src": "string"},
        )
        r = pd.read_parquet(target)
        assert len(r) == 1 and r["s"].iloc[0] == "000001.SZ"


class TestComputeMissingDerivedFields:
    """pre_close/change/change_pct derivation"""

    def test_derives_all_from_close(self):
        from analysis_v2.core.store.normalize import compute_missing_derived_fields

        r = compute_missing_derived_fields(
            pd.DataFrame({"symbol": ["000001.SZ"], "close": [10.0]})
        )
        for c in ["pre_close", "change", "change_pct"]:
            assert c in r.columns
        assert r["pre_close"].iloc[0] == 10.0
        assert r["change"].iloc[0] == 0.0
        assert r["change_pct"].iloc[0] == 0.0

    def test_preserves_existing_pre_close(self):
        from analysis_v2.core.store.normalize import compute_missing_derived_fields

        df = pd.DataFrame(
            {"symbol": ["000001.SZ"], "close": [10.0], "pre_close": [9.5]}
        )
        r = compute_missing_derived_fields(df)
        assert r["pre_close"].iloc[0] == 9.5

    def test_calculates_change_with_pre_close(self):
        from analysis_v2.core.store.normalize import compute_missing_derived_fields

        df = pd.DataFrame(
            {"symbol": ["000001.SZ"], "close": [11.0], "pre_close": [10.0]}
        )
        r = compute_missing_derived_fields(df)
        assert r["change"].iloc[0] == 1.0
        assert r["change_pct"].iloc[0] == pytest.approx(10.0)

    def test_no_derived_columns_unaffected(self):
        from analysis_v2.core.store.normalize import compute_missing_derived_fields

        r = compute_missing_derived_fields(
            pd.DataFrame({"symbol": ["000001.SZ"], "value": [1.0]})
        )
        assert list(r.columns) == ["symbol", "value"]

    def test_empty_input_returns_empty(self):
        from analysis_v2.core.store.normalize import compute_missing_derived_fields

        assert compute_missing_derived_fields(pd.DataFrame()).empty


class TestNormalizeForStorageNormalization:
    """normalize_for_storage: symbol format conversion"""

    def test_symbol_lowercase_to_uppercase(self):
        from analysis_v2.core.store.normalize import normalize_for_storage

        r = normalize_for_storage(pd.DataFrame({"symbol": ["000001.sz", "600000.sh"]}))
        assert r["symbol"].tolist() == ["000001.SZ", "600000.SH"]

    def test_symbol_bare_numbers_to_suffixed(self):
        from analysis_v2.core.store.normalize import normalize_for_storage

        r = normalize_for_storage(pd.DataFrame({"symbol": ["000001", "600000"]}))
        assert r["symbol"].tolist() == ["000001.SZ", "600000.SH"]

    def test_symbol_prefix_format_normalized(self):
        from analysis_v2.core.store.normalize import normalize_for_storage

        r = normalize_for_storage(pd.DataFrame({"symbol": ["sz000001", "sh600000"]}))
        assert r["symbol"].tolist() == ["000001.SZ", "600000.SH"]

    def test_datetime64_us_normalized(self):
        from analysis_v2.core.store.normalize import normalize_for_storage

        df = pd.DataFrame({"s": ["a"], "date": [pd.Timestamp("2026-01-02")]})
        r = normalize_for_storage(df)
        assert str(r["date"].dtype) == "datetime64[us]", (
            f"Expected datetime64[us], got {r['date'].dtype}"
        )
