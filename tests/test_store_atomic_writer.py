"""Tests for AtomicWriter and PartitionManager in the store layer."""

import shutil
import tempfile
from pathlib import Path


def test_atomic_writer_writes_parquet_file(tmp_path):
    from analysis_v2.store.parquet import AtomicWriter
    import pandas as pd

    writer = AtomicWriter(base_dir=str(tmp_path))
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    result = writer.write(
        table="test",
        storage_layer="daily",
        data=df,
        partition_by="date",
        partition_value="2026-05-03",
    )
    assert result.exists()
    assert str(result).endswith(".parquet")


def test_atomic_writer_dedup_by_primary_key(tmp_path):
    from analysis_v2.store.parquet import AtomicWriter
    import pandas as pd

    writer = AtomicWriter(base_dir=str(tmp_path))
    df = pd.DataFrame({"id": [1, 1, 2], "val": [10, 20, 30]})
    result = writer.write(
        table="test",
        storage_layer="daily",
        data=df,
        partition_by="date",
        partition_value="2026-05-03",
        primary_key=["id"],
        skip_validation=True,
    )
    assert result.exists()


def test_atomic_writer_write_meta(tmp_path):
    from analysis_v2.store.parquet import AtomicWriter
    import pandas as pd

    writer = AtomicWriter(base_dir=str(tmp_path))
    df = pd.DataFrame({"key": ["a", "b"], "value": [1, 2]})
    result = writer.write_meta(table="test_meta", data=df)
    assert result.exists()
    assert "date=" not in str(result)


def test_partition_manager_lists_partitions(tmp_path):
    from analysis_v2.store.parquet import AtomicWriter, PartitionManager
    import pandas as pd

    writer = AtomicWriter(base_dir=str(tmp_path))
    df = pd.DataFrame({"x": [1]})
    writer.write(table="t", storage_layer="daily", data=df,
                 partition_by="date", partition_value="2026-05-03")
    writer.write(table="t", storage_layer="daily", data=df,
                 partition_by="date", partition_value="2026-05-04")

    pm = PartitionManager(base_dir=str(tmp_path))
    files_a = pm.list_partition_files("t", "daily", "date", "2026-05-03")
    files_b = pm.list_partition_files("t", "daily", "date", "2026-05-04")
    assert len(files_a) >= 1
    assert len(files_b) >= 1


def test_partition_manager_checks_existence(tmp_path):
    from analysis_v2.store.parquet import AtomicWriter, PartitionManager
    import pandas as pd

    writer = AtomicWriter(base_dir=str(tmp_path))
    df = pd.DataFrame({"x": [1]})
    writer.write(table="t", storage_layer="daily", data=df,
                 partition_by="date", partition_value="2026-05-03")

    pm = PartitionManager(base_dir=str(tmp_path))
    files_first = pm.list_partition_files("t", "daily", "date", "2026-05-03")
    assert len(files_first) >= 1

    writer.write(table="t", storage_layer="daily", data=df,
                 partition_by="date", partition_value="2026-05-04")
    files_first_again = pm.list_partition_files("t", "daily", "date", "2026-05-03")
    assert len(files_first_again) >= 1


def test_atomic_writer_dedup_actually_works(tmp_path):
    from analysis_v2.store.parquet import AtomicWriter
    import pandas as pd

    writer = AtomicWriter(base_dir=str(tmp_path))
    df = pd.DataFrame({"id": [1, 1, 2], "val": [10, 20, 30]})
    result = writer.write(
        table="test",
        storage_layer="daily",
        data=df,
        partition_by="date",
        partition_value="2026-05-03",
        primary_key=["id"],
    )
    read_back = pd.read_parquet(str(result))
    assert len(read_back) == 2
    assert set(read_back["id"]) == {1, 2}


def test_write_with_multiple_columns(tmp_path):
    from analysis_v2.store.parquet import AtomicWriter
    import pandas as pd

    writer = AtomicWriter(base_dir=str(tmp_path))
    df = pd.DataFrame({
        "name": ["alice", "bob"],
        "score": [3.14, 2.72],
        "count": [10, 20],
        "ts": pd.to_datetime(["2026-01-01", "2026-06-15"]),
    })
    result = writer.write(
        table="test",
        storage_layer="daily",
        data=df,
        partition_by="date",
        partition_value="2026-05-03",
        skip_validation=True,
    )
    read_back = pd.read_parquet(str(result))
    assert len(read_back) == 2
    assert list(read_back.columns) == ["name", "score", "count", "ts"]
