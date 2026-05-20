"""PanelData 统一面板数据容器测试"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis_v2.core.panel import PanelData


@pytest.fixture
def sample_df() -> pd.DataFrame:
    return pd.DataFrame({
        "date": ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"],
        "symbol": ["A", "B", "A", "B"],
        "close": [10.0, 20.0, 11.0, 22.0],
        "volume": [100, 200, 110, 220],
    })


@pytest.fixture
def sample_panel(sample_df: pd.DataFrame) -> PanelData:
    return PanelData(sample_df)


class TestConstruction:
    def test_from_dataframe(self, sample_df: pd.DataFrame):
        p = PanelData(sample_df)
        assert p.n_symbols == 2
        assert p.n_dates == 2
        assert p.n_fields == 2

    def test_missing_date_column(self):
        with pytest.raises(ValueError, match="missing date column"):
            PanelData(pd.DataFrame({"symbol": ["A"], "x": [1]}))

    def test_missing_symbol_column(self):
        with pytest.raises(ValueError, match="missing symbol column"):
            PanelData(pd.DataFrame({"date": ["2024-01-01"], "x": [1]}))

    def test_auto_sort(self, sample_df: pd.DataFrame):
        unsorted = sample_df.sample(frac=1).reset_index(drop=True)
        p = PanelData(unsorted)
        df = p.to_pandas()
        assert (df["date"].iloc[:2] == df["date"].iloc[:2].sort_values()).all()

    def test_copy_default(self, sample_df: pd.DataFrame):
        p = PanelData(sample_df, copy=True)
        assert not p._data is sample_df

    def test_no_copy_transform(self, sample_df: pd.DataFrame):
        p = PanelData(sample_df, copy=False)
        assert p.n_symbols == 2
        assert p.n_fields == 2


class TestProperties:
    def test_symbols(self, sample_panel: PanelData):
        assert sample_panel.symbols == ["A", "B"]

    def test_dates(self, sample_panel: PanelData):
        assert len(sample_panel.dates) == 2

    def test_fields(self, sample_panel: PanelData):
        assert "close" in sample_panel.fields
        assert "volume" in sample_panel.fields

    def test_shape(self, sample_panel: PanelData):
        assert sample_panel.shape == (4, 4)

    def test_empty(self):
        p = PanelData(pd.DataFrame(columns=["date", "symbol"]))
        assert p.empty

    def test_n_fields(self, sample_panel: PanelData):
        assert sample_panel.n_fields == 2

    def test_repr(self, sample_panel: PanelData):
        r = repr(sample_panel)
        assert "PanelData" in r
        assert "4 rows" in r
        assert "2 symbols" in r

    def test_head(self, sample_panel: PanelData):
        assert len(sample_panel.head(2)) == 2


class TestConversion:
    def test_to_pandas(self, sample_panel: PanelData):
        df = sample_panel.to_pandas()
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 4

    def test_to_polars(self, sample_panel: PanelData):
        try:
            pl = sample_panel.to_polars()
            assert len(pl) == 4
        except ImportError:
            pytest.skip("polars not installed")

    def test_to_wide(self, sample_panel: PanelData):
        wide = sample_panel.to_wide("close")
        assert isinstance(wide, pd.DataFrame)
        assert list(wide.columns) == ["A", "B"]
        assert wide.loc[wide.index[0], "A"] == 10.0


class TestAccess:
    def test_get(self, sample_panel: PanelData):
        s = sample_panel.get("close")
        assert isinstance(s, pd.Series)
        assert len(s) == 4

    def test_getitem_str(self, sample_panel: PanelData):
        sub = sample_panel["close"]
        assert isinstance(sub, PanelData)
        assert sub.fields == ["close"]

    def test_getitem_list(self, sample_panel: PanelData):
        sub = sample_panel[["close", "volume"]]
        assert sub.n_fields == 2

    def test_select_dates(self, sample_panel: PanelData):
        sub = sample_panel.select_dates(start="2024-01-02")
        assert sub.n_dates == 1

    def test_select_symbols(self, sample_panel: PanelData):
        sub = sample_panel.select_symbols(["A"])
        assert sub.n_symbols == 1
        assert sub.symbols == ["A"]


class TestComputation:
    def test_assign_series(self, sample_panel: PanelData):
        values = pd.Series([1.0, 2.0, 3.0, 4.0])
        p2 = sample_panel.assign("new_field", values)
        assert "new_field" in p2.fields
        assert p2.n_fields == 3

    def test_assign_ndarray(self, sample_panel: PanelData):
        arr = np.array([1.0, 2.0, 3.0, 4.0])
        p2 = sample_panel.assign("arr_field", arr)
        assert p2.get("arr_field").iloc[0] == 1.0

    def test_assign_length_mismatch(self, sample_panel: PanelData):
        with pytest.raises(ValueError, match="Length mismatch"):
            sample_panel.assign("bad", np.array([1.0, 2.0]))

    def test_drop_fields(self, sample_panel: PanelData):
        p2 = sample_panel.drop_fields(["volume"])
        assert "volume" not in p2.fields
        assert "close" in p2.fields

    def test_merge(self):
        p1 = PanelData(pd.DataFrame({
            "date": ["2024-01-01", "2024-01-01"],
            "symbol": ["A", "B"],
            "close": [10.0, 20.0],
        }))
        p2 = PanelData(pd.DataFrame({
            "date": ["2024-01-01", "2024-01-01"],
            "symbol": ["A", "B"],
            "volume": [100, 200],
        }))
        merged = p1.merge(p2)
        assert merged.n_fields == 2
        assert "close" in merged.fields
        assert "volume" in merged.fields

    def test_pipe(self, sample_panel: PanelData):
        def add_field(panel: PanelData) -> PanelData:
            return panel.assign("x2", panel.get("close") * 2)
        result = sample_panel.pipe(add_field)
        assert result.n_fields == 3

    def test_pipe_bad_return(self, sample_panel: PanelData):
        with pytest.raises(TypeError, match="must return PanelData"):
            sample_panel.pipe(lambda p: "not a panel")


class TestIO:
    def test_parquet_round_trip(self, sample_panel: PanelData):
        with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as f:
            path = f.name
        try:
            sample_panel.to_parquet(path)
            loaded = PanelData.from_parquet(path)
            assert loaded.n_symbols == sample_panel.n_symbols
            assert loaded.n_fields == sample_panel.n_fields
            assert loaded.n_dates == sample_panel.n_dates
        finally:
            Path(path).unlink(missing_ok=True)
