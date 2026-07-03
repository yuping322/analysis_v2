"""FactorBase.compute_batch multi-column consistency regression tests."""

from __future__ import annotations

import pandas as pd
import pytest

from analysis_v2.factors.base import FactorBase, FactorComputeError


class _MultiOutputFactor(FactorBase):
    """Synthetic factor returning DataFrames with configurable columns."""

    name = "test_multicol"

    def compute(self, symbol: str, **kwargs) -> pd.DataFrame:
        if symbol == "A":
            return pd.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]})
        return pd.DataFrame({"x": [1.0, 2.0], "z": [5.0, 6.0]})


class _ConsistentMultiOutputFactor(FactorBase):
    """Synthetic factor returning consistent DataFrames for all symbols."""

    name = "test_consistent_multicol"

    def compute(self, symbol: str, **kwargs) -> pd.DataFrame:
        return pd.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]})


@pytest.fixture
def no_data_source(monkeypatch):
    """Avoid heavy data-source initialization in synthetic compute_batch tests."""
    from analysis_v2.data.abstract_data_source import DataSourceContext

    monkeypatch.setattr(DataSourceContext, "get_data_source", lambda: None)


def test_multicol_column_mismatch_raises(no_data_source):
    """compute_batch must raise when different symbols return different columns."""
    f = _MultiOutputFactor()
    symbols = ["A", "B"]

    with pytest.raises(FactorComputeError, match="multi-column output mismatch"):
        f.compute_batch(symbols, serial=True, _skip_precheck=True)


def test_multicol_consistent_columns_succeeds(no_data_source):
    """compute_batch succeeds when all symbols return the same columns."""
    f = _ConsistentMultiOutputFactor()
    symbols = ["A", "B"]
    result = f.compute_batch(symbols, serial=True, _skip_precheck=True)

    assert isinstance(result, pd.DataFrame)
    assert set(result.columns) == {"x_A", "x_B", "y_A", "y_B"}
