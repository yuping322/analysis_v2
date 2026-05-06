"""Tests for backtest validation."""
import pandas as pd
import pytest

from analysis_v2.backtesting.validation import BacktestValidator, ValidationError


def test_validation_error():
    e = ValidationError(errors=["test error"])
    assert "test error" in str(e)
    assert len(e.errors) == 1


def test_backtest_validator_init():
    v = BacktestValidator(strict=False)
    assert v is not None
    assert v.errors == []


def test_backtest_validator_empty_ok():
    v = BacktestValidator(strict=False)
    v.validate_ohlcv(pd.DataFrame())
    assert len(v.errors) > 0
