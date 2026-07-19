"""Tests for qsearch parity checker (ADR-0009 candidate)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from scripts.parity.check_qsearch_parity import (
    ParityConfig,
    ParityResult,
    compute_actual_metrics,
    evaluate_parity,
    load_close,
    load_config,
    load_weights,
    run_check,
)


# ─── Helpers ─────────────────────────────────────────────────────────────


def _toy_panel(
    n_dates: int = 252, n_symbols: int = 10, seed: int = 11,
) -> tuple[pd.DataFrame, pd.Index]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_dates)
    symbols = [f"S{i:03d}" for i in range(n_symbols)]
    close = pd.DataFrame(
        100 * np.exp(rng.normal(0, 0.01, (n_dates, n_symbols)).cumsum(axis=0)),
        index=dates,
        columns=symbols,
    )
    return close, dates


def _write_weights(path: Path, top_n: int, seed: int = 1) -> pd.DataFrame:
    close, dates = _toy_panel(seed=seed)
    symbols = close.columns
    weights = pd.DataFrame(0.0, index=dates, columns=symbols)
    chosen = list(symbols[:top_n])
    w = 1.0 / top_n
    for d in dates:
        for s in chosen:
            weights.at[d, s] = w
    path.parent.mkdir(parents=True, exist_ok=True)
    weights.to_parquet(path)
    return weights


def _write_close(path: Path, seed: int = 11) -> pd.DataFrame:
    close, _ = _toy_panel(seed=seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    close.to_parquet(path)
    return close


def _base_yaml_dict(
    weights_path: Path, close_path: Path,
    *, sharpe: float = 0.0, annual_return: float = 0.0,
    max_drawdown: float = 0.0, turnover_daily: float = 0.0,
) -> dict:
    """YAML fixture — expected_* are intentionally small (for tolerance tests)."""
    return {
        "strategy_name": "qsearch_prod_p1",
        "period": {"start": "2024-01-01", "end": "2024-12-31"},
        "weights_source": {"type": "parquet", "path": str(weights_path)},
        "close_source": {"type": "parquet", "path": str(close_path)},
        "costs": {
            "commission": 0.0003, "slippage": 0.0005, "stamp_tax": 0.0005,
        },
        "expected_results": {
            "sharpe": sharpe,
            "annual_return": annual_return,
            "max_drawdown": max_drawdown,
            "turnover_daily": turnover_daily,
        },
        "parity_tolerance": {
            "sharpe_abs": 100.0,           # deliberately huge so realistic data passes
            "annual_return_abs": 100.0,
            "max_drawdown_abs": 100.0,
            "turnover_daily_abs": 100.0,
        },
    }


# ─── Load + tolerance mechanics ─────────────────────────────────────────


def test_load_config_roundtrip(tmp_path):
    weights_path = tmp_path / "weights.parquet"
    close_path = tmp_path / "close.parquet"
    _write_weights(weights_path, top_n=8)
    _write_close(close_path)
    yaml_path = tmp_path / "parity.yaml"
    yaml_path.write_text(yaml.safe_dump(_base_yaml_dict(weights_path, close_path)))

    cfg = load_config(yaml_path)
    assert isinstance(cfg, ParityConfig)
    assert cfg.strategy_name == "qsearch_prod_p1"
    assert cfg.period["start"] == "2024-01-01"
    assert cfg.costs.commission == pytest.approx(0.0003)
    assert cfg.parity_tolerance["sharpe_abs"] == 100.0


def test_load_weights_and_close_filters_period(tmp_path):
    weights_path = tmp_path / "weights.parquet"
    close_path = tmp_path / "close.parquet"
    weights = _write_weights(weights_path, top_n=8)
    _write_close(close_path)

    yaml_path = tmp_path / "parity.yaml"
    payload = _base_yaml_dict(weights_path, close_path)
    payload["period"] = {"start": "2024-04-01", "end": "2024-08-31"}
    yaml_path.write_text(yaml.safe_dump(payload))

    cfg = load_config(yaml_path)
    w = load_weights(cfg)
    c = load_close(cfg)
    assert w.index.min() >= pd.Timestamp("2024-04-01")
    assert c.index.max() <= pd.Timestamp("2024-08-31")


def test_evaluate_parity_passes_within_tolerance(tmp_path):
    weights_path = tmp_path / "weights.parquet"
    close_path = tmp_path / "close.parquet"
    _write_weights(weights_path, top_n=8)
    _write_close(close_path)
    yaml_path = tmp_path / "parity.yaml"
    # All expected metrics = 0.0, tolerance 100.0 → guaranteed PASS.
    yaml_path.write_text(yaml.safe_dump(_base_yaml_dict(weights_path, close_path)))

    cfg = load_config(yaml_path)
    result = evaluate_parity(cfg)
    assert isinstance(result, ParityResult)
    assert result.passed
    assert result.violations == []
    assert set(result.actual) == {"sharpe", "annual_return",
                                    "max_drawdown", "turnover_daily"}


def test_evaluate_parity_detects_out_of_tolerance_sharpe(tmp_path):
    weights_path = tmp_path / "weights.parquet"
    close_path = tmp_path / "close.parquet"
    _write_weights(weights_path, top_n=8)
    _write_close(close_path)

    payload = _base_yaml_dict(weights_path, close_path)
    payload["expected_results"]["sharpe"] = 99.0  # unrealistic expectation
    payload["parity_tolerance"]["sharpe_abs"] = 0.05
    yaml_path = tmp_path / "parity.yaml"
    yaml_path.write_text(yaml.safe_dump(payload))

    cfg = load_config(yaml_path)
    result = evaluate_parity(cfg)
    assert not result.passed
    assert any("sharpe" in v for v in result.violations)


# ─── execute_weights integration ────────────────────────────────────────


def test_compute_actual_metrics_returns_four_metrics(tmp_path):
    from analysis_v2.backtesting.cost_model import TradingCosts

    weights_path = tmp_path / "weights.parquet"
    close_path = tmp_path / "close.parquet"
    weights = _write_weights(weights_path, top_n=8)
    close = _write_close(close_path)
    metrics = compute_actual_metrics(
        weights, close, TradingCosts(commission=0.0003, slippage=0.0005,
                                      stamp_tax=0.0005),
    )
    assert set(metrics) == {"sharpe", "annual_return", "max_drawdown",
                             "turnover_daily"}
    assert isinstance(metrics["sharpe"], float)
    assert isinstance(metrics["annual_return"], float)
    assert isinstance(metrics["max_drawdown"], float)
    assert metrics["max_drawdown"] <= 0.0  # drawdown is non-positive


# ─── CLI smoke test ─────────────────────────────────────────────────────


def test_run_check_exits_zero_on_pass(tmp_path, capsys):
    weights_path = tmp_path / "weights.parquet"
    close_path = tmp_path / "close.parquet"
    _write_weights(weights_path, top_n=8)
    _write_close(close_path)
    yaml_path = tmp_path / "parity.yaml"
    yaml_path.write_text(yaml.safe_dump(_base_yaml_dict(weights_path, close_path)))

    rc = run_check(yaml_path)
    out = capsys.readouterr().out
    assert rc == 0
    assert "PARITY" in out.upper() or "Parity" in out
    assert "PASS" in out


def test_run_check_exits_one_on_fail(tmp_path, capsys):
    weights_path = tmp_path / "weights.parquet"
    close_path = tmp_path / "close.parquet"
    _write_weights(weights_path, top_n=8)
    _write_close(close_path)
    payload = _base_yaml_dict(weights_path, close_path)
    payload["expected_results"]["sharpe"] = 99.0
    payload["parity_tolerance"]["sharpe_abs"] = 0.01
    yaml_path = tmp_path / "parity.yaml"
    yaml_path.write_text(yaml.safe_dump(payload))

    rc = run_check(yaml_path)
    out = capsys.readouterr().out
    assert rc == 1
    assert "FAIL" in out


def test_run_check_emits_json_when_flagged(tmp_path, capsys):
    weights_path = tmp_path / "weights.parquet"
    close_path = tmp_path / "close.parquet"
    _write_weights(weights_path, top_n=8)
    _write_close(close_path)
    yaml_path = tmp_path / "parity.yaml"
    yaml_path.write_text(yaml.safe_dump(_base_yaml_dict(weights_path, close_path)))

    rc = run_check(yaml_path, json_out=True)
    out = capsys.readouterr().out
    assert rc == 0
    payload = json.loads(out)
    assert payload["strategy_name"] == "qsearch_prod_p1"
    assert payload["passed"] is True
    assert "actual" in payload and "expected" in payload
