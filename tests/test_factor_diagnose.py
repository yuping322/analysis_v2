"""Tests for `analysis-v2 factor diagnose` CLI command."""

from __future__ import annotations

import argparse
import json
import math
from io import StringIO
from contextlib import redirect_stdout

import pandas as pd
import pytest

from analysis_v2.cli_commands.factor._diagnose_cmds import (
    _basic_stats,
    _cmd_diagnose,
    _resolve_date_range,
    _value_distribution,
)


def _build_parser() -> argparse.ArgumentParser:
    from analysis_v2.cli_commands import DOMAINS

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="domain", required=True)
    for d in DOMAINS:
        d.register(sub)
    return parser


def test_register_diagnose_subcommand() -> None:
    parser = _build_parser()
    args = parser.parse_args(["factor", "diagnose", "pb_ratio"])
    assert hasattr(args, "handler")
    assert callable(args.handler)
    assert args.name == "pb_ratio"


def test_resolve_date_range_with_date_arg() -> None:
    args = argparse.Namespace(date="2026-07-01", start=None, end=None)
    assert _resolve_date_range(args) == ("2026-07-01", "2026-07-01")


def test_resolve_date_range_with_start_end() -> None:
    args = argparse.Namespace(date=None, start="2026-01-01", end="2026-07-01")
    assert _resolve_date_range(args) == ("2026-01-01", "2026-07-01")


def test_basic_stats_empty_panel() -> None:
    stats = _basic_stats(pd.DataFrame())
    assert stats["n_dates"] == 0
    assert stats["nan_ratio"] == 1.0
    assert stats["unique_values"] == 0


def test_basic_stats_simple_panel() -> None:
    panel = pd.DataFrame(
        {"AAA": [1.0, 2.0, None], "BBB": [4.0, None, 6.0]},
        index=pd.to_datetime(["2026-06-01", "2026-06-02", "2026-06-03"]),
    )
    stats = _basic_stats(panel)
    assert stats["n_dates"] == 3
    assert stats["n_symbols"] == 2
    assert stats["unique_values"] == 4


def test_value_distribution_quantiles() -> None:
    panel = pd.DataFrame(
        {"A": list(range(1, 101))},
        index=pd.date_range("2026-01-01", periods=100),
    )
    dist = _value_distribution(panel)
    assert "1%" in dist
    assert "99%" in dist
    assert 1.0 == float(dist["1%"])
    assert 50.0 == float(dist["50%"])
    assert 100.0 == float(dist["100%"])


def test_value_distribution_empty_panel_returns_nan() -> None:
    dist = _value_distribution(pd.DataFrame())
    assert all(math.isnan(v) for v in dist.values())


@pytest.mark.slow
def test_cli_diagnose_missing_factor_returns_nonzero() -> None:
    parser = _build_parser()
    args = parser.parse_args(["factor", "diagnose", "definitely_not_a_factor_xyz"])
    buf = StringIO()
    with redirect_stdout(buf):
        rc = _cmd_diagnose(args)
    assert rc == 1
    assert "Error" in buf.getvalue() or "error" in buf.getvalue()


@pytest.mark.slow
def test_cli_diagnose_missing_factor_json_outputs_error() -> None:
    parser = _build_parser()
    args = parser.parse_args(
        ["factor", "diagnose", "definitely_not_a_factor_xyz", "--json"]
    )
    buf = StringIO()
    with redirect_stdout(buf):
        rc = _cmd_diagnose(args)
    assert rc == 1
    parsed = json.loads(buf.getvalue().strip())
    assert parsed["factor"] == "definitely_not_a_factor_xyz"
    assert "error" in parsed
