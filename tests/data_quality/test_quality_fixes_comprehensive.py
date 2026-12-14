"""Comprehensive regression tests covering all data_quality code-quality fixes."""

from __future__ import annotations

import ast
import json
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import analysis_v2.core.config as core_config
from analysis_v2.data_quality import (
    _new_stack_shim,
    _terminal,
    adapter_audit,
    audit,
    availability,
    comparator,
    comparison_runner,
    consistency,
    coverage,
    doctor,
    freshness,
    inventory,
    report,
    scan,
    scoring_core,
    scoring_rules,
    sources,
    spot_check,
    symbols,
    trust,
)
from analysis_v2.data_quality.comparator import (
    ComparisonConfig,
    ComparisonSummary,
    Discrepancy,
    FieldRule,
    align_dataframes,
    compare_sources,
)
from analysis_v2.data_quality.sources import FetchResult



# ---------------------------------------------------------------------------
# 1. _terminal.py shared colorize
# ---------------------------------------------------------------------------


def test_terminal_colorize_wraps_ansi_codes() -> None:
    assert _terminal.colorize("OK", "green") == "\033[32mOK\033[0m"
    assert _terminal.colorize("plain", "unknown") == "\033[0mplain\033[0m"


# ---------------------------------------------------------------------------
# 2. _new_stack_shim.py: count inference & truncation + deterministic mapping
# ---------------------------------------------------------------------------


def test_shim_infers_start_date_and_truncates_when_count_given() -> None:
    captured: dict[str, Any] = {}

    class _FakeSource:
        def fetch(
            self,
            table: str,
            start_date: str | None,
            end_date: str | None,
            symbols_arg: list[str] | None,
            adjust: str | None,
        ) -> pd.DataFrame:
            captured["table"] = table
            captured["start_date"] = start_date
            captured["end_date"] = end_date
            captured["symbols"] = symbols_arg
            captured["adjust"] = adjust
            return pd.DataFrame(
                {"date": [f"2026-01-{i:02d}" for i in range(1, 21)], "close": range(20)}
            )

    adapter = _new_stack_shim._SourceAdapter("fake", _FakeSource())
    df = adapter.get_stock_daily(symbol="000001.SZ", count=5, end_date="2026-01-20")
    assert len(df) == 5
    assert captured["start_date"] is not None
    assert captured["start_date"] < "2026-01-20"


def test_shim_method_to_table_is_deterministic() -> None:
    m1 = _new_stack_shim._method_to_table()
    m2 = _new_stack_shim._method_to_table()
    assert m1 == m2
    assert "get_stock_daily" in m1


# ---------------------------------------------------------------------------
# 3. sources.py: DataFrame truth-value safety & empty sources guard
# ---------------------------------------------------------------------------


def test_fetch_from_sources_empty_list_returns_empty_dict() -> None:
    assert sources.fetch_from_sources([], "get_stock_daily") == {}


def test_fetch_from_sources_empty_dataframe_no_truth_error(monkeypatch: pytest.MonkeyPatch) -> None:
    class _EmptySource:
        def is_available(self) -> bool:
            return True

        def get_stock_daily(self, **_kwargs: Any) -> pd.DataFrame:
            return pd.DataFrame()

    monkeypatch.setattr(sources, "create_source", lambda _name: _EmptySource())
    res = sources.fetch_from_sources(["mock_src"], "get_stock_daily", per_source_timeout=5)
    assert "mock_src" in res
    assert res["mock_src"].error == "Empty result"
    assert isinstance(res["mock_src"].data, pd.DataFrame)
    assert res["mock_src"].data.empty


# ---------------------------------------------------------------------------
# 4. availability.py: timeout forwarding, exception recording, empty sources
# ---------------------------------------------------------------------------


def test_availability_empty_sources_returns_empty_dict() -> None:
    assert availability.check_sources(sources=[]) == {}


def test_availability_records_is_available_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    class _BrokenSource:
        def is_available(self) -> bool:
            msg = "token expired"
            raise RuntimeError(msg)

    monkeypatch.setattr(sources, "create_source", lambda _name: _BrokenSource())
    res = availability.check_sources(sources=["broken"])
    assert res["broken"].available is False
    assert res["broken"].error is not None
    assert "token expired" in res["broken"].error


def test_availability_forwards_per_source_timeout_in_fetch_test(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}

    def _fake_fetch(
        src_list: list[str], method: str, *args: Any, **kwargs: Any
    ) -> dict[str, FetchResult]:
        seen["src_list"] = src_list
        seen["method"] = method
        seen["args"] = args
        seen["kwargs"] = kwargs
        return {src_list[0]: FetchResult(src_list[0], pd.DataFrame({"close": [1.0]}), None, 0.1)}

    monkeypatch.setattr(sources, "fetch_from_sources", _fake_fetch)
    res = availability.check_sources(sources=["s1"], fetch_test=True, per_source_timeout=7)
    assert res["s1"].available is True
    assert seen["kwargs"]["per_source_timeout"] == 7
    assert "start_date" in seen["kwargs"]


# ---------------------------------------------------------------------------
# 5. freshness.py: quarterly stale threshold & UTC alignment
# ---------------------------------------------------------------------------


def test_freshness_quarterly_stale_with_few_partitions() -> None:
    assert freshness.MIN_PARTITIONS_FOR_STALE["quarterly"] == 4
    assert freshness.is_stale(120, "quarterly", n_partitions=6) is True
    assert freshness.is_stale(120, "quarterly", n_partitions=2) is False


# ---------------------------------------------------------------------------
# 6. comparison_runner.py: date-range methods pass start_date & end_date
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("config_key", "method_name"),
    [
        ("north_money", "get_north_money"),
        ("margin_trading", "get_margin_trading"),
        ("industry_daily", "get_industry_daily"),
        ("dragon_tiger", "get_dragon_tiger_list"),
        ("fund_nav", "get_fund_nav"),
    ],
)
def test_comparison_runner_date_range_methods_forward_dates(
    monkeypatch: pytest.MonkeyPatch, config_key: str, method_name: str
) -> None:
    captured: dict[str, Any] = {}

    def _fake_fetch(
        src_list: list[str], m: str, *_args: Any, **kwargs: Any
    ) -> dict[str, FetchResult]:
        captured["method"] = m
        captured["kwargs"] = kwargs
        return {s: FetchResult(s, pd.DataFrame(), "Empty result", 0.01) for s in src_list}

    monkeypatch.setattr(comparison_runner, "fetch_from_sources", _fake_fetch)
    assert method_name in comparison_runner._DATE_RANGE_METHODS
    if config_key in comparison_runner.ALL_CONFIGS:
        comparison_runner.run_comparison(
            config_key,
            symbols=["000001.SZ"],
            sources=["a", "b"],
            start_date="2026-01-01",
            end_date="2026-01-10",
        )
        assert captured["kwargs"]["start_date"] == "2026-01-01"
        assert captured["kwargs"]["end_date"] == "2026-01-10"


# ---------------------------------------------------------------------------
# 7. symbols.py: scans only latest max_partitions
# ---------------------------------------------------------------------------


def test_symbols_scans_only_latest_partitions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    daily_dir = tmp_path / "daily" / "stock_daily"
    for idx, dt in enumerate(["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"]):
        pdir = daily_dir / f"date={dt}"
        pdir.mkdir(parents=True)
        pd.DataFrame({"symbol": [f"00000{idx}.SZ"]}).to_parquet(pdir / "data.parquet")

    monkeypatch.setattr(core_config, "MARKET_DATA_DIR", tmp_path)
    got = symbols.get_all_stock_symbols(max_partitions=2)
    assert got == ["000002.SZ", "000003.SZ"]


# ---------------------------------------------------------------------------
# 8. comparator.py: non-mutating _find_date_col, cross-col/dtype align, NaN pass_rate
# ---------------------------------------------------------------------------


def test_comparator_find_date_col_does_not_mutate_index() -> None:
    idx = pd.date_range("2026-01-01", periods=3, name="custom_dt")
    df = pd.DataFrame({"close": [10.0, 11.0, 12.0]}, index=idx)
    col = comparator._find_date_col(df)
    assert col == "custom_dt"
    assert df.index.name == "custom_dt"
    assert "custom_dt" not in df.columns


def test_comparator_aligns_cross_column_and_cross_dtype_dates() -> None:
    df_a = pd.DataFrame(
        {"date": pd.to_datetime(["2026-01-02", "2026-01-03"]), "close": [10.0, 11.0]}
    )
    df_b = pd.DataFrame(
        {"trade_date": ["2026-01-02 00:00:00", "2026-01-03"], "close": [10.0, 11.0]}
    )
    aligned = align_dataframes(
        {
            "a": FetchResult("a", df_a, None, 0.1),
            "b": FetchResult("b", df_b, None, 0.1),
        }
    )
    assert len(aligned["a"]) == 2
    assert len(aligned["b"]) == 2
    assert list(comparator._normalize_date_series(aligned["a"]["date"])) == [
        "2026-01-02",
        "2026-01-03",
    ]
    assert list(comparator._normalize_date_series(aligned["b"]["trade_date"])) == [
        "2026-01-02",
        "2026-01-03",
    ]


def test_comparator_pass_rate_is_nan_when_no_valid_checks() -> None:
    cfg = ComparisonConfig(method="get_stock_daily", label="test", fields={"close": FieldRule()})
    summary = ComparisonSummary(
        config=cfg,
        symbol="000001.SZ",
        source_results={},
        total_checks=2,
        passed_checks=0,
        failed_checks=0,
        missing_data_count=2,
    )
    assert math.isnan(summary.pass_rate)


def test_compare_sources_cross_dtype_passes() -> None:
    cfg = ComparisonConfig(
        method="get_stock_daily",
        label="stock_daily",
        fields={"close": FieldRule(rel_tol=0.01)},
    )
    res_a = FetchResult(
        "a",
        pd.DataFrame({"date": pd.to_datetime(["2026-01-02"]), "close": [10.0]}),
        None,
        0.1,
    )
    res_b = FetchResult(
        "b",
        pd.DataFrame({"trade_date": ["2026-01-02"], "close": [10.05]}),
        None,
        0.2,
    )
    summary = compare_sources({"a": res_a, "b": res_b}, cfg, symbol="000001.SZ")
    assert summary.comparable is True
    assert summary.passed_checks == 1
    assert summary.pass_rate == 1.0


# ---------------------------------------------------------------------------
# 9. consistency.py: default method, legacy alias, JSON-safe NaN
# ---------------------------------------------------------------------------


def test_consistency_resolve_config_key_and_json_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    assert consistency._resolve_config_key("stock_daily") == "stock_daily"
    assert consistency._resolve_config_key("get_stock_daily") == "stock_daily"

    df_a = pd.DataFrame({"date": ["2026-01-02", "2026-01-03"], "close": [10.0, 10.0]})
    df_b = pd.DataFrame({"trade_date": ["2026-01-02", "2026-01-03"], "close": [10.0, 10.0]})
    monkeypatch.setattr(
        consistency,
        "fetch_from_sources",
        lambda *_a, **_kw: {
            "a": FetchResult("a", df_a, None, 0.1),
            "b": FetchResult("b", df_b, None, 0.1),
        },
    )
    corr_res = consistency.check_timeseries_correlation("000001.SZ", ["a", "b"])
    serialized = json.dumps(corr_res)
    assert '"pearson_r": null' in serialized


# ---------------------------------------------------------------------------
# 10. trust.py: inaccurate source penalized & real stats computed
# ---------------------------------------------------------------------------


def test_trust_matrix_penalizes_inaccurate_source(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = ComparisonConfig(
        method="get_stock_daily", label="stock_daily", fields={"close": FieldRule()}
    )
    disc_fail = Discrepancy(
        symbol="000001.SZ",
        date="2026-01-02",
        field="close",
        source_a="good_a",
        source_b="bad_c",
        value_a=10.0,
        value_b=25.0,
        abs_diff=15.0,
        rel_diff=1.5,
        within_tolerance=False,
    )
    summary = ComparisonSummary(
        config=cfg,
        symbol="000001.SZ",
        source_results={
            "good_a": FetchResult("good_a", pd.DataFrame({"close": [10.0]}), None, 0.2),
            "good_b": FetchResult("good_b", pd.DataFrame({"close": [10.0]}), None, 0.3),
            "bad_c": FetchResult("bad_c", pd.DataFrame({"close": [25.0]}), None, 0.4),
        },
        discrepancies=[disc_fail],
        total_checks=2,
        passed_checks=1,
        failed_checks=1,
    )
    monkeypatch.setattr(trust, "available_sources", lambda: ["good_a", "good_b", "bad_c"])
    monkeypatch.setattr(trust, "run_comparison", lambda *_a, **_kw: [summary])

    matrix = trust.generate_trust_matrix(test_symbols={"stock_daily": ["000001.SZ"]}, n_samples=1)
    entry = matrix["stock_daily"]["scores"]
    assert entry["bad_c"]["failed"] == 1
    assert entry["good_b"]["failed"] == 0
    assert entry["bad_c"]["score"] == 0.0
    assert entry["good_a"]["avg_response_ms"] > 0


# ---------------------------------------------------------------------------
# 11. report.py: non-comparable & NaN handling + notes vs anomalies
# ---------------------------------------------------------------------------


def test_report_handles_nan_and_separates_notes(tmp_path: Path) -> None:
    cfg = ComparisonConfig(
        method="get_stock_daily", label="stock_daily", fields={"close": FieldRule()}
    )
    uncomp = ComparisonSummary(
        config=cfg,
        symbol="000001.SZ",
        source_results={"a": FetchResult("a", pd.DataFrame({"close": [10.0]}), None, 0.1)},
        not_comparable_reason="only 1 source",
    )
    out = tmp_path / "rep.md"
    report.write_report_to_md([uncomp], str(out))
    text = out.read_text(encoding="utf-8")
    assert "N/A" in text

    spot_out = tmp_path / "spot.md"
    report.write_spot_check_report(
        [
            {
                "title": "test_check",
                "notes": ["All good"],
                "anomalies": [],
            }
        ],
        str(spot_out),
    )
    spot_text = spot_out.read_text(encoding="utf-8")
    assert "All good" in spot_text
    assert "⚠️" not in spot_text


# ---------------------------------------------------------------------------
# 12. audit.py: TableAudit.status, fix_partition, _even_sample, write_audit_log
# ---------------------------------------------------------------------------


def test_table_audit_status_no_vacuous_truth() -> None:
    unfixable = audit.Issue("t", "date=2026-01-01", "empty", "high", "empty file", fixable=False)
    ta_unfix = audit.TableAudit("t", issues=[unfixable])
    assert ta_unfix.status == "ISSUES"

    fixable_done = audit.Issue(
        "t",
        "date=2026-01-01",
        "column_rename",
        "medium",
        "rename col",
        fixable=True,
        fix_applied=True,
    )
    ta_mixed = audit.TableAudit("t", issues=[unfixable, fixable_done])
    assert ta_mixed.status == "ISSUES"

    ta_fixed = audit.TableAudit("t", issues=[fixable_done])
    assert ta_fixed.status == "FIXED"


def test_audit_even_sample_n_one() -> None:
    assert audit._even_sample(10, 1) == [9]
    assert audit._even_sample(10, 3) == [0, 4, 9]


def test_audit_fix_partition_rename_collision_and_date32(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ppath = tmp_path / "data.parquet"
    df = pd.DataFrame(
        {
            "old_col": [1.0, 2.0],
            "new_col": [3.0, 4.0],
            "report_date": pd.to_datetime(["2025-12-31", "2026-03-31"]),
            "symbol": ["000001", "600000"],
        }
    )
    df.to_parquet(ppath, index=False)

    monkeypatch.setitem(audit._RENAME_HINTS, "financial_income", {"old_col": "new_col"})

    issues = [
        audit.Issue(
            "financial_income",
            "report_date=2025-12-31",
            "column_rename",
            "medium",
            "old_col -> new_col",
            fixable=True,
        ),
        audit.Issue(
            "financial_income",
            "report_date=2025-12-31",
            "date_type",
            "medium",
            "report_date is string",
            fixable=True,
        ),
        audit.Issue(
            "financial_income",
            "report_date=2025-12-31",
            "symbol_format",
            "medium",
            "unnormalized symbol",
            fixable=True,
        ),
    ]
    log: list[dict[str, Any]] = []
    n_fixed = audit.fix_partition(issues, "financial_income", "report_date=2025-12-31", ppath, log)
    # Rename collides with existing new_col -> skipped; date32 + symbol applied -> 2
    assert n_fixed == 2
    assert issues[0].fix_applied is False
    assert issues[1].fix_applied is True
    assert issues[2].fix_applied is True

    schema = pq.read_schema(ppath)
    assert pa.types.is_date32(schema.field("report_date").type)
    fixed_df = pd.read_parquet(ppath)
    assert set(fixed_df["symbol"]) == {"000001.SZ", "600000.SH"}


def test_audit_write_audit_log_appends(tmp_path: Path) -> None:
    log_path = tmp_path / "audit.jsonl"
    ta = audit.TableAudit("stock_daily", issues=[], partitions_scanned=1)
    audit.write_audit_log(
        [ta], [{"table": "stock_daily", "action": "first"}], log_path, dry_run=False
    )
    audit.write_audit_log(
        [ta], [{"table": "stock_daily", "action": "second"}], log_path, dry_run=False
    )
    lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line]
    assert len(lines) == 2
    assert lines[0]["action"] == "first"
    assert lines[1]["action"] == "second"


# ---------------------------------------------------------------------------
# 13. doctor.py: parse error -> UNHEALTHY, severity mapping, timeout handling
# ---------------------------------------------------------------------------


def test_doctor_parse_error_triggers_unhealthy() -> None:
    err_res = doctor._parse_error_result(1, "bad json", "traceback")
    assert err_res.critical == 1
    assert "parse_error" in err_res.extra
    rep = doctor.DoctorReport(
        verdict="HEALTHY",
        exit_code=0,
        timestamp="2026-01-01T00:00:00Z",
        schema_check=err_res,
        fields_check=doctor.CheckResult(),
        freshness_check=doctor.CheckResult(),
    )
    status, code = doctor._decide(rep)
    assert status == "UNHEALTHY"
    assert code == 2


def test_doctor_run_subcmd_handles_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    def _raise_timeout(*_a: Any, **_kw: Any) -> Any:
        raise subprocess.TimeoutExpired(cmd=["python"], timeout=1)

    monkeypatch.setattr(doctor.subprocess, "run", _raise_timeout)
    rc, out, err = doctor._run_subcmd("data", "status", timeout=1)
    assert rc == 124
    assert out == ""
    assert "timeout" in err.lower()


def test_doctor_check_schema_maps_high_medium_and_freshness_dedupes_stale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    schema_payload = json.dumps(
        {
            "tables_scanned": 2,
            "events": [
                {"table": "t1", "check": "empty", "severity": "high"},
                {"table": "t2", "check": "stale", "severity": "medium"},
            ],
        }
    )
    monkeypatch.setattr(doctor, "_run_subcmd", lambda *_a, **_kw: (0, schema_payload, ""))
    res = doctor._check_schema()
    assert res.critical == 1
    assert res.warning == 1

    fresh_payload = json.dumps(
        {
            "stale_tables": ["stock_daily"],
            "lagging_tables": ["stock_daily"],
            "tables": [{"table": "stock_daily", "status": "stale", "hours_behind": 0}],
        }
    )
    monkeypatch.setattr(doctor, "_run_subcmd", lambda *_a, **_kw: (0, fresh_payload, ""))
    fres = doctor._check_freshness()
    assert fres.warning == 1
    assert fres.extra["stale_tables"] == ["stock_daily"]


# ---------------------------------------------------------------------------
# 14. adapter_audit.py: branch NotImplementedError not misclassified as stub
# ---------------------------------------------------------------------------


def test_adapter_audit_classify_method_and_stem() -> None:
    src_stub = "def get_x(self):\n    '''doc'''\n    raise NotImplementedError('todo')\n"
    src_branch = (
        "def get_x(self, mode='a'):\n"
        "    if mode == 'bad':\n"
        "        raise NotImplementedError('unsupported')\n"
        "    return [1, 2, 3]\n"
    )
    fn_stub = ast.parse(src_stub).body[0]
    fn_branch = ast.parse(src_branch).body[0]
    assert isinstance(fn_stub, ast.FunctionDef)
    assert isinstance(fn_branch, ast.FunctionDef)
    assert adapter_audit.classify_method(fn_stub) == "notimpl"
    assert adapter_audit.classify_method(fn_branch) == "real"
    assert adapter_audit._stem_to_source("lixinger_data_adapter") == "lixinger"


# ---------------------------------------------------------------------------
# 15. coverage.py: partitioned quarterly/daily resolution & native int JSON
# ---------------------------------------------------------------------------


def test_coverage_resolves_partitioned_tables_and_json_serializes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdir = tmp_path / "daily" / "stock_daily" / "date=2026-01-02"
    pdir.mkdir(parents=True)
    pd.DataFrame(
        {"symbol": ["000001.SZ", "600000.SH"], "close": [10.0, 20.0], "pe_ratio": [8.5, None]}
    ).to_parquet(pdir / "data.parquet")

    monkeypatch.setattr(coverage, "MARKET_DATA_DIR", tmp_path)
    res = coverage.check_table(
        "stock_daily",
        path="daily/stock_daily",
        key_cols=["close", "pe_ratio"],
        min_coverage=80.0,
    )
    assert res["rows"] == 2
    assert res["symbols"] == 2
    assert res["cols"]["close"]["coverage"] == 100.0
    assert res["cols"]["pe_ratio"]["coverage"] == 50.0
    json.dumps(res)


# ---------------------------------------------------------------------------
# 16. scan.py: parameterized DuckDB path with apostrophe & event layer
# ---------------------------------------------------------------------------


def test_scan_handles_apostrophe_path_and_event_layer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    quoted_root = tmp_path / "team's_data"
    pdir = quoted_root / "event" / "dividend" / "date=2026-01-02"
    pdir.mkdir(parents=True)
    pd.DataFrame({"symbol": ["000001.SZ", "600000.SH"], "cash_div": [1.2, None]}).to_parquet(
        pdir / "data.parquet"
    )
    monkeypatch.setattr(scan, "MARKET_DATA_DIR", quoted_root)
    monkeypatch.setitem(scan._LAYER_DIRS, "event", quoted_root / "event")

    con = duckdb.connect()
    try:
        res = scan.scan_table(con, "dividend", "event", latest_only=True)
    finally:
        con.close()
    assert "error" not in res
    assert res["rows"] == 2
    assert res["columns"]["cash_div"]["null_count"] == 1


# ---------------------------------------------------------------------------
# 17. inventory.py: pure-Python _size_mb, missing DATA_CACHE_DIR, cross-layer key
# ---------------------------------------------------------------------------


def test_inventory_size_mb_and_missing_cache_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    f = tmp_path / "sample.bin"
    f.write_bytes(b"0" * (2 * 1024 * 1024))
    assert inventory._size_mb(tmp_path) == 2.0

    monkeypatch.setattr(inventory, "DATA_CACHE_DIR", tmp_path / "nonexistent")
    assert inventory.scan_other() == {"total_mb": 0.0, "details": {}}


def test_inventory_preserves_none_stale_days_and_cross_layer_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    for layer in ("daily", "event"):
        pdir = tmp_path / layer / "shared_tbl" / f"date={today}"
        pdir.mkdir(parents=True)
        pd.DataFrame({"symbol": ["000001.SZ"]}).to_parquet(pdir / "data.parquet")

    monkeypatch.setattr(inventory, "MARKET_DATA_DIR", tmp_path)
    monkeypatch.setattr(inventory, "DATA_CACHE_DIR", tmp_path / "no_cache")
    monkeypatch.setattr(inventory, "FACTORS_DIR", tmp_path / "no_factors")
    monkeypatch.setattr(inventory, "AI_GEN_DIR", tmp_path / "no_ai")
    monkeypatch.setattr(inventory, "REPURCHASE_DIR", tmp_path / "no_repurchase")

    inv = inventory.build_inventory()
    assert "shared_tbl" in inv["daily"]
    assert "shared_tbl" in inv["event"]


# ---------------------------------------------------------------------------
# 18. scoring_rules.py & scoring_core.py: empty parquet, _locks skip, _fmt_num
# ---------------------------------------------------------------------------


def test_scoring_completeness_skips_private_dirs_and_handles_empty_parquet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "daily" / "_locks").mkdir(parents=True)
    pdir = tmp_path / "daily" / "stock_daily" / "date=2026-01-02"
    pdir.mkdir(parents=True)
    pd.DataFrame(
        {"symbol": pd.Series(dtype="str"), "close": pd.Series(dtype="float64")}
    ).to_parquet(pdir / "data.parquet")
    monkeypatch.setattr(core_config, "MARKET_DATA_DIR", tmp_path)

    res = scoring_rules.score_completeness()
    assert "_locks" not in res["tables"]
    assert "stock_daily" in res["tables"]
    assert res["tables"]["stock_daily"]["rows"] == 0


def test_scoring_core_fmt_num_handles_none_and_nan() -> None:
    assert scoring_core._fmt_num(None) == "N/A"
    assert scoring_core._fmt_num(float("nan")) == "N/A"
    assert scoring_core._fmt_num(1.23456, ".2f") == "1.23"
    assert scoring_core._fmt_num("text") == "text"


# ---------------------------------------------------------------------------
# 19. spot_check.py: notes vs anomalies, *.parquet glob, returns results
# ---------------------------------------------------------------------------


def test_spot_check_timeseries_separates_notes_and_checks_date(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeDS:
        def get_stock_daily(self, *_a: Any, **_kw: Any) -> pd.DataFrame:
            return pd.DataFrame(
                {
                    "symbol": ["000001.SZ"] * 5,
                    "date": [f"2026-01-0{i}" for i in range(1, 6)],
                    "close": [10.0, 10.5, 11.0, 11.2, 11.5],
                }
            )

    class _FakeCtx:
        @classmethod
        def get_data_source(cls) -> _FakeDS:
            return _FakeDS()

    import analysis_v2.data.context as ctx_mod

    monkeypatch.setattr(ctx_mod, "DataSourceContext", _FakeCtx)
    res = spot_check.spot_check_timeseries_completeness(
        ["000001.SZ"], end_date="2026-01-10", required_days=3
    )
    assert res["anomalies"] == []
    assert res["notes"]
    assert len(res["notes"]) >= 1


def test_doctor_check_freshness_parses_real_stale_dict_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = json.dumps(
        {
            "stale": [
                {"table": "stock_daily", "latest": "2026-12-11", "lag_hours": 50.5},
                {"table": "money_flow", "latest": "2026-12-11", "lag_hours": 50.5},
            ],
            "ok": [],
            "no_data": ["adj_factor"],
            "total_tables": 3,
        }
    )
    monkeypatch.setattr(doctor, "_run_subcmd", lambda *_a, **_kw: (1, payload, ""))
    res = doctor._check_freshness(max_lag_hours=48)
    assert res.warning == 2
    assert res.extra["stale_tables"] == ["money_flow", "stock_daily"]
    assert res.extra["no_data_count"] == 1


def test_freshness_clamps_future_beijing_date_to_zero(tmp_path: Path) -> None:
    future_date = (datetime.now(timezone.utc) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    (tmp_path / f"date={future_date}").mkdir()
    info = freshness.get_freshness(tmp_path, layer="daily")
    assert info.days_since == 0
    assert info.status == "fresh"


def test_audit_check_stale_handles_key_value_partition_and_none_manifest_fields() -> None:
    issues: list[audit.Issue] = []
    today = datetime(2026, 12, 13, tzinfo=timezone.utc)
    audit._check_stale(issues, "stock_daily", "date=2026-01-01", "daily", today)
    assert len(issues) == 1
    assert issues[0].check == "stale_data"

    # None started_at / None error in sync manifests must not raise TypeError
    m_daily, _ = audit._compute_missing_sync_dates(
        [{"plan": "daily", "started_at": None}],
        datetime(2026, 12, 7, tzinfo=timezone.utc),
        datetime(2026, 12, 11, tzinfo=timezone.utc),
    )
    assert len(m_daily) == 5
    assert audit._extract_sample_error({"s1": {"fail": [{"error": None}]}}) == ""


def test_compare_print_summary_handles_none_discrepancy_values(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from analysis_v2.data_quality import compare

    cfg = ComparisonConfig(method="get_stock_daily", label="日线", fields={"close": FieldRule()})
    bad_disc = Discrepancy(
        symbol="000001.SZ",
        date="2026-01-02",
        field="close",
        field_label="收盘价",
        source_a="a",
        source_b="b",
        value_a=None,  # type: ignore[arg-type]
        value_b=10.0,
        abs_diff=None,  # type: ignore[arg-type]
        rel_diff=None,  # type: ignore[arg-type]
        within_tolerance=False,
    )
    summary = ComparisonSummary(
        config=cfg,
        symbol="000001.SZ",
        source_results={
            "a": FetchResult("a", pd.DataFrame({"close": [10.0]}), None, 0.0),
            "b": FetchResult("b", pd.DataFrame({"close": [10.0]}), None, 0.2),
        },
        discrepancies=[bad_disc],
        total_checks=1,
        passed_checks=0,
        failed_checks=1,
    )
    compare.print_summary([summary])
    out = capsys.readouterr().out
    assert "N/A" in out
    assert "0.00s" in out


def test_spot_check_timeseries_isolates_per_symbol_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _PartialDS:
        def get_stock_daily(self, sym: str, *_a: Any, **_kw: Any) -> pd.DataFrame:
            if sym == "BAD.SZ":
                msg = "network reset"
                raise RuntimeError(msg)
            return pd.DataFrame(
                {
                    "symbol": [sym] * 5,
                    "date": [f"2026-01-0{i}" for i in range(1, 6)],
                    "close": [10.0, 10.1, 10.2, 10.3, 10.4],
                }
            )

    class _FakeCtx:
        @classmethod
        def get_data_source(cls) -> _PartialDS:
            return _PartialDS()

    import analysis_v2.data.context as ctx_mod

    monkeypatch.setattr(ctx_mod, "DataSourceContext", _FakeCtx)
    res = spot_check.spot_check_timeseries_completeness(
        ["BAD.SZ", "000001.SZ"], end_date="2026-01-10", required_days=3
    )
    assert len(res["anomalies"]) == 1
    assert "BAD.SZ" in res["anomalies"][0]
    assert res["notes"] == []


def test_source_registry_returns_copy_and_strips_whitespace_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from analysis_v2.data_quality.source_registry import registry

    srcs = registry.get_qa_sources(
        "stock_daily",
        available_only=False,
        exclude_hanging=False,
        exclude_missing_token=False,
    )
    srcs.append("mutated_fake")
    fresh_srcs = registry.get_qa_sources(
        "stock_daily",
        available_only=False,
        exclude_hanging=False,
        exclude_missing_token=False,
    )
    assert "mutated_fake" not in fresh_srcs

    monkeypatch.setenv("ANALYSIS_TUSHARE_TOKEN", "   ")
    assert registry._is_missing_token("tushare") is True
    assert registry.check_warnings(["tushare"])


def test_source_check_table_and_availability(monkeypatch: pytest.MonkeyPatch) -> None:
    from analysis_v2.data_quality import source_check
    from analysis_v2.data_quality.availability import SourceStatus

    monkeypatch.setattr(
        source_check,
        "check_sources",
        lambda srcs, **_kw: {
            s: SourceStatus(available=(s == "akshare"), error=None if s == "akshare" else "no token", elapsed=0.2)
            for s in srcs
        },
    )
    res = source_check.check_availability(sources=["akshare", "tushare"])
    assert res["akshare"]["available"] is True
    assert res["tushare"]["available"] is False
    table = source_check.to_table(res)
    assert "Summary: 1/2 available" in table


# ---------------------------------------------------------------------------
# 21. v5 deep bug hunt regressions
# ---------------------------------------------------------------------------


def test_comparator_inf_and_unparseable_strings_and_merge_col() -> None:
    rule = comparator.FieldRule(abs_tol=0.01, rel_tol=0.01)
    assert rule.within(float("inf"), float("inf")) is False
    assert rule.within(float("inf"), 10.0) is False

    ad, rd, ok = comparator.compare_field(float("inf"), 10.0, rule)
    assert not ok
    assert rd == 1.0
    assert ad == float("inf")

    # Existing _merge column must not crash compare_sources, and two unparseable
    # non-null strings must not be counted as passed_checks.
    df_a = pd.DataFrame(
        {"date": ["2026-01-02"], "close": ["ERR_A"], "_merge": ["left_only"]}
    )
    df_b = pd.DataFrame(
        {"date": ["2026-01-02"], "close": ["ERR_B"], "_merge": ["right_only"]}
    )
    res_map = {
        "a": sources.FetchResult("a", df_a, elapsed=0.0),
        "b": sources.FetchResult("b", df_b, elapsed=0.0),
    }
    summary = comparator.compare_sources(
        res_map, comparator.ComparisonConfig.for_stock_daily(), symbol="000001.SZ"
    )
    assert summary.total_checks == 1
    assert summary.passed_checks == 0
    assert summary.failed_checks == 1


def test_audit_symbol_normalize_tolerates_unparseable_and_weekly_handles_nulls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    df = pd.DataFrame({"symbol": ["000001", "BAD_SYM_$$$"]})
    issues = [audit.Issue("stock_daily", "2026-01-02", "symbol_format", "high", "bad", fixable=True)]
    log: list[dict[str, Any]] = []
    ctx = {
        "table": "stock_daily",
        "partition": "2026-01-02",
        "ppath": tmp_path / "data.parquet",
        "audit_log": log,
        "ts": "2026-01-02T00:00:00+00:00",
    }
    # Force _norm_symbol to raise on BAD_SYM_$$$
    orig_norm = audit._norm_symbol

    def _strict_norm(s: str) -> str:
        if "BAD" in s:
            msg = "bad symbol"
            raise ValueError(msg)
        return orig_norm(s)

    monkeypatch.setattr(audit, "_norm_symbol", _strict_norm)
    out_df, changed = audit._apply_symbol_normalize(df.copy(), issues, ctx)
    assert changed is True
    assert out_df["symbol"].iloc[0] == "000001.SZ"
    assert out_df["symbol"].iloc[1] == "BAD_SYM_$$$"

    # write_report creates parent directories
    nested_report = tmp_path / "nested" / "dir" / "audit.md"
    audit.write_report([], nested_report, today_str="2026-12-12", total_registered=1, did_fix=False)
    assert nested_report.exists()

    # build_weekly_gap_report handles JSON null fields in manifests and audit_log
    audit_dir = tmp_path / "audit_nulls"
    audit_dir.mkdir()
    now = datetime(2026, 12, 12, tzinfo=timezone.utc)
    (audit_dir / "sync_null.json").write_text(
        json.dumps(
            {
                "run_id": None,
                "plan": None,
                "started_at": "2026-12-11T10:00:00+00:00",
                "exit_code": 1,
                "ok": None,
                "fail": None,
                "duration_sec": None,
                "stages": None,
            }
        ),
        encoding="utf-8",
    )
    (audit_dir / "audit_log.jsonl").write_text(
        json.dumps(
            {
                "check": None,
                "fix_type": "column_rename",
                "severity": None,
                "detail": None,
                "timestamp": "2026-12-11T11:00:00+00:00",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(audit, "TEMP_AUDIT_DIR", audit_dir)
    rep = audit.build_weekly_gap_report(now=now)
    assert rep.manifests_count == 1
    assert rep.audit_entries_count == 1
    assert rep.failed_runs == 1


def test_report_writers_handle_none_nan_and_zero_elapsed(tmp_path: Path) -> None:
    cfg = comparator.ComparisonConfig.for_stock_daily()
    disc = comparator.Discrepancy(
        symbol="000001.SZ",
        date="2026-01-02",
        field="close",
        field_label="收盘价",
        source_a="a",
        source_b="b",
        value_a=None,  # type: ignore[arg-type]
        value_b=float("nan"),
        abs_diff=float("inf"),
        rel_diff=None,  # type: ignore[arg-type]
        within_tolerance=False,
    )
    summary = comparator.ComparisonSummary(
        config=cfg,
        symbol="000001.SZ",
        source_results={
            "a": sources.FetchResult("a", pd.DataFrame({"close": [10.0]}), elapsed=0.0),
            "b": sources.FetchResult("b", pd.DataFrame({"close": [11.0]}), elapsed=0.0),
        },
        discrepancies=[disc],
        total_checks=1,
        failed_checks=1,
    )
    md1 = Path(report.write_report_to_md([summary], str(tmp_path / "r1.md"))).read_text(encoding="utf-8")
    assert "0.00s" in md1
    assert "N/A" in md1

    md2 = Path(
        report.write_spot_check_report(
            [{"title": "t", "results": [summary], "anomalies": [], "notes": []}],
            str(tmp_path / "r2.md"),
        )
    ).read_text(encoding="utf-8")
    assert "N/A" in md2


def test_consistency_correlation_handles_string_dtype_and_nans(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    df_a = pd.DataFrame(
        {"date": ["2026-01-02", "2026-01-03", "2026-01-04"], "close": ["10.0", "11.0", "bad"]}
    )
    df_b = pd.DataFrame(
        {"date": ["2026-01-02", "2026-01-03", "2026-01-04"], "close": ["10.0", "11.0", "12.0"]}
    )
    monkeypatch.setattr(
        consistency,
        "fetch_from_sources",
        lambda *_a, **_kw: {
            "a": sources.FetchResult("a", df_a, elapsed=0.1),
            "b": sources.FetchResult("b", df_b, elapsed=0.1),
        },
    )
    out = consistency.check_timeseries_correlation("000001.SZ", ["a", "b"], end_date="2026-01-05")
    pair = out["correlations"]["a vs b"]
    assert pair["n_overlap"] == 2
    assert pair["pass"] is True


def test_scoring_core_isolates_dimension_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(scoring_core, "score_completeness", lambda: {"score": 1.0, "tables": {}})
    monkeypatch.setattr(
        scoring_core,
        "score_accuracy",
        lambda _n: (_ for _ in ()).throw(RuntimeError("api boom")),
    )
    monkeypatch.setattr(scoring_core, "score_freshness", lambda: {"score": 1.0, "latest_dates": {}})
    monkeypatch.setattr(scoring_core, "score_consistency", lambda _n: {"score": 1.0})
    monkeypatch.setattr(scoring_core, "score_availability", lambda: {"score": 1.0})

    out_path = Path(scoring_core.generate_quality_report(samples=2, output_dir=str(tmp_path)))
    assert out_path.exists()
    text = out_path.read_text(encoding="utf-8")
    assert "RuntimeError: api boom" in text


def test_sources_non_dataframe_and_whitespace_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANALYSIS_TUSHARE_TOKEN", "   ")
    monkeypatch.setattr(sources, "available_sources", lambda: ["tushare"])
    assert "tushare" in sources.sources_requiring_token()

    monkeypatch.setattr(sources, "_call_source_method", lambda *_a, **_kw: ([1, 2, 3], None))
    res = sources.fetch_from_sources(["fake"], "get_stock_daily", "000001.SZ")
    assert res["fake"].data is None
    assert "Unexpected return type" in (res["fake"].error or "")


def test_doctor_handles_non_dict_json_and_null_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(doctor, "_run_subcmd", lambda *_a, **_kw: (0, "null", ""))
    assert doctor._check_schema().is_critical
    assert doctor._check_fields().is_critical
    assert doctor._check_freshness().is_critical

    monkeypatch.setattr(
        doctor,
        "_run_subcmd",
        lambda *_a, **_kw: (
            0,
            json.dumps({"critical_count": None, "warning_count": None, "findings": None}),
            "",
        ),
    )
    fres = doctor._check_fields()
    assert fres.critical == 0
    assert fres.warning == 0
    assert fres.info == 0


def test_availability_fetch_test_timeout_sets_fetch_pass_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time as _time

    def _slow_fetch(name: str, _timeout: float) -> tuple[str, availability.SourceStatus]:
        _time.sleep(0.5)
        return name, availability.SourceStatus(True, None, 0.5, fetch_pass=True)

    monkeypatch.setattr(availability, "_check_one_fetch_test", _slow_fetch)
    res = availability.check_sources(["slow"], timeout=0.05, fetch_test=True)
    assert res["slow"].available is False
    assert res["slow"].fetch_pass is False


def test_trust_empty_sources_markdown() -> None:
    md = trust.format_trust_matrix({})
    assert "_暂无可评分的数据源_" in md
