"""写入时数据质量门测试（core/store/quality_gate.py）。"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from analysis_v2.core.store.quality_gate import (
    DataQualityError,
    QualityReport,
    Severity,
    audit_report,
    check_quality,
    enforce_quality_gate,
)


def _ohlcv(**overrides) -> pd.DataFrame:
    base = {
        "symbol": ["000001.SZ", "600000.SH"],
        "date": ["2026-07-10", "2026-07-10"],
        "open": [10.0, 20.0],
        "high": [11.0, 21.0],
        "low": [9.0, 19.0],
        "close": [10.5, 20.5],
        "volume": [1_000_000.0, 2_000_000.0],
        "amount": [1.05e7, 4.1e7],
    }
    base.update(overrides)
    return pd.DataFrame(base)


class TestCheckQuality:
    def test_clean_data_passes(self):
        report = check_quality(_ohlcv(), "stock_daily", primary_key=["symbol", "date"])
        assert report.passed
        assert not report.has_critical

    def test_empty_df_passes(self):
        report = check_quality(pd.DataFrame(), "stock_daily")
        assert report.passed
        assert report.rows == 0

    def test_none_df_passes(self):
        report = check_quality(None, "stock_daily")
        assert report.passed

    def test_pk_null_is_critical(self):
        df = _ohlcv(symbol=["000001.SZ", None])
        report = check_quality(df, "stock_daily", primary_key=["symbol", "date"])
        issues = {i.check: i for i in report.issues}
        assert "pk_null" in issues
        assert issues["pk_null"].severity == Severity.CRITICAL
        assert issues["pk_null"].count == 1
        assert report.has_critical

    def test_pk_duplicate_is_warning(self):
        df = _ohlcv(symbol=["000001.SZ", "000001.SZ"])
        report = check_quality(df, "stock_daily", primary_key=["symbol", "date"])
        issues = {i.check: i for i in report.issues}
        assert "pk_duplicate" in issues
        assert issues["pk_duplicate"].severity == Severity.WARNING
        assert not report.has_critical

    def test_ohlc_inconsistent(self):
        df = _ohlcv(high=[8.0, 21.0])  # high < low for first row
        report = check_quality(df, "stock_daily")
        issues = {i.check: i for i in report.issues}
        assert "ohlc_inconsistent" in issues
        assert issues["ohlc_inconsistent"].count == 1

    def test_nonpositive_price(self):
        df = _ohlcv(close=[0.0, 20.5], low=[0.0, 19.0])
        report = check_quality(df, "stock_daily")
        checks = {i.check for i in report.issues}
        assert "nonpositive_price" in checks

    def test_negative_volume_is_critical(self):
        df = _ohlcv(volume=[-100.0, 2_000_000.0])
        report = check_quality(df, "stock_daily")
        issues = {i.check: i for i in report.issues}
        assert "negative_value" in issues
        assert issues["negative_value"].severity == Severity.CRITICAL
        assert report.has_critical

    def test_high_null_ratio_on_critical_col(self):
        df = _ohlcv(close=[None, None])
        report = check_quality(df, "stock_daily")
        checks = {i.check for i in report.issues}
        assert "high_null_ratio" in checks

    def test_all_null_column_with_schema(self):
        df = _ohlcv(pe_ratio=[None, None])
        schema = {"symbol": "string", "date": "date", "pe_ratio": "float64"}
        report = check_quality(df, "stock_valuation", schema=schema)
        issues = {i.check: i for i in report.issues}
        assert "all_null_column" in issues
        assert issues["all_null_column"].severity == Severity.INFO

    def test_future_date_warning(self):
        df = _ohlcv(date=["2099-01-01", "2026-07-10"])
        report = check_quality(df, "stock_daily")
        checks = {i.check for i in report.issues}
        assert "date_out_of_range" in checks

    def test_ancient_date_warning(self):
        df = _ohlcv(date=["1900-01-01", "2026-07-10"])
        report = check_quality(df, "stock_daily")
        checks = {i.check for i in report.issues}
        assert "date_out_of_range" in checks

    def test_unit_suspect_volume(self):
        # 全部行 volume < 100（>5% 阈值）→ 疑似手→股未换算
        df = _ohlcv(volume=[10.0, 20.0])
        report = check_quality(df, "stock_daily")
        checks = {i.check for i in report.issues}
        assert "unit_suspect" in checks

    def test_unit_suspect_not_triggered_by_few_rows(self):
        # 20 行中仅 1 行小值（5%）→ 不报
        n = 20
        vol = [1_000_000.0] * n
        vol[0] = 50.0
        df = pd.DataFrame(
            {
                "symbol": [f"{i:06d}.SZ" for i in range(n)],
                "date": ["2026-07-10"] * n,
                "volume": vol,
            }
        )
        report = check_quality(df, "stock_daily")
        checks = {i.check for i in report.issues}
        assert "unit_suspect" not in checks

    def test_string_primary_key_accepted(self):
        df = _ohlcv()
        report = check_quality(df, "stock_daily", primary_key="symbol")
        assert isinstance(report, QualityReport)


class TestEnforceQualityGate:
    def test_lenient_mode_does_not_raise(self, monkeypatch):
        monkeypatch.delenv("ANALYSIS_DATA_QUALITY_STRICT", raising=False)
        df = _ohlcv(volume=[-100.0, 2_000_000.0])
        report = enforce_quality_gate(df, "stock_daily")
        assert report.has_critical  # 有 critical 但不抛异常

    def test_strict_mode_raises_on_critical(self, monkeypatch):
        monkeypatch.setenv("ANALYSIS_DATA_QUALITY_STRICT", "1")
        df = _ohlcv(volume=[-100.0, 2_000_000.0])
        with pytest.raises(DataQualityError) as exc_info:
            enforce_quality_gate(df, "stock_daily")
        assert exc_info.value.report.has_critical

    def test_strict_mode_passes_clean_data(self, monkeypatch):
        monkeypatch.setenv("ANALYSIS_DATA_QUALITY_STRICT", "1")
        report = enforce_quality_gate(_ohlcv(), "stock_daily")
        assert report.passed

    def test_strict_mode_warning_only_does_not_raise(self, monkeypatch):
        monkeypatch.setenv("ANALYSIS_DATA_QUALITY_STRICT", "1")
        df = _ohlcv(high=[8.0, 21.0])  # 仅 warning 级问题
        report = enforce_quality_gate(df, "stock_daily")
        assert not report.has_critical


class TestAuditReport:
    def test_audit_writes_jsonl(self, tmp_path):
        df = _ohlcv(volume=[-100.0, 2_000_000.0])
        report = check_quality(df, "stock_daily", partition="2026-07-10")
        audit_report(report, audit_dir=tmp_path)
        files = list(tmp_path.glob("*.jsonl"))
        assert len(files) == 1
        record = json.loads(files[0].read_text().strip())
        assert record["table"] == "stock_daily"
        assert record["partition"] == "2026-07-10"
        assert any(i["check"] == "negative_value" for i in record["issues"])

    def test_audit_skips_clean_report(self, tmp_path):
        report = check_quality(_ohlcv(), "stock_daily")
        audit_report(report, audit_dir=tmp_path)
        assert not list(tmp_path.glob("*.jsonl"))

    def test_info_only_report_not_actionable(self):
        """可选列全空（INFO 级）不应触发审计（enforce 路径按 has_actionable 过滤）。"""
        df = _ohlcv(pe_ratio=[None, None])
        schema = {"symbol": "string", "date": "date", "pe_ratio": "float64"}
        report = check_quality(df, "stock_valuation", schema=schema)
        info_only = [i for i in report.issues if i.check == "all_null_column"]
        assert info_only  # 检查项存在
        # pe_ratio 也是关键列，会同时触发 high_null_ratio（WARNING）
        # 构造仅 INFO 的场景：全空列不属于关键列
        df2 = _ohlcv(extra_col=[None, None])
        schema2 = {"symbol": "string", "date": "date", "extra_col": "float64"}
        report2 = check_quality(df2, "t", schema=schema2)
        assert not report2.has_actionable
        assert not report2.passed
