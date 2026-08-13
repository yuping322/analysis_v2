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
    check_row_count_guard,
    enforce_quality_gate,
    enforce_row_count_guard,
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


# ═══════════════════════════════════════════════════════════════════
# P0 回归：行数护栏（07-25 事故——bulk 拉取被限流截断，14 行覆盖 5500 行
# 的分区，事故后只在 fetcher.py 一处加了阈值，本护栏下沉到写入层覆盖
# 全部 upsert_write 调用点）
# ═══════════════════════════════════════════════════════════════════


class TestRowCountGuard:
    def test_cold_start_no_baseline_never_flags(self, tmp_path):
        """新表/首次写入：样本数不足，不检查，只记录样本。"""
        baseline = tmp_path / "baselines.json"
        for i in range(3):  # 少于 _ROW_COUNT_MIN_SAMPLES=5
            issue = check_row_count_guard(
                5, "new_table", partition=f"2026-07-{10 + i}", baseline_path=baseline
            )
            assert issue is None

    def test_flags_severe_drop_after_baseline_established(self, tmp_path):
        baseline = tmp_path / "baselines.json"
        # 建立基线：连续 5 次都是 ~5500 行
        for i in range(5):
            check_row_count_guard(
                5500 + i,
                "stock_valuation",
                partition=f"2026-07-{10 + i}",
                baseline_path=baseline,
            )
        # 第 6 次骤降到 14 行（低于中位数 5500 的 50% 阈值）
        issue = check_row_count_guard(
            14, "stock_valuation", partition="2026-07-16", baseline_path=baseline
        )
        assert issue is not None
        assert issue.check == "row_count_drop"
        assert issue.severity == Severity.WARNING

    def test_does_not_flag_healthy_row_count(self, tmp_path):
        baseline = tmp_path / "baselines.json"
        for i in range(5):
            check_row_count_guard(
                5500 + i,
                "stock_valuation",
                partition=f"2026-07-{10 + i}",
                baseline_path=baseline,
            )
        issue = check_row_count_guard(
            5400, "stock_valuation", partition="2026-07-16", baseline_path=baseline
        )
        assert issue is None

    def test_does_not_flag_legitimate_small_incremental_merge(self, tmp_path):
        """单 symbol 增量更新 merge 后该分区仍是全量：不应误报。

        这正是行数护栏必须比对"合并后最终行数"而非"本次新到行数"的原因——
        upsert 的调用方在这里传入的是 merge 完成后的总行数。
        """
        baseline = tmp_path / "baselines.json"
        for i in range(5):
            check_row_count_guard(
                5500,
                "stock_daily",
                partition=f"2026-07-{10 + i}",
                baseline_path=baseline,
            )
        # 单 symbol 更新：merge 后行数仍是 5500（不是新到的那 1 行）
        issue = check_row_count_guard(
            5500, "stock_daily", partition="2026-07-16", baseline_path=baseline
        )
        assert issue is None

    def test_update_false_does_not_persist_sample(self, tmp_path):
        baseline = tmp_path / "baselines.json"
        check_row_count_guard(
            100, "t", partition="2026-07-10", baseline_path=baseline, update=False
        )
        assert not baseline.exists()

    def test_baseline_rolling_window_caps_at_max_samples(self, tmp_path):
        baseline = tmp_path / "baselines.json"
        for i in range(40):
            check_row_count_guard(
                100 + i, "t", partition=str(i), baseline_path=baseline
            )
        import json

        data = json.loads(baseline.read_text())
        assert len(data["t"]) <= 30  # _ROW_COUNT_MAX_SAMPLES


class TestEnforceRowCountGuard:
    def test_lenient_mode_does_not_raise(self, tmp_path, monkeypatch):
        monkeypatch.delenv("ANALYSIS_DATA_QUALITY_STRICT", raising=False)
        baseline = tmp_path / "baselines.json"
        for i in range(5):
            check_row_count_guard(5500, "t", partition=str(i), baseline_path=baseline)
        report = enforce_row_count_guard(14, "t", partition="x", baseline_path=baseline)
        assert report.has_critical  # 有 critical 但不抛异常

    def test_strict_mode_raises_on_severe_drop(self, tmp_path, monkeypatch):
        monkeypatch.setenv("ANALYSIS_DATA_QUALITY_STRICT", "1")
        baseline = tmp_path / "baselines.json"
        for i in range(5):
            check_row_count_guard(5500, "t", partition=str(i), baseline_path=baseline)
        with pytest.raises(DataQualityError):
            enforce_row_count_guard(14, "t", partition="x", baseline_path=baseline)

    def test_strict_mode_passes_healthy_row_count(self, tmp_path, monkeypatch):
        monkeypatch.setenv("ANALYSIS_DATA_QUALITY_STRICT", "1")
        baseline = tmp_path / "baselines.json"
        for i in range(5):
            check_row_count_guard(5500, "t", partition=str(i), baseline_path=baseline)
        report = enforce_row_count_guard(
            5480, "t", partition="x", baseline_path=baseline
        )
        assert report.passed


class TestPartitionColumnNotFalselyFlaggedAsNullPK:
    """回归：分区列同时是主键成员时，staged 文件读回校验不得误报 pk_null。

    hive 分区布局把分区列的值编码在目录名里，文件内该列读回来是全空的。
    `_staging_commit` 原来直接拿完整主键（如 stock_daily 的
    ['symbol','date','adjust']）去查空值，把这个结构性缺列误判成"主键为空、
    这些行会被丢弃"——宽松模式每次分区写入刷一条假 CRITICAL，
    ANALYSIS_DATA_QUALITY_STRICT=1 下更是直接拒绝掉全部分区写入
    （实测严格模式完全不可用），而实际落盘数据一行都没少。
    """

    @staticmethod
    def _table_def():
        from analysis_v2.schemas import _load_all_table_defs

        return {td.name: td for td in _load_all_table_defs()}["stock_daily"]

    @staticmethod
    def _rows() -> pd.DataFrame:
        return pd.DataFrame(
            {
                "symbol": ["000001.SZ", "600000.SH"],
                "date": pd.to_datetime(["2026-07-10", "2026-07-10"]),
                "open": [10.0, 20.0],
                "high": [11.0, 21.0],
                "low": [9.0, 19.0],
                "close": [10.5, 20.5],
                "volume": [1_000_000.0, 2_000_000.0],
                "amount": [1.05e7, 4.1e7],
                "adjust": ["none", "none"],
            }
        )

    def test_lenient_write_reports_no_pk_null(self, tmp_path, monkeypatch, caplog):
        monkeypatch.delenv("ANALYSIS_DATA_QUALITY_STRICT", raising=False)
        from analysis_v2.data import build_view

        td = self._table_def()
        view = build_view([td], base_dir=tmp_path)
        with caplog.at_level("WARNING"):
            view.manager.upsert_write(
                "stock_daily", self._rows(), partition_value="2026-07-10"
            )
        assert "pk_null" not in caplog.text, (
            f"分区列被误判为主键空值：\n{caplog.text}"
        )

    def test_strict_mode_accepts_clean_partitioned_write(self, tmp_path, monkeypatch):
        monkeypatch.setenv("ANALYSIS_DATA_QUALITY_STRICT", "1")
        from analysis_v2.data import build_view

        td = self._table_def()
        view = build_view([td], base_dir=tmp_path)
        # 修复前这里会抛 DataQualityError（pk_null），严格模式下无法写入任何分区表
        view.manager.upsert_write(
            "stock_daily", self._rows(), partition_value="2026-07-10"
        )
        back = view.manager.read("stock_daily")
        assert len(back) == 2
        assert back["date"].notna().all()
        assert set(back["symbol"]) == {"000001.SZ", "600000.SH"}
