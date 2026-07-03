"""Tests for core/cli_output.py formatting functions.

8 functions: header, subheader, print_table, summary, done, progress, kv.
"""

import io
import sys
import pandas as pd
import pytest


@pytest.fixture
def cap_output():
    """Capture stdout and return as string."""
    buf = io.StringIO()
    old = sys.stdout
    sys.stdout = buf
    yield buf
    sys.stdout = old


class TestHeader:
    def test_header_basic(self, cap_output):
        from analysis_v2.core.cli_output import header
        header("test title")
        out = cap_output.getvalue()
        assert "test title" in out
        assert "=" in out

    def test_header_empty_title(self, cap_output):
        from analysis_v2.core.cli_output import header
        header("")
        out = cap_output.getvalue()
        assert "==" in out or "  " in out

    def test_header_custom_char(self, cap_output):
        from analysis_v2.core.cli_output import header
        header("title", char="-")
        out = cap_output.getvalue()
        assert "-" in out


class TestSubheader:
    def test_subheader_smoke(self, cap_output):
        from analysis_v2.core.cli_output import subheader
        subheader("test")
        out = cap_output.getvalue()
        assert "test" in out
        assert "─" in out


class TestPrintTable:
    def test_print_table_normal(self, cap_output):
        from analysis_v2.core.cli_output import print_table
        df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        print_table(df, title="Table")
        out = cap_output.getvalue()
        assert "Table" in out

    def test_print_table_empty(self, cap_output):
        from analysis_v2.core.cli_output import print_table
        print_table(pd.DataFrame())
        out = cap_output.getvalue()
        assert "无数据" in out

    def test_print_table_none(self, cap_output):
        from analysis_v2.core.cli_output import print_table
        print_table(None)
        out = cap_output.getvalue()
        assert "无数据" in out

    def test_print_table_empty_with_title(self, cap_output):
        from analysis_v2.core.cli_output import print_table
        print_table(pd.DataFrame(), title="Empty")
        out = cap_output.getvalue()
        assert "无数据" in out


class TestSummary:
    def test_summary_basic(self, cap_output):
        from analysis_v2.core.cli_output import summary
        summary({"key_one": 42, "key_two": "hello"})
        out = cap_output.getvalue()
        assert "Key One: 42" in out, f"Got: {out}"
        assert "Key Two: hello" in out

    def test_summary_with_title(self, cap_output):
        from analysis_v2.core.cli_output import summary
        summary({"a": 1}, title="Results")
        out = cap_output.getvalue()
        assert "Results" in out

    def test_summary_empty(self, cap_output):
        from analysis_v2.core.cli_output import summary
        summary({})
        out = cap_output.getvalue()
        assert out.strip() == ""


class TestDone:
    def test_done_default(self, cap_output):
        from analysis_v2.core.cli_output import done
        done()
        out = cap_output.getvalue()
        assert "完成" in out

    def test_done_custom(self, cap_output):
        from analysis_v2.core.cli_output import done
        done("processing complete")
        out = cap_output.getvalue()
        assert "processing complete" in out


class TestProgress:
    def test_progress_with_label(self):
        from analysis_v2.core.cli_output import progress
        p = progress(5, 10, "computing")
        assert "5/10" in p
        assert "computing" in p

    def test_progress_without_label(self):
        from analysis_v2.core.cli_output import progress
        p = progress(3, 10)
        assert "3/10" in p

    def test_progress_first(self):
        from analysis_v2.core.cli_output import progress
        p = progress(1, 100)
        assert "1/100" in p

    def test_progress_last(self):
        from analysis_v2.core.cli_output import progress
        p = progress(100, 100)
        assert "100/100" in p


class TestKv:
    def test_kv_basic(self, cap_output):
        from analysis_v2.core.cli_output import kv
        kv("sharpe", 1.5)
        out = cap_output.getvalue()
        assert "sharpe: 1.5" in out

    def test_kv_string_value(self, cap_output):
        from analysis_v2.core.cli_output import kv
        kv("name", "test")
        out = cap_output.getvalue()
        assert "name: test" in out

    def test_kv_none(self, cap_output):
        from analysis_v2.core.cli_output import kv
        kv("key", None)
        out = cap_output.getvalue()
        assert "key: None" in out
