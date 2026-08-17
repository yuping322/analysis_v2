"""Tests for core/cli_output.py formatting functions.

8 functions: header, subheader, print_table, summary, done, progress, kv.
"""

import pandas as pd
import pytest


class TestHeader:
    def test_header_basic(self, capsys):
        from analysis_v2.core.cli_output import header

        header("test title")
        out = capsys.readouterr().out
        assert "test title" in out
        assert "=" in out

    def test_header_empty_title(self, capsys):
        from analysis_v2.core.cli_output import header

        header("")
        out = capsys.readouterr().out
        assert "==" in out or "  " in out

    def test_header_custom_char(self, capsys):
        from analysis_v2.core.cli_output import header

        header("title", char="-")
        out = capsys.readouterr().out
        assert "-" in out


class TestSubheader:
    def test_subheader_smoke(self, capsys):
        from analysis_v2.core.cli_output import subheader

        subheader("test")
        out = capsys.readouterr().out
        assert "test" in out
        assert "─" in out


class TestPrintTable:
    def test_print_table_normal(self, capsys):
        from analysis_v2.core.cli_output import print_table

        df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        print_table(df, title="Table")
        out = capsys.readouterr().out
        assert "Table" in out

    def test_print_table_empty(self, capsys):
        from analysis_v2.core.cli_output import print_table

        print_table(pd.DataFrame())
        out = capsys.readouterr().out
        assert "无数据" in out

    def test_print_table_none(self, capsys):
        from analysis_v2.core.cli_output import print_table

        print_table(None)
        out = capsys.readouterr().out
        assert "无数据" in out

    def test_print_table_empty_with_title(self, capsys):
        from analysis_v2.core.cli_output import print_table

        print_table(pd.DataFrame(), title="Empty")
        out = capsys.readouterr().out
        assert "无数据" in out


class TestSummary:
    def test_summary_basic(self, capsys):
        from analysis_v2.core.cli_output import summary

        summary({"key_one": 42, "key_two": "hello"})
        out = capsys.readouterr().out
        assert "Key One: 42" in out, f"Got: {out}"
        assert "Key Two: hello" in out

    def test_summary_with_title(self, capsys):
        from analysis_v2.core.cli_output import summary

        summary({"a": 1}, title="Results")
        out = capsys.readouterr().out
        assert "Results" in out

    def test_summary_empty(self, capsys):
        from analysis_v2.core.cli_output import summary

        summary({})
        out = capsys.readouterr().out
        assert out.strip() == ""


class TestDone:
    def test_done_default(self, capsys):
        from analysis_v2.core.cli_output import done

        done()
        out = capsys.readouterr().out
        assert "完成" in out

    def test_done_custom(self, capsys):
        from analysis_v2.core.cli_output import done

        done("processing complete")
        out = capsys.readouterr().out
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
    def test_kv_basic(self, capsys):
        from analysis_v2.core.cli_output import kv

        kv("sharpe", 1.5)
        out = capsys.readouterr().out
        assert "sharpe: 1.5" in out

    def test_kv_string_value(self, capsys):
        from analysis_v2.core.cli_output import kv

        kv("name", "test")
        out = capsys.readouterr().out
        assert "name: test" in out

    def test_kv_none(self, capsys):
        from analysis_v2.core.cli_output import kv

        kv("key", None)
        out = capsys.readouterr().out
        assert "key: None" in out
