"""OutputNormalizer.filter_to_schema 回归测试。

背景：docs/reference/adapter_change_retrospective.md 事件 3（money_flow *_pct
列被 standard_cols 白名单静默过滤，DDX 因子输出 NaN 一年）。schema 驱动过滤
让白名单从 core/schemas 派生，两处维护不同步在结构上不可能再发生。
"""

from __future__ import annotations

import logging

import pandas as pd
import pytest

from analysis_v2.data.normalize import OutputNormalizer

filter_to_schema = OutputNormalizer.filter_to_schema


class TestSchemaFilter:
    def test_keeps_schema_columns(self) -> None:
        df = pd.DataFrame(
            {
                "date": ["2024-01-02"],
                "net_inflow": [1e8],
                "net_inflow_pct": [0.5],
            }
        )
        out = filter_to_schema(df, "money_flow")
        assert list(out.columns) == ["date", "net_inflow", "net_inflow_pct"]

    def test_drops_non_schema_columns_with_warning(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """事件 3 的运行时告警：丢弃必须可见，不再静默。"""
        df = pd.DataFrame(
            {"date": ["2024-01-02"], "net_inflow": [1e8], "rogue_col": [1]}
        )
        with caplog.at_level(logging.WARNING):
            out = filter_to_schema(df, "money_flow")
        assert list(out.columns) == ["date", "net_inflow"]
        assert "rogue_col" in caplog.text
        assert "money_flow" in caplog.text

    def test_missing_schema_columns_not_filled(self) -> None:
        """交集语义：schema 有但 df 没有的列不补（缺失由质量门发现）。"""
        df = pd.DataFrame({"date": ["2024-01-02"]})
        out = filter_to_schema(df, "money_flow")
        assert list(out.columns) == ["date"]

    def test_keep_extra_allows_additional_columns(self) -> None:
        df = pd.DataFrame({"date": ["2024-01-02"], "interim_col": [1]})
        out = filter_to_schema(df, "money_flow", keep_extra=("interim_col",))
        assert list(out.columns) == ["date", "interim_col"]

    def test_unregistered_table_raises(self) -> None:
        """野表白名单在结构上被禁止。"""
        df = pd.DataFrame({"a": [1]})
        with pytest.raises(KeyError, match="not_a_real_table"):
            filter_to_schema(df, "not_a_real_table")

    def test_preserves_column_order_and_index(self) -> None:
        df = pd.DataFrame(
            {"net_inflow": [1e8, 2e8], "date": ["2024-01-02", "2024-01-03"]},
            index=[10, 20],
        )
        out = filter_to_schema(df, "money_flow")
        assert list(out.columns) == ["net_inflow", "date"]
        assert list(out.index) == [10, 20]
