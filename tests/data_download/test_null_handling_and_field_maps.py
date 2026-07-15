"""数据管道空值处理与字段映射单一来源测试。

覆盖:
1. normalize_for_storage 的 string 类型转换保留空值（不再产生 "nan" 字符串）
2. SchemaValidator 的 string/bool 转换保留空值
3. DataNormalizer 的 bool 转换（NaN 不再变 True）与 symbol 空值置 NA
4. 字段映射表单一事实来源（normalizers 引用 core/store/normalize 的共享表）
"""

from __future__ import annotations

import pandas as pd

from analysis_v2.core.store.normalize import (
    CHINESE_TO_ENGLISH,
    FIELD_ALIASES,
    _cast_column,
)
from analysis_v2.core.store.validator import SchemaValidator


class TestStringCastPreservesNulls:
    def test_normalize_cast_string_keeps_na(self):
        s = pd.Series(["a", None, float("nan"), "b"])
        out = _cast_column(s, "string")
        assert out.iloc[0] == "a"
        assert pd.isna(out.iloc[1])
        assert pd.isna(out.iloc[2])
        assert out.iloc[3] == "b"
        # 关键：空值不能变成字符串 "nan"/"None"
        assert "nan" not in out.dropna().tolist()
        assert "None" not in out.dropna().tolist()

    def test_validator_cast_string_keeps_na(self):
        validator = SchemaValidator("t", {"name": "string"})
        df = pd.DataFrame({"name": ["x", None, float("nan")]})
        result = validator.validate_and_cast(df)
        assert result["name"].iloc[0] == "x"
        assert pd.isna(result["name"].iloc[1])
        assert pd.isna(result["name"].iloc[2])

    def test_validator_cast_bool_keeps_na(self):
        validator = SchemaValidator("t", {"flag": "bool"})
        s = pd.Series([True, False, None])
        out = validator._cast_column(s, "bool")
        assert out.iloc[0] == True  # noqa: E712
        assert out.iloc[1] == False  # noqa: E712
        # NaN 不能被 astype(bool) 变成 True
        assert pd.isna(out.iloc[2])


class TestFieldMapSingleSource:
    def test_shared_maps_are_nonempty(self):
        assert len(CHINESE_TO_ENGLISH) > 200
        assert len(FIELD_ALIASES) > 15

    def test_normalizers_use_shared_maps(self):
        """normalizers.py 不再维护自己的映射副本。"""
        import inspect

        from analysis_v2.data_download import normalizers

        src = inspect.getsource(normalizers)
        # 引用共享表
        assert "CHINESE_TO_ENGLISH" in src
        assert "FIELD_ALIASES" in src
        # 不再有内联的大映射字典（抽查几个曾经重复定义的键）
        assert '"股票代码": "symbol"' not in src
        assert '"ts_code": "symbol"' not in src

    def test_key_mappings_present(self):
        assert CHINESE_TO_ENGLISH["股票代码"] == "symbol"
        assert CHINESE_TO_ENGLISH["收盘"] == "close"
        assert CHINESE_TO_ENGLISH["成交量"] == "volume"
        assert FIELD_ALIASES["ts_code"] == "symbol"
        assert FIELD_ALIASES["vol"] == "volume"


class TestDataNormalizerNullHandling:
    def _normalize(self, table: str, df: pd.DataFrame, ctx: dict | None = None):
        from analysis_v2.data_download.normalizers import DataNormalizer

        return DataNormalizer.normalize(table, df, ctx or {})

    def test_symbol_null_becomes_na_and_dropped_or_kept_as_na(self):
        """空 symbol 不再以 'nan'/'<NA>' 字符串落盘。"""
        df = pd.DataFrame(
            {
                "symbol": ["000001", None, "nan", ""],
                "date": ["2026-07-10"] * 4,
                "close": [10.0, 11.0, 12.0, 13.0],
            }
        )
        result = self._normalize("stock_daily", df)
        syms = result["symbol"]
        # 有效 symbol 被标准化
        valid = syms.dropna().tolist()
        assert any(s.startswith("000001") for s in valid)
        # 空值/占位符行的 symbol 为 NA（后续写入层按主键丢弃），而不是字符串
        assert "nan" not in valid
        assert "<NA>" not in valid
        assert "" not in valid

    def test_chinese_columns_renamed_via_shared_map(self):
        df = pd.DataFrame(
            {
                "股票代码": ["000001"],
                "日期": ["2026-07-10"],
                "收盘": [10.0],
                "成交量": [100000],
            }
        )
        result = self._normalize("stock_daily", df)
        assert "symbol" in result.columns
        assert "close" in result.columns
        assert "volume" in result.columns
