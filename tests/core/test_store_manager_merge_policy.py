"""P0 回归：`StoreManager.upsert_write` 的合并语义（column_coalesce）。

历史缺陷：分区已有一行数据（如 close/volume/pe_ratio 齐全），补写只含
部分字段的新数据（如只回补 pe_ratio）时，`upsert_write` 会把新数据里
没传的列显式填 None 再整行覆盖（`drop_duplicates(keep="last")`），
静默把该行其余列清空——行数不变，审计也发现不了。

修复：默认 `merge_policy="column_coalesce"`，按主键逐列 coalesce，
只有新数据非空的列才覆盖旧值。`merge_policy="row_replace"` 保留旧语义
供明确需要整行替换的场景显式选用。
"""

from __future__ import annotations

import pandas as pd
import pytest

from analysis_v2.core.schemas.base import CacheTable, TableRegistry
from analysis_v2.core.store.manager import StoreManager


@pytest.fixture
def registry() -> TableRegistry:
    reg = TableRegistry()
    reg.register(
        CacheTable(
            name="t_daily",
            partition_by="date",
            ttl_hours=24,
            schema={
                "symbol": "string",
                "date": "date",
                "close": "float64",
                "volume": "float64",
                "pe_ratio": "float64",
            },
            primary_key=["symbol", "date"],
            storage_layer="daily",
        )
    )
    return reg


@pytest.fixture
def manager(tmp_path, registry) -> StoreManager:
    return StoreManager(tmp_path, table_registry=registry)


class TestColumnCoalesceDefault:
    def test_partial_column_update_preserves_existing_columns(self, manager):
        """核心回归：只回补 pe_ratio，close/volume 必须原样保留。"""
        full = pd.DataFrame(
            {
                "symbol": ["000001.SZ", "600000.SH"],
                "date": ["2026-07-10", "2026-07-10"],
                "close": [10.5, 20.5],
                "volume": [1_000_000.0, 2_000_000.0],
                "pe_ratio": [None, None],
            }
        )
        manager.upsert_write("t_daily", full, "2026-07-10")

        # 补数据脚本典型场景：只传 symbol/date/pe_ratio 三列
        partial = pd.DataFrame(
            {
                "symbol": ["000001.SZ", "600000.SH"],
                "date": ["2026-07-10", "2026-07-10"],
                "pe_ratio": [15.2, 22.1],
            }
        )
        manager.upsert_write("t_daily", partial, "2026-07-10")

        result = manager.read("t_daily", partition_value="2026-07-10").sort_values(
            "symbol"
        )
        closes = dict(zip(result["symbol"], result["close"], strict=True))
        volumes = dict(zip(result["symbol"], result["volume"], strict=True))
        pes = dict(zip(result["symbol"], result["pe_ratio"], strict=True))

        assert closes["000001.SZ"] == 10.5, "close 被部分字段回写静默清空"
        assert closes["600000.SH"] == 20.5
        assert volumes["000001.SZ"] == 1_000_000.0
        assert pes["000001.SZ"] == pytest.approx(15.2)
        assert pes["600000.SH"] == pytest.approx(22.1)

    def test_new_value_overwrites_old_value(self, manager):
        """非空新值必须能正常覆盖旧值（不是变成只读）。"""
        manager.upsert_write(
            "t_daily",
            pd.DataFrame(
                {"symbol": ["000001.SZ"], "date": ["2026-07-10"], "close": [10.0]}
            ),
            "2026-07-10",
        )
        manager.upsert_write(
            "t_daily",
            pd.DataFrame(
                {"symbol": ["000001.SZ"], "date": ["2026-07-10"], "close": [11.0]}
            ),
            "2026-07-10",
        )
        result = manager.read("t_daily", partition_value="2026-07-10")
        assert result["close"].iloc[0] == 11.0

    def test_explicit_nan_does_not_blank_existing_value(self, manager):
        """新数据里字段列存在但值为 NaN：视为"未提供"，不清空旧值。

        这是 coalesce 语义的既知取舍（记录在案，非缺陷）：无法通过 upsert
        把已有非空字段显式改回 NaN；需要清空字段走专门的修复工具。
        """
        manager.upsert_write(
            "t_daily",
            pd.DataFrame(
                {"symbol": ["000001.SZ"], "date": ["2026-07-10"], "close": [10.0]}
            ),
            "2026-07-10",
        )
        manager.upsert_write(
            "t_daily",
            pd.DataFrame(
                {
                    "symbol": ["000001.SZ"],
                    "date": ["2026-07-10"],
                    "close": [None],
                    "volume": [500.0],
                }
            ),
            "2026-07-10",
        )
        result = manager.read("t_daily", partition_value="2026-07-10")
        assert result["close"].iloc[0] == 10.0
        assert result["volume"].iloc[0] == 500.0

    def test_new_symbol_added_not_dropped(self, manager):
        """新 PK（新股票）必须正常新增，不因 coalesce 逻辑丢失。"""
        manager.upsert_write(
            "t_daily",
            pd.DataFrame(
                {"symbol": ["000001.SZ"], "date": ["2026-07-10"], "close": [10.0]}
            ),
            "2026-07-10",
        )
        manager.upsert_write(
            "t_daily",
            pd.DataFrame(
                {"symbol": ["600000.SH"], "date": ["2026-07-10"], "close": [20.0]}
            ),
            "2026-07-10",
        )
        result = manager.read("t_daily", partition_value="2026-07-10")
        assert set(result["symbol"]) == {"000001.SZ", "600000.SH"}
        assert len(result) == 2

    def test_cold_start_no_existing_partition(self, manager):
        """首次写入该分区（无历史数据）：coalesce 路径应等价于直接写入。"""
        df = pd.DataFrame(
            {
                "symbol": ["000001.SZ", "600000.SH"],
                "date": ["2026-07-10", "2026-07-10"],
                "close": [10.0, 20.0],
            }
        )
        rows = manager.upsert_write("t_daily", df, "2026-07-10")
        assert rows == 2
        result = manager.read("t_daily", partition_value="2026-07-10")
        assert len(result) == 2

    def test_row_count_matches_after_multiple_partial_updates(self, manager):
        """连续多次部分字段回补不应产生重复行或丢行。"""
        manager.upsert_write(
            "t_daily",
            pd.DataFrame(
                {
                    "symbol": ["A", "B", "C"],
                    "date": ["2026-07-10"] * 3,
                    "close": [1.0, 2.0, 3.0],
                }
            ),
            "2026-07-10",
        )
        for col, vals in [
            ("volume", [10.0, 20.0, 30.0]),
            ("pe_ratio", [1.1, 2.2, 3.3]),
        ]:
            manager.upsert_write(
                "t_daily",
                pd.DataFrame(
                    {"symbol": ["A", "B", "C"], "date": ["2026-07-10"] * 3, col: vals}
                ),
                "2026-07-10",
            )
        result = manager.read("t_daily", partition_value="2026-07-10")
        assert len(result) == 3
        assert result["close"].tolist() == [1.0, 2.0, 3.0]


class TestRowReplaceOptOut:
    def test_row_replace_explicit_still_blanks_missing_columns(self, manager):
        """显式选用旧语义时，未传的列确实会被置空（验证 opt-out 路径真的生效）。"""
        manager.upsert_write(
            "t_daily",
            pd.DataFrame(
                {"symbol": ["000001.SZ"], "date": ["2026-07-10"], "close": [10.0]}
            ),
            "2026-07-10",
            merge_policy="row_replace",
        )
        manager.upsert_write(
            "t_daily",
            pd.DataFrame(
                {"symbol": ["000001.SZ"], "date": ["2026-07-10"], "pe_ratio": [15.0]}
            ),
            "2026-07-10",
            merge_policy="row_replace",
        )
        result = manager.read("t_daily", partition_value="2026-07-10")
        assert pd.isna(result["close"].iloc[0]), (
            "row_replace 应整行覆盖，close 应被清空"
        )
        assert result["pe_ratio"].iloc[0] == 15.0


class TestMergePolicyValidation:
    def test_invalid_policy_raises(self, manager):
        with pytest.raises(ValueError):
            manager.upsert_write(
                "t_daily",
                pd.DataFrame({"symbol": ["a"], "date": ["2026-07-10"], "close": [1.0]}),
                "2026-07-10",
                merge_policy="bogus",
            )


class TestRowCountGuardWiredIntoUpsertWrite:
    """P0 回归：行数护栏必须真的挂在 upsert_write 里，且用隔离基线路径。"""

    def test_baseline_path_isolated_from_real_repo(self, manager, tmp_path):
        """StoreManager(tmp_path) 的行数基线不能写到真实仓库的 data_cache/。"""
        from analysis_v2.core.config import TEMP_AUDIT_DIR

        for i in range(6):
            manager.upsert_write(
                "t_daily",
                pd.DataFrame(
                    {
                        "symbol": [f"S{i:03d}"],
                        "date": ["2026-07-10"],
                        "close": [float(i)],
                    }
                ),
                "2026-07-10",
            )
        real_baseline = TEMP_AUDIT_DIR / "row_count_baselines.json"
        # 真实仓库路径下不应出现本测试写入的 "t_daily" 表基线
        if real_baseline.exists():
            import json

            data = json.loads(real_baseline.read_text())
            assert "t_daily" not in data

        derived = tmp_path.parent / "temp" / "audit" / "row_count_baselines.json"
        assert derived.exists(), "行数基线应落在 base_dir 派生路径，而不是被跳过"

    def test_severe_row_count_drop_is_logged(self, manager, caplog):
        """建立基线后行数骤降：走 enforce_row_count_guard，日志里能看到 row_count_drop。"""
        import logging

        for i in range(6):
            manager.upsert_write(
                "t_daily",
                pd.DataFrame(
                    {
                        "symbol": [f"S{j:03d}" for j in range(200)],
                        "date": [f"2026-07-{10 + i:02d}"] * 200,
                        "close": [1.0] * 200,
                    }
                ),
                f"2026-07-{10 + i:02d}",
            )
        with caplog.at_level(
            logging.WARNING, logger="analysis_v2.core.store.quality_gate"
        ):
            manager.upsert_write(
                "t_daily",
                pd.DataFrame(
                    {"symbol": ["S000"], "date": ["2026-07-20"], "close": [1.0]}
                ),
                "2026-07-20",
            )
        assert any(
            "row_count_drop" in r.message or "Row count guard" in r.message
            for r in caplog.records
        )
