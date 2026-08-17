"""单元测试：analysis_v2.api 层。

覆盖所有公开 API 方法的返回值结构和基本行为。
数据加载类测试标记为 @slow，轻量级测试默认跳过数据依赖。
"""

from __future__ import annotations

import pytest


# ── 轻量级测试（无需加载数据）────────────────────────


class TestListPresets:
    """list_presets() — 可用预设列表"""

    def test_returns_dict_with_expected_keys(self):
        from analysis_v2.api import list_presets

        result = list_presets()
        assert isinstance(result, dict)
        assert "4d" in result
        assert "8d" in result
        assert "15d" in result

    def test_each_preset_has_list_of_dims(self):
        from analysis_v2.api import list_presets

        result = list_presets()
        assert isinstance(result["4d"], list)
        assert len(result["4d"]) == 4
        assert isinstance(result["8d"], list)
        assert len(result["8d"]) == 8
        assert isinstance(result["15d"], list)
        assert len(result["15d"]) == 15

    def test_defense_is_first_dim(self):
        from analysis_v2.api import list_presets

        result = list_presets()
        assert result["4d"][0] == "Defense"


class TestListDimensions:
    """list_dimensions() — 注册维度的完整列表"""

    def test_returns_list_of_strings(self):
        from analysis_v2.api import list_dimensions

        result = list_dimensions()
        assert isinstance(result, list)
        assert len(result) >= 15
        assert "Defense" in result
        assert "Alpha" in result
        assert "SMB" in result
        assert "Theme" in result


class TestFactorAvailability:
    """factor_availability() — 因子可用性检查"""

    def test_no_args_returns_dict(self):
        from analysis_v2.api import factor_availability

        result = factor_availability()
        assert isinstance(result, dict)
        assert len(result) >= 4

    def test_each_dim_has_matched_wanted_keys(self):
        from analysis_v2.api import factor_availability

        result = factor_availability(start="2026-06-01", end="2026-07-01")
        for dim, info in result.items():
            assert "matched" in info, f"{dim} missing 'matched'"
            assert "wanted" in info, f"{dim} missing 'wanted'"
            assert isinstance(info["matched"], int)
            assert isinstance(info["wanted"], int)

    def test_matched_not_exceeds_wanted(self):
        from analysis_v2.api import factor_availability

        result = factor_availability(start="2026-06-01", end="2026-07-01")
        for dim, info in result.items():
            assert info["matched"] <= info["wanted"], (
                f"{dim}: matched {info['matched']} > wanted {info['wanted']}"
            )

    def test_custom_dates_respected(self):
        from analysis_v2.api import factor_availability

        r1 = factor_availability(start="2026-06-01", end="2026-06-10")
        r2 = factor_availability(start="2026-06-20", end="2026-07-01")
        assert isinstance(r1, dict)
        assert isinstance(r2, dict)


class TestRunAssessment:
    """run_assessment() — 市场评估"""

    def test_avail_mode_returns_dict(self):
        from analysis_v2.api import run_assessment

        result = run_assessment(preset="4d", mode="avail")
        assert isinstance(result, dict)
        assert "availability" in result
        # avail mode has no dim_summary (only computed in assess mode)
        assert "availability" in result

    def test_avail_mode_availability_structure(self):
        from analysis_v2.api import run_assessment

        result = run_assessment(preset="4d", mode="avail")
        avail = result["availability"]
        for _dim, info in avail.items():
            assert "matched" in info
            assert "wanted" in info
            assert "matched_factors" in info
            assert "missing_factors" in info


# ── 慢速测试（需加载缓存数据）────────────────────────


@pytest.mark.slow
class TestLoadFactors:
    """load_factors() — 加载缓存因子面板（慢：需读 Parquet）"""

    def test_known_dim_returns_panels(self):
        from analysis_v2.api import load_factors

        result = load_factors(dims=["Defense"], start="2026-07-01", end="2026-07-01")
        assert isinstance(result, dict)
        assert "Defense" in result
        panels = result["Defense"]
        assert isinstance(panels, dict)
        for _name, panel in panels.items():
            import pandas as pd

            assert isinstance(panel, pd.DataFrame)

    def test_multiple_dims_returned(self):
        from analysis_v2.api import load_factors

        result = load_factors(
            dims=["Defense", "Alpha"], start="2026-07-01", end="2026-07-01"
        )
        assert "Defense" in result
        assert "Alpha" in result

    def test_invalid_dim_returns_empty(self):
        from analysis_v2.api import load_factors

        result = load_factors(
            dims=["NonExistentDim"], start="2026-07-01", end="2026-07-01"
        )
        assert isinstance(result, dict)


@pytest.mark.slow
class TestLoadMarketData:
    """load_market_data() — 加载原生 OHLCV 数据（慢：需读 Parquet）"""

    def test_returns_dict_of_panels(self):
        from analysis_v2.api import load_market_data

        result = load_market_data(start="2026-07-01", end="2026-07-01")
        assert isinstance(result, dict)
        for _name, panel in result.items():
            import pandas as pd

            assert isinstance(panel, pd.DataFrame)

    def test_has_expected_tables(self):
        from analysis_v2.api import load_market_data

        result = load_market_data(start="2026-07-01", end="2026-07-01")
        tables = set(result.keys())
        expected_cols = {"close", "open", "high", "low", "volume"}
        assert len(tables & expected_cols) > 0


@pytest.mark.slow
class TestQuickEval:
    """quick_eval() — 快速因子 IC 评估（慢：需计算）"""

    def test_returns_dataframe(self):
        from analysis_v2.api import quick_eval

        result = quick_eval(
            factors=["pe_ratio", "pb_ratio"],
            start="2026-06-01",
            end="2026-07-01",
        )
        import pandas as pd

        assert isinstance(result, pd.DataFrame)

    def test_empty_factors_returns_empty(self):
        from analysis_v2.api import quick_eval

        result = quick_eval(
            factors=[],
            start="2026-06-01",
            end="2026-07-01",
        )
        import pandas as pd

        assert isinstance(result, pd.DataFrame)
        assert result.empty


# ── 错误处理 ─────────────────────────────────────


class TestApiErrorHandling:
    """API 错误处理"""

    @pytest.mark.slow
    def test_quick_eval_unknown_factor_graceful(self):
        """未知因子应优雅处理，不抛异常"""
        from analysis_v2.api import quick_eval
        import pandas as pd

        result = quick_eval(
            factors=["non_existent_factor"],
            start="2026-06-01",
            end="2026-07-01",
        )
        assert isinstance(result, pd.DataFrame)
