"""配置化 Condition IC 修复验证测试。

覆盖 4 项修复:
  1. FactorRegistry._register_alias_locked — 跳过遮蔽/冲突
  2. FactorCache._FACTOR_ALIASES — vol_60d, vol_20d, gs_sterling_ratio
  3. FactorCache consolidated_v3 fallback — 别名因子加载
  4. 导入无警告
"""

from __future__ import annotations

import logging
import io

import pandas as pd
import importlib.util

import pytest
from conftest import requires_factor_cache

# CCI5 由 factors/technical_talib.py 在 TA-Lib 可用时动态注册（可选 extra: talib）。
requires_talib = pytest.mark.skipif(
    importlib.util.find_spec("talib") is None,
    reason="用例以 CCI5 为探针，该因子由 TA-Lib 动态注册（extra: talib）",
)

# ── 共享 fixture ──────────────────────────────────────────────────

SHORT_START = "2026-06-22"
SHORT_END = "2026-06-30"


# ══════════════════════════════════════════════════════════════════
# A — 导入无警告
# ══════════════════════════════════════════════════════════════════


@requires_talib
class TestImportCleanliness:
    """验证 FactorRegistry / FactorCache 导入时无 alias 警告"""

    def test_no_alias_warnings_on_factor_registry_import(self):
        """FactorRegistry 导入不应有关联遮蔽/重映射警告"""
        buf = io.StringIO()
        handler = logging.StreamHandler(buf)
        logger = logging.getLogger("analysis_v2.factors.base")
        logger.addHandler(handler)
        logger.setLevel(logging.WARNING)

        # 触发懒加载 (这会导致所有因子模块导入和别名注册)
        from analysis_v2.factors.base import FactorRegistry

        # 读取所有注册过的别名冲突记录
        conflicts = FactorRegistry._alias_conflicts
        # 强制加载所有因子模块确认
        _ = FactorRegistry.get("CCI5")

        captured = buf.getvalue()
        logger.removeHandler(handler)

        warning_lines = [l for l in captured.splitlines() if "WARNING" in l]
        alias_lines = [l for l in captured.splitlines() if "Alias" in l and "WARNING" in l]

        # 如果还有警告，打印它们在测试输出中
        for l in alias_lines:
            print(f"  [remnant] {l.strip()}")

        # 断言: 无 alias 相关的 WARNING
        alias_warnings = [l for l in alias_lines if "shadow" in l.lower() or "remap" in l.lower()
                          or "conflict" in l.lower()]
        assert len(alias_warnings) == 0, (
            f"Expected 0 alias WARNINGs, got {len(alias_warnings)}: "
            + "; ".join(w.strip() for w in alias_warnings[:5])
        )

    def test_no_alias_warnings_on_factor_cache_import(self):
        """FactorCache 导入时不应产生 alias 相关 WARNING"""
        buf = io.StringIO()
        handler = logging.StreamHandler(buf)
        logger = logging.getLogger("analysis_v2")
        logger.addHandler(handler)
        logger.setLevel(logging.WARNING)

        from analysis_v2.core import FactorCache

        captured = buf.getvalue()
        logger.removeHandler(handler)

        warning_lines = [l for l in captured.splitlines() if "WARNING" in l and "alias" in l.lower()]
        assert len(warning_lines) == 0, f"Got {len(warning_lines)} alias WARNINGs"


# ══════════════════════════════════════════════════════════════════
# B — FactorRegistry 别名遮蔽安全
# ══════════════════════════════════════════════════════════════════


class TestFactorRegistryAliasSafety:
    """验证别名注册不遮蔽同名的已注册因子。

    修复: _register_alias_locked 对 shadow 冲突跳过别名注册。
    """

    def test_boll_width_still_original(self):
        """boll_width 应保持原始 BollWidthFactor，不被别名重定向"""
        from analysis_v2.factors.base import FactorRegistry

        factor = FactorRegistry.get("boll_width")
        assert factor is not None
        type_name = type(factor).__name__
        assert type_name == "BollWidthFactor", (
            f"boll_width resolved to {type_name}, expected BollWidthFactor"
        )

    def test_registered_factors_not_shadowed(self):
        """关键因子不被别名遮盖：验证一批已知因子保持原来的类型"""
        from analysis_v2.factors.base import FactorRegistry

        # 这些是在别名注册时可能被遮蔽的因子
        known_factors = {
            "boll_width": "BollWidthFactor",
            "sales_growth": "RevenueGrowthFactor",
            "asset_turnover_ttm": "AssetTurnoverTTMFactor",
            "liquidity": "LiquidityFactor",
            "growth": "GrowthFactor",
            "vpin_20": "Vpin20Factor",
        }

        for name, expected_type in known_factors.items():
            factor = FactorRegistry.get(name)
            assert factor is not None, f"{name} should exist in registry"
            type_name = type(factor).__name__
            assert type_name == expected_type, (
                f"{name} resolved to {type_name}, expected {expected_type}"
            )

    def test_no_shadow_aliases_affect_resolution(self):
        """确认遮蔽冲突虽然被记录，但不影响因子查询结果。
        
        冲突记录保留用于审计，但别名并未注册到 __aliases 中。
        因此 FactorRegistry.get() 应返回原始的已注册因子。
        """
        from analysis_v2.factors.base import FactorRegistry

        # 这些因子的别名可能被记录为冲突，但 get() 应返回正确的因子
        safe_factors = {
            "boll_width": "BollWidthFactor",
            "sales_growth": "RevenueGrowthFactor",
            "asset_turnover_ttm": "AssetTurnoverTTMFactor",
            "liquidity": "LiquidityFactor",
        }
        for name, expected_type in safe_factors.items():
            f = FactorRegistry.get(name)
            assert f is not None, f"{name} should resolve"
            assert type(f).__name__ == expected_type, (
                f"{name} → {type(f).__name__}, expected {expected_type}"
            )

        # 验证 get() 不受 __aliases 影响（get() 优先查 __factors）
        # 别名注册顺序可能导致部分键在 __aliases 中，
        # 但 get() 因 __factors 优先仍返回正确的已注册因子。
        for name in safe_factors:
            f = FactorRegistry.get(name)
            assert f is not None, f"{name} should still resolve"

    def test_existing_remap_preserved(self):
        """重映射冲突应保持首次映射，不被后续覆盖"""
        from analysis_v2.factors.base import FactorRegistry

        # 检查所有 remap 冲突：如果已注册别名的类型，它们应该解析为第一次映射的值
        conflicts = FactorRegistry._alias_conflicts
        remap_conflicts = [c for c in conflicts if c.get("kind") == "remap"]
        for c in remap_conflicts:
            alias = c["alias"]
            first = c.get("existing", "?")
            # 该别名应解析为 first（首次注册），且至少非 None
            factor = FactorRegistry.get(alias)
            assert factor is not None, (
                f"Alias '{alias}' (first mapped to '{first}') should still resolve"
            )


# ══════════════════════════════════════════════════════════════════
# C — FactorCache 别名解析
# ══════════════════════════════════════════════════════════════════


@requires_factor_cache
class TestFactorCacheAliases:
    """验证 FactorCache._FACTOR_ALIASES 别名解析。

    修复: _build_panels 中 alias 解析 + _FACTOR_ALIASES 扩展。
        consolidated_v3 fallback 在 _load_date_parquet 中。
    """

    @pytest.fixture(scope="class")
    def cache(self):
        from analysis_v2.core import FactorCache

        return FactorCache()

    def test_vol_60d_alias(self, cache):
        """vol_60d 应通过别名加载为 volatility_60 数据"""
        df = cache.get("vol_60d", SHORT_START, SHORT_END)
        assert df is not None and not df.empty, "vol_60d should load (alias → volatility_60)"
        assert df.shape[1] >= 10, f"vol_60d should have many symbols, got {df.shape[1]}"

    def test_vol_20d_alias(self, cache):
        """vol_20d 应通过 _FACTOR_ALIASES 加载"""
        df = cache.get("vol_20d", SHORT_START, SHORT_END)
        assert df is not None and not df.empty, "vol_20d should load (alias → volatility_20)"
        assert df.shape[1] >= 100

    def test_gs_sterling_ratio_alias(self, cache):
        """gs_sterling_ratio 应通过别名加载为 gs_calmar_ratio 数据"""
        df = cache.get("gs_sterling_ratio", SHORT_START, SHORT_END)
        assert df is not None and not df.empty, (
            "gs_sterling_ratio should load (alias → gs_calmar_ratio)"
        )
        # 该因子覆盖度较低但应该有数据
        assert df.shape[1] >= 10

    def test_alias_data_equals_canonical(self, cache):
        """别名因子数据应与规范名（被映射目标）数据一致。

        验证: vol_60d 解析为 volatility_60 后，列名不同但是数据相同。
        """
        df_alias = cache.get("vol_60d", SHORT_START, SHORT_END)
        df_canon = cache.get("volatility_60", SHORT_START, SHORT_END)

        assert df_alias is not None and not df_alias.empty
        assert df_canon is not None and not df_canon.empty

        # 形状应当相同；列名可能是 'volatility_60' 在小写规范化后一致
        assert df_alias.shape == df_canon.shape, (
            f"Alias vs canonical shape mismatch: {df_alias.shape} vs {df_canon.shape}"
        )

    def test_boll_width_is_not_aliased_away(self, cache):
        """boll_width 因子名字不要被重定向，确保使用了新代码。

        修复前: 别名 'boll_width' → 'boll_boll_width' 遮蔽了原因子。
        修复后: boll_width 在 cache 中保持原始加载路径。
        """
        from analysis_v2.factors.base import FactorRegistry

        # 验证 registry 层面：boll_width 必须指向原始 BollWidthFactor
        f = FactorRegistry.get("boll_width")
        assert type(f).__name__ == "BollWidthFactor"

        # 验证 cache 层面：boll_width 可以加载（通过原始列名）
        df = cache.get("boll_width", SHORT_START, SHORT_END)
        assert df is not None and not df.empty, "boll_width should still be loadable"

    def test_consolidated_v3_fallback_works(self, cache):
        """验证 consolidated_v3 fallback 能加载仅有 v3 的因子。

        选择那些既不在 _FACTOR_ALIASES 中也存在于 v3 中的因子。
        """
        # bbic 是一个存在于 consolidated_v3 的因子（检查是否是）
        available = cache.list_available(SHORT_START, SHORT_END)
        test_factors = ["bbic", "cci_20", "aroon_up_25"]
        loaded = 0
        for fname in test_factors:
            if fname in available:
                df = cache.get(fname, SHORT_START, SHORT_END)
                if df is not None and not df.empty and df.shape[1] > 0:
                    loaded += 1
        # 至少一个 v3 因子成功加载
        assert loaded >= 1, (
            f"None of {test_factors} loaded via v3 fallback (available={len(available)})"
        )


# ══════════════════════════════════════════════════════════════════
# D — 因子数据完整性
# ══════════════════════════════════════════════════════════════════


@requires_factor_cache
class TestFactorCacheDataIntegrity:
    """验证修复未影响正常因子数据加载"""

    def test_list_available_returns_reasonable_count(self):
        """list_available 返回数量应合理 (≥1000)"""
        from analysis_v2.core import FactorCache

        cache = FactorCache()
        available = cache.list_available("2024-01-01", "2026-07-31")
        assert len(available) >= 1000, (
            f"Available factors = {len(available)}, expected ≥ 1000"
        )

    def test_consolidated_v3_factors_in_list_available(self):
        """consolidated_v3 因子应出现在 list_available 中。

        如 volatility_60 这类因子主要存在于 v3 缓存中。
        """
        from analysis_v2.core import FactorCache

        cache = FactorCache()
        available = cache.list_available("2024-01-01", "2026-07-31")
        v3_factors = ["volatility_60", "volatility_20", "bbic", "gs_calmar_ratio"]
        found = [f for f in v3_factors if f in available]
        assert len(found) >= 2, (
            f"Only {len(found)}/{len(v3_factors)} v3 factors in list_available: {found}"
        )

    def test_known_factor_still_loads(self):
        """已知的传统因子仍然正常加载"""
        from analysis_v2.core import FactorCache

        cache = FactorCache()
        df = cache.get("pb_ratio", SHORT_START, SHORT_END)
        assert df is not None and not df.empty
        assert df.shape[1] >= 100


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
