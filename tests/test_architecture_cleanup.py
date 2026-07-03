"""架构清理验证 — 确认重构完整且无回归。

覆盖角度:
  1. 公共 API 导入链完整，废弃符号不可达
  2. 删除的文件 (reporting.py) 确实不可导入
  3. _LAZY 表整洁，无废弃条目，全部可解析
  4. 顶层 _ATTR_MAP 无残留
  5. 惰性导入不产生意外的 DeprecationWarning
  6. 领域边界干净（scoring/evaluation 仅通过公共 API）
  7. IC 单一真相源无新实现

已知第三方警告: jqdatasdk → sqlalchemy declarative_base() MovedIn20Warning
这是 pre-existing 的依赖问题，与重构无关。
"""

from __future__ import annotations

import importlib
import warnings

import pytest


# ═══════════════════════════════════════════════════════════════
# 1. 公共 API 导入链
# ═══════════════════════════════════════════════════════════════


def test_unified_evaluator_import() -> None:
    """UnifiedEvaluator — 唯一主干，必须可导入。"""
    from analysis_v2.evaluation import UnifiedEvaluator
    assert callable(UnifiedEvaluator)


def test_gate_framework_import() -> None:
    """Gate 框架 — 所有已注册的 Gate 实现可导入。"""
    from analysis_v2.evaluation import Gate, GateRegistry, register_gate
    from analysis_v2.evaluation.gates import (
        Gate as GateDirect,
        GateRegistry as GRDirect,
        QualityGateWrapper,
        OOSGateWrapper,
        DSRGate,
        FDRGate,
        AntiOverfitGate,
        AdversarialGate,
        CalendarGate,
        CalibrationGate,
        RegimeGate,
        CrossPoolGate,
        CrossAssetGate,
        WQGate,
    )
    # 确认 DSR Gate 是 Deflated Sharpe Ratio 实现
    assert issubclass(DSRGate, Gate)


def test_fast_batch_import() -> None:
    """fast_ic_eval — 批量预筛快路径可导入。"""
    from analysis_v2.evaluation import fast_ic_eval, run_factor_pool
    assert callable(fast_ic_eval)
    assert callable(run_factor_pool)


def test_ic_core_reexport() -> None:
    """IC 核心函数从 core.ic_core 经 evaluation 转发。"""
    import numpy as np
    import pandas as pd
    import pytest

    from analysis_v2.evaluation import (
        cross_sectional_ic,
        ic_mean,
        ic_std,
        ic_ir,
        ic_positive_ratio,
        ic_significance,
    )

    fake_ic = np.array([0.02, -0.01, 0.03, 0.015, -0.005])
    ic_series = pd.Series(fake_ic)
    mean_val = ic_mean(ic_series)
    assert isinstance(mean_val, float)
    assert mean_val == pytest.approx(0.01, abs=1e-10)
    assert ic_std(ic_series) == pytest.approx(0.01696, abs=1e-4)
    assert ic_positive_ratio(ic_series) == pytest.approx(0.6)
    assert ic_ir(ic_series) == pytest.approx(0.5898, abs=1e-4)


def test_reporting_subpackage_imports() -> None:
    """reporting 子包公共 API 导入正常。"""
    from analysis_v2.evaluation.reporting import (
        FactorReport,
        UnifiedEvaluator,
        OOSCertificate,
        CandidatePackage,
        PackageIO,
    )
    assert hasattr(FactorReport, "run")
    assert hasattr(FactorReport, "create_full_sheet")


def test_statistics_public_api() -> None:
    """statistics 子包主要符号可导入。"""
    from analysis_v2.evaluation import (
        QualityGate,
        FactorScorer,
        FactorMonitor,
        OverfittingDetector,
        FDRController,
        ICResult,
        GroupReturnResult,
        StabilityResult,
        CapacityResult,
        EvaluationResult,
    )


# ═══════════════════════════════════════════════════════════════
# 2. 废弃符号验证
# ═══════════════════════════════════════════════════════════════


def test_create_tear_sheet_removed_from_evaluation() -> None:
    """create_tear_sheet 已从 evaluation/__init__._LAZY 移除。"""
    mod = importlib.import_module("analysis_v2.evaluation")
    assert not hasattr(mod, "create_tear_sheet")


def test_create_summary_table_removed_from_evaluation() -> None:
    """create_summary_table 已从 evaluation/__init__._LAZY 移除。"""
    mod = importlib.import_module("analysis_v2.evaluation")
    assert not hasattr(mod, "create_summary_table")


def test_create_tear_sheet_removed_from_reporting() -> None:
    """create_tear_sheet 已从 reporting/__init__ re-export 移除。"""
    mod = importlib.import_module("analysis_v2.evaluation.reporting")
    assert not hasattr(mod, "create_tear_sheet")


def test_create_summary_table_removed_from_reporting() -> None:
    """create_summary_table 已从 reporting/__init__ re-export 移除。"""
    mod = importlib.import_module("analysis_v2.evaluation.reporting")
    assert not hasattr(mod, "create_summary_table")


def test_root_attr_map_clean() -> None:
    """analysis_v2/__init__._ATTR_MAP 没有残留的陈旧条目。"""
    from analysis_v2 import _ATTR_MAP

    assert "create_tear_sheet" not in _ATTR_MAP
    assert "create_summary_table" not in _ATTR_MAP


# ═══════════════════════════════════════════════════════════════
# 3. 删除文件验证
# ═══════════════════════════════════════════════════════════════


def test_reporting_py_deleted() -> None:
    """reporting.py 已完全删除。"""
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("analysis_v2.evaluation.reporting.reporting")


# ═══════════════════════════════════════════════════════════════
# 4. _LAZY 表完整性
# ═══════════════════════════════════════════════════════════════


def test_lazy_table_deprecated_entries_removed() -> None:
    """_LAZY 表中所有已废弃条目均已删除。"""
    from analysis_v2.evaluation import _LAZY

    gone = [
        "FactorEvaluationCertificate",
        "BatchEvaluationReport",
        "BatchState",
        "EvalDirectory",
        "create_tear_sheet",
        "create_summary_table",
        "load_raw_data",
    ]
    for name in gone:
        assert name not in _LAZY, f"{name} should have been removed from _LAZY"


def test_lazy_table_no_deprecated_flag() -> None:
    """_LAZY 中没有任何条目的第三个元素为 True（无废弃标记）。"""
    from analysis_v2.evaluation import _LAZY

    for name, (mod_path, attr_name, flag) in _LAZY.items():
        assert not flag, (
            f"{name} (→{mod_path}.{attr_name}) has deprecated flag=True; "
            "all entries should be non-deprecated or removed"
        )


def test_lazy_table_entries_resolve() -> None:
    """_LAZY 中所有条目均可通过 __getattr__ 正确解析。"""
    from analysis_v2.evaluation import __getattr__, _LAZY

    failures: list[str] = []
    for name in _LAZY:
        try:
            obj = __getattr__(name)
            assert obj is not None, f"{name} resolved to None"
        except Exception as exc:
            failures.append(f"{name}: {exc}")

    assert not failures, (
        f"{len(failures)} lazy entries failed to resolve:\n"
        + "\n".join(f"  {f}" for f in failures)
    )


# ═══════════════════════════════════════════════════════════════
# 5. 惰性导入无 DeprecationWarning
# ═══════════════════════════════════════════════════════════════


def test_lazy_imports_no_deprecation_warnings() -> None:
    """惰性导入不会产生意外的 DeprecationWarning。"""
    import analysis_v2.evaluation as ev

    lazy_names = [
        "fast_ic_eval",
        "run_factor_pool",
        "TraceResult",
        "trace_snapshot",
        "CandidatePackage",
        "PackageIO",
        "compute_factor_correlation",
        "compute_factor_orthogonality",
    ]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        for name in lazy_names:
            try:
                _ = getattr(ev, name)  # 触发 __getattr__
            except AttributeError:
                pass  # 不是惰性条目（已优先加载），跳过

    project_warnings: list[str] = []
    for w in caught:
        if not issubclass(w.category, DeprecationWarning):
            continue
        # 允许已知的第三方警告 (jqdatasdk/sqlalchemy)
        if "sqlalchemy" in str(w.filename) or "jqdatasdk" in str(w.filename):
            continue
        project_warnings.append(f"{w.filename}:{w.lineno} — {w.message}")

    assert not project_warnings, (
        f"Unexpected DeprecationWarning(s) from project code:\n"
        + "\n".join(f"  {w}" for w in project_warnings)
    )


# ═══════════════════════════════════════════════════════════════
# 6. 报告子包已清理 — 无陈旧 re-export
# ═══════════════════════════════════════════════════════════════


def test_reporting_init_no_stale_exports() -> None:
    """reporting/__init__ 的 __all__ 不包含已删除的符号。"""
    from analysis_v2.evaluation.reporting import __all__

    stale = {"create_tear_sheet", "create_summary_table"}
    actual = set(__all__)
    overlap = stale & actual
    assert not overlap, (
        f"stale entries still in reporting.__all__: {overlap}"
    )


# ═══════════════════════════════════════════════════════════════
# 8. 函数身份一致性 — IC 函数是 core.ic_core 的转发（非重写）
# ═══════════════════════════════════════════════════════════════


def test_ic_functions_are_core_ic_core_functions() -> None:
    """evaluation 导出的 IC 函数与 core.ic_core 的是同一个对象。"""
    from analysis_v2.evaluation import (
        cross_sectional_ic,
        ic_mean,
        ic_std,
        ic_ir,
        ic_positive_ratio,
        ic_significance,
    )
    from analysis_v2.core.ic_core import (
        cross_sectional_ic as core_csic,
        ic_mean as core_mean,
        ic_std as core_std,
        ic_ir as core_ir,
        ic_positive_ratio as core_pr,
        ic_significance as core_sig,
    )
    assert cross_sectional_ic is core_csic
    assert ic_mean is core_mean
    assert ic_std is core_std
    assert ic_ir is core_ir
    assert ic_positive_ratio is core_pr
    assert ic_significance is core_sig


# ═══════════════════════════════════════════════════════════════
# 9. cross_sectional_ic 面板数据验证
# ═══════════════════════════════════════════════════════════════


def test_cross_sectional_ic_with_panel_data() -> None:
    """用真实面板数据验证 cross_sectional_ic 输出形态与数值范围。"""
    import numpy as np
    import pandas as pd
    from analysis_v2.core.ic_core import cross_sectional_ic

    np.random.seed(42)
    n_assets, n_days = 50, 30
    dates = pd.date_range("2025-01-01", periods=n_days, freq="B")
    assets = [f"stock_{i:04d}" for i in range(n_assets)]

    # 带信号的因子（前 5 个股票正相关，其余噪声）
    factor_values = np.random.randn(n_days, n_assets)
    for rank_i in range(5):
        factor_values[:, rank_i] += 0.3 * (5 - rank_i)

    factor_panel = pd.DataFrame(factor_values, index=dates, columns=assets)

    # 回报率：有结构相关性（保证 IC 不是随机噪声）
    returns_values = np.random.randn(n_days, n_assets) * 0.02
    for rank_i in range(5):
        returns_values[:, rank_i] += 0.01 * (5 - rank_i)

    returns_panel = pd.DataFrame(returns_values, index=dates, columns=assets)

    ic_series = cross_sectional_ic(factor_panel, returns_panel)
    assert isinstance(ic_series, pd.Series)
    assert len(ic_series) == n_days
    assert not ic_series.isna().all(), "IC series is all NaN"
    assert ic_series.mean() > 0, (
        f"Expected positive mean IC, got {ic_series.mean():.4f}"
    )

    # 验证空输入
    empty_factor = pd.DataFrame(index=dates[:0], columns=assets)
    empty_returns = pd.DataFrame(index=dates[:0], columns=assets)
    empty_ic = cross_sectional_ic(empty_factor, empty_returns)
    assert empty_ic.empty or empty_ic.isna().all(), (
        "Empty input should produce empty or all-NaN IC series"
    )


def test_cross_sectional_ic_long_method() -> None:
    """cross_sectional_ic long 方法与 rank 方法的输出形态。"""
    import numpy as np
    import pandas as pd
    from analysis_v2.core.ic_core import cross_sectional_ic

    np.random.seed(123)
    n_assets, n_days = 20, 10
    dates = pd.date_range("2025-06-01", periods=n_days, freq="B")
    assets = [f"s{i}" for i in range(n_assets)]

    factor = pd.DataFrame(np.random.randn(n_days, n_assets), index=dates, columns=assets)
    returns = pd.DataFrame(np.random.randn(n_days, n_assets) * 0.02, index=dates, columns=assets)

    ic_rank = cross_sectional_ic(factor, returns, method="rank", min_stocks=5)
    ic_long = cross_sectional_ic(factor, returns, method="long-short", min_stocks=5)

    assert isinstance(ic_rank, pd.Series)
    assert isinstance(ic_long, pd.Series)
    assert len(ic_rank) == n_days
    assert len(ic_long) == n_days
    # rank 和 long-short 两种方法的 IC 应该有相关性但不同
    if not ic_rank.isna().all() and not ic_long.isna().all():
        # 至少方向基本一致（大多数同号）
        mixed_sign = ((ic_rank > 0) & (ic_long < 0)).sum()
        assert mixed_sign < n_days / 2, "Rank and long-short IC disagree on direction"


# ═══════════════════════════════════════════════════════════════
# 10. Gate 机制数据验证
# ═══════════════════════════════════════════════════════════════


def test_gate_registry_mechanics() -> None:
    """GateRegistry 注册/查询机制正常。"""
    from analysis_v2.evaluation.gates import GateRegistry

    class DummyGate:
        name = "dummy_test_gate"

    # 注册 — register 返回注册的类
    result = GateRegistry.register(DummyGate)
    assert result is DummyGate
    assert "dummy_test_gate" in GateRegistry.list_gates()
    assert GateRegistry.get("dummy_test_gate") is DummyGate

    # 重复注册不产生重复条目（dict 覆盖）
    GateRegistry.register(DummyGate)
    GateRegistry.register(DummyGate)
    names = [n for n in GateRegistry.list_gates() if n == "dummy_test_gate"]
    assert len(names) == 1, "Duplicate registration should not duplicate entries"
    # 清理
    GateRegistry._gates.pop("dummy_test_gate", None)
    assert GateRegistry.get("dummy_test_gate") is None


def test_gate_subclass_hierarchy() -> None:
    """所有注册的 Gate 都是 Gate 基类的子类。"""
    from analysis_v2.evaluation.gates import (
        Gate,
        GateRegistry,
        QualityGateWrapper,
        OOSGateWrapper,
        DSRGate,
        FDRGate,
        AntiOverfitGate,
        AdversarialGate,
        CalendarGate,
        CalibrationGate,
        RegimeGate,
        CrossPoolGate,
        CrossAssetGate,
        WQGate,
    )

    for g_cls in [
        QualityGateWrapper, OOSGateWrapper, DSRGate,
        FDRGate, AntiOverfitGate, AdversarialGate,
        CalendarGate, CalibrationGate, RegimeGate,
        CrossPoolGate, CrossAssetGate, WQGate,
    ]:
        assert issubclass(g_cls, Gate), f"{g_cls.__name__} is not a Gate subclass"


# ═══════════════════════════════════════════════════════════════
# 11. 市场评估模块验证（新 statistics/market_assessment/）
# ═══════════════════════════════════════════════════════════════


def test_market_assessment_statistics_module_import() -> None:
    """statistics/market_assessment/ 新模块公共 API 可导入。"""
    from analysis_v2.evaluation.statistics.market_assessment import (
        assess,
        assess_4d,
        assess_full,
        list_presets,
        get_preset_dimensions,
    )
    assert callable(assess)
    assert callable(assess_4d)
    assert callable(assess_full)

    presets = list_presets()
    assert "4d" in presets
    assert "8d" in presets
    assert "15d" in presets

    dims_4d = get_preset_dimensions("4d")
    assert len(dims_4d) == 4
    assert dims_4d == ["Defense", "Alpha", "SMB", "Theme"]

    dims_8d = get_preset_dimensions("8d")
    assert len(dims_8d) == 8 or len(dims_8d) > 4


def test_market_assessment_reporting_legacy_path() -> None:
    """reporting/market_assessment 旧路径仍可导入（向前兼容）。"""
    from analysis_v2.evaluation.reporting.market_assessment import (
        DIMENSION_8,
        DIMENSION_13,
        DIMENSION_DEPRECATED,
        get_preset_dimensions,
        list_presets,
        discover_inputs,
    )
    assert len(DIMENSION_8) == 8
    assert len(DIMENSION_13) == 13
    assert callable(get_preset_dimensions)
    assert callable(list_presets)
    assert callable(discover_inputs)


# ═══════════════════════════════════════════════════════════════
# 12. __getattr__ 负测试 — 废弃符号完全不可达
# ═══════════════════════════════════════════════════════════════


def test_deprecated_names_not_in_module_attrs() -> None:
    """已从 _LAZY 删除的废弃名不可通过 __getattr__ 访问。

    这些符号已从 _LAZY 表删除，应引发 AttributeError。
    """
    import analysis_v2.evaluation as ev_mod

    gone = [
        "create_tear_sheet",
        "create_summary_table",
        "FactorEvaluationCertificate",
        "BatchEvaluationReport",
        "BatchState",
        "EvalDirectory",
        "load_raw_data",
    ]
    for name in gone:
        with pytest.raises(AttributeError, match=name):
            _ = getattr(ev_mod, name)

