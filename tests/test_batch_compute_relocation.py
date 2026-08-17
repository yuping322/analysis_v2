"""守护 batch_compute 迁移 (panel_utils/raw_formatter 从 factor_batch → factors/batch_compute)。

详见 docs/design/factor-batch-design.md §12 原意 与本次迁移 commit。
核心契约:
  1. 新路径 analysis_v2.factors.batch_compute 提供全部实现
  2. 旧路径 analysis_v2.factor_batch.{raw_formatter,panel_utils} 作为 stub 透明转发
  3. Layer-1 (factors) 不再反向依赖 Layer-2 (factor_batch)
  4. 加载完整 pipeline 模块图无循环依赖
"""

from __future__ import annotations

import importlib
import inspect
import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
NEW_PKG = "analysis_v2.factors.batch_compute"
NEW_PANEL = f"{NEW_PKG}.panel_compute"
NEW_RAW = f"{NEW_PKG}.raw_formatter"
OLD_PKG = "analysis_v2.factor_batch"
OLD_PANEL = f"{OLD_PKG}.panel_utils"
OLD_RAW = f"{OLD_PKG}.raw_formatter"

EXPECTED_PUBLIC_SYMBOLS = {
    "_GROUP_SPEC",
    "batch_format_raw_data",
    "compute_aroon_rsrs_factors",
    "compute_arb_psy_vr_factors",
    "compute_atr_factors",
    "compute_batch_factors",
    "compute_bollinger_factors",
    "compute_candlestick_factors",
    "compute_gs_quant_factors",
    "compute_ma_ema_factors",
    "compute_money_flow_factors",
    "compute_momentum_quality_factors",
    "compute_oscillator_factors",
    "compute_price_position_factors",
    "compute_risk_metrics",
    "compute_stat_factors",
    "compute_talib_factors",
    "compute_trend_factors",
    "compute_trix_mass_factors",
    "compute_volume_price_factors",
    "compute_wvad_vdiff_cr_factors",
    "format_raw_data",
}

EXPECTED_STUB_PANEL_SYMBOLS = {
    "_GROUP_SPEC",
    "compute_aroon_rsrs_factors",
    "compute_arb_psy_vr_factors",
    "compute_atr_factors",
    "compute_batch_factors",
    "compute_bollinger_factors",
    "compute_candlestick_factors",
    "compute_gs_quant_factors",
    "compute_ma_ema_factors",
    "compute_money_flow_factors",
    "compute_momentum_quality_factors",
    "compute_oscillator_factors",
    "compute_price_position_factors",
    "compute_risk_metrics",
    "compute_stat_factors",
    "compute_talib_factors",
    "compute_trend_factors",
    "compute_trix_mass_factors",
    "compute_volume_price_factors",
    "compute_wvad_vdiff_cr_factors",
}

EXPECTED_STUB_RAW_SYMBOLS = {"batch_format_raw_data", "format_raw_data"}


def _import(name):
    return importlib.import_module(name)


class TestNewPathImports:
    def test_package_importable(self):
        pkg = _import(NEW_PKG)
        assert pkg.__file__ is not None
        assert pkg.__name__ == NEW_PKG

    def test_panel_compute_module(self):
        mod = _import(NEW_PANEL)
        assert hasattr(mod, "_GROUP_SPEC")
        # _GROUP_SPEC 是 list[tuple[str, list[str]]]
        assert isinstance(mod._GROUP_SPEC, list)
        assert len(mod._GROUP_SPEC) >= 10
        for item in mod._GROUP_SPEC:
            assert len(item) == 2
            assert isinstance(item[0], str)
            assert isinstance(item[1], list)

    def test_raw_formatter_module(self):
        mod = _import(NEW_RAW)
        assert callable(mod.format_raw_data)
        assert callable(mod.batch_format_raw_data)

    @pytest.mark.parametrize("name", sorted(EXPECTED_PUBLIC_SYMBOLS))
    def test_public_symbol_exported(self, name):
        pkg = _import(NEW_PKG)
        assert hasattr(pkg, name), f"{NEW_PKG} 缺 {name}"
        assert name in pkg.__all__, f"{name} 不在 {NEW_PKG}.__all__"

    def test_all_actual_compute_functions_are_exposed(self):
        """__all__ 中所有 compute_* 都必须在 panel_compute 中真实定义。

        反向不成立:panel_compute 里的 compute_max_drawdown / compute_zscore
        是内部 helper,有意不暴露到 public API。
        """
        mod = _import(NEW_PANEL)
        pkg = _import(NEW_PKG)
        broken = sorted(
            n for n in pkg.__all__ if n.startswith("compute_") and not hasattr(mod, n)
        )
        assert not broken, f"__all__ 里有未定义的 compute_*:{broken}"

    def test_public_compute_subset_covered(self):
        """EXPECTED_PUBLIC_SYMBOLS 集合与 __all__ 一致 — 防止 EXPECTED 漂移。"""
        pkg = _import(NEW_PKG)
        compute_in_all = {n for n in pkg.__all__ if n.startswith("compute_")}
        expected_compute = {
            n for n in EXPECTED_PUBLIC_SYMBOLS if n.startswith("compute_")
        }
        assert compute_in_all == expected_compute, (
            f"compute_*:__all__={compute_in_all - expected_compute} 未登记; "
            f"EXPECTED={expected_compute - compute_in_all} 已不在 __all__"
        )


class TestOldPathPackageCompat:
    def test_format_raw_data_via_package(self):
        from analysis_v2.factor_batch import format_raw_data as f1
        from analysis_v2.factors.batch_compute import format_raw_data as f2

        assert f1 is f2

    def test_batch_format_raw_data_via_package(self):
        from analysis_v2.factor_batch import batch_format_raw_data as f1
        from analysis_v2.factors.batch_compute import batch_format_raw_data as f2

        assert f1 is f2

    def test_old_package_still_exposes_run(self):
        from analysis_v2.factor_batch import run, BatchConfig, BatchResult

        assert callable(run)
        assert BatchConfig.__module__.startswith("analysis_v2.factor_batch")


class TestOldPathSubmoduleCompat:
    def test_raw_formatter_submodule_imports(self):
        mod = _import(OLD_RAW)
        assert callable(mod.format_raw_data)
        assert callable(mod.batch_format_raw_data)

    def test_panel_utils_submodule_imports(self):
        mod = _import(OLD_PANEL)
        assert isinstance(mod._GROUP_SPEC, list)
        assert len(mod._GROUP_SPEC) >= 10

    @pytest.mark.parametrize("name", sorted(EXPECTED_STUB_RAW_SYMBOLS))
    def test_raw_stub_all_contains(self, name):
        mod = _import(OLD_RAW)
        assert name in mod.__all__
        assert hasattr(mod, name)

    @pytest.mark.parametrize("name", sorted(EXPECTED_STUB_PANEL_SYMBOLS))
    def test_panel_stub_all_contains(self, name):
        mod = _import(OLD_PANEL)
        assert name in mod.__all__
        assert hasattr(mod, name)

    def test_stub_modules_have_no_own_logic(self):
        """stub 不应有自己的 def/class,只是 re-export,避免成为逻辑副本。"""
        for modname in (OLD_RAW, OLD_PANEL):
            mod = _import(modname)
            # 区分本地定义 vs re-export:本地函数的 __module__ == stub 模块名
            local_defs = sorted(
                n
                for n, obj in vars(mod).items()
                if (inspect.isfunction(obj) or inspect.isclass(obj))
                and getattr(obj, "__module__", None) == modname
            )
            assert local_defs == [], (
                f"{modname} 不应有本地 def/class(只是 re-export 存根),"
                f"发现本地定义:{local_defs}"
            )


class TestSymbolIdentity:
    @pytest.mark.parametrize(
        "name",
        [
            "compute_batch_factors",
            "compute_ma_ema_factors",
            "compute_oscillator_factors",
            "format_raw_data",
            "batch_format_raw_data",
        ],
    )
    def test_function_identity_across_paths(self, name):
        from analysis_v2.factors.batch_compute import __dict__ as new_dict
        from analysis_v2.factor_batch.panel_utils import __dict__ as old_panel
        from analysis_v2.factor_batch.raw_formatter import __dict__ as old_raw

        assert name in new_dict, f"新路径缺 {name}"
        for d in (old_panel, old_raw):
            if name in d:
                assert d[name] is new_dict[name], f"{name} 在新旧路径下不是同一对象"

    @pytest.mark.parametrize(
        "name",
        [
            "compute_aroon_rsrs_factors",
            "compute_atr_factors",
            "compute_bollinger_factors",
            "compute_talib_factors",
        ],
    )
    def test_panel_stub_module_equals_new(self, name):
        from analysis_v2.factors.batch_compute.panel_compute import __dict__ as new
        from analysis_v2.factor_batch.panel_utils import __dict__ as old

        assert old[name] is new[name]
        assert old[name].__module__ == NEW_PANEL, (
            f"{name} 的 __module__ 仍指向 stub 而非新位置"
        )

    def test_group_spec_is_same_object(self):
        from analysis_v2.factors.batch_compute.panel_compute import (
            _GROUP_SPEC as NEW_SPEC,
        )
        from analysis_v2.factor_batch.panel_utils import _GROUP_SPEC as OLD_SPEC

        assert NEW_SPEC is OLD_SPEC
        import analysis_v2.factors.batch_compute as pkg

        assert pkg._GROUP_SPEC is NEW_SPEC


class TestLayerBoundary:
    def test_factors_dir_does_not_import_factor_batch(self):
        """Layer 1 (factors) 不应反向依赖 Layer 2 (factor_batch)。"""
        factors_dir = REPO_ROOT / "analysis_v2" / "factors"
        violations: list[tuple[Path, int, str]] = []
        pattern = re.compile(
            r"^\s*from\s+analysis_v2\.factor_batch(?:\s|\.)|"
            r"^\s*import\s+analysis_v2\.factor_batch(?:\s|$)"
        )
        for py in factors_dir.rglob("*.py"):
            try:
                src = py.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for n, line in enumerate(src.splitlines(), 1):
                if pattern.match(line):
                    violations.append((py, n, line.strip()))
        assert violations == [], "factors/ 下仍有反向依赖 factor_batch:\n" + "\n".join(
            f"  {p.relative_to(REPO_ROOT)}:{n}: {line}" for p, n, line in violations
        )

    def test_evaluation_does_not_import_factor_batch(self):
        """Layer 1 (evaluation) 不应反向依赖 Layer 2 (factor_batch)。

        2026-08-17：这条断言反过来了。原来它断言 `unified_types.py` **必须包含**
        `from analysis_v2.factor_batch.batch_engine import compute_factor`——当时
        那是「唯一剩下的、有意保留并隔离的」一条反向依赖，门禁守的是"别再多出
        第二条"。

        `114ba6e` 删掉 `FactorSpec.strategy_config` 死分支时把那条 import 一起
        删了（全仓 12 处 FactorSpec 构造点没有一处用它，protocol yaml 里也没有
        这个键），反向依赖归零——但门禁没跟着改，于是它开始断言一个已经不存在
        的东西，从那时起一直是红的（CI 当时跑不到 pytest，没人看见）。

        既然唯一的例外没了，正确的守法就是"一条都不许有"，与上面
        `test_factors_dir_does_not_import_factor_batch` 同一形状。
        """
        eval_dir = REPO_ROOT / "analysis_v2" / "evaluation"
        violations: list[tuple[Path, int, str]] = []
        pattern = re.compile(
            r"^\s*from\s+analysis_v2\.factor_batch(?:\s|\.)|"
            r"^\s*import\s+analysis_v2\.factor_batch(?:\s|$)"
        )
        for py in eval_dir.rglob("*.py"):
            try:
                src = py.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for n, line in enumerate(src.splitlines(), 1):
                if pattern.match(line):
                    violations.append((py, n, line.strip()))
        assert violations == [], (
            "evaluation/ 下出现了反向依赖 factor_batch（Layer 1 → Layer 2）:\n"
            + "\n".join(
                f"  {p.relative_to(REPO_ROOT)}:{n}: {line}"
                for p, n, line in violations
            )
        )


class TestNoCircularImport:
    def test_pipeline_imports_clean(self):
        from analysis_v2.factor_batch import pipeline

        assert hasattr(pipeline, "run")

    def test_cli_imports_clean(self):
        from analysis_v2.factor_batch import cli

        assert callable(cli.register)

    def test_all_phase_modules_import_clean(self):
        for name in (
            "pipeline",
            "_phase_compute",
            "_phase_write",
            "_pipeline_helpers",
            "_audit",
        ):
            mod = _import(f"analysis_v2.factor_batch.{name}")
            assert mod.__file__ is not None

    def test_backfill_imports_clean(self):
        from analysis_v2.factor_batch import backfill

        assert backfill.__file__ is not None

    def test_consolidation_imports_clean(self):
        from analysis_v2.factor_batch import consolidation
        from analysis_v2.factor_batch.consolidation import merge

        # merge_factors 在 consolidation/__init__.py 顶层 re-export,
        # 不在 merge.py 模块属性里
        assert "merge_factors" in consolidation.__all__
        assert callable(consolidation.merge_factors)
        from analysis_v2.factor_batch.consolidation import merge_factors

        assert callable(merge_factors)

    def test_full_module_graph_loaded(self):
        target_modules = [
            NEW_PKG,
            NEW_PANEL,
            NEW_RAW,
            OLD_PKG,
            OLD_PANEL,
            OLD_RAW,
            "analysis_v2.factor_batch.pipeline",
            "analysis_v2.factor_batch.cli",
            "analysis_v2.factor_batch._phase_compute",
            "analysis_v2.factor_batch._phase_write",
            "analysis_v2.factor_batch.backfill",
            "analysis_v2.factor_batch.consolidation",
        ]
        for m in target_modules:
            try:
                importlib.import_module(m)
            except Exception as e:
                pytest.fail(f"加载 {m} 失败:{type(e).__name__}: {e}")
        for m in target_modules:
            assert m in sys.modules


class TestExternalMetaStillWorks:
    def test_register_all_returns_expected_count(self):
        from analysis_v2.factors.external_meta import register_all

        n = register_all()
        assert n > 1000, f"register_all 返回 {n} 行,期望 >1000"

    def test_group_spec_lower_derivation_works(self):
        from analysis_v2.factors.batch_compute.panel_compute import _GROUP_SPEC

        # _GROUP_SPEC 是 list[tuple[str, list[str]]]
        groups = dict(_GROUP_SPEC)
        assert "talib" in groups
        upper = groups["talib"]
        assert isinstance(upper, list)
        assert len(upper) > 50
        lower = [c.lower() for c in upper]
        assert len(upper) == len(lower)
        assert all(c.islower() for c in lower)

    def test_external_meta_imports_from_new_path(self):
        text = (REPO_ROOT / "analysis_v2" / "factors" / "external_meta.py").read_text(
            encoding="utf-8"
        )
        assert "from analysis_v2.factor_batch" not in text
        assert "from analysis_v2.factors.batch_compute.panel_compute" in text


class TestStubModuleShape:
    def test_panel_utils_stub_docstring(self):
        text = (
            REPO_ROOT / "analysis_v2" / "factor_batch" / "panel_utils.py"
        ).read_text(encoding="utf-8")
        assert "向后兼容存根" in text
        assert NEW_PANEL in text

    def test_raw_formatter_stub_docstring(self):
        text = (
            REPO_ROOT / "analysis_v2" / "factor_batch" / "raw_formatter.py"
        ).read_text(encoding="utf-8")
        assert "向后兼容存根" in text
        assert NEW_RAW in text

    def test_new_path_does_not_exist_in_old_dir(self):
        old_dir = REPO_ROOT / "analysis_v2" / "factor_batch"
        sizes = {p.name: p.stat().st_size for p in old_dir.glob("*.py")}
        for name in ("panel_utils.py", "raw_formatter.py"):
            assert sizes[name] < 5_000, (
                f"{name} 体积 {sizes[name]} bytes,看起来不是 stub"
            )
