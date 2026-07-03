"""
因子引擎合并 & 重构 — 补充 6 个新角度的合成数据验证

覆盖 45 个已有测试未触及的领域：
  1. factor_batch 管道完整性（batch_engine 引入 + 模块连通性）
  2. 已删除模块全代码库审计（无任何引用遗存）
  3. 评估层分层正确性（statistics ↔ reporting 无反向依赖）
  4. 面板转发一致性（core ↔ eval ↔ data ↔ mining 转发链）
  5. 评价统计量连锁（IC → FDR 合成数据验证）
  6. 表达式引擎集成（expression evaluator 被正确使用）
"""

from __future__ import annotations

import importlib
import pathlib

import numpy as np
import pandas as pd
import pytest


# ═══════════════════════════════════════════════════════════════════
# 1. factor_batch 管道完整性
# ═══════════════════════════════════════════════════════════════════

class TestBatchEnginePipeline:
    """factor_batch 各组件可正常引入。"""

    def test_batch_engine_module_importable(self):
        """batch_engine 模块可以 import。"""
        mod = importlib.import_module("analysis_v2.factor_batch.batch_engine")
        assert mod is not None

    def test_factor_batch_config_loaded(self):
        """factor_batch.config.classify_factors 返回 dict。"""
        from analysis_v2.factor_batch.config import classify_factors
        result = classify_factors([])
        assert isinstance(result, dict)

    def test_factor_batch_pipeline_import(self):
        """factor_batch.pipeline.run 是可调用的。"""
        from analysis_v2.factor_batch.pipeline import run
        assert callable(run)

    def test_factor_batch_cross_function_import(self):
        """factor_batch.cross_sectional 模块可用。"""
        from analysis_v2.factor_batch import cross_sectional
        assert cross_sectional is not None


# ═══════════════════════════════════════════════════════════════════
# 2. 已删除模块全代码库审计
# ═══════════════════════════════════════════════════════════════════

class TestDeletedModulesAudit:
    """确保没有任何活动文件引用已删除的 expr_eval / expr_evaluator。"""

    SOURCE_DIRS = ["analysis_v2"]

    def _scan_py_files(self) -> list[pathlib.Path]:
        pyfiles: list[pathlib.Path] = []
        for d in self.SOURCE_DIRS:
            root = pathlib.Path(d)
            if not root.exists():
                continue
            for p in root.rglob("*.py"):
                if "/__pycache__/" in str(p) or "/.mypy_cache/" in str(p):
                    continue
                pyfiles.append(p)
        return pyfiles

    def test_no_import_of_deleted_module_core(self):
        """无文件 import core.expr_eval（注释中的文字引用不算）。"""
        patterns = [
            "from analysis_v2.core.expr_eval import",
            "import analysis_v2.core.expr_eval",
            "from analysis_v2.core import expr_eval",
        ]
        for pyfile in self._scan_py_files():
            try:
                text = pyfile.read_text(errors="replace")
            except Exception:
                continue
            for pat in patterns:
                if pat in text:
                    pytest.fail(f"{pyfile} 仍含 import 声明: {pat}")

    def test_no_import_of_deleted_module_fb(self):
        """无文件 import factor_batch.expr_evaluator（注释中的文字引用不算）。"""
        patterns = [
            "from analysis_v2.factor_batch.expr_evaluator import",
            "import analysis_v2.factor_batch.expr_evaluator",
            "from analysis_v2.factor_batch import expr_evaluator",
        ]
        for pyfile in self._scan_py_files():
            try:
                text = pyfile.read_text(errors="replace")
            except Exception:
                continue
            for pat in patterns:
                if pat in text:
                    pytest.fail(f"{pyfile} 仍含 import 声明: {pat}")

    def test_deleted_files_do_not_exist(self):
        """已删除的源文件确实不在磁盘上。"""
        assert not pathlib.Path("analysis_v2/core/expr_eval.py").exists()
        assert not pathlib.Path("analysis_v2/factor_batch/expr_evaluator.py").exists()

    def test_imports_unreachable(self):
        """import 已删除模块应当抛出 ModuleNotFoundError。"""
        with pytest.raises(ModuleNotFoundError, match="expr_eval"):
            importlib.import_module("analysis_v2.core.expr_eval")
        with pytest.raises(ModuleNotFoundError, match="expr_evaluator"):
            importlib.import_module("analysis_v2.factor_batch.expr_evaluator")


# ═══════════════════════════════════════════════════════════════════
# 3. 评估层分层正确性
# ═══════════════════════════════════════════════════════════════════

class TestEvaluationLayerBoundary:
    """Layer 1 (statistics) 不依赖 Layer 2/3 (reporting)，反之正常。"""

    def test_statistics_imports_no_reporting(self):
        """statistics 核心模块不 import reporting（AST 静态扫描）。"""
        import ast as _ast
        core_stats = [
            "ic_stability.py", "fdr.py", "dsr.py", "orthogonality.py",
            "candidate.py", "quality_gate.py", "scoring.py", "factor_correlation.py",
        ]
        root = pathlib.Path("analysis_v2/evaluation/statistics")
        for fname in core_stats:
            fpath = root / fname
            assert fpath.exists(), f"Missing: {fpath}"
            tree = _ast.parse(fpath.read_text())
            for node in _ast.walk(tree):
                if isinstance(node, _ast.ImportFrom) and node.module and "reporting" in node.module:
                    pytest.fail(f"{fpath} imports from reporting")

    def test_reporting_importable(self):
        """reporting/ 模块可以正常 import。"""
        from analysis_v2.evaluation.reporting.unified import UnifiedEvaluator
        from analysis_v2.evaluation.reporting.factor_report import FactorReport
        from analysis_v2.evaluation.reporting.oos_certificate import OOSCertificate
        assert UnifiedEvaluator is not None
        assert FactorReport is not None
        assert OOSCertificate is not None

    def test_evaluation_gates_importable(self):
        """evaluation/gates 各门可 import。"""
        from analysis_v2.evaluation.gates.dsr_gate import DSRGate
        assert DSRGate is not None


# ═══════════════════════════════════════════════════════════════════
# 4. 面板转发一致性
# ═══════════════════════════════════════════════════════════════════

class TestPanelForwardingConsistency:
    """core/panel → evaluation/panel_utils → data/panel_loader → mining/factor_panel
    的转发链：identity 级别的正确性。
    """

    def test_eval_panel_utils_is_core_panel(self):
        """evaluation/panel_utils.build_factor_panel 是 core/panel.build_factor_panel。"""
        from analysis_v2.evaluation.panel_utils import build_factor_panel as eval_build
        from analysis_v2.core.panel import build_factor_panel as core_build
        assert eval_build is core_build

    def test_mining_factor_panel_is_data_loader(self):
        """mining/factor_panel.build_factor_panel 是 data/panel_loader.build_factor_panel。"""
        from analysis_v2.mining.factor_panel import build_factor_panel as mining_build
        from analysis_v2.data.panel_loader import build_factor_panel as data_build
        assert mining_build is data_build

    def test_core_panel_multiindex_roundtrip(self):
        """core/panel: panel → multiindex → panel 无损。"""
        from analysis_v2.core.panel import panel_to_multiindex, multiindex_to_panel
        dates = pd.date_range("2026-01-01", periods=5, freq="D")
        symbols = [f"S{i:04d}" for i in range(3)]
        rng = np.random.default_rng(77)
        panel = pd.DataFrame(rng.random((5, 3)) * 100, index=dates, columns=symbols)
        mi = panel_to_multiindex(panel)
        restored = multiindex_to_panel(mi)
        pd.testing.assert_frame_equal(restored, panel)


# ═══════════════════════════════════════════════════════════════════
# 5. 评价统计量连锁 — IC → FDR → DSR 合成数据验证
# ═══════════════════════════════════════════════════════════════════

class TestEvaluationSignalChain:
    """使用构造数据验证 IC → FDR 管道各环节无误。"""

    def test_ic_perfectly_correlated(self):
        """完美正相关 → IC ≈ 1.0。"""
        from analysis_v2.core.ic_core import cross_sectional_ic
        dates = pd.date_range("2026-01-01", periods=5, freq="D")
        symbols = [f"S{i:04d}" for i in range(30)]
        rng = np.random.default_rng(42)
        factor = pd.DataFrame(rng.standard_normal((5, 30)), index=dates, columns=symbols)
        returns = pd.DataFrame(
            factor.values + rng.normal(0, 0.001, (5, 30)),
            index=dates, columns=symbols,
        )
        ic = cross_sectional_ic(factor, returns)
        assert isinstance(ic, pd.Series)
        assert ic.mean() > 0.95

    def test_ic_perfectly_anticorrelated(self):
        """完美负相关 → IC ≈ -1.0。"""
        from analysis_v2.core.ic_core import cross_sectional_ic
        dates = pd.date_range("2026-01-01", periods=5, freq="D")
        symbols = [f"S{i:04d}" for i in range(30)]
        rng = np.random.default_rng(42)
        factor = pd.DataFrame(rng.standard_normal((5, 30)), index=dates, columns=symbols)
        returns = pd.DataFrame(
            -factor.values + rng.normal(0, 0.001, (5, 30)),
            index=dates, columns=symbols,
        )
        ic = cross_sectional_ic(factor, returns)
        assert isinstance(ic, pd.Series)
        assert ic.mean() < -0.95

    def test_ic_random_uncorrelated(self):
        """随机不相关 → IC 均值 ≈ 0。"""
        from analysis_v2.core.ic_core import cross_sectional_ic
        dates = pd.date_range("2026-01-01", periods=100, freq="D")
        symbols = [f"S{i:04d}" for i in range(50)]
        rng = np.random.default_rng(9999)
        factor = pd.DataFrame(rng.standard_normal((100, 50)), index=dates, columns=symbols)
        returns = pd.DataFrame(rng.standard_normal((100, 50)), index=dates, columns=symbols)
        ic = cross_sectional_ic(factor, returns)
        assert abs(ic.mean()) < 0.15

    def test_ic_rank_ic_sign_consistent(self):
        """Pearson IC 与 Rank IC 符号一致。"""
        from analysis_v2.core.ic_core import cross_sectional_ic, cross_sectional_rank_ic
        dates = pd.date_range("2026-01-01", periods=30, freq="D")
        symbols = [f"S{i:04d}" for i in range(40)]
        rng = np.random.default_rng(444)
        factor = pd.DataFrame(rng.standard_normal((30, 40)), index=dates, columns=symbols)
        returns = pd.DataFrame(
            factor.values * 0.7 + rng.standard_normal((30, 40)) * 0.3,
            index=dates, columns=symbols,
        )
        ic = cross_sectional_ic(factor, returns)
        rank_ic = cross_sectional_rank_ic(factor, returns)
        for i in range(len(ic)):
            if not np.isnan(ic.iloc[i]) and not np.isnan(rank_ic.iloc[i]):
                assert np.sign(ic.iloc[i]) == np.sign(rank_ic.iloc[i])

    def test_ic_summary_keys(self):
        """ic_summary 包含关键指标。"""
        from analysis_v2.core.ic_core import cross_sectional_ic, ic_summary
        dates = pd.date_range("2026-01-01", periods=80, freq="D")
        symbols = [f"S{i:04d}" for i in range(50)]
        rng = np.random.default_rng(666)
        factor = pd.DataFrame(rng.standard_normal((80, 50)), index=dates, columns=symbols)
        returns = pd.DataFrame(
            factor.values * 0.3 + rng.standard_normal((80, 50)) * 0.7,
            index=dates, columns=symbols,
        )
        ic = cross_sectional_ic(factor, returns)
        summary = ic_summary(ic)
        for key in ("ic_mean", "ic_std", "ic_ir", "ic_positive_ratio"):
            assert key in summary, f"Missing: {key}"
        assert 0 <= summary["ic_positive_ratio"] <= 1

    def test_ic_with_nan_graceful(self):
        """IC 计算在因子含 NaN 时不会崩溃。"""
        from analysis_v2.core.ic_core import cross_sectional_ic
        dates = pd.date_range("2026-01-01", periods=10, freq="D")
        symbols = [f"S{i:04d}" for i in range(20)]
        rng = np.random.default_rng(55)
        factor = pd.DataFrame(rng.standard_normal((10, 20)), index=dates, columns=symbols)
        returns = pd.DataFrame(rng.standard_normal((10, 20)), index=dates, columns=symbols)
        factor.values[rng.random((10, 20)) < 0.15] = np.nan
        ic = cross_sectional_ic(factor, returns)
        assert len(ic) == 10
        assert ic.isna().sum() <= len(ic)

    def test_ic_constant_factor_safe(self):
        """常值因子 → IC 全部 NaN。"""
        from analysis_v2.core.ic_core import cross_sectional_ic
        dates = pd.date_range("2026-01-01", periods=5, freq="D")
        symbols = [f"S{i:04d}" for i in range(10)]
        rng = np.random.default_rng(77)
        factor = pd.DataFrame(np.ones((5, 10)) * 42.0, index=dates, columns=symbols)
        returns = pd.DataFrame(rng.standard_normal((5, 10)), index=dates, columns=symbols)
        ic = cross_sectional_ic(factor, returns)
        assert ic.isna().all()

    def test_fdr_pvalue_correction(self):
        """FDRController 对已知 p-value 序列做校正不崩溃。"""
        from analysis_v2.evaluation.statistics.fdr import FDRController
        rng = np.random.default_rng(123)
        pvals = sorted(rng.random(20))  # 排序的随机 p 值
        controller = FDRController()
        result = controller.correct_multiple_testing(pvals)
        assert result is not None
        assert hasattr(result, "original_pvalues")
        assert hasattr(result, "corrected_pvalues")
        assert len(result.original_pvalues) == 20
        assert len(result.corrected_pvalues) == 20


# ═══════════════════════════════════════════════════════════════════
# 6. 表达式引擎集成
# ═══════════════════════════════════════════════════════════════════

class TestExpressionEvaluatorIntegration:
    """evaluate_panel_expression 在合成数据上的已知值验证。"""

    def test_direct_evaluate(self):
        """evaluate_panel_expression 可直接调用。"""
        from analysis_v2.factors.expression.evaluator import evaluate_panel_expression
        dates = pd.date_range("2026-01-01", periods=5, freq="D")
        p = pd.DataFrame({"close": [100.0, 102.0, 101.0, 105.0, 110.0]}, index=dates)
        r = evaluate_panel_expression("close + 1", p)
        assert r is not None
        assert isinstance(r, pd.Series)
        assert len(r) == 5
        assert r.iloc[0] == 101.0

    def test_arithmetic_known_values(self):
        """已知值验证: A + B, A - B, A * B, A / B。"""
        from analysis_v2.factors.expression.evaluator import evaluate_panel_expression
        dates = pd.date_range("2026-01-01", periods=5, freq="D")
        p = pd.DataFrame({
            "A": [10.0, 20.0, 30.0, 40.0, 50.0],
            "B": [1.0, 2.0, 3.0, 4.0, 5.0],
        }, index=dates)

        for expr, expected_fn in [
            ("A + B", lambda a, b: a + b),
            ("A - B", lambda a, b: a - b),
            ("A * B", lambda a, b: a * b),
            ("A / B", lambda a, b: a / b),
        ]:
            r = evaluate_panel_expression(expr, p)
            expected = expected_fn(p["A"], p["B"])
            pd.testing.assert_series_equal(r, expected, check_names=False)

    def test_abs_known(self):
        """abs(A) 已知值。"""
        from analysis_v2.factors.expression.evaluator import evaluate_panel_expression
        dates = pd.date_range("2026-01-01", periods=3, freq="D")
        p = pd.DataFrame({"A": [-3.0, 0.0, 5.0]}, index=dates)
        r = evaluate_panel_expression("abs(A)", p)
        expected = pd.Series([3.0, 0.0, 5.0], index=dates)
        pd.testing.assert_series_equal(r, expected, check_names=False)

    def test_sign_known(self):
        """sign(A) 已知值。"""
        from analysis_v2.factors.expression.evaluator import evaluate_panel_expression
        dates = pd.date_range("2026-01-01", periods=3, freq="D")
        p = pd.DataFrame({"A": [-5.0, 0.0, 3.0]}, index=dates)
        r = evaluate_panel_expression("sign(A)", p)
        expected = pd.Series([-1.0, 0.0, 1.0], index=dates)
        pd.testing.assert_series_equal(r, expected, check_names=False)
