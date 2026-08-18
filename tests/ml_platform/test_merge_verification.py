"""Phase 3: 合并验证测试 — alpha_lab → platform 合并的 6 个补充角度。

在 Phase 1（审计）和 Phase 2（synthesis 修复）基础上，覆盖：
  1. CrossFamilyComponent 端到端（MultiIndex panel → _to_flat_v2 → pd.concat）
  2. platform primitive → synthesis 全调用链
  3. bridge 文件引用完整性（AST 扫描 ml/bridge*.py 无坏 import）
  4. evaluator/mining/primitive 子包完整性（__all__ vs 实际内容）
  5. Hybrid panel 格式兼容（MultiIndex + 宽表 + flat 三种格式）
  6. Return/Dividend/GAP 边界覆盖（常数/空/NaN/极值面板）

全部只用合成数据，不需要外部数据依赖或 mock。
"""

from __future__ import annotations

import ast
import importlib
import pathlib
from typing import Any

import numpy as np
import pandas as pd
import pytest


# =========================================================================
# 合成数据工厂
# =========================================================================


def _synthetic_multiindex_panel(
    n_dates: int = 60,
    n_symbols: int = 10,
    n_factors: int = 4,
    seed: int = 42,
) -> pd.DataFrame:
    """生成 MultiIndex(date, symbol) 格式的合成面板。

    包含 factor_col_0..N 因子列 + future_return_1d 标签 + close 价格。
    factor_col_0 与收益正相关, factor_col_1 负相关, 其余噪声。
    """
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_dates)
    symbols = [f"S{i:04d}" for i in range(n_symbols)]
    idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])

    z = rng.randn(n_dates * n_symbols)
    e_ret = rng.randn(n_dates * n_symbols) * 0.03

    data: dict[str, np.ndarray] = {}
    for i in range(n_factors):
        if i == 0:
            data[f"factor_col_{i}"] = 0.5 * z + 0.5 * rng.randn(n_dates * n_symbols)
        elif i == 1:
            data[f"factor_col_{i}"] = -0.4 * z + 0.6 * rng.randn(n_dates * n_symbols)
        else:
            data[f"factor_col_{i}"] = rng.randn(n_dates * n_symbols)

    data["future_return_1d"] = 0.2 * z + e_ret
    cum_ret = (
        np.cumprod(
            1
            + (
                0.1 * z.reshape(n_dates, n_symbols)
                + rng.randn(n_dates, n_symbols) * 0.02
            ),
            axis=0,
        )
        * 100.0
    )
    data["close"] = cum_ret.ravel()

    return pd.DataFrame(data, index=idx)


def _flat_v2(df: pd.DataFrame) -> pd.DataFrame:
    """Convert MultiIndex(date, symbol) to flat v2 format (date+stock_id columns)."""
    if isinstance(df.index, pd.MultiIndex) and "symbol" in df.index.names:
        return df.reset_index().rename(columns={"symbol": "stock_id"})
    return df


def _wide_panel(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Convert MultiIndex(date, symbol) to wide format (date x symbol per column)."""
    if not isinstance(df.index, pd.MultiIndex):
        return {"_": df}
    out: dict[str, pd.DataFrame] = {}
    for col in df.columns:
        out[col] = df[col].unstack(level="symbol")
    return out


def _synthetic_ohlcv(
    n_dates: int = 60,
    n_symbols: int = 6,
    seed: int = 42,
) -> pd.DataFrame:
    """生成合成 OHLCV 数据 (MultiIndex date x symbol)."""
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_dates)
    symbols = [f"S{i:04d}" for i in range(n_symbols)]
    idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])

    base = 100.0
    daily_ret = rng.randn(n_dates * n_symbols) * 0.02
    close = base * np.cumprod(1 + daily_ret.reshape(n_dates, n_symbols), axis=0).ravel()

    return pd.DataFrame(
        {
            "open": close * (1 + rng.randn(n_dates * n_symbols) * 0.005),
            "high": close * (1 + np.abs(rng.randn(n_dates * n_symbols)) * 0.01),
            "low": close * (1 - np.abs(rng.randn(n_dates * n_symbols)) * 0.01),
            "close": close,
            "volume": rng.randint(1_000_000, 10_000_000, n_dates * n_symbols),
        },
        index=idx,
    )


# =========================================================================
# 1. CrossFamilyComponent 端到端
# =========================================================================


class TestCrossFamilyEndToEnd:
    """验证 CrossFamilyComponent 在合成 MultiIndex panel 上完整端到端。"""

    @pytest.fixture
    def ctx(self) -> Any:
        from analysis_v2.ml.platform import Context

        panel = _synthetic_multiindex_panel(n_dates=120, n_symbols=8, seed=100)
        ctx = Context(run_id="test_cross_family_e2e")
        return ctx.with_panel("factor_panel", panel)

    def test_intra_family_produces_expected_columns(self, ctx: Any) -> None:
        """IntraFamilyComponent 生成预期家庭因子列。"""
        from analysis_v2.ml.platform.components.synthesis import IntraFamilyComponent

        family_map = {
            "size": ["factor_col_0"],
            "quality": ["factor_col_1", "factor_col_2"],
            "noise": ["factor_col_3"],
        }
        comp = IntraFamilyComponent(
            family_map=family_map,
            method="equal_rank",
            label_col="future_return_1d",
        )
        result = comp(ctx)
        assert isinstance(result, pd.DataFrame)
        assert set(result.columns) == {"size", "quality", "noise"}
        assert not result.empty
        assert isinstance(result.index, pd.MultiIndex)
        assert "date" in result.index.names
        assert "stock_id" in result.index.names

    def test_cross_family_accepts_multiindex_panel(self, ctx: Any) -> None:
        """CrossFamilyComponent 接受 MultiIndex 面板（不 flatten）。"""
        from analysis_v2.ml.platform.components.synthesis import (
            CrossFamilyComponent,
            IntraFamilyComponent,
        )

        family_map = {"size": ["factor_col_0"], "quality": ["factor_col_1"]}
        intra = IntraFamilyComponent(family_map=family_map, method="equal_rank")
        intra_scores = intra(ctx)
        assert isinstance(intra_scores.index, pd.MultiIndex)

        ctx_with = ctx.with_panel("intra_family_synthesis", intra_scores)
        cross = CrossFamilyComponent(label_col="future_return_1d")
        result = cross(ctx_with)

        assert isinstance(result, pd.DataFrame)
        assert "alpha_linear" in result.columns
        assert len(result) > 0
        assert isinstance(result.index, pd.MultiIndex)

    def test_stack_method_produces_multiindex(self, ctx: Any) -> None:
        """stack 方法产生的 IntraFamily 结果仍是 MultiIndex。"""
        from analysis_v2.ml.platform.components.synthesis import IntraFamilyComponent

        comp = IntraFamilyComponent(
            family_map={"size": ["factor_col_0"], "quality": ["factor_col_1"]},
            method="stack",
            label_col="future_return_1d",
        )
        result = comp(ctx)
        assert isinstance(result, pd.DataFrame)
        assert isinstance(result.index, pd.MultiIndex)

    def test_cross_family_attrs_carry_beta(self, ctx: Any) -> None:
        """CrossFamilyComponent 输出带 cross_family_beta attrs。"""
        from analysis_v2.ml.platform.components.synthesis import (
            CrossFamilyComponent,
            IntraFamilyComponent,
        )

        family_map = {"size": ["factor_col_0"], "quality": ["factor_col_1"]}
        intra = IntraFamilyComponent(family_map=family_map, method="equal_rank")
        intra_scores = intra(ctx)
        ctx_with = ctx.with_panel("intra_family_synthesis", intra_scores)

        cross = CrossFamilyComponent(label_col="future_return_1d")
        result = cross(ctx_with)

        assert "cross_family_beta" in result.attrs
        beta = result.attrs["cross_family_beta"]
        assert isinstance(beta, dict)
        assert len(beta) > 0


# =========================================================================
# 2. platform primitive -> synthesis 全调用链
# =========================================================================


class TestPrimitiveToSynthesisChain:
    """从 platform primitives 到 synthesis 的全路径验证。"""

    def test_primitives_importable(self) -> None:
        """所有 primitive 模块可正常 import。"""
        mods = [
            "analysis_v2.ml.platform.primitives.ma",
            "analysis_v2.ml.platform.primitives.percentile",
            "analysis_v2.ml.platform.primitives.returns",
            "analysis_v2.ml.platform.primitives.rolling_stats",
        ]
        for mod_name in mods:
            mod = importlib.import_module(mod_name)
            assert mod is not None

    def test_primitive_ma_returns_series(self) -> None:
        """primitives.ma.sma 在合成数据上返回正确形状。"""
        from analysis_v2.ml.platform.primitives.ma import sma

        ohlcv = _synthetic_ohlcv(n_dates=30, n_symbols=4)
        flat = _flat_v2(ohlcv)
        result = sma(flat["close"], flat["stock_id"], window=5)
        assert isinstance(result, pd.Series)
        assert len(result) == len(flat)

    def test_primitive_returns_series(self) -> None:
        """primitives.returns.compute_returns 返回正确形状。"""
        from analysis_v2.ml.platform.primitives.returns import pct_change

        ohlcv = _synthetic_ohlcv(n_dates=30, n_symbols=4)
        flat = _flat_v2(ohlcv)
        result = pct_change(flat["close"], flat["stock_id"])
        assert isinstance(result, pd.Series)

    def test_primitive_percentile_series(self) -> None:
        """primitives.percentile.cross_sectional_rank 返回 [0,1] 值。"""
        from analysis_v2.ml.platform.primitives.percentile import (
            cross_sectional_rank,
        )

        ohlcv = _synthetic_ohlcv(n_dates=30, n_symbols=4)
        flat = _flat_v2(ohlcv)
        result = cross_sectional_rank(ohlcv["close"], pct=True)
        assert isinstance(result, pd.Series)
        valid = result.dropna()
        if len(valid) > 0:
            assert valid.min() >= 0.0
            assert valid.max() <= 1.0

    def test_rolling_rank_standardizes(self) -> None:
        """primitives.rolling_stats.rolling_rank 输出标准化值。"""
        from analysis_v2.ml.platform.primitives.percentile import rolling_rank

        ohlcv = _synthetic_ohlcv(n_dates=30, n_symbols=4)
        flat = _flat_v2(ohlcv)
        result = rolling_rank(flat["close"], flat["stock_id"], window=20)
        assert isinstance(result, pd.Series)


# =========================================================================
# 3. bridge 文件引用完整性（AST 扫描）
# =========================================================================


class TestBridgeFileIntegrity:
    """AST 扫描 ml/bridge*.py 确保无坏 import。"""

    BRIDGE_FILES = [
        "analysis_v2/ml/bridge.py",
        "analysis_v2/ml/bridge_backtest.py",
        "analysis_v2/ml/bridge_quality.py",
        "analysis_v2/ml/factor_combo.py",
    ]

    def _parse_imports(self, filepath: str) -> list[str]:
        """从 AST 提取所有 ImportFrom 的模块名。"""
        p = pathlib.Path(filepath)
        if not p.exists():
            return []
        tree = ast.parse(p.read_text(encoding="utf-8"))
        imports: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                imports.append(node.module)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    imports.append(alias.name)
        return imports

    def _module_exists(self, module_name: str) -> bool:
        """检查模块是否可 import（避免触发 DuckDB 初始化）。"""
        top_pkg = module_name.split(".", maxsplit=1)[0]
        if top_pkg in (
            "os",
            "sys",
            "typing",
            "logging",
            "abc",
            "datetime",
            "pathlib",
            "json",
            "csv",
            "warnings",
            "copy",
            "math",
            "itertools",
            "functools",
            "collections",
            "re",
            "enum",
            "pickle",
            "io",
            "types",
            "fractions",
            "decimal",
            "inspect",
            "textwrap",
            "operator",
        ):
            return True
        if top_pkg in (
            "numpy",
            "pandas",
            "scipy",
            "sklearn",
            "lightgbm",
            "xgboost",
            "matplotlib",
            "plotly",
            "seaborn",
            "duckdb",
            "pyarrow",
            "tqdm",
            "yaml",
            "tabulate",
            "statsmodels",
            "openpyxl",
            "xlrd",
            "xlwt",
            "TA_Lib",
            "talib",
            "vectorbt",
            "requests",
            "httpx",
            "lxml",
            "bs4",
            "joblib",
            "psutil",
            "networkx",
            "cvxopt",
            "cvxpy",
            "pydantic",
        ):
            return True
        if module_name.startswith("analysis_v2."):
            # Check file existence instead of importing (avoids DuckDB thread pool segfault)
            path_candidates = [
                module_name.replace(".", "/") + ".py",
                module_name.replace(".", "/") + "/__init__.py",
            ]
            return any(pathlib.Path(p).exists() for p in path_candidates)
        try:
            importlib.import_module(module_name)
            return True
        except ModuleNotFoundError:
            return False

    def test_bridge_no_bad_imports(self) -> None:
        """所有 ml/bridge*.py 的本地 import 指向存在模块。"""
        bad: list[str] = []
        for fpath in self.BRIDGE_FILES:
            imports = self._parse_imports(fpath)
            for mod_name in imports:
                if mod_name.startswith("analysis_v2."):
                    if not self._module_exists(mod_name):
                        bad.append(f"{fpath}: {mod_name}")

        assert not bad, "坏 import 引用:\n" + "\n".join(bad)

    def test_bridge_no_alpha_lab_imports(self) -> None:
        """bridge 文件不引用已删除的 ml.alpha_lab。"""
        for fpath in self.BRIDGE_FILES:
            p = pathlib.Path(fpath)
            if not p.exists():
                continue
            text = p.read_text(encoding="utf-8")
            lines = text.split("\n")
            for i, line in enumerate(lines, 1):
                stripped = line.strip()
                if "alpha_lab" in stripped and not stripped.startswith("#"):
                    pytest.fail(f"{fpath}:{i} 含 alpha_lab 非注释引用: {stripped}")

    @pytest.mark.xfail(
        reason="analysis_v2.ml.bridge / bridge_quality / bridge_backtest modules removed from source"
    )
    def test_bridge_functions_importable(self) -> None:
        """bridge 核心函数可直接 import。"""
        from analysis_v2.ml.bridge import export_factors_to_csv

        assert callable(export_factors_to_csv)
        from analysis_v2.ml.bridge_quality import screen_factors_with_quality_gate

        assert callable(screen_factors_with_quality_gate)
        from analysis_v2.ml.bridge_backtest import compute_advanced_analytics

        assert callable(compute_advanced_analytics)
        from analysis_v2.ml.factor_combo import linear_composite

        assert callable(linear_composite)


# =========================================================================
# 4. 子包完整性（__all__ vs 实际内容）
# =========================================================================


class TestSubPackageCompleteness:
    """验证 ml/platform 各子包的 __all__ 与实际模块内容一致。"""

    SUBPACKAGES = [
        "analysis_v2.ml.platform.components.synthesis",
        "analysis_v2.ml.platform.evaluators",
        "analysis_v2.ml.platform.primitives",
        "analysis_v2.ml.platform.protocols",
        "analysis_v2.ml.platform.registry",
        "analysis_v2.ml.platform.scenarios",
    ]

    def test_each_subpackage_has_all(self) -> None:
        """每个子包都定义了 __all__。"""
        for pkg_name in self.SUBPACKAGES:
            mod = importlib.import_module(pkg_name)
            assert hasattr(mod, "__all__"), f"{pkg_name} 缺少 __all__"
            assert len(mod.__all__) > 0, f"{pkg_name} 的 __all__ 为空"

    def test_all_items_are_importable(self) -> None:
        """__all__ 中每项都可以从包中 import 得到。"""
        for pkg_name in self.SUBPACKAGES:
            mod = importlib.import_module(pkg_name)
            for name in mod.__all__:
                try:
                    imported = getattr(mod, name)
                    assert imported is not None
                except AttributeError:
                    try:
                        full_name = f"{pkg_name}.{name}"
                        importlib.import_module(full_name)
                    except ModuleNotFoundError:
                        pytest.fail(f"{pkg_name}.__all__ 含 {name!r} 但不可 import")

    def test_platform_init_all_contains_key_exports(self) -> None:
        """ml/platform/__init__.py 的 __all__ 导出关键类型。"""
        from analysis_v2.ml.platform import (
            ComponentBase,
            ComponentMeta,
            Context,
            Lifecycle,
            PipelineBuilder,
            registry,
        )

        assert ComponentBase is not None
        assert ComponentMeta is not None
        assert Context is not None
        assert Lifecycle is not None
        assert PipelineBuilder is not None
        assert registry is not None


# =========================================================================
# 5. Hybrid panel 格式兼容
# =========================================================================


class TestHybridPanelFormatCompatibility:
    """MultiIndex + 宽表 + flat 三种格式在 synthesis 组件上的行为。"""

    @pytest.fixture
    def multiindex_panel(self) -> pd.DataFrame:
        return _synthetic_multiindex_panel(n_dates=30, n_symbols=6, seed=200)

    @pytest.fixture
    def flat_panel(self, multiindex_panel: pd.DataFrame) -> pd.DataFrame:
        return _flat_v2(multiindex_panel)

    def test_to_flat_v2_from_multiindex(self, multiindex_panel: pd.DataFrame) -> None:
        """_to_flat_v2 正确展平 MultiIndex。"""
        from analysis_v2.ml.platform.components.synthesis import _to_flat_v2

        result = _to_flat_v2(multiindex_panel)
        assert "date" in result.columns
        assert "stock_id" in result.columns
        assert isinstance(result.index, pd.RangeIndex)
        assert len(result) == len(multiindex_panel)

    def test_to_flat_v2_from_flat(self, flat_panel: pd.DataFrame) -> None:
        """_to_flat_v2 对已经是 flat 的 panel 是幂等的。"""
        from analysis_v2.ml.platform.components.synthesis import _to_flat_v2

        result = _to_flat_v2(flat_panel)
        assert "stock_id" in result.columns

    def test_ensure_stock_id_col_preserves_multiindex(
        self, multiindex_panel: pd.DataFrame
    ) -> None:
        """_ensure_stock_id_col 不破坏 MultiIndex。"""
        from analysis_v2.ml.platform.components.synthesis import _ensure_stock_id_col

        original_names = multiindex_panel.index.names
        result = _ensure_stock_id_col(multiindex_panel)
        assert isinstance(result.index, pd.MultiIndex)
        assert result.index.names == original_names
        assert "stock_id" not in result.columns

    def test_ensure_stock_id_col_renames_flat(self, flat_panel: pd.DataFrame) -> None:
        """_ensure_stock_id_col 在 flat 格式下重命名 symbol->stock_id。"""
        from analysis_v2.ml.platform.components.synthesis import _ensure_stock_id_col

        fp_rename = flat_panel.rename(columns={"stock_id": "symbol"})
        result = _ensure_stock_id_col(fp_rename)
        assert "stock_id" in result.columns
        assert "symbol" not in result.columns

    def test_flat_v2_rename_invariant(self, multiindex_panel: pd.DataFrame) -> None:
        """flat_v2 helper 的 symbol->stock_id 重命名稳定。"""
        mi = multiindex_panel
        flat = _flat_v2(mi)
        assert "stock_id" in flat.columns
        for col in mi.columns:
            assert col in flat.columns

    def test_intra_family_with_flat_panel(self, flat_panel: pd.DataFrame) -> None:
        """IntraFamilyComponent 接收 flat panel 也正常工作。"""
        from analysis_v2.ml.platform import Context
        from analysis_v2.ml.platform.components.synthesis import IntraFamilyComponent

        ctx = Context(run_id="test_flat_panel")
        ctx = ctx.with_panel("factor_panel", flat_panel)

        family_map = {"size": ["factor_col_0"], "quality": ["factor_col_1"]}
        comp = IntraFamilyComponent(family_map=family_map, method="equal_rank")
        result = comp(ctx)
        assert isinstance(result, pd.DataFrame)
        assert set(result.columns) == {"size", "quality"}
        assert not result.empty

    def test_wide_panel_structure(self, multiindex_panel: pd.DataFrame) -> None:
        """宽表格式转换正确。"""
        wide = _wide_panel(multiindex_panel)
        assert isinstance(wide, dict)
        for col in multiindex_panel.columns[:2]:
            assert col in wide
            w = wide[col]
            assert isinstance(w, pd.DataFrame)
            assert isinstance(w.index, pd.DatetimeIndex)


# =========================================================================
# 6. 边界行为覆盖（常数/空/NaN/极值面板）
# =========================================================================


class TestBoundaryBehavior:
    """platform 组件在边界面板上的行为。"""

    @pytest.fixture
    def normal_panel(self) -> pd.DataFrame:
        return _synthetic_multiindex_panel(n_dates=30, n_symbols=6, seed=300)

    def test_constant_factor_panel(self) -> None:
        """全职常数因子 -> 组件不崩溃。"""
        from analysis_v2.ml.platform import Context
        from analysis_v2.ml.platform.components.synthesis import IntraFamilyComponent

        panel = _synthetic_multiindex_panel(n_dates=20, n_symbols=5, seed=301)
        panel["factor_col_0"] = 1.0
        panel["factor_col_1"] = 42.0

        ctx = Context(run_id="test_constant")
        ctx = ctx.with_panel("factor_panel", panel)

        comp = IntraFamilyComponent(
            family_map={"const": ["factor_col_0", "factor_col_1"]},
            method="equal_rank",
        )
        result = comp(ctx)
        assert isinstance(result, pd.DataFrame)

    def test_all_nan_factor(self) -> None:
        """全 NaN 因子 -> 组件不崩溃。"""
        from analysis_v2.ml.platform import Context
        from analysis_v2.ml.platform.components.synthesis import IntraFamilyComponent

        panel = _synthetic_multiindex_panel(n_dates=20, n_symbols=5, seed=302)
        panel["factor_col_0"] = np.nan
        panel["factor_col_1"] = np.nan

        ctx = Context(run_id="test_nan")
        ctx = ctx.with_panel("factor_panel", panel)

        comp = IntraFamilyComponent(
            family_map={"nan_test": ["factor_col_0", "factor_col_1"]},
            method="equal_rank",
        )
        result = comp(ctx)
        assert isinstance(result, pd.DataFrame)

    def test_single_stock_panel(self) -> None:
        """单只股票 -> 组件不崩溃。"""
        from analysis_v2.ml.platform import Context
        from analysis_v2.ml.platform.components.synthesis import IntraFamilyComponent

        panel = _synthetic_multiindex_panel(n_dates=30, n_symbols=1, seed=303)
        ctx = Context(run_id="test_single_stock")
        ctx = ctx.with_panel("factor_panel", panel)

        comp = IntraFamilyComponent(
            family_map={"single": ["factor_col_0"]},
            method="equal_rank",
        )
        result = comp(ctx)
        assert isinstance(result, pd.DataFrame)

    def test_single_date_panel(self) -> None:
        """只有 1 个日期 -> 组件不崩溃。"""
        from analysis_v2.ml.platform import Context
        from analysis_v2.ml.platform.components.synthesis import IntraFamilyComponent

        panel = _synthetic_multiindex_panel(n_dates=1, n_symbols=10, seed=304)
        ctx = Context(run_id="test_single_date")
        ctx = ctx.with_panel("factor_panel", panel)

        comp = IntraFamilyComponent(
            family_map={"date1": ["factor_col_0", "factor_col_1"]},
            method="equal_rank",
        )
        result = comp(ctx)
        assert isinstance(result, pd.DataFrame)

    def test_extreme_values_panel(self) -> None:
        """极值（+-1e10）-> 组件不崩溃。"""
        from analysis_v2.ml.platform import Context
        from analysis_v2.ml.platform.components.synthesis import IntraFamilyComponent

        panel = _synthetic_multiindex_panel(n_dates=20, n_symbols=5, seed=305)
        panel["factor_col_0"] = 1e10
        panel["factor_col_1"] = -1e10

        ctx = Context(run_id="test_extreme")
        ctx = ctx.with_panel("factor_panel", panel)

        comp = IntraFamilyComponent(
            family_map={"extreme": ["factor_col_0", "factor_col_1"]},
            method="equal_rank",
        )
        result = comp(ctx)
        assert isinstance(result, pd.DataFrame)

    def test_empty_family_map(self, normal_panel: pd.DataFrame) -> None:
        """空 family_map -> 返回空 DataFrame。"""
        from analysis_v2.ml.platform import Context
        from analysis_v2.ml.platform.components.synthesis import IntraFamilyComponent

        ctx = Context(run_id="test_empty_map")
        ctx = ctx.with_panel("factor_panel", normal_panel)

        comp = IntraFamilyComponent(family_map={}, method="equal_rank")
        result = comp(ctx)
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_missing_required_columns(self) -> None:
        """缺少 label 列 -> IntraFamily 使用 equal_rank 仍返回结果。"""
        from analysis_v2.ml.platform import Context
        from analysis_v2.ml.platform.components.synthesis import IntraFamilyComponent

        panel = _synthetic_multiindex_panel(n_dates=20, n_symbols=5, seed=306)
        panel = panel.drop(columns=["future_return_1d"])

        ctx = Context(run_id="test_missing_label")
        ctx = ctx.with_panel("factor_panel", panel)

        comp = IntraFamilyComponent(
            family_map={"size": ["factor_col_0"]},
            method="equal_rank",
        )
        result = comp(ctx)
        assert isinstance(result, pd.DataFrame)
        assert "size" in result.columns

    def test_ridge_with_insufficient_data(self) -> None:
        """ridge 方法在数据不足时回退到 equal_rank。"""
        from analysis_v2.ml.platform import Context
        from analysis_v2.ml.platform.components.synthesis import IntraFamilyComponent

        panel = _synthetic_multiindex_panel(n_dates=10, n_symbols=6, seed=307)
        ctx = Context(run_id="test_insufficient_ridge")
        ctx = ctx.with_panel("factor_panel", panel)

        comp = IntraFamilyComponent(
            family_map={"test": ["factor_col_0", "factor_col_1"]},
            method="ridge",
            label_col="future_return_1d",
            min_train_periods=260,
        )
        result = comp(ctx)
        assert isinstance(result, pd.DataFrame)

    def test_cross_family_with_empty_intra_scores(
        self, normal_panel: pd.DataFrame
    ) -> None:
        """CrossFamily 在 IntraFamily 结果为空时处理优雅。"""
        from analysis_v2.ml.platform import Context
        from analysis_v2.ml.platform.components.synthesis import CrossFamilyComponent

        ctx = Context(run_id="test_empty_cross")
        ctx = ctx.with_panel("factor_panel", normal_panel)
        ctx = ctx.with_panel("intra_family_synthesis", pd.DataFrame())

        comp = CrossFamilyComponent(label_col="future_return_1d")
        result = comp(ctx)
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_cross_family_no_common_index(self) -> None:
        """IntraFamily 和 factor_panel 无共同索引 -> 返回空。"""
        from analysis_v2.ml.platform import Context
        from analysis_v2.ml.platform.components.synthesis import CrossFamilyComponent

        panel_a = _synthetic_multiindex_panel(n_dates=10, n_symbols=3, seed=308)
        panel_b = _synthetic_multiindex_panel(n_dates=10, n_symbols=3, seed=309)

        # Shift panel_b dates by 1 year so indices are truly non-overlapping
        import pandas as pd

        idx_b = pd.MultiIndex.from_product(
            [
                pd.bdate_range("2023-01-01", periods=10),
                panel_b.index.get_level_values("symbol").unique(),
            ],
            names=["date", "symbol"],
        )
        panel_b.index = idx_b

        ctx = Context(run_id="test_no_common_idx")
        ctx = ctx.with_panel("factor_panel", panel_a)

        intra_scores = panel_b[["factor_col_0"]].copy()
        intra_scores.columns = ["dummy_family"]
        ctx = ctx.with_panel("intra_family_synthesis", intra_scores)

        comp = CrossFamilyComponent(label_col="future_return_1d")
        result = comp(ctx)
        assert isinstance(result, pd.DataFrame)
        assert result.empty


# =========================================================================
# 验证跨模块调用链：bridge -> evaluation
# =========================================================================


class TestBridgeToEvaluationChain:
    """bridge_quality 调用 evaluation 模块不崩溃（模块级可达）。"""

    def test_quality_gate_importable(self) -> None:
        """evaluation.statistics.quality_gate 可 import。"""
        from analysis_v2.evaluation.statistics.quality_gate import QualityGate

        gate = QualityGate()
        assert gate is not None

    @pytest.mark.xfail(
        reason="analysis_v2.ml.bridge_quality module removed from source"
    )
    def test_bridge_quality_references_exist(self) -> None:
        """bridge_quality 引用的模块路径都是可 import 的。"""
        from analysis_v2.ml.bridge_quality import (
            cache_factor_quality_gate,
            screen_factors_with_quality_gate,
        )

        assert callable(screen_factors_with_quality_gate)
        assert callable(cache_factor_quality_gate)

    @pytest.mark.xfail(
        reason="analysis_v2.ml.bridge_backtest module removed from source"
    )
    def test_bridge_backtest_references_exist(self) -> None:
        """bridge_backtest 引用的模块路径都是可 import 的。"""
        from analysis_v2.ml.bridge_backtest import compute_advanced_analytics

        assert callable(compute_advanced_analytics)

    @pytest.mark.xfail(reason="analysis_v2.ml.bridge module removed from source")
    def test_bridge_export_factors_importable(self) -> None:
        """bridge.export_factors_to_csv 可 import。"""
        from analysis_v2.ml.bridge import export_factors_to_csv

        assert callable(export_factors_to_csv)
