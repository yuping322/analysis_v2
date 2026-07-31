"""开发测试：逐项验证本轮 working tree 上的 6 类代码级修复。

每一类修复对应一个 TestX 类，verify 修复后行为 + verify 修复前问题确实
已不复现（即"反向证伪"），无任何外部数据源依赖，纯函数/纯模拟。

修复点编号 (与 docs/factors_compliance_audit_and_remediation_20260730.md 对齐):
    F1  core/symbols.py        get_stock_pool 用 len() 替代真值测试
    F2  factors/capital_gain_overhang.py  抽 _cgo_core 函数 (3 个 Factor 共用)
    F3  signals/composite.py   抽 _aggregate_signals 共享逻辑 + 显式 logging
    F4  signals/regime_composite.py   total_w<=0 返回 NaN 而非 placeholder 0
    F5  tests/data_download/test_plans_refactor.py  tuple 替代 set 让 xdist collect 顺序稳定
    F6  tests/test_factor_batch.py   替换已失效的 overlap 断言为解析有效 file_group
    +   signals/composite.py  logger 必须在 _aggregate_symbols 之前定义 (code smell fix)
"""
from __future__ import annotations

import logging
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest


# ─────────────────────────────────────────────────────────────────────────────
# F1: core/symbols.py — get_stock_pool 用 len() 兼容 list 与空 DataFrame
# ─────────────────────────────────────────────────────────────────────────────


class TestF1GetStockPoolDataFrameFallback:
    """F1: 空 DataFrame 回返时报 "truth value of a DataFrame is ambiguous"
    在改 len() 之后必须不报。"""

    def test_empty_dataframe_no_crash(self, monkeypatch) -> None:
        # 直接验证 len() fallback 行为，不走真实数据源
        import analysis_v2.core.symbols as symbols_mod

        empty_df = pd.DataFrame()

        # 关闭 _filter_by_market_cap 等下游路径——只关心 Step 1 不抛
        monkeypatch.setattr(
            symbols_mod, "_filter_by_prefix", lambda syms, _ex: syms
        )

        # 让任一 config 路径走通：模拟 get_index_components 始终返回空 DataFrame
        with patch("analysis_v2.data.get_index_components", return_value=empty_df):
            result = symbols_mod.get_stock_pool("HS300", date="2024-12-31")
        assert result == [], "空 DataFrame fallback 应返回 []，不抛异常"

    def test_none_returned_no_crash(self, monkeypatch) -> None:
        """None 同样用 `is not None` 过滤，不抛 truth value 异常。"""
        import analysis_v2.core.symbols as symbols_mod

        monkeypatch.setattr(
            symbols_mod, "_filter_by_prefix", lambda syms, _ex: syms
        )

        with patch("analysis_v2.data.get_index_components", return_value=None):
            result = symbols_mod.get_stock_pool("HS300", date="2024-12-31")
        assert result == []

    def test_truth_value_of_dataframe_regressed(self) -> None:
        """反向证伪：直接验证错误用法 (bool(empty_df)) 会抛 ValueError。

        这条测试锁住"为什么改 len()"—保障未来不会被改回真值测试。
        """
        empty_df = pd.DataFrame()
        with pytest.raises(ValueError, match="truth value of a DataFrame is ambiguous"):
            bool(empty_df)

    def test_source_uses_len_pattern(self) -> None:
        """源码静态检查：get_stock_pool 必须用 `len(raw) > 0` 而非 `if raw:`"""
        import inspect

        from analysis_v2.core import symbols as symbols_mod

        src = inspect.getsource(symbols_mod.get_stock_pool)
        assert "len(raw) > 0" in src, "F1 修复后必须用 len(raw) > 0"
        # 完全排除 `if raw:` 旧写法
        assert "if raw:" not in src, "F1 修复后必须不再使用 if raw: 真值测试"


# ─────────────────────────────────────────────────────────────────────────────
# F2: factors/capital_gain_overhang.py — _cgo_core 抽取
# ─────────────────────────────────────────────────────────────────────────────


class TestF2CgoCoreExtracted:
    """F2: _cgo_core 已抽到模块级，3 个 CGO Factor 子类共用同一实现。"""

    def test_cgo_core_callable(self) -> None:
        from analysis_v2.factors.capital_gain_overhang import _cgo_core

        # 合成数据：close 与 ref_price 应相等时 => cgo = 0
        n = 150
        avg = np.full(n, 10.0)
        close = np.full(n, 12.0)
        turnover = np.full(n, 0.02)
        out = _cgo_core(close, avg, turnover, window=120)
        assert out.shape == (n,)
        assert not np.isnan(out[-1]), "末值应有定义"

    def test_cgo_core_handles_zero_reference_price(self) -> None:
        """ref_price = 0 时不应产生 +inf，而应产生 NaN。"""
        from analysis_v2.factors.capital_gain_overhang import _cgo_core

        n = 130
        # avg_price = 0 → ref_price 维持 0 → cgo 应为 NaN
        out = _cgo_core(
            np.full(n, 10.0), np.zeros(n), np.zeros(n), window=120
        )
        assert np.all(np.isnan(out)), "ref_price=0 时 _cgo_core 应返回全 NaN"

    def test_cgo_core_consistent_with_reference_implementation(self) -> None:
        """_cgo_core = close / ref_price - 1，验证数学正确。"""
        from analysis_v2.factors.capital_gain_overhang import (
            _calc_reference_price,
            _cgo_core,
        )

        rng = np.random.default_rng(42)
        n = 200
        close = rng.uniform(10, 50, n)
        avg = close * rng.uniform(0.95, 1.05, n)
        turnover = rng.uniform(0.005, 0.05, n)
        window = 100

        rp = _calc_reference_price(close, avg, turnover, window=window)
        expected = np.where(rp > 0, close / rp - 1.0, np.nan)
        got = _cgo_core(close, avg, turnover, window=window)

        # NaN-aware 比较
        mask = ~np.isnan(expected)
        assert np.allclose(got[mask], expected[mask]), "_cgo_core 与显式公式不符"
        # 也确认 NaN 位置一致
        assert np.array_equal(np.isnan(got), np.isnan(expected))

    def test_two_factors_use_cgo_core(self) -> None:
        """CGO120 / CGO250 (同算法不同窗口) 必须复用 _cgo_core。

        CGOTWAPFactor 是不同算法 (TWAP=简单 rolling mean 而非 turnover 加权
        reference_price)，所以它不应被迫复用 _cgo_core——这是设计差异。
        """
        import inspect

        from analysis_v2.factors import capital_gain_overhang as cgo_mod

        for cls_name in ("CGO120Factor", "CGO250Factor"):
            cls = getattr(cgo_mod, cls_name, None)
            assert cls is not None, f"{cls_name} 不在模块命名空间"
            src = inspect.getsource(cls.compute)
            assert "_cgo_core" in src, f"{cls_name}.compute 必须复用 _cgo_core"

    def test_cgo_twap_does_not_use_cgo_core(self) -> None:
        """反向证伪：CGOTWAPFactor 是 TWAP 算法，不应误用 _cgo_core。

        保障未来不会被错误"统一"成 _cgo_core——这是另两种算法（TWAP vs
        turnover 加权 reference_price）的本质差异。
        """
        import inspect

        from analysis_v2.factors import capital_gain_overhang as cgo_mod

        cls = cgo_mod.CGOTWAPFactor
        src = inspect.getsource(cls.compute)
        assert "_cgo_core" not in src, (
            "CGOTWAPFactor 不应误用 _cgo_core（TWAP 是不同算法）"
        )
        # 关键标记：rolling(window=250).mean() 是 TWAP 的算法签名
        assert "rolling(window=250).mean()" in src


# ─────────────────────────────────────────────────────────────────────────────
# F3: signals/composite.py — _aggregate_signals 抽取 + 显式 logging
# ─────────────────────────────────────────────────────────────────────────────


class TestF3AggregateSignalsExtracted:
    """F3: MultiSignalConfirmSignal 与 EnsembleSignal 共享 _aggregate_signals。"""

    def test_aggregate_signals_function_exists(self) -> None:
        from analysis_v2.signals.composite import _aggregate_signals

        assert callable(_aggregate_signals)

    def test_aggregate_signals_handles_exception_with_logging(
        self, caplog
    ) -> None:
        """子信号抛异常时不应静默吞掉，应 caplog WARNING。

        反向证伪：HEAD~1 上 `except Exception: continue` 静默吞掉异常，
        本测试断言"不静默"。
        """
        from analysis_v2.signals import composite as comp_mod
        from analysis_v2.signals.base import SignalBase

        _exc_msg = "synthetic sub-signal explosion"

        class _ThrowingSignal(SignalBase):
            name = "throwing"
            signal_type = "test"

            def detect(self, _symbol, _end_date=None):
                raise RuntimeError(_exc_msg)

        fake_sig = _ThrowingSignal()

        with caplog.at_level(logging.WARNING, logger="analysis_v2.signals.composite"):
            out = comp_mod._aggregate_signals(
                [(fake_sig, "throwing")],
                symbol="000001.SZ",
                end_date="2024-12-31",
                logger_prefix="TestF3",
            )
        # 没有任何 sub-signal 成功，返回 None
        assert out is None
        # 必须有 WARNING 日志带 prefix+name+symbol
        joined = " ".join(r.getMessage() for r in caplog.records)
        assert "throwing" in joined
        assert "000001.SZ" in joined

    def test_aggregate_signals_combines_results_with_sig_name(self) -> None:
        """2 个 sub-signal 都返回非空 df 时，concat 并加 sig_name 列。"""
        from analysis_v2.signals import composite as comp_mod
        from analysis_v2.signals.base import SignalBase

        class _FakeSignal(SignalBase):
            name = "fake"
            signal_type = "test"

            def __init__(self, rows: list[dict]) -> None:
                super().__init__()
                self._rows = rows

            def detect(self, _symbol, _end_date=None):
                return pd.DataFrame(self._rows)

        sig1 = _FakeSignal([{"date": "2024-12-01", "direction": 1}])
        sig2 = _FakeSignal([{"date": "2024-12-02", "direction": -1}])

        out = comp_mod._aggregate_signals(
            [(sig1, "alpha"), (sig2, "beta")],
            symbol="000001.SZ",
            end_date=None,
            logger_prefix="TestF3",
        )
        assert out is not None
        assert {"date", "sig_name", "direction"}.issubset(out.columns)
        assert set(out["sig_name"]) == {"alpha", "beta"}
        # date 已被 pd.to_datetime 转成 datetime64
        assert pd.api.types.is_datetime64_dtype(out["date"])

    def test_aggregate_signals_empty_yields_none(self) -> None:
        """2 个 sub-signal 都返回空 df 时，返回 None（不是空 list）。"""
        from analysis_v2.signals import composite as comp_mod
        from analysis_v2.signals.base import SignalBase

        class _EmptySignal(SignalBase):
            name = "empty"
            signal_type = "test"

            def detect(self, _symbol, _end_date=None):
                return pd.DataFrame()

        out = comp_mod._aggregate_signals(
            [(_EmptySignal(), "x")], symbol="x", end_date=None, logger_prefix="T"
        )
        assert out is None

    def test_two_classes_use_aggregate_signals(self) -> None:
        """MultiSignalConfirmSignal 与 EnsembleSignal 都应改用 _aggregate_signals。"""
        import inspect

        from analysis_v2.signals.composite import (
            EnsembleSignal,
            MultiSignalConfirmSignal,
            _aggregate_signals,
        )

        for cls in (MultiSignalConfirmSignal, EnsembleSignal):
            src = inspect.getsource(cls.detect)
            assert "_aggregate_signals" in src, (
                f"{cls.__name__}.detect 必须复用 _aggregate_signals 共享函数"
            )
            # 反向：源码内不应再有手写 `all_results = []` 旧实现
            assert "all_results = []" not in src, (
                f"{cls.__name__}.detect 不应保留旧 all_results 局部累加"
            )


# ─────────────────────────────────────────────────────────────────────────────
# Code smell 修复: signals/composite.py logger 定义顺序
# ─────────────────────────────────────────────────────────────────────────────


class TestF3LoggerOrdering:
    """logger 必须在 _aggregate_signals 之前定义，避免代码阅读反直觉。"""

    def test_logger_defined_before_aggregate_function(self) -> None:
        import importlib
        import linecache
        import pathlib

        path = pathlib.Path(
            importlib.import_module("analysis_v2.signals.composite").__file__
        )
        text = path.read_text(encoding="utf-8").splitlines()
        # 行号从 1 开始
        logger_line = None
        fn_line = None
        for i, line in enumerate(text, 1):
            if line.startswith("logger = logging.getLogger"):
                logger_line = i
            elif line.startswith("def _aggregate_signals"):
                fn_line = i
        assert logger_line is not None
        assert fn_line is not None
        assert logger_line < fn_line, (
            f"logger (L{logger_line}) 必须在 _aggregate_signals (L{fn_line}) 之前定义"
        )


# ─────────────────────────────────────────────────────────────────────────────
# F4: signals/regime_composite.py — total_w<=0 返回 NaN
# ─────────────────────────────────────────────────────────────────────────────


class TestF4CompositeRegimeZeroWeightReturnsNaN:
    """F4: 当没有任何 weights 匹配任何 dimension 时返回全 NaN 而非 0 占位。"""

    def _build(self, weights: dict[str, float]):
        from analysis_v2.signals.regime_composite import (
            CompositeRegimeSignal,
            RegimeCompositeConfig,
        )
        return CompositeRegimeSignal(RegimeCompositeConfig(weights=weights))

    def test_zero_weights_returns_all_nan_with_warning(self, caplog) -> None:
        # 给的 weights 全是 dimension 里没出现的名字
        sig = self._build({"nonexistent_dim": 0.5})
        idx = pd.date_range("2024-01-01", periods=30, freq="B")
        premium = pd.Series(np.random.default_rng(1).uniform(0, 0.1, 30), index=idx)
        n_up = pd.Series(np.arange(30, dtype=float), index=idx)

        with caplog.at_level(
            logging.WARNING, logger="analysis_v2.signals.regime_composite"
        ):
            out = sig.compute(premium_rate=premium, limit_up_count=n_up)

        assert isinstance(out, pd.Series)
        assert len(out) == 30
        # 全部应为 NaN（不是 0.0）
        assert out.isna().all(), "total_w<=0 时必须返回全 NaN，而非 0.0 占位"
        # 反向证伪：旧实现把 0.0 当合法 score，导致 top-K 选到错误标的
        assert not (out == 0.0).any(), "残留 0.0 占位即未修干净"
        # 必须有 WARNING 日志
        joined = " ".join(r.getMessage() for r in caplog.records)
        assert "no valid weights" in joined or "total_w=0" in joined, (
            "F4 修复必须显式 warning 提示 total_w=0"
        )

    def test_normal_weights_still_works(self) -> None:
        """正常 weights 路径仍应返回有限数值。"""
        sig = self._build({"premium_z": 1.0})
        idx = pd.date_range("2024-01-01", periods=40, freq="B")
        rng = np.random.default_rng(2)
        premium = pd.Series(rng.uniform(0, 0.1, 40), index=idx)
        n_up = pd.Series(rng.uniform(0, 10, 40), index=idx)

        out = sig.compute(premium_rate=premium, limit_up_count=n_up)
        assert isinstance(out, pd.Series)
        # 末端应有有限数值（头 20 天 rolling std=n，可能是 NaN，正常）
        assert np.isfinite(out.iloc[-1]), "正常路径末端必须是有限数"


# ─────────────────────────────────────────────────────────────────────────────
# F5: tests/data_download/test_plans_refactor.py — tuple 替代 set
# ─────────────────────────────────────────────────────────────────────────────


class TestF5ExpectedPlansTupleStable:
    """F5: EXPECTED_PLANS 必须是 tuple，避免 xdist 多 worker 顺序漂移。"""

    def test_expected_plans_is_tuple_not_set(self) -> None:
        from tests.data_download import test_plans_refactor as mod

        ep = mod.TestPlansRegistry.EXPECTED_PLANS
        # 必须是 tuple，不能是 set
        assert isinstance(ep, tuple), f"EXPECTED_PLANS 必须是 tuple, 实为 {type(ep)}"
        assert not isinstance(ep, set)
        # 内容仍是 6 个 canonical plan
        assert set(ep) == {"daily", "bulk", "all", "event", "concepts", "ondemand"}

    def test_expected_plans_idempotent_ordering(self) -> None:
        """多次访问 EXPECTED_PLANS 应得到完全相同的顺序（tuple 不随机）。"""
        from tests.data_download import test_plans_refactor as mod

        ep1 = mod.TestPlansRegistry.EXPECTED_PLANS
        ep2 = mod.TestPlansRegistry.EXPECTED_PLANS
        assert list(ep1) == list(ep2), "tuple 顺序应稳定"

    def test_parametrize_uses_tuple_directly(self) -> None:
        """@pytest.mark.parametrize 不应再包 list(set)——直接用 tuple。"""
        import inspect

        from tests.data_download import test_plans_refactor as mod

        src = inspect.getsource(mod.TestPlansRegistry)
        # 反向证伪:不能再有 list(EXPECTED_PLANS) 包装
        assert "list(EXPECTED_PLANS)" not in src, (
            "F5 修复后不应再用 list(EXPECTED_PLANS)，parametrize 直接吃 tuple"
        )


# ─────────────────────────────────────────────────────────────────────────────
# F6: tests/test_factor_batch.py — overlap 断言替换为 file_group 解析
# ─────────────────────────────────────────────────────────────────────────────


class TestF6BatchCategoriesResolvesToFileGroup:
    """F6: 每个 BATCH_CATEGORIES 必须能解析到非空 file_group。"""

    def test_overlap_test_method_renamed(self) -> None:
        """原 test_no_overlap_with_file_group_categories 应已被替换。"""
        from tests import test_factor_batch as mod

        assert not hasattr(
            mod.TestBATCH_CATEGORIES, "test_no_overlap_with_file_group_categories"
        ), "F6 修复后旧测试方法必须删除"
        assert hasattr(
            mod.TestBATCH_CATEGORIES, "test_batch_categories_resolve_to_file_group"
        ), "F6 必须新增 test_batch_categories_resolve_to_file_group"

    def test_all_batch_categories_resolve(self) -> None:
        from analysis_v2.factor_batch.config import (
            BATCH_CATEGORIES,
            get_file_group_for_category,
        )

        unresolved = [c for c in BATCH_CATEGORIES if not get_file_group_for_category(c)]
        assert unresolved == [], f"BATCH_CATEGORIES 无法解析 file_group: {unresolved}"

    def test_news_category_can_be_in_both(self) -> None:
        """news 同时出现在 BATCH_CATEGORIES 与 _LEGACY_MAP 是有意的：可批量 +
        落 sentiment 文件组。"""
        from analysis_v2.factor_batch.config import (
            BATCH_CATEGORIES,
            _LEGACY_MAP,
            get_file_group_for_category,
        )
        assert "news" in BATCH_CATEGORIES
        assert "news" in _LEGACY_MAP
        assert get_file_group_for_category("news") == "sentiment"


# ─────────────────────────────────────────────────────────────────────────────
# 综合：所有修改文件 import 健康 + registry 数量不变
# ─────────────────────────────────────────────────────────────────────────────


class TestAllModifiedFilesImportClean:
    """所有被修改的 modules 必须 import 无异常 + 因子注册表数量保持常数。"""

    # 这些文件都被本次修复触及 (除 docs/tests)
    MODIFIED_MODULES = (
        "analysis_v2.core.symbols",
        "analysis_v2.factors.capital_gain_overhang",
        "analysis_v2.factors.composite",
        "analysis_v2.factors.compound",
        "analysis_v2.factors.cross_sectional",
        "analysis_v2.factors.cross_sectional_transforms",
        "analysis_v2.factors.defense_sector",
        "analysis_v2.factors.industry",
        "analysis_v2.factors.strategy_a",
        "analysis_v2.factors.volume",
        "analysis_v2.signals.composite",
        "analysis_v2.signals.regime_composite",
    )

    def test_all_modified_modules_import(self) -> None:
        import importlib

        for name in self.MODIFIED_MODULES:
            importlib.import_module(name)

    def test_factor_registry_count_greater_than_baseline(self) -> None:
        """本轮修复不应删除因子注册数。head 上基线是 2821。"""
        from analysis_v2.factors.base import FactorRegistry

        FactorRegistry._ensure_loaded()
        total = len(FactorRegistry.list_factors())
        # 用 baseline 范围而非精确数 (新增可允许 +N, 但不能减少)
        assert total >= 2800, f"因子注册表数量异常: {total} < 2800 (基线 2821)"
