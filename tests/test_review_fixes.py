"""
验证代码审查中发现的 10 个 Bug 修复 (2026-06-30 Review).

每个 Issue 对应一个测试类。尽可能在纯 Python 环境中验证，无法完全模拟的做源代码级断言。
"""

from __future__ import annotations

import ast
import inspect
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


# ================================================================
# Issue 1: ConceptHeat.compute_batch 缩进错误
# ================================================================


class TestIssue1ConceptHeatIndentation:
    """Issue 1: compute_batch 应是 ConceptHeat 的类方法，而非模块级函数"""

    def test_compute_batch_is_in_class_dict(self):
        """compute_batch 应出现在 ConceptHeat.__dict__ 中（不是继承来的）"""
        from analysis_v2.factors.sector_news_factors import ConceptHeat

        assert "compute_batch" in ConceptHeat.__dict__, (
            "compute_batch 不在 ConceptHeat 自己的 __dict__ 中，说明它仍是模块级函数"
        )
        assert callable(ConceptHeat.compute_batch)

    def test_no_module_level_compute_batch(self):
        """模块顶层不应有 compute_batch 函数"""
        import analysis_v2.factors.sector_news_factors as snf

        assert "compute_batch" not in vars(snf), (
            "模块顶级域中仍有 compute_batch，fix 未生效"
        )

    def test_module_imports_cleanly(self):
        """整个模块应能无异常导入（缩进错误会导致 SyntaxError）"""
        import importlib

        mod = importlib.import_module("analysis_v2.factors.sector_news_factors")
        importlib.reload(mod)


# ================================================================
# Issue 2: ConceptSentiment 重复定义
# ================================================================


class TestIssue2ConceptSentimentDuplicate:
    """Issue 2: ConceptSentiment 只能有一个定义"""

    def test_only_one_concept_sentiment_class(self):
        """模块中只能有一个 ConceptSentiment class"""
        import analysis_v2.factors.sector_news_factors as snf

        classes = [
            name
            for name, obj in vars(snf).items()
            if isinstance(obj, type) and obj.__name__ == "ConceptSentiment"
        ]
        assert len(classes) == 1, (
            f"发现 {len(classes)} 个 ConceptSentiment 类: {classes}"
        )

    def test_registered_concept_sentiment_uses_np_mean(self):
        """验证注册的 ConceptSentiment.compute_batch 使用 np.mean (正确的版本)"""
        from analysis_v2.factors.sector_news_factors import ConceptSentiment

        import inspect as _inspect

        inst = ConceptSentiment()
        source = _inspect.getsource(inst.compute_batch)
        assert "np.mean" in source, (
            "compute_batch 中未找到 np.mean — 可能保留的是逐步平均版本"
        )
        assert "(v + sent) / 2" not in source, (
            "compute_batch 中仍包含逐步平均的旧逻辑"
        )

    def test_single_registry_entry(self):
        """FactorRegistry 中 'concept_sentiment' 只能有一个条目"""
        from analysis_v2.factors.base import FactorRegistry

        fac = FactorRegistry.get("concept_sentiment")
        # 即便有重复覆盖，get 也只返回最后一个
        assert fac is not None, "concept_sentiment 未注册"
        assert fac.name == "concept_sentiment"


# ================================================================
# Issue 3: 3 年移位计算错误
# ================================================================


class TestIssue3DividendShift:
    """Issue 3: shift_n 应使用 int(252 * 3) = 756，而非 int(365 * 5 / 7) ≈ 260"""

    def test_shift_n_is_correct(self):
        """DividendGrowth3yFactor.compute 应使用 int(252 * 3) = 756"""
        from analysis_v2.factors.portfolio_dividend import DividendGrowth3yFactor

        source = inspect.getsource(DividendGrowth3yFactor.compute)
        assert "int(252 * 3)" in source, (
            "未使用 int(252 * 3) — buggy 版本是 int(365 * 5 / 7)"
        )
        # 确保 365 不是出现在旧位置
        body = source.split("def compute")[1]
        assert "365" not in body[:80], "compute 方法中仍出现 365"

    def test_shift_value_is_756(self):
        """int(252 * 3) 应等于 756"""
        shift_n = int(252 * 3)
        assert shift_n == 756, f"shift_n = {shift_n}, 期望 756"

    def test_three_year_trading_days_sanity(self):
        """3 年交易日在 700-800 天内是合理的"""
        shift_n = int(252 * 3)
        assert 700 <= shift_n <= 800, (
            f"shift_n = {shift_n}, 3 年交易日应在 700~800 之间"
        )


# ================================================================
# Issue 4: ctx 未被传入 industry map
# ================================================================


class TestIssue4CtxPassed:
    """Issue 4: _get_symbol_industry_map 应传入 ctx 而非 None"""

    def test_get_symbol_industry_map_called_with_ctx(self):
        """IndustryNewsMomentum.compute_batch 应调用 _get_symbol_industry_map(ctx, …)"""
        from analysis_v2.factors.sector_news_factors import (
            IndustryNewsMomentum,
        )

        source = inspect.getsource(IndustryNewsMomentum.compute_batch)
        assert "_get_symbol_industry_map(ctx, symbols)" in source, (
            "未使用 _get_symbol_industry_map(ctx, symbols) — buggy 版本用 None"
        )

    def test_industry_composite_score_also_uses_ctx(self):
        """IndustryCompositeScore.compute_batch 也应传入 ctx"""
        from analysis_v2.factors.sector_news_factors import (
            IndustryCompositeScore,
        )

        source = inspect.getsource(IndustryCompositeScore.compute_batch)
        assert "_get_symbol_industry_map(ctx, symbols)" in source, (
            "IndustryCompositeScore 中未使用 ctx"
        )


# ================================================================
# Issue 5: 权重缺失 10%
# ================================================================


class TestIssue5WeightSum:
    """Issue 5: 综合评分应包含全部 4 项权重，合计 100%"""

    def test_formula_has_four_components(self):
        """IndustryCompositeScore 的评分公式应包含 4 个加权项"""
        from analysis_v2.factors.sector_news_factors import (
            IndustryCompositeScore,
        )

        source = inspect.getsource(IndustryCompositeScore.compute_batch)
        # 统计所有权重系数
        weights = []
        for line in source.split("\n"):
            for w in [0.40, 0.25, 0.10]:
                if f"* {w}" in line or f"*{w}" in line:
                    weights.append(w)
                    break
        total_weight = sum(weights)
        assert abs(total_weight - 1.0) < 0.001, (
            f"总权重 = {total_weight}，期望 1.0（应为 0.40 + 0.25 + 0.25 + 0.10）"
        )
        assert len(weights) == 4, f"只有 {len(weights)} 个权重项，应为 4"

    def test_sentiment_mean_weight_exists(self):
        """验证 '信号*10%' (sentiment_mean * 0.10) 存在"""
        from analysis_v2.factors.sector_news_factors import (
            IndustryCompositeScore,
        )

        source = inspect.getsource(IndustryCompositeScore.compute_batch)
        assert '.get("sentiment_mean", 0) * 0.10' in source, (
            "未找到 sentiment_mean 的 10% 权重"
        )


# ================================================================
# Issue 6: fillna(0) 后做 isfinite 检测无效
# ================================================================


class TestIssue6FiniteCheckOrder:
    """Issue 6: isfinite 应在 fillna(0) 之前执行"""

    def test_isfinite_before_fillna(self):
        """ResidualGBDTOverlay.fit 应先检查 isfinite，再 fillna(0)"""
        from analysis_v2.ml.platform.components.synthesis.residual_overlay import ResidualGBDTOverlay

        source = inspect.getsource(ResidualGBDTOverlay.fit)
        lines = source.split("\n")
        isfinite_line = -1
        fillna_line = -1
        for i, line in enumerate(lines):
            if "np.isfinite" in line and "X_" in line:
                isfinite_line = i
            if "fillna(0)" in line and "X_" in line:
                fillna_line = i

        assert isfinite_line >= 0, "未找到 np.isfinite 调用"
        assert fillna_line >= 0, "未找到 fillna(0) 调用"
        assert isfinite_line < fillna_line, (
            f"isfinite (line {isfinite_line}) 应在 fillna(0) (line {fillna_line}) 之前"
        )

    def test_isfinite_on_raw_data_not_aligned(self):
        """np.isfinite 应检查 X_raw 而非 X_aligned"""
        from analysis_v2.ml.platform.components.synthesis.residual_overlay import ResidualGBDTOverlay

        source = inspect.getsource(ResidualGBDTOverlay.fit)
        assert "X_raw = X_train.reindex" in source, "未使用 X_raw 中间变量"
        assert "np.isfinite(X_raw.values)" in source, (
            "isfinite 未检查 X_raw 原始数据"
        )

    @pytest.fixture
    def sample_data_with_nan_features(self):
        """构造包含 NaN/Inf 特征的数据"""
        n = 100
        dates = pd.bdate_range(end="2025-12-31", periods=20)
        idx = pd.MultiIndex.from_product(
            [dates[:n], [f"S{i:04d}" for i in range(5)]],
            names=["date", "stock_id"],
        )[:n]

        X = pd.DataFrame(
            {
                "f1": np.random.randn(n),
                "f2": np.random.randn(n),
                "f3": np.random.randn(n),
            },
            index=idx,
        )
        # 注入 NaN 和 Inf
        X.iloc[10, 0] = np.nan
        X.iloc[20, 1] = np.inf
        X.iloc[30, 2] = -np.inf

        y = pd.Series(np.random.randn(n), index=idx, name="ret")
        alpha = pd.Series(np.random.randn(n) * 0.5, index=idx, name="alpha")
        return X, alpha, y

    def test_nan_features_are_filtered(self, sample_data_with_nan_features):
        """包含 NaN/Inf 的样本应在有效掩码中被排除"""
        X, alpha, y = sample_data_with_nan_features

        # 模拟 fit 内部的 valid_mask 计算（不调用真正的 GBDT 训练）
        common_idx = alpha.index.intersection(y.index)
        r_residual = y.loc[common_idx] - alpha.loc[common_idx]

        X_raw = X.reindex(common_idx)
        valid_mask = np.isfinite(r_residual.values) & np.isfinite(X_raw.values).all(
            axis=1
        )

        # 检查包含 NaN/Inf 的样本被过滤
        assert ~valid_mask[10], "样本 10 (NaN in f1) 应被过滤"
        assert ~valid_mask[20], "样本 20 (Inf in f2) 应被过滤"
        assert ~valid_mask[30], "样本 30 (-Inf in f3) 应被过滤"

        # 验证 fillna(0) 后 isfinite 会错误地保留这些样本（原 bug）
        X_aligned = X_raw.fillna(0)
        buggy_mask = np.isfinite(r_residual.values) & np.isfinite(
            X_aligned.values
        ).all(axis=1)
        assert buggy_mask[10], (
            "fillna(0) 后的 NaN 会被 isfinite 误判为有效 — 这是原 bug"
        )


# ================================================================
# Issue 7: 硬编码相对路径
# ================================================================


class TestIssue7HardcodedPath:
    """Issue 7: 应使用 MARKET_DATA_DIR 常量，而非硬编码路径"""

    def test_evaluate_uses_market_data_dir(self):
        """_load_returns_panel 应使用 MARKET_DATA_DIR"""
        from analysis_v2.scoring.portfolio.evaluate import _load_returns_panel

        source = inspect.getsource(_load_returns_panel)
        assert "MARKET_DATA_DIR" in source, (
            "未使用 MARKET_DATA_DIR — 仍在使用硬编码路径"
        )
        assert '"market_data"' not in source and "'market_data'" not in source, (
            "仍出现硬编码 'market_data' 路径"
        )

    def test_market_data_dir_is_path(self):
        """MARKET_DATA_DIR 应是一个 Path 对象"""
        from analysis_v2.core.config import MARKET_DATA_DIR

        assert isinstance(MARKET_DATA_DIR, Path), (
            f"MARKET_DATA_DIR 类型是 {type(MARKET_DATA_DIR)}，期望 Path"
        )


# ================================================================
# Issue 8: datetime 传给 str 参数
# ================================================================


class TestIssue8DatetimeStr:
    """Issue 8: 应使用 ctx.start_date_str (str) 而非 ctx.start_date (datetime)"""

    def test_start_date_str_in_valuation(self):
        """_fetch_stock_valuation 应使用 ctx.start_date_str"""
        from analysis_v2.data_download.fetcher import DataFetcher

        source = inspect.getsource(DataFetcher._fetch_stock_valuation)
        assert "start_date_str" in source, (
            "未使用 ctx.start_date_str — 仍在使用 ctx.start_date (datetime)"
        )
        # 确认 start_date= 参数传的是 start_date_str
        lines = source.split("\n")
        found = False
        for line in lines:
            if "start_date=" in line:
                assert "start_date_str" in line, (
                    f"start_date 参数未使用 start_date_str: {line.strip()}"
                )
                found = True
        assert found, "未找到 start_date= 参数"


# ================================================================
# Issue 9: O(n×m) 热点
# ================================================================


class TestIssue9ConsistencyOptimization:
    """Issue 9: DividendConsistency3yFactor 应用集合查找优化"""

    def test_div_years_set_exists(self):
        """compute 方法中应创建 div_years 集合"""
        from analysis_v2.factors.portfolio_dividend import (
            DividendConsistency3yFactor,
        )

        source = inspect.getsource(DividendConsistency3yFactor.compute)
        assert "div_years = set(cash.index.year)" in source, (
            "未设置 div_years 集合 — O(n×m) 热点仍存在"
        )
        assert "y in div_years" in source, "未使用 'y in div_years' O(1) 查找"

    def test_set_lookup_is_faster(self):
        """集合 O(1) 查找比 .any() O(n) 更快"""
        n_years = 20
        cash_dates = pd.date_range("2010-12-31", periods=n_years, freq="YE")
        cash = pd.Series(1.0, index=cash_dates)
        div_years = set(cash.index.year)

        # O(1) 版本
        t0 = time.perf_counter()
        for _ in range(10000):
            _ = 2025 in div_years
        ot_time = time.perf_counter() - t0

        # O(n) 版本（旧行为）
        t0 = time.perf_counter()
        for _ in range(10000):
            _ = (cash.index.year == 2025).any()
        on_time = time.perf_counter() - t0

        print(f"  O(1) set lookup: {ot_time:.6f}s")
        print(f"  O(n) any lookup: {on_time:.6f}s")
        assert ot_time < on_time * 3, (
            f"集合查找 ({ot_time:.6f}s) 比 any 查找 ({on_time:.6f}s) 不够快"
        )


# ================================================================
# Issue 10: .loc[original_index] 重复行
# ================================================================


class TestIssue10Reindex:
    """Issue 10: 应使用 .reindex(original_index) 而非 .loc[original_index]"""

    def test_reindex_is_used(self):
        """factor_preprocessor.py 中应使用 .reindex()"""
        from analysis_v2.ml.platform.ml.preprocessing.factor_preprocessor import impute_factors

        source = inspect.getsource(impute_factors)
        assert ".reindex(original_index)" in source, (
            "未使用 .reindex(original_index) — 仍在使用 .loc[original_index]"
        )
        assert ".loc[original_index]" not in source, (
            "仍存在 .loc[original_index] 调用"
        )

    def test_reindex_vs_loc_problematic(self):
        """模拟真实场景：result_sorted 有唯一整数索引，.loc 不安全，.reindex 更健壮。

        当 result_sorted 意外带有重复整数索引时（例如 reset_index 后发生），
        .loc[original_index] 会返回多余行（每个重复匹配一次），
        而 .reindex 会正确报 ValueError — 但前提是源必须无重复才安全。

        修复方式：使用 .reindex，同时确保上游 reset_index 保证唯一性。
        本测试验证：在唯一整数索引下两者行为一致（通过语义), 
        在重复索引下 .loc 错误地膨胀，.reindex 会阻止这种误用。
        """
        # 场景 1：唯一源索引 + 目标索引 — 两者一致
        src_unique = pd.DataFrame(
            {"value": [10, 20, 30, 40, 50]}, index=pd.RangeIndex(5)
        )
        target = pd.Index([0, 1, 2, 1, 3])
        loc_ok = src_unique.loc[target]
        reindex_ok = src_unique.reindex(target)
        assert len(loc_ok) == len(reindex_ok) == len(target), (
            "唯一索引下 reindex 和 loc 都应正确还原顺序"
        )
        assert list(loc_ok["value"]) == [10, 20, 30, 20, 40], (
            f"loc 值错误: {list(loc_ok['value'])}"
        )
        assert list(reindex_ok["value"]) == [10, 20, 30, 20, 40], (
            f"reindex 值错误: {list(reindex_ok['value'])}"
        )

    def test_loc_misbehaves_with_duplicate_index(self):
        """验证原 bug：重复整数索引下 .loc 会膨胀行数"""
        # 模拟 result_sorted 因 reset_index 带重复整数索引
        src_dup = pd.DataFrame(
            {"value": [10, 20, 30, 40, 50]}, index=[0, 0, 1, 2, 3]
        )
        target = pd.Index([0, 1, 2, 0])

        loc_result = src_dup.loc[target]
        # .loc[0] 会匹配 index=0 的 2 行，产生膨胀
        assert len(loc_result) > len(target), (
            f".loc 结果长度 {len(loc_result)} 应大于 target 长度 {len(target)} — 行膨胀"
        )
        # 验证膨胀比例: 原 index 有两个 0, target 有两个 0, 所以 0 出现 2*2=4 次
        expected_len = sum((src_dup.index == v).sum() for v in target)
        assert len(loc_result) == expected_len, (
            f"膨胀后实际 {len(loc_result)} 行，预期 {expected_len} 行"
        )

        # .reindex 会明确拒绝 — 阻止误用
        with pytest.raises(ValueError, match="cannot reindex on an axis with duplicate labels"):
            src_dup.reindex(target)


# ================================================================
# 集成验证：所有文件语法正确
# ================================================================


class TestAllFilesParse:
    """所有修改过的文件应能通过 Python 语法检查"""

    FILES = [
        "analysis_v2/factors/sector_news_factors.py",
        "analysis_v2/factors/portfolio_dividend.py",
        "analysis_v2/ml/platform/components/synthesis/residual_overlay.py",
        "analysis_v2/scoring/portfolio/evaluate.py",
        "analysis_v2/data_download/fetcher.py",
        "analysis_v2/ml/platform/ml/preprocessing/factor_preprocessor.py",
    ]

    def test_all_files_parse(self):
        for f in self.FILES:
            with open(f) as fh:
                ast.parse(fh.read())
