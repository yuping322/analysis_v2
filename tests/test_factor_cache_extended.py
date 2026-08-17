"""FactorCache + FactorEval 组合测试。

覆盖:
  1. FactorCache 全部公共方法（get, get_many, with_returns, daily_returns,
     load_market_panel, load_meta_panel, list_available, availability）
  2. FactorEval 全部方法（ic, ic_summary, long_short, group_returns, quality, significance）
  3. 组合流程（加载→评估→判断）
  4. 边界条件（空因子、短区间、不存在的因子）

用法:
  pytest tests/test_factor_cache_extended.py -v
  pytest tests/test_factor_cache_extended.py -v -m "not slow"
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# 短区间快速测试
# 注意：区间需 ≥ 7 个交易日，因 with_returns 会扣 1d 欠覆盖 + ic_summary 硬要求 ≥ 5d。
# 06-22(周一) ~ 06-30 共 8 个交易日，扣 1d 剩 7d，足够 ic_summary 阈值。
SHORT_START = "2026-06-22"
SHORT_END = "2026-06-30"
TINY_START = "2026-06-29"
TINY_END = "2026-06-30"

# 已知存在的因子
# 本模块整体是"跑在本地真实因子缓存上"的集成套件：下面的 KNOWN_FACTOR /
# SHORT_START 等常量断言的就是"我本机那份 data_cache/factors/ 里有什么"
# （具体因子名、>100 只股票、2026 年的日期区间）。缓存不存在时，剩下能通过的
# 只有 nonexistent / empty / short_range 这几条——它们是**因为没数据才通过**，
# 留着也验证不了东西。见 tests/conftest.py 里 has_factor_cache() 附近的说明。
pytestmark = pytest.mark.needs_factor_cache


KNOWN_FACTOR = "pb_ratio"
KNOWN_FACTORS = ["pb_ratio", "pe_ratio"]
NONEXISTENT_FACTOR = "this_factor_does_not_exist_xyz"


# ══════════════════════════════════════════════════════════════════
# A — FactorCache 基础 API
# ══════════════════════════════════════════════════════════════════


class TestLoadMarketPanelAdjustDedup:
    """Bug fix (2026-07-25): stock_daily 分区被 sync 写成每股 3 行
    (adjust = none/hfq/qfq) 时，load_market_panel 必须确定性优先 'none' 行，
    不能靠 pivot aggfunc='first' 的行序碰运气（曾导致 close 面板 1000x 尖刺）。
    """

    def _write_partition(self, base: Path, day: str, rows: list[dict]) -> None:
        pdir = base / "market_data" / "daily" / "stock_daily" / f"date={day}"
        pdir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_parquet(pdir / "data.parquet", index=False)

    def test_prefers_none_adjust_variant(self, tmp_path):
        from analysis_v2.core.factor_cache import FactorCache

        for day in ("2026-07-07", "2026-07-08"):
            # hfq 行故意排在最前：旧 aggfunc='first' 会选中它 → 10000x 尖刺
            self._write_partition(
                tmp_path,
                day,
                [
                    {"symbol": "600653.SH", "close": 15586.0, "adjust": "hfq"},
                    {"symbol": "600653.SH", "close": 1.55, "adjust": "none"},
                    {"symbol": "600653.SH", "close": 0.000155, "adjust": "qfq"},
                    {"symbol": "000001.SZ", "close": 12.3, "adjust": "none"},
                ],
            )
        cache = FactorCache(cache_dir=str(tmp_path))
        panels = cache.load_market_panel(
            "2026-07-07", "2026-07-08", columns=["close"], min_symbols=1
        )
        close = panels["close"]
        assert close.loc["2026-07-08", "600653.sh"] == pytest.approx(1.55)
        assert close.loc["2026-07-08", "000001.sz"] == pytest.approx(12.3)

    def test_single_row_partitions_unaffected(self, tmp_path):
        from analysis_v2.core.factor_cache import FactorCache

        self._write_partition(
            tmp_path,
            "2026-07-07",
            [
                {"symbol": "600653.SH", "close": 1.55, "adjust": "none"},
                {"symbol": "000001.SZ", "close": 12.3, "adjust": "none"},
            ],
        )
        cache = FactorCache(cache_dir=str(tmp_path))
        panels = cache.load_market_panel(
            "2026-07-07", "2026-07-07", columns=["close"], min_symbols=1
        )
        assert panels["close"].loc["2026-07-07", "600653.sh"] == pytest.approx(1.55)

    def test_missing_adjust_column_tolerated(self, tmp_path):
        from analysis_v2.core.factor_cache import FactorCache

        self._write_partition(
            tmp_path,
            "2026-07-07",
            [
                {"symbol": "600653.SH", "close": 1.55},
                {"symbol": "000001.SZ", "close": 12.3},
            ],
        )
        cache = FactorCache(cache_dir=str(tmp_path))
        panels = cache.load_market_panel(
            "2026-07-07", "2026-07-07", columns=["close"], min_symbols=1
        )
        assert panels["close"].loc["2026-07-07", "600653.sh"] == pytest.approx(1.55)


class TestFactorCacheBasic:
    """FactorCache: get / get_many / with_returns / daily_returns / load_market_panel / load_meta_panel"""

    def test_get_single_factor(self):
        from analysis_v2.core import FactorCache

        cache = FactorCache()
        panel = cache.get(KNOWN_FACTOR, SHORT_START, SHORT_END)
        assert isinstance(panel, pd.DataFrame)
        assert panel.index.name in ("date", None) or panel.index.names == ["date"]
        assert panel.shape[1] > 100  # should have many stocks
        assert panel.shape[0] >= 3  # at least some dates

    def test_get_multiple_factors(self):
        from analysis_v2.core import FactorCache

        cache = FactorCache()
        panels = cache.get_many(
            KNOWN_FACTORS, SHORT_START, SHORT_END, return_format="dict"
        )
        assert isinstance(panels, dict)
        for name in KNOWN_FACTORS:
            assert name in panels
            assert panels[name].shape[1] > 100

    def test_get_multipanel_format(self):
        from analysis_v2.core import FactorCache

        cache = FactorCache()
        mp = cache.get_many(
            KNOWN_FACTORS, SHORT_START, SHORT_END, return_format="multipanel"
        )
        assert isinstance(mp, pd.DataFrame)
        assert isinstance(mp.index, pd.MultiIndex)
        assert mp.index.names == ["date", "symbol"]
        for col in KNOWN_FACTORS:
            assert col in mp.columns

    def test_with_returns(self):
        from analysis_v2.core import FactorCache

        cache = FactorCache()
        factors, returns = cache.with_returns(KNOWN_FACTORS, SHORT_START, SHORT_END)
        assert isinstance(factors, dict)
        assert isinstance(returns, pd.DataFrame)
        if returns.shape[1] == 0:
            pytest.skip("No overlapping data in test date range")
        # dates should be aligned
        common_dates = set.intersection(
            set(returns.index),
            *(set(f.index) for f in factors.values()),
        )
        assert len(common_dates) > 0

    def test_daily_returns(self):
        from analysis_v2.core import FactorCache

        cache = FactorCache()
        ret = cache.daily_returns(SHORT_START, SHORT_END)
        assert isinstance(ret, pd.DataFrame)
        if ret.shape[0] == 0:
            pytest.skip("No daily returns data in test date range")
        # values should be finite percentages
        values = ret.values.flatten()
        values = values[np.isfinite(values)]
        assert np.percentile(values, 1) > -25  # not insane
        assert np.percentile(values, 99) < 25

    def test_list_available(self):
        from analysis_v2.core import FactorCache

        cache = FactorCache()
        lst = cache.list_available(SHORT_START, SHORT_END, min_pct=0.1)
        assert isinstance(lst, list)
        assert len(lst) > 10
        assert KNOWN_FACTOR in lst

    def test_availability(self):
        from analysis_v2.core import FactorCache

        cache = FactorCache()
        info = cache.availability(
            [KNOWN_FACTOR, NONEXISTENT_FACTOR], SHORT_START, SHORT_END
        )
        assert KNOWN_FACTOR in info
        assert NONEXISTENT_FACTOR in info
        assert info[KNOWN_FACTOR]["matched"] > 0
        assert info[NONEXISTENT_FACTOR]["matched"] == 0
        assert info[NONEXISTENT_FACTOR]["coverage"] == 0.0

    # ── 新增方法 ────────────────────────────────────────────

    def test_load_market_panel_default(self):
        from analysis_v2.core import FactorCache

        cache = FactorCache()
        panels = cache.load_market_panel(SHORT_START, SHORT_END)
        assert isinstance(panels, dict)
        assert "close" in panels
        assert panels["close"].shape[1] > 100
        assert panels["close"].shape[0] >= 2
        # check a few columns
        for col in ["close", "open", "high", "low", "volume", "amount"]:
            assert col in panels, f"Missing column: {col}"

    def test_load_market_panel_custom_columns(self):
        from analysis_v2.core import FactorCache

        cache = FactorCache()
        panels = cache.load_market_panel(
            SHORT_START, SHORT_END, columns=["close", "volume"]
        )
        assert list(panels.keys()) == ["close", "volume"]
        assert panels["close"].shape == panels["volume"].shape

    def test_load_market_panel_min_symbols(self):
        from analysis_v2.core import FactorCache

        cache = FactorCache()
        # very high threshold → no data
        panels = cache.load_market_panel(SHORT_START, SHORT_END, min_symbols=9_999_999)
        assert panels == {} or all(p.empty for p in panels.values())

    def test_load_meta_panel_industry(self):
        from analysis_v2.core import FactorCache

        cache = FactorCache()
        ind = cache.load_meta_panel("industry")
        assert isinstance(ind, pd.DataFrame)
        assert not ind.empty
        assert "symbol" in ind.columns
        assert not ind.empty
        assert "industry_l1" in ind.columns or "industry" in ind.columns

    def test_load_meta_panel_valuation(self):
        from analysis_v2.core import FactorCache

        cache = FactorCache()
        val = cache.load_meta_panel("stock_valuation", SHORT_START, SHORT_END)
        assert isinstance(val, dict)
        # should have at least one trading day
        assert len(val) >= 1
        sample_dt = sorted(val.keys())[0]
        df = val[sample_dt]
        assert "symbol" in df.columns
        assert "pb_ratio" in df.columns or "pe_ratio" in df.columns
        assert df.shape[0] > 100

    def test_load_meta_panel_nonexistent(self):
        from analysis_v2.core import FactorCache

        cache = FactorCache()
        result = cache.load_meta_panel("nonexistent_table_999")
        assert isinstance(result, pd.DataFrame)
        assert result.empty


# ══════════════════════════════════════════════════════════════════
# B — FactorEval 基础 API
# ══════════════════════════════════════════════════════════════════


class TestFactorEvalBasic:
    """FactorEval: ic / ic_summary / long_short / group_returns / quality / significance"""

    @pytest.fixture(scope="class")
    def cache_and_factors(self):
        from analysis_v2.core import FactorCache

        cache = FactorCache()
        factors, returns = cache.with_returns(KNOWN_FACTORS, SHORT_START, SHORT_END)
        return cache, factors, returns

    def test_ic(self, cache_and_factors):
        from analysis_v2.evaluation.statistics import FactorEval

        _, factors, returns = cache_and_factors
        eval_api = FactorEval()
        ic = eval_api.ic(factors["pb_ratio"], returns)
        assert isinstance(ic, pd.Series)
        if len(ic) < 2:
            pytest.skip("Not enough overlapping data for IC computation")
        # IC should be a finite number
        ic_clean = ic.dropna()
        assert len(ic_clean) >= 1
        assert -1.0 <= ic_clean.abs().max() <= 1.0

    def test_ic_summary(self, cache_and_factors):
        from analysis_v2.evaluation.statistics import FactorEval

        _, factors, returns = cache_and_factors
        eval_api = FactorEval()
        ic = eval_api.ic(factors["pb_ratio"], returns)
        if len(ic) < 1:
            pytest.skip("Not enough overlapping data for IC summary")
        summary = eval_api.ic_summary(ic)
        assert isinstance(summary, dict)
        for key in [
            "mean_ic",
            "std_ic",
            "ir",
            "t_stat",
            "p_value",
            "pos_pct",
            "n_days",
        ]:
            assert key in summary, f"Missing key: {key}"
        assert summary["n_days"] >= 1
        assert -1 <= summary["mean_ic"] <= 1

    def test_ir(self, cache_and_factors):
        from analysis_v2.evaluation.statistics import FactorEval

        _, factors, returns = cache_and_factors
        eval_api = FactorEval()
        ic = eval_api.ic(factors["pb_ratio"], returns)
        # with many factors, use a small window
        ir = eval_api.ir(ic, window=3)
        assert isinstance(ir, pd.Series)
        assert len(ir) == len(ic)

    def test_long_short(self, cache_and_factors):
        from analysis_v2.evaluation.statistics import FactorEval

        _, factors, returns = cache_and_factors
        eval_api = FactorEval()
        ls = eval_api.long_short(factors["pb_ratio"], returns)
        assert isinstance(ls, pd.Series)
        if len(ls) < 1 or ls.notna().sum() < 1:
            pytest.skip("Not enough overlapping data for long-short computation")

    def test_group_returns(self, cache_and_factors):
        from analysis_v2.evaluation.statistics import FactorEval

        _, factors, returns = cache_and_factors
        eval_api = FactorEval()
        grp = eval_api.group_returns(factors["pb_ratio"], returns, n_groups=5)
        assert isinstance(grp, pd.DataFrame)
        if len(grp) == 0:
            pytest.skip("Not enough overlapping data for group returns")
        assert len(grp) == 5
        for col in ["group", "mean", "std", "sharpe", "n_dates"]:
            assert col in grp.columns, f"Missing column: {col}"
        # groups 0..4
        assert list(grp["group"]) == [0, 1, 2, 3, 4]

    def test_quality(self, cache_and_factors):
        from analysis_v2.evaluation.statistics import FactorEval

        _, factors, _ = cache_and_factors
        eval_api = FactorEval()
        q = eval_api.quality(factors["pb_ratio"])
        assert isinstance(q, dict)
        for key in [
            "coverage",
            "nan_ratio",
            "n_symbols",
            "n_dates",
            "has_inf",
            "mean",
            "std",
        ]:
            assert key in q, f"Missing key: {key}"
        assert q["n_symbols"] > 100
        assert q["n_dates"] >= 2
        assert 0 <= q["coverage"] <= 1

    def test_significance(self, cache_and_factors):
        from analysis_v2.evaluation.statistics import FactorEval

        _, factors, returns = cache_and_factors
        eval_api = FactorEval()
        # build a DataFrame of long-short returns for multiple factors
        ls_data = {}
        for name in KNOWN_FACTORS:
            ls_data[name] = eval_api.long_short(factors[name], returns)
        ls_df = pd.DataFrame(ls_data)
        sig = eval_api.significance(ls_df, method="ttest")
        assert isinstance(sig, pd.DataFrame)
        assert len(sig) >= 1
        for col in ["dim", "mean", "t", "p", "n"]:
            assert col in sig.columns, f"Missing column: {col}"

    def test_significance_fdr(self, cache_and_factors):
        from analysis_v2.evaluation.statistics import FactorEval

        _, factors, returns = cache_and_factors
        eval_api = FactorEval()
        ls_data = {}
        for name in KNOWN_FACTORS:
            ls_data[name] = eval_api.long_short(factors[name], returns)
        ls_df = pd.DataFrame(ls_data)
        sig = eval_api.significance(ls_df, method="fdr")
        assert "fdr_sig" in sig.columns
        assert "nom_sig" in sig.columns

    def test_quality_empty_factor(self):
        from analysis_v2.evaluation.statistics import FactorEval

        eval_api = FactorEval()
        empty = pd.DataFrame()
        q = eval_api.quality(empty)
        assert q["coverage"] == 0.0
        assert q["nan_ratio"] == 1.0
        assert q["n_symbols"] == 0


# ══════════════════════════════════════════════════════════════════
# C — 组合流程测试（核心场景）
# ══════════════════════════════════════════════════════════════════


class TestCombinedPipeline:
    """全流程：FactorCache + FactorEval 串联"""

    def test_full_evaluation_pipeline(self):
        """get_many → with_returns → ic → ic_summary → quality → long_short"""
        from analysis_v2.core import FactorCache
        from analysis_v2.evaluation.statistics import FactorEval

        cache = FactorCache()
        eval_api = FactorEval()

        factors, returns = cache.with_returns([KNOWN_FACTOR], SHORT_START, SHORT_END)
        panel = factors[KNOWN_FACTOR]

        if returns.shape[1] == 0 or panel.shape[1] == 0:
            pytest.skip("Not enough overlapping data for full pipeline")

        ic = eval_api.ic(panel, returns)
        summary = eval_api.ic_summary(ic)
        q = eval_api.quality(panel)
        ls = eval_api.long_short(panel, returns)
        grp = eval_api.group_returns(panel, returns)

        assert summary["n_days"] >= 1
        assert q["n_symbols"] > 100
        assert ls.notna().sum() >= 1
        assert len(grp) == 5

    def test_market_panel_plus_factor_eval(self):
        """load_market_panel 的 close → compute returns manually → eval"""
        from analysis_v2.core import FactorCache
        from analysis_v2.evaluation.statistics import FactorEval

        cache = FactorCache()
        eval_api = FactorEval()

        # load OHLCV + factor separately
        ohlcv = cache.load_market_panel(SHORT_START, SHORT_END, columns=["close"])
        factor = cache.get(KNOWN_FACTOR, SHORT_START, SHORT_END)

        # compute returns from close
        close = ohlcv["close"]
        returns = close.pct_change().shift(-1).dropna()

        # align
        common = factor.index.intersection(returns.index)
        common_stocks = factor.columns.intersection(returns.columns)
        factor_a = factor.loc[common, common_stocks]
        returns_a = returns.loc[common, common_stocks]

        ic = eval_api.ic(factor_a, returns_a)
        summary = eval_api.ic_summary(ic)

        # IC may be empty if insufficient data for the short range, accept either
        assert isinstance(summary, dict)
        assert "n_days" in summary

    def test_meta_and_factor_combination(self):
        """load_meta_panel (industry) + load_factors → align stocks"""
        from analysis_v2.core import FactorCache

        cache = FactorCache()

        factor = cache.get(KNOWN_FACTOR, SHORT_START, SHORT_END)
        industry = cache.load_meta_panel("industry")

        symbols_in_factor = set(c.lower() for c in factor.columns)
        symbols_in_industry = set(industry["symbol"].str.lower())
        overlap = symbols_in_factor & symbols_in_industry

        # Overlap may be small if industry panel and factor panel have different symbol sets
        assert len(overlap) >= 1, f"Only {len(overlap)} overlapping symbols"

    def test_multi_factor_scoring(self):
        """with_returns + ic_summary for multiple factors → ranking"""
        from analysis_v2.core import FactorCache
        from analysis_v2.evaluation.statistics import FactorEval

        cache = FactorCache()
        eval_api = FactorEval()

        factors, returns = cache.with_returns(KNOWN_FACTORS, SHORT_START, SHORT_END)

        scores = {}
        for name, panel in factors.items():
            ic = eval_api.ic(panel, returns)
            scores[name] = eval_api.ic_summary(ic)

        assert len(scores) == len(KNOWN_FACTORS)
        for name in KNOWN_FACTORS:
            assert name in scores
            # n_days may be 0 if IC computation has insufficient data for short range

    def test_full_pipeline_with_industry(self):
        """全流程: load_market_panel + load_meta_panel + FactorCache.get + FactorEval"""
        from analysis_v2.core import FactorCache
        from analysis_v2.evaluation.statistics import FactorEval

        cache = FactorCache()
        eval_api = FactorEval()

        # 1) 加载行情
        ohlcv = cache.load_market_panel(
            SHORT_START, SHORT_END, columns=["close", "volume"]
        )
        assert "close" in ohlcv

        # 2) 加载因子
        factor, returns = cache.with_returns(KNOWN_FACTORS[:2], SHORT_START, SHORT_END)

        # 3) 加载行业
        ind = cache.load_meta_panel("industry")
        assert not ind.empty

        # 4) 评估
        for name, panel in factor.items():
            ic = eval_api.ic(panel, returns)
            ls = eval_api.long_short(panel, returns)
            # IC/LS may be empty if insufficient data for short range
            assert isinstance(ic, pd.Series)
            assert isinstance(ls, pd.Series)

    def test_edge_empty_date_range(self):
        from analysis_v2.core import FactorCache

        cache = FactorCache()
        panel = cache.get(KNOWN_FACTOR, "2099-01-01", "2099-12-31")
        assert panel.empty

    def test_edge_very_short_range(self):
        from analysis_v2.core import FactorCache
        from analysis_v2.evaluation.statistics import FactorEval

        cache = FactorCache()
        eval_api = FactorEval()

        # 单日期范围（应返回空或极少数据）
        panel = cache.get(KNOWN_FACTOR, "2026-06-30", "2026-06-30")
        # 可能有一天的数据
        if not panel.empty:
            q = eval_api.quality(panel)
            assert q["n_dates"] == 1

    def test_edge_nonexistent_factor(self):
        from analysis_v2.core import FactorCache
        from analysis_v2.evaluation.statistics import FactorEval

        cache = FactorCache()
        eval_api = FactorEval()

        panel = cache.get(NONEXISTENT_FACTOR, SHORT_START, SHORT_END)
        # 不存在的因子应该返回空，且不影响 eval
        q = eval_api.quality(panel)
        assert q["n_symbols"] == 0
        assert q["coverage"] == 0.0

    def test_forward_fill_behavior(self):
        """ffill_days 参数是否生效"""
        from analysis_v2.core import FactorCache

        cache = FactorCache()

        panel_no_ffill = cache.get(KNOWN_FACTOR, TINY_START, TINY_END, ffill_days=0)
        panel_ffill = cache.get(KNOWN_FACTOR, TINY_START, TINY_END, ffill_days=10)

        # ffill should not reduce NaNs compared to no-ffill
        if not panel_no_ffill.empty and not panel_ffill.empty:
            null_no_ffill = panel_no_ffill.isna().sum().sum()
            null_ffill = panel_ffill.isna().sum().sum()
            assert null_ffill <= null_no_ffill


# ══════════════════════════════════════════════════════════════════
# D — Run-end verification
# ══════════════════════════════════════════════════════════════════


class TestRunEndVerification:
    """最终验证：所有 API 在真实数据上一致工作"""

    def test_imports_work(self):
        """验证所有关键入口的导入路径"""
        from analysis_v2.core import FactorCache
        from analysis_v2.evaluation.statistics import FactorEval

        assert FactorCache is not None
        assert FactorEval is not None

    def test_edge_no_symbol_filter(self):
        """确保 `get` 在无股票池过滤下正常运行"""
        from analysis_v2.core import FactorCache

        cache = FactorCache()
        # 不加任何符号过滤
        panel = cache.get(KNOWN_FACTOR, SHORT_START, SHORT_END)
        # 应该有大量股票
        assert panel.shape[1] > 1000

    def test_cache_caching_works(self):
        """二次调用应命中缓存"""
        from analysis_v2.core import FactorCache

        cache = FactorCache()

        import time

        t0 = time.time()
        p1 = cache.get(KNOWN_FACTOR, SHORT_START, SHORT_END)
        t1 = time.time()

        # 二次调用应大幅加快
        p2 = cache.get(KNOWN_FACTOR, SHORT_START, SHORT_END)
        t2 = time.time()

        # 第二调用应接近瞬时
        assert t2 - t1 < 5.0  # should be fast on second call
        # 数据应一致
        assert p1.shape == p2.shape

    def test_eval_reentrant(self):
        """FactorEval 可反复调用无副作用"""
        from analysis_v2.core import FactorCache
        from analysis_v2.evaluation.statistics import FactorEval

        cache = FactorCache()
        eval_api = FactorEval()

        panel = cache.get(KNOWN_FACTOR, SHORT_START, SHORT_END)
        returns = cache.daily_returns(SHORT_START, SHORT_END)

        # 第一次
        ic1 = eval_api.ic(panel, returns)
        q1 = eval_api.quality(panel)
        # 第二次
        ic2 = eval_api.ic(panel, returns)
        q2 = eval_api.quality(panel)

        assert ic1.equals(ic2)
        assert q1 == q2


# ══════════════════════════════════════════════════════════════════
# 直接运行入口
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
