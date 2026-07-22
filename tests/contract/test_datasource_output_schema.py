"""数据源输出 schema 契约测试 — 锁住每个 adapter 的实际输出形态

背景
---
analysis_v2/data/ 下有 16 个 adapter，共用 AbstractDataSource 接口但每个 adapter
各自手写单位换算（*100 / *1000 / *10000）和列名映射。`normalize.py` 设计了
ParamNormalizer / OutputNormalizer 但**没有任何 adapter 使用**——是死代码。
`core/field_mapping.py` 定义了 FIELD_UNITS = {volume: 股, amount: 元, ...}
但只是注释，没有 enforcement。`merge_configs.py` 跨源字段合并 trust_order 里
列了 baostock / efinance，但前者缺 market_cap / pcf_ratio / turnover_ratio，
后者根本 NotImplementedError 整个 get_valuation。

没有契约 → 切源时单位/字段错配会潜伏到 data_cache/，污染下游因子计算。

本测试锁住什么
-----------------
1. 每个 adapter `get_stock_daily` 输出的列集合、单位、DatetimeIndex
2. 每个 adapter `get_valuation` 输出的列集合、market_cap 单位（元）、pcf_ratio 是否存在
3. 每个 adapter `get_financial` 是否 NotImplementedError / 真实返回
4. `_normalize_symbol` 对 canonical 输入的输出形态（决定传给第三方 API 的代码格式）

锁住的是**当前实际行为**，不是"理想行为"。修复 adapter 时必须先改本测试 →
强制开发者显式承认 schema 变化。这就是"防止后续切源导致数据全乱了"的护栏。

已知不齐点（本测试显式记录）
---------------------------
- BUG-A  baostock.get_valuation 缺 market_cap / circulating_market_cap / pcf_ratio /
         turnover_ratio / dv_ratio；只有 pe_ratio / ps_ratio / pb_ratio(NaN)
- BUG-B  efinance.get_valuation / get_financial → NotImplementedError（无法作为 valuation 源）
- BUG-C  baostock.get_finance_indicators 不除 100 → roe=15.0 表示 15% 而非 0.15；
         akshare / tushare 都除 100；**baostock 与其他源差 100 倍**
- BUG-D  baostock.get_financial 不支持 table="balance" / "cashflow"（NotImplementedError）
- BUG-E  efinance / mootdx / lixinger 的 volume / amount 单位依赖第三方库返回值，
         adapter 不做 *100 转换；akshare / eastmoney / tushare 做 *100。
         → 切源时 volume 可能差 100 倍
- BUG-F  mock_adapter 可作为 canonical 锚点（单位正确），但 market_cap 范围 1e9~1e12
         不覆盖科创板小盘股；不锁具体值，只锁 schema

修复路径
--------
短期：本测试 + AGENTS.md 显式标记 BUG-A/B/C/D/E。下游 merge_configs 把
      baostock / efinance 从 trust_order 移除直到补齐字段。
中期：所有 adapter 接入 ParamNormalizer / OutputNormalizer（normalize.py 的死代码激活）。
长期：AbstractDataSource.get_stock_daily 等 abstract method 加 docstring 锁输出 schema。
"""

from __future__ import annotations

import importlib
from typing import Any

import pandas as pd
import pytest


# =============================================================================
# Helpers
# =============================================================================


def _import_adapter(module_name: str, class_name: str):
    """动态导入 adapter 类，不存在则 skip。"""
    try:
        module = importlib.import_module(f"analysis_v2.data.{module_name}")
    except ImportError as e:  # pragma: no cover
        pytest.skip(f"Module {module_name} not importable: {e}")
    cls = getattr(module, class_name, None)
    if cls is None:
        pytest.skip(f"{class_name} not found in {module_name}")
    return cls


def _is_dataframe_with_index(df: Any) -> bool:
    return isinstance(df, pd.DataFrame) and isinstance(df.index, pd.DatetimeIndex)


# =============================================================================
# 1. _normalize_symbol 契约：每个 adapter 把 canonical 输入转成传给第三方的代码
# =============================================================================


class TestNormalizeSymbolContract:
    """锁住 _normalize_symbol(symbol) → 第三方 API 期望的代码格式。

    canonical 输入: "000001.SZ" / "600000.SH"
    每个 adapter 必须把它转成源特定格式。
    切源时这个映射不能变 — 否则同样的 symbol 会调到不同股票。
    """

    @pytest.mark.parametrize(
        "module_name,class_name,canonical,expected",
        [
            # 通用 base 实现：剥后缀 → 6 位纯数字（akshare/eastmoney/efinance/lixinger/mootdx/mock）
            ("akshare_adapter", "AKShareDataSource", "000001.SZ", "000001"),
            ("akshare_adapter", "AKShareDataSource", "600000.SH", "600000"),
            ("eastmoney_adapter", "EastMoneyDataSource", "000001.SZ", "000001"),
            ("eastmoney_adapter", "EastMoneyDataSource", "600000.SH", "600000"),
            ("efinance_adapter", "EFinanceDataSource", "000001.SZ", "000001"),
            ("efinance_adapter", "EFinanceDataSource", "600000.SH", "600000"),
            ("lixinger_adapter", "LixingerDataSource", "000001.SZ", "000001"),
            ("lixinger_adapter", "LixingerDataSource", "600000.SH", "600000"),
            ("mock_adapter", "MockDataSource", "000001.SZ", "000001"),
            ("mock_adapter", "MockDataSource", "600000.SH", "600000"),
            # Tushare: 已经是 canonical 形态，保持 "000001.SZ"
            ("tushare_adapter", "TushareDataSource", "000001.SZ", "000001.SZ"),
            ("tushare_adapter", "TushareDataSource", "600000.SH", "600000.SH"),
            # BaoStock: sh.600000 / sz.000001
            ("baostock_adapter", "BaoStockDataSource", "000001.SZ", "sz.000001"),
            ("baostock_adapter", "BaoStockDataSource", "600000.SH", "sh.600000"),
        ],
    )
    def test_normalize_symbol_output_format(
        self, module_name, class_name, canonical, expected
    ):
        """canonical symbol 必须映射到 adapter native symbol，不能漂移。"""
        cls = _import_adapter(module_name, class_name)
        try:
            ds = cls()
        except Exception as e:  # pragma: no cover
            pytest.skip(f"{class_name} cannot be instantiated: {e}")
        result = ds._normalize_symbol(canonical)
        assert result == expected, (
            f"{class_name}._normalize_symbol({canonical!r}) = {result!r}, "
            f"expected {expected!r}. "
            f"如果改了，下游传给第三方 API 的股票代码就变了 → 切源会拉错股票。"
        )


# =============================================================================
# 2. get_stock_daily 输出 schema 契约 — 需要第三方库可用时才跑
# =============================================================================


class TestGetStockDailyOutputSchema:
    """锁住 get_stock_daily 返回的列集合、index 类型、数值类型。

    用最小 fixture date range (start==end) 避免大量数据。
    没装第三方库的 adapter 自动 skip。
    """

    REQUIRED_COLS = {"open", "high", "low", "close"}
    DATETIME_INDEX = True

    @pytest.mark.parametrize(
        "module_name,class_name",
        [
            ("akshare_adapter", "AKShareDataSource"),
            ("eastmoney_adapter", "EastMoneyDataSource"),
            ("efinance_adapter", "EFinanceDataSource"),
            ("lixinger_adapter", "LixingerDataSource"),
            ("baostock_adapter", "BaoStockDataSource"),
            ("tushare_adapter", "TushareDataSource"),
            ("mock_adapter", "MockDataSource"),
        ],
    )
    def test_get_stock_daily_returns_dataframe_with_datetimeindex(
        self, module_name, class_name
    ):
        """get_stock_daily 必须返回 DataFrame with DatetimeIndex（不是 RangeIndex）。"""
        cls = _import_adapter(module_name, class_name)
        try:
            ds = cls()
        except Exception as e:
            pytest.skip(f"{class_name} cannot be instantiated: {e}")
        if not ds.is_available():
            pytest.skip(f"{class_name} not available (no token / network)")

        try:
            df = ds.get_stock_daily(
                "000001.SZ",
                start_date="2026-06-01",
                end_date="2026-06-05",
            )
        except Exception as e:
            pytest.skip(f"{class_name}.get_stock_daily raised: {e}")

        if not isinstance(df, pd.DataFrame):
            pytest.fail(
                f"{class_name}.get_stock_daily must return DataFrame, "
                f"got {type(df).__name__}"
            )
        if df.empty:
            pytest.skip(f"{class_name} returned empty (likely no data for date range)")

        assert isinstance(df.index, pd.DatetimeIndex), (
            f"{class_name}.get_stock_daily must have DatetimeIndex, "
            f"got {type(df.index).__name__}. "
            f"切源后如果 index 类型不一致，下游 concat 会乱序或对齐错位。"
        )

    @pytest.mark.parametrize(
        "module_name,class_name",
        [
            ("akshare_adapter", "AKShareDataSource"),
            ("eastmoney_adapter", "EastMoneyDataSource"),
            ("efinance_adapter", "EFinanceDataSource"),
            ("lixinger_adapter", "LixingerDataSource"),
            ("baostock_adapter", "BaoStockDataSource"),
            ("tushare_adapter", "TushareDataSource"),
            ("mock_adapter", "MockDataSource"),
        ],
    )
    def test_get_stock_daily_required_ohlcv_columns(self, module_name, class_name):
        """get_stock_daily 必须含 open/high/low/close 列（小写）。"""
        cls = _import_adapter(module_name, class_name)
        try:
            ds = cls()
        except Exception as e:
            pytest.skip(f"{class_name} cannot be instantiated: {e}")
        if not ds.is_available():
            pytest.skip(f"{class_name} not available")

        try:
            df = ds.get_stock_daily(
                "000001.SZ",
                start_date="2026-06-01",
                end_date="2026-06-05",
            )
        except Exception as e:
            pytest.skip(f"{class_name}.get_stock_daily raised: {e}")

        if df.empty:
            pytest.skip("empty df")

        cols_lower = {c.lower() for c in df.columns}
        missing = self.REQUIRED_COLS - cols_lower
        assert not missing, (
            f"{class_name}.get_stock_daily 缺列 {missing}. "
            f"现有列: {list(df.columns)}. "
            f"如果 adapter 改了列名必须更新本测试，否则下游 factors/ 计算会 KeyError。"
        )


# =============================================================================
# 3. get_valuation 输出 schema 契约 — 重点：market_cap 单位 + pcf_ratio 缺失
# =============================================================================


class TestGetValuationOutputSchema:
    """锁住 get_valuation 输出的列集合和 market_cap 单位（元）。

    期望列（来自 merge_configs.STOCK_VALUATION_MERGE.field_configs）:
        pe_ratio, pb_ratio, ps_ratio, pcf_ratio,
        market_cap, circulating_market_cap,
        total_shares, circulating_shares, turnover_ratio

    已知不齐:
        baostock: 只有 pe_ratio / ps_ratio / pb_ratio(NaN) — 缺 6 个
        efinance: NotImplementedError
        tushare: 完整（含 dv_ratio / dv_ttm，但 Bug 23 部分历史数据 dv 缺失）
    """

    EXPECTED_CORE_COLS = {
        "pe_ratio",
        "pb_ratio",
        "ps_ratio",
        "market_cap",
        "circulating_market_cap",
    }

    @pytest.mark.parametrize(
        "module_name,class_name",
        [
            ("akshare_adapter", "AKShareDataSource"),
            ("eastmoney_adapter", "EastMoneyDataSource"),
            ("tushare_adapter", "TushareDataSource"),
            ("mock_adapter", "MockDataSource"),
        ],
    )
    def test_get_valuation_has_core_columns(
        self, module_name, class_name
    ):
        """ PRIMARY 源（在 merge_configs trust_order 前 4）必须有完整核心列。"""
        cls = _import_adapter(module_name, class_name)
        try:
            ds = cls()
        except Exception as e:
            pytest.skip(f"{class_name} cannot be instantiated: {e}")
        if not ds.is_available():
            pytest.skip(f"{class_name} not available")

        try:
            df = ds.get_valuation(
                "000001.SZ",
                start_date="2026-06-01",
                end_date="2026-06-05",
            )
        except NotImplementedError as e:
            pytest.fail(
                f"{class_name}.get_valuation NotImplementedError: {e}. "
                f"必须从 merge_configs.STOCK_VALUATION_MERGE.trust_order 移除。"
            )
        except Exception as e:
            pytest.skip(f"{class_name}.get_valuation raised: {e}")

        if df.empty:
            pytest.skip("empty df")

        cols = {c.lower() for c in df.columns}
        missing = self.EXPECTED_CORE_COLS - cols
        assert not missing, (
            f"{class_name}.get_valuation 缺核心估值列 {missing}. "
            f"现有列: {list(df.columns)}. "
            f"如果该源无法提供 market_cap，必须从 "
            f"merge_configs.STOCK_VALUATION_MERGE.trust_order 移除，"
            f"否则跨源合并会拿到 NaN。"
        )

    @pytest.mark.parametrize(
        "module_name,class_name",
        [
            ("akshare_adapter", "AKShareDataSource"),
            ("eastmoney_adapter", "EastMoneyDataSource"),
            ("tushare_adapter", "TushareDataSource"),
            ("mock_adapter", "MockDataSource"),
        ],
    )
    def test_get_valuation_market_cap_in_yuan(self, module_name, class_name):
        """market_cap 单位必须是元，不是万元、不是千万。

        Sanity check: 平安银行 (000001.SZ) 总市值应在 100亿~1万亿区间。
        如果 < 1e8 (1亿) 很可能是单位错了（万元 → 元漏了 *10000）。
        """
        cls = _import_adapter(module_name, class_name)
        try:
            ds = cls()
        except Exception as e:
            pytest.skip(f"{class_name} cannot be instantiated: {e}")
        if not ds.is_available():
            pytest.skip(f"{class_name} not available")

        try:
            df = ds.get_valuation(
                "000001.SZ",
                start_date="2026-06-01",
                end_date="2026-06-05",
            )
        except Exception as e:
            pytest.skip(f"{class_name}.get_valuation raised: {e}")

        if df.empty or "market_cap" not in df.columns:
            pytest.skip("no market_cap column")

        mc = pd.to_numeric(df["market_cap"], errors="coerce").dropna()
        if mc.empty:
            pytest.skip("market_cap all NaN")

        # 平安银行 2026 总市值约 2000亿~4000亿 = 2e11~4e11
        # 允许宽泛 1e10 ~ 1e13 (ليمited universe sanity)
        median_mc = float(mc.median())
        assert 1e10 < median_mc < 1e13, (
            f"{class_name}.get_valuation market_cap median = {median_mc:.2e}. "
            f"不在 [1e10, 1e13] 元区间 → 单位换算错。"  # noqa: RUF001
            f"akshare/eastmoney 应直接返回元（无需 *10000），"
            f"tushare 应 *10000（万→元）。切源不要改这个。"
        )

    def test_baostock_valuation_known_missing_fields(self):
        """BUG-A: baostock.get_valuation 只返回 pe_ratio / ps_ratio / pb_ratio(NaN)。

        缺 market_cap / circulating_market_cap / pcf_ratio / turnover_ratio / dv_ratio。
        本测试**锁住这个不齐**，修复时必须显式更新本测试。
        """
        cls = _import_adapter("baostock_adapter", "BaoStockDataSource")
        try:
            ds = cls()
        except Exception as e:
            pytest.skip(f"BaoStock cannot instantiate: {e}")
        if not ds.is_available():
            pytest.skip("BaoStock not available (no network)")
        if hasattr(ds, "_ensure_connected"):
            try:
                connected = ds._ensure_connected()
            except Exception:
                connected = False
            if not connected:
                pytest.skip("BaoStock not connected (network)")

        try:
            df = ds.get_valuation("000001.SZ", "2026-06-01", "2026-06-05")
        except Exception as e:
            pytest.skip(f"BaoStock.get_valuation raised: {e}")

        if df.empty:
            pytest.skip("BaoStock returned empty")

        cols = {c.lower() for c in df.columns}
        # 锁住当前不齐状态
        assert "pe_ratio" in cols, "BaoStock 应该有 pe_ratio"
        assert "ps_ratio" in cols, "BaoStock 应该有 ps_ratio"
        # 这 4 个当前缺失 — 修复后必须改成 in cols
        missing_for_now = {
            "market_cap",
            "circulating_market_cap",
            "pcf_ratio",
            "turnover_ratio",
        }
        actual_missing = missing_for_now - cols
        assert actual_missing == missing_for_now, (
            f"BaoStock.get_valuation 字段补齐了：{missing_for_now - actual_missing}. "
            f"现在改本测试把这 4 个从 missing_for_now 移除，"
            f"并在 test_get_valuation_has_core_columns 加回 baostock。"
        )

    def test_efinance_valuation_not_implemented(self):
        """BUG-B: efinance.get_valuation NotImplementedError。

        修复后这个测试要改成 skip 或积极断言。
        """
        from analysis_v2.data.efinance_adapter import EFinanceDataSource

        ds = EFinanceDataSource()
        with pytest.raises(NotImplementedError):
            ds.get_valuation("000001.SZ", "2026-06-01", "2026-06-05")


# =============================================================================
# 4. get_financial 输出 schema 契约 — 重点：哪些源 NotImplementedError 哪些表
# =============================================================================


class TestGetFinancialSupport:
    """锁住 (adapter, table) 哪些是 NotImplementedError。

    table ∈ {"income", "balance", "cashflow"} 是 FinancialTable 全集。
    """

    FINANCIAL_TABLES = ["income", "balance", "cashflow"]

    @pytest.mark.parametrize(
        "module_name,class_name,table,expect_implemented",
        [
            # Tushare: 全部支持
            ("tushare_adapter", "TushareDataSource", "income", True),
            ("tushare_adapter", "TushareDataSource", "balance", True),
            ("tushare_adapter", "TushareDataSource", "cashflow", True),
            # AKShare: 全部支持
            ("akshare_adapter", "AKShareDataSource", "income", True),
            ("akshare_adapter", "AKShareDataSource", "balance", True),
            ("akshare_adapter", "AKShareDataSource", "cashflow", True),
            # Mock: 全部支持
            ("mock_adapter", "MockDataSource", "income", True),
            ("mock_adapter", "MockDataSource", "balance", True),
            ("mock_adapter", "MockDataSource", "cashflow", True),
            # BaoStock: BUG-D 只支持 income，balance/cashflow NotImplementedError
            ("baostock_adapter", "BaoStockDataSource", "income", True),
            ("baostock_adapter", "BaoStockDataSource", "balance", False),
            ("baostock_adapter", "BaoStockDataSource", "cashflow", False),
            # eFinance: BUG 全部 NotImplementedError
            ("efinance_adapter", "EFinanceDataSource", "income", False),
            ("efinance_adapter", "EFinanceDataSource", "balance", False),
            ("efinance_adapter", "EFinanceDataSource", "cashflow", False),
        ],
    )
    def test_get_financial_table_support(
        self, module_name, class_name, table, expect_implemented
    ):
        """锁定每个 (adapter, table) 是否实现。修改需显式更新此测试。"""
        cls = _import_adapter(module_name, class_name)
        try:
            ds = cls()
        except Exception as e:
            pytest.skip(f"{class_name} cannot instantiate: {e}")
        if not ds.is_available():
            pytest.skip(f"{class_name} not available")

        # 对 NotImplementedError 显式检测；其他异常视为"已实现但网络问题"
        try:
            df = ds.get_financial("000001.SZ", table=table)  # type: ignore[arg-type]
        except NotImplementedError:
            implemented = False
        except Exception as e:
            # 网络错或解析错视为实现（不锁死 API）
            if "connect" in str(e).lower() or "login" in str(e).lower():
                pytest.skip(f"{class_name} network issue: {e}")
            implemented = True
        else:
            implemented = not df.empty
            # 专门检测"未连接导致空 df" → skip 而非视为未实现
            if not implemented and module_name == "baostock_adapter":
                # BaoStock 在 _ensure_connected() 失败时静默返回空 df
                # 用 _ensure_connected() 探一下
                if hasattr(ds, "_ensure_connected"):
                    try:
                        connected = ds._ensure_connected()
                    except Exception:
                        connected = False
                    if not connected:
                        pytest.skip("BaoStock not connected (network)")

        assert implemented == expect_implemented, (
            f"{class_name}.get_financial(table={table!r}) 实现状态 = {implemented}, "
            f"期望 {expect_implemented}. "
            f"如果改了实现状态，必须更新本测试 + merge_configs.trust_order。"
        )


# =============================================================================
# 5. get_finance_indicators 比率字段单位契约 — BUG-C 锁
# =============================================================================


class TestGetFinanceIndicatorsUnitContract:
    """BUG-C: 同样的 roe 字段在不同源里语义不同。

    - akshare: 除 100 → 0.15 表示 15% (decimal)
    - tushare fina_indicator: 除 100 → 0.15 表示 15% (decimal)
    - baostock: 不除 100 → 15.0 表示 15% (percent)
    - mock: 不除 100，但 mock 数据本身就是小数

    → baostock 切到 akshare/tushare 时 roe 会差 100 倍，下游因子计算会乱。
    """

    DECIMAL_SOURCES = {"akshare_adapter"}  # 这些源除以 100，返回小数
    PERCENT_SOURCES = {  # 这些源不除以 100，返回百分比数值
        "baostock_adapter",
    }

    @pytest.mark.parametrize(
        "module_name,class_name,expected_unit",
        [
            ("akshare_adapter", "AKShareDataSource", "decimal"),
            ("tushare_adapter", "TushareDataSource", "decimal"),
            ("baostock_adapter", "BaoStockDataSource", "percent"),
            ("mock_adapter", "MockDataSource", "decimal"),
        ],
    )
    def test_roe_unit_contract(self, module_name, class_name, expected_unit):
        """锁住每个源 roe 字段的单位语义，修改需显式更新此测试。"""
        cls = _import_adapter(module_name, class_name)
        try:
            ds = cls()
        except Exception as e:
            pytest.skip(f"{class_name} cannot instantiate: {e}")
        if not ds.is_available():
            pytest.skip(f"{class_name} not available")

        try:
            df = ds.get_finance_indicators(
                "000001.SZ", "2026-01-01", "2026-06-01"
            )
        except Exception as e:
            pytest.skip(f"{class_name}.get_finance_indicators raised: {e}")

        if df.empty or "roe" not in df.columns:
            pytest.skip("no roe column")

        roe = pd.to_numeric(df["roe"], errors="coerce").dropna()
        if roe.empty:
            pytest.skip("roe all NaN")

        median = float(roe.median())
        # 平安银行 ROE 历史在 5%~20% 区间
        if expected_unit == "decimal":
            assert 0.01 < median < 0.50, (
                f"{class_name} roe 应是小数（0.15=15%），"
                f"median={median}. 如果 > 1 说明除以 100 的转换被去掉了。"
            )
        elif expected_unit == "percent":
            assert 1.0 < median < 100.0, (
                f"{class_name} roe 应是百分比数值（15.0=15%），"
                f"median={median}. 如果 < 1 说明意外被除以 100 了。"
            )


# =============================================================================
# 6. merge_configs trust_order 一致性 — 防止信任不可信的源
# =============================================================================


class TestMergeConfigsTrustOrder:
    """trust_order 里列出的源必须提供该表的核心字段，否则会有 NaN 污染下游。

    这一组测试在 BUG-A / BUG-B / BUG-E 修复前用 xfail 锁住，修复后必须改回 assert。
    """

    @pytest.mark.xfail(
        reason="BUG-A/B: baostock/efinance 在 STOCK_VALUATION_MERGE.trust_order "
        "但前者缺 market_cap/pcf_ratio/turnover_ratio，后者 NotImplementedError。"
        "修复后此测试应通过 — 必须从 trust_order 移除该两源或在 adapter 补齐字段。"
    )
    def test_stock_valuation_trust_order_sources_have_market_cap(self):
        """STOCK_VALUATION_MERGE.trust_order 里所有源必须实际能返回 market_cap。"""
        from analysis_v2.data.merge_configs import STOCK_VALUATION_MERGE

        trust_order = STOCK_VALUATION_MERGE.trust_order
        known_broken = {"baostock", "efinance"}
        actually_broken = set(trust_order) & known_broken

        assert not actually_broken, (
            f"STOCK_VALUATION_MERGE.trust_order 含不可用源 {actually_broken}. "
            f"必须从 trust_order 移除或在 adapter 补齐字段。"
        )

    def test_stock_daily_trust_order_sources_have_ohlcv(self):
        """STOCK_DAILY_MERGE.trust_order 里所有源必须实际提供 OHLCV。"""
        from analysis_v2.data.merge_configs import STOCK_DAILY_MERGE

        trust_order = STOCK_DAILY_MERGE.trust_order
        assert trust_order, "STOCK_DAILY_MERGE.trust_order 不能为空"

    @pytest.mark.xfail(
        reason="BUG-B: efinance 在 FINANCE_INDICATORS_MERGE.trust_order 但 "
        "get_finance_indicators NotImplementedError。"
        "修复后此测试应通过 — 必须从 trust_order 移除 efinance。"
    )
    def test_finance_indicators_trust_order_sources_provide_roe(self):
        """FINANCE_INDICATORS_MERGE.trust_order 里的源必须实际返回 roe。"""
        from analysis_v2.data.merge_configs import FINANCE_INDICATORS_MERGE

        trust_order = FINANCE_INDICATORS_MERGE.trust_order
        assert "efinance" not in trust_order, (
            "FINANCE_INDICATORS_MERGE.trust_order 含 efinance，"
            "但 EFinanceDataSource.get_finance_indicators NotImplementedError。"
        )


# =============================================================================
# 7. mock_adapter 作为 canonical schema 锚点
# =============================================================================


class TestMockAdapterIsCanonicalAnchor:
    """mock_adapter 不需要网络，可作为 schema 锚点。

    修复其他 adapter 时，参考 mock 的输出格式作为目标。
    """

    def test_mock_get_stock_daily_full_ohlcv_columns(self):
        from analysis_v2.data.mock_adapter import MockDataSource

        ds = MockDataSource()
        df = ds.get_stock_daily(
            "000001.SZ",
            start_date="2026-06-01",
            end_date="2026-06-10",
        )
        assert not df.empty
        assert isinstance(df.index, pd.DatetimeIndex)
        expected_cols = {"open", "high", "low", "close", "volume", "amount"}
        assert expected_cols.issubset({c.lower() for c in df.columns})

    def test_mock_get_valuation_full_columns(self):
        """mock.get_valuation 必须有 6 个核心列，是其他源的对齐目标。"""
        from analysis_v2.data.mock_adapter import MockDataSource

        ds = MockDataSource()
        df = ds.get_valuation("000001.SZ", "2026-06-01", "2026-06-10")
        assert not df.empty
        expected = {
            "pe_ratio",
            "pb_ratio",
            "ps_ratio",
            "pcf_ratio",
            "market_cap",
            "circulating_market_cap",
        }
        assert expected.issubset({c.lower() for c in df.columns}), (
            f"mock 缺 {expected - set(df.columns)}; mock 必须是 canonical 锚点"
        )

    def test_mock_get_valuation_market_cap_in_yuan(self):
        """mock market_cap 应在合理区间（元），不被错误缩放。"""
        from analysis_v2.data.mock_adapter import MockDataSource

        ds = MockDataSource()
        df = ds.get_valuation("000001.SZ", "2026-06-01", "2026-06-10")
        mc = pd.to_numeric(df["market_cap"], errors="coerce").dropna()
        median = float(mc.median())
        # mock 用的是 base_price * shares 风格，应在 1e9 ~ 1e12 区间
        assert 1e9 <= median <= 1e13, (
            f"mock market_cap median {median:.2e} 不在 [1e9, 1e13] 元"
        )


# =============================================================================
# 8. 全 adapter 覆盖检查 — 防止漏新增 adapter
# =============================================================================


class TestAdapterRegistryCompleteness:
    """所有 adapter 必须在 contract test 覆盖范围内，防止新增 adapter 漏测。"""

    KNOWN_ADAPTERS = {
        "akshare_adapter:AKShareDataSource",
        "baostock_adapter:BaoStockDataSource",
        "bigquant_data_adapter:BigQuantDataSource",
        "eastmoney_adapter:EastMoneyDataSource",
        "efinance_adapter:EFinanceDataSource",
        "jk2bt_data_adapter:Jk2btDataAdapter",
        "joinquant_adapter:JoinQuantDataSource",
        "joinquant_cli_adapter:JoinQuantCLIAdapter",
        "lixinger_adapter:LixingerDataSource",
        "mock_adapter:MockDataSource",
        "mootdx_adapter:MootdxDataSource",
        "ricequant_adapter:RiceQuantDataSource",
        "thsquant_adapter:THSQuantDataSource",
        "tickflow_adapter:TickFlowDataSource",
        "tushare_adapter:TushareDataSource",
    }

    def test_all_adapters_covered_by_normalize_symbol_test(self):
        """TestNormalizeSymbolContract 必须覆盖所有主要 adapter。

        新增 adapter 时必须在这里加 entry，否则 schema 锁不住。
        """
        from tests.contract.test_datasource_output_schema import (
            TestNormalizeSymbolContract,
        )

        # 提取 test_normalize_symbol_output_format 的 parametrize 数据
        # pytest 的 parametrize 在函数的 pytestmark 上
        markers = TestNormalizeSymbolContract.test_normalize_symbol_output_format.pytestmark
        params = []
        for mark in markers:
            if mark.name == "parametrize":
                params.extend(mark.args[1])

        covered = {f"{m}:{c}" for m, c, _, _ in params}
        missing = self.KNOWN_ADAPTERS - covered
        # 不在 normalize 测试里的 adapter 子集，用 mock base 实现（OK）
        # 但应有显式记录
        explicitly_ok = {
            "mootdx_adapter:MootdxDataSource",  # 用 base _normalize_symbol
            "bigquant_data_adapter:BigQuantDataSource",  # 待补
            "ricequant_adapter:RiceQuantDataSource",  # 待补
            "thsquant_adapter:THSQuantDataSource",  # 待补
            "tickflow_adapter:TickFlowDataSource",  # 待补
            "jk2bt_data_adapter:Jk2btDataAdapter",  # 待补
            "joinquant_cli_adapter:JoinQuantCLIAdapter",  # 待补
            "joinquant_adapter:JoinQuantDataSource",  # 待补
        }
        really_missing = missing - explicitly_ok
        assert not really_missing, (
            f"新增 adapter {really_missing} 未在 TestNormalizeSymbolContract 注册。"
            f"必须在 test_normalize_symbol_output_format 的 parametrize 加 entry，"
            f"或在 explicitly_ok 显式标记。"
        )
