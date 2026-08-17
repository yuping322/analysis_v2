"""Happy-path 单元测试: 验证 18 个 etf_timing 因子模块的 ``compute_xxx()``
不再 ``pd.read_parquet`` 遍历分区, 而是走 ``StoreManager``/``EventLive``。

跑全部测试: pytest tests/factors/etf_timing/test_etf_timing_loaders.py -v --no-cov

注意: 这些测试需要本地 ``data_cache/market_data/daily/`` 数据.
CI 中数据缺失时, ``pytest.skip`` 自动跳过.
"""

from __future__ import annotations

import pandas as pd
import pytest

from analysis_v2.factors.etf_timing._data_loader import (
    load_ah_premium_series,
    load_bond_yield,
    load_currency_exchange_rate,
    load_dragon_tiger_count,
    load_etf_hist_panel,
    load_index_daily_panel,
    load_index_valuation_panel,
    load_industry_daily_panel,
    load_limit_pool_count,
    load_m2_yoy,
    load_margin_trading_total,
    load_money_flow_super_large,
    load_north_money_series,
    load_pmi,
    load_social_financing_yoy,
    load_stock_daily_panel,
)
from analysis_v2.factors.etf_timing.breadth.ad_line import compute_ad_line
from analysis_v2.factors.etf_timing.breadth.advance_ratio import compute_advance_ratio
from analysis_v2.factors.etf_timing.breadth.industry_breadth import (
    compute_industry_breadth,
)
from analysis_v2.factors.etf_timing.breadth.new_high_low_diff import (
    compute_new_high_low_diff,
)
from analysis_v2.factors.etf_timing.etf_specific.ah_premium import (
    compute_ah_premium_signal,
)
from analysis_v2.factors.etf_timing.etf_specific.etf_dispersion import (
    compute_etf_dispersion,
)
from analysis_v2.factors.etf_timing.industry_rotation.industry_crowding import (
    compute_industry_crowding,
)
from analysis_v2.factors.etf_timing.industry_rotation.industry_mansfield import (
    compute_industry_mansfield_rs,
)
from analysis_v2.factors.etf_timing.industry_rotation.industry_momentum import (
    compute_industry_mom_12m1m,
)
from analysis_v2.factors.etf_timing.industry_rotation.large_small_rotation import (
    compute_large_small_rotation,
)
from analysis_v2.factors.etf_timing.macro.m2_social_financing import (
    compute_m2_social_financing_gap,
)
from analysis_v2.factors.etf_timing.macro.pmi_signal import compute_pmi_signal
from analysis_v2.factors.etf_timing.macro.usd_index_trend import (
    compute_usd_index_trend,
)
from analysis_v2.factors.etf_timing.macro.yield_term_spread import (
    compute_yield_term_spread,
)
from analysis_v2.factors.etf_timing.money_flow.margin_change import (
    compute_margin_balance_change,
)
from analysis_v2.factors.etf_timing.money_flow.north_money import (
    compute_north_money_signal,
)
from analysis_v2.factors.etf_timing.money_flow.super_large_inflow import (
    compute_super_large_inflow_ratio,
)
from analysis_v2.factors.etf_timing.sentiment.dragon_tiger_activity import (
    compute_dragon_tiger_activity,
)
from analysis_v2.factors.etf_timing.sentiment.limit_up_ratio import (
    compute_limit_up_ratio,
)
from analysis_v2.factors.etf_timing.valuation.dividend_yield_premium import (
    compute_div_yield_premium,
)
from analysis_v2.factors.etf_timing.valuation.eyby import compute_eyby
from analysis_v2.factors.etf_timing.valuation.index_pe_percentile import (
    compute_index_pe_percentile,
)


# ─────────────── 常量 ──────────────
HAS_DATA = True  # 期望本地数据存在; loader 跑空时 flip 为 False

START_RECENT = "2026-06-01"
END_RECENT = "2026-07-08"
START_LONG = "2024-01-01"
END_LONG = "2026-07-08"


def _skip_if_no_market_data() -> None:
    """如果 stock_daily 缺失 → 跳过 (CI 环境)."""
    df = load_stock_daily_panel(START_RECENT, END_RECENT)
    if df.empty:
        pytest.skip("本地 data_cache/market_data 缺失, 跳过")


# ─────────────── 反模式断言 ──────────────


def test_no_read_parquet_in_loader_modules() -> None:
    """确认 18 个 compute 模块源码不再 *调用* ``pd.read_parquet``/``pq.read_table``.

    用 AST 检查 (避免 docstring/字符串误报).
    """
    import ast
    import importlib
    import pathlib

    modules = [
        "analysis_v2.factors.etf_timing._data_loader",
        "analysis_v2.factors.etf_timing.breadth.ad_line",
        "analysis_v2.factors.etf_timing.breadth.advance_ratio",
        "analysis_v2.factors.etf_timing.breadth.new_high_low_diff",
        "analysis_v2.factors.etf_timing.breadth.industry_breadth",
        "analysis_v2.factors.etf_timing.industry_rotation.industry_crowding",
        "analysis_v2.factors.etf_timing.industry_rotation.industry_momentum",
        "analysis_v2.factors.etf_timing.industry_rotation.industry_mansfield",
        "analysis_v2.factors.etf_timing.industry_rotation.large_small_rotation",
        "analysis_v2.factors.etf_timing.macro.m2_social_financing",
        "analysis_v2.factors.etf_timing.macro.pmi_signal",
        "analysis_v2.factors.etf_timing.macro.usd_index_trend",
        "analysis_v2.factors.etf_timing.macro.yield_term_spread",
        "analysis_v2.factors.etf_timing.money_flow.margin_change",
        "analysis_v2.factors.etf_timing.money_flow.north_money",
        "analysis_v2.factors.etf_timing.money_flow.super_large_inflow",
        "analysis_v2.factors.etf_timing.sentiment.dragon_tiger_activity",
        "analysis_v2.factors.etf_timing.sentiment.limit_up_ratio",
        "analysis_v2.factors.etf_timing.valuation.index_pe_percentile",
        "analysis_v2.factors.etf_timing.valuation.eyby",
        "analysis_v2.factors.etf_timing.valuation.dividend_yield_premium",
        "analysis_v2.factors.etf_timing.etf_specific.ah_premium",
        "analysis_v2.factors.etf_timing.etf_specific.etf_dispersion",
    ]
    forbidden_attrs = {"read_parquet"}
    forbidden_module_attrs = {("pyarrow", "parquet"): {"read_table"}}
    bad: list[str] = []
    for mod_name in modules:
        mod = importlib.import_module(mod_name)
        src_path = pathlib.Path(mod.__file__ or "")
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in forbidden_attrs:
                # 形如 pd.read_parquet / pq.read_table
                bad.append(f"{mod_name}: L{node.lineno} 调用 .{node.attr}(...)")
            elif isinstance(node, ast.Attribute):
                # 检查 pyarrow.parquet.read_table
                if isinstance(node.value, ast.Attribute):
                    if (
                        isinstance(node.value.value, ast.Name)
                        and isinstance(node.value.attr, str)
                        and (node.value.value.id, node.value.attr)
                        in forbidden_module_attrs
                        and node.attr
                        in forbidden_module_attrs[
                            (node.value.value.id, node.value.attr)
                        ]
                    ):
                        bad.append(
                            f"{mod_name}: L{node.lineno} 调用 {node.value.value.id}.{node.value.attr}.{node.attr}(...)"
                        )
    assert not bad, "以下模块仍含直读 parquet 反模式:\n  " + "\n  ".join(bad)


# ─────────────── _data_loader 类型契约 ──────────────


def test_load_stock_daily_panel_columns() -> None:
    _skip_if_no_market_data()
    df = load_stock_daily_panel(
        START_RECENT, END_RECENT, columns=["date", "symbol", "close"]
    )
    assert {"date", "symbol", "close"}.issubset(df.columns)
    assert df["symbol"].str.upper().equals(df["symbol"]), "symbol 应规范化大写"
    assert pd.api.types.is_datetime64_any_dtype(df["date"])


def test_load_index_daily_panel_uppercase_index_code() -> None:
    df = load_index_daily_panel(
        START_RECENT, END_RECENT, index_codes=["000300.SH", "000852.SH"]
    )
    if df.empty:
        pytest.skip("index_daily 在该窗口无 000300/000852 数据")
    assert "index_code" in df.columns
    assert (df["index_code"] == df["index_code"].str.upper()).all()
    assert df["index_code"].isin(["000300.SH", "000852.SH"]).all()


def test_load_industry_daily_panel_uppercase_industry_code() -> None:
    df = load_industry_daily_panel(START_RECENT, END_RECENT)
    if df.empty:
        pytest.skip("industry_daily 在该窗口无数据")
    if "industry_code" in df.columns:
        # 允许 object 或 StringDtype, 但内容应是大写或 NaN
        s = df["industry_code"].astype(str)
        # NaN 会被 astype(str) 转成 "nan", 跳过; 只是确保没小写字母
        non_na = s[~s.isin(["nan", "None", ""])]
        if len(non_na):
            # 所有不空元素应是大写 (无 a-z 字符)
            has_lower = non_na.str.contains(r"[a-z]", na=False, regex=True).any()
            assert not has_lower, "industry_code 应规范化大写"


def test_load_etf_hist_panel_returns_close() -> None:
    df = load_etf_hist_panel(START_RECENT, END_RECENT)
    if df.empty:
        pytest.skip("etf_hist 在该窗口无数据")
    assert "close" in df.columns
    assert "etf_code" in df.columns


def test_load_macro_series_return_series_dtype() -> None:
    """宏观/金融指标 loader 返回 pd.Series (即使空也保留 dtype=float)."""
    for fn in (
        load_pmi,
        load_m2_yoy,
        load_social_financing_yoy,
        load_currency_exchange_rate,
        load_margin_trading_total,
        load_money_flow_super_large,
        load_north_money_series,
        load_dragon_tiger_count,
    ):
        s = fn(START_LONG, END_LONG)
        assert isinstance(s, pd.Series), (
            f"{fn.__name__} 应返回 pd.Series, 实际 {type(s).__name__}"
        )


def test_load_limit_pool_count_table_check() -> None:
    s_up = load_limit_pool_count(START_RECENT, END_RECENT, "limit_up_pool")
    s_dn = load_limit_pool_count(START_RECENT, END_RECENT, "limit_down_pool")
    assert isinstance(s_up, pd.Series)
    assert isinstance(s_dn, pd.Series)


def test_load_bond_yield_dataframe_or_series() -> None:
    bond = load_bond_yield(START_LONG, END_LONG)
    if isinstance(bond, pd.Series):
        assert bond.empty or pd.api.types.is_float_dtype(bond)
    else:
        assert isinstance(bond, pd.DataFrame)
        # 至少含 10y/2y/spread 中一个
        cols = set(bond.columns)
        assert cols & {"yield_cn_10y", "yield_cn_2y", "yield_cn_spread_10_2"}


def test_load_index_valuation_panel_pe() -> None:
    df = load_index_valuation_panel(
        START_LONG, END_LONG, columns=["date", "index_code", "pe"]
    )
    if df.empty:
        pytest.skip("index_valuation 无数据")
    assert {"date", "index_code", "pe"}.issubset(df.columns)


def test_load_ah_premium_series_type() -> None:
    s = load_ah_premium_series(START_LONG, END_LONG)
    assert isinstance(s, pd.Series)


# ─────────────── compute_xxx happy path ──────────────


def test_compute_ad_line() -> None:
    _skip_if_no_market_data()
    s = compute_ad_line(START_LONG, END_LONG, z_window=60)
    assert isinstance(s, pd.Series)
    if not s.empty:
        # fillna(0.0) 后应全 finite
        import numpy as np

        assert np.isfinite(s.to_numpy()).all()


def test_compute_advance_ratio() -> None:
    _skip_if_no_market_data()
    s = compute_advance_ratio(START_RECENT, END_RECENT, ma_window=5)
    assert isinstance(s, pd.Series)
    if not s.empty:
        # 上涨占比 ∈ [0,1]
        assert s.dropna().between(0.0, 1.0).all()


def test_compute_new_high_low_diff() -> None:
    _skip_if_no_market_data()
    s = compute_new_high_low_diff(START_LONG, END_LONG, window=20)
    assert isinstance(s, pd.Series)
    if not s.empty:
        assert s.dropna().between(-1.0, 1.0).all()


def test_compute_industry_breadth() -> None:
    _skip_if_no_market_data()
    s = compute_industry_breadth(START_RECENT, END_RECENT)
    assert isinstance(s, pd.Series)
    if not s.empty:
        assert s.dropna().between(0.0, 1.0).all()


def test_compute_industry_crowding() -> None:
    _skip_if_no_market_data()
    s = compute_industry_crowding(START_LONG, END_LONG, short_w=5, long_w=20)
    assert isinstance(s, pd.Series)


def test_compute_industry_mom_12m1m() -> None:
    _skip_if_no_market_data()
    s = compute_industry_mom_12m1m(START_LONG, END_LONG, long_window=60, skip_window=10)
    assert isinstance(s, pd.Series)


def test_compute_industry_mansfield_rs() -> None:
    _skip_if_no_market_data()
    s = compute_industry_mansfield_rs(START_LONG, END_LONG, window=60)
    assert isinstance(s, pd.Series)


def test_compute_large_small_rotation() -> None:
    _skip_if_no_market_data()
    s = compute_large_small_rotation(START_LONG, END_LONG, z_window=30)
    assert isinstance(s, pd.Series)


def test_compute_m2_social_financing_gap() -> None:
    s = compute_m2_social_financing_gap(START_LONG, END_LONG, z_window=12)
    assert isinstance(s, pd.Series)


def test_compute_pmi_signal() -> None:
    s = compute_pmi_signal(START_LONG, END_LONG)
    assert isinstance(s, pd.Series)
    if not s.empty:
        assert s.dropna().between(-1.0, 1.0).all()


def test_compute_usd_index_trend() -> None:
    s = compute_usd_index_trend(START_LONG, END_LONG, lookback=20)
    assert isinstance(s, pd.Series)


def test_compute_yield_term_spread() -> None:
    s = compute_yield_term_spread(START_LONG, END_LONG, z_window=60)
    assert isinstance(s, pd.Series)


def test_compute_margin_balance_change() -> None:
    s = compute_margin_balance_change(START_LONG, END_LONG, lookback=5, z_window=20)
    assert isinstance(s, pd.Series)


def test_compute_north_money_signal() -> None:
    s = compute_north_money_signal(START_LONG, END_LONG, lookback=5, z_window=60)
    assert isinstance(s, pd.Series)


def test_compute_super_large_inflow_ratio() -> None:
    _skip_if_no_market_data()
    s = compute_super_large_inflow_ratio(START_LONG, END_LONG, ma_window=5, z_window=60)
    assert isinstance(s, pd.Series)


def test_compute_dragon_tiger_activity() -> None:
    s = compute_dragon_tiger_activity(START_LONG, END_LONG, short_w=5, long_w=20)
    assert isinstance(s, pd.Series)


def test_compute_limit_up_ratio() -> None:
    s = compute_limit_up_ratio(START_RECENT, END_RECENT, ma_window=3)
    assert isinstance(s, pd.Series)
    if not s.empty:
        assert s.dropna().between(0.0, 1.0).all()


def test_compute_index_pe_percentile() -> None:
    s = compute_index_pe_percentile(START_LONG, END_LONG, rank_window=120)
    assert isinstance(s, pd.Series)
    if not s.empty:
        assert s.dropna().between(0.0, 1.0).all()


def test_compute_eyby() -> None:
    s = compute_eyby(START_LONG, END_LONG, z_window=120)
    assert isinstance(s, pd.Series)


def test_compute_div_yield_premium() -> None:
    s = compute_div_yield_premium(START_LONG, END_LONG, z_window=120)
    assert isinstance(s, pd.Series)


def test_compute_ah_premium_signal() -> None:
    s = compute_ah_premium_signal(START_LONG, END_LONG, z_window=20)
    assert isinstance(s, pd.Series)


def test_compute_etf_dispersion() -> None:
    _skip_if_no_market_data()
    s = compute_etf_dispersion(START_LONG, END_LONG, ret_window=10)
    assert isinstance(s, pd.Series)


# ─────────────── _registers 整合 ──────────────


def test_registers_macro_factor_compute_macro_returns_series() -> None:
    """测试 _registers.py 中 Market 类的 _compute_macro 走 _data_loader 路径正常."""
    from analysis_v2.factors.etf_timing._registers import (
        IndustryBreadthChgPctFactor,
        MarginBalanceChg5dFactor,
        NorthMoneySignalZFactor,
    )

    _skip_if_no_market_data()
    for cls in (
        IndustryBreadthChgPctFactor,
        MarginBalanceChg5dFactor,
        NorthMoneySignalZFactor,
    ):
        obj = cls()
        out = obj._compute_macro(end_date=END_RECENT, lookback_years=3)
        assert isinstance(out, pd.Series), f"{cls.__name__} 应返回 pd.Series"


# ─────────────── 兼容签名 (cache_root 在但被废弃) ──────────────


def test_cache_root_param_backcompat_doesnt_crash() -> None:
    """传 cache_root=None 应不报错 (废弃参数但仍接受)."""
    _skip_if_no_market_data()
    s = compute_advance_ratio(START_RECENT, END_RECENT, ma_window=3, cache_root=None)
    assert isinstance(s, pd.Series)
