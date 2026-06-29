"""P3 端到端测试 — jk2bt 桥接。

验证：
  1. bridge 顶层 import 正常
  2. auto_load_plugins 加载所有 plugin
  3. compute_plugin_factor 能在合成数据上跑通
  4. plugin_factor 顶层快捷函数工作
  5. PluginFactorAdapter 类 API
  6. run_plugin_pipeline 端到端（panel_factory 模式）
  7. 模拟 jk2bt 策略的调用模式
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


BRIDGE_PATH = (
    Path(__file__).parent.parent / "analysis_v2" / "integrations" / "jk2bt_bridge.py"
)
PLUGINS_DIR = Path(__file__).parent.parent / "analysis_v2" / "plugins"


@pytest.fixture
def synthetic_price_wide():
    """jk2bt 风格的 wide price DataFrame (date × symbol)。"""
    from tests.conftest import make_synthetic_daily
    daily = make_synthetic_daily(n_dates=200, n_symbols=20, seed=42)
    wide = daily.pivot_table(index="date", columns="symbol", values="close",
                             aggfunc="last", dropna=False)
    return wide


@pytest.fixture
def panel_factory_from_wide(synthetic_price_wide):
    """构造一个 panel_factory，把 wide price 转成 PanelContextView。

    签名兼容：可接 (securities, end_date, count) 或 cfg dict 或 **kwargs。
    """
    from analysis_v2.mining.controllib import panel, PanelContextView

    def _factory(*args, **kwargs):
        # 用 wide price 转 long daily 构造 panel
        daily = synthetic_price_wide.stack(future_stack=True).reset_index()
        daily.columns = ["date", "symbol", "close"]
        count = kwargs.get("count", 200)
        return panel(daily=daily, count=count)

    return _factory


# ── 1. 基础 import ─────────────────────────────────────────────────────


def test_bridge_imports():
    from analysis_v2.integrations.jk2bt_bridge import (
        list_plugin_factors, list_plugin_directions,
        auto_load_plugins, compute_plugin_factor, plugin_factor,
        PluginFactorAdapter, run_plugin_pipeline,
    )
    assert callable(plugin_factor)
    assert callable(auto_load_plugins)


def test_bridge_file_exists():
    assert BRIDGE_PATH.exists()
    content = BRIDGE_PATH.read_text()
    assert "def plugin_factor" in content
    assert "class PluginFactorAdapter" in content
    assert "jk2bt.api.market" in content  # jk2bt 集成点


# ── 2. auto_load_plugins ──────────────────────────────────────────────


def test_auto_load_plugins():
    from analysis_v2.mining.plugin import reset_plugins
    from analysis_v2.integrations.jk2bt_bridge import auto_load_plugins
    reset_plugins()
    n = auto_load_plugins()
    assert n >= 25  # P2 25 + P1 4 = 29
    # directions 应至少 16 大方向
    from analysis_v2.integrations.jk2bt_bridge import list_plugin_directions
    dirs = list_plugin_directions()
    for d in ["01_time_series", "03_gnn", "08_llm_bridge",
              "11_symbolic_regression", "16_optimizer"]:
        assert d in dirs


# ── 3. compute_plugin_factor + panel_factory ─────────────────────────


def test_compute_plugin_factor_with_factory(panel_factory_from_wide, synthetic_price_wide):
    from analysis_v2.integrations.jk2bt_bridge import (
        compute_plugin_factor, auto_load_plugins,
    )
    auto_load_plugins()

    symbols = list(synthetic_price_wide.columns)[:10]
    f = compute_plugin_factor(
        "ex_momentum_reversal_20d",
        securities=symbols,
        end_date="2025-12-31",
        count=200,
        panel_factory=panel_factory_from_wide,
    )
    assert f is not None
    assert isinstance(f, pd.DataFrame)
    assert f.shape[0] > 0
    assert f.shape[1] >= 5  # 至少 5 列有效


def test_compute_plugin_factor_no_data_returns_none():
    """没有 panel_factory 也没 jk2bt 时返回 None（不抛错）。"""
    from analysis_v2.integrations.jk2bt_bridge import (
        compute_plugin_factor, auto_load_plugins,
    )
    auto_load_plugins()
    f = compute_plugin_factor(
        "ex_momentum_reversal_20d",
        securities=["NONEXISTENT.XSHG"],
        end_date="2025-12-31",
    )
    # 没有 jk2bt + 没有有效数据 → 返回 None 或空 DataFrame
    assert f is None or (isinstance(f, pd.DataFrame) and f.empty)


# ── 4. plugin_factor 顶层快捷 ────────────────────────────────────────


def test_plugin_factor_top_level(panel_factory_from_wide, synthetic_price_wide):
    from analysis_v2.integrations.jk2bt_bridge import plugin_factor
    symbols = list(synthetic_price_wide.columns)[:10]
    f = plugin_factor(
        "ts_ema_macd_combo",
        securities=symbols,
        end_date="2025-12-31",
        count=200,
        panel_factory=panel_factory_from_wide,
    )
    assert f is not None
    assert f.shape[1] >= 5


# ── 5. PluginFactorAdapter 类 ────────────────────────────────────────


def test_adapter_class(panel_factory_from_wide, synthetic_price_wide):
    from analysis_v2.integrations.jk2bt_bridge import PluginFactorAdapter
    adapter = PluginFactorAdapter(plugins_dir=str(PLUGINS_DIR))
    assert adapter._loaded is False

    n = adapter.load()
    assert n >= 25
    assert adapter._loaded is True

    # 二次 load 返回 total（adapter 语义）
    n2 = adapter.load()
    assert n2 == n

    # factor 调用
    symbols = list(synthetic_price_wide.columns)[:10]
    f = adapter.factor(
        "unc_realized_vol",
        securities=symbols,
        end_date="2025-12-31",
        count=200,
        panel_factory=panel_factory_from_wide,
    )
    assert f is not None
    assert isinstance(f, pd.DataFrame)

    # __call__ 等价于 factor
    f2 = adapter("ts_boll_breakout", securities=symbols, end_date="2025-12-31",
                 count=200, panel_factory=panel_factory_from_wide)
    assert f2 is not None


# ── 6. run_plugin_pipeline ───────────────────────────────────────────


def test_run_plugin_pipeline(panel_factory_from_wide, temp_champions_dir):
    from analysis_v2.integrations.jk2bt_bridge import (
        auto_load_plugins, run_plugin_pipeline,
    )
    auto_load_plugins()

    result = run_plugin_pipeline(
        plugin_names=["ex_momentum_reversal_20d", "ts_ema_macd_combo"],
        panel_factory=panel_factory_from_wide,
        storage_path=temp_champions_dir,
        return_horizon=5,
        min_abs_ic=0.0,
        min_ic_ir=-1e9,
    )
    assert result["status"] in ("completed", "no_factors_passed")
    assert result["pipeline_type"] == "plugin"
    assert len(result["steps"]["runs"]) == 2


# ── 7. 模拟 jk2bt 策略调用模式 ───────────────────────────────────────


def test_jk2bt_strategy_pattern(panel_factory_from_wide, synthetic_price_wide):
    """模拟 jk2bt 策略里的典型调用：
        mom = plugin_factor("...", securities, end_date)
        # 跨截面取 top-N
        top_stocks = mom.iloc[-1].nlargest(10).index.tolist()
    """
    from analysis_v2.integrations.jk2bt_bridge import plugin_factor

    symbols = list(synthetic_price_wide.columns)[:20]
    mom = plugin_factor(
        "ex_momentum_reversal_20d",
        securities=symbols,
        end_date="2025-12-31",
        count=200,
        panel_factory=panel_factory_from_wide,
    )
    assert mom is not None

    # 取最近一日 top-10
    latest = mom.iloc[-1].dropna()
    top_10 = latest.nlargest(10).index.tolist()
    assert len(top_10) == 10
    # top 10 应该都是 securities 里的
    for s in top_10:
        assert s in symbols


def test_multiple_factors_at_once(panel_factory_from_wide, synthetic_price_wide):
    """一次拿多个 plugin 因子（类似 jk2bt 多因子合成）。"""
    from analysis_v2.integrations.jk2bt_bridge import plugin_factor

    symbols = list(synthetic_price_wide.columns)[:20]
    factors = {}
    for name in ["ex_momentum_reversal_20d", "ts_ema_macd_combo",
                 "unc_realized_vol", "ts_boll_breakout"]:
        f = plugin_factor(name, securities=symbols, end_date="2025-12-31",
                          count=200, panel_factory=panel_factory_from_wide)
        if f is not None:
            factors[name] = f

    assert len(factors) >= 3
    # 等权合成
    composite = sum(factors.values()) / len(factors)
    assert composite.shape == next(iter(factors.values())).shape


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
