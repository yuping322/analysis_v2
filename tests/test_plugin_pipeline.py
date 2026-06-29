"""P0 端到端测试 — controllib + plugin + orchestrator + Champion 兼容。

不依赖真实数据/网络；用合成 panel 验证完整 pipeline 跑通。
"""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


# ── 工具：合成 panel ──────────────────────────────────────────────────────


def make_synthetic_daily(
    n_dates: int = 200,
    n_symbols: int = 30,
    seed: int = 42,
    drift: float = 0.0005,
    vol: float = 0.02,
) -> pd.DataFrame:
    """构造长表 DataFrame (date, symbol, close, high, low, ...)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end="2025-12-31", periods=n_dates)
    symbols = [f"S{i:04d}" for i in range(n_symbols)]
    rows = []
    for sym in symbols:
        sym_drift = drift + (hash(sym) % 100) * 1e-5
        sym_vol = vol * (0.8 + (hash(sym + "v") % 50) * 0.01)
        price = 10.0
        sym_rng = np.random.default_rng(rng.integers(0, 2**31))
        for d in dates:
            ret = sym_rng.normal(sym_drift, sym_vol)
            price *= np.exp(ret)
            rows.append({
                "date": d,
                "symbol": sym,
                "open": price * (1 + sym_rng.normal(0, 0.005)),
                "high": price * (1 + abs(sym_rng.normal(0, 0.01))),
                "low": price * (1 - abs(sym_rng.normal(0, 0.01))),
                "close": price,
                "volume": sym_rng.integers(1_000_000, 50_000_000),
                "amount": price * sym_rng.integers(1_000_000, 50_000_000),
                "turnover_rate": abs(sym_rng.normal(0.02, 0.01)),
            })
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    return df


# ── 1. controllib 基础 ──────────────────────────────────────────────────


def test_controllib_imports():
    from analysis_v2.mining import controllib
    for name in ("panel", "ic", "gate", "register", "ema", "rsi", "macd",
                 "long_to_wide", "build_forward_returns", "to_long",
                 "PanelContextView", "wide_to_long"):
        assert callable(getattr(controllib, name)), f"missing {name}"


def test_reshape_helpers(synthetic_daily):
    from analysis_v2.mining.controllib import (
        to_long, long_to_wide, build_forward_returns, build_returns_from_long,
    )
    long_df = to_long(synthetic_daily)
    assert "date" in long_df.columns and "symbol" in long_df.columns

    wide = long_to_wide(long_df, "close")
    assert wide.shape == (200, 30)

    fwd = build_forward_returns(wide, horizon=5)
    assert fwd.shape == wide.shape
    assert fwd.iloc[-5:].isna().all().all()  # 最后 5 行 NaN

    # 重新构造 long 表测 build_returns_from_long
    long_for_rets = synthetic_daily.sort_values(["symbol", "date"]).copy()
    long_rets = build_returns_from_long(long_for_rets, "close", horizon=5)
    # 因为 long_to_wide 会对 (date, symbol) 唯一；fwd_5d 后 5 行 NaN
    # long_to_wide 会保留 NaN 行（pivot 保留索引），所以 shape 应该是 (200, 30)
    assert long_rets.shape == wide.shape
    # 但最后 5 行应该 NaN
    assert long_rets.iloc[-5:].isna().all().all()


def test_factor_tools_basic():
    from analysis_v2.mining.controllib import ema, rsi, macd, rank
    s = pd.Series(np.random.default_rng(0).normal(0, 1, 100).cumsum() + 100)
    e = ema(s, 20)
    assert len(e) == len(s)
    assert not e.iloc[-1:].isna().all()

    r = rsi(s, 14).dropna()
    assert ((r >= 0) & (r <= 100)).all()

    m = macd(s, 26)
    assert len(m) == len(s)


# ── 2. plugin 注册 / 自动发现 ──────────────────────────────────────────


def test_plugin_register_and_run(synthetic_daily):
    from analysis_v2.mining.plugin import (
        register_plugin, get_plugin, list_plugins, list_plugin_directions,
        run_plugin, reset_plugins,
    )
    from analysis_v2.mining.controllib import panel as make_panel

    reset_plugins()
    captured = {}

    @register_plugin("mock_momentum", direction="99_test", description="mock", window=5)
    def produce(panel, window: int = 5):
        close_wide = panel.column_wide("close")
        captured["window"] = window
        captured["n_dates"] = close_wide.shape[0]
        return close_wide.pct_change(window).shift(1)

    assert "mock_momentum" in list_plugins()
    assert "mock_momentum" in list_plugins(direction="99_test")
    assert "99_test" in list_plugin_directions()

    pv = make_panel(daily=synthetic_daily)
    factor = run_plugin("mock_momentum", pv, window=10)
    assert factor is not None
    assert factor.shape == (200, 30)
    assert captured["window"] == 10


def test_plugin_auto_discover(tmp_path):
    """auto_discover 找到子目录里的 plugin。"""
    from analysis_v2.mining.plugin import (
        register_plugin, list_plugins, auto_discover, reset_plugins,
        get_plugin_entry,
    )
    reset_plugins()

    sub = tmp_path / "_examples"
    sub.mkdir()
    (sub / "demo_momentum.py").write_text("""
from analysis_v2.mining.plugin import register_plugin

@register_plugin("auto_demo_mom", direction="00_auto", ema_span=20)
def produce(panel, ema_span=20):
    return panel.column_wide("close").pct_change(ema_span).shift(1)
""")
    n = auto_discover(str(tmp_path))
    assert n >= 1, f"auto_discover 失败，已注册: {list_plugins()}"
    assert "auto_demo_mom" in list_plugins()
    entry = get_plugin_entry("auto_demo_mom")
    assert entry.params.get("ema_span") == 20


# ── 3. gate + register ─────────────────────────────────────────────────


def test_gate_and_register(synthetic_daily, temp_champions_dir):
    """真实 gate + 写盘 register。"""
    from analysis_v2.mining.controllib import (
        long_to_wide, gate, register,
    )

    long_df = synthetic_daily.sort_values(["symbol", "date"]).reset_index(drop=True)
    long_df["fwd_5d"] = (
        long_df.groupby("symbol")["close"].shift(-5) / long_df["close"] - 1.0
    )
    factor_long = long_df.copy()
    factor_long["value"] = -factor_long["fwd_5d"]  # 完美负 IC
    factor_wide = long_to_wide(factor_long, "value")
    rets_wide = long_to_wide(long_df, "fwd_5d")

    passed, m = gate(
        factor_wide, rets_wide,
        min_abs_ic=0.0,
        min_ic_ir=-1e9,        # -inf IR 也能过
        min_pos_ratio=0.0,
        min_n_periods=10,
    )
    assert m["n_dates"] >= 100
    assert m["ic_mean"] < 0
    assert passed is True

    champ = register(
        name="test_reversal",
        factor=factor_wide,
        metrics_dict=m,
        source="plugin/99_test",
        storage_path=temp_champions_dir,
    )
    assert champ is not None
    assert champ.name == "test_reversal"
    assert champ.expression == "<plugin/99_test/test_reversal>"
    assert champ.metrics["ic_mean"] < 0

    reg_file = Path(temp_champions_dir) / "champions_registry.json"
    assert reg_file.exists()
    data = json.loads(reg_file.read_text())
    assert any(c["name"] == "test_reversal" for c in data["champions"])


# ── 4. orchestrator._run_plugin_pipeline 端到端 ─────────────────────────


def test_run_plugin_pipeline_end2end(synthetic_daily, temp_champions_dir):
    from analysis_v2.mining.plugin import (
        register_plugin, reset_plugins,
    )
    from analysis_v2.mining.orchestrator import run_mining_pipeline

    reset_plugins()

    @register_plugin("e2e_momentum", direction="99_test", window=10)
    def produce(panel, window: int = 10):
        return panel.column_wide("close").pct_change(window).shift(1)

    @register_plugin("e2e_broken", direction="99_test")
    def broken(panel, **kw):
        return None

    cfg = {
        "pipeline_type": "plugin",
        "data": synthetic_daily,
        "plugin_names": ["e2e_momentum", "e2e_broken"],
        "plugin_storage_path": temp_champions_dir,
        "return_horizon": 5,
        "min_abs_ic": 0.0,
        "min_ic_ir": -1e9,
        "min_pos_ratio": 0.0,
        "min_n_periods": 10,
    }
    result = run_mining_pipeline(cfg)
    assert result["status"] in ("completed", "no_factors_passed")
    assert result["pipeline_type"] == "plugin"
    runs = result["steps"]["runs"]
    assert len(runs) == 2
    mom = next(r for r in runs if r["name"] == "e2e_momentum")
    assert mom["status"] in ("registered", "rejected", "register_failed")
    brk = next(r for r in runs if r["name"] == "e2e_broken")
    assert brk["status"] == "no_output"


def test_run_plugin_pipeline_no_plugins(synthetic_daily, temp_champions_dir):
    from analysis_v2.mining.plugin import reset_plugins
    from analysis_v2.mining.orchestrator import run_mining_pipeline

    reset_plugins()
    cfg = {
        "pipeline_type": "plugin",
        "data": synthetic_daily,
        "plugin_names": [],
        "plugin_storage_path": temp_champions_dir,
    }
    result = run_mining_pipeline(cfg)
    assert result["status"] == "no_plugins"


# ── 5. Champion 命名空间 ────────────────────────────────────────────────


def test_champion_namespace_plugin(temp_champions_dir):
    from analysis_v2.mining.controllib import register, list_champions

    for i in range(3):
        register(
            name=f"test_factor_{i}",
            metrics_dict={"ic_mean": 0.05 + i * 0.01, "ic_ir": 0.5},
            source=f"plugin/dir_{i}",
            storage_path=temp_champions_dir,
        )
    items = list_champions(storage_path=temp_champions_dir)
    assert len(items) == 3
    exprs = {c.expression for c in items}
    assert exprs == {
        "<plugin/dir_0/test_factor_0>",
        "<plugin/dir_1/test_factor_1>",
        "<plugin/dir_2/test_factor_2>",
    }
    only_dir_1 = list_champions(source="plugin/dir_1", storage_path=temp_champions_dir)
    assert len(only_dir_1) == 1
    assert only_dir_1[0].name == "test_factor_1"


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
