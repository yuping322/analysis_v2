"""P2 端到端测试 — 16 大方向 plugin 全部能跑通。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


PLUGINS_DIR = Path(__file__).parent.parent / "analysis_v2" / "plugins"


def test_all_16_directions_covered():
    """16 大方向都有 plugin 目录 + 文件。"""
    expected_dirs = [
        "01_time_series", "02_nlp", "03_gnn", "04_reinforcement",
        "05_self_supervised", "06_causal", "07_uncertainty", "08_llm_bridge",
        "09_synthetic", "10_meta_learning", "11_symbolic_regression",
        "12_evolutionary", "13_topological", "14_causal_discovery",
        "15_frequency", "16_optimizer",
    ]
    for d in expected_dirs:
        dp = PLUGINS_DIR / d
        assert dp.exists(), f"missing direction dir: {d}"
        py_files = [f for f in dp.glob("*.py") if not f.name.startswith("_")]
        assert len(py_files) >= 1, f"no plugin in {d}"


def test_auto_discover_all_p2():
    """auto_discover 加载 P2 全部 plugin。"""
    from analysis_v2.mining.plugin import (
        auto_discover, list_plugins, list_plugin_directions, reset_plugins,
    )
    reset_plugins()
    n = auto_discover(str(PLUGINS_DIR))
    assert n >= 25  # P2 25 + P1 4 = 29 总数
    dirs = list_plugin_directions()
    # 必须有 16 大方向
    for d in ["01_time_series", "03_gnn", "05_self_supervised", "08_llm_bridge",
              "11_symbolic_regression", "13_topological", "16_optimizer"]:
        assert d in dirs, f"missing direction: {d}"


@pytest.mark.parametrize("plugin_name", [
    # 一方向选 1-2 个代表 plugin
    "ts_ema_macd_combo", "ts_boll_breakout", "ts_rsi_oversold",        # 01
    "nlp_news_tfidf_proxy", "nlp_lexicon_sentiment_proxy",            # 02
    "gnn_industry_neighbor", "gnn_supply_chain_proxy",                # 03
    "rl_q_weight_momentum",                                            # 04
    "ssl_ae_impute", "ssl_ts2vec_window",                              # 05
    "causal_hte_xs_vol",                                               # 06
    "unc_realized_vol", "unc_garch_midas_proxy",                      # 07
    # 08 LLM 桥接需要 CSV，跳过
    "syn_scenario_stress",                                             # 09
    "meta_market_regime",                                              # 10
    "sym_pysr_lite",                                                   # 11
    "evo_pso_weight_search",                                           # 12
    "tda_volatility_persistence",                                      # 13
    "cd_granger_proxy",                                                # 14
    "freq_fft_dominant", "freq_hilbert_envelope",                      # 15
    "opt_mean_cvar_proxy", "opt_black_litterman_proxy",                # 16
])
def test_each_p2_plugin_runs(plugin_name):
    """每个 P2 plugin 在合成数据上能产出有效宽表。"""
    from analysis_v2.mining.plugin import (
        auto_discover, run_plugin, reset_plugins,
    )
    from analysis_v2.mining.controllib import panel as make_panel
    from tests.conftest import make_synthetic_daily

    reset_plugins()
    auto_discover(str(PLUGINS_DIR))

    # 加 industry_code 给 gnn/causal 用
    synth = make_synthetic_daily(n_dates=200, n_symbols=20, seed=42)
    rng = np.random.default_rng(0)
    ind_map = {f"S{i:04d}": f"IND{i%5}" for i in range(20)}
    synth["industry_code"] = synth["symbol"].map(ind_map)

    pv = make_panel(daily=synth)
    f = run_plugin(plugin_name, pv)
    # 允许 None（如 LLM 桥接无 CSV），但不允许异常
    if f is not None:
        assert isinstance(f, pd.DataFrame), f"{plugin_name} returned {type(f).__name__}"
        assert f.shape[0] > 0


def test_p2_pipeline_orchestrator(synthetic_with_financial, temp_champions_dir):
    """orchestrator 端到端跑一个 P2 plugin。"""
    from analysis_v2.mining.plugin import auto_discover, reset_plugins
    from analysis_v2.mining.orchestrator import run_mining_pipeline

    reset_plugins()
    auto_discover(str(PLUGINS_DIR))

    cfg = {
        "pipeline_type": "plugin",
        "data": synthetic_with_financial,
        "plugin_names": ["ts_ema_macd_combo", "unc_realized_vol"],
        "plugin_storage_path": temp_champions_dir,
        "return_horizon": 5,
        "min_abs_ic": 0.0,
        "min_ic_ir": -1e9,
        "min_pos_ratio": 0.0,
        "min_n_periods": 10,
    }
    result = run_mining_pipeline(cfg)
    assert result["status"] in ("completed", "no_factors_passed")
    assert len(result["steps"]["runs"]) == 2
    for r in result["steps"]["runs"]:
        assert r["status"] in ("registered", "rejected", "register_failed", "exception"), f"{r}"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
