"""P1 端到端测试 — 3 个示例 plugin（momentum / quality / xgboost）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


# ── 1. auto_discover ────────────────────────────────────────────────────


def test_auto_discover_examples(examples_dir, temp_champions_dir):
    from analysis_v2.mining.plugin import (
        auto_discover, list_plugins, list_plugin_directions, reset_plugins,
        get_plugin_entry,
    )
    reset_plugins()
    n = auto_discover(str(examples_dir))
    assert n == 4  # 2 momentum + 1 quality + 1 xgboost
    names = list_plugins()
    assert "ex_momentum_reversal_20d" in names
    assert "ex_momentum_reversal_combo" in names
    assert "ex_quality_combo" in names
    assert "ex_xgb_short_term" in names
    assert "00_examples" in list_plugin_directions()

    e = get_plugin_entry("ex_momentum_reversal_20d")
    assert e.params["lookback"] == 20
    assert e.params["skip_days"] == 1


# ── 2. 单个 plugin 跑通 ─────────────────────────────────────────────────


def test_momentum_reversal_runs(examples_dir, synthetic_daily):
    from analysis_v2.mining.plugin import auto_discover, run_plugin, reset_plugins
    from analysis_v2.mining.controllib import panel as make_panel
    reset_plugins()
    auto_discover(str(examples_dir))
    pv = make_panel(daily=synthetic_daily)
    f = run_plugin("ex_momentum_reversal_20d", pv)
    assert f is not None
    assert f.shape == (200, 30)
    # 反转因子：应该 NaN 在前 20+1=21 行
    assert f.iloc[:21].isna().all().all()
    # 其余行应该有值
    assert f.iloc[30:].notna().any().any()
    # 因子应该被 rank 到 [0, 1] 范围（每行）
    valid = f.dropna(how="all")
    sample_row = valid.iloc[50]
    assert sample_row.dropna().between(-1.0, 0.0).all()  # cs_rank [0,1] 取负后 [-1, 0]


def test_momentum_combo_runs(examples_dir, synthetic_daily):
    from analysis_v2.mining.plugin import auto_discover, run_plugin, reset_plugins
    from analysis_v2.mining.controllib import panel as make_panel
    reset_plugins()
    auto_discover(str(examples_dir))
    pv = make_panel(daily=synthetic_daily)
    f = run_plugin("ex_momentum_reversal_combo", pv, windows=(5, 10, 20))
    assert f is not None
    assert f.shape == (200, 30)


def test_quality_runs_with_financial(examples_dir, synthetic_with_financial):
    from analysis_v2.mining.plugin import auto_discover, run_plugin, reset_plugins
    from analysis_v2.mining.controllib import panel as make_panel
    reset_plugins()
    auto_discover(str(examples_dir))
    pv = make_panel(daily=synthetic_with_financial)
    f = run_plugin("ex_quality_combo", pv)
    assert f is not None
    assert f.shape[1] == 20
    valid = f.dropna(how="all")
    assert valid.notna().any().any()


def test_quality_returns_none_without_financial(examples_dir, synthetic_daily):
    from analysis_v2.mining.plugin import auto_discover, run_plugin, reset_plugins
    from analysis_v2.mining.controllib import panel as make_panel
    reset_plugins()
    auto_discover(str(examples_dir))
    pv = make_panel(daily=synthetic_daily)
    f = run_plugin("ex_quality_combo", pv)
    assert f is None


def test_xgboost_runs(examples_dir, synthetic_daily):
    from analysis_v2.mining.plugin import auto_discover, run_plugin, reset_plugins
    from analysis_v2.mining.controllib import panel as make_panel
    reset_plugins()
    auto_discover(str(examples_dir))
    pv = make_panel(daily=synthetic_daily)
    f = run_plugin("ex_xgb_short_term", pv, horizon=5)
    assert f is not None
    assert f.shape[1] == 30
    valid = f.dropna(how="all")
    assert len(valid) > 0


# ── 3. orchestrator 端到端 ─────────────────────────────────────────────


def test_orchestrator_runs_three_examples(examples_dir, synthetic_with_financial, temp_champions_dir):
    from analysis_v2.mining.plugin import auto_discover, reset_plugins
    from analysis_v2.mining.orchestrator import run_mining_pipeline

    reset_plugins()
    auto_discover(str(examples_dir))

    cfg = {
        "pipeline_type": "plugin",
        "data": synthetic_with_financial,
        "plugin_names": [
            "ex_momentum_reversal_20d",
            "ex_momentum_reversal_combo",
            "ex_quality_combo",
            "ex_xgb_short_term",
        ],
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
    assert len(runs) == 4

    statuses = [r["status"] for r in runs]
    print(f"  plugin statuses: {statuses}")

    mom = next(r for r in runs if r["name"] == "ex_momentum_reversal_20d")
    assert mom["status"] in ("registered", "rejected", "register_failed"), f"mom={mom}"
    xgb = next(r for r in runs if r["name"] == "ex_xgb_short_term")
    assert xgb["status"] in ("registered", "rejected", "register_failed"), f"xgb={xgb}"
    q = next(r for r in runs if r["name"] == "ex_quality_combo")
    assert q["status"] in ("registered", "rejected", "register_failed"), f"q={q}"


def test_orchestrator_quality_no_data(examples_dir, synthetic_daily, temp_champions_dir):
    from analysis_v2.mining.plugin import auto_discover, reset_plugins
    from analysis_v2.mining.orchestrator import run_mining_pipeline

    reset_plugins()
    auto_discover(str(examples_dir))

    cfg = {
        "pipeline_type": "plugin",
        "data": synthetic_daily,
        "plugin_names": ["ex_quality_combo"],
        "plugin_storage_path": temp_champions_dir,
        "return_horizon": 5,
        "min_abs_ic": 0.0,
        "min_ic_ir": -1e9,
        "min_pos_ratio": 0.0,
        "min_n_periods": 10,
    }
    result = run_mining_pipeline(cfg)
    runs = result["steps"]["runs"]
    assert runs[0]["status"] == "no_output"


# ── 4. Champion 写盘 ──────────────────────────────────────────────────


def test_champion_persisted_after_plugin_run(examples_dir, synthetic_with_financial, temp_champions_dir):
    from analysis_v2.mining.plugin import auto_discover, reset_plugins
    from analysis_v2.mining.orchestrator import run_mining_pipeline

    reset_plugins()
    auto_discover(str(examples_dir))

    cfg = {
        "pipeline_type": "plugin",
        "data": synthetic_with_financial,
        "plugin_names": ["ex_momentum_reversal_20d"],
        "plugin_storage_path": temp_champions_dir,
        "return_horizon": 5,
        "min_abs_ic": 0.0,
        "min_ic_ir": -1e9,
        "min_pos_ratio": 0.0,
        "min_n_periods": 10,
    }
    run_mining_pipeline(cfg)

    reg_file = Path(temp_champions_dir) / "champions_registry.json"
    assert reg_file.exists()
    data = json.loads(reg_file.read_text())
    names = {c["name"] for c in data["champions"]}
    assert "ex_momentum_reversal_20d" in names
    exprs = {c["expression"] for c in data["champions"]
             if c["name"] == "ex_momentum_reversal_20d"}
    assert "<plugin/" in list(exprs)[0]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
