"""Tests for the factor gauntlet pipeline (synthetic data, no data_cache)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.backtesting.factor_gauntlet import (
    VERDICT_ACCEPT_ADD,
    VERDICT_ACCEPT_REPLACE,
    VERDICT_BACKUP,
    VERDICT_PASSED,
    VERDICT_REDUNDANT,
    VERDICT_REJECT_WEAK_IC,
    GauntletThresholds,
    run_factor_gauntlet,
)

N_SYMBOLS = 60
SEED = 7


@pytest.fixture(scope="module")
def market():
    """3 年合成数据: 日收益面板 + 一个有真实预测力的因子 + 噪声因子."""
    rng = np.random.default_rng(SEED)
    dates = pd.bdate_range("2023-01-02", "2025-12-31")
    syms = [f"s{i:03d}" for i in range(N_SYMBOLS)]

    # 每只股票有一个缓慢变化的 alpha，收益 = alpha + 噪声
    alpha = (
        pd.DataFrame(
            rng.normal(0, 0.004, (len(dates), N_SYMBOLS)), index=dates, columns=syms
        )
        .rolling(20, min_periods=1)
        .mean()
    )
    noise = pd.DataFrame(
        rng.normal(0, 0.008, (len(dates), N_SYMBOLS)), index=dates, columns=syms
    )
    returns = alpha + noise

    # 好因子 = 对 alpha 的有噪观测（真实预测力，逐年稳定）
    good = alpha + pd.DataFrame(
        rng.normal(0, 0.0005, (len(dates), N_SYMBOLS)), index=dates, columns=syms
    )
    # 噪声因子 = 与收益无关
    junk = pd.DataFrame(
        rng.normal(0, 1, (len(dates), N_SYMBOLS)), index=dates, columns=syms
    )
    return {"returns": returns, "good": good, "junk": junk}


def test_good_factor_passes_gauntlet(market):
    report = run_factor_gauntlet(market["good"], market["returns"], factor_name="good")
    assert report.verdict == VERDICT_PASSED
    assert all(s.passed for s in report.stages)
    # 步骤 1-4 都应出现在报告中
    names = [s.name for s in report.stages]
    assert names == ["IC初筛", "逐年稳定", "Walk-Forward", "单因子回测"]


def test_junk_factor_rejected_at_ic(market):
    report = run_factor_gauntlet(market["junk"], market["returns"], factor_name="junk")
    assert report.verdict == VERDICT_REJECT_WEAK_IC
    assert len(report.stages) == 1  # stop_on_fail: 第一关就停


def test_inverted_factor_direction_flipped(market):
    report = run_factor_gauntlet(
        -market["good"], market["returns"], factor_name="inverted"
    )
    assert report.direction == -1
    assert report.verdict == VERDICT_PASSED


def test_redundant_candidate_detected(market):
    rng = np.random.default_rng(SEED + 1)
    # 基准组合里已有一个几乎一样的因子 → 冗余
    twin = market["good"] + rng.normal(0, 1e-5, market["good"].shape)
    report = run_factor_gauntlet(
        market["good"],
        market["returns"],
        factor_name="good",
        baseline_panels={"twin": twin},
        baseline_name="base",
    )
    assert report.verdict == VERDICT_REDUNDANT
    assert report.stages[-1].name == "冗余度"


def test_useful_candidate_vs_weak_baseline(market):
    # 基准组合只有弱因子（低幅度 alpha 观测 + 大噪声）→ 候选应改善组合
    rng = np.random.default_rng(SEED + 2)
    weak = 0.1 * market["good"] + pd.DataFrame(
        rng.normal(0, 0.01, market["good"].shape),
        index=market["good"].index,
        columns=market["good"].columns,
    )
    report = run_factor_gauntlet(
        market["good"],
        market["returns"],
        factor_name="good",
        baseline_panels={"weak": weak},
        baseline_name="base",
    )
    assert report.verdict in (
        VERDICT_ACCEPT_REPLACE,
        VERDICT_ACCEPT_ADD,
        VERDICT_BACKUP,
    )
    # 冗余度必须通过（弱因子与好因子的 IC 相关性受噪声稀释）
    redundancy = next(s for s in report.stages if s.name == "冗余度")
    assert redundancy.passed
    # 组合对比阶段有完整指标
    comp = next(s for s in report.stages if s.name == "组合对比")
    assert "base_sharpe" in comp.metrics
    assert "ic_gain" in comp.metrics


def test_report_serialization(market):
    report = run_factor_gauntlet(market["good"], market["returns"], factor_name="good")
    d = report.to_dict()
    assert d["verdict"] == VERDICT_PASSED
    assert d["stages"][0]["metrics"]["ic_mean"] > 0
    md = report.to_markdown()
    assert "IC初筛" in md
    assert "good" in md


def test_thresholds_override(market):
    # 阈值拉高到不可能达到 → 好因子也会被拒
    th = GauntletThresholds(ic_min=0.99)
    report = run_factor_gauntlet(
        market["good"], market["returns"], factor_name="good", thresholds=th
    )
    assert report.verdict == VERDICT_REJECT_WEAK_IC


def test_insufficient_data_rejected():
    dates = pd.bdate_range("2025-01-01", periods=10)
    panel = pd.DataFrame(1.0, index=dates, columns=["a", "b"])
    report = run_factor_gauntlet(panel, panel * 0.01)
    assert not report.stages[0].passed
    assert report.stages[0].name == "数据对齐"
