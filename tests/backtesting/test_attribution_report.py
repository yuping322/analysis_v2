"""Tests for the T10 归因链 + 持仓结构诊断报表生成
(``docs/plans/backend_tasks/T10_attribution.md`` §3.4)。

判据 6：报表落 `TEMP_REPORTS_DIR`（不硬编码路径），本测试用 `output_dir`
覆盖参数指向 `tmp_path`（不写真实 `TEMP_REPORTS_DIR`/项目目录），同时用
一条独立测试断言"不传 `output_dir` 时确实落在 `TEMP_REPORTS_DIR` 常量
之下"，覆盖默认路径行为。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.backtesting.attribution import (
    decompose_excess_period,
    link_multi_period_attribution,
)
from analysis_v2.backtesting.attribution_report import (
    generate_multi_period_attribution_report,
)
from analysis_v2.backtesting.holdings_diagnostics import HoldingsDiagnostics


def _sample_multi_period():
    symbols = [f"S{i}" for i in range(5)]
    dates = pd.date_range("2026-05-04", periods=6, freq="B")
    style_factors = ["value"]
    industry_factors = ["ind_1"]
    exposures = pd.DataFrame(
        {"value": [1.0, -1.0, 0.5, 0.0, -0.5], "ind_1": [1.0, 0.0, 1.0, 0.0, 1.0]},
        index=symbols,
    )
    rng = np.random.default_rng(9)
    periods = []
    for d in dates:
        factor_return = pd.Series(
            {"value": rng.normal(0, 0.01), "ind_1": rng.normal(0, 0.01)}
        )
        specific = pd.Series(rng.normal(0, 0.01, len(symbols)), index=symbols)
        stock_return = (
            exposures.to_numpy() @ factor_return.to_numpy() + specific.to_numpy()
        )
        stock_return = pd.Series(stock_return, index=symbols)
        pw = pd.Series(rng.dirichlet(np.ones(len(symbols))), index=symbols)
        bw = pd.Series(rng.dirichlet(np.ones(len(symbols))), index=symbols)
        periods.append(
            decompose_excess_period(
                date=d,
                portfolio_weight=pw,
                benchmark_weight=bw,
                stock_return=stock_return,
                exposures=exposures,
                factor_return=factor_return,
                style_factors=style_factors,
                industry_factors=industry_factors,
                cost=0.0005,
            )
        )
    return link_multi_period_attribution(periods)


def _sample_diagnostics():
    dates = pd.date_range("2026-05-04", periods=6, freq="B")
    tiers = pd.DataFrame({"small": 0.2, "mid": 0.3, "large": 0.5}, index=dates)
    membership = pd.DataFrame({"in": 0.8, "out": 0.2}, index=dates)
    bucket_fit = pd.Series(0.05, index=dates)
    industry = pd.DataFrame(
        {
            "date": list(dates) * 2,
            "industry": ["ind_1"] * len(dates) + ["ind_2"] * len(dates),
            "portfolio_weight": [0.6] * len(dates) + [0.4] * len(dates),
            "benchmark_weight": [0.5] * len(dates) + [0.5] * len(dates),
            "deviation": [0.1] * len(dates) + [-0.1] * len(dates),
        }
    )
    style_exposure = pd.DataFrame({"value": 0.1}, index=dates)
    effective_holdings = pd.Series(25.0, index=dates)
    return HoldingsDiagnostics(
        market_cap_tiers=tiers,
        benchmark_membership=membership,
        broad_bucket_fit=bucket_fit,
        industry_distribution=industry,
        style_exposure=style_exposure,
        effective_holdings=effective_holdings,
        excess_recovery_days=3.0,
        excess_win_rate_monthly=0.6,
        excess_win_rate_weekly=0.55,
    )


def test_report_written_to_explicit_output_dir(tmp_path):
    multi_period = _sample_multi_period()
    diagnostics = _sample_diagnostics()

    path = generate_multi_period_attribution_report(
        multi_period, diagnostics, output_dir=tmp_path
    )

    assert path.exists()
    assert path.parent == tmp_path
    text = path.read_text(encoding="utf-8")
    assert "归因恒等式" in text
    assert "Pure Alpha" in text
    assert "Carino" in text
    assert f"{multi_period.identity_error:.3e}" in text
    assert "持仓结构诊断八项" in text


def test_report_defaults_to_temp_reports_dir():
    from analysis_v2.core.config import TEMP_REPORTS_DIR

    multi_period = _sample_multi_period()
    diagnostics = _sample_diagnostics()

    path = generate_multi_period_attribution_report(multi_period, diagnostics)
    try:
        assert TEMP_REPORTS_DIR.resolve() in path.resolve().parents
        assert path.exists()
    finally:
        path.unlink(missing_ok=True)


def test_report_handles_empty_periods(tmp_path):
    empty = link_multi_period_attribution([])
    diagnostics = _sample_diagnostics()
    path = generate_multi_period_attribution_report(
        empty, diagnostics, output_dir=tmp_path, filename="empty.md"
    )
    text = path.read_text(encoding="utf-8")
    assert "0.000e+00" in text or "nan" in text.lower() or "N/A" in text
