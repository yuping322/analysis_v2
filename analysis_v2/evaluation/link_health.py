"""三层链路健康度定位 — 当策略回撤 / IC 衰减时，定位是 data / factor / strategy 哪一层坏了。

公开 API:
    data_health(panel, expected_start, expected_end) -> LayerHealth
    factor_health(factor_panel, returns_panel) -> LayerHealth
    strategy_health(returns_panel, benchmark=None) -> LayerHealth
    diagnose_pipeline(data, factors, strategy) -> dict

每层返回:
    score: 0.0 (坏) - 1.0 (健康)
    issues: [(severity, message), ...]
    details: 原始指标 (供调试)

根因推断逻辑 (diagnose_pipeline):
    - data.score < 0.5            -> root_cause = "data"
    - data >= 0.5 and factor < 0.5 -> root_cause = "factor"
    - data/factor 都健康, strategy < 0.5 -> root_cause = "strategy"
    - 都健康                          -> root_cause = "unknown" (查其它)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Mapping

Severity = Literal["info", "warning", "critical"]


@dataclass
class LayerHealth:
    """单层健康度结果。"""

    name: str
    score: float  # 0.0-1.0
    issues: list[tuple[Severity, str]] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def is_healthy(self) -> bool:
        return self.score >= 0.7

    @property
    def has_critical(self) -> bool:
        return any(s == "critical" for s, _ in self.issues)


# ── Data 层 ────────────────────────────────────────────────────────────


def data_health(  # noqa: PLR0913 — 多个阈值参数需要分别调
    panel: pd.DataFrame,
    expected_start: str | pd.Timestamp,
    expected_end: str | pd.Timestamp,
    nan_critical: float = 0.30,
    nan_warning: float = 0.10,
    coverage_warning: float = 0.85,
) -> LayerHealth:
    """检查数据层健康: NaN 比例 + 时间区间覆盖。

    Args:
        panel: DataFrame(date x symbol)
        expected_start / expected_end: 期望起止日期
        nan_critical / nan_warning: NaN 比例阈值 (>= critical 报警)
        coverage_warning: 实际日期/期望日期比例阈值
    """
    issues: list[tuple[Severity, str]] = []
    details: dict[str, Any] = {}

    if panel.empty:
        return LayerHealth(
            "data", 0.0, [("critical", "panel is empty")], {"shape": (0, 0)}
        )

    # NaN 比例
    nan_ratio = float(panel.isna().to_numpy().mean())
    details["nan_ratio"] = nan_ratio
    if nan_ratio >= nan_critical:
        issues.append(("critical", f"NaN ratio {nan_ratio:.1%} >= {nan_critical:.0%}"))
    elif nan_ratio >= nan_warning:
        issues.append(("warning", f"NaN ratio {nan_ratio:.1%} >= {nan_warning:.0%}"))

    # 日期覆盖
    try:
        actual_start = pd.Timestamp(panel.index.min())
        actual_end = pd.Timestamp(panel.index.max())
        exp_start = pd.Timestamp(expected_start)
        exp_end = pd.Timestamp(expected_end)
        expected_days = max((exp_end - exp_start).days, 1)
        covered_days = max((actual_end - actual_start).days, 1)
        coverage = min(covered_days / expected_days, 1.0)
        details["coverage"] = coverage
        details["actual_range"] = (str(actual_start.date()), str(actual_end.date()))
        if coverage < coverage_warning:
            issues.append(
                (
                    "warning",
                    f"coverage {coverage:.1%} < {coverage_warning:.0%}",
                )
            )
    except Exception as e:  # pragma: no cover — 索引不可解析
        issues.append(("warning", f"index parsing failed: {e}"))

    # 综合打分: 70% NaN + 30% 覆盖
    score = max(0.0, 1.0 - nan_ratio * 2.0) * 0.7 + coverage * 0.3
    score = float(min(max(score, 0.0), 1.0))

    return LayerHealth("data", score, issues, details)


# ── Factor 层 ──────────────────────────────────────────────────────────


def factor_health(
    factor_panel: pd.DataFrame,
    returns_panel: pd.DataFrame,
    ic_warning: float = 0.02,
    ic_critical: float = 0.005,
    coverage_warning: float = 0.60,
) -> LayerHealth:
    """检查因子层健康: IC 强度 + 覆盖率 + IC 时间稳定性。

    IC 用截面 Spearman 计算 (按日), 取近 60 日均值。
    """
    issues: list[tuple[Severity, str]] = []
    details: dict[str, Any] = {}

    if factor_panel.empty or returns_panel.empty:
        return LayerHealth(
            "factor",
            0.0,
            [("critical", "empty panel")],
            {"factor_shape": factor_panel.shape, "returns_shape": returns_panel.shape},
        )

    common_dates = factor_panel.index.intersection(returns_panel.index)
    common_symbols = factor_panel.columns.intersection(returns_panel.columns)
    if len(common_dates) == 0 or len(common_symbols) == 0:
        return LayerHealth(
            "factor",
            0.0,
            [("critical", "no overlap with returns panel")],
        )

    f = factor_panel.loc[common_dates, common_symbols]
    r = returns_panel.loc[common_dates, common_symbols]

    coverage = float((~f.isna()).to_numpy().mean())
    details["coverage"] = coverage
    if coverage < coverage_warning:
        issues.append(
            (
                "warning",
                f"factor coverage {coverage:.1%} < {coverage_warning:.0%}",
            )
        )

    ic_series = _compute_ic_series(f, r, lookback=60)

    if not ic_series:
        return LayerHealth(
            "factor",
            0.0,
            [("critical", "IC not computable (insufficient valid dates)")],
            details,
        )

    ic_mean = float(np.mean(ic_series))
    ic_std = float(np.std(ic_series))
    ic_ir = ic_mean / ic_std if ic_std > 1e-9 else 0.0
    details["ic_mean"] = ic_mean
    details["ic_std"] = ic_std
    details["ic_ir"] = ic_ir
    details["n_ic_days"] = len(ic_series)

    if abs(ic_mean) < abs(ic_critical):
        issues.append(
            ("critical", f"IC mean {ic_mean:.4f} (abs < {abs(ic_critical):.4f})")
        )
    elif abs(ic_mean) < abs(ic_warning):
        issues.append(
            ("warning", f"IC mean {ic_mean:.4f} (abs < {abs(ic_warning):.4f})")
        )
    if ic_ir < 0.3:
        issues.append(("warning", f"IC IR {ic_ir:.2f} < 0.3 (high noise vs signal)"))

    # 打分: 40% coverage + 40% IC strength + 20% IC stability
    ic_strength = min(abs(ic_mean) / 0.05, 1.0)  # |IC|=0.05 算满
    ic_stability = min(ic_ir / 0.5, 1.0)  # IR=0.5 算满
    score = coverage * 0.4 + ic_strength * 0.4 + ic_stability * 0.2
    score = float(min(max(score, 0.0), 1.0))

    return LayerHealth("factor", score, issues, details)


def _compute_ic_series(
    f: pd.DataFrame, r: pd.DataFrame, lookback: int = 60
) -> list[float]:
    """按日截面 Spearman IC, 返回近 lookback 日的非 NaN 序列。"""
    ic_series: list[float] = []
    for date in f.index[-lookback:]:
        s_f = f.loc[date].dropna()
        s_r = r.loc[date].loc[s_f.index].dropna()
        if len(s_f) < 10:
            continue
        s_f = s_f.loc[s_r.index]
        ic = s_f.corr(s_r, method="spearman")
        if pd.notna(ic):
            ic_series.append(float(ic))
    return ic_series


# ── Strategy 层 ────────────────────────────────────────────────────────


def strategy_health(  # noqa: PLR0913 — 多个阈值参数需要分别调
    returns: pd.Series,
    benchmark: pd.Series | None = None,
    sharpe_warning: float = 0.5,
    sharpe_critical: float = 0.0,
    drawdown_warning: float = 0.15,
    drawdown_critical: float = 0.30,
) -> LayerHealth:
    """检查策略层健康: 年化 Sharpe + 最大回撤 + IC 稳定性 (如有 benchmark 对比)。

    Args:
        returns: 策略日收益序列
        benchmark: 基准收益序列 (可选), 用于算超额
    """
    issues: list[tuple[Severity, str]] = []
    details: dict[str, Any] = {}

    if returns.empty:
        return LayerHealth("strategy", 0.0, [("critical", "empty returns")])

    # 年化 Sharpe (假设 252 个交易日)
    clean = returns.dropna()
    if len(clean) < 20:
        return LayerHealth(
            "strategy", 0.0, [("critical", "too few return observations")]
        )
    ann_ret = float(clean.mean() * 252)
    ann_vol = float(clean.std(ddof=1) * np.sqrt(252))
    sharpe = ann_ret / ann_vol if ann_vol > 1e-9 else 0.0
    details["annualized_return"] = ann_ret
    details["annualized_vol"] = ann_vol
    details["sharpe"] = sharpe
    details["n_obs"] = len(clean)

    # 最大回撤
    cum = (1 + clean).cumprod()
    rolling_max = cum.cummax()
    drawdown = cum / rolling_max - 1.0
    max_dd = float(drawdown.min())
    details["max_drawdown"] = max_dd

    if sharpe < sharpe_critical:
        issues.append(("critical", f"Sharpe {sharpe:.2f} <= {sharpe_critical:.2f}"))
    elif sharpe < sharpe_warning:
        issues.append(("warning", f"Sharpe {sharpe:.2f} < {sharpe_warning:.2f}"))
    if max_dd <= -drawdown_critical:
        issues.append(
            ("critical", f"max drawdown {max_dd:.1%} <= -{drawdown_critical:.0%}")
        )
    elif max_dd <= -drawdown_warning:
        issues.append(
            ("warning", f"max drawdown {max_dd:.1%} <= -{drawdown_warning:.0%}")
        )

    # 打分: 50% Sharpe + 50% 反向 drawdown
    sharpe_score = min(max(sharpe / 1.0, 0.0), 1.0)  # Sharpe=1 算满
    dd_score = min(max(1.0 + max_dd, 0.0), 1.0)  # 0 回撤满分, -100% 零分
    score = sharpe_score * 0.5 + dd_score * 0.5
    score = float(min(max(score, 0.0), 1.0))

    if benchmark is not None:
        excess = clean - benchmark.reindex(clean.index).fillna(0)
        excess_sharpe = (
            float(excess.mean() / excess.std(ddof=1) * np.sqrt(252))
            if excess.std(ddof=1) > 1e-9
            else 0.0
        )
        details["excess_sharpe"] = excess_sharpe

    return LayerHealth("strategy", score, issues, details)


# ── 编排: 三层诊断 + 根因推断 ─────────────────────────────────────────


def diagnose_pipeline(
    data: LayerHealth,
    factors: Mapping[str, LayerHealth] | None = None,
    strategy: LayerHealth | None = None,
) -> dict[str, Any]:
    """汇总三层健康度, 推断根因。

    Returns:
        {
          "data": LayerHealth,
          "factors": {name: LayerHealth, ...},
          "strategy": LayerHealth | None,
          "root_cause": "data" | "factor" | "strategy" | "unknown",
          "summary_score": float,
          "recommendation": str,
        }
    """
    factors = factors or {}
    layers_list: list[LayerHealth] = [data]
    if strategy is not None:
        layers_list.append(strategy)

    summary_score = (
        float(np.mean([x.score for x in layers_list])) if layers_list else 0.0
    )

    # 根因推断
    root_cause: Literal["data", "factor", "strategy", "unknown"]
    recommendation: str
    if data.score < 0.5:
        root_cause = "data"
        recommendation = (
            "先查 data 层: 看哪些表 NaN 比例/时间覆盖异常, 跑 data sync backfill"
        )
    elif factors and min(f.score for f in factors.values()) < 0.5:
        worst = min(factors.values(), key=lambda x: x.score)
        root_cause = "factor"
        recommendation = (
            f"data 正常, 但因子层不健康 (worst: {worst.score:.2f}). "
            "查 IC 衰减 / 覆盖率, 考虑重新计算或弃用"
        )
    elif strategy is not None and strategy.score < 0.5:
        root_cause = "strategy"
        recommendation = (
            "data + factor 都健康, 策略层自身出问题. "
            "查调仓逻辑 / 约束 / 上线后市场 regime 切换"
        )
    else:
        root_cause = "unknown"
        recommendation = "三层都健康, 查其它维度 (回测假设 / 交易成本 / 流动性)"

    return {
        "data": data,
        "factors": dict(factors),
        "strategy": strategy,
        "root_cause": root_cause,
        "summary_score": summary_score,
        "recommendation": recommendation,
    }


__all__ = [
    "LayerHealth",
    "data_health",
    "diagnose_pipeline",
    "factor_health",
    "strategy_health",
]
