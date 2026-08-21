"""持仓结构诊断八项（T10 §3.3）。

|诊断项|计算|数据来源|
|---|---|---|
|市值分层分布|按 mcap 分档 groupby 权重和|`metrics.calculate_market_cap_tier_weights`（T0，直接复用）|
|成分内外分布|成分掩码 groupby|`IndexWeights`（T5）|
|宽基桶权重拟合度|各桶权重比例与基准偏差的标准差|`IndexWeights.buckets`（T5）|
|行业分布与偏离|`MultiIndustry` groupby|T5|
|风格暴露时序|Bᵀa 逐日|T6 `RiskModel.exposures`|
|有效持仓数|权重 > 1‰ 的股票数|`metrics.calculate_effective_holdings`（T0，直接复用）|
|超额修复天数|超额净值回到前高所需交易日|`metrics.calculate_excess_recovery_days`（T0，直接复用）|
|超额月/周胜率|超额为正的期数占比|`metrics.calculate_excess_period_win_rate`（T0，直接复用）|

本模块只做编排（groupby / 复用 T0 函数），不重新实现 Provider 的 as-of
查询语义——`IndexWeights`/`MultiIndustry` 缺快照时抛 `ProviderDataMissing`，
本模块直接向上传播（不静默跳过、不用陈旧值顶替），调用方决定是否兜底。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast

import pandas as pd

from analysis_v2.backtesting.metrics import (
    calculate_effective_holdings,
    calculate_excess_period_win_rate,
    calculate_excess_recovery_days,
    calculate_market_cap_tier_weights,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from analysis_v2.factors.risk_model.model import RiskModel


class BenchmarkProviderLike(Protocol):
    """`IndexWeights` 的最小接口（`strategies/context.py::BenchmarkProvider`）。"""

    def weights(self, date: pd.Timestamp, index_code: str) -> pd.Series: ...

    def buckets(self, date: pd.Timestamp, index_code: str) -> pd.Series: ...


class IndustryProviderLike(Protocol):
    """`MultiIndustry` 的最小接口（`strategies/context.py::IndustryProvider`）。"""

    def at(self, date: pd.Timestamp, level: int) -> pd.Series: ...


@dataclass
class HoldingsDiagnostics:
    """持仓结构诊断八项的产出集合。"""

    market_cap_tiers: pd.DataFrame  # date x tier
    benchmark_membership: pd.DataFrame  # date x [in, out]
    broad_bucket_fit: pd.Series  # date -> 桶权重偏差标准差
    industry_distribution: (
        pd.DataFrame
    )  # 长表: date, industry, portfolio_weight, benchmark_weight, deviation
    style_exposure: pd.DataFrame  # date x style_factor（主动暴露 Bᵀa）
    effective_holdings: pd.Series  # date -> 有效持仓数
    excess_recovery_days: float
    excess_win_rate_monthly: float
    excess_win_rate_weekly: float


def benchmark_membership_distribution(
    weights: pd.DataFrame,
    benchmark: BenchmarkProviderLike,
    index_code: str,
) -> pd.DataFrame:
    """成分内外分布：逐日按基准成分掩码 groupby 组合权重（T10 §3.3）。"""
    rows: dict[pd.Timestamp, dict[str, float]] = {}
    for date in weights.index:
        members = set(benchmark.weights(date, index_code).index)
        w = weights.loc[date]
        in_w = float(w[w.index.isin(members)].sum())
        out_w = float(w[~w.index.isin(members)].sum())
        rows[date] = {"in": in_w, "out": out_w}
    return pd.DataFrame.from_dict(rows, orient="index")


def broad_bucket_fit(
    portfolio_weights: pd.DataFrame,
    benchmark: BenchmarkProviderLike,
    index_code: str,
) -> pd.Series:
    """宽基桶权重拟合度：各桶权重比例与基准偏差的标准差（T10 §3.3）。

    组合、基准各自在桶内的权重先归一化成比例（各自除以自身在有桶归属
    的名字上的权重和），再逐桶算 (组合比例 − 基准比例) 的标准差
    （population std，ddof=0）——完全复制基准的组合两个比例逐桶相等，
    标准差为 0。
    """
    out: dict[pd.Timestamp, float] = {}
    for date in portfolio_weights.index:
        buckets = benchmark.buckets(date, index_code)
        bench_w = benchmark.weights(date, index_code)

        pw = portfolio_weights.loc[date].reindex(buckets.index).fillna(0.0)
        bw = bench_w.reindex(buckets.index).fillna(0.0)

        port_bucket = pw.groupby(buckets).sum()
        bench_bucket = bw.groupby(buckets).sum()

        port_total = port_bucket.sum()
        bench_total = bench_bucket.sum()
        if port_total <= 0 or bench_total <= 0:
            continue

        labels = port_bucket.index.union(bench_bucket.index)
        port_pct = port_bucket.reindex(labels).fillna(0.0) / port_total
        bench_pct = bench_bucket.reindex(labels).fillna(0.0) / bench_total

        deviation = port_pct - bench_pct
        out[date] = float(deviation.std(ddof=0))
    return pd.Series(out)


def industry_distribution_deviation(
    portfolio_weights: pd.DataFrame,
    benchmark_weights: pd.DataFrame,
    industry: IndustryProviderLike,
    level: int = 1,
) -> pd.DataFrame:
    """行业分布与偏离：逐日按行业 groupby 组合/基准权重，算偏离（T10 §3.3）。

    Returns:
        长表，列为 [date, industry, portfolio_weight, benchmark_weight,
        deviation]（deviation = portfolio_weight − benchmark_weight）。
    """
    rows: list[dict[str, object]] = []
    for date in portfolio_weights.index:
        ind = industry.at(date, level)

        pw = portfolio_weights.loc[date].reindex(ind.index).fillna(0.0)
        bw = benchmark_weights.loc[date].reindex(ind.index).fillna(0.0)

        port_ind = pw.groupby(ind).sum()
        bench_ind = bw.groupby(ind).sum()
        labels = port_ind.index.union(bench_ind.index)
        port_ind = port_ind.reindex(labels).fillna(0.0)
        bench_ind = bench_ind.reindex(labels).fillna(0.0)

        rows.extend(
            {
                "date": date,
                "industry": name,
                "portfolio_weight": float(port_ind[name]),
                "benchmark_weight": float(bench_ind[name]),
                "deviation": float(port_ind[name] - bench_ind[name]),
            }
            for name in labels
        )
    return pd.DataFrame(rows)


def style_exposure_timeseries(
    active_weights: pd.DataFrame,
    risk_models: Mapping[pd.Timestamp, RiskModel],
    style_factors: Sequence[str],
) -> pd.DataFrame:
    """风格暴露时序：逐日 Bᵀa（a = 主动权重，B = `RiskModel.exposures`）（T10 §3.3）。"""
    rows: dict[pd.Timestamp, dict[str, float]] = {}
    for date in active_weights.index:
        if date not in risk_models:
            continue
        exp = risk_models[date].exposures.reindex(active_weights.columns).fillna(0.0)
        a = active_weights.loc[date]
        rows[date] = {
            name: float((a * exp[name]).sum())
            for name in style_factors
            if name in exp.columns
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def compute_holdings_diagnostics(
    portfolio_weights: pd.DataFrame,
    benchmark_weights: pd.DataFrame,
    market_cap: pd.DataFrame,
    portfolio_returns: pd.Series,
    benchmark_returns: pd.Series,
    benchmark_provider: BenchmarkProviderLike,
    industry_provider: IndustryProviderLike,
    risk_models: Mapping[pd.Timestamp, RiskModel],
    style_factors: Sequence[str],
    index_code: str = "csi300",
    industry_level: int = 1,
    tier_thresholds: tuple[float, ...] = (0.7, 0.9),
    tier_labels: tuple[str, ...] = ("small", "mid", "large"),
    effective_holdings_threshold: float = 0.001,
) -> HoldingsDiagnostics:
    """持仓结构诊断八项一次性产出（T10 §3.3）。"""
    active_weights = portfolio_weights.sub(benchmark_weights, fill_value=0.0)

    return HoldingsDiagnostics(
        market_cap_tiers=calculate_market_cap_tier_weights(
            portfolio_weights, market_cap, tiers=tier_thresholds, labels=tier_labels
        ),
        benchmark_membership=benchmark_membership_distribution(
            portfolio_weights, benchmark_provider, index_code
        ),
        broad_bucket_fit=broad_bucket_fit(
            portfolio_weights, benchmark_provider, index_code
        ),
        industry_distribution=industry_distribution_deviation(
            portfolio_weights, benchmark_weights, industry_provider, industry_level
        ),
        style_exposure=style_exposure_timeseries(
            active_weights, risk_models, style_factors
        ),
        effective_holdings=cast(
            "pd.Series",
            calculate_effective_holdings(
                portfolio_weights, threshold=effective_holdings_threshold
            ),
        ),
        excess_recovery_days=calculate_excess_recovery_days(
            portfolio_returns, benchmark_returns
        ),
        excess_win_rate_monthly=calculate_excess_period_win_rate(
            portfolio_returns, benchmark_returns, freq="ME"
        ),
        excess_win_rate_weekly=calculate_excess_period_win_rate(
            portfolio_returns, benchmark_returns, freq="W"
        ),
    )


__all__ = [
    "HoldingsDiagnostics",
    "benchmark_membership_distribution",
    "broad_bucket_fit",
    "compute_holdings_diagnostics",
    "industry_distribution_deviation",
    "style_exposure_timeseries",
]
