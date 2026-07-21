"""组合压力测试 (Stress Test Engine)。

4个历史压力场景:
- 2015 股灾 (2015-06 to 2015-09)
- 2016 熔断 (2016-01)
- 2020 新冠 (2020-02 to 2020-03)
- 2022 下跌 (2022-01 to 2022-04)

输入策略的日收益序列, 输出每个场景的表现:
- 区间累计收益
- 最大回撤
- Sharpe
- 与基准的 beta
- 跑赢基准比例
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

STRESS_SCENARIOS: dict[str, tuple[str, str]] = {
    "2015_stock_crash": ("2015-06-15", "2015-09-15"),
    "2016_circuit_breaker": ("2016-01-04", "2016-01-31"),
    "2020_covid_crash": ("2020-02-20", "2020-03-31"),
    "2022_bear_market": ("2022-01-04", "2022-04-30"),
    "2018_bear": ("2018-01-29", "2019-01-03"),
}


@dataclass
class ScenarioResult:
    """单场景压测结果。"""

    name: str
    start: str
    end: str
    cum_return: float
    max_drawdown: float
    sharpe: float
    beta_to_benchmark: float
    outperform_ratio: float  # 跑赢基准天数占比
    n_days: int = 0

    def to_row(self) -> dict[str, Any]:
        return {
            "scenario": self.name,
            "start": self.start,
            "end": self.end,
            "n_days": self.n_days,
            "cum_return": self.cum_return,
            "max_drawdown": self.max_drawdown,
            "sharpe": self.sharpe,
            "beta_to_benchmark": self.beta_to_benchmark,
            "outperform_ratio": self.outperform_ratio,
        }


class StressTestEngine:
    """组合压力测试引擎。

    输入策略的日收益序列, 输出每个场景的区间表现。
    若不指定基准, beta 与 outperform_ratio 都为 nan。
    """

    TRADING_DAYS_PER_YEAR: int = 244
    RISK_FREE_RATE: float = 0.0

    def __init__(self, benchmark_returns: pd.Series | None = None) -> None:
        self.benchmark: pd.Series | None = (
            pd.Series(benchmark_returns).dropna()
            if benchmark_returns is not None
            else None
        )
        if self.benchmark is not None and not isinstance(
            self.benchmark.index, pd.DatetimeIndex
        ):
            self.benchmark.index = pd.to_datetime(self.benchmark.index)

    # ------------------------------------------------------------------
    # 单场景 / 全场景
    # ------------------------------------------------------------------
    def run_scenario(
        self,
        strategy_returns: pd.Series,
        scenario_name: str,
    ) -> ScenarioResult:
        """运行单个压测场景。

        Args:
            strategy_returns: 全时期日收益序列 (index 为日期).
            scenario_name: STRESS_SCENARIOS 中的 key.

        Returns:
            ScenarioResult: 区间累计收益 / max_dd / sharpe / beta / outperform.
        """
        if scenario_name not in STRESS_SCENARIOS:
            valid = list(STRESS_SCENARIOS)
            msg = "unknown scenario: " + scenario_name + ". valid: " + repr(valid)
            raise KeyError(msg)
        start, end = STRESS_SCENARIOS[scenario_name]

        s = pd.Series(strategy_returns).copy()
        s.index = pd.to_datetime(s.index)
        window = s.loc[start:end].dropna()

        if window.empty:
            return ScenarioResult(
                name=scenario_name,
                start=start,
                end=end,
                cum_return=float("nan"),
                max_drawdown=float("nan"),
                sharpe=float("nan"),
                beta_to_benchmark=float("nan"),
                outperform_ratio=float("nan"),
                n_days=0,
            )

        cum_return = float((1.0 + window).prod() - 1.0)
        max_dd = self._max_drawdown(window)
        sharpe = self._sharpe(window)

        bench_window: pd.Series | None = None
        if self.benchmark is not None:
            bench_window = self.benchmark.reindex(window.index).dropna()

        beta, outperform = self._benchmark_stats(window, bench_window)

        return ScenarioResult(
            name=scenario_name,
            start=start,
            end=end,
            cum_return=cum_return,
            max_drawdown=max_dd,
            sharpe=sharpe,
            beta_to_benchmark=beta,
            outperform_ratio=outperform,
            n_days=len(window),
        )

    def run_all_scenarios(
        self, strategy_returns: pd.Series
    ) -> dict[str, ScenarioResult]:
        """运行所有压测场景。"""
        return {
            name: self.run_scenario(strategy_returns, name)
            for name in STRESS_SCENARIOS
        }

    def report(self, results: dict[str, ScenarioResult]) -> str:
        """生成 markdown 报告。"""
        lines = [
            "# 组合压力测试报告",
            "",
            "| 场景 | 起止 | 天数 | 累计收益 | 最大回撤 | Sharpe | Beta | 跑赢基准比例 |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for name, r in results.items():
            period = f"{r.start} ~ {r.end}"
            beta_str = (
                f"{r.beta_to_benchmark:.2f}"
                if not np.isnan(r.beta_to_benchmark)
                else "N/A"
            )
            out_str = (
                f"{r.outperform_ratio:.1%}"
                if not np.isnan(r.outperform_ratio)
                else "N/A"
            )
            lines.append(
                f"| {name} | {period} | {r.n_days} | "
                f"{r.cum_return:+.2%} | {r.max_drawdown:.2%} | "
                f"{r.sharpe:.2f} | {beta_str} | {out_str} |"
            )
        worst = max(
            results.values(),
            key=lambda x: x.max_drawdown if not np.isnan(x.max_drawdown) else -1.0,
        )
        lines.append("")
        lines.append(
            f"**最严重场景**: {worst.name}  "
            f"(max_dd={worst.max_drawdown:.2%}, cum={worst.cum_return:+.2%})"
        )
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # 内部指标计算
    # ------------------------------------------------------------------
    def _max_drawdown(self, returns: pd.Series) -> float:
        """区间内最大回撤绝对值 (正值)."""
        curve = (1.0 + returns).cumprod()
        running_max = curve.cummax()
        dd = curve / running_max - 1.0
        return abs(float(dd.min()))

    def _sharpe(self, returns: pd.Series) -> float:
        """年化 Sharpe。"""
        std = float(returns.std(ddof=1))
        mean = float(returns.mean())
        if std <= 0:
            return 0.0 if mean == 0.0 else float("nan")
        return (mean - self.RISK_FREE_RATE) / std * np.sqrt(
            self.TRADING_DAYS_PER_YEAR
        )

    def _benchmark_stats(
        self,
        strategy: pd.Series,
        bench: pd.Series | None,
    ) -> tuple[float, float]:
        """计算 beta + outperform_ratio."""
        if bench is None or bench.empty:
            return float("nan"), float("nan")

        # 按共同交易日对齐
        aligned = pd.concat(
            [strategy.rename("s"), bench.rename("b")],
            axis=1,
            join="inner",
        ).dropna()
        if aligned.empty or len(aligned) < 2:
            return float("nan"), float("nan")

        s = aligned["s"]
        b = aligned["b"]

        var_b = float(b.var(ddof=1))
        beta = float(s.cov(b) / var_b) if var_b > 0 else float("nan")
        # outperform: 同一天策略收益 > 基准收益
        outperform = float((s > b).mean())
        return beta, outperform
