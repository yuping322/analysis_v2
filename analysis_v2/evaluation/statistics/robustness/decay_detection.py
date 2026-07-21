"""因子/策略衰减检测器 (Decay Detector)。

参考: AGENTS.md 中"因子衰减监控"
监控 IS baseline vs OOS 性能退化, 输出 green/yellow/red 预警。

阈值 (任一触发即升级预警):
- annual_return 退化 > 30% → yellow, > 50% → red
- sharpe 退化 > 30% → yellow, > 50% → red
- max_drawdown 恶化 > 30% (绝对值) → yellow, > 50% → red
- win_rate 退化 > 10pp → yellow, > 20pp → red
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, ClassVar

import numpy as np
import pandas as pd


class DecayLevel(str, Enum):
    GREEN = "green"
    YELLOW = "yellow"
    RED = "red"


@dataclass
class DecayResult:
    """衰减检测结果。"""

    factor_name: str
    level: DecayLevel
    metrics: dict[str, dict[str, float]]  # IS / OOS 各指标
    degradations: dict[str, float]  # 退化幅度 %
    triggered_rules: list[str]  # 触发的规则

    def summary(self) -> str:
        """单行摘要, 便于 logger 打印。"""
        rules = ", ".join(self.triggered_rules) or "none"
        return (
            f"[{self.level.value.upper()}] {self.factor_name}: "
            f"rules={rules}"
        )


class DecayDetector:
    """因子/策略衰减检测器。

    比较 IS (in-sample) 与 OOS (out-of-sample) 两段时期的表现,
    根据阈值矩阵输出 green/yellow/red 三级预警。
    """

    THRESHOLDS: ClassVar[dict[str, dict[str, float]]] = {
        "annual_return": {"yellow": 0.30, "red": 0.50},
        "sharpe": {"yellow": 0.30, "red": 0.50},
        "max_drawdown": {"yellow": 0.30, "red": 0.50},  # 绝对值退化
        "win_rate": {"yellow": 0.10, "red": 0.20},  # 百分点
    }

    TRADING_DAYS_PER_YEAR: ClassVar[int] = 244
    RISK_FREE_RATE: ClassVar[float] = 0.0

    # ------------------------------------------------------------------
    # 公开 API
    # ------------------------------------------------------------------
    def detect_factor_decay(
        self,
        factor_name: str,
        is_ic: pd.Series,
        oos_ic: pd.Series,
    ) -> DecayResult:
        """检测因子衰减: 基于 IC 序列。

        把 IC 序列视作 "策略日收益" 的代理, 复用 _compute_metrics。
        IC 的 win_rate 定义为 IC > 0 的比例。
        """
        is_metrics = self._compute_metrics(is_ic)
        oos_metrics = self._compute_metrics(oos_ic)
        level, degradations, rules = self._compare(is_metrics, oos_metrics)
        return DecayResult(
            factor_name=factor_name,
            level=level,
            metrics={"IS": is_metrics, "OOS": oos_metrics},
            degradations=degradations,
            triggered_rules=rules,
        )

    def detect_strategy_decay(
        self,
        strategy_name: str,
        is_returns: pd.Series,
        oos_returns: pd.Series,
    ) -> DecayResult:
        """检测策略衰减: 基于 daily returns。"""
        is_metrics = self._compute_metrics(is_returns)
        oos_metrics = self._compute_metrics(oos_returns)
        level, degradations, rules = self._compare(is_metrics, oos_metrics)
        return DecayResult(
            factor_name=strategy_name,
            level=level,
            metrics={"IS": is_metrics, "OOS": oos_metrics},
            degradations=degradations,
            triggered_rules=rules,
        )

    def batch_detect(
        self,
        results: dict[str, tuple[pd.Series, pd.Series]],
    ) -> pd.DataFrame:
        """批量检测, 输出 DataFrame。

        Args:
            results: {name: (is_series, oos_series)} 映射.
                序列可以是 IC (因子) 或 daily returns (策略).

        Returns:
            DataFrame, 每行一个 name, 列: level, annual_return_is, annual_return_oos,
            sharpe_is, sharpe_oos, max_dd_is, max_dd_oos, win_rate_is, win_rate_oos,
            以及每指标的退化幅度。
        """
        rows: list[dict[str, Any]] = []
        for name, (is_s, oos_s) in results.items():
            res = self.detect_strategy_decay(name, is_s, oos_s)
            row: dict[str, Any] = {
                "name": name,
                "level": res.level.value,
            }
            for metric in self.THRESHOLDS:
                row[f"{metric}_is"] = res.metrics["IS"].get(metric, np.nan)
                row[f"{metric}_oos"] = res.metrics["OOS"].get(metric, np.nan)
                row[f"{metric}_deg"] = res.degradations.get(metric, 0.0)
            row["triggered_rules"] = "|".join(res.triggered_rules)
            rows.append(row)
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # 内部计算
    # ------------------------------------------------------------------
    def _compute_metrics(self, returns: pd.Series) -> dict[str, float]:
        """计算 annual_return, sharpe, max_drawdown, win_rate。

        Args:
            returns: IC 序列 (因子) 或日收益序列 (策略).

        Returns:
            dict 包含 4 个关键指标. 如序列为空或全 NaN, 全部返回 nan.
        """
        s = pd.Series(returns).dropna()
        if s.empty:
            nan = float("nan")
            return {
                "annual_return": nan,
                "sharpe": nan,
                "max_drawdown": nan,
                "win_rate": nan,
            }

        n = len(s)
        days = max(n, 1)

        # annualized return: 复合到年
        cum = float((1.0 + s).prod()) - 1.0
        years = days / self.TRADING_DAYS_PER_YEAR
        if years > 0 and cum > -1.0:
            annual_return = (1.0 + cum) ** (1.0 / years) - 1.0
        else:
            annual_return = cum * (self.TRADING_DAYS_PER_YEAR / days)

        # sharpe: 年化 STD 下的 mean/std
        std = float(s.std(ddof=1))
        mean = float(s.mean())
        if std > 0:
            sharpe = (mean - self.RISK_FREE_RATE) / std * np.sqrt(
                self.TRADING_DAYS_PER_YEAR
            )
        else:
            sharpe = 0.0 if mean == 0.0 else float("nan")

        # max drawdown: 基于 cumulative curve
        curve = (1.0 + s).cumprod()
        running_max = curve.cummax()
        dd = curve / running_max - 1.0
        max_dd = float(dd.min())  # 负数, 越小越坏
        max_drawdown = abs(max_dd)  # 报告正值

        # win_rate: 正收益 / 总天数
        win_rate = float((s > 0).mean())

        return {
            "annual_return": float(annual_return),
            "sharpe": float(sharpe),
            "max_drawdown": float(max_drawdown),
            "win_rate": float(win_rate),
        }

    def _compare(
        self,
        is_m: dict[str, float],
        oos_m: dict[str, float],
    ) -> tuple[DecayLevel, dict[str, float], list[str]]:
        """比较 IS vs OOS, 输出 level + degradations + triggered rules。

        退化幅度定义:
            - annual_return / sharpe: (IS - OOS) / |IS|, 范围 [0, 1+] 越大越坏
            - max_drawdown: (OOS - IS) / IS, 因为 max_drawdown 是绝对值正数,
                OOS 回撤比 IS 大即退化.
            - win_rate: IS - OOS, 单位百分点 (直接相减, 不除)
        """
        degradations: dict[str, float] = {}
        rules: list[str] = []
        worst = DecayLevel.GREEN

        for metric in self.THRESHOLDS.keys():
            is_v = is_m.get(metric, np.nan)
            oos_v = oos_m.get(metric, np.nan)
            if np.isnan(is_v) or np.isnan(oos_v):
                continue

            if metric == "win_rate":
                deg = float(is_v - oos_v)  # 百分点
            elif metric == "max_drawdown":
                base = abs(is_v) if is_v != 0 else 0.0
                deg = float((oos_v - is_v) / base) if base > 0 else 0.0
                # base=0 时无法退化, 视作 0; OOS 更小则 deg 可能为负
            else:  # annual_return, sharpe
                base = abs(is_v)
                deg = float((is_v - oos_v) / base) if base > 0 else 0.0

            deg = max(deg, 0.0)  # 退化只看正向, 进步不升级预警
            degradations[metric] = deg

            level = self._classify(metric, deg)
            if level.value == "red":
                rules.append(f"{metric}={deg:.1%} > red threshold")
            elif level.value == "yellow":
                rules.append(f"{metric}={deg:.1%} > yellow threshold")

            worst = self._escalate(worst, level)

        return worst, degradations, rules

    def _classify(self, metric: str, degradation: float) -> DecayLevel:
        """根据指标的阈值矩阵判断单指标的 level。"""
        yellow = self.THRESHOLDS[metric]["yellow"]
        red = self.THRESHOLDS[metric]["red"]
        if degradation >= red:
            return DecayLevel.RED
        if degradation >= yellow:
            return DecayLevel.YELLOW
        return DecayLevel.GREEN

    @staticmethod
    def _escalate(a: DecayLevel, b: DecayLevel) -> DecayLevel:
        """取两个 level 中更严重的。"""
        order = {DecayLevel.GREEN: 0, DecayLevel.YELLOW: 1, DecayLevel.RED: 2}
        return a if order[a] >= order[b] else b
