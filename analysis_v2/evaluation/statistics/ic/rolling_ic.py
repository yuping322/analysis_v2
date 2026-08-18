"""滚动窗口 IC 测试 — 评估因子在不同时间窗口的预测能力衰减。

用法：
    from analysis_v2.evaluation.statistics.ic.rolling_ic import RollingICTest

    test = RollingICTest(train_window=60, step=20)
    result = test.run(factor_panel, returns_panel)
    # result: {mean_ic, ic_decay, sharpe, n_windows, ...}
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.core.ic_core import cross_sectional_ic

logger = logging.getLogger(__name__)


@dataclass
class RollingICResult:
    window_results: list[dict[str, Any]] = field(default_factory=list)
    mean_ic: float = 0.0
    ic_std: float = 0.0
    ic_ir: float = 0.0
    ic_decay: float = 0.0
    last_window_sharpe: float = 0.0
    avg_oos_sharpe: float = 0.0
    sharpe_std: float = 0.0
    n_windows: int = 0


class RollingICTest:
    """滚动窗口 IC 测试：每个窗口，用训练期构建多因子组合→测试期验证。

    Args:
        train_window: 训练窗口长度（天），默认 60
        test_window: 测试窗口长度（天），默认 20
        step: 滚动步长（天），默认 20（不重叠）
        min_train: 最小训练天数，低于此跳过
    """

    def __init__(
        self,
        train_window: int = 60,
        test_window: int = 20,
        step: int = 20,
        min_train: int = 30,
    ):
        self.train_window = train_window
        self.test_window = test_window
        self.step = step
        self.min_train = min_train

    def run(
        self,
        panels: dict[str, pd.DataFrame],
        returns: pd.DataFrame,
    ) -> RollingICResult:
        """运行滚动 IC 测试。

        Args:
            panels: {name: date×symbol} 因子面板 dict
            returns: date×symbol 日收益率面板
        """
        common_names = [k for k, v in panels.items() if v is not None and not v.empty]
        if len(common_names) < 2:
            logger.warning("不足 2 个因子，跳过滚动测试")
            return RollingICResult()

        all_dates = sorted(
            set.union(*[set(panels[n].index) for n in common_names])
            & set(returns.index)
        )
        if len(all_dates) < self.train_window + self.test_window:
            logger.warning("总天数 %d 不足训练+测试", len(all_dates))
            return RollingICResult()

        window_results: list[dict[str, Any]] = []
        oos_sharpes: list[float] = []

        for start_idx in range(0, len(all_dates) - self.train_window, self.step):
            train_end = start_idx + self.train_window
            test_end = min(train_end + self.test_window, len(all_dates))

            train_dates = all_dates[start_idx:train_end]
            test_dates = all_dates[train_end:test_end]

            if len(test_dates) < 5:
                continue

            # ── 训练期：计算每个因子 IC，等权组合
            train_returns = returns.reindex(index=train_dates)
            ic_series = {}
            for name in common_names:
                p = panels[name].reindex(index=train_dates)
                ic = cross_sectional_ic(p, train_returns, min_stocks=30).dropna()
                if len(ic) >= self.min_train:
                    ic_series[name] = ic.mean()

            if len(ic_series) < 2:
                continue

            # 等权多因子组合（测试期）
            test_returns = returns.reindex(index=test_dates)
            combined = pd.DataFrame(0.0, index=test_dates, columns=returns.columns)
            count = pd.DataFrame(0, index=test_dates, columns=returns.columns)
            for name in common_names:
                p = panels[name].reindex(index=test_dates, columns=returns.columns)
                p_ranked = p.rank(axis=1, pct=True)
                combined += p_ranked.fillna(0)
                count += (~p_ranked.isna()).astype(int)

            combined = combined / count.replace(0, float("nan"))
            combined = combined.rank(axis=1, pct=True)

            # 下一个交易日的 long-short 收益
            next_returns = test_returns.shift(-1)
            long_short_daily = []
            for i in range(len(test_dates) - 1):
                dt = test_dates[i]
                f = combined.loc[dt].dropna()
                r = next_returns.loc[dt].dropna()
                both = f.index.intersection(r.index)
                if len(both) < 100:
                    continue
                fc, rc = f.loc[both], r.loc[both]
                n = max(1, int(len(fc) * 0.2))
                top = fc.nlargest(n).index
                bottom = fc.nsmallest(n).index
                long_short_daily.append(
                    float(rc.loc[top].mean() - rc.loc[bottom].mean())
                )

            if len(long_short_daily) < 3:
                continue

            ls_arr = np.array(long_short_daily)
            ls_sharpe = (
                float(ls_arr.mean() / ls_arr.std() * np.sqrt(252))
                if ls_arr.std() > 0
                else 0.0
            )
            oos_sharpes.append(ls_sharpe)

            window_results.append(
                {
                    "window": len(window_results) + 1,
                    "train_start": train_dates[0].strftime("%Y-%m-%d")
                    if hasattr(train_dates[0], "strftime")
                    else str(train_dates[0]),
                    "train_end": train_dates[-1].strftime("%Y-%m-%d")
                    if hasattr(train_dates[-1], "strftime")
                    else str(train_dates[-1]),
                    "test_start": test_dates[0].strftime("%Y-%m-%d")
                    if hasattr(test_dates[0], "strftime")
                    else str(test_dates[0]),
                    "test_end": test_dates[-1].strftime("%Y-%m-%d")
                    if hasattr(test_dates[-1], "strftime")
                    else str(test_dates[-1]),
                    "n_train": self.train_window,
                    "n_test": len(test_dates),
                    "oos_sharpe": round(ls_sharpe, 4),
                    "n_ls_days": len(long_short_daily),
                }
            )

        if not oos_sharpes:
            return RollingICResult()

        oos_arr = np.array(oos_sharpes)
        return RollingICResult(
            window_results=window_results,
            mean_ic=float(np.mean(oos_sharpes)),
            ic_std=float(np.std(oos_sharpes)),
            ic_ir=float(
                np.mean(oos_sharpes) / np.std(oos_sharpes) * np.sqrt(len(oos_sharpes))
            )
            if np.std(oos_sharpes) > 0
            else 0.0,
            ic_decay=float(oos_arr[-1] - oos_arr[0]) if len(oos_sharpes) >= 2 else 0.0,
            last_window_sharpe=float(oos_sharpes[-1]),
            avg_oos_sharpe=float(np.mean(oos_sharpes)),
            sharpe_std=float(np.std(oos_sharpes)),
            n_windows=len(window_results),
        )
