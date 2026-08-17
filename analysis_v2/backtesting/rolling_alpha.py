"""滚动多因子 Alpha 回测 — 训练期权重 → 测试期验证。

无前视偏差：T 日因子 → T+1 调仓 → T+1 收益。

用法：
    from analysis_v2.backtesting.rolling_alpha import RollingAlphaTest

    test = RollingAlphaTest(train_window=60, test_window=20)
    result = test.run(panels, returns)
    # result: {avg_oos_sharpe, sharpe_std, window_results, ...}
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from analysis_v2.core.ic_core import cross_sectional_ic

logger = logging.getLogger(__name__)


@dataclass
class RollingAlphaConfig:
    train_window: int = 60
    test_window: int = 20
    step: int = 20
    min_train: int = 30
    min_weight: float = 0.05
    top_pct: float = 0.2
    cost: float = 0.001


@dataclass
class WindowAlphaResult:
    window_id: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    n_train: int
    n_test: int
    oos_sharpe: float
    oos_return: float
    oos_max_dd: float
    long_short_days: int
    weights: dict[str, float]


@dataclass
class RollingAlphaResult:
    window_results: list[WindowAlphaResult] = field(default_factory=list)
    avg_oos_sharpe: float = 0.0
    avg_oos_return: float = 0.0
    sharpe_std: float = 0.0
    sharpe_decay: float = 0.0
    last_window_sharpe: float = 0.0
    stability_score: float = 0.0
    n_windows: int = 0


class RollingAlphaTest:
    """滚动多因子组合回测。

    每窗口：
    1. 训练期等权多因子组合 → 算因子 IC 排名（选 top N）
    2. 测试期每 T 日用因子排名 top20% long / bottom20% short
    3. 用 T+1 收益结算（扣成本）
    """

    def __init__(self, config: RollingAlphaConfig | None = None):
        self.config = config or RollingAlphaConfig()

    def _standardize(self, panel: pd.DataFrame) -> pd.DataFrame:
        return panel.rank(axis=1, pct=True)

    def run(
        self,
        panels: dict[str, pd.DataFrame],
        returns: pd.DataFrame,
    ) -> RollingAlphaResult:
        cfg = self.config
        names = [k for k, v in panels.items() if v is not None and not v.empty]
        if len(names) < 2:
            return RollingAlphaResult()

        all_dates = sorted(
            set.union(*[set(panels[n].index) for n in names]) & set(returns.index)
        )
        if len(all_dates) < cfg.train_window + cfg.test_window:
            return RollingAlphaResult()

        results: list[WindowAlphaResult] = []
        for start_idx in range(0, len(all_dates) - cfg.train_window, cfg.step):
            train_end_i = start_idx + cfg.train_window
            test_end_i = min(train_end_i + cfg.test_window, len(all_dates))
            train_dates = all_dates[start_idx:train_end_i]
            test_dates = all_dates[train_end_i:test_end_i]
            if len(test_dates) < 5:
                continue

            # train: rank each factor by its mean IC
            train_ret = returns.reindex(index=train_dates)
            ic_means: dict[str, float] = {}
            for name in names:
                p = panels[name].reindex(index=train_dates)
                ic = cross_sectional_ic(p, train_ret, min_stocks=30).dropna()
                if len(ic) >= cfg.min_train:
                    ic_means[name] = float(ic.mean())

            if len(ic_means) < 2:
                continue

            # test:每一天用等权多因子组合 → T+1 多空收益
            ls_daily: list[float] = []
            prev_long: set[str] = set()
            prev_short: set[str] = set()

            for i in range(len(test_dates) - 1):
                t = test_dates[i]
                t1 = test_dates[i + 1]

                # T 日因子等权组合
                n_factors = 0
                combined = pd.Series(0.0, dtype=float)
                for name in names:
                    p = panels[name]
                    if t not in p.index:
                        continue
                    row = self._standardize(p.loc[[t]]).iloc[0].dropna()
                    combined = combined.add(row, fill_value=0)
                    n_factors += 1

                if n_factors < 2:
                    continue
                combined = combined / n_factors

                # long top / short bottom
                if len(combined) < 100:
                    continue
                n = max(1, int(len(combined) * cfg.top_pct))
                top = set(combined.nlargest(n).index)
                bottom = set(combined.nsmallest(n).index)

                # T+1 收益
                ret_t1 = returns.loc[t1].dropna()
                long_ret = ret_t1.loc[list(ret_t1.index.intersection(top))]
                short_ret = ret_t1.loc[list(ret_t1.index.intersection(bottom))]
                if len(long_ret) < 5 or len(short_ret) < 5:
                    continue

                net = float(long_ret.mean() - short_ret.mean())

                # 交易成本
                if cfg.cost > 0:
                    turnover_long = 1 - len(top & prev_long) / max(len(top), 1)
                    turnover_short = 1 - len(bottom & prev_short) / max(len(bottom), 1)
                    net -= cfg.cost * (turnover_long + turnover_short)

                ls_daily.append(net)
                prev_long, prev_short = top, bottom

            if len(ls_daily) < 3:
                continue

            ls_arr = np.array(ls_daily)
            sharpe = (
                float(ls_arr.mean() / ls_arr.std() * np.sqrt(252))
                if ls_arr.std() > 0
                else 0.0
            )
            ann_ret = float(ls_arr.mean() * 252)
            cum = np.cumsum(ls_arr)
            running_max = np.maximum.accumulate(cum)
            dd = float((running_max - cum).max())

            weights = {
                k: round(v, 4) for k, v in sorted(ic_means.items(), key=lambda x: -x[1])
            }
            date_fmt = lambda d: (
                d.strftime("%Y-%m-%d") if hasattr(d, "strftime") else str(d)
            )

            results.append(
                WindowAlphaResult(
                    window_id=len(results) + 1,
                    train_start=date_fmt(train_dates[0]),
                    train_end=date_fmt(train_dates[-1]),
                    test_start=date_fmt(test_dates[0]),
                    test_end=date_fmt(test_dates[-1]),
                    n_train=cfg.train_window,
                    n_test=len(test_dates),
                    oos_sharpe=round(sharpe, 4),
                    oos_return=round(ann_ret, 6),
                    oos_max_dd=round(dd, 6),
                    long_short_days=len(ls_daily),
                    weights=weights,
                )
            )

        if not results:
            return RollingAlphaResult()

        sharpes = np.array([r.oos_sharpe for r in results])
        rets = np.array([r.oos_return for r in results])
        return RollingAlphaResult(
            window_results=results,
            avg_oos_sharpe=float(np.mean(sharpes)),
            avg_oos_return=float(np.mean(rets)),
            sharpe_std=float(np.std(sharpes)),
            sharpe_decay=float(sharpes[-1] - sharpes[0]) if len(sharpes) >= 2 else 0.0,
            last_window_sharpe=float(sharpes[-1]),
            stability_score=float(np.mean(sharpes) / np.std(sharpes))
            if np.std(sharpes) > 0
            else 0.0,
            n_windows=len(results),
        )
