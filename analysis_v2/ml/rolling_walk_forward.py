"""滚动 walk-forward 多因子验证 — ML 风格时间序列交叉验证。

每 fold：
  训练期: 60 天
  测试期: 20 天（带 5 天 embargo）
  等权多因子组合，T+1 结算

用法：
    from analysis_v2.ml.rolling_walk_forward import RollingWalkForward

    wf = RollingWalkForward(n_splits=5, train_days=60, test_days=20)
    result = wf.run(panels, returns)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from analysis_v2.core.ic_core import cross_sectional_ic

logger = logging.getLogger(__name__)


@dataclass
class WalkForwardFold:
    fold_id: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    is_sharpe: float = 0.0
    oos_sharpe: float = 0.0
    oos_return: float = 0.0
    oos_max_dd: float = 0.0
    ic_mean: float = 0.0
    n_ls_days: int = 0
    selected_factors: list[str] = field(default_factory=list)


@dataclass
class WalkForwardResult:
    folds: list[WalkForwardFold] = field(default_factory=list)
    avg_oos_sharpe: float = 0.0
    avg_oos_return: float = 0.0
    oos_sharpe_std: float = 0.0
    sharpe_drop: float = 0.0
    stability_score: float = 0.0
    n_folds: int = 0


class RollingWalkForward:
    """Walk-forward 多因子验证。

    Args:
        n_splits: fold 数（默认 5）
        train_days: 每个 fold 训练天数（默认 60）
        test_days: 每个 fold 测试天数（默认 20）
        embargo: 训练与测试间隔天数（默认 5）
        expanding: 是否扩展窗口（默认 True）
    """

    def __init__(
        self,
        n_splits: int = 5,
        train_days: int = 60,
        test_days: int = 20,
        embargo: int = 5,
        expanding: bool = True,
    ):
        self.n_splits = n_splits
        self.train_days = train_days
        self.test_days = test_days
        self.embargo = embargo
        self.expanding = expanding

    def _standardize(self, panel: pd.DataFrame) -> pd.DataFrame:
        return panel.rank(axis=1, pct=True)

    def run(
        self,
        panels: dict[str, pd.DataFrame],
        returns: pd.DataFrame,
    ) -> WalkForwardResult:
        names = [k for k, v in panels.items() if v is not None and not v.empty]
        if len(names) < 2:
            return WalkForwardResult()

        all_dates = sorted(
            set.union(*[set(panels[n].index) for n in names]) & set(returns.index)
        )
        total = len(all_dates)
        needed = self.train_days + self.embargo + self.test_days
        if total < needed:
            return WalkForwardResult()

        # 生成 fold 边界
        fold_results: list[WalkForwardFold] = []
        for fold_id in range(self.n_splits):
            # 训练区间
            if self.expanding:
                train_end_idx = (
                    int((fold_id + 1) / self.n_splits * (total - needed))
                    + self.train_days
                )
            else:
                step = (total - needed) // max(self.n_splits - 1, 1)
                train_end_idx = self.train_days + fold_id * step
                if train_end_idx + self.embargo + self.test_days > total:
                    break

            train_start_idx = 0 if self.expanding else (train_end_idx - self.train_days)

            # embargo + 测试区间
            test_start_idx = min(train_end_idx + self.embargo, total - self.test_days)
            test_end_idx = min(test_start_idx + self.test_days, total)

            train_dates = all_dates[train_start_idx:train_end_idx]
            test_dates = all_dates[test_start_idx:test_end_idx]

            if len(train_dates) < 30 or len(test_dates) < 5:
                continue

            # ── 训练期：选因子（IC 均值 + 正值率）
            train_ret = returns.reindex(index=train_dates)
            factor_scores: list[tuple[str, float]] = []
            for name in names:
                p = panels[name].reindex(index=train_dates)
                ic = cross_sectional_ic(p, train_ret, min_stocks=30).dropna()
                if len(ic) < 10:
                    continue
                mean_ic = float(ic.mean())
                pos_pct = float((ic > 0).mean())
                score = mean_ic * pos_pct
                if score > 0:
                    factor_scores.append((name, score))

            if len(factor_scores) < 2:
                continue

            factor_scores.sort(key=lambda x: -x[1])
            selected_factors = [f[0] for f in factor_scores]

            # ── IS 回测（训练期内，不扣成本）
            train_ls = self._calc_long_short(
                panels, returns, selected_factors, train_dates, cost=0.0
            )
            is_sharpe = self._series_sharpe(train_ls) if len(train_ls) > 5 else 0.0

            # ── OOS 回测（测试期，扣成本）
            oos_ls = self._calc_long_short(
                panels, returns, selected_factors, test_dates, cost=0.001
            )
            if len(oos_ls) < 3:
                continue

            oos_sharpe = self._series_sharpe(oos_ls)
            oos_ann_ret = float(np.mean(oos_ls) * 252)
            cum = np.cumsum(oos_ls)
            running_max = np.maximum.accumulate(cum)
            oos_max_dd = float((running_max - cum).max())
            ic_mean = float(np.mean([s[1] for s in factor_scores]))

            date_fmt = lambda d: (
                d.strftime("%Y-%m-%d") if hasattr(d, "strftime") else str(d)
            )
            fold_results.append(
                WalkForwardFold(
                    fold_id=fold_id + 1,
                    train_start=date_fmt(train_dates[0]),
                    train_end=date_fmt(train_dates[-1]),
                    test_start=date_fmt(test_dates[0]),
                    test_end=date_fmt(test_dates[-1]),
                    is_sharpe=round(is_sharpe, 4),
                    oos_sharpe=round(oos_sharpe, 4),
                    oos_return=round(oos_ann_ret, 6),
                    oos_max_dd=round(oos_max_dd, 6),
                    ic_mean=round(ic_mean, 4),
                    n_ls_days=len(oos_ls),
                    selected_factors=selected_factors[:6],
                )
            )

        if not fold_results:
            return WalkForwardResult()

        oos_sharpes = np.array([f.oos_sharpe for f in fold_results])
        oos_rets = np.array([f.oos_return for f in fold_results])
        is_sharpes = np.array([f.is_sharpe for f in fold_results])

        return WalkForwardResult(
            folds=fold_results,
            avg_oos_sharpe=float(np.mean(oos_sharpes)),
            avg_oos_return=float(np.mean(oos_rets)),
            oos_sharpe_std=float(np.std(oos_sharpes)),
            sharpe_drop=float(np.mean(is_sharpes) - np.mean(oos_sharpes)),
            stability_score=float(np.mean(oos_sharpes) / np.std(oos_sharpes))
            if np.std(oos_sharpes) > 0
            else 0.0,
            n_folds=len(fold_results),
        )

    def _calc_long_short(
        self,
        panels: dict[str, pd.DataFrame],
        returns: pd.DataFrame,
        names: list[str],
        dates: list,
        cost: float = 0.001,
    ) -> np.ndarray:
        """T 日因子 → T+1 多空收益（无前视偏差）"""
        ls_daily: list[float] = []
        prev_long: set[str] = set()
        prev_short: set[str] = set()
        top_pct = 0.2

        for i in range(len(dates) - 1):
            t = dates[i]
            t1 = dates[i + 1]

            n_factors = 0
            combined = pd.Series(0.0, dtype=float)
            for name in names:
                p = panels[name]
                if t not in p.index:
                    continue
                row = self._standardize(p.loc[[t]]).iloc[0].dropna()
                combined = combined.add(row, fill_value=0)
                n_factors += 1

            if n_factors < 2 or len(combined) < 100:
                continue

            n = max(1, int(len(combined) * top_pct))
            top = set(combined.nlargest(n).index)
            bottom = set(combined.nsmallest(n).index)
            ret_t1 = returns.loc[t1].dropna()
            long_ret = ret_t1.loc[list(ret_t1.index.intersection(top))]
            short_ret = ret_t1.loc[list(ret_t1.index.intersection(bottom))]
            if len(long_ret) < 5 or len(short_ret) < 5:
                continue

            net = float(long_ret.mean() - short_ret.mean())
            if cost > 0:
                net -= cost * (1 - len(top & prev_long) / max(len(top), 1))
                net -= cost * (1 - len(bottom & prev_short) / max(len(bottom), 1))
            ls_daily.append(net)
            prev_long, prev_short = top, bottom

        return np.array(ls_daily)

    @staticmethod
    def _series_sharpe(arr: np.ndarray) -> float:
        if len(arr) < 3 or arr.std() == 0:
            return 0.0
        return float(arr.mean() / arr.std() * np.sqrt(252))
