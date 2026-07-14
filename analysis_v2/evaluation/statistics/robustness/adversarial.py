"""AdversarialValidator — 4 项对抗检验

检验因子是否在主动破坏数据结构后依然保持有效：
  1. Label Permutation（标签置换 30%）
  2. Temporal Shuffle（时序打乱 25%）
  3. Random Universe（随机股票池 25%）
  4. Noise Injection（噪声注入 20%）

Usage:
    validator = AdversarialValidator(factor_panel, returns_panel)
    result = validator.run_all()
    print(result.score, result.recommendation)
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import pandas as pd
from numpy.random import default_rng
from scipy import stats

from analysis_v2.core.ic_core import cross_sectional_ic
from analysis_v2.evaluation.statistics._types import AdversarialResult, AdvTestResult


class AdversarialValidator:
    """4 项对抗检验，每个测试输出 passed / 详细指标，汇总为 0-100 分。"""

    NOISE_LEVELS: ClassVar[list[float]] = [0.1, 0.2, 0.5, 1.0, 2.0]

    def __init__(
        self,
        factor_panel: pd.DataFrame,
        returns_panel: pd.DataFrame,
        random_state: int = 42,
    ):
        self._factor_panel = factor_panel
        self._returns_panel = returns_panel
        self._rng = default_rng(random_state)
        self._ic_series = cross_sectional_ic(factor_panel, returns_panel).dropna()

    def run_all(self) -> AdversarialResult:
        """执行全部 4 项对抗检验。"""
        tests: list[AdvTestResult] = [
            self.test_label_permutation(),
            self.test_temporal_shuffle(),
            self.test_random_universe(),
            self.test_noise_injection(),
        ]
        passed = sum(1 for t in tests if t.passed)
        score = passed / 4 * 100
        return AdversarialResult(
            score=score,
            recommendation=self._recommendation(score),
            tests=tests,
            passed_count=passed,
        )

    # ── 单项检验 ─────────────────────────────────────────────────────

    def test_label_permutation(self) -> AdvTestResult:
        """标签置换：日内在股票间 shuffle forward return，|real_IC| 应 > 95% 分位数。"""
        real_ic = float(self._ic_series.mean())
        sampled_dates = self._ic_series.index[::3]
        perm_ics: list[float] = []

        for date in sampled_dates:
            try:
                fv = self._factor_panel.loc[date].dropna()
                rv = self._returns_panel.loc[date].reindex(fv.index).dropna()
            except KeyError:
                continue
            common = fv.index.intersection(rv.index)
            fv = fv[common]
            rv = rv[common]
            if len(fv) < 5:
                continue
            _rv = rv.to_numpy()
            for _ in range(50):
                shuffled = _rv[self._rng.permutation(len(_rv))]
                ic = float(stats.spearmanr(fv.to_numpy(), shuffled)[0])
                perm_ics.append(ic)

        perm_95 = float(np.percentile(np.abs(perm_ics), 95)) if perm_ics else 0.0
        perm_mean = float(np.mean(np.abs(perm_ics))) if perm_ics else 0.0
        passed = abs(real_ic) > perm_95

        return AdvTestResult(
            name="label_permutation",
            passed=bool(passed),
            details={
                "real_ic": real_ic,
                "perm_95th_abs": perm_95,
                "perm_mean_abs": perm_mean,
                "n_perms": len(perm_ics),
            },
        )

    def test_temporal_shuffle(self) -> AdvTestResult:
        """时序打乱：按 block_size=20 天分块打乱，ratio = |real_IC| / mean(|shuffled_IC|) > 1.5。"""
        real_ic_abs = float(abs(self._ic_series.mean()))
        dates = self._factor_panel.index
        block_size = 20
        blocks = [dates[i : i + block_size] for i in range(0, len(dates), block_size)]

        shuffled_abs_ics: list[float] = []
        for _ in range(30):
            block_order = list(range(len(blocks)))
            self._rng.shuffle(block_order)
            shuffled_dates = pd.DatetimeIndex(
                [d for i in block_order for d in blocks[i]]
            )
            factor_values = self._factor_panel.values
            date_to_pos = {d: pos for pos, d in enumerate(dates)}
            new_pos = {d: pos for pos, d in enumerate(shuffled_dates)}
            shuffled_vals = np.empty_like(factor_values)
            for orig_date in dates:
                shuffled_vals[new_pos[orig_date]] = factor_values[
                    date_to_pos[orig_date]
                ]
            factor_shuffled = pd.DataFrame(
                shuffled_vals, index=dates, columns=self._factor_panel.columns
            )
            ic = cross_sectional_ic(factor_shuffled, self._returns_panel).dropna()
            shuffled_abs_ics.append(float(abs(ic.mean())) if len(ic) > 0 else 0.0)

        shuffled_mean = float(np.mean(shuffled_abs_ics)) if shuffled_abs_ics else 0.0
        ratio = real_ic_abs / shuffled_mean if shuffled_mean > 0 else float("inf")
        passed = ratio > 1.5

        return AdvTestResult(
            name="temporal_shuffle",
            passed=bool(passed),
            details={
                "real_ic_abs": real_ic_abs,
                "shuffled_ic_abs_mean": shuffled_mean,
                "ratio": float(np.clip(ratio, 0, 1e6)),
                "n_shuffles": len(shuffled_abs_ics),
            },
        )

    def test_random_universe(self) -> AdvTestResult:
        """随机股票池：抽样 30% 股票构建子池，IC 符号一致性 >= 70%。"""
        symbols = self._factor_panel.columns.tolist()
        real_ic = float(self._ic_series.mean())
        real_sign = np.sign(real_ic)

        consistencies: list[bool] = []
        subset_ics: list[float] = []

        for _ in range(30):
            n_sample = max(5, int(len(symbols) * 0.3))
            subset = list(self._rng.choice(symbols, size=n_sample, replace=False))
            try:
                fp_sub = self._factor_panel[subset]
                rp_sub = self._returns_panel[subset]
            except KeyError:
                continue
            ic = cross_sectional_ic(fp_sub, rp_sub).dropna()
            if len(ic) == 0:
                continue
            ic_mean = float(ic.mean())
            subset_ics.append(ic_mean)
            consistencies.append(np.sign(ic_mean) == real_sign)

        consistency = float(np.mean(consistencies)) if consistencies else 0.0
        passed = consistency >= 0.7

        return AdvTestResult(
            name="random_universe",
            passed=bool(passed),
            details={
                "real_ic": real_ic,
                "consistency": consistency,
                "subset_ic_mean": float(np.mean(subset_ics)) if subset_ics else 0.0,
                "subset_ic_std": float(np.std(subset_ics)) if subset_ics else 0.0,
            },
        )

    def test_noise_injection(self) -> AdvTestResult:
        """噪声注入：向因子值注入多级别高斯噪声，retention_at_0.5x >= 50%。"""
        real_ic_abs = float(abs(self._ic_series.mean()))
        factor_std = float(np.nanstd(self._factor_panel.values))
        if factor_std < 1e-15:
            return AdvTestResult(
                name="noise_injection",
                passed=False,
                details={
                    "real_ic_abs": real_ic_abs,
                    "error": "factor_std too small",
                },
            )

        noise_ics: dict[float, float] = {}
        for level in self.NOISE_LEVELS:
            noise = self._rng.normal(
                0, level * factor_std, size=self._factor_panel.shape
            )
            factor_noisy = self._factor_panel + noise
            ic = cross_sectional_ic(factor_noisy, self._returns_panel).dropna()
            noise_ics[level] = float(ic.mean()) if len(ic) > 0 else 0.0

        retention_50 = abs(noise_ics[0.5]) / real_ic_abs if real_ic_abs > 0 else 0.0
        passed = retention_50 >= 0.5

        return AdvTestResult(
            name="noise_injection",
            passed=bool(passed),
            details={
                "real_ic_abs": real_ic_abs,
                "noise_ics": noise_ics,
                "retention_at_0.5x": float(np.clip(retention_50, 0, 10)),
            },
        )

    # ── 辅助方法 ─────────────────────────────────────────────────────

    @staticmethod
    def _recommendation(score: float) -> str:
        if score >= 80:
            return "通过"
        if score >= 60:
            return "基本通过"
        if score >= 40:
            return "存疑"
        return "高风险"

    def to_dict(self) -> dict[str, Any]:
        """快捷序列化。"""
        return {
            "class": self.__class__.__name__,
            "n_dates": len(self._factor_panel),
            "n_stocks": self._factor_panel.shape[1],
        }
