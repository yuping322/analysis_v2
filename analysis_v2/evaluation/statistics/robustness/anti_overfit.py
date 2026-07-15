"""AntiOverfitDetector — 4 项因子级统计稳健性检验

与现有的 OverfittingDetector（模型级交叉验证）互补，提供因子 IC 层面的
统计诊断：

  1. IC Stability（IC 稳定性 25%）— 胜率、均值、年度方向一致
  2. Sub-sample Stress（子样本压力 25%）— 市场状态 × 波动率分割
  3. Placebo Test（安慰剂检验 25%）— 置换 + 时间偏移
  4. Half-life Estimation（半衰期估计 25%）— 多期 IC 指数衰减

Usage:
    detector = AntiOverfitDetector(factor_panel, returns_panel)
    result = detector.run_all()
    print(result.score, result.recommendation)
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import pandas as pd
from numpy.random import default_rng
from scipy import stats
from scipy.optimize import curve_fit

from analysis_v2.core.ic_core import cross_sectional_ic
from analysis_v2.evaluation.statistics._types import (
    AntiOverfitStatsResult,
    AntiOverfitTestResult,
)


class AntiOverfitDetector:
    """4 项因子级统计稳健性检验。"""

    HALF_LIFE_PERIODS: ClassVar[list[int]] = [1, 2, 5, 10, 20, 40]

    def __init__(
        self,
        factor_panel: pd.DataFrame,
        returns_panel: pd.DataFrame | dict[int, pd.DataFrame],
        market_returns: pd.Series | None = None,
        random_state: int = 42,
    ):
        self._factor_panel = factor_panel
        if isinstance(returns_panel, pd.DataFrame):
            self._returns_dict: dict[int, pd.DataFrame] = {1: returns_panel}
        else:
            self._returns_dict = returns_panel
        primary_period = min(self._returns_dict.keys())
        self._primary_returns = self._returns_dict[primary_period]
        self._rng = default_rng(random_state)
        self._ic_series = cross_sectional_ic(
            factor_panel, self._primary_returns
        ).dropna()
        if market_returns is not None:
            self._market_returns = market_returns
        else:
            self._market_returns = self._primary_returns.mean(axis=1)

    def run_all(self) -> AntiOverfitStatsResult:
        """执行全部 4 项统计检验。"""
        tests: list[AntiOverfitTestResult] = [
            self.test_ic_stability(),
            self.test_subsample_stress(),
            self.test_placebo(),
            self.test_half_life(),
        ]
        passed = sum(1 for t in tests if t.passed)
        score = passed / 4 * 100
        return AntiOverfitStatsResult(
            score=score,
            recommendation=self._recommendation(score),
            tests=tests,
            passed_count=passed,
        )

    # ── Test 1: IC Stability ─────────────────────────────────────────

    def test_ic_stability(self) -> AntiOverfitTestResult:
        """IC 稳定性：三项全满足即通过。

        1. 方向正确率 >= 55%（IC 正/负均可，取绝对值更大的方向）
        2. |IC| 均值 >= 0.02
        3. 无年度 IC 反转（所有年度 IC 符号一致）
        """
        valid = self._ic_series.dropna()
        ic_mean_val = float(valid.mean())
        positive_rate = float((valid > 0).mean())
        correct_dir_rate = max(positive_rate, 1.0 - positive_rate)

        yearly_ic: dict[str, float] = {}
        if not isinstance(valid.index, pd.DatetimeIndex):
            try:
                valid = valid.set_index(pd.DatetimeIndex(valid.index))
            except Exception:
                # Can't convert, skip year-based analysis
                return AntiOverfitTestResult(
                    name="ic_stability",
                    passed=False,
                    details={"error": "Cannot parse dates for year-based analysis"},
                )
        for year in sorted(valid.index.year.unique()):
            year_data = valid[valid.index.year == year]
            yearly_ic[str(year)] = float(year_data.mean())

        yearly_signs = {y: np.sign(v) for y, v in yearly_ic.items()}
        unique_signs = set(yearly_signs.values())
        has_reversal = len(unique_signs) > 1 or (
            len(unique_signs) == 1 and 0 in unique_signs
        )
        no_reversal = not has_reversal

        passed_positive = correct_dir_rate >= 0.55
        passed_magnitude = abs(ic_mean_val) >= 0.02
        passed_direction = no_reversal

        passed_all = passed_positive and passed_magnitude and passed_direction

        return AntiOverfitTestResult(
            name="ic_stability",
            passed=bool(passed_all),
            details={
                "ic_mean": ic_mean_val,
                "positive_rate": positive_rate,
                "correct_dir_rate": correct_dir_rate,
                "yearly_ic": yearly_ic,
                "has_reversal": bool(has_reversal),
                "passed_positive": bool(passed_positive),
                "passed_magnitude": bool(passed_magnitude),
                "passed_direction": bool(passed_direction),
            },
        )

    # ── Test 2: Sub-sample Stress ────────────────────────────────────

    def test_subsample_stress(self) -> AntiOverfitTestResult:
        """子样本压力：按市场状态 + 波动率分割，>= 60% 子样本 IC 符号与全样本一致。"""
        valid_ic = self._ic_series.dropna()
        if len(valid_ic) < 60:
            return AntiOverfitTestResult(
                name="subsample_stress",
                passed=False,
                details={"error": f"insufficient data (n={len(valid_ic)})"},
            )

        mr = self._market_returns.reindex(valid_ic.index).dropna()
        cum60 = mr.rolling(60, min_periods=30).sum()
        vol60 = mr.rolling(60, min_periods=30).std()

        sub_labels: dict[str, pd.Index] = {}
        bull = cum60[cum60 > 0.05].index
        bear = cum60[cum60 < -0.05].index
        sideways = cum60[(cum60 >= -0.05) & (cum60 <= 0.05)].index
        if len(bull) > 0:
            sub_labels["bull"] = bull
        if len(bear) > 0:
            sub_labels["bear"] = bear
        if len(sideways) > 0:
            sub_labels["sideways"] = sideways

        vol_median = vol60.median()
        high_vol = vol60[vol60 >= vol_median].index
        low_vol = vol60[vol60 < vol_median].index
        if len(high_vol) > 0:
            sub_labels["high_vol"] = high_vol
        if len(low_vol) > 0:
            sub_labels["low_vol"] = low_vol

        overall_ic = float(valid_ic.mean())
        overall_sign = np.sign(overall_ic)

        sub_ics: dict[str, float] = {}
        consistent_count = 0
        total_subs = 0

        for label, date_idx in sub_labels.items():
            common = valid_ic.index.intersection(date_idx)
            if len(common) < 10:
                continue
            sub_ic = float(valid_ic.loc[common].mean())
            sub_ics[label] = sub_ic
            total_subs += 1
            if np.sign(sub_ic) == overall_sign:
                consistent_count += 1

        consistency = consistent_count / total_subs if total_subs > 0 else 0.0
        passed = consistency >= 0.6

        return AntiOverfitTestResult(
            name="subsample_stress",
            passed=bool(passed),
            details={
                "overall_ic_sign": int(overall_sign),
                "sub_sample_ics": sub_ics,
                "consistency": consistency,
                "n_subsamples": total_subs,
                "n_consistent": consistent_count,
            },
        )

    # ── Test 3: Placebo ──────────────────────────────────────────────

    def test_placebo(self) -> AntiOverfitTestResult:
        """安慰剂检验：A. 置换检验 且 B. 时间偏移检验。"""
        valid = self._ic_series.dropna()
        real_ic = float(valid.mean())
        perm_result = self._placebo_permutation(valid)
        perm_pass = perm_result.get("passed", False)
        shift_ics, decay_ok = self._placebo_time_shift()
        passed = perm_pass and decay_ok

        return AntiOverfitTestResult(
            name="placebo",
            passed=bool(passed),
            details={
                "real_ic": real_ic,
                "perm_95th": perm_result.get("perm_95th", 0.0),
                "perm_pass": bool(perm_pass),
                "shift_ics": shift_ics,
                "decay_ok": bool(decay_ok),
            },
        )

    def _placebo_permutation(self, valid_ic: pd.Series) -> dict[str, Any]:
        """子检验 A：每 5 日采样，日内 shuffle factor_value，20 次。"""
        real_ic = float(valid_ic.mean())
        sampled = valid_ic.index[::5]
        perm_ics: list[float] = []

        for date in sampled:
            try:
                fv = self._factor_panel.loc[date].dropna()
                rv = self._returns_panel_for_date(date)
            except KeyError:
                continue
            common = fv.index.intersection(rv.index)
            fv = fv[common]
            rv = rv[common]
            valid = fv.notna() & rv.notna()
            fv = fv[valid]
            rv = rv[valid]
            if len(fv) < 5:
                continue
            _fv = fv.to_numpy()
            _rv = rv.to_numpy()
            for _ in range(20):
                shuffled = _fv[self._rng.permutation(len(_fv))]
                ic = float(stats.spearmanr(shuffled, _rv)[0])
                if not np.isnan(ic):
                    perm_ics.append(ic)

        perm_95 = float(np.percentile(np.abs(perm_ics), 95)) if perm_ics else 0.0
        passed = abs(real_ic) > perm_95
        return {"passed": bool(passed), "perm_95th": perm_95}

    def _returns_panel_for_date(self, date: pd.Timestamp) -> pd.Series:
        """获取某日期各股票的 forward return。"""
        return self._primary_returns.loc[date]

    def _placebo_time_shift(self) -> tuple[dict[str, float], bool]:
        """子检验 B：因子值偏移 5/10/20 天，IC 绝对值应递减。"""
        real_ic_abs = float(abs(self._ic_series.mean()))
        shift_ics: dict[str, float] = {}
        decay_ok = True

        for lag in [5, 10, 20]:
            factor_shifted = self._factor_panel.shift(lag)
            ic = cross_sectional_ic(factor_shifted, self._primary_returns).dropna()
            shifted_abs = float(abs(ic.mean())) if len(ic) > 0 else 0.0
            shift_ics[f"shift_{lag}"] = shifted_abs
            if shifted_abs >= real_ic_abs:
                decay_ok = False

        return shift_ics, decay_ok

    # ── Test 4: Half-life Estimation ─────────────────────────────────

    def test_half_life(self) -> AntiOverfitTestResult:
        """半衰期估计：6 个前瞻期(1/2/5/10/20/40天)拟合指数衰减，half_life > 5天。"""
        periods = self.HALF_LIFE_PERIODS
        period_ics: dict[int, float] = {}

        for p in periods:
            rp = self._returns_dict.get(p)
            if rp is not None:
                ic = cross_sectional_ic(self._factor_panel, rp).dropna()
                period_ics[p] = float(ic.mean()) if len(ic) > 0 else 0.0
            else:
                period_ics[p] = self._approx_period_ic(p)

        half_life = self._fit_half_life(period_ics)
        passed = half_life > 5.0

        return AntiOverfitTestResult(
            name="half_life",
            passed=bool(passed),
            details={
                "half_life_days": half_life,
                "period_ics": period_ics,
            },
        )

    def _approx_period_ic(self, period: int) -> float:
        """从已有 returns 近似推算多期 IC。"""
        closest = min(self._returns_dict.keys(), key=lambda x: abs(x - period))
        rp = self._returns_dict[closest]
        ic = cross_sectional_ic(self._factor_panel, rp).dropna()
        if len(ic) == 0:
            return 0.0
        factor = period / closest
        return float(ic.mean() * factor)

    @staticmethod
    def _fit_half_life(period_ics: dict[int, float]) -> float:
        """指数衰减拟合 IC(t) = a × exp(-b × t)，同 ic_core 风格。"""
        periods_arr = np.array(sorted(period_ics.keys()), dtype=float)
        ics_arr = np.array([period_ics[p] for p in periods_arr], dtype=float)
        ics_abs = np.abs(ics_arr)

        if len(periods_arr) < 3:
            return 0.0

        def f(t: np.ndarray, a: float, b: float) -> np.ndarray:
            return a * np.exp(-b * t)

        try:
            p, _ = curve_fit(
                f,
                periods_arr,
                ics_abs,
                p0=(ics_abs[0], 0.1),
                maxfev=2000,
            )
        except Exception:
            # 退化到线性近似
            return AntiOverfitDetector._linear_half_life(periods_arr, ics_abs)

        a_fit, b_fit = p
        if a_fit <= 0 or b_fit <= 0:
            return AntiOverfitDetector._linear_half_life(periods_arr, ics_abs)

        fitted = f(periods_arr, a_fit, b_fit)
        ss_res = float(np.sum((ics_abs - fitted) ** 2))
        ss_tot = float(np.sum((ics_abs - ics_abs.mean()) ** 2))
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

        if r2 < 0.1:
            return AntiOverfitDetector._linear_half_life(periods_arr, ics_abs)

        half_life = np.log(2) / b_fit
        return float(np.clip(half_life, 0, 500))

    @staticmethod
    def _linear_half_life(periods: np.ndarray, ics: np.ndarray) -> float:
        """线性近似：用首尾期估算衰减率。"""
        if len(periods) < 2:
            return 0.0
        t_first, t_last = periods[0], periods[-1]
        ic_first, ic_last = ics[0], ics[-1]
        if ic_first <= 0 or ic_last <= 0:
            return 0.0
        if ic_first <= ic_last:
            return 0.0
        b_approx = (np.log(ic_first) - np.log(ic_last)) / (t_last - t_first)
        if b_approx <= 0:
            return 0.0
        return float(np.clip(np.log(2) / b_approx, 0, 500))

    # ── 辅助方法 ─────────────────────────────────────────────────────

    @staticmethod
    def _recommendation(score: float) -> str:
        if score >= 80:
            return "推荐"
        if score >= 60:
            return "谨慎"
        if score >= 40:
            return "需改进"
        return "不推荐"

    def to_dict(self) -> dict[str, Any]:
        """快捷序列化。"""
        return {
            "class": self.__class__.__name__,
            "n_dates": len(self._factor_panel),
            "n_stocks": self._factor_panel.shape[1],
        }
