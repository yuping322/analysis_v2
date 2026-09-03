"""
RegimeGate — 市场体制分段评估。

按市场状态（牛/熊/震荡）拆分因子表现，评估因子在每种状态下的 IC/Sharpe。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from analysis_v2.core.ic_core import cross_sectional_ic
from analysis_v2.evaluation.gates.base import Gate
from analysis_v2.evaluation.statistics.regime_conditional import (
    test_regime_conditional_ic,
)

if TYPE_CHECKING:
    from analysis_v2.evaluation.unified_types import GateContext, GateResult


class RegimeGate(Gate):
    """市场体制分段评估 Gate。

    protocol/v1.yaml 未把体制分段列为强制检验项，定为 advisory。
    """

    severity = "advisory"

    def __init__(self, benchmark_col: str = "close"):
        self.benchmark_col = benchmark_col

    @property
    def name(self) -> str:
        return "regime"

    def evaluate(self, ctx: GateContext) -> GateResult:
        from analysis_v2.evaluation.unified_types import GateResult as GR

        close = ctx.close_data
        if close is None or close.empty:
            return GR(
                gate_name="regime",
                passed=True,
                score=0.0,
                evidence={
                    "regime_breakdown": {},
                    "regime_labels": {},
                    "regime_dates": {},
                },
                warnings=["No close data available, skipping regime analysis"],
            )

        daily_rets = close.pct_change(fill_method=None).dropna()
        if daily_rets.empty:
            return GR(
                gate_name="regime",
                passed=True,
                score=0.0,
                evidence={
                    "regime_breakdown": {},
                    "regime_labels": {},
                    "regime_dates": {},
                },
                warnings=["Insufficient data for return computation"],
            )

        eq_weighted = daily_rets.mean(axis=1)

        rolling_ret = (
            eq_weighted.rolling(252, min_periods=60)
            .apply(lambda x: np.prod(1 + x) - 1, raw=True)
            .dropna()
        )

        ret_regime = pd.Series("sideways", index=rolling_ret.index)
        ret_regime[rolling_ret > 0.15] = "bull"
        ret_regime[rolling_ret < -0.10] = "bear"

        rolling_vol = eq_weighted.rolling(252, min_periods=60).std().dropna() * np.sqrt(
            252
        )
        common_vol_idx = rolling_ret.index.intersection(rolling_vol.index)
        rolling_vol = rolling_vol.reindex(common_vol_idx)

        vol_regime = pd.Series("normal_vol", index=common_vol_idx)
        if len(rolling_vol) > 0:
            vol_15 = rolling_vol.quantile(0.15)
            vol_85 = rolling_vol.quantile(0.85)
            vol_regime[rolling_vol < vol_15] = "low_vol"
            vol_regime[rolling_vol > vol_85] = "high_vol"

        regime_dates: dict[str, list[str]] = {"bull": [], "bear": [], "sideways": []}
        for d, label in ret_regime.items():
            regime_dates[label].append(str(d.date()))

        factor_panel = ctx.factor_panel
        horizon = ctx.config.get("horizon", 1)
        returns_panel = ctx.returns_panel.get(horizon)
        if returns_panel is None:
            returns_panel = ctx.returns_panel.get(1)

        if factor_panel is None or returns_panel is None:
            return GR(
                gate_name="regime",
                passed=True,
                score=0.0,
                evidence={
                    "regime_breakdown": {},
                    "regime_labels": {
                        "ret_regime": ret_regime.value_counts().to_dict(),
                        "vol_regime": vol_regime.value_counts().to_dict(),
                    },
                    "regime_dates": regime_dates,
                },
                warnings=[
                    "Factor or returns data unavailable, skipping IC computation"
                ],
            )

        regime_breakdown: dict[str, dict] = {}
        for regime in ("bull", "bear", "sideways"):
            dates = regime_dates[regime]
            if not dates:
                regime_breakdown[regime] = {
                    "mean_ic": 0.0,
                    "ic_ir": 0.0,
                    "ic_positive_ratio": 0.0,
                    "group_spread_return": 0.0,
                    "n_days": 0,
                }
                continue

            regime_dates_idx = factor_panel.index.intersection(pd.DatetimeIndex(dates))
            if len(regime_dates_idx) == 0:
                regime_breakdown[regime] = {
                    "mean_ic": 0.0,
                    "ic_ir": 0.0,
                    "ic_positive_ratio": 0.0,
                    "group_spread_return": 0.0,
                    "n_days": 0,
                }
                continue

            fp = factor_panel.loc[regime_dates_idx]
            rp = returns_panel.reindex(fp.index).reindex(fp.columns, axis=1)

            ic_series = cross_sectional_ic(fp, rp, method="rank", min_stocks=5).dropna()
            n_days = len(ic_series)

            if n_days == 0:
                regime_breakdown[regime] = {
                    "mean_ic": 0.0,
                    "ic_ir": 0.0,
                    "ic_positive_ratio": 0.0,
                    "group_spread_return": 0.0,
                    "n_days": 0,
                }
                continue

            mean_ic = float(ic_series.mean())
            ic_std = float(ic_series.std())
            ic_ir = mean_ic / ic_std * np.sqrt(n_days) if ic_std > 1e-15 else 0.0
            ic_pos_ratio = float((ic_series > 0).mean())

            spread_rets = []
            for d in regime_dates_idx:
                fv = fp.loc[d].dropna()
                rv = rp.loc[d].reindex(fv.index).dropna()
                common = fv.index.intersection(rv.index)
                fv = fv[common]
                rv = rv[common]
                if len(fv) < 10:
                    continue
                ranked = fv.rank(pct=True)
                top = rv[ranked >= 0.8].mean()
                bottom = rv[ranked <= 0.2].mean()
                if not (np.isnan(top) or np.isnan(bottom)):
                    spread_rets.append(top - bottom)

            group_spread = float(np.mean(spread_rets)) if spread_rets else 0.0

            regime_breakdown[regime] = {
                "mean_ic": round(mean_ic, 6),
                "ic_ir": round(ic_ir, 6),
                "ic_positive_ratio": round(ic_pos_ratio, 6),
                "group_spread_return": round(group_spread, 6),
                "n_days": n_days,
            }

        positive_regimes = sum(
            1
            for r in ("bull", "bear", "sideways")
            if regime_breakdown.get(r, {}).get("mean_ic", 0) > 0
        )
        passed = positive_regimes >= 2

        total_days = sum(
            regime_breakdown[r].get("n_days", 0) for r in ("bull", "bear", "sideways")
        )
        if total_days > 0:
            weighted_ic = (
                sum(
                    regime_breakdown[r]["mean_ic"] * regime_breakdown[r]["n_days"]
                    for r in ("bull", "bear", "sideways")
                )
                / total_days
            )
        else:
            weighted_ic = 0.0

        recommendations = []
        if not passed:
            bear_ic = regime_breakdown.get("bear", {}).get("mean_ic", 0)
            if bear_ic <= 0:
                recommendations.append("因子在熊市失效，建议补充尾部风险保护")

        # ANOVA 显著性检验（regime_conditional.test_regime_conditional_ic）——
        # 复用同一份 canonical cross_sectional_ic，不重复算 IC，只额外回答
        # "牛熊震荡三组 IC 的差异是否统计显著"，这是上面
        # positive_regimes>=2 的启发式判定回答不了的问题。只作为附加证据，
        # 不改变 passed（那是一个需要研究口径拍板的阈值选择，这里不单方面
        # 替换掉已经在跑的 advisory 判定，只是不再让这个显著性检验闲置在
        # 另一个模块里没人调用）。
        anova_p_value = None
        anova_significance = ""
        try:
            conditional_result = test_regime_conditional_ic(
                factor_panel, returns_panel, ret_regime
            )
            anova_p_value = conditional_result.anova_p_value
            anova_significance = conditional_result.significance
        except Exception:
            pass

        return GR(
            gate_name="regime",
            passed=passed,
            score=round(float(weighted_ic), 6),
            evidence={
                "regime_breakdown": regime_breakdown,
                "regime_labels": {
                    "ret_regime": ret_regime.value_counts().to_dict(),
                    "vol_regime": vol_regime.value_counts().to_dict(),
                },
                "regime_dates": regime_dates,
                "anova_p_value": anova_p_value,
                "anova_significance": anova_significance,
            },
            recommendations=recommendations,
        )
