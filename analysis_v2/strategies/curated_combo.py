"""CuratedComboStrategy — 精选因子多因子等权组合策略（无前视偏差）。

基于跨期验证的精选因子池，等权合成多因子信号，T+1 调仓。

用法:
    uv run python3 -c "
    from analysis_v2.strategies.curated_combo import CuratedComboStrategy
    s = CuratedComboStrategy()
    s.run()
    "

注册:
    在 analysis_v2/backtesting/strategies/__init__.py 中:
        from .curated_combo import CuratedComboStrategy
        strategy_registry.register(CuratedComboStrategy)
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.strategies.base import BaseStrategy

logger = logging.getLogger(__name__)


# 精选因子列表（Tier0 核心 + Tier1 次级）
# 注意：因子名必须已注册在 FactorRegistry 中
TIER0_FACTORS = [
    "dim_quality",
    "defense_quality_raw",
    "yoy_roe",
    "liquidity_amihud",
]

TIER1_FACTORS = [
    "beta",
]

OBSERVE_FACTORS = [
    "pb_ratio",
    "pe_ratio",
]

ALL_CURATED = TIER0_FACTORS + TIER1_FACTORS + OBSERVE_FACTORS


class CuratedComboStrategy(BaseStrategy):
    """精选因子等权多因子组合策略。

    Config:
        tier_weights: Tier 权重，默认 {0: 0.6, 1: 0.25, 2: 0.15}
        top_pct: 选股比例，默认 0.2 (top 20%)
        cost: 单边成本，默认 0.001
        n_quantiles: 分组数，默认 5
    """

    name = "curated_combo"
    version = "1.0.0"
    author = "analysis_v2"
    description = "精选因子等权多因子组合（跨期验证后）"
    tags = ["因子组合", "等权", "精选", "防御"]

    required_config_keys: list[str] = []

    def generate_signals(self, factor: pd.Series, **kwargs) -> pd.Series:
        threshold = kwargs.get("threshold", 0.0)
        return (factor > threshold).astype(int)

    def get_weights(self, signals: pd.Series, **kwargs) -> pd.Series:
        selected = signals[signals > 0]
        if selected.empty:
            return pd.Series(0.0, index=signals.index)
        w = 1.0 / len(selected)
        weights = pd.Series(0.0, index=signals.index)
        weights[selected.index] = w
        return weights

    @staticmethod
    def _standardize(panel: pd.DataFrame) -> pd.DataFrame:
        """横截面 rank + z-score 标准化"""
        idx, cols = panel.index, panel.columns
        arr = panel.rank(axis=1, pct=True).clip(lower=0.01, upper=0.99).values
        rm = np.mean(arr, axis=1, keepdims=True)
        rs = np.std(arr, axis=1, keepdims=True)
        rs[rs == 0] = np.nan
        return pd.DataFrame((arr - rm) / rs, index=idx, columns=cols)

    def run_strategy(
        self,
        panels: dict[str, pd.DataFrame],
        returns: pd.DataFrame,
        tier_weights: dict[int, float] | None = None,
        top_pct: float = 0.2,
        cost: float = 0.001,
    ) -> dict[str, Any]:
        """运行精选因子等权多因子组合回测。

        Args:
            panels: {name: date×symbol} 因子面板 dict
            returns: date×symbol 日收益率面板
            tier_weights: Tier 权重
            top_pct: 多空选股 top 比例
            cost: 单边交易成本

        Returns:
            dict: {mean_ic, ls_sharpe, ls_annual, ls_max_dd, metrics, ...}
        """
        if tier_weights is None:
            tier_weights = {0: 0.6, 1: 0.25, 2: 0.15}

        # 按 tier 分配权重
        tier_map: dict[int, list[str]] = {
            0: TIER0_FACTORS,
            1: TIER1_FACTORS,
            2: OBSERVE_FACTORS,
        }
        factor_weights: dict[str, float] = {}
        for tier, total_w in tier_weights.items():
            names = tier_map.get(tier, [])
            avail = [n for n in names if n in panels]
            if not avail:
                continue
            per_w = total_w / len(avail)
            for n in avail:
                factor_weights[n] = per_w

        # 归一化
        total = sum(factor_weights.values()) or 1.0
        factor_weights = {k: v / total for k, v in factor_weights.items()}

        # 每期合成多因子信号
        all_dates = (
            sorted(
                set.intersection(
                    *[set(panels[n].index) for n in factor_weights],
                    set(returns.index),
                )
            )
            if factor_weights
            else []
        )
        if len(all_dates) < 20:
            return {"error": "公共日期不足 20 天"}

        # IC 序列 (T+1)
        ics = []
        ls_list = []
        prev_long, prev_short = set(), set()

        for i in range(len(all_dates) - 1):
            t, t1 = all_dates[i], all_dates[i + 1]

            # 合成组合因子值
            combined = pd.Series(0.0, dtype=float)
            n_factors = 0
            for name, w in factor_weights.items():
                p = panels[name]
                if t not in p.index:
                    continue
                row = self._standardize(p.loc[[t]]).iloc[0].dropna()
                combined = combined.add(row * w, fill_value=0)
                n_factors += 1

            if n_factors < 2:
                continue

            # IC (T+1 收益)
            ret_t1 = returns.loc[t1].dropna()
            both = combined.index.intersection(ret_t1.index)
            if len(both) >= 30:
                rank_corr = combined.loc[both].rank().corr(ret_t1.loc[both].rank())
                if rank_corr is not None and not np.isnan(rank_corr):
                    ics.append(float(rank_corr))

            # LS (T 日因子 → T+1 多空收益)
            if len(combined) >= 100:
                n = max(1, int(len(combined) * top_pct))
                top = set(combined.nlargest(n).index)
                bottom = set(combined.nsmallest(n).index)
                long_r = (
                    ret_t1.loc[[s for s in top if s in ret_t1.index]].mean()
                    if top
                    else 0
                )
                short_r = (
                    ret_t1.loc[[s for s in bottom if s in ret_t1.index]].mean()
                    if bottom
                    else 0
                )
                net = float(long_r - short_r)
                if cost > 0 and prev_long:
                    net -= cost * (1 - len(top & prev_long) / max(len(top), 1))
                    net -= cost * (1 - len(bottom & prev_short) / max(len(bottom), 1))
                ls_list.append(net)
                prev_long, prev_short = top, bottom

        if len(ics) < 5 and len(ls_list) < 5:
            return {"error": "数据不足"}

        # 指标
        result: dict[str, Any] = {
            "factor_weights": factor_weights,
            "n_dates": len(all_dates),
        }

        if len(ics) >= 5:
            ic_arr = np.array(ics)
            result["mean_ic"] = float(ic_arr.mean())
            result["ic_std"] = float(ic_arr.std())
            result["ic_ir"] = (
                float(ic_arr.mean() / ic_arr.std()) if ic_arr.std() > 0 else 0
            )
            result["ic_pos_rate"] = float((ic_arr > 0).mean())
            result["n_ic_days"] = len(ics)

        if len(ls_list) >= 5:
            from analysis_v2.core.metrics import (
                annualized_return,
                annualized_vol,
                max_drawdown,
                sharpe_ratio,
            )

            ls_series = pd.Series(ls_list, dtype=float)
            ann = annualized_return(ls_series)
            vol = annualized_vol(ls_series)
            # arithmetic drawdown reported as positive magnitude (legacy schema)
            dd = -max_drawdown(ls_series, method="arithmetic")
            result["ls_sharpe"] = sharpe_ratio(ls_series, rf=0.03)
            result["ls_annual"] = ann
            result["ls_vol"] = vol
            result["ls_max_dd"] = dd
            result["ls_calmar"] = ann / dd if dd > 0 else 0
            result["n_ls_days"] = len(ls_list)

        return result
