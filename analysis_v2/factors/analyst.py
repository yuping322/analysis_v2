"""
分析师一致预期因子

数据源: analyst cube (forecast) — 正在构建中。
"""

from __future__ import annotations

import numpy as np

from .base import Factor, FactorRegistry


@FactorRegistry.register(
    "analyst_eps_growth", aliases=["analyst_eps_growth", "预期EPS增长"]
)
class AnalystEpsGrowthFactor(Factor):
    """分析师一致预期 EPS 增长率因子。

    数据源: analyst cube (forecast, analyst_eps_mean, analyst_year)。
    """

    name = "analyst_eps_growth"
    category = "sentiment"
    description = "分析师一致预期下一年度 EPS 增长率"
    detail = (
        "数据来源：analyst cube (forecast): eps_mean, year\n"
        "构造/计算方法：\n"
        "1. 获取分析师预测的EPS共识值\n"
        "2. 预期增长率 = (预测EPS - 当前EPS) / |当前EPS| x 100%\n"
        "注：反映市场对盈利增长的预期\n"
        "经济含义：分析师一致预期的下一年度EPS相对于本年度的增长率\n"
        "符号处理/解读：正值表示市场预期盈利增长，负值表示预期下降\n"
        "缺失处理：当年或下年预测数据缺失时返回NaN；当前EPS过小（<1e-6）时返回NaN\n"
        "使用场景/局限：用于衡量市场一致盈利预期，是成长因子的重要组成部分"
    )
    inputs = {
        "eps_mean": ("analyst", "analyst_eps_mean", "forecast"),
        "year": ("analyst", "analyst_year", "forecast"),
    }

    def evaluate(self, ctx):
        eps = ctx["eps_mean"]
        years = ctx["year"]
        gl = ctx.group_labels

        n = len(eps)
        result = np.full(n, np.nan, dtype=np.float32)

        for g in np.unique(gl):
            mask = gl == g
            idx = np.flatnonzero(mask)
            ys = years[mask]
            es = eps[mask]
            valid = ~(np.isnan(ys) | np.isnan(es))
            if not np.any(valid):
                continue
            uniq_years = np.unique(ys[valid].astype(np.int64))
            if len(uniq_years) < 2:
                continue
            y_cur, y_next = uniq_years[-2], uniq_years[-1]
            mask_cur = (ys == y_cur) & valid
            mask_next = (ys == y_next) & valid
            if not np.any(mask_cur) or not np.any(mask_next):
                continue
            ec = es[np.flatnonzero(mask_cur)[-1]]
            en = es[np.flatnonzero(mask_next)[-1]]
            if abs(ec) < 1e-6:
                continue
            growth = (en - ec) / abs(ec)
            # Broadcast to all rows in this group
            result[idx] = growth

        return result


@FactorRegistry.register(
    "analyst_consensus_strength", aliases=["analyst_consensus_strength", "预期一致度"]
)
class AnalystConsensusStrengthFactor(Factor):
    """分析师预测一致度因子 (1 - (Max-Min)/Mean)。

    数据源: analyst cube (forecast, analyst_eps_mean, analyst_eps_max, analyst_eps_min)。
    """

    name = "analyst_consensus_strength"
    category = "sentiment"
    description = "分析师预测一致度：1 - (最高价-最低价)/均值"
    detail = (
        "数据来源：analyst cube (forecast): eps_mean, eps_max, eps_min\n"
        "构造/计算方法：1 - (最高预测-最低预测) / |预测均值|，值越接近1表示分析师分歧越小\n"
        "经济含义：分析师预测一致度，衡量市场对该股票盈利预期的分歧程度\n"
        "符号处理/解读：值越接近1表示分析师观点越一致；越低表示分歧越大\n"
        "缺失处理：eps_mean为0或最大值/最小值字段缺失时返回NaN\n"
        "使用场景/局限：用于衡量市场预期不确定性，分歧大往往意味着未来波动性高"
    )
    inputs = {
        "eps_mean": ("analyst", "analyst_eps_mean", "forecast"),
        "eps_max": ("analyst", "analyst_eps_max", "forecast"),
        "eps_min": ("analyst", "analyst_eps_min", "forecast"),
    }

    def evaluate(self, ctx):
        spread = ctx["eps_max"] - ctx["eps_min"]
        mean = np.abs(ctx["eps_mean"])
        with np.errstate(divide="ignore", invalid="ignore"):
            strength = 1.0 - spread / mean
        return strength.astype(np.float32)
