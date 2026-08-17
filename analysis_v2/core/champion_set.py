"""25 因子独立 Alpha 集合 — ENB=25 全量聚类得到的代表因子。

来源: ``docs/research/factor_dedup_25_champions_20260722.md``
方法: 981 因子 P1 -> 全量 rank Spearman + scipy 层次聚类 (``d = 1 - |r|``)
      -> 107 独立族 (|r|>=0.5) -> 每族 |IR| 最大者为代表
      -> ENB (Effective Number of Bets) = 25.2 -> 25 个经济先验不同的代表
生成日期: 2026-07-22
评估区间: 2026-01-05 ~ 2026-06-30

设计目的:
  - ML/backtest 直接读 25 个而非 981 个, 算力下降到 ~2.5%
  - ENB=25 是结构上限, 不需要每次重算
  - 11 个经济族标签帮助研究员理解 alpha 空间结构

用法:
    from analysis_v2.core.champion_set import (
        CHAMPION_25, CHAMPION_25_FAMILIES, load_25_champions, coverage_report,
    )
    panels = load_25_champions("2026-01-01", "2026-07-01")
    df = coverage_report("2026-01-01", "2026-07-01")
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, TypedDict

import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Iterable

logger = logging.getLogger(__name__)


class Champion(TypedDict):
    """25 代表中一个的元数据。"""

    name: str
    family: str
    ic: float
    ir: float
    coverage: float
    cluster_size: int
    note: str


# 25 代表清单（顺序与 docs/research/factor_dedup_25_champions_20260722.md §3 一致）
CHAMPION_25: list[Champion] = [
    # 强效 alpha 族（|IR| >= 1.5, 9 个）
    {
        "name": "gold_ts_momentum",
        "family": "macro_equity",
        "ic": -0.121,
        "ir": -3.197,
        "coverage": 0.17,
        "cluster_size": 1,
        "note": "黄金时序动量 -> A 股反向；singleton",
    },
    {
        "name": "corr_close_turnover",
        "family": "volume_price_resonance",
        "ic": 0.120,
        "ir": 2.087,
        "coverage": 0.27,
        "cluster_size": 1,
        "note": "close 与 turnover 时序相关；趋势确认",
    },
    {
        "name": "turnover_mean_1m",
        "family": "liquidity_reversal",
        "ic": -0.121,
        "ir": -2.079,
        "coverage": 0.27,
        "cluster_size": 1,
        "note": "高换手短期被投机推高",
    },
    {
        "name": "clo_5d_60d",
        "family": "short_term_reversal",
        "ic": -0.081,
        "ir": -2.097,
        "coverage": 0.27,
        "cluster_size": 62,
        "note": "均线偏离反转（代表整族 62 成员）",
    },
    {
        "name": "amt_1m_3m",
        "family": "liquidity_reversal",
        "ic": -0.077,
        "ir": -1.846,
        "coverage": 0.27,
        "cluster_size": 4,
        "note": "量能反转中期版",
    },
    {
        "name": "shibor_ts_momentum",
        "family": "macro_equity",
        "ic": -0.087,
        "ir": -1.701,
        "coverage": 0.17,
        "cluster_size": 1,
        "note": "SHIBOR 上升 -> 流动性收紧",
    },
    {
        "name": "return_max_1m",
        "family": "short_term_reversal",
        "ic": -0.070,
        "ir": -1.537,
        "coverage": 0.27,
        "cluster_size": 27,
        "note": "涨幅极值反转；明星股拉高出货",
    },
    {
        "name": "ln_volume_mean_1m",
        "family": "liquidity_reversal",
        "ic": -0.070,
        "ir": -1.502,
        "coverage": 0.27,
        "cluster_size": 3,
        "note": "对数成交量反向；规模代理",
    },
    {
        "name": "beta_raw_extra",
        "family": "bab_low_beta",
        "ic": -0.085,
        "ir": -1.338,
        "coverage": 0.91,
        "cluster_size": 13,
        "note": "BAB (Frazzini-Pedersen 2014)",
    },
    # 中等强 alpha 族（|IR| 0.5~1.5, 4 个）
    {
        "name": "reverse_1m",
        "family": "short_term_reversal",
        "ic": -0.061,
        "ir": -1.161,
        "coverage": 0.27,
        "cluster_size": 6,
        "note": "经典 1 月反转",
    },
    {
        "name": "emac_26",
        "family": "oscillator",
        "ic": -0.097,
        "ir": -0.630,
        "coverage": 1.00,
        "cluster_size": 42,
        "note": "MACD/CCI/RSI 振荡族代表（42 成员）",
    },
    {
        "name": "davol_5",
        "family": "liquidity_reversal",
        "ic": -0.045,
        "ir": -0.400,
        "coverage": 0.65,
        "cluster_size": 4,
        "note": "5 日量比（短期）",
    },
    {
        "name": "volume_zscore_20",
        "family": "liquidity_reversal",
        "ic": -0.037,
        "ir": -0.370,
        "coverage": 0.94,
        "cluster_size": 6,
        "note": "量异常 z-score",
    },
    # 弱效 alpha 族（|IR| 0.2~0.5, 7 个）
    {
        "name": "talib_dx_21",
        "family": "trend_strength",
        "ic": 0.025,
        "ir": 0.342,
        "coverage": 0.94,
        "cluster_size": 2,
        "note": "DMI 趋势强度（正向 IC）",
    },
    {
        "name": "davol_20",
        "family": "liquidity_reversal",
        "ic": -0.033,
        "ir": -0.308,
        "coverage": 0.65,
        "cluster_size": 2,
        "note": "20 日量比（中期）",
    },
    {
        "name": "tvstd_6",
        "family": "liquidity_reversal",
        "ic": -0.052,
        "ir": -0.306,
        "coverage": 1.00,
        "cluster_size": 131,
        "note": "量比族代表（最大冗余族 131 成员）",
    },
    {
        "name": "gs_average_drawdown",
        "family": "risk_compensation",
        "ic": 0.033,
        "ir": 0.304,
        "coverage": 1.00,
        "cluster_size": 5,
        "note": "GS 平均回撤（正向 IC）",
    },
    {
        "name": "vol_10",
        "family": "risk_premium_reversal",
        "ic": -0.051,
        "ir": -0.251,
        "coverage": 0.65,
        "cluster_size": 8,
        "note": "10 日波动率反向",
    },
    {
        "name": "upper_shadow_ratio",
        "family": "candlestick",
        "ic": -0.022,
        "ir": -0.248,
        "coverage": 1.00,
        "cluster_size": 2,
        "note": "上影线比例；蜡烛图量化",
    },
    {
        "name": "vema_26",
        "family": "liquidity_reversal",
        "ic": -0.047,
        "ir": -0.226,
        "coverage": 0.77,
        "cluster_size": 2,
        "note": "成交量 EMA 反向",
    },
    {
        "name": "talib_adx_14",
        "family": "trend_strength",
        "ic": 0.017,
        "ir": 0.224,
        "coverage": 0.94,
        "cluster_size": 3,
        "note": "ADX 趋势强度（正向 IC）",
    },
    # 估值/规模族（|IR| < 0.2, 4 个）
    {
        "name": "distance_to_low_20",
        "family": "short_term_reversal",
        "ic": -0.034,
        "ir": -0.213,
        "coverage": 0.94,
        "cluster_size": 29,
        "note": "距 20 日低点距离（bias/dis 族）",
    },
    # 2026-07-31: atr_6 移除 — 被 factor_backtest_diagnostic_20260730.md 168 次
    # 回测 0/168 正 Sharpe 列入 OSCILLATOR_FACTOR_NAMES sweep (status=deprecated)。
    # risk_premium_reversal 家族仍由 vol_10 代表 (cluster_size 同样覆盖 ATR/StdDev
    # 变体)。现 CHAMPION 清单 24 个 active (原 25)。
    {
        "name": "raw_valuation_pb_ratio_lag0",
        "family": "value_pb",
        "ic": -0.032,
        "ir": -0.187,
        "coverage": 0.77,
        "cluster_size": 60,
        "note": "PB 估值（60 lag 变体代表）",
    },
    {
        "name": "raw_valuation_market_cap_lag0",
        "family": "size",
        "ic": -0.025,
        "ir": -0.145,
        "coverage": 0.78,
        "cluster_size": 77,
        "note": "市值 SIZE（77 成员代表）",
    },
]

# 11 经济族映射（与 docs §4 对齐；doc 正文写 11 typo, 表 12 行; 此处按表 12 算）
CHAMPION_25_FAMILIES: dict[str, list[str]] = {
    "liquidity_reversal": [
        "turnover_mean_1m",
        "ln_volume_mean_1m",
        "amt_1m_3m",
        "davol_5",
        "davol_20",
        "tvstd_6",
        "vema_26",
        "volume_zscore_20",
    ],
    "short_term_reversal": [
        "clo_5d_60d",
        "reverse_1m",
        "return_max_1m",
        "distance_to_low_20",
    ],
    "volume_price_resonance": ["corr_close_turnover"],
    "oscillator": ["emac_26"],
    "trend_strength": ["talib_adx_14", "talib_dx_21"],
    "risk_premium_reversal": ["vol_10"],
    "bab_low_beta": ["beta_raw_extra"],
    "value_pb": ["raw_valuation_pb_ratio_lag0"],
    "size": ["raw_valuation_market_cap_lag0"],
    "candlestick": ["upper_shadow_ratio"],
    "risk_compensation": ["gs_average_drawdown"],
    "macro_equity": ["gold_ts_momentum", "shibor_ts_momentum"],
}
# 2026-07-31: 容许 24-25 (atr_6 因 oscillator 退役被移除, 见上方注释)
if len(CHAMPION_25) not in (24, 25):
    _msg = f"代表清单大小错 (期望 24-25, 实际 {len(CHAMPION_25)})"
    raise RuntimeError(_msg)
_NAMES = {c["name"] for c in CHAMPION_25}
for _fam, _members in CHAMPION_25_FAMILIES.items():
    _extra = set(_members) - _NAMES
    if _extra:
        _msg = f"族 {_fam} 含未在 25 清单中的名字: {_extra}"
        raise RuntimeError(_msg)


def names() -> list[str]:
    """返回 25 代表的有序名单（按 doc §3 排序：|IR| 降序）。"""
    return [c["name"] for c in CHAMPION_25]


def family_of(name: str) -> str | None:
    """给定因子名, 返回其所属经济族；不在 25 清单里返回 None。"""
    for c in CHAMPION_25:
        if c["name"] == name:
            return c["family"]
    return None


def by_family(family: str) -> list[str]:
    """给定经济族, 返回族内 25 代表名字。未知族返回空列表。"""
    return list(CHAMPION_25_FAMILIES.get(family, []))


# `registered_factors()` / `missing_from_registry()` 2026-08-15 搬到
# `factors/champion_set_filter.py`：它们查的是 FactorRegistry，而本模块在
# Layer 0，原先只能用函数体内的延迟 import 去够上层（tach 判违规）。
# 本模块因此回到"纯 25 代表清单 + 家族标签"的零依赖状态。


def load_25_champions(
    start: str,
    end: str,
    *,
    ffill_days: int = 5,
    return_format: str = "dict",
) -> dict[str, pd.DataFrame] | pd.DataFrame:
    """通过 FactorCache.get_many 加载 25 个代表面板。

    Args:
        start, end: 日期范围 YYYY-MM-DD
        ffill_days: 前向填充最大天数（0 = 不填充）
        return_format: ``"dict"`` -> {name: DataFrame(date x symbol)}；
                       ``"multipanel"`` -> DataFrame(MultiIndex(date, symbol), columns=factors)

    Returns:
        缺失的 25 代表会以 warning 记入日志, 但不影响其他因子返回。
    """
    from analysis_v2.core.factor_cache import FactorCache

    cache: FactorCache = FactorCache()
    panels = cache.get_many(
        names(),
        start=start,
        end=end,
        ffill_days=ffill_days,
        ohlcv_fallback=False,
        return_format="dict",
    )
    missing = [n for n in names() if n not in panels]
    if missing:
        logger.warning(
            "%d / 25 champions missing in %s -> %s: %s",
            len(missing),
            start,
            end,
            missing,
        )
    if return_format == "multipanel":
        return cache.get_many(
            names(),
            start=start,
            end=end,
            ffill_days=ffill_days,
            ohlcv_fallback=False,
            return_format="multipanel",
        )
    return panels


def coverage_report(
    start: str,
    end: str,
    *,
    min_pct: float = 0.01,
    registered: Iterable[str] | None = None,
) -> pd.DataFrame:
    """对 25 代表做一次可用性体检。

    Args:
        start, end: 评估区间
        min_pct: 视为"可用"的最低 coverage 阈值（默认 1%，只排除真正缺席的）

    Returns:
        DataFrame 列: name, family, cluster_size, ic, ir, ref_coverage,
                      actual_coverage, status, registered
    """
    from analysis_v2.core.factor_cache import FactorCache

    if registered is None:
        # core 是 Layer 0，不能依赖 factors(Layer 1) 的 FactorRegistry
        # （tach 强制），所以注册表必须由调用方注入。
        # 上层用法：coverage_report(..., registered=registered_factors())
        msg = (
            "coverage_report() 需要 `registered`（已注册因子名集合）。"
            "core 层拿不到 FactorRegistry，请由 factors 层注入，例如："
            "from analysis_v2.factors.champion_set_filter import registered_factors; "
            "coverage_report(start, end, registered=registered_factors())"
        )
        raise ValueError(msg)

    cache: FactorCache = FactorCache()
    availability = cache.availability(names(), start=start, end=end)
    registered_set = set(registered)

    rows = []
    for c in CHAMPION_25:
        avail = availability.get(c["name"], {})
        actual_cov = float(avail.get("coverage", 0.0) or 0.0)
        is_registered = c["name"] in registered_set
        if not is_registered:
            status = "missing_in_registry"
        elif actual_cov < min_pct:
            status = "missing_in_data"
        elif actual_cov < 0.5 * c["coverage"]:
            status = "degraded"
        else:
            status = "ok"
        rows.append(
            {
                "name": c["name"],
                "family": c["family"],
                "cluster_size": c["cluster_size"],
                "ic": c["ic"],
                "ir": c["ir"],
                "ref_coverage": c["coverage"],
                "actual_coverage": round(actual_cov, 4),
                "registered": is_registered,
                "status": status,
            }
        )
    return pd.DataFrame(rows)
