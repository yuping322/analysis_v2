"""Step 1 — 暴露矩阵 B（T6 §3.2）。

标准化顺序不可换：
    1. 去极值（截面 MAD）
    2. 缺失填充（行业内中位数）
    3. 标准化（市值加权去均值 + 等权标准差）
行业哑变量与国家因子不参与标准化。

输入/输出均为 ``date × symbol`` 宽表（与仓库其余 panel 惯例一致），标准化在
每个截面（每一行）内独立进行，不跨日期借用信息——这本身就是"无前视"的
一个必要条件（真正的前视闸门在 factor_returns.py 的 t-1 滞后，这里只是
不制造新的跨期泄漏）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Sequence


def _stack(panel: pd.DataFrame) -> pd.Series:
    # pandas>=2.1 的新 stack 实现默认即不引入 NaN 行（旧版 dropna=False 的
    # 语义），pandas 3.0 干脆移除了 dropna 形参——这里改成不传参，行为不变
    # （原始 wide 表里已有的 NaN 单元格照样保留在结果里，见单测验证）。
    s = panel.stack()
    s.index.names = ["date", "symbol"]
    return s


def standardize_style_panel(
    raw: pd.DataFrame,
    market_cap: pd.DataFrame,
    industry: pd.DataFrame,
    winsor_k: float = 3.0,
) -> pd.DataFrame:
    """对单个风格因子的原始面板做 Step 1 标准化流程。

    Args:
        raw: 原始因子值，date × symbol。
        market_cap: 市值，date × symbol，与 raw 同形状对齐（reindex）。
        industry: 行业代码，date × symbol，用于中位数填充分组。
        winsor_k: MAD 去极值的倍数（默认 3 倍 1.4826*MAD，等价 ~3σ）。

    Returns:
        标准化后的因子面板，date × symbol。市值加权组合在此面板上的暴露
        应 ≈ 0（判据 5）。
    """
    market_cap = market_cap.reindex(index=raw.index, columns=raw.columns)
    industry = industry.reindex(index=raw.index, columns=raw.columns)

    long = pd.DataFrame(
        {
            "value": _stack(raw),
            "cap": _stack(market_cap),
            "industry": _stack(industry),
        }
    )

    # ── 1. 去极值：按日期做 MAD winsorize ──
    def _winsor(s: pd.Series) -> pd.Series:
        med = s.median()
        mad = (s - med).abs().median()
        if not np.isfinite(mad) or mad <= 0:
            return s
        bound = 1.4826 * mad * winsor_k
        return s.clip(med - bound, med + bound)

    long["value"] = long.groupby(level="date")["value"].transform(_winsor)

    # ── 2. 缺失填充：行业内中位数，行业内也全空则退化为当日全市场中位数 ──
    industry_median = long.groupby([long.index.get_level_values("date"), "industry"])[
        "value"
    ].transform("median")
    long["value"] = long["value"].fillna(industry_median)
    overall_median = long.groupby(level="date")["value"].transform("median")
    long["value"] = long["value"].fillna(overall_median)

    # ── 3. 标准化：市值加权去均值 + 等权标准差 ──
    valid_w = long["cap"].where(long["cap"] > 0)
    vw = long["value"] * valid_w
    sum_w = valid_w.groupby(level="date").transform("sum")
    sum_vw = vw.groupby(level="date").transform("sum")
    cap_mean = sum_vw / sum_w

    eq_std = long.groupby(level="date")["value"].transform(lambda s: s.std(ddof=0))
    eq_std = eq_std.where(eq_std.gt(1e-12), 1.0)

    z = (long["value"] - cap_mean) / eq_std
    return z.unstack("symbol").reindex(index=raw.index, columns=raw.columns)


def industry_dummy_panels(
    industry: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """行业哑变量面板：每个行业代码一列，0/1，不标准化。

    某 (date, symbol) 若没有行业归属（NaN），该 symbol 在所有行业哑变量列上
    都是 NaN（不是 0）——避免把"未知行业"悄悄伪装成"已知且不属于任何行业"，
    下游回归的 dropna 会自然把这些样本排除在外。
    """
    long = _stack(industry).rename("industry")
    known = long.dropna()
    dummies = pd.get_dummies(known, prefix="ind", dtype=float)
    panels: dict[str, pd.DataFrame] = {}
    for col in dummies.columns:
        wide = dummies[col].unstack("symbol")
        panels[str(col)] = wide.reindex(index=industry.index, columns=industry.columns)
    return panels


def country_panel(market_cap: pd.DataFrame) -> pd.DataFrame:
    """国家因子：symbol 当日有效（市值非空）则暴露为 1，否则 NaN。"""
    return pd.DataFrame(
        np.where(market_cap.notna(), 1.0, np.nan),
        index=market_cap.index,
        columns=market_cap.columns,
    )


def assemble_exposure_panels(
    raw_style_panels: dict[str, pd.DataFrame],
    market_cap: pd.DataFrame,
    industry: pd.DataFrame,
    winsor_k: float = 3.0,
    country_factor_name: str = "country",
) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """组装完整的暴露面板集合：风格（已标准化）+ 行业哑变量 + 国家因子。

    Returns:
        (exposure_panels, industry_factor_names) — 后者供 Step 2 的行业约束
        （市值加权和为 0）使用。
    """
    exposure_panels: dict[str, pd.DataFrame] = {}
    for name, raw in raw_style_panels.items():
        exposure_panels[name] = standardize_style_panel(
            raw, market_cap, industry, winsor_k=winsor_k
        )

    industry_panels = industry_dummy_panels(industry)
    exposure_panels.update(industry_panels)

    exposure_panels[country_factor_name] = country_panel(market_cap)

    return exposure_panels, list(industry_panels.keys())


def exposures_at(
    exposure_panels: dict[str, pd.DataFrame], date: pd.Timestamp
) -> pd.DataFrame:
    """取某一天的截面暴露矩阵 B_t：index=symbol, columns=factor（含 NaN）。"""
    cols = {name: panel.loc[date] for name, panel in exposure_panels.items()}
    return pd.DataFrame(cols)


def check_cap_weighted_style_exposure_zero(
    style_panel: pd.DataFrame, market_cap: pd.DataFrame
) -> pd.Series:
    """判据 5：逐日计算市值加权组合在该风格因子上的暴露，理应 ≈ 0。"""
    market_cap = market_cap.reindex(
        index=style_panel.index, columns=style_panel.columns
    )
    out = {}
    for date in style_panel.index:
        v = style_panel.loc[date]
        cap = market_cap.loc[date].where(market_cap.loc[date] > 0)
        mask = v.notna() & cap.notna()
        if mask.sum() == 0:
            continue
        w = cap[mask] / cap[mask].sum()
        out[date] = float((v[mask] * w).sum())
    return pd.Series(out)


__all__: Sequence[str] = [
    "assemble_exposure_panels",
    "check_cap_weighted_style_exposure_zero",
    "country_panel",
    "exposures_at",
    "industry_dummy_panels",
    "standardize_style_panel",
]
