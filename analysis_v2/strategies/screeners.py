"""
Screener strategies — multi-tier fundamental/value screening, not factor-weighted.

Each screener is a pure function ``(date_series_dict, top_k) -> list[str]``
producing a list of selected stock symbols for one date.

Use via ``analysis_v2.api.screener_compare()`` or
``analysis-v2 screener run --name peg_growth``.

All screeners depend on consolidated_v3 factors (f_score, growth, yoy_*)
plus stock_valuation panels (pe_ratio, pb_ratio, market_cap).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import pandas as pd


@dataclass
class ScreenerDef:
    """A screener strategy definition."""

    name: str
    display: str
    description: str
    required_factors: List[str]
    required_valuation: List[str] = field(default_factory=list)
    default_top_k: int = 30
    default_rebalance: str = "weekly"
    fn: Optional[Callable] = None  # set at module init

    @property
    def all_dependencies(self) -> List[str]:
        return list(set(self.required_factors + self.required_valuation))


SCREENERS: Dict[str, ScreenerDef] = {}


def _register(sd: ScreenerDef) -> None:
    SCREENERS[sd.name] = sd


# ── S4: F-Score top 20% ──────────────────────────────────────────────────────


def screen_f_score(pool: Dict[str, pd.DataFrame], top_k: int = 500) -> pd.DataFrame:
    """F-Score top 20%: rank f_score cross-sectionally, pick top percent.

    Returns
    -------
    pd.DataFrame
        Date × symbol density panel (1.0 on selected, 0 otherwise).
    """
    f = pool["f_score"]
    rank = f.rank(axis=1, pct=True)
    return rank


# ── S5: 微盘 ──────────────────────────────────────────────────────────────────


def screen_micro_cap(pool: Dict[str, pd.DataFrame], top_k: int = 10) -> pd.DataFrame:
    """微盘: bottom N by circulating market cap."""
    cmc = pool.get("circulating_market_cap", pool.get("market_cap"))
    return -cmc.rank(axis=1, pct=True).fillna(0)


# ── S6: 多因子分位 ────────────────────────────────────────────────────────────


def screen_multi_factor_quantile(
    pool: Dict[str, pd.DataFrame],
    top_k: int = 15,
) -> pd.DataFrame:
    """roa1≥median → pb<median → 最小市值"""
    roa1 = pool["roa1"]
    pb = pool.get("pb_ratio")
    mc = pool.get("market_cap")
    common_syms = roa1.columns.intersection(pb.columns).intersection(mc.columns)
    roa1, pb, mc = (d[common_syms] for d in (roa1, pb, mc))
    out = pd.DataFrame(0.0, index=roa1.index, columns=common_syms)
    for dt in roa1.index:
        r0 = roa1.loc[dt].dropna()
        p0 = pb.loc[dt].dropna()
        m0 = mc.loc[dt].dropna()
        both = r0.index.intersection(p0.index).intersection(m0.index)
        if len(both) < 50:
            continue
        r1 = both[r0[both] >= r0[both].median()]
        if len(r1) < 5:
            continue
        r2 = r1[p0[r1] < p0[r1].median()]
        if len(r2) < 5:
            continue
        n = max(top_k, int(len(r2) * 0.1)) + 5
        top = m0[r2].nsmallest(min(n, len(r2))).index
        out.loc[dt, list(top)] = 1.0
    return out


# ── S7: PEG 成长 ─────────────────────────────────────────────────────────────


def screen_peg_growth(
    pool: Dict[str, pd.DataFrame],
    top_k: int = 4,
) -> pd.DataFrame:
    """growth≥p70%tile → yoy_eps≥median → 最小市值"""
    g = pool["growth"]
    ye = pool["yoy_eps"]
    mc = pool.get("market_cap")
    common_syms = g.columns.intersection(ye.columns).intersection(mc.columns)
    g, ye, mc = (d[common_syms] for d in (g, ye, mc))
    out = pd.DataFrame(0.0, index=g.index, columns=common_syms)
    for dt in g.index:
        g0 = g.loc[dt].dropna()
        y0 = ye.loc[dt].dropna()
        m0 = mc.loc[dt].dropna()
        both = g0.index.intersection(y0.index).intersection(m0.index)
        if len(both) < 100:
            continue
        cutoff = g0[both].quantile(0.7)
        gt = both[g0[both] >= cutoff]
        if len(gt) < 1:
            continue
        peg = gt[y0[gt] >= y0[gt].median()]
        if len(peg) < 3:
            continue
        top = m0[peg].nsmallest(max(top_k, min(15, len(peg)))).index
        out.loc[dt, list(top)] = 1.0
    return out


# ── S9: 高增长 PEG ───────────────────────────────────────────────────────────


def screen_high_growth_peg(
    pool: Dict[str, pd.DataFrame],
    top_k: int = 15,
) -> pd.DataFrame:
    """yoy_or_q≥15% → yoy_np_q>0 → PEG≤1 → 最小市值"""
    npg = pool["yoy_np_q"]
    org = pool["yoy_or_q"]
    pe = pool.get("pe_ratio")
    mc = pool.get("market_cap")
    common_syms = (
        npg.columns.intersection(org.columns)
        .intersection(pe.columns)
        .intersection(mc.columns)
    )
    npg, org, pe, mc = (d[common_syms] for d in (npg, org, pe, mc))
    out = pd.DataFrame(0.0, index=npg.index, columns=common_syms)
    for dt in npg.index:
        n0 = npg.loc[dt].dropna()
        o0 = org.loc[dt].dropna()
        p0 = pe.loc[dt].dropna()
        m0 = mc.loc[dt].dropna()
        both = (
            n0.index.intersection(o0.index)
            .intersection(p0.index)
            .intersection(m0.index)
        )
        if len(both) < 100:
            continue
        rg = both[o0[both] >= 0.15]
        if len(rg) < 10:
            continue
        pg = rg[n0[rg] > 0]
        if len(pg) < 5:
            continue
        pv = p0[pg] / (n0[pg] * 100).clip(lower=0.01)
        ok = pg[pv <= 1.0]
        if len(ok) < 3:
            continue
        top = m0[ok].nsmallest(min(top_k + 5, len(ok))).index
        out.loc[dt, list(top)] = 1.0
    return out


# ── S10: 三轮筛选 ────────────────────────────────────────────────────────────


def screen_three_round(
    pool: Dict[str, pd.DataFrame],
    top_k: int = 50,
) -> pd.DataFrame:
    """PE∈(0,25) → PB top100 → growth top50"""
    pe = pool.get("pe_ratio")
    pb = pool.get("pb_ratio")
    g = pool["growth"]
    common_syms = pe.columns.intersection(pb.columns).intersection(g.columns)
    pe, pb, g = (d[common_syms] for d in (pe, pb, g))
    out = pd.DataFrame(0.0, index=pe.index, columns=common_syms)
    for dt in pe.index:
        p0 = pe.loc[dt].dropna()
        b0 = pb.loc[dt].dropna()
        g0 = g.loc[dt].dropna()
        both = p0.index.intersection(b0.index).intersection(g0.index)
        if len(both) < 200:
            continue
        r1 = both[(p0[both] > 0) & (p0[both] < 25)]
        if len(r1) < 100:
            continue
        r2 = b0[r1].nsmallest(100).index
        gr = g0[r2].dropna()
        r3 = gr.nlargest(50).index if len(gr) > 50 else r2[:50]
        out.loc[dt, list(r3)] = 1.0
    return out


# ── Register all ─────────────────────────────────────────────────────────────


_register(
    ScreenerDef(
        name="f_score",
        display="F-Score Top 20%",
        description="F-Score top 20%: rank by Piotroski F-Score, select top 20%",
        required_factors=["f_score"],
        default_top_k=500,
        default_rebalance="monthly",
    )
)

_register(
    ScreenerDef(
        name="peg_growth",
        display="PEG成长 (S7)",
        description="growth≥p70%tile → yoy_eps≥median → 最小市值",
        required_factors=["yoy_eps", "growth"],
        required_valuation=["market_cap"],
        default_top_k=4,
        default_rebalance="weekly",
    )
)

_register(
    ScreenerDef(
        name="multi_factor_quantile",
        display="多因子分位 (S6)",
        description="roa1≥median → pb<median → 最小市值",
        required_factors=["roa1"],
        required_valuation=["pb_ratio", "market_cap"],
        default_top_k=15,
        default_rebalance="weekly",
    )
)

_register(
    ScreenerDef(
        name="high_growth_peg",
        display="高增长PEG (S9)",
        description="yoy_or_q≥15% → yoy_np_q>0 → PEG≤1 → 最小市值",
        required_factors=["yoy_np_q", "yoy_or_q"],
        required_valuation=["pe_ratio", "market_cap"],
        default_top_k=15,
        default_rebalance="weekly",
    )
)

_register(
    ScreenerDef(
        name="three_round",
        display="三轮筛选 (S10)",
        description="PE∈(0,25)→PB top100→growth top50",
        required_factors=["growth"],
        required_valuation=["pe_ratio", "pb_ratio"],
        default_top_k=50,
        default_rebalance="weekly",
    )
)

# Register function reference for each screener
FN_MAP = {
    "f_score": screen_f_score,
    "multi_factor_quantile": screen_multi_factor_quantile,
    "peg_growth": screen_peg_growth,
    "high_growth_peg": screen_high_growth_peg,
    "three_round": screen_three_round,
}

for name, fn in FN_MAP.items():
    if name in SCREENERS:
        SCREENERS[name].fn = fn


def list_screeners() -> Dict[str, dict]:
    return {
        k: {
            "display": v.display,
            "description": v.description,
            "dependencies": v.all_dependencies,
            "default_top_k": v.default_top_k,
            "default_rebalance": v.default_rebalance,
        }
        for k, v in SCREENERS.items()
    }


def get_screener(name: str) -> ScreenerDef:
    if name not in SCREENERS:
        raise KeyError(f"Unknown screener: {name}. Available: {list(SCREENERS)}")
    return SCREENERS[name]
