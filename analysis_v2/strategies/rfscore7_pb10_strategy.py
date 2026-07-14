"""RFScore7 + PB10% strategy — testlixingren-validated production strategy.

Validated by testlixingren (rfscore7_pb10_final.py):
    20.62% annual, Sharpe 0.97, max DD -12.75%, +10% in 2022 bear market

Strategy:
    Universe:    CSI 300 ∪ CSI 500 (ex-STAR, ex-ST, >180 days since IPO)
    Selection:   RFScore==7 AND PB lowest 10% decile (primary)
                 RFScore>=6 AND PB<=20%                       (secondary fallback)
    Weighting:   Equal weight (primary) or FourTier (8/6/4/2% cycling)
    Industry cap 35% per Shen Wan industry
    Rebalance:   Weekly (Monday 9:35)
    Risk gate:   HS300 % stocks > MA20 (breadth)
        >= 0.35                       → 10 positions (full)
        >= 0.25 AND < 0.35 + trend_off → 8 positions
        >= 0.15 AND < 0.25           → 6 positions
        <  0.15                       → 0 positions (all cash)
    Sells:       near limit-up (>= 99.5% high_limit) excluded from buys
    Cash:        residual after position allocation
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache

from .registry import strategy_registry
from .base import BaseStrategy
from .registry import StrategyMetadata

logger = logging.getLogger(__name__)


class RFScore7PB10Strategy(BaseStrategy):
    """RFScore7 + PB10% 全流程策略.

    每期信号传入 ``factor: pd.Series``（兼容基类 ABC，此处不直接使用单因子值）。
    实际选股所需的因子在 ``kwargs['panels']`` 中提供，或通过 ``FactorCache`` 加载。

    kwargs:
        date (str)              : 当前调仓日 (YYYY-MM-DD)
        panels (dict[str, pd.DataFrame]) : 已预加载的因子面板（优先使用）
        rfscore_name (str)     : RFScore7 因子键名 （默认 "rfscore7"）
        pb_name (str)          : PB 因子键名（默认 "pb_ratio"）
        industry (pd.Series)   : symbol -> 申万一级行业
        universe (pd.Index)    : 已过滤的股票池
        breadth (float)        : HS300 breadth (stocks above MA20 ratio)
        trend_off (bool)       : 若 True, breadth in [.25, .35) 用 8 持仓
        high_limit (pd.Series) : 当日涨停价（symbol -> price）
        prev_close (pd.Series) : 上一日收盘价（symbol -> price），用于近涨停过滤
    """

    # ── Metadata ─────────────────────────────────────────────────────
    name = "rfscore7_pb10"
    version = "1.0.0"
    author = "testlixingren -> analysis_v2"
    description = "RFScore7 + PB10% — 基本面质量+估值双因子选股"
    tags = ["quality", "value", "weekly"]
    required_config_keys: list[str] = []

    # ── Strategy config (matches rfscore7_pb10_final.py) ──────────
    primary_pb_group: int = 1  # PB 最低 10% 分位
    reduced_pb_group: int = 2  # PB 次 10% 分位
    primary_rfscore: int = 7
    fallback_rfscore_min: int = 6
    fallback_pb_group_max: int = 2
    industry_cap: float = 0.35
    max_positions: int = 10

    # Breadth gate thresholds
    breadth_normal: float = 0.35
    breadth_reduce: float = 0.25
    breadth_stop: float = 0.15

    # Reduced-position counts
    positions_normal: int = 10
    positions_reduced: int = 8
    positions_min: int = 6
    positions_stopped: int = 0

    # Near limit-up exclusion
    limit_up_threshold: float = 0.995  # >=99.5% of high_limit

    # Weighting mode: "equal" | "four_tier"
    weighting: str = "equal"
    four_tier_weights: tuple[float, float, float, float] = (0.08, 0.06, 0.04, 0.02)

    # ── Lifecycle ─────────────────────────────────────────────────────

    def __init__(self, cache_dir: str = "data_cache"):
        self._cache: FactorCache | None = None
        self._cache_dir = cache_dir
        # Cached panels for the current rebalance date
        self._rfscore_panel: pd.DataFrame | None = None
        self._pb_panel: pd.DataFrame | None = None
        self._last_date: str | None = None

    def on_init(self, config: dict) -> None:
        super().on_init(config)
        for key, value in config.items():
            if hasattr(self, key):
                setattr(self, key, value)

    # ── Breadth gate ──────────────────────────────────────────────────

    def positions_for_breadth(
        self,
        breadth: float,
        trend_off: bool = False,
    ) -> int:
        """Map HS300 breadth (stocks above MA20 ratio) to position count."""
        if pd.isna(breadth):
            return self.positions_normal
        if breadth >= self.breadth_normal:
            return self.positions_normal
        if breadth >= self.breadth_reduce and (breadth < self.breadth_normal):
            return self.positions_reduced if trend_off else self.positions_normal
        if breadth >= self.breadth_stop and breadth < self.breadth_reduce:
            return self.positions_min
        return self.positions_stopped

    # ── Panel loading (FactorCache) ────────────────────────────────────

    def _ensure_cache(self) -> FactorCache:
        if self._cache is None:
            self._cache = FactorCache(self._cache_dir)
        return self._cache

    def _load_panels(
        self,
        date: str,
        panels: dict[str, pd.DataFrame] | None,
        rfscore_name: str,
        pb_name: str,
    ) -> tuple[pd.Series, pd.Series]:
        """Return (rfscore_today, pb_today) — Series indexed by symbol."""
        if panels is not None:
            rfs = panels.get(rfscore_name)
            pb = panels.get(pb_name)
            if rfs is not None and pb is not None:
                rfs_today = _slice_at(rfs, date)
                pb_today = _slice_at(pb, date)
                if rfs_today is not None and pb_today is not None:
                    return rfs_today, pb_today

        if panels is None:
            cache = self._ensure_cache()
            near_date = _nearest_date_str(date)
            panels_cache: dict[str, pd.DataFrame] = {}
            try:
                panels_cache = cache.get_many(
                    [rfscore_name, pb_name],
                    near_date,
                    date,
                )
            except Exception:  # pragma: no cover — best-effort cache read
                logger.exception(
                    "FactorCache.get_many failed for %s", (rfscore_name, pb_name)
                )
                return pd.Series(dtype=float), pd.Series(dtype=float)
            rfs = panels_cache.get(rfscore_name)
            pb = panels_cache.get(pb_name)
            rfs_today = _slice_at(rfs, date) if rfs is not None else None
            pb_today = _slice_at(pb, date) if pb is not None else None

        if rfs_today is None or pb_today is None:
            return pd.Series(dtype=float), pd.Series(dtype=float)
        return rfs_today, pb_today

    # ── Selection ─────────────────────────────────────────────────────

    @staticmethod
    def _decile(pb_value: float, pb_today: pd.Series) -> int:
        """Return PB decile (1=lowest 10%) for pb_value, computed cross-sectionally."""
        if pd.isna(pb_value):
            return 10
        clean = pb_today.replace([np.inf, -np.inf], np.nan).dropna()
        if clean.empty:
            return 10
        try:
            return (
                int(
                    (pb_value >= clean.quantile(0.10))
                    + (pb_value >= clean.quantile(0.20))
                )
                + 1
            )
        except TypeError:
            return 10

    def _build_pb_decile(self, pb_today: pd.Series) -> pd.Series:
        """Compute PB decile for every symbol (1 = lowest 10%, ..., 10 = highest 10%)."""
        clean = pb_today.replace([np.inf, -np.inf], np.nan).dropna()
        if clean.empty:
            return pd.Series(10, index=pb_today.index)
        q10 = clean.quantile(0.10)
        q20 = clean.quantile(0.20)
        q30 = clean.quantile(0.30)
        q40 = clean.quantile(0.40)
        q50 = clean.quantile(0.50)
        q60 = clean.quantile(0.60)
        q70 = clean.quantile(0.70)
        q80 = clean.quantile(0.80)
        q90 = clean.quantile(0.90)

        def assign(v: float) -> int:
            if pd.isna(v):
                return 10
            if v < q10:
                return 1
            if v < q20:
                return 2
            if v < q30:
                return 3
            if v < q40:
                return 4
            if v < q50:
                return 5
            if v < q60:
                return 6
            if v < q70:
                return 7
            if v < q80:
                return 8
            if v < q90:
                return 9
            return 10

        return pd.Series(
            [assign(v) for v in pb_today.values],
            index=pb_today.index,
            dtype=int,
        )

    def _apply_industry_cap(
        self,
        selected: pd.Index,
        industry: pd.Series,
        max_positions: int,
    ) -> pd.Index:
        """Enforce industry_cap = 35% max per Shen Wan industry."""
        if industry is None or industry.empty or selected.empty:
            return selected[:max_positions]

        cap_n = max(1, int(np.ceil(self.industry_cap * max_positions)))
        counts: dict[str, int] = {}
        kept: list[Any] = []
        for sym in selected:
            ind = industry.get(sym)
            if pd.isna(ind):
                ind = "__UNKNOWN__"
            if counts.get(ind, 0) >= cap_n:
                continue
            counts[ind] = counts.get(ind, 0) + 1
            kept.append(sym)
            if len(kept) >= max_positions:
                break
        return pd.Index(kept)

    def _build_composite_score(
        self,
        candidates: pd.Index,
        rfs_today: pd.Series,
        pb_today: pd.Series,
        roa: pd.Series | None = None,
        ocfoa: pd.Series | None = None,
        delta_margin: pd.Series | None = None,
        delta_turn: pd.Series | None = None,
    ) -> pd.Series:
        """Composite ranking score (Piotroski-style tiebreak).

        Higher = better. Rough proxy when fundamentals are not all available:
        score = z(RFScore) + z(-PB) + z(ROA) + z(OCFOA) + z(delta_MARGIN) + z(delta_TURN).
        Missing components contribute 0.
        """
        if len(candidates) == 0:
            return pd.Series(dtype=float)

        components: list[pd.Series] = []
        components.append(_safe_zscore(rfs_today.reindex(candidates).fillna(0)))
        components.append(
            _safe_zscore(
                -pb_today.reindex(candidates)
                .replace([np.inf, -np.inf], np.nan)
                .fillna(0)
            )
        )
        for extra in (roa, ocfoa, delta_margin, delta_turn):
            if extra is not None:
                components.append(
                    _safe_zscore(
                        extra.reindex(candidates)
                        .replace([np.inf, -np.inf], np.nan)
                        .fillna(0)
                    )
                )
        composite = sum(components)
        return composite

    def _select(
        self,
        rfs_today: pd.Series,
        pb_today: pd.Series,
        pb_decile: pd.Series,
        max_positions: int,
        industry: pd.Series | None,
        universe: pd.Index | None,
        high_limit: pd.Series | None,
        prev_close: pd.Series | None,
        extras: dict[str, pd.Series] | None = None,
    ) -> pd.Index:
        """Run primary→fallback selection with industry cap + near-limit-up filter."""
        if max_positions <= 0:
            return pd.Index([])
        if rfs_today.empty or pb_today.empty:
            return pd.Index([])

        # Restrict to universe first
        if universe is not None and len(universe) > 0:
            rfs_today = rfs_today.reindex(universe)
            pb_today = pb_today.reindex(universe)
            pb_decile = pb_decile.reindex(universe)

        # Primary: RFScore == 7 AND PB decile == 1
        primary_mask = (rfs_today == self.primary_rfscore) & (
            pb_decile == self.primary_pb_group
        )
        primary_idx = rfs_today.index[primary_mask.fillna(False).values]

        # Fallback: RFScore >= 6 AND PB decile <= 2
        if len(primary_idx) < max_positions:
            fallback_mask = (rfs_today >= self.fallback_rfscore_min) & (
                pb_decile <= self.fallback_pb_group_max
            )
            fallback_idx = rfs_today.index[fallback_mask.fillna(False).values]
            already = set(primary_idx)
            fill = [s for s in fallback_idx if s not in already]
            primary_idx = primary_idx.append(pd.Index(fill))

        # Near limit-up filter
        primary_idx = self._filter_near_limit_up(primary_idx, high_limit, prev_close)

        # Composite-score ranking
        extras = extras or {}
        composite = self._build_composite_score(
            primary_idx,
            rfs_today,
            pb_today,
            roa=extras.get("roa"),
            ocfoa=extras.get("ocfoa"),
            delta_margin=extras.get("delta_margin"),
            delta_turn=extras.get("delta_turn"),
        )
        if not composite.empty:
            ranked = composite.sort_values(ascending=False).index
        else:
            ranked = primary_idx

        # Industry cap
        if industry is not None and not industry.empty:
            ranked = self._apply_industry_cap(ranked, industry, max_positions)
        else:
            ranked = ranked[:max_positions]
        return pd.Index(ranked)

    def _filter_near_limit_up(
        self,
        candidates: pd.Index,
        high_limit: pd.Series | None,
        prev_close: pd.Series | None,
    ) -> pd.Index:
        """Exclude stocks trading at >=99.5% of daily high_limit (near limit-up)."""
        if high_limit is None or prev_close is None or len(candidates) == 0:
            return candidates
        hl = high_limit.reindex(candidates)
        pc = prev_close.reindex(candidates)
        # exact limit-up if prev_close > 0 and current high_limit/prev_close - 1 >= 9.5%
        # but spec says: near limit-up means current price >= 99.5% of high_limit.
        # We approximate "current price" with prev_close (current-day open not provided).
        ratio = pc / hl
        keep = ratio.fillna(0.0) < self.limit_up_threshold
        return candidates[keep.values]

    # ── Weighting ──────────────────────────────────────────────────────

    def _four_tier_weights(self, n: int) -> pd.Series:
        """Cycle 8/6/4/2% across positions until exhausted, residual to cash."""
        if n <= 0:
            return pd.Series(dtype=float)
        ws: list[float] = []
        cycle = list(self.four_tier_weights)
        for i in range(n):
            ws.append(cycle[i % len(cycle)])
        total = sum(ws)
        return (
            pd.Series(ws, dtype=float) / total
            if total > 0
            else pd.Series(ws, dtype=float)
        )

    def get_weights(self, signals: pd.Series, **kwargs) -> pd.Series:
        """Allocate weights based on signals (1 = selected)."""
        selected = signals[signals > 0]
        if selected.empty:
            return pd.Series(0.0, index=signals.index)

        n = int(selected.sum())
        scheme = kwargs.get("weighting", self.weighting)
        weights = pd.Series(0.0, index=signals.index)

        if scheme == "four_tier":
            tier = self._four_tier_weights(n)
            if not tier.empty and len(tier) == n:
                weights[selected.index] = tier.values
                return weights

        # Equal weight (cash reserve is automatic — sum < 1.0 leaves cash)
        weights[selected.index] = 1.0 / n
        return weights

    # ── Signal generation (BaseStrategy ABC) ───────────────────────────

    def generate_signals(self, factor: pd.Series, **kwargs) -> pd.Series:
        """Per-date signal generation.

        Returns a 0/1 pd.Series indexed by symbol; selected symbols carry 1.
        ``factor`` is unused (the strategy consumes multi-factor panels via ``kwargs``).
        """
        date = kwargs.get("date")
        panels = kwargs.get("panels")
        rfscore_name = kwargs.get("rfscore_name", "rfscore7")
        pb_name = kwargs.get("pb_name", "pb_ratio")
        industry = kwargs.get("industry")
        universe = kwargs.get("universe")
        breadth = kwargs.get("breadth")
        trend_off = bool(kwargs.get("trend_off", False))
        high_limit = kwargs.get("high_limit")
        prev_close = kwargs.get("prev_close")
        extras = kwargs.get("extras") or {}

        # Default index falls back to the supplied factor (single-symbol universe edge case)
        base_index = (
            factor.index if factor is not None and not factor.empty else pd.Index([])
        )

        # Risk gate
        breadth_val = breadth if breadth is not None else float("nan")
        max_positions = self.positions_for_breadth(breadth_val, trend_off)
        if max_positions <= 0:
            return pd.Series(0, index=base_index, dtype=int)

        # Load factor snapshots for this date
        if date is None:
            rfs_today = pd.Series(dtype=float)
            pb_today = pd.Series(dtype=float)
        else:
            rfs_today, pb_today = self._load_panels(date, panels, rfscore_name, pb_name)

        if rfs_today.empty or pb_today.empty:
            return pd.Series(0, index=base_index, dtype=int)

        pb_decile = self._build_pb_decile(pb_today)
        selected = self._select(
            rfs_today,
            pb_today,
            pb_decile,
            max_positions,
            industry,
            universe,
            high_limit,
            prev_close,
            extras,
        )

        signals = pd.Series(0, index=rfs_today.index, dtype=int)
        if len(selected) > 0:
            signals.loc[selected] = 1
        return signals


# ── Helpers ────────────────────────────────────────────────────────────


def _slice_at(panel: pd.DataFrame | None, date: str) -> pd.Series | None:
    """Slice a date × symbol panel at the latest available date <= requested date."""
    if panel is None or panel.empty:
        return None
    if date in panel.index:
        return panel.loc[date].dropna()
    earlier = panel.index[panel.index <= date]
    if earlier.empty:
        return None
    return panel.loc[earlier[-1]].dropna()


def _nearest_date_str(date: str) -> str:
    """Return a date a month before `date`; used to give FactorCache some backfill room."""
    try:
        d = pd.Timestamp(date)
    except (TypeError, ValueError):
        return date
    return (d - pd.Timedelta(days=30)).strftime("%Y-%m-%d")


def _safe_zscore(s: pd.Series) -> pd.Series:
    """Cross-sectional z-score; returns 0-series if degenerate."""
    if s is None or s.empty:
        return pd.Series(dtype=float)
    mu = s.mean()
    sigma = s.std(ddof=0)
    if pd.isna(sigma) or sigma == 0:
        return pd.Series(0.0, index=s.index)
    return (s - mu) / sigma


# ── Auto-register with the global StrategyRegistry ────────────────────

strategy_registry.register(
    RFScore7PB10Strategy,
    name=RFScore7PB10Strategy.name,
    metadata=StrategyMetadata(
        name=RFScore7PB10Strategy.name,
        version=RFScore7PB10Strategy.version,
        strategy_class=f"{RFScore7PB10Strategy.__module__}.{RFScore7PB10Strategy.__qualname__}",
        author=RFScore7PB10Strategy.author,
        description=RFScore7PB10Strategy.description,
        tags=list(RFScore7PB10Strategy.tags),
    ),
)


__all__ = ["RFScore7PB10Strategy"]
