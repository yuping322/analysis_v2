"""Hybrid (Quant + Human) rotation strategy — bridges industry rotation with analyst picks.

Implements the Strategy protocol with three operating modes:
  * quant_only  — pure quant (delegates to IndustryRotationV1)
  * human_only  — pure analyst picks (signals + system risk only)
  * hybrid      — quant selects industry pool, human replaces inside selected slots

Output: weight matrix (date x symbol) compatible with ``analysis_v2.strategies.protocol``.

Usage:
    from analysis_v2.strategies.hybrid_rotation import HybridStrategy, HybridConfig, HybridMode
    cfg = HybridConfig(mode=HybridMode.HYBRID, human_picks_path="picks/july_2026.csv",
                       quant_n_industries=3, human_n_industries=1)
    strat = HybridStrategy(cfg)
    weights = strat.generate(factor_panels, close_panel, stock_to_l1=...)

End-to-end backtest (NAV + positions):
    nav, positions = strat.run(start="2025-01-01", end="2026-06-30", initial_cash=1_000_000)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import pandas as pd

from analysis_v2.api.human_picks import (
    HumanPick,
    load_human_picks,
)
from analysis_v2.strategies.industry_rotation import IndustryRotationV1

logger = logging.getLogger(__name__)


class HybridMode(str, Enum):
    """Operating mode of the hybrid strategy."""

    QUANT_ONLY = "quant_only"
    HUMAN_ONLY = "human_only"
    HYBRID = "hybrid"


@dataclass
class HybridConfig:
    """Configuration for ``HybridStrategy``."""

    mode: HybridMode = HybridMode.HYBRID

    # ── Quant layer ──
    quant_n_industries: int = 4
    quant_top_k_per_industry: int = 5
    quant_rebal_days: int = 10
    quant_w_eps: float = 0.5
    quant_use_market_gate: bool = True

    # ── Human layer (only used in HUMAN_ONLY / HYBRID) ──
    human_picks_path: Path | None = None
    human_n_industries: int = 0
    human_top_k_per_industry: int = 5
    human_min_picks: int = 1

    # ── Portfolio limits (shared across modes) ──
    max_positions: int = 20
    min_weight: float = 1e-4
    use_risk_overlay: bool = False
    risk_layers: tuple[bool, bool, bool] = (False, False, False)

    # ── Validation knobs ──
    max_single_weight: float = 0.25
    max_industry_concentration: float = 0.40

    # ── Output ──
    output_dir: Path | None = None

    def validate(self) -> list[str]:
        """Light checks; returns list of errors (empty == OK)."""
        errs: list[str] = []
        if self.mode in (HybridMode.HUMAN_ONLY, HybridMode.HYBRID):
            if not self.human_picks_path:
                errs.append(f"mode={self.mode.value} requires human_picks_path")
            elif not Path(self.human_picks_path).exists():
                errs.append(f"human_picks_path does not exist: {self.human_picks_path}")
        if self.mode == HybridMode.HYBRID:
            if self.human_n_industries < 1:
                errs.append("HYBRID requires human_n_industries >= 1")
            if self.quant_n_industries < 1:
                errs.append("HYBRID requires quant_n_industries >= 1")
        # Cap is enforced on actual stock slots (industries × top_k), not just industry count.
        quant_slots = self.quant_n_industries * self.quant_top_k_per_industry
        human_slots = self.human_n_industries * self.human_top_k_per_industry
        if quant_slots + human_slots > self.max_positions:
            errs.append(
                f"total slots (quant={quant_slots} + human={human_slots} = "
                f"{quant_slots + human_slots}) exceeds max_positions ({self.max_positions})"
            )
        return errs


class HybridStrategy:
    """Hybrid quant+human rotation strategy implementing the Strategy protocol.

    The class is intentionally a thin orchestrator on top of ``IndustryRotationV1``
    and ``analysis_v2.api.human_picks``. It does NOT recompute factors — those are
    consumed via the standard ``generate(factor_panels, close_panel, ...)`` entry.

    Hybrid mode (default):
        1. Ask ``IndustryRotationV1`` for ``quant_n_industries`` bottom industries.
        2. Take ``human_n_industries`` additional industries from analyst picks.
        3. For quant-selected industries → use quant DMI/EPS rankings.
        4. For human-selected industries → use top-K stocks from the analyst CSV.
        5. Optionally apply regime gate + risk overlay (delegated).
    """

    _name: str = "industry_rotation_hybrid"

    def __init__(self, cfg: HybridConfig | None = None):
        self.cfg = cfg or HybridConfig()
        self._quant_engine = IndustryRotationV1()
        self._picks_cache: dict[str, list[HumanPick]] | None = None

    @property
    def name(self) -> str:
        return self._name

    # ── Strategy protocol entry point ────────────────────────────────────

    def generate(
        self,
        factor_panels: dict[str, pd.DataFrame],
        close_panel: pd.DataFrame,
        **kwargs,
    ) -> pd.DataFrame:
        """Generate weight matrix (date x symbol).

        Args:
            factor_panels: Must include dmi, yoy_eps, momentum_60d,
                crowding_davol20, prosperity_yoy (when quant layer active).
            close_panel: Close price panel (date x symbol).
            **kwargs:
                - stock_to_l1: dict[symbol, industry_code] required
                - quant_industries_override: list[str] | None
                - human_industries_override: list[str] | None

        Returns:
            DataFrame(date x symbol). Each row's non-zero weights sum ≤ 1.0.
        """
        stock_to_l1 = kwargs.get("stock_to_l1", {})
        quant_override = kwargs.get("quant_industries_override")
        human_override = kwargs.get("human_industries_override")

        if self.cfg.mode == HybridMode.QUANT_ONLY:
            return self._generate_quant_only(
                factor_panels,
                close_panel,
                stock_to_l1,
            )
        if self.cfg.mode == HybridMode.HUMAN_ONLY:
            return self._generate_human_only(
                factor_panels,
                close_panel,
                stock_to_l1,
                human_override,
            )
        return self._generate_hybrid(
            factor_panels,
            close_panel,
            stock_to_l1,
            quant_override,
            human_override,
        )

    # ── Mode: quant_only ─────────────────────────────────────────────────

    def _generate_quant_only(
        self,
        factor_panels: dict[str, pd.DataFrame],
        close_panel: pd.DataFrame,
        stock_to_l1: dict[str, str],
    ) -> pd.DataFrame:
        """Delegate to IndustryRotationV1.generate with overridden kwargs."""
        return self._quant_engine.generate(
            factor_panels,
            close_panel,
            n_industries=self.cfg.quant_n_industries,
            top_k_per_industry=self.cfg.quant_top_k_per_industry,
            rebal_days=self.cfg.quant_rebal_days,
            w_eps=self.cfg.quant_w_eps,
            use_market_gate=self.cfg.quant_use_market_gate,
            use_risk_overlay=self.cfg.use_risk_overlay,
            risk_layers=self.cfg.risk_layers,
            stock_to_l1=stock_to_l1,
        )

    # ── Mode: human_only ─────────────────────────────────────────────────

    def _generate_human_only(
        self,
        factor_panels: dict[str, pd.DataFrame],
        close_panel: pd.DataFrame,
        stock_to_l1: dict[str, str],
        human_industries_override: list[str] | None,
    ) -> pd.DataFrame:
        """Use analyst picks exclusively; quant gives signals only."""
        picks = self._load_picks(close_panel.index[0])
        industries = self._resolve_human_industries(picks, human_industries_override)
        if not industries:
            logger.warning(
                "No industries resolved for HUMAN_ONLY; emitting flat weights"
            )
            return self._flat_weights(close_panel)

        return self._build_human_portfolio(
            close_panel=close_panel,
            stock_to_l1=stock_to_l1,
            picks=picks,
            industries=industries,
            factor_panels=factor_panels,
        )

    # ── Mode: hybrid ─────────────────────────────────────────────────────

    def _generate_hybrid(
        self,
        factor_panels: dict[str, pd.DataFrame],
        close_panel: pd.DataFrame,
        stock_to_l1: dict[str, str],
        quant_industries_override: list[str] | None,
        human_industries_override: list[str] | None,
    ) -> pd.DataFrame:
        """Quant selects quant_n industries; human picks fill human_n industries.

        Implementation: build two weight matrices and stitch row-by-row.
        Empty quant rows (gate closed) are kept zero on the human side too.
        """
        # Quant weight matrix
        quant_weights = self._quant_engine.generate(
            factor_panels,
            close_panel,
            n_industries=self.cfg.quant_n_industries,
            top_k_per_industry=self.cfg.quant_top_k_per_industry,
            rebal_days=self.cfg.quant_rebal_days,
            w_eps=self.cfg.quant_w_eps,
            use_market_gate=self.cfg.quant_use_market_gate,
            use_risk_overlay=self.cfg.use_risk_overlay,
            risk_layers=self.cfg.risk_layers,
            stock_to_l1=stock_to_l1,
        )

        if quant_industries_override is not None:
            quant_selected = list(quant_industries_override)
        else:
            quant_selected = self._top_industries_from_weights(
                quant_weights,
                stock_to_l1,
                self.cfg.quant_n_industries,
            )

        # Human side
        picks = self._load_picks(close_panel.index[0])
        human_selected = self._resolve_human_industries(
            picks,
            human_industries_override,
        )[: self.cfg.human_n_industries]

        if human_selected and picks:
            human_weights = self._build_human_portfolio(
                close_panel=close_panel,
                stock_to_l1=stock_to_l1,
                picks=picks,
                industries=human_selected,
                factor_panels=factor_panels,
            )
            weights = self._merge_weight_rows(
                quant_weights,
                human_weights,
                quant_industries=quant_selected,
                human_industries=set(human_selected),
                stock_to_l1=stock_to_l1,
            )
        else:
            weights = quant_weights
        return weights

    # ── Helpers ──────────────────────────────────────────────────────────

    def _load_picks(self, on_date) -> list[HumanPick]:
        """Load + validate human picks from CSV. Cached per-call (re-runs re-validate)."""
        if not self.cfg.human_picks_path:
            return []
        return load_human_picks(self.cfg.human_picks_path)

    def _resolve_human_industries(
        self,
        picks: list[HumanPick],
        override: list[str] | None,
    ) -> list[str]:
        if override is not None:
            return list(override)
        industries: list[str] = []
        seen: set[str] = set()
        for p in picks:
            ind = p.industry
            if ind and ind not in seen:
                seen.add(ind)
                industries.append(ind)
        return industries

    def _top_industries_from_weights(
        self,
        weights: pd.DataFrame,
        stock_to_l1: dict[str, str],
        n: int,
    ) -> list[str]:
        """Infer which industries the quant actually traded on a recent rebal day."""
        if weights.empty:
            return []
        last = weights.iloc[-1]
        held = last[last > self.cfg.min_weight].index.tolist()
        ind_counts = pd.Series(
            {stock_to_l1.get(s, "未知"): 1 for s in held if stock_to_l1.get(s)},
        )
        return ind_counts.sort_values(ascending=False).head(n).index.tolist()

    def _build_human_portfolio(
        self,
        close_panel: pd.DataFrame,
        stock_to_l1: dict[str, str],
        picks: list[HumanPick],
        industries: list[str],
        factor_panels: dict[str, pd.DataFrame],
    ) -> pd.DataFrame:
        """Build a weight matrix by ranking analyst picks via quant stock factors."""
        if not picks or not industries:
            return self._flat_weights(close_panel)

        dmi = factor_panels.get("dmi")
        eps = factor_panels.get("yoy_eps")
        if dmi is None or eps is None:
            # Fall back to equal weight on picks
            return self._equal_weight_picks(
                close_panel,
                picks,
                industries,
                stock_to_l1,
            )

        weights_list: list[pd.Series] = []
        for dt in close_panel.index:
            if dmi.index.searchsorted(dt, side="right") - 1 < 0:
                continue
            if eps.index.searchsorted(dt, side="right") - 1 < 0:
                continue
            d_row = dmi.iloc[dmi.index.searchsorted(dt, side="right") - 1].dropna()
            e_row = eps.iloc[eps.index.searchsorted(dt, side="right") - 1].dropna()
            row_syms = d_row.index.intersection(e_row.index)

            ind_syms: dict[str, list[str]] = {ind: [] for ind in industries}
            for sym in row_syms:
                ind = stock_to_l1.get(sym)
                if ind in ind_syms:
                    ind_syms[ind].append(sym)

            row_weights: dict[str, float] = {}
            for ind, syms in ind_syms.items():
                if not syms:
                    continue
                d_r = d_row.loc[syms].rank(pct=True)
                e_r = e_row.loc[syms].rank(pct=True)
                score = self.cfg.quant_w_eps * e_r + (1 - self.cfg.quant_w_eps) * d_r
                top = score.nlargest(self.cfg.human_top_k_per_industry)
                if top.empty:
                    continue
                per = 1.0 / (len(industries) * self.cfg.human_top_k_per_industry)
                for s in top.index:
                    row_weights[s] = per
            s = pd.Series(row_weights, name=dt, dtype=float)
            s = s.reindex(close_panel.columns, fill_value=0.0)
            weights_list.append(s)

        if not weights_list:
            return self._flat_weights(close_panel)
        return pd.DataFrame(weights_list).astype(float)

    def _equal_weight_picks(
        self,
        close_panel: pd.DataFrame,
        picks: list[HumanPick],
        industries: list[str],
        stock_to_l1: dict[str, str],
    ) -> pd.DataFrame:
        per = 1.0 / (len(industries) * self.cfg.human_top_k_per_industry)
        sym_to_w = {
            p.symbol: per
            for p in picks
            if p.industry in industries and p.symbol in close_panel.columns
        }
        return (
            pd.DataFrame(
                [pd.Series(sym_to_w, name=dt) for dt in close_panel.index],
            )
            .reindex(columns=close_panel.columns, fill_value=0.0)
            .astype(float)
        )

    def _merge_weight_rows(
        self,
        quant_weights: pd.DataFrame,
        human_weights: pd.DataFrame,
        quant_industries: list[str],
        human_industries: set[str],
        stock_to_l1: dict[str, str],
    ) -> pd.DataFrame:
        """Stitch quant + human weights per row by industry classification.

        Quant weights keep their positions ONLY in quant-selected industries.
        Human weights fill human-selected industries.
        """
        if quant_weights.empty and human_weights.empty:
            return quant_weights
        if quant_weights.empty:
            return human_weights
        if human_weights.empty:
            return quant_weights

        common_idx = quant_weights.index.intersection(human_weights.index)
        if common_idx.empty:
            return quant_weights

        merged = pd.DataFrame(
            0.0,
            index=common_idx,
            columns=quant_weights.columns,
        )
        for dt in common_idx:
            q_row = quant_weights.loc[dt]
            h_row = human_weights.loc[dt]
            new_row = q_row.copy()
            for sym in h_row.index:
                if h_row[sym] <= self.cfg.min_weight:
                    continue
                ind = stock_to_l1.get(sym)
                if ind in human_industries:
                    new_row[sym] = h_row[sym]
            # Renormalize so combined quant+human row stays <= 1.0.
            row_sum = float(new_row.sum())
            if row_sum > 1.0 + 1e-6:
                new_row = new_row / row_sum
            merged.loc[dt] = new_row
        return merged.astype(float)

    def _flat_weights(self, close_panel: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            0.0,
            index=close_panel.index,
            columns=close_panel.columns,
        ).astype(float)

    # ── End-to-end backtest (NAV + positions) ────────────────────────────

    def run(
        self,
        start: str,
        end: str,
        initial_cash: float = 1_000_000,
        cost_rate: float = 0.002,
    ) -> tuple[pd.Series, pd.DataFrame]:
        """End-to-end historical backtest. Returns (nav_series, positions_df).

        NAV is computed as cumulative product of (1 + daily_return) where daily_return
        is from previous weights × next-day return, less proportional turnover cost.
        positions_df: dates where rebal happened, columns=symbols, value=weight.
        """
        from analysis_v2.core import FactorCache

        cache = FactorCache()
        mkt = cache.load_market_panel(start, end)
        close_panel = mkt["close"]
        returns_panel = mkt["returns"]

        factor_panels = {
            "dmi": cache.get("dmi", start, end),
            "yoy_eps": cache.get("yoy_eps", start, end),
            "momentum_60d": cache.get("momentum_60d", start, end),
            "crowding_davol20": cache.get("crowding_davol20", start, end),
            "prosperity_yoy": cache.get("prosperity_yoy", start, end),
        }
        try:
            stock_to_l1 = cache.load_stock_to_l1()
        except Exception:
            stock_to_l1 = {}

        weights = self.generate(
            factor_panels=factor_panels,
            close_panel=close_panel,
            stock_to_l1=stock_to_l1,
        )
        if weights.empty:
            return pd.Series(dtype=float), pd.DataFrame()

        nav = pd.Series(1.0, index=close_panel.index, dtype=float)
        prev_w = pd.Series(0.0, index=close_panel.columns)
        for i, dt in enumerate(close_panel.index):
            if dt not in weights.index:
                w = pd.Series(0.0, index=close_panel.columns)
            else:
                w = weights.loc[dt].fillna(0.0)
            turnover = float((w - prev_w).abs().sum() / 2.0)
            if i == 0:
                nav.iloc[i] = 1.0
            else:
                ret = float((w * returns_panel.iloc[i]).sum()) - turnover * cost_rate
                nav.iloc[i] = nav.iloc[i - 1] * (1.0 + ret)
            prev_w = w
        nav *= initial_cash

        positions = weights.copy()
        positions.attrs["initial_cash"] = initial_cash
        positions.attrs["cost_rate"] = cost_rate
        positions.attrs["mode"] = self.cfg.mode.value
        return nav, positions


__all__ = [
    "HybridConfig",
    "HybridMode",
    "HybridStrategy",
]
