"""Gated composite factor builder.

Allows conditionally including factors based on gate factor values.
And provides composite factor search CLI integration.

Example:
    gate_cfg = GatedConfig(
        gates={"champion_gen_1": GateCondition("bbic", "gt", 0)},
        weights={"champion_gen_1": 0.3, "champion_gen_2": 0.3, "champion_gen_3": 0.4},
    )
    builder = GatedCompositeBuilder(gate_cfg)
    composite = builder.build(factor_panels)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

GateOp = Literal["gt", "lt", "gte", "lte", "eq", "neq", "isna", "notna"]


@dataclass
class GateCondition:
    """A single gate condition.

    factor: name of the factor to use as gate
    op: comparison operator
    value: threshold value

    Example: GateCondition("bbic", "gt", 0)
    Meaning: only include target factor when bbic > 0
    """

    factor: str
    op: GateOp = "gt"
    value: float = 0.0

    def evaluate(self, series: pd.Series) -> pd.Series:
        ops = {
            "gt": series > self.value,
            "lt": series < self.value,
            "gte": series >= self.value,
            "lte": series <= self.value,
            "eq": series == self.value,
            "neq": series != self.value,
            "isna": series.isna(),
            "notna": series.notna(),
        }
        result = ops.get(self.op)
        if result is None:
            msg = f"Unknown gate op: {self.op}"
            raise ValueError(msg)
        return result


@dataclass
class GatedConfig:
    """Gated composite configuration.

    gates: {target_factor: GateCondition} — conditions for each factor
    weights: {factor_name: float} — base weights (applied only when gate passes)
    default_weight: float = 0.0  — weight when gate fails (0 = exclude)
    normalize: str = "rank"  — "rank", "zscore", or "raw"
    """

    gates: dict[str, GateCondition] = field(default_factory=dict)
    weights: dict[str, float] = field(default_factory=dict)
    default_weight: float = 0.0
    normalize: str = "rank"

    def __post_init__(self):
        valid = {"rank", "zscore", "raw"}
        if self.normalize not in valid:
            msg = f"normalize must be one of {valid}, got {self.normalize!r}"
            raise ValueError(msg)


class GatedCompositeBuilder:
    """Gated composite factor builder.

    Only includes factors when their gate condition is met.
    Supports single/double gating.
    """

    def __init__(self, config: GatedConfig):
        self.config = config

    def build(
        self,
        factor_panels: dict[str, pd.DataFrame],
    ) -> pd.DataFrame:
        """Build gated composite factor panel.

        For each date in the intersection of all panels:
        1. Normalize each factor (rank or zscore)
        2. Check gate condition for each factor
        3. Apply weight if gate passes, else default_weight
        4. Weighted sum across factors

        Returns date×symbol DataFrame of composite scores.
        """
        factor_names, gate_factor_names = self._resolve_factor_names(factor_panels)
        dates, symbols = self._intersect_axes(
            factor_panels, factor_names, gate_factor_names
        )

        normalized = {
            n: self._normalize(factor_panels[n].loc[dates, symbols])
            for n in factor_names
        }
        gate_results = self._build_gates(factor_panels, factor_names, dates, symbols)

        composite, weight_sum = self._weighted_combine(normalized, gate_results)
        composite = self._renormalize(composite, weight_sum)
        return composite.rank(axis=1, pct=True)

    def _resolve_factor_names(self, factor_panels):
        """Resolve overlapping factor and gate names from config."""
        config = self.config
        factor_names = [f for f in config.weights if f in factor_panels]
        if not factor_names:
            msg = "No overlapping factors between weights and factor_panels"
            raise ValueError(msg)
        gate_factor_names = {
            g.factor for fn, g in config.gates.items() if fn in factor_names
        }
        for gf in gate_factor_names:
            if gf not in factor_panels:
                msg = f"Gate factor {gf!r} not found in factor_panels"
                raise KeyError(msg)
        return factor_names, gate_factor_names

    def _intersect_axes(self, factor_panels, factor_names, gate_factor_names):
        """Intersect dates and symbols across all factors and gates."""
        common_dates = None
        common_symbols = None
        for name in set(factor_names) | gate_factor_names:
            p = factor_panels[name]
            if common_dates is None:
                common_dates = set(p.index)
                common_symbols = set(p.columns)
            else:
                common_dates &= set(p.index)  # type: ignore[unreachable]
                common_symbols &= set(p.columns)
        if not common_dates or not common_symbols:
            msg = "No overlapping dates or symbols among factor panels"
            raise ValueError(msg)
        return sorted(common_dates), sorted(common_symbols)

    def _build_gates(self, factor_panels, factor_names, dates, symbols):
        """Build gate pass/fail masks for each factor."""
        config = self.config
        results = {}
        for fn_name in factor_names:
            if fn_name in config.gates:
                gate = config.gates[fn_name]
                gp = factor_panels[gate.factor].loc[dates, symbols]
                results[fn_name] = gate.evaluate(gp).astype(float)
            else:
                results[fn_name] = pd.DataFrame(1.0, index=dates, columns=symbols)
        return results

    def _weighted_combine(self, normalized, gate_results):
        """Weighted sum of normalized factor values gated by pass/fail masks."""
        config = self.config
        first_panel = next(iter(normalized.values()))
        composite = pd.DataFrame(
            0.0, index=first_panel.index, columns=first_panel.columns
        )
        weight_sum = pd.DataFrame(
            0.0, index=first_panel.index, columns=first_panel.columns
        )
        for name in config.weights:
            if name not in normalized:
                continue
            w = config.weights[name]
            mask = gate_results[name]
            contribution = normalized[name] * w * mask
            composite += contribution.fillna(0)
            weight_sum += mask * abs(w)
        return composite, weight_sum

    def _renormalize(self, composite, weight_sum):
        """Divide by effective weight sum and mask out all-zero rows."""
        ws = weight_sum.replace(0, np.nan)
        for col in ws.columns:
            wcol = ws[col]
            if wcol.notna().any():
                composite[col] = composite[col] / wcol.where(wcol.notna(), 1)
        return composite.where(ws.notna(), np.nan)

    def _normalize(self, panel: pd.DataFrame) -> pd.DataFrame:
        if self.config.normalize == "rank":
            return panel.rank(axis=1, pct=True)
        if self.config.normalize == "zscore":
            mean = panel.mean(axis=1)
            std = panel.std(axis=1).replace(0, np.nan)
            return panel.sub(mean, axis=0).div(std, axis=0)
        return panel  # raw

    def _check_gate(
        self,
        gate: GateCondition,
        gate_values: pd.Series,
    ) -> pd.Series:
        """Check gate condition for a single date.

        Returns boolean Series (True = gate passes).
        """
        return gate.evaluate(gate_values)


@dataclass
class CompositeSearchConfig:
    """Configuration for composite factor search.

    factor_pool: list[str] — candidate factors to search
    weight_methods: list[Literal["equal", "ic_weighted", "custom"]] — methods to try
    gate_configs: list[GatedConfig] — gate variants to try
    top_k: int = 5  — evaluate top K factor combinations
    """

    factor_pool: list[str] = field(default_factory=list)
    weight_methods: list[str] = field(default_factory=lambda: ["equal", "ic_weighted"])
    gate_configs: list[GatedConfig] = field(default_factory=list)
    top_k: int = 5


def _cross_sectional_ic(
    factor: pd.DataFrame,
    forward_return: pd.DataFrame,
    min_stocks: int = 10,
) -> pd.Series:
    """Cross-sectional rank IC (Spearman correlation) per date.

    Modelled after analysis_v2.core.ic_core.cross_sectional_ic.
    """
    common_dates = factor.index.intersection(forward_return.index)
    ic_values = []
    for dt in common_dates:
        f = factor.loc[dt].dropna()
        r = forward_return.loc[dt]
        valid = f.index.intersection(r.index)
        if len(valid) < min_stocks:
            continue
        f_sub = f[valid]
        r_sub = r[valid]
        corr = f_sub.corr(r_sub, method="spearman")
        if np.isfinite(corr):
            ic_values.append(corr)
    return pd.Series(ic_values, index=common_dates[: len(ic_values)])


def _summarize_ic(ic: pd.Series, method: str, factors: str) -> dict:
    """Build a result row from an IC series."""
    return {
        "method": method,
        "factors": factors,
        "ic_mean": ic.mean(),
        "ic_std": ic.std(),
        "ic_ir": ic.mean() / ic.std() if ic.std() > 0 else 0.0,
        "ic_count": len(ic),
    }


def search_composite_factors(
    factor_panels: dict[str, pd.DataFrame],
    returns_panel: pd.DataFrame,
    config: CompositeSearchConfig,
) -> pd.DataFrame:
    """Search for best composite factor combinations.

    Evaluates:
    - Equal-weighted composites
    - IC-weighted composites
    - Gate-conditioned composites

    Returns DataFrame with columns: method, factors, ic_mean, ic_ir, sharpe
    """
    pool = [f for f in config.factor_pool if f in factor_panels]
    if len(pool) < 2:
        msg = f"Need at least 2 factors in pool, got {len(pool)}"
        raise ValueError(msg)

    results = []
    results.extend(_try_equal_weighted(pool, factor_panels, returns_panel, config))
    results.extend(_try_ic_weighted(pool, factor_panels, returns_panel, config))
    results.extend(_try_gate_configs(factor_panels, returns_panel, config))

    columns = ["method", "factors", "ic_mean", "ic_std", "ic_ir", "ic_count"]
    if not results:
        return pd.DataFrame(columns=columns)

    df = pd.DataFrame(results)
    df = df.sort_values("ic_ir", ascending=False).reset_index(drop=True)
    if config.top_k > 0:
        df = df.head(config.top_k)
    return df


def _try_equal_weighted(pool, factor_panels, returns_panel, config):
    if "equal" not in config.weight_methods:
        return []
    ew = {f: 1.0 / len(pool) for f in pool}
    composite = GatedCompositeBuilder(GatedConfig(weights=ew)).build(factor_panels)
    ic = _cross_sectional_ic(composite, returns_panel)
    if len(ic) <= 5:
        return []
    return [_summarize_ic(ic, "equal", "+".join(pool))]


def _try_ic_weighted(pool, factor_panels, returns_panel, config):
    if "ic_weighted" not in config.weight_methods:
        return []
    base_ics = {}
    for fname in pool:
        ic = _cross_sectional_ic(factor_panels[fname], returns_panel)
        if len(ic) > 5:
            base_ics[fname] = ic.mean()
    if not base_ics:
        return []
    total_abs = sum(abs(v) for v in base_ics.values())
    if total_abs <= 0:
        return []
    iw = {f: abs(v) / total_abs for f, v in base_ics.items()}
    composite = GatedCompositeBuilder(GatedConfig(weights=iw)).build(factor_panels)
    ic = _cross_sectional_ic(composite, returns_panel)
    if len(ic) <= 5:
        return []
    return [_summarize_ic(ic, "ic_weighted", "+".join(pool))]


def _try_gate_configs(factor_panels, returns_panel, config):
    results = []
    for gcfg in config.gate_configs:
        try:
            composite = GatedCompositeBuilder(gcfg).build(factor_panels)
        except Exception as e:
            logger.warning("Gate config failed: %s", e)
            continue
        ic = _cross_sectional_ic(composite, returns_panel)
        if len(ic) <= 5:
            continue
        gate_desc = ";".join(
            f"{k}:{v.factor}{v.op}{v.value}" for k, v in gcfg.gates.items()
        )
        results.append(
            _summarize_ic(ic, f"gated({gate_desc})", "+".join(gcfg.weights.keys()))
        )
    return results


def build_composite_from_config(
    factor_panels: dict[str, pd.DataFrame],
    weights: dict[str, float],
    gates: dict[str, GateCondition] | None = None,
    normalize: str = "rank",
) -> pd.DataFrame:
    """Convenience function to quickly build a composite.

    Usage:
        composite = build_composite_from_config(
            {"f1": p1, "f2": p2},
            {"f1": 0.5, "f2": 0.5},
            normalize="zscore",
        )
    """
    cfg = GatedConfig(
        gates=gates or {},
        weights=weights,
        normalize=normalize,
    )
    return GatedCompositeBuilder(cfg).build(factor_panels)
