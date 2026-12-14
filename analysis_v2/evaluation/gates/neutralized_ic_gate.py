"""
NeutralizedICGate — 市值/行业中性化后的 IC 门控（修正版）。

修复：
  1. 样本内自动锁定因子方向（或使用 ctx.config["direction"]），避免反向有效因子被误杀；
  2. 增加 Newey-West HAC t 检验门槛（min_nw_t=2.0），防止重叠收益虚高显著性；
  3. 支持 strict_neutralization 开关，防止缺失行业/市值表时静默放水。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from analysis_v2.evaluation.gates.base import Gate
from analysis_v2.evaluation.statistics.significance.dsr import newey_west_tstat

if TYPE_CHECKING:
    from analysis_v2.evaluation.unified_types import GateContext, GateResult


class NeutralizedICGate(Gate):
    """市值/行业中性化 IC 门控（方向对齐 + NW-HAC t 检验）。"""

    def __init__(
        self,
        min_ic: float = 0.015,
        min_nw_t: float = 2.0,
        factors: list[str] | None = None,
        strict_neutralization: bool = False,
        **config: Any,
    ):
        self._min_ic = min_ic
        self._min_nw_t = min_nw_t
        self._factors = factors or ["log_market_cap", "sw_industry_l1"]
        self._strict_neutralization = strict_neutralization
        self._config = config

    @property
    def name(self) -> str:
        return "neutralized_ic"

    def evaluate(self, ctx: GateContext) -> GateResult:
        from analysis_v2.evaluation.unified_types import GateResult as GR

        try:
            from analysis_v2.evaluation.statistics.ic.neutralized_ic import (
                compute_neutralized_ic,
            )

            horizon = int(ctx.config.get("horizon", 5) or 5)
            returns = ctx.returns_panel.get(horizon)
            if returns is None:
                returns = next(iter(ctx.returns_panel.values()), None)
            if ctx.factor_panel is None or returns is None:
                return GR(
                    gate_name=self.name,
                    passed=True,
                    status="SKIPPED",
                    score=0.0,
                    evidence={},
                    warnings=["Missing factor or returns panel"],
                )

            industry_panel = ctx.cache.get("industry_panel")
            market_cap_panel = ctx.cache.get("market_cap_panel")
            neutralized = industry_panel is not None or market_cap_panel is not None

            if self._strict_neutralization and not neutralized:
                return GR(
                    gate_name=self.name,
                    passed=False,
                    score=0.0,
                    evidence={"neutralized": False, "strict_neutralization": True},
                    warnings=["strict_neutralization=True 但缺失 industry/market_cap 面板"],
                )

            # 样本内前半段锁定方向，防止反向因子被误杀
            explicit_dir = ctx.config.get("direction")
            if explicit_dir in (1, -1):
                direction = int(explicit_dir)
            else:
                from analysis_v2.core.ic_core import cross_sectional_ic

                raw_s = cross_sectional_ic(ctx.factor_panel, returns).dropna()
                if len(raw_s) >= 20:
                    half = max(len(raw_s) // 2, 1)
                    is_m = float(raw_s.iloc[:half].mean())
                    ref = is_m if abs(is_m) > 1e-8 else float(raw_s.mean())
                    direction = 1 if ref >= 0 else -1
                else:
                    direction = 1

            aligned_factor = ctx.factor_panel * direction
            result = compute_neutralized_ic(
                aligned_factor,
                returns,
                industry_panel=industry_panel,
                market_cap_panel=market_cap_panel,
            )

            target_ic = float(result.neutral_ic_mean if neutralized else result.raw_ic_mean)
            ic_series = (
                getattr(result, "neutral_ic_series", None)
                if neutralized
                else getattr(result, "raw_ic_series", None)
            )
            nw_t = np.nan
            nw_p = np.nan
            if ic_series is not None and len(ic_series) >= 15:
                nw_t, nw_p, _ = newey_west_tstat(np.asarray(ic_series, dtype=float), max_lag=horizon)

            t_ok = True if not np.isfinite(nw_t) else (nw_t >= self._min_nw_t)
            passed = (target_ic >= self._min_ic) and t_ok

            warnings = list(result.failure_reasons)
            if not neutralized:
                warnings.append(
                    "No industry/market_cap panel in ctx.cache — checked aligned raw IC instead of neutralized IC"
                )
            if np.isfinite(nw_t) and nw_t < self._min_nw_t:
                warnings.append(f"Neutralized NW-HAC t={nw_t:.2f} < {self._min_nw_t}")

            ctx.cache["aligned_direction"] = direction
            return GR(
                gate_name=self.name,
                passed=bool(passed),
                score=target_ic,
                evidence={
                    "min_ic": self._min_ic,
                    "min_nw_t": self._min_nw_t,
                    "direction": direction,
                    "horizon": horizon,
                    "factors": self._factors,
                    "neutralized": neutralized,
                    "neutral_nw_t": float(nw_t) if np.isfinite(nw_t) else None,
                    "neutral_nw_p": float(nw_p) if np.isfinite(nw_p) else None,
                    **result.to_dict(),
                },
                warnings=warnings,
                payload=result,
            )
        except Exception as e:
            return GR(
                gate_name=self.name,
                passed=False,
                status="ERROR",
                score=0.0,
                evidence={},
                warnings=[str(e)],
            )
