"""
WQGate — WQ Brain IS 验证桥接。

调用 WQ BRAIN 的 IS 验证 API（或 mock 模式），
判断因子能否通过外部平台验证。

三种模式:
  - off (默认): 不验证，直接跳过（passed=True, score=0.0）
  - mock: 随机生成符合 WQ 量级的 Sharpe/Fitness — 已废弃，仅为兼容保留
  - live: 通过 HTTP 调用真实 WQ API
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
from typing import TYPE_CHECKING

from analysis_v2.core.ic_core import cross_sectional_ic
from analysis_v2.evaluation.gates.base import Gate

if TYPE_CHECKING:
    from analysis_v2.evaluation.unified_types import GateContext, GateResult

logger = logging.getLogger(__name__)


class WQGate(Gate):
    """WQ Brain IS 验证桥接 Gate。

    protocol/v1.yaml 未涵盖外部平台验证，定为 advisory。
    """

    severity = "advisory"

    def __init__(
        self,
        api_url: str = "",
        api_key: str = "",
        mode: str = "off",
        min_sharpe: float = 1.0,
    ):
        self.api_url = api_url
        self.api_key = api_key
        self.mode = mode
        self.min_sharpe = min_sharpe

    @property
    def name(self) -> str:
        return "wq"

    def evaluate(self, ctx: GateContext) -> GateResult:
        if self.mode == "live":
            return self._evaluate_live(ctx)
        if self.mode == "mock":
            logger.warning(
                "WQGate mode='mock' is deprecated and generates synthetic "
                "Sharpe/Fitness scores; pass mode='off' (default) to skip "
                "the gate or mode='live' for a real WQ API check."
            )
            return self._evaluate_mock(ctx)
        return self._evaluate_off()

    def _evaluate_off(self) -> GateResult:
        from analysis_v2.evaluation.unified_types import GateResult

        return GateResult(
            gate_name=self.name,
            passed=True,
            score=0.0,
            evidence={"mode": "off"},
        )

    def _evaluate_mock(self, ctx: GateContext) -> GateResult:
        """模拟 WQ Brain 响应。

        从因子 IC 均值和波动率生成合理范围的 WQ 指标。
        """
        factor_panel = ctx.factor_panel
        horizon = ctx.config.get("horizon", 1)

        returns_panel = ctx.returns_panel.get(horizon) if ctx.returns_panel else None
        if returns_panel is None and ctx.returns_panel:
            returns_panel = next(iter(ctx.returns_panel.values()))

        n_obs = 0
        if (
            returns_panel is not None
            and not factor_panel.empty
            and not returns_panel.empty
        ):
            ic_series = cross_sectional_ic(factor_panel, returns_panel).dropna()
            n_obs = len(ic_series)
        else:
            ic_series = None

        if ic_series is None or len(ic_series) < 10:
            ic_mean = 0.0
            ic_std = 1.0
        else:
            ic_mean = float(ic_series.mean())
            ic_std = float(ic_series.std())

        # 用因子名称+universe 做确定性种子
        seed_str = f"{ctx.universe}_{ic_mean:.6f}_{horizon}"
        seed = int(hashlib.md5(seed_str.encode()).hexdigest()[:8], 16)
        rng = random.Random(seed)

        # WQ 级别的 Sharpe 通常在 0.5~2.0 之间
        wq_sharpe = max(0.0, rng.gauss(1.2 + abs(ic_mean) * 5, 0.4))
        wq_sharpe = round(min(wq_sharpe, 2.5), 3)

        # Fitness 通常在 0.3~1.5 之间
        wq_fitness = max(0.0, rng.gauss(0.8 + abs(ic_mean) * 3, 0.3))
        wq_fitness = round(min(wq_fitness, 1.8), 3)

        wq_pass = wq_sharpe >= self.min_sharpe

        raw_response = {
            "is_sharpe": wq_sharpe,
            "fitness": wq_fitness,
            "pass": wq_pass,
            "mode": "mock",
            "n_ic_obs": n_obs,
        }

        evidence = {
            "wq_sharpe": wq_sharpe,
            "wq_fitness": wq_fitness,
            "wq_pass": wq_pass,
            "mode_used": "mock",
            "raw_response": raw_response,
            "ic_mean": round(ic_mean, 6),
        }

        recommendations: list[str] = []
        if wq_pass:
            recommendations.append("WQ IS 验证通过，进入 Cloud OOS 跟踪")
        else:
            recommendations.append(
                f"WQ Sharpe {wq_sharpe:.3f} < {self.min_sharpe}，检查因子方向/表达式"
            )
            if abs(ic_mean) < 0.01:
                recommendations.append("因子 IC 接近零，考虑改用更显著的算子结构")

        from analysis_v2.evaluation.unified_types import GateResult

        return GateResult(
            gate_name=self.name,
            passed=wq_pass,
            score=min(1.0, wq_sharpe / 2.0) if wq_sharpe > 0 else 0.0,
            evidence=evidence,
            recommendations=recommendations,
        )

    def _evaluate_live(self, ctx: GateContext) -> GateResult:
        """通过 HTTP 调用真实 WQ API。"""
        if not self.api_url:
            return self._error_result("live mode requires api_url")

        expression = ctx.cache.get("expression", "")
        if not expression:
            return self._error_result("live mode requires expression in cache")

        try:
            import urllib.request

            payload = json.dumps(
                {
                    "expression": expression,
                    "universe": ctx.universe,
                    "horizon": ctx.config.get("horizon", 1),
                }
            ).encode()

            req = urllib.request.Request(
                self.api_url,
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                method="POST",
            )

            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode())

            wq_sharpe = float(data.get("sharpe", 0.0))
            wq_fitness = float(data.get("fitness", 0.0))
            wq_pass = data.get("pass", False)

            from analysis_v2.evaluation.unified_types import GateResult

            return GateResult(
                gate_name=self.name,
                passed=bool(wq_pass),
                score=min(1.0, wq_sharpe / 2.0),
                evidence={
                    "wq_sharpe": wq_sharpe,
                    "wq_fitness": wq_fitness,
                    "wq_pass": wq_pass,
                    "mode_used": "live",
                    "raw_response": data,
                },
            )
        except Exception as e:
            logger.warning("WQ live API call failed: %s", e)
            return self._error_result(str(e))

    def _error_result(self, msg: str) -> GateResult:
        from analysis_v2.evaluation.unified_types import GateResult

        return GateResult(
            gate_name=self.name,
            passed=False,
            score=0.0,
            warnings=[msg],
        )
