"""ExecutionLagGate — 执行延迟压力 + Block Bootstrap 稳健性门控。

检验因子信号在实盘落地时的两类核心风险：
  1. 执行延迟留存：T+1 开盘买入（open[t+1]->open[t+1+h]）留存率 ≥ 65%，
     T+2 滞后执行（close[t+2]->close[t+2+h]）留存率 ≥ 45%，防止信号只存在于收盘竞价瞬间；
  2. 10 日 Stationary Block Bootstrap 95% 置信下界 > 0，防止少数极端行情撑起均值。
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from analysis_v2.evaluation.gates.base import Gate

if TYPE_CHECKING:
    from analysis_v2.evaluation.unified_types import GateContext, GateResult


def _block_bootstrap_ci_low(x: np.ndarray, block_size: int = 10, n_boot: int = 200, seed: int = 42) -> float:
    arr = np.asarray(x, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 30:
        return float("nan")
    rng = np.random.default_rng(seed)
    n_blocks = int(math.ceil(n / block_size))
    max_start = max(n - block_size, 1)
    starts = rng.integers(0, max_start, size=(n_boot, n_blocks))
    offsets = np.arange(block_size)[None, None, :]
    idx = (starts[:, :, None] + offsets).reshape(n_boot, -1)[:, :n]
    means = np.mean(arr[idx], axis=1)
    return float(np.percentile(means, 5))


class ExecutionLagGate(Gate):
    """T+1 开盘 / T+2 滞后执行压力与 Block Bootstrap 稳健性门控。"""

    severity = "blocking"

    def __init__(
        self,
        min_t1_open_retention: float = 0.65,
        min_t2_lag_retention: float = 0.45,
        block_size: int = 10,
        n_boot: int = 200,
        **config: Any,
    ):
        self._min_t1 = min_t1_open_retention
        self._min_t2 = min_t2_lag_retention
        self._block_size = block_size
        self._n_boot = n_boot
        self._config = config

    @property
    def name(self) -> str:
        return "execution_lag"

    def evaluate(self, ctx: GateContext) -> GateResult:
        from analysis_v2.core.ic_core import cross_sectional_ic
        from analysis_v2.evaluation.unified_types import GateResult as GR

        factor = ctx.factor_panel
        close_df = ctx.close_data
        if factor is None or close_df is None or close_df.empty:
            return GR(
                gate_name=self.name,
                passed=True,
                status="SKIPPED",
                score=0.0,
                evidence={},
                warnings=["Missing factor_panel or close_data for execution lag test"],
            )

        try:
            horizon = int(ctx.config.get("horizon", 5) or 5)
            ret_cc = close_df.pct_change(horizon).shift(-horizon)
            ret_t2 = (close_df.shift(-(horizon + 2)) / close_df.shift(-2)) - 1.0

            open_df = ctx.cache.get("open_panel")
            if isinstance(open_df, pd.DataFrame) and not open_df.empty:
                ret_t1_open = (open_df.shift(-(horizon + 1)) / open_df.shift(-1)) - 1.0
            else:
                ret_t1_open = (close_df.shift(-(horizon + 1)) / close_df.shift(-1)) - 1.0

            ic_cc_s = cross_sectional_ic(factor, ret_cc).dropna()
            if len(ic_cc_s) < 30:
                return GR(
                    gate_name=self.name,
                    passed=True,
                    status="SKIPPED",
                    score=0.0,
                    evidence={},
                    warnings=["IC 序列不足 30 日，跳过执行延迟检验"],
                )

            direction = ctx.cache.get("aligned_direction") or ctx.config.get("direction")
            if direction not in (1, -1):
                half = max(len(ic_cc_s) // 2, 1)
                is_m = float(ic_cc_s.iloc[:half].mean())
                ref = is_m if abs(is_m) > 1e-8 else float(ic_cc_s.mean())
                direction = 1 if ref >= 0 else -1
            direction = int(direction)

            ic_cc = float(ic_cc_s.mean() * direction)
            ic_t1 = float(cross_sectional_ic(factor, ret_t1_open).dropna().mean() * direction)
            ic_t2 = float(cross_sectional_ic(factor, ret_t2).dropna().mean() * direction)

            t1_ret = ic_t1 / ic_cc if ic_cc > 1e-4 else 0.0
            t2_ret = ic_t2 / ic_cc if ic_cc > 1e-4 else 0.0
            boot_low = _block_bootstrap_ci_low(
                ic_cc_s.to_numpy(dtype=float) * direction,
                block_size=self._block_size,
                n_boot=self._n_boot,
            )

            lag_ok = (t1_ret >= self._min_t1) and (t2_ret >= self._min_t2)
            boot_ok = np.isfinite(boot_low) and (boot_low > 0.0)
            passed = bool(lag_ok and boot_ok)

            warnings = []
            if not lag_ok:
                warnings.append(
                    f"执行延迟衰减过大: T+1开盘留存={t1_ret:.1%} (门槛{self._min_t1:.0%}), "
                    f"T+2滞后留存={t2_ret:.1%} (门槛{self._min_t2:.0%})"
                )
            if not boot_ok:
                warnings.append(f"Block Bootstrap 95% 置信下界={boot_low:.4f} <= 0")

            return GR(
                gate_name=self.name,
                passed=passed,
                score=float(min(t1_ret, t2_ret)),
                evidence={
                    "direction": direction,
                    "horizon": horizon,
                    "ic_cc": round(ic_cc, 5),
                    "ic_t1_open": round(ic_t1, 5),
                    "ic_t2_lag": round(ic_t2, 5),
                    "t1_open_retention": round(t1_ret, 3),
                    "t2_lag_retention": round(t2_ret, 3),
                    "block_boot_ci_low": round(boot_low, 5) if np.isfinite(boot_low) else None,
                },
                warnings=warnings,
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
