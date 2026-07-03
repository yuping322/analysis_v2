"""
DiscreteRegimeOverlay — vendored from v2/synthesis/regime_overlay.py.

2D state machine (volatility × trend) with YAML config.
"""

from __future__ import annotations

"""
DiscreteRegimeOverlay — vendored from v2/synthesis/regime_overlay.py.

2D state machine (volatility × trend) with YAML config.
"""


"""DiscreteRegimeOverlay — 透明二维状态机（替代 SoftRegimeOverlay）。

维度1 波动: 中证800 60d 已实现波动率 vs 5 年分位
维度2 趋势: 指数 efficiency_ratio_20

规则 ≤5 条，写死在 `regime_overlay_cfg.yaml` 中。
输出:
  - position_pct: 仓位比例
  - factor_weights: 各配料权重
  - state_str: 当前状态描述
  - action_str: 触发动作描述

验收：
  - 加到 BASELINE-1 后费后 IR 不降
  - 超额最大回撤收窄 ≥ 2pp
  - 不达标则删除（硬性条件）
"""


import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)

CFG_DIR = Path(__file__).resolve().parent
CFG_PATH = CFG_DIR / "regime_overlay_cfg.yaml"


def load_cfg() -> dict[str, Any]:
    with open(CFG_PATH) as f:
        return yaml.safe_load(f)["regime_v1"]


def compute_efficiency_ratio(close: pd.Series, window: int = 20) -> pd.Series:
    """效率比 ER = 方向 / 路径 = |close - close.shift(n)| / sum(|ret|)"""
    direction = (close - close.shift(window)).abs()
    path = close.diff().abs().rolling(window).sum()
    return direction / path.replace(0, np.nan)


class DiscreteRegimeOverlay:
    """透明二维状态机。"""

    def __init__(self, cfg: dict[str, Any] | None = None):
        self.cfg = cfg or load_cfg()
        self._state: dict[str, str] = {}
        self._action: dict[str, Any] = {}

    def classify_volatility(self, vol_series: pd.Series) -> str:
        cfg_v = self.cfg["volatility"]
        pct = vol_series.rank(pct=True).iloc[-1] * 100
        if pct > cfg_v["high_threshold_pct"]:
            return "high"
        if pct < cfg_v["low_threshold_pct"]:
            return "low"
        return "normal"

    def classify_trend(self, er_series: pd.Series) -> str:
        er = er_series.dropna().iloc[-1] if not er_series.dropna().empty else 0.0
        cfg_t = self.cfg["trend"]
        return "trending" if er > cfg_t["er_threshold"] else "choppy"

    def resolve_state(
        self, benchmark_close: pd.Series
    ) -> dict[str, Any]:
        """输入中证800日收盘价序列，返回当前状态 + 动作。"""
        cfg_v = self.cfg["volatility"]
        cfg_t = self.cfg["trend"]

        # 波动率
        log_ret = np.log(benchmark_close / benchmark_close.shift(1))
        rolling_vol = log_ret.rolling(cfg_v["lookback_days"]).std()

        vol_state = self.classify_volatility(rolling_vol)

        # 趋势
        er = compute_efficiency_ratio(benchmark_close, cfg_t["er_window"])
        trend_state = self.classify_trend(er)

        self._state = {"volatility": vol_state, "trend": trend_state}

        # 匹配规则
        for rule in self.cfg["rules"]:
            cond_vol: str = rule["conditions"]["volatility"]
            cond_trend: str = rule["conditions"]["trend"]
            vol_match = cond_vol == "*" or cond_vol == vol_state
            trend_match = cond_trend == "*" or cond_trend == trend_state
            if vol_match and trend_match:
                self._action = rule["actions"]
                break
        else:
            self._action = {"position_pct": 1.0, "factor_weights": {}}

        state_str = f"vol={vol_state}, trend={trend_state}"
        action_str = f"position={self._action.get('position_pct', 1.0):.0%}"
        fw = self._action.get("factor_weights", {})
        if fw:
            action_str += f", weights={fw}"

        return {
            "state": self._state,
            "position_pct": self._action.get("position_pct", 1.0),
            "factor_weights": self._action.get("factor_weights", {}),
            "state_str": state_str,
            "action_str": action_str,
        }

    @property
    def state_str(self) -> str:
        return f"vol={self._state.get('volatility', '?')}, trend={self._state.get('trend', '?')}"
