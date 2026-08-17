"""ETF 动量轮动 + 择时门控策略 — 27 ETF 池。

管道:
    1. 从 27 ETF 池计算 20 日动量信号。
    2. 取动量前 N 只 ETF 候选。
    3. 应用顶部择时门控（北向资金 / RSRS / 无）。
    4. 等权持仓。
    5. 月频调仓。

继承 :class:`BaseStrategy`，遵循 ``generate_signals`` / ``get_weights`` 契约。
"""

from __future__ import annotations

import logging
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from .base import BaseStrategy
from .etf_common import top_n_symbols, trailing_momentum
from .registry import StrategyMeta, strategy_registry

logger = logging.getLogger(__name__)

# ── 默认配置 ────────────────────────────────────────────────────────

DEFAULT_ETF_POOL: list[str] = [
    "510300.SH",
    "510050.SH",
    "510500.SH",
    "512100.SH",
    "159915.SZ",
    "588000.SH",
    "512880.SH",
    "512800.SH",
    "512200.SH",
    "512690.SH",
    "159928.SZ",
    "512010.SH",
    "512170.SH",
    "512760.SH",
    "512480.SH",
    "515700.SH",
    "515030.SH",
    "515050.SH",
    "159980.SZ",
    "518880.SH",
    "513100.SH",
    "513500.SH",
    "513050.SH",
    "513180.SH",
    "511010.SH",
    "511220.SH",
    "511880.SH",
]

# 2018 年前已上市（可全样本）
DEFAULT_ETF_POOL_17: list[str] = [
    "510300.SH",
    "510050.SH",
    "510500.SH",
    "159915.SZ",
    "512880.SH",
    "512800.SH",
    "518880.SH",
    "513100.SH",
    "513500.SH",
    "511010.SH",
    "511880.SH",
    "512010.SH",
    "159928.SZ",
    "510150.SH",
    "510880.SH",
]

DEFAULT_CASH_SYMBOL = "511880.SH"


# ── 策略类 ──────────────────────────────────────────────────────────


class ETFMomentumGatedStrategy(BaseStrategy):
    """ETF 动量轮动 + 顶部择时门控。

    配置参数:

    ========================  =======  =========================================
    参数                      默认值    说明
    ========================  =======  =========================================
    ``top_n``                 3        每期持仓 ETF 数量
    ``mom_window``            20       动量窗口（交易日）
    ``gate_type``             "none"   择时门类型: "none"/"north_3d"/"north_10d"/"rsrs"
    ``rebalance_freq``        "M"      调仓频率 ("W"/"M"/"2W")
    ``cash_symbol``           "511880.SH"  现金替代 ETF
    ``hard_stop_pct``         -0.05    硬止损阈值（-5%）
    ``trailing_activation``   0.03     移动止盈激活阈值（+3%）
    ``trailing_distance``     0.02     移动止盈回撤距离（2%）
    ========================  =======  =========================================
    """

    name = "etf_momentum_gated"
    version = "1.0.0"
    author = "analysis_v2"
    description = "27 ETF 动量轮动 + 择时门控（北向/RSRS）+ 移动止盈止损"
    tags: ClassVar[list[str]] = [
        "etf",
        "rotation",
        "momentum",
        "timing",
        "north_money",
        "rsrs",
    ]
    required_config_keys: ClassVar[list[str]] = []

    # ── 策略参数 ────────────────────────────────────────────────────
    top_n: int = 3
    mom_window: int = 20
    gate_type: str = "none"
    rebalance_freq: str = "M"
    cash_symbol: str = DEFAULT_CASH_SYMBOL
    hard_stop_pct: float = -0.05
    trailing_activation: float = 0.03
    trailing_distance: float = 0.02
    use_17_pool: bool = False

    # ── 内部状态 ────────────────────────────────────────────────────
    def __init__(self):
        super().__init__()
        self._positions: dict[str, dict[str, float]] = {}
        self._last_rebalance: str | None = None

    def on_init(self, config: dict) -> None:
        super().on_init(config)
        for key, value in config.items():
            if hasattr(self, key):
                setattr(self, key, value)
        self._positions = {}

    # ── 动量计算 ────────────────────────────────────────────────────

    @staticmethod
    def _compute_momentum(close: pd.DataFrame, window: int) -> pd.Series:
        """计算单期动量: 最新收盘价相对 window 天前的涨幅。"""
        mom = trailing_momentum(close, window, require_full_window=True)
        if mom.empty:
            return mom
        return mom.fillna(-np.inf)

    @staticmethod
    def _top_n_indices(scores: pd.Series, n: int) -> list[str]:
        """Return the top-N symbols by score."""
        return list(top_n_symbols(scores, n))

    # ── 顶部门控 ────────────────────────────────────────────────────

    @staticmethod
    def _load_north_gate(
        n_days: int,
        start: str | None = None,
        end: str | None = None,
    ) -> pd.Series:
        """加载北向资金门控信号。"""
        from analysis_v2.api import north_money_gate

        return north_money_gate(n_days, start or "2018-01-01", end or "2026-06-30")

    @staticmethod
    def _load_rsrs_gate(
        start: str | None = None,
        end: str | None = None,
    ) -> pd.Series:
        """加载 RSRS 门控信号。"""
        from analysis_v2.api import _rsrs_gate_signal

        return _rsrs_gate_signal(start or "2018-01-01", end or "2026-06-30")

    # ── 信号生成 ────────────────────────────────────────────────────

    def generate_signals(self, factor: pd.Series, **kwargs: Any) -> pd.Series:
        """生成 0/1 持仓信号。

        kwargs:
            close (pd.DataFrame): date × ETF 收盘价面板。
            high (pd.DataFrame): date × ETF 最高价面板（用于 trailing stop）。
            low (pd.DataFrame): date × ETF 最低价面板。
            date (str): 当前交易日。
            universe (pd.Index | None): 覆盖 ETF 池。
        """
        close: pd.DataFrame | None = kwargs.get("close")
        high: pd.DataFrame | None = kwargs.get("high")
        date_str: str | None = kwargs.get("date")

        universe: pd.Index | None = kwargs.get("universe")
        if universe is not None and len(universe) > 0:
            symbols = list(universe)
        else:
            symbols = list(
                DEFAULT_ETF_POOL_17 if self.use_17_pool else DEFAULT_ETF_POOL
            )

        if close is None or close.empty:
            return pd.Series(0, index=pd.Index(symbols), dtype=int)

        # 1. 选择数据切片
        if date_str is not None:
            ts = pd.to_datetime(date_str)
            eligible = close.index[close.index <= ts]
            if eligible.empty:
                return pd.Series(0, index=pd.Index(symbols), dtype=int)
            close_slice = close.loc[: eligible[-1]]
        else:
            close_slice = close

        # 2. 计算动量
        close_sub = close_slice.reindex(columns=pd.Index(symbols))
        mom = self._compute_momentum(close_sub, self.mom_window)

        # 3. top-N
        picks = self._top_n_indices(mom.dropna(), self.top_n)

        # 4. 门控
        if self.gate_type != "none" and date_str is not None:
            if "north" in self.gate_type:
                nd = 10 if "10" in self.gate_type else 3
                gate = self._load_north_gate(nd)
                if date_str in gate.index and gate.loc[date_str] == 0:
                    picks = []
            elif self.gate_type == "rsrs":
                rsrs = self._load_rsrs_gate()
                if date_str in rsrs.index:
                    val = rsrs.loc[date_str]
                    if not pd.isna(val) and val < -0.7:
                        picks = []

        # 5. 构建信号
        signals = pd.Series(0, index=pd.Index(symbols), dtype=int)
        for sym in picks:
            signals.loc[sym] = 1

        # 6. 更新追踪仓位
        self._positions = {}
        for sym in picks:
            if sym in close_slice.columns and not close_slice[sym].empty:
                px = close_slice[sym].iloc[-1]
                if pd.notna(px) and px > 0:
                    self._positions[sym] = {
                        "entry": px,
                        "high_since": px,
                    }

        return signals

    # ── 权重分配 ────────────────────────────────────────────────────

    def get_weights(self, signals: pd.Series, **kwargs: Any) -> pd.Series:
        selected = signals[signals > 0]
        weights = pd.Series(0.0, index=signals.index)
        if selected.empty:
            return weights
        per = 1.0 / len(selected)
        for sym in selected.index:
            weights[sym] = per
        return weights

    # ── 生命周期 ────────────────────────────────────────────────────

    def on_data(self, data: pd.DataFrame, date: str) -> None:
        """日间 trailing stop 检查（可选实现）。"""
        if not self._positions:
            return

        ts = pd.to_datetime(date)
        for sym in list(self._positions.keys()):
            pos = self._positions[sym]
            # 更新当前价和最高价
            if sym in data.columns:
                px = (
                    data[sym].iloc[-1]
                    if isinstance(data, pd.DataFrame)
                    else float(data[sym])
                )
                if pd.notna(px) and px > pos["high_since"]:
                    pos["high_since"] = px

    def on_stop(self) -> None:
        self._positions = {}


# ── 自动注册 ──────────────────────────────────────────────────────────

strategy_registry.register(
    ETFMomentumGatedStrategy,
    name=ETFMomentumGatedStrategy.name,
    metadata=StrategyMeta(
        name=ETFMomentumGatedStrategy.name,
        version=ETFMomentumGatedStrategy.version,
        strategy_class=(
            f"{ETFMomentumGatedStrategy.__module__}."
            f"{ETFMomentumGatedStrategy.__qualname__}"
        ),
        author=ETFMomentumGatedStrategy.author,
        description=ETFMomentumGatedStrategy.description,
        tags=list(ETFMomentumGatedStrategy.tags),
    ),
)

__all__ = ["DEFAULT_ETF_POOL", "DEFAULT_ETF_POOL_17", "ETFMomentumGatedStrategy"]
