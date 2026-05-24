"""
SignalAccumulator - 跨扫描周期信号累积器（可选）。

解决多信号间歇性触发的问题：
  信号 A 在 T=0 触发，信号 B 在 T=3 才触发。
  默认引擎每次 scan() 独立投票，两个信号永远无法同时参与决策。

SignalAccumulator 将信号保留在缓冲区内，每周期衰减强度，
使得不同时刻触发的信号仍能在后续周期中被合并投票。

用法:
  from analysis_v2.timing_engine.signal_accumulator import SignalAccumulator
  acc = SignalAccumulator(window=5, decay=0.6, expire_strength=0.1)
  TimingEngine(..., accumulator_config={...})
"""

from __future__ import annotations

import logging
import threading

from ..core.types import SignalResult

logger = logging.getLogger(__name__)


class SignalAccumulator:
    """跨周期信号累积器，带强度衰减。

    每个 feed() 调用：
      1. 已有信号 age+1，age >= window 则过期移除
      2. 新信号插入/刷新（age=0）
      3. 返回所有活跃信号（强度已衰减）
    """

    def __init__(
        self, window: int = 3, decay: float = 0.5, expire_strength: float = 0.1
    ):
        """
        Args:
            window: 信号最大存活周期数
            decay:  每周期强度衰减系数 (0~1)
            expire_strength: 强度低于此值直接移除（应低于 VotingAggregator 的 strength_threshold）

        Note:
            expire_strength 与投票器的 strength_threshold 是两层过滤：
            accumulator 过期强度 = 信号"完全死亡"的底线，
            voting 阈值 = 信号"足够强才参与投票"的门槛。
            被 accumulator 保留但低于投票阈值的信号，会被 Voter 标为 hold。
        """
        if not 0 < decay <= 1:
            raise ValueError(f"decay must be in (0, 1], got {decay}")
        self._window = window
        self._decay = decay
        self._expire_strength = expire_strength
        # Per-symbol state: {symbol: {(signal_name, direction): SignalResult}}
        self._signals: dict[str, dict[tuple[str, str], SignalResult]] = {}
        self._ages: dict[str, dict[tuple[str, str], int]] = {}
        self._lock = threading.Lock()

    def feed(self, symbol: str, new_signals: list[SignalResult]) -> list[SignalResult]:
        """加入新信号，返回当前 symbol 所有活跃（已衰减强度）信号列表。"""
        with self._lock:
            if symbol not in self._signals:
                self._signals[symbol] = {}
                self._ages[symbol] = {}

            # 1. 已有信号 age +1
            for key in self._ages[symbol]:
                self._ages[symbol][key] += 1

            # 2. 新信号插入/刷新同名同向信号
            for sig in new_signals:
                key = (sig.signal_name, sig.direction)
                self._signals[symbol][key] = sig
                self._ages[symbol][key] = 0

            # 3. 构建结果 + 清理过期
            result: list[SignalResult] = []
            for key, sig in list(self._signals[symbol].items()):
                age = self._ages[symbol][key]
                if age >= self._window:
                    del self._signals[symbol][key]
                    del self._ages[symbol][key]
                    continue
                decayed = sig.strength * (self._decay**age)
                if decayed < self._expire_strength:
                    del self._signals[symbol][key]
                    del self._ages[symbol][key]
                    logger.debug(
                        "Signal expired: %s strength=%.3f age=%d", key, decayed, age
                    )
                    continue
                result.append(
                    SignalResult(
                        symbol=sig.symbol,
                        signal_name=sig.signal_name,
                        signal_type=sig.signal_type,
                        direction=sig.direction,
                        strength=decayed,
                        date=sig.date,
                        metadata=dict(
                            sig.metadata, original_strength=sig.strength, age=age
                        ),
                    )
                )

            if not self._signals[symbol]:
                del self._signals[symbol]
                del self._ages[symbol]

        return result

    def clear(self, symbol: str | None = None) -> None:
        """清空指定 symbol 或全部缓冲。"""
        with self._lock:
            if symbol is None:
                self._signals.clear()
                self._ages.clear()
            else:
                for key in list(self._signals.keys()):
                    if key == symbol:
                        del self._signals[key]
                        del self._ages[key]

    @property
    def size(self) -> int:
        """返回所有活跃信号的总数。"""
        with self._lock:
            return sum(len(v) for v in self._signals.values())

    def __repr__(self) -> str:
        with self._lock:
            n_sig = sum(len(v) for v in self._signals.values())
        return (
            f"SignalAccumulator(window={self._window}, decay={self._decay}, "
            f"expire_strength={self._expire_strength}, active={n_sig})"
        )
