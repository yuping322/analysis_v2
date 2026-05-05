"""Realtime 模块 - 实时行情数据管道

提供逐笔成交缓冲区、K线合成、信号桥接等实时数据处理能力。

用法:
    from analysis_v2.realtime import TickEvent, BarEvent, TickBuffer
"""

from .types import TickEvent, BarEvent, QuoteEvent
from .tick_buffer import TickBuffer
from .bar_builder import BarBuilder
from .signal_runner import RealtimeSignalRunner, HybridDataSource
from .accumulating_data_source import AccumulatingDataSource
from .replay_verifier import ReplayVerifier, ComparisonReport

__all__ = [
    "TickEvent",
    "BarEvent",
    "QuoteEvent",
    "TickBuffer",
    "BarBuilder",
    "RealtimeSignalRunner",
    "HybridDataSource",
    "AccumulatingDataSource",
    "ReplayVerifier",
    "ComparisonReport",
]
