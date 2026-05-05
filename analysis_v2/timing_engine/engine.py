"""
TimingEngine - 实时择时引擎主控制器

纯逻辑层，无 I/O、无调度、无输出耦合。
统一 scan() 入口，不区分 daemon/live 模式。
"""

from dataclasses import dataclass, field
import datetime
import logging
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from .config import (
    DEFAULT_WATCHLIST,
    INTRADAY_SIGNALS,
    MINUTE_SIGNALS,
    MINUTE_SIGNAL_WEIGHTS,
    PRE_MARKET_SIGNALS,
    RESONANCE_PAIRS,
    SIGNAL_WEIGHTS,
    VoteThresholds,
    vote_thresholds as default_thresholds,
)
from .cross_validator import CrossValidator, ResonanceResult
from .minute_orchestrator import MinuteSignalOrchestrator
from .orchestrator import SignalOrchestrator, SignalResult
from .position_monitor import Position, PositionMonitor, PositionUpdate
from .voting import TradingDecision, VoteSummary, VotingAggregator

logger = logging.getLogger(__name__)


@dataclass
class ScanResult:
    """统一扫描结果：合并分钟级和日线级两份投票。"""
    symbol: str
    timestamp: str                         # "YYYY-MM-DD HH:MM"
    # 分钟信号
    minute_signals: List[SignalResult] = field(default_factory=list)
    minute_summary: Optional[VoteSummary] = None
    minute_decision: Optional[TradingDecision] = None
    # 日线信号
    daily_signals: List[SignalResult] = field(default_factory=list)
    daily_summary: Optional[VoteSummary] = None
    daily_decision: Optional[TradingDecision] = None
    # 持仓动作
    position_updates: List[PositionUpdate] = field(default_factory=list)
    # 合并决策（由 calc_direction 生成）
    direction: str = "neutral"             # "bullish" | "bearish" | "neutral"
    confidence: float = 0.0

    def calc_direction(self) -> None:
        """将分钟和日线两个决策合并为一个方向。"""
        minute_dir = self.minute_decision.direction if self.minute_decision else "neutral"
        daily_dir = self.daily_decision.direction if self.daily_decision else "neutral"

        dir_score = {"bullish": 1, "bearish": -1, "neutral": 0}
        total = dir_score.get(minute_dir, 0) + dir_score.get(daily_dir, 0)

        if total > 0:
            self.direction = "bullish"
        elif total < 0:
            self.direction = "bearish"
        else:
            self.direction = "neutral"

        conf_values = []
        if self.minute_decision and self.minute_decision.direction != "neutral":
            conf_values.append(self.minute_decision.confidence)
        if self.daily_decision and self.daily_decision.direction != "neutral":
            conf_values.append(self.daily_decision.confidence)
        self.confidence = sum(conf_values) / len(conf_values) if conf_values else 0.0


class TimingEngine:
    """纯逻辑引擎：扫描 → 投票 → 持仓跟踪。

    不处理 I/O、不运行循环、不直接输出。具体运行方式由 EngineRunner 负责。
    """

    def __init__(
        self,
        watchlist: Optional[List[str]] = None,
        pre_market_signals: Optional[List[str]] = None,
        intraday_signals: Optional[List[str]] = None,
        signal_weights: Optional[Dict[str, float]] = None,
        thresholds: Optional[VoteThresholds] = None,
        resonance_pairs: Optional[List[Tuple[str, str, str]]] = None,
    ):
        self._watchlist = list(watchlist) if watchlist is not None else list(DEFAULT_WATCHLIST)
        self._pre_market_signals = pre_market_signals or list(PRE_MARKET_SIGNALS)
        self._intraday_signals = intraday_signals or list(INTRADAY_SIGNALS)
        self._signal_weights = signal_weights or dict(SIGNAL_WEIGHTS)

        self._orchestrator = SignalOrchestrator(signal_weights=self._signal_weights)
        self._voter = VotingAggregator(
            signal_weights=self._signal_weights,
            thresholds=thresholds or default_thresholds,
        )
        self._cross_validator = CrossValidator(
            resonance_pairs=list(resonance_pairs) if resonance_pairs is not None else list(RESONANCE_PAIRS),
        )
        self._position_monitor = PositionMonitor()

        self._minute_orchestrator: Optional[MinuteSignalOrchestrator] = None
        self._minute_voter: Optional[VotingAggregator] = None

    # ── 属性 ────────────────────────────────────────────

    @property
    def orchestrator(self) -> SignalOrchestrator:
        return self._orchestrator

    @property
    def voter(self) -> VotingAggregator:
        return self._voter

    @property
    def cross_validator(self) -> CrossValidator:
        return self._cross_validator

    @property
    def position_monitor(self) -> PositionMonitor:
        return self._position_monitor

    @property
    def watchlist(self) -> List[str]:
        return self._watchlist

    @watchlist.setter
    def watchlist(self, symbols: List[str]) -> None:
        self._watchlist = symbols

    @property
    def minute_orchestrator(self) -> MinuteSignalOrchestrator:
        if self._minute_orchestrator is None:
            self._minute_orchestrator = MinuteSignalOrchestrator()
        return self._minute_orchestrator

    @property
    def minute_voter(self) -> VotingAggregator:
        if self._minute_voter is None:
            self._minute_voter = VotingAggregator(
                signal_weights=dict(MINUTE_SIGNAL_WEIGHTS),
            )
        return self._minute_voter

    # ── 统一扫描入口 ────────────────────────────────────

    def scan(
        self,
        symbol: str,
        *,
        date: Optional[str] = None,
        time: Optional[str] = None,
        run_minute: bool = False,
        run_daily: bool = False,
        minute_signal_names: Optional[List[str]] = None,
        daily_signal_names: Optional[List[str]] = None,
    ) -> ScanResult:
        """统一的扫描入口：一次性获取分钟和/或日线信号。

        Args:
            symbol: 股票代码。
            date: 日期 "YYYY-MM-DD"，默认今天。
            time: 时间 "HH:MM"，用于分钟信号过滤。
            run_minute: 是否执行分钟级信号。
            run_daily: 是否执行日线级信号。
            minute_signal_names: 指定分钟信号子集，默认 MINUTE_SIGNALS。
            daily_signal_names: 指定日线信号子集。

        Returns:
            ScanResult 包含两份投票结果和合并方向。
        """
        ts = date or datetime.date.today().isoformat()
        if time:
            ts = f"{ts} {time}"
        else:
            ts = f"{ts} 00:00"

        result = ScanResult(symbol=symbol, timestamp=ts)

        # 分钟信号
        if run_minute:
            try:
                raw = self.minute_orchestrator.detect_all(
                    [symbol],
                    signal_names=minute_signal_names or list(MINUTE_SIGNALS),
                    end_date=date,
                )
                signals = raw.get(symbol, [])
                if time and signals:
                    cutoff = datetime.datetime.strptime(time, "%H:%M").time()
                    signals = [r for r in signals
                               if r.date is None
                               or (hasattr(r.date, "time") and r.date.time() <= cutoff)
                               or (not hasattr(r.date, "time")
                                   and pd.Timestamp(r.date).time() <= cutoff)]
                result.minute_signals = signals
                if signals:
                    result.minute_summary = self.minute_voter.aggregate(signals)
                    result.minute_decision = self.minute_voter.decide(result.minute_summary)
            except Exception as e:
                logger.debug("Minute scan failed for %s: %s", symbol, e)

        # 日线信号
        if run_daily:
            try:
                end = f"{date} {time}" if time else date
                raw = self._orchestrator.detect_all(
                    [symbol],
                    signal_names=daily_signal_names or self._intraday_signals,
                    end_date=end,
                )
                signals = raw.get(symbol, [])
                result.daily_signals = signals
                if signals:
                    result.daily_summary = self._voter.aggregate(signals)
                    result.daily_decision = self._voter.decide(result.daily_summary)
            except Exception as e:
                logger.debug("Daily scan failed for %s: %s", symbol, e)

        # 持仓跟踪
        try:
            minute_updates = self._position_monitor.update_minute(result.minute_signals) if run_minute else []
            daily_updates = self._position_monitor.update(result.daily_signals) if run_daily else []
            seen_actions = set()
            for u in minute_updates + daily_updates:
                key = (u.symbol, u.action, u.reason)
                if key not in seen_actions:
                    seen_actions.add(key)
                    result.position_updates.append(u)
        except Exception as e:
            logger.debug("Position monitoring failed for %s: %s", symbol, e)

        # 合并决策
        result.calc_direction()
        return result

    # ── 盘前批量扫描 ────────────────────────────────────

    def scan_pre_market(
        self, date: Optional[str] = None,
    ) -> Dict[str, ScanResult]:
        """盘前扫描：全量日线信号 + 共振验证。"""
        logger.info("Pre-market scan for %d symbols", len(self._watchlist))
        results: Dict[str, ScanResult] = {}
        for symbol in self._watchlist:
            sr = self.scan(symbol, date=date, run_daily=True,
                           daily_signal_names=self._pre_market_signals)
            results[symbol] = sr
        return results

    # ── 旧方法保留（委托给 scan，用于向后兼容） ───────────

    def run_minute_scan(
        self,
        symbol: Optional[str] = None,
        date: Optional[str] = None,
        upto_time: Optional[str] = None,
    ) -> Optional[Tuple[VoteSummary, TradingDecision, List[PositionUpdate]]]:
        target = symbol or (self._watchlist[0] if self._watchlist else None)
        if target is None:
            return None
        sr = self.scan(target, date=date, time=upto_time, run_minute=True)
        decision = sr.minute_decision or TradingDecision("neutral", 0.0)
        summary = sr.minute_summary or VoteSummary(
            symbol=target, total_signals=0, buy_count=0, sell_count=0, hold_count=0,
            buy_weighted_score=0, sell_weighted_score=0,
        )
        return summary, decision, sr.position_updates

    def run_intraday_scan(
        self,
        symbol: Optional[str] = None,
        timestamp: Optional[str] = None,
    ) -> Optional[Tuple[VoteSummary, TradingDecision, List[PositionUpdate]]]:
        target = symbol or (self._watchlist[0] if self._watchlist else None)
        if target is None:
            return None
        date_str = timestamp[:10] if timestamp and len(timestamp) >= 10 else None
        sr = self.scan(target, date=date_str, time=timestamp[-5:] if timestamp and len(timestamp) >= 16 else None,
                       run_daily=True)
        decision = sr.daily_decision or TradingDecision("neutral", 0.0)
        summary = sr.daily_summary or VoteSummary(
            symbol=target, total_signals=0, buy_count=0, sell_count=0, hold_count=0,
            buy_weighted_score=0, sell_weighted_score=0,
        )
        return summary, decision, sr.position_updates

    def run_pre_market_scan(
        self, date: Optional[str] = None,
    ) -> Dict[str, Tuple[VoteSummary, TradingDecision]]:
        results = self.scan_pre_market(date)
        return {
            sym: (
                sr.daily_summary or VoteSummary(
                    symbol=sym, total_signals=0, buy_count=0, sell_count=0, hold_count=0,
                    buy_weighted_score=0, sell_weighted_score=0,
                ),
                sr.daily_decision or TradingDecision("neutral", 0.0),
            )
            for sym, sr in results.items()
        }

    def run_cross_validate(
        self,
        symbol: Optional[str] = None,
        pairs: Optional[List[Tuple[str, str, str]]] = None,
        date: Optional[str] = None,
    ) -> List[ResonanceResult]:
        target = symbol or (self._watchlist[0] if self._watchlist else None)
        if target is None:
            return []

        validator = self._cross_validator
        if pairs is not None:
            validator = CrossValidator(resonance_pairs=pairs)

        results = validator.validate(self._orchestrator, target, end_date=date)
        for r in results:
            logger.info("Resonance %s: %s %s (%.2f%%)",
                        r.pair_name, r.direction, r.description, r.confidence * 100)
        return results

    # ── 持仓管理 ────────────────────────────────────────

    def add_position(self, position: Position) -> None:
        self._position_monitor.add_position(position)

    def remove_position(self, symbol: str) -> None:
        self._position_monitor.remove_position(symbol)
