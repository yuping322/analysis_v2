"""
TimingEngine - 实时择时引擎主控制器

纯逻辑层，无 I/O、无调度、无输出耦合。
统一 scan() 入口，不区分 daemon/live 模式。
"""

import datetime
import logging
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from ..core.strategy_config import StrategyConfig
from ..core.types import (
    Position, PositionUpdate, ResonanceResult,
    ScanResult, SignalResult, TradingDecision, VoteSummary, VoteThresholds,
)
from .config import (
    DEFAULT_WATCHLIST,
    INTRADAY_SIGNALS,
    MINUTE_SIGNALS,
    MINUTE_SIGNAL_WEIGHTS,
    PRE_MARKET_SIGNALS,
    RESONANCE_PAIRS,
    SIGNAL_WEIGHTS,
    vote_thresholds as default_thresholds,
)
from .cross_validator import CrossValidator
from .orchestrator import SignalOrchestrator
from .position_monitor import PositionMonitor
from .voting import VotingAggregator

logger = logging.getLogger(__name__)


class TimingEngine:
    """纯逻辑引擎：扫描 → 投票 → 持仓跟踪。

    不处理 I/O、不运行循环、不直接输出。具体运行方式由 EngineRunner 负责。
    """

    def __init__(
        self,
        strategy: Optional[StrategyConfig] = None,
        watchlist: Optional[List[str]] = None,
        pre_market_signals: Optional[List[str]] = None,
        intraday_signals: Optional[List[str]] = None,
        minute_signals: Optional[List[str]] = None,
        signal_weights: Optional[Dict[str, float]] = None,
        thresholds: Optional[VoteThresholds] = None,
        resonance_pairs: Optional[List[Tuple[str, str, str]]] = None,
    ):
        if strategy is not None:
            if pre_market_signals is None and strategy.pre_market_signals:
                pre_market_signals = strategy.pre_market_signals
            if intraday_signals is None and strategy.intraday_signals:
                intraday_signals = strategy.intraday_signals
            if minute_signals is None and strategy.minute_signals:
                minute_signals = strategy.minute_signals
            if signal_weights is None and strategy.signal_weights:
                signal_weights = strategy.signal_weights
            if thresholds is None:
                thresholds = strategy.vote_thresholds
            if resonance_pairs is None and strategy.resonance_pairs:
                resonance_pairs = strategy.resonance_pairs
            if watchlist is None and strategy.watchlist:
                watchlist = strategy.watchlist

        self._watchlist = list(watchlist) if watchlist is not None else list(DEFAULT_WATCHLIST)
        self._pre_market_signals = pre_market_signals or list(PRE_MARKET_SIGNALS)
        self._intraday_signals = intraday_signals or list(INTRADAY_SIGNALS)
        self._minute_signals = minute_signals or list(MINUTE_SIGNALS)
        self._signal_weights = signal_weights or dict(SIGNAL_WEIGHTS)

        self._daily_orchestrator = SignalOrchestrator(
            self._pre_market_signals, data_source=None,
        )
        self._minute_orchestrator = SignalOrchestrator(
            self._minute_signals, data_source=None,
        )
        self._voter = VotingAggregator(
            signal_weights=self._signal_weights,
            thresholds=thresholds or default_thresholds,
        )
        self._minute_voter = VotingAggregator(
            signal_weights=dict(MINUTE_SIGNAL_WEIGHTS),
        )
        self._cross_validator = CrossValidator(
            resonance_pairs=list(resonance_pairs) if resonance_pairs is not None else list(RESONANCE_PAIRS),
        )
        self._position_monitor = PositionMonitor()

    # ── 属性 ────────────────────────────────────────────

    @property
    def daily_orchestrator(self) -> SignalOrchestrator:
        return self._daily_orchestrator

    @property
    def minute_orchestrator(self) -> SignalOrchestrator:
        return self._minute_orchestrator

    @property
    def voter(self) -> VotingAggregator:
        return self._voter

    @property
    def minute_voter(self) -> VotingAggregator:
        return self._minute_voter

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
                    signal_names=minute_signal_names or self._minute_signals,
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
                raw = self.daily_orchestrator.detect_all(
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
        summary = sr.minute_summary or VoteSummary.empty(target)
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
        summary = sr.daily_summary or VoteSummary.empty(target)
        return summary, decision, sr.position_updates

    def run_pre_market_scan(
        self, date: Optional[str] = None,
    ) -> Dict[str, Tuple[VoteSummary, TradingDecision]]:
        results = self.scan_pre_market(date)
        return {
            sym: (
                sr.daily_summary or VoteSummary.empty(sym),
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

        results = validator.validate(self.daily_orchestrator, target, end_date=date)
        for r in results:
            logger.info("Resonance %s: %s %s (%.2f%%)",
                        r.pair_name, r.direction, r.description, r.confidence * 100)
        return results

    # ── 持仓管理 ────────────────────────────────────────

    def add_position(self, position: Position) -> None:
        self._position_monitor.add_position(position)

    def remove_position(self, symbol: str) -> None:
        self._position_monitor.remove_position(symbol)
