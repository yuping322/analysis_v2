"""
TimingEngine - 实时择时引擎主控制器

纯逻辑层，无 I/O、无调度、无输出耦合。
统一 scan() 入口，不区分 daemon/live 模式。
"""

from __future__ import annotations

import datetime
import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import pandas as pd

from ..core.strategy_config import StrategyConfig
from ..core.types import (
    Position,
    PositionUpdate,
    ResonanceResult,
    ScanResult,
    TradingDecision,
    VoteSummary,
    VoteThresholds,
)
from .config import (
    DEFAULT_WATCHLIST,
    INTRADAY_SIGNALS,
    MINUTE_SIGNAL_WEIGHTS,
    MINUTE_SIGNALS,
    PRE_MARKET_SIGNALS,
    RESONANCE_PAIRS,
    SIGNAL_WEIGHTS,
)
from .config import (
    vote_thresholds as default_thresholds,
)
from .cross_validator import CrossValidator
from .market_regime import REGIME_MAP
from .orchestrator import SignalOrchestrator
from .position_monitor import PositionMonitor
from .signal_accumulator import SignalAccumulator
from .voting import VotingAggregator

logger = logging.getLogger(__name__)


class TimingEngine:
    """纯逻辑引擎：扫描 → 投票 → 持仓跟踪。

    不处理 I/O、不运行循环、不直接输出。具体运行方式由 EngineRunner 负责。
    """

    def __init__(
        self,
        strategy: StrategyConfig | None = None,
        watchlist: list[str] | None = None,
        pre_market_signals: list[str] | None = None,
        intraday_signals: list[str] | None = None,
        minute_signals: list[str] | None = None,
        signal_weights: dict[str, float] | None = None,
        thresholds: VoteThresholds | None = None,
        resonance_pairs: list[tuple[str, str, str]] | None = None,
        config_path: str | None = None,
        accumulator_config: dict[str, Any] | None = None,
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

        self._watchlist = (
            list(watchlist) if watchlist is not None else list(DEFAULT_WATCHLIST)
        )
        self._intraday_signals = intraday_signals or list(INTRADAY_SIGNALS)
        self._signal_weights = signal_weights or dict(SIGNAL_WEIGHTS)
        self._minute_signals = minute_signals or list(MINUTE_SIGNALS)

        per_signal_min_strength: dict[str, float] | None = None
        anti_signals: set[str] | None = None

        # 加载配置文件（校准生成，覆盖默认信号列表/权重/阈值）
        if config_path is not None:
            try:
                with open(config_path) as f:
                    cfg = json.load(f)
                engine_cfg = cfg.get("engine", {})
                if "intraday_signals" in engine_cfg:
                    self._intraday_signals = list(engine_cfg["intraday_signals"])
                    logger.info(
                        "Config: %d daily signals loaded", len(self._intraday_signals)
                    )
                if "minute_signals" in engine_cfg:
                    self._minute_signals = list(engine_cfg["minute_signals"])
                    logger.info(
                        "Config: %d minute signals loaded", len(self._minute_signals)
                    )
                if "signal_weights" in engine_cfg:
                    self._signal_weights = dict(engine_cfg["signal_weights"])
                    logger.info(
                        "Config: %d signal weights loaded", len(self._signal_weights)
                    )
                if "per_signal_min_strength" in engine_cfg:
                    per_signal_min_strength = dict(
                        engine_cfg["per_signal_min_strength"]
                    )
                    logger.info(
                        "Config: %d per-signal thresholds loaded",
                        len(per_signal_min_strength),
                    )
                if "anti_signals" in engine_cfg:
                    anti_signals = set(engine_cfg["anti_signals"])
                    logger.info(
                        "Config: %d anti signals loaded (auto-inverted)",
                        len(anti_signals),
                    )
            except Exception as e:
                logger.warning("Failed to load config %s: %s", config_path, e)

        self._pre_market_signals = pre_market_signals or list(PRE_MARKET_SIGNALS)
        self._daily_orchestrator = SignalOrchestrator(
            self._pre_market_signals,
            data_source=None,
        )
        self._minute_orchestrator = SignalOrchestrator(
            self._minute_signals,
            data_source=None,
        )
        self._voter = VotingAggregator(
            signal_weights=self._signal_weights,
            thresholds=thresholds or default_thresholds,
            per_signal_min_strength=per_signal_min_strength,
            anti_signals=anti_signals,
        )
        self._minute_voter = VotingAggregator(
            signal_weights=dict(MINUTE_SIGNAL_WEIGHTS),
            per_signal_min_strength=per_signal_min_strength,
            anti_signals=anti_signals,
        )
        self._cross_validator = CrossValidator(
            resonance_pairs=list(resonance_pairs)
            if resonance_pairs is not None
            else list(RESONANCE_PAIRS),
        )
        self._position_monitor = PositionMonitor()

        # 可选：跨周期信号累积器
        if accumulator_config is not None:
            self._daily_acc = SignalAccumulator(**accumulator_config)
            self._minute_acc = SignalAccumulator(**accumulator_config)
        else:
            self._daily_acc = None
            self._minute_acc = None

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
    def daily_accumulator(self) -> SignalAccumulator | None:
        return self._daily_acc

    @property
    def minute_accumulator(self) -> SignalAccumulator | None:
        return self._minute_acc

    @property
    def watchlist(self) -> list[str]:
        return self._watchlist

    @watchlist.setter
    def watchlist(self, symbols: list[str]) -> None:
        self._watchlist = symbols

    # ── 统一扫描入口 ────────────────────────────────────

    @staticmethod
    def _filter_by_regime(signal_names: list[str], regime: str | None) -> list[str]:
        if regime is None:
            return signal_names
        regime_key = (
            regime.upper()
            if isinstance(regime, str)
            else getattr(regime, "name", str(regime))
        )
        from .market_regime import Regime

        try:
            if isinstance(regime, Regime):
                regime_enum = regime
            elif isinstance(regime_key, str):
                regime_enum = Regime(regime_key.lower())
            else:
                regime_enum = Regime.TRENDING
        except ValueError:
            logger.warning("Unknown regime: %s, using all signals", regime)
            return signal_names
        active_names = set(REGIME_MAP.get(regime_enum, []))
        if not active_names:
            return signal_names
        filtered = [s for s in signal_names if s in active_names]
        if filtered:
            logger.debug(
                "Regime %s: %d/%d signals active",
                regime,
                len(filtered),
                len(signal_names),
            )
            return filtered
        return signal_names

    def scan(
        self,
        symbol: str,
        *,
        date: str | None = None,
        time: str | None = None,
        run_minute: bool = False,
        run_daily: bool = False,
        minute_signal_names: list[str] | None = None,
        daily_signal_names: list[str] | None = None,
        regime: str | None = None,
    ) -> ScanResult:
        ts = date or datetime.date.today().isoformat()
        if time:
            ts = f"{ts} {time}"
        else:
            ts = f"{ts} 00:00"

        result = ScanResult(symbol=symbol, timestamp=ts)

        if run_minute:
            try:
                names = minute_signal_names or self._minute_signals
                if regime:
                    names = self._filter_by_regime(names, regime)
                raw = self.minute_orchestrator.detect_all(
                    [symbol],
                    signal_names=names,
                    end_date=date,
                )
                signals = raw.get(symbol, [])
                if time and signals:
                    cutoff = datetime.datetime.strptime(time, "%H:%M").time()
                    signals = [
                        r
                        for r in signals
                        if r.date is None
                        or (hasattr(r.date, "time") and r.date.time() <= cutoff)
                        or (
                            not hasattr(r.date, "time")
                            and pd.Timestamp(r.date).time() <= cutoff
                        )
                    ]
                if self._minute_acc:
                    signals = self._minute_acc.feed(symbol, signals)
                result.minute_signals = signals
                if signals:
                    result.minute_summary = self.minute_voter.aggregate(signals)
                    result.minute_decision = self.minute_voter.decide(
                        result.minute_summary
                    )
            except Exception as e:
                logger.warning("Minute scan failed for %s: %s", symbol, e)

        if run_daily:
            try:
                end = f"{date} {time}" if time else date
                names = daily_signal_names or self._intraday_signals
                if regime:
                    names = self._filter_by_regime(names, regime)
                raw = self.daily_orchestrator.detect_all(
                    [symbol],
                    signal_names=names,
                    end_date=end,
                )
                signals = raw.get(symbol, [])
                if self._daily_acc:
                    signals = self._daily_acc.feed(symbol, signals)
                result.daily_signals = signals
                if signals:
                    result.daily_summary = self._voter.aggregate(signals)
                    result.daily_decision = self._voter.decide(result.daily_summary)
                    result.daily_windowed_summary = self._voter.aggregate_windowed(
                        signals, date
                    )
            except Exception as e:
                logger.warning("Daily scan failed for %s: %s", symbol, e)

        # 持仓跟踪
        try:
            minute_updates = (
                self._position_monitor.update_minute(result.minute_signals)
                if run_minute
                else []
            )
            daily_updates = (
                self._position_monitor.update(result.daily_signals) if run_daily else []
            )
            seen_actions = set()
            for u in minute_updates + daily_updates:
                key = (u.symbol, u.action, u.reason)
                if key not in seen_actions:
                    seen_actions.add(key)
                    result.position_updates.append(u)
        except Exception as e:
            logger.warning("Position monitoring failed for %s: %s", symbol, e)

        # 合并决策
        result.calc_direction()
        return result

    # ── 盘前批量扫描 ────────────────────────────────────

    def scan_pre_market(
        self,
        date: str | None = None,
    ) -> dict[str, ScanResult]:
        """盘前扫描：全量日线信号 + 共振验证（并发执行）。"""
        watchlist = self._watchlist
        if not watchlist:
            logger.warning(
                "Pre-market scan: empty watchlist — check DEFAULT_WATCHLIST configuration"
            )
            return {}
        logger.info("Pre-market scan for %d symbols (concurrent)", len(watchlist))
        results: dict[str, ScanResult] = {}
        max_workers = min(10, len(watchlist))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {
                pool.submit(
                    self.scan,
                    sym,
                    date=date,
                    run_daily=True,
                    daily_signal_names=self._pre_market_signals,
                ): sym
                for sym in watchlist
            }
            for future in as_completed(futures):
                sym = futures[future]
                try:
                    results[sym] = future.result()
                except Exception as e:
                    logger.error("Pre-market scan failed for %s: %s", sym, e)
                    results[sym] = ScanResult(
                        symbol=sym, timestamp=date or datetime.date.today().isoformat()
                    )
        return results

    # ── 旧方法保留（委托给 scan，用于向后兼容） ───────────

    def run_minute_scan(
        self,
        symbol: str | None = None,
        date: str | None = None,
        upto_time: str | None = None,
    ) -> tuple[VoteSummary, TradingDecision, list[PositionUpdate]] | None:
        target = symbol or (self._watchlist[0] if self._watchlist else None)
        if target is None:
            return None
        sr = self.scan(target, date=date, time=upto_time, run_minute=True)
        decision = sr.minute_decision or TradingDecision("neutral", 0.0)
        summary = sr.minute_summary or VoteSummary.empty(target)
        return summary, decision, sr.position_updates

    def run_intraday_scan(
        self,
        symbol: str | None = None,
        timestamp: str | None = None,
    ) -> tuple[VoteSummary, TradingDecision, list[PositionUpdate]] | None:
        target = symbol or (self._watchlist[0] if self._watchlist else None)
        if target is None:
            return None
        date_str = timestamp[:10] if timestamp and len(timestamp) >= 10 else None
        sr = self.scan(
            target,
            date=date_str,
            time=timestamp[-5:] if timestamp and len(timestamp) >= 16 else None,
            run_daily=True,
        )
        decision = sr.daily_decision or TradingDecision("neutral", 0.0)
        summary = sr.daily_summary or VoteSummary.empty(target)
        return summary, decision, sr.position_updates

    def run_pre_market_scan(
        self,
        date: str | None = None,
    ) -> dict[str, tuple[VoteSummary, TradingDecision]]:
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
        symbol: str | None = None,
        pairs: list[tuple[str, str, str]] | None = None,
        date: str | None = None,
    ) -> list[ResonanceResult]:
        target = symbol or (self._watchlist[0] if self._watchlist else None)
        if target is None:
            return []

        validator = self._cross_validator
        if pairs is not None:
            validator = CrossValidator(resonance_pairs=pairs)

        results = validator.validate(self.daily_orchestrator, target, end_date=date)
        for r in results:
            logger.info(
                "Resonance %s: %s %s (%.2f%%)",
                r.pair_name,
                r.direction,
                r.description,
                r.confidence * 100,
            )
        return results

    # ── 持仓管理 ────────────────────────────────────────

    def add_position(self, position: Position) -> None:
        self._position_monitor.add_position(position)

    def remove_position(self, symbol: str) -> None:
        self._position_monitor.remove_position(symbol)
