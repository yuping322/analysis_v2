"""Event-driven decision rules — 规则 = SignalBase 子类.

每条规则 (R01-R10) 是一个 SignalBase 子类:
  - 内部持有子信号实例 (复用现有 SignalBase)
  - detect() 跑子信号 + 组合判断 → 返回 SignalResult
  - 自动注册到 SignalRegistry
  - 自动被 SignalOrchestrator 并发跑
  - 自动被 VotingAggregator 加权投票
  - 自动被 SignalAccumulator 累积/cooldown
  - metadata.action → PositionMonitor 处理 (OPEN_LONG / REDUCE / BLACKLIST ...)

设计原则 (v3 收敛):
  - 零新数据类
  - 零新包
  - 100% 复用现有 40+ SignalBase 基础设施
  - 规则就是信号

完整方案: docs/design/event_mining_plan.md
"""

from __future__ import annotations

import logging
from datetime import datetime

import pandas as pd

from .base import SignalBase, SignalRegistry
from .events import (
    EquityPledgeSignal,
    PerformanceExpressSurpriseSignal,
    RestrictedUnlockSignal,
)
from .llm_signals import LLMAnnouncementAlert
from .market_event_density import MarketEventDensitySignal
from .news_signals import (
    AnalystUpgradeSignal,
    NewsDroughtSignal,
    PolicyBenefitSignal,
)
from .realtime_news_signals import (
    MarketNewsIntensitySignal,
    NewsConsensusSignal,
    NewsFlashRateSignal,
    NewsFlashSentimentSignal,
    StockNewsBurstSignal,
)

logger = logging.getLogger(__name__)

_EMPTY = pd.DataFrame(columns=["date", "type", "direction", "strength", "metadata"])


def _now_date(end_date: str | None) -> str:
    return end_date or datetime.now().strftime("%Y-%m-%d")


def _df_empty() -> pd.DataFrame:
    return pd.DataFrame(columns=["date", "type", "direction", "strength", "metadata"])


def _make_result(
    rule_id: str,
    action: str,
    direction: str,
    strength: float,
    source_signals: list[str],
    confidence: float,
    reason: str,
    end_date: str | None,
    extra_metadata: dict | None = None,
) -> pd.DataFrame:
    metadata = {
        "rule_id": rule_id,
        "action": action,
        "source_signals": source_signals,
        "confidence": confidence,
        "reason": reason,
    }
    if extra_metadata:
        metadata.update(extra_metadata)
    return pd.DataFrame(
        [
            {
                "date": _now_date(end_date),
                "type": f"rule_{rule_id.lower()}",
                "direction": direction,
                "strength": float(strength),
                "metadata": metadata,
            }
        ]
    )


# ============================================================================
# R01: 多源共识 + 快讯情感 > 0.5 → 高优买入候选
# ============================================================================


@SignalRegistry.register
class RuleR01ConsensusPositiveSentiment(SignalBase):
    """R01: 多源共识 + 快讯情感 > 0.5 → 高优买入候选."""

    name = "rule_r01_consensus_positive_sentiment"
    signal_type = "decision_rule"
    timeframe = "intraday"
    description = "多源共识 + 快讯情感 > 0.5 → 高优买入候选"
    tags = ["rule", "news", "composite", "r01"]

    CONSENSUS_MIN = 0.5
    SENTIMENT_MIN = 0.5

    def __init__(self, data_source=None):
        super().__init__(data_source)
        self._consensus = NewsConsensusSignal(data_source=data_source)
        self._sentiment = NewsFlashSentimentSignal(data_source=data_source)

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        try:
            c_df = self._consensus.detect(symbol, end_date)
            s_df = self._sentiment.detect(symbol, end_date)
        except Exception as e:
            logger.debug("R01 sub-signal failed for %s: %s", symbol, e)
            return _df_empty()
        if c_df.empty or s_df.empty:
            return _df_empty()
        c = c_df.iloc[0]
        s = s_df.iloc[0]
        if c.strength < self.CONSENSUS_MIN or s.strength < self.SENTIMENT_MIN:
            return _df_empty()
        if s.direction != "buy":
            return _df_empty()
        strength = min(c.strength, s.strength)
        reason = (
            f"news_consensus@{c.strength:.2f} + news_flash_sentiment@{s.strength:.2f}"
        )
        return _make_result(
            rule_id="R01",
            action="OPEN_LONG",
            direction="buy",
            strength=strength,
            source_signals=["news_consensus", "news_flash_sentiment"],
            confidence=0.85,
            reason=reason,
            end_date=end_date,
            extra_metadata={
                "consensus_n_sources": c.metadata.get("n_sources"),
                "sentiment_score": s.metadata.get("sentiment_score"),
            },
        )


# ============================================================================
# R02: 个股新闻爆发 + LLM 公告利好同向 → 强买入 (双确认)
# ============================================================================


@SignalRegistry.register
class RuleR02NewsburstLlmDoubleConfirm(SignalBase):
    """R02: 个股新闻爆发 + LLM 公告利好同向 → 强买入 (双确认)."""

    name = "rule_r02_newsburst_llm_double_confirm"
    signal_type = "decision_rule"
    timeframe = "intraday"
    description = "个股新闻爆发 + LLM 公告利好同向 → 强买入 (双确认)"
    tags = ["rule", "news", "llm", "double_confirm", "r02"]

    BURST_MIN = 0.6
    LLM_MIN = 0.6

    def __init__(self, data_source=None):
        super().__init__(data_source)
        self._burst = StockNewsBurstSignal(data_source=data_source)
        self._llm = LLMAnnouncementAlert(data_source=data_source)

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        try:
            b_df = self._burst.detect(symbol, end_date)
            l_df = self._llm.detect(symbol, end_date)
        except Exception as e:
            logger.debug("R02 sub-signal failed for %s: %s", symbol, e)
            return _df_empty()
        if b_df.empty or l_df.empty:
            return _df_empty()
        b, l = b_df.iloc[0], l_df.iloc[0]
        if b.strength < self.BURST_MIN or l.strength < self.LLM_MIN:
            return _df_empty()
        if b.direction != "buy" or l.direction != "buy":
            return _df_empty()
        strength = min(b.strength, l.strength)
        reason = f"双确认: stock_news_burst@{b.strength:.2f} + llm_announcement_alert@{l.strength:.2f}"
        return _make_result(
            rule_id="R02",
            action="OPEN_LONG",
            direction="buy",
            strength=strength,
            source_signals=["stock_news_burst", "llm_announcement_alert"],
            confidence=0.9,
            reason=reason,
            end_date=end_date,
            extra_metadata={"burst_ratio": b.metadata.get("burst_ratio")},
        )


# ============================================================================
# R03: 政策利好 + 行业 sentiment > 0 → 行业级买入候选
# ============================================================================


@SignalRegistry.register
class RuleR03PolicyPlusIndustry(SignalBase):
    """R03: 政策利好 + 行业 sentiment > 0 → 行业级买入候选."""

    name = "rule_r03_policy_plus_industry"
    signal_type = "decision_rule"
    timeframe = "daily"
    description = "政策利好 + 行业 sentiment > 0 → 行业级买入候选"
    tags = ["rule", "policy", "industry", "r03"]

    POLICY_MIN = 0.5

    def __init__(self, data_source=None):
        super().__init__(data_source)
        self._policy = PolicyBenefitSignal(data_source=data_source)

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        try:
            p_df = self._policy.detect(symbol, end_date)
        except Exception as e:
            logger.debug("R03 policy signal failed for %s: %s", symbol, e)
            return _df_empty()
        if p_df.empty:
            return _df_empty()
        p = p_df.iloc[0]
        if p.strength < self.POLICY_MIN:
            return _df_empty()

        # 行业 sentiment 检查 (数据缺失时降级)
        industry = self._get_industry(symbol)
        industry_sent = self._get_industry_sentiment(industry, end_date)
        if industry_sent is not None and industry_sent <= 0:
            return _df_empty()  # 行业 sentiment 负向, 不触发

        strength = p.strength
        reason = f"政策利好 @{p.strength:.2f}"
        if industry:
            reason += (
                f" + 行业[{industry}] sentiment={industry_sent:+.2f}"
                if industry_sent is not None
                else f" + 行业[{industry}] sentiment 缺失"
            )
        return _make_result(
            rule_id="R03",
            action="OPEN_LONG",
            direction="buy",
            strength=strength,
            source_signals=["policy_benefit"],
            confidence=0.7,
            reason=reason,
            end_date=end_date,
            extra_metadata={
                "scope": "industry",
                "industry": industry,
                "industry_sentiment": industry_sent,
            },
        )

    def _get_industry(self, symbol: str) -> str | None:
        try:
            if hasattr(self.data_source, "get_industry_classification"):
                df = self.data_source.get_industry_classification(
                    [symbol], level="sw_l1"
                )
                if df is not None and not df.empty and "industry_name" in df.columns:
                    return str(df["industry_name"].iloc[0])
        except Exception:
            pass
        return None

    def _get_industry_sentiment(
        self, industry: str | None, end_date: str | None
    ) -> float | None:
        if not industry:
            return None
        try:
            from analysis_v2.data.news.sector_aggregator import (
                aggregate_industry_sentiment,
            )

            df = aggregate_industry_sentiment(date=_now_date(end_date), level="sw_l1")
            if df is not None and not df.empty:
                row = df[df["industry"] == industry]
                if not row.empty:
                    return float(row["sentiment_mean"].iloc[0])
        except Exception as e:
            logger.debug("R03 industry sentiment unavailable: %s", e)
        return None


# ============================================================================
# R04: 全市场快讯速率飙升 + 活跃度高 → 加 watchlist 权重 (市场级)
# ============================================================================


@SignalRegistry.register
class RuleR04NewsIntensitySurge(SignalBase):
    """R04: 全市场快讯速率飙升 + 活跃度高 → 加 watchlist 权重."""

    name = "rule_r04_news_intensity_surge"
    signal_type = "decision_rule"
    timeframe = "intraday"
    description = "全市场快讯速率飙升 + 活跃度高 → 加 watchlist 权重"
    tags = ["rule", "market", "news", "r04"]

    RATE_MIN = 0.7
    INTENSITY_MIN = 0.5

    def __init__(self, data_source=None):
        super().__init__(data_source)
        self._rate = NewsFlashRateSignal(data_source=data_source)
        self._intensity = MarketNewsIntensitySignal(data_source=data_source)

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        # 市场级信号 — symbol 被子信号忽略, 传 "__market__" 或 ""
        market_sym = "__market__"
        try:
            r_df = self._rate.detect(market_sym, end_date)
            i_df = self._intensity.detect(market_sym, end_date)
        except Exception as e:
            logger.debug("R04 sub-signal failed: %s", e)
            return _df_empty()
        if r_df.empty or i_df.empty:
            return _df_empty()
        r, i = r_df.iloc[0], i_df.iloc[0]
        if r.strength < self.RATE_MIN or i.strength < self.INTENSITY_MIN:
            return _df_empty()
        if i.direction != "buy":
            return _df_empty()
        strength = min(r.strength, i.strength)
        reason = (
            f"全市场新闻密度飙升: rate={r.strength:.2f}, intensity={i.strength:.2f}"
        )
        return _make_result(
            rule_id="R04",
            action="BOOST_WATCHLIST",
            direction="hold",  # 市场级, 不直接买卖
            strength=strength,
            source_signals=["news_flash_rate", "market_news_intensity"],
            confidence=0.75,
            reason=reason,
            end_date=end_date,
            extra_metadata={
                "scope": "market",
                "total_flash": r.metadata.get("total_flash"),
                "n_sources": r.metadata.get("n_sources"),
            },
        )


# ============================================================================
# R05: 业绩超预期 + 分析师上调 → 双重确认买入
# ============================================================================


@SignalRegistry.register
class RuleR05EarningsAnalystDoubleConfirm(SignalBase):
    """R05: 业绩预告超预期 + 分析师上调评级 → 双重确认买入."""

    name = "rule_r05_earnings_analyst_double_confirm"
    signal_type = "decision_rule"
    timeframe = "daily"
    description = "业绩超预期 + 分析师上调评级 → 双重确认买入"
    tags = ["rule", "earnings", "analyst", "double_confirm", "r05"]

    EARNINGS_MIN = 0.6
    ANALYST_MIN = 0.6

    def __init__(self, data_source=None):
        super().__init__(data_source)
        self._earnings = PerformanceExpressSurpriseSignal(data_source=data_source)
        self._upgrade = AnalystUpgradeSignal(data_source=data_source)

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        try:
            e_df = self._earnings.detect(symbol, end_date)
            u_df = self._upgrade.detect(symbol, end_date)
        except Exception as e:
            logger.debug("R05 sub-signal failed for %s: %s", symbol, e)
            return _df_empty()
        if e_df.empty or u_df.empty:
            return _df_empty()
        e, u = e_df.iloc[0], u_df.iloc[0]
        if e.strength < self.EARNINGS_MIN or u.strength < self.ANALYST_MIN:
            return _df_empty()
        if e.direction != "buy" or u.direction != "buy":
            return _df_empty()
        strength = min(e.strength, u.strength)
        reason = (
            f"业绩+卖方双确认: earnings@{e.strength:.2f} + analyst@{u.strength:.2f}"
        )
        return _make_result(
            rule_id="R05",
            action="OPEN_LONG",
            direction="buy",
            strength=strength,
            source_signals=["performance_express_surprise", "analyst_upgrade"],
            confidence=0.9,
            reason=reason,
            end_date=end_date,
            extra_metadata={
                "eps_surprise": e.metadata.get("eps_surprise"),
                "new_rating": u.metadata.get("new_rating"),
            },
        )


# ============================================================================
# R06: 解禁 + PB > 5 → 规避
# ============================================================================


@SignalRegistry.register
class RuleR06UnlockHighPB(SignalBase):
    """R06: 限售解禁 + PB > 5 → 解禁高估值, 规避."""

    name = "rule_r06_unlock_high_pb"
    signal_type = "decision_rule"
    timeframe = "daily"
    description = "解禁 + PB > 5 → 规避"
    tags = ["rule", "event", "valuation", "avoid", "r06"]

    UNLOCK_MIN = 0.4
    PB_THRESHOLD = 5.0

    def __init__(self, data_source=None):
        super().__init__(data_source)
        self._unlock = RestrictedUnlockSignal(data_source=data_source)

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        try:
            u_df = self._unlock.detect(symbol, end_date)
        except Exception as e:
            logger.debug("R06 unlock signal failed for %s: %s", symbol, e)
            return _df_empty()
        if u_df.empty:
            return _df_empty()
        u = u_df.iloc[0]
        if u.strength < self.UNLOCK_MIN:
            return _df_empty()

        # PB 从 get_valuation 拉
        pb = self._get_pb_ratio(symbol, end_date)
        if pb is None:
            return _df_empty()  # 缺 PB 数据不触发
        if pb <= self.PB_THRESHOLD:
            return _df_empty()
        reason = (
            f"解禁高估值: unlock@{u.strength:.2f} + PB={pb:.2f}>{self.PB_THRESHOLD}"
        )
        return _make_result(
            rule_id="R06",
            action="AVOID",
            direction="hold",  # 规避, 非买卖
            strength=u.strength,
            source_signals=["restricted_unlock"],
            confidence=0.85,
            reason=reason,
            end_date=end_date,
            extra_metadata={
                "pb_ratio": pb,
                "unlock_pct": u.metadata.get("unlock_shares_pct"),
            },
        )

    def _get_pb_ratio(self, symbol: str, end_date: str | None) -> float | None:
        try:
            df = self.data_source.get_valuation(
                symbol=symbol,
                end_date=_now_date(end_date),
            )
            if df is None:
                return None
            # df 可能是 dict 或 DataFrame
            if isinstance(df, dict):
                df = df.get(symbol)
            if df is None or df.empty:
                return None
            if "pb_ratio" in df.columns:
                val = df["pb_ratio"].dropna()
                if not val.empty:
                    return float(val.iloc[-1])
            # 也可能列名是 pb
            if "pb" in df.columns:
                val = df["pb"].dropna()
                if not val.empty:
                    return float(val.iloc[-1])
        except Exception as e:
            logger.debug("R06 get_pb_ratio failed for %s: %s", symbol, e)
        return None


# ============================================================================
# R07: 股权质押风险 → 黑名单
# ============================================================================


@SignalRegistry.register
class RuleR07PledgeBlacklist(SignalBase):
    """R07: 股权质押风险触发 → 加入黑名单."""

    name = "rule_r07_pledge_blacklist"
    signal_type = "decision_rule"
    timeframe = "daily"
    description = "股权质押风险 → 黑名单"
    tags = ["rule", "event", "risk", "blacklist", "r07"]

    PLEDGE_MIN = 0.5

    def __init__(self, data_source=None):
        super().__init__(data_source)
        self._pledge = EquityPledgeSignal(data_source=data_source)

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        try:
            p_df = self._pledge.detect(symbol, end_date)
        except Exception as e:
            logger.debug("R07 pledge signal failed for %s: %s", symbol, e)
            return _df_empty()
        if p_df.empty:
            return _df_empty()
        p = p_df.iloc[0]
        if p.strength < self.PLEDGE_MIN:
            return _df_empty()
        reason = f"股权质押风险: pledge_ratio={p.metadata.get('pledge_ratio', '?')}"
        return _make_result(
            rule_id="R07",
            action="BLACKLIST",
            direction="hold",
            strength=p.strength,
            source_signals=["equity_pledge"],
            confidence=0.95,
            reason=reason,
            end_date=end_date,
            extra_metadata={"pledge_ratio": p.metadata.get("pledge_ratio")},
        )


# ============================================================================
# R08: LLM 公告强利空 → 强卖出候选
# ============================================================================


@SignalRegistry.register
class RuleR08LlmStrongNegative(SignalBase):
    """R08: LLM 评分 |score| > 0.7 负向 → 强卖出候选."""

    name = "rule_r08_llm_strong_negative"
    signal_type = "decision_rule"
    timeframe = "intraday"
    description = "LLM 强利空 → 强卖出候选"
    tags = ["rule", "llm", "sell", "r08"]

    LLM_MIN = 0.7

    def __init__(self, data_source=None):
        super().__init__(data_source)
        self._llm = LLMAnnouncementAlert(data_source=data_source)

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        try:
            l_df = self._llm.detect(symbol, end_date)
        except Exception as e:
            logger.debug("R08 llm signal failed for %s: %s", symbol, e)
            return _df_empty()
        if l_df.empty:
            return _df_empty()
        l = l_df.iloc[0]
        if l.strength < self.LLM_MIN or l.direction != "sell":
            return _df_empty()
        llm_score = l.metadata.get("llm_score", -l.strength)
        reason = f"LLM 公告强利空: llm_score={llm_score:.2f}"
        return _make_result(
            rule_id="R08",
            action="OPEN_SHORT",
            direction="sell",
            strength=l.strength,
            source_signals=["llm_announcement_alert"],
            confidence=0.85,
            reason=reason,
            end_date=end_date,
            extra_metadata={"llm_score": llm_score},
        )


# ============================================================================
# R09: 新闻真空 + 弱走势 → 减仓
# ============================================================================


@SignalRegistry.register
class RuleR09NewsDroughtWeak(SignalBase):
    """R09: 新闻真空 + 5d 收益 < -2% → 关注度衰减, 减仓."""

    name = "rule_r09_news_drought_weak"
    signal_type = "decision_rule"
    timeframe = "daily"
    description = "新闻真空 + 5d 收益 < -2% → 减仓"
    tags = ["rule", "news", "drought", "reduce", "r09"]

    DROUGHT_MIN = 0.5
    RETURN_THRESHOLD = -0.02

    def __init__(self, data_source=None):
        super().__init__(data_source)
        self._drought = NewsDroughtSignal(data_source=data_source)

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        try:
            d_df = self._drought.detect(symbol, end_date)
        except Exception as e:
            logger.debug("R09 drought signal failed for %s: %s", symbol, e)
            return _df_empty()
        if d_df.empty:
            return _df_empty()
        d = d_df.iloc[0]
        if d.strength < self.DROUGHT_MIN:
            return _df_empty()
        ret_5d = self._get_5d_return(symbol, end_date)
        if ret_5d is None:
            return _df_empty()  # 缺 5d 数据不触发
        if ret_5d >= self.RETURN_THRESHOLD:
            return _df_empty()
        reason = f"新闻真空 + 5d 收益 {ret_5d:+.2%} < {self.RETURN_THRESHOLD:+.0%}"
        return _make_result(
            rule_id="R09",
            action="REDUCE",
            direction="sell",  # 减仓=反向
            strength=d.strength,
            source_signals=["news_drought"],
            confidence=0.6,
            reason=reason,
            end_date=end_date,
            extra_metadata={
                "stock_5d_return": ret_5d,
                "drought_days": d.metadata.get("drought_days"),
            },
        )

    def _get_5d_return(self, symbol: str, end_date: str | None) -> float | None:
        try:
            today = _now_date(end_date)
            df = self.data_source.get_stock_daily(symbol, end_date=today, count=10)
            if df is None or df.empty or "close" not in df.columns:
                return None
            closes = df["close"].dropna()
            if len(closes) < 6:
                return None
            return float(closes.iloc[-1] / closes.iloc[-6] - 1)
        except Exception as e:
            logger.debug("R09 get_5d_return failed for %s: %s", symbol, e)
            return None


# ============================================================================
# R10: 市场级事件密度 surge + router.attack → 全市场加仓信号 (市场级)
# ============================================================================


@SignalRegistry.register
class RuleR10EventDensityAttack(SignalBase):
    """R10: 市场级事件密度 surge + router.attack → 全市场加仓信号."""

    name = "rule_r10_event_density_attack"
    signal_type = "decision_rule"
    timeframe = "daily"
    description = "市场级事件密度 surge + router.attack → 全市场加仓"
    tags = ["rule", "market", "event_density", "regime", "r10"]

    DENSITY_MIN = 0.7

    def __init__(self, data_source=None, pool: str = "csi500"):
        super().__init__(data_source)
        self._density = MarketEventDensitySignal(data_source=data_source, pool=pool)

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        try:
            d_df = self._density.detect(symbol, end_date)
        except Exception as e:
            logger.debug("R10 density signal failed: %s", e)
            return _df_empty()
        if d_df.empty:
            return _df_empty()
        d = d_df.iloc[0]
        if d.strength < self.DENSITY_MIN:
            return _df_empty()
        # state_router 检查 (暂跳过 — 待 StateRouter 接入 data_source 后启用)
        state = self._current_state()
        if state not in ("attack", None):  # None = 数据缺失时降级通过
            return _df_empty()
        reason = f"市场级事件密度 surge ({d.strength:.2f}) + router.attack"
        return _make_result(
            rule_id="R10",
            action="MARKET_ALERT",
            direction="hold",
            strength=d.strength,
            source_signals=["market_event_density"],
            confidence=0.9,
            reason=reason,
            end_date=end_date,
            extra_metadata={
                "scope": "market",
                "state_router": state or "unknown",
                "density_5d": d.metadata.get("density_5d"),
            },
        )

    def _current_state(self) -> str | None:
        try:
            if hasattr(self.data_source, "current_market_state"):
                state = self.data_source.current_market_state()
                # 只接受 str 类型, 其它(Series/DataFrame 等)视为缺失
                if isinstance(state, str):
                    return state
                return None
        except Exception:
            pass
        return None


# ============================================================================
# 规则列表 (供 CLI / orchestrator 发现)
# ============================================================================

ALL_RULE_SIGNAL_NAMES: list[str] = [
    "rule_r01_consensus_positive_sentiment",
    "rule_r02_newsburst_llm_double_confirm",
    "rule_r03_policy_plus_industry",
    "rule_r04_news_intensity_surge",
    "rule_r05_earnings_analyst_double_confirm",
    "rule_r06_unlock_high_pb",
    "rule_r07_pledge_blacklist",
    "rule_r08_llm_strong_negative",
    "rule_r09_news_drought_weak",
    "rule_r10_event_density_attack",
]
