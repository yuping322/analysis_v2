# Event-Driven Timing — 实时新闻驱动的择时决策

> **状态**: 设计稿 v3 (规则 = SignalBase 子类) | **类别**: 架构 | **更新**: 2026-07-08
> **关联**: `timing_engine/*` + `signals/*` (40+ 信号 + 10 决策规则) + `data/news/*`

---

## 1. 目标与背景

### 1.1 用户需求

> "用 timing_engine + signals 构建实时新闻相关的事件挖掘"

**Event-driven timing**: 新闻事件 → 信号 → 决策规则 → 交易动作。**规则就是信号** — 不开新包,不引新数据类。

### 1.2 设计原则(收敛到 v3)

| 维度 | v1 (错) | v2 (错) | v3 (对) |
|---|---|---|---|
| 架构 | 5 层 | 3 层 | **3 层** |
| 规则形态 | dataclass + Engine 类 | 函数 + DecisionContext/Action | **SignalBase 子类** |
| 包位置 | `analysis_v2/event_mining/` (新) | `timing_engine/decision_rules.py` | **`signals/decision_rules.py`** |
| 新数据类 | `Rule`/`SignalCondition`/`MarketCondition` | `DecisionContext` + `Action` | **零新数据类** |
| 复用基础设施 | 自己接 voting | 自己写 evaluate | **自动走 orchestrator/voting/cooldown** |
| SIGNAL_WEIGHTS | 单独权重机制 | 单独权重机制 | **统一 SIGNAL_WEIGHTS 直接生效** |

### 1.3 关键洞察:规则就是信号

`MultiSignalConfirmSignal` 已经证实这条路可行:

```python
class MultiSignalConfirmSignal(SignalBase):
    """多信号确认信号 — 内部持有子信号实例,detect() 跑子信号再组合"""
    def __init__(self, signal_list=None, ...):
        self.signal_list = signal_list or []
    
    def detect(self, symbol, end_date=None):
        all_results = []
        for sig, name in self.signal_list:
            df = sig.detect(symbol, end_date)
            ...
```

R01-R10 完全套用这个 pattern:**每条规则 = 一个 `SignalBase` 子类,内部持有子信号实例,`detect()` 跑子信号 + 组合判断 → 返回 `SignalResult`**。

---

## 2. 现有可复用能力(100%)

| 能力 | 模块 | 规则怎么用 |
|---|---|---|
| 信号注册 | `SignalRegistry.register` 装饰器 | `@SignalRegistry.register` 自动注册 |
| 并发检测 | `SignalOrchestrator.detect_all` | 规则名加入 `signal_names` 列表 |
| 加权投票 | `VotingAggregator.aggregate` | `SIGNAL_WEIGHTS` 配规则权重,自动投票 |
| 跨周期累积 | `SignalAccumulator.feed` | 自动 cooldown(规则像普通信号) |
| 共振验证 | `CrossValidator.validate` | 规则 ↔ 基础信号共振 |
| 持仓管理 | `PositionMonitor.update` | metadata.action → ADD/REDUCE/EXIT |
| 信号发现 | `SignalRegistry.list_by_type("decision_rule")` | 列出所有规则 |
| 回放验证 | `ReplayVerifier.compare` | 历史规则触发回放 |
| 校准 | `calibrate_pipeline.calibrate` | 规则阈值校准 |
| 输出 | `OutputBus + PrintHandler/JSONHandler/SQLiteHandler` | 规则结果走原通道 |
| 信号列表 | `analysis-v2 signal list` | 自动列出规则类 |
| 信号扫描 | `analysis-v2 signal scan` | 自动扫规则 |

**没有新代码需要写基础设施层。**

---

## 3. 3 层架构

```
┌─────────────────────────────────────────────────────────────┐
│ L3  决策层  TimingEngine                                     │
│                                                              │
│   SignalOrchestrator → VotingAggregator → CrossValidator    │
│        ↓                                                     │
│   PositionMonitor (持仓管理 — 已用 SignalRule 模式)          │
│        ↓                                                     │
│   OutputBus → Print / JSON / SQLite / Webhook               │
├─────────────────────────────────────────────────────────────┤
│ L2  信号层  SignalBase                                       │
│   基础信号 (40+):                                            │
│     realtime_news (7) + news (18) + events (11) + llm (4)    │
│   决策规则 (R01-R10):                                        │
│     signals/decision_rules.py  ← 本次新增                  │
│      ├─ RuleR01ConsensusPositiveSentiment                  │
│      ├─ RuleR02NewsburstLlmDoubleConfirm                   │
│      ├─ ...                                                 │
│      └─ RuleR10EventDensityAttack                          │
├─────────────────────────────────────────────────────────────┤
│ L1  数据层  AutoDataSource / FactorCache / data/news        │
└─────────────────────────────────────────────────────────────┘
```

**关键变化(v2 → v3)**:
- ❌ 删除 `timing_engine/decision_types.py`(不需要 DecisionContext/Action)
- ❌ 删除 `timing_engine/decision_rules.py`(规则搬到 signals/)
- ✅ 规则 = `SignalBase` 子类,放进 `signals/decision_rules.py`

---

## 4. 数据流(scan() 流水线)

```
[scan(symbol)]
  │
  ├─ SignalOrchestrator.detect_all(symbol, all_signal_names)
  │    └─ 并发跑所有 signal (含规则):
  │        - 基础信号: self.data_source 拿数据,返回 SignalResult
  │        - 规则:     内部持有子信号实例,detect() 跑子信号再组合
  │    └─ 返回 {symbol: [SignalResult]}
  │
  ├─ VotingAggregator.aggregate(signal_results) → VoteSummary → TradingDecision
  │    └─ 规则和基础信号平等投票,按 SIGNAL_WEIGHTS 加权
  │
  ├─ CrossValidator.validate(summary) → ResonanceResult
  │    └─ 规则 ↔ 基础信号共振验证
  │
  ├─ PositionMonitor.update(signal_results) → PositionUpdate[]
  │    └─ 内部已用 SignalRule(lambda ev, action, ...)
  │    └─ 规则 metadata.action → ADD/REDUCE/EXIT/AVOID/BLACKLIST
  │
  └─ OutputBus.emit(... + signal_results)
       └─ JSON / SQLite / stdout 报告
```

**注意**: 规则不需要单独的 evaluate 步骤,完全融入现有流水线。

---

## 5. 规则集 R01-R10(SignalBase 子类 pattern)

### 5.1 R01: 多源共识 + 快讯情感 → 高优买入

```python
# analysis_v2/signals/decision_rules.py

@SignalRegistry.register
class RuleR01ConsensusPositiveSentiment(SignalBase):
    """R01: 多源共识 + 快讯情感 > 0.5 → 高优买入候选"""
    name = "rule_r01_consensus_positive_sentiment"
    signal_type = "decision_rule"
    timeframe = "intraday"
    description = "多源共识 + 快讯情感 > 0.5 → 高优买入候选"
    tags = ["rule", "news", "composite"]

    def __init__(self, data_source=None):
        super().__init__(data_source)
        # 注入子信号 (用现有 realtime_news_signals)
        self._consensus = NewsConsensusSignal(data_source=data_source)
        self._sentiment = NewsFlashSentimentSignal(data_source=data_source)

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        consensus_df = self._consensus.detect(symbol, end_date)
        sentiment_df = self._sentiment.detect(symbol, end_date)
        if consensus_df.empty or sentiment_df.empty:
            return _EMPTY
        c, s = consensus_df.iloc[0], sentiment_df.iloc[0]
        if c.strength < 0.5 or s.strength < 0.5 or s.direction != "buy":
            return _EMPTY
        return pd.DataFrame([{
            "date": end_date or datetime.now().strftime("%Y-%m-%d"),
            "type": "rule_r01_consensus_positive_sentiment",
            "direction": "buy",
            "strength": min(c.strength, s.strength),
            "metadata": {
                "rule_id": "R01",
                "action": "OPEN_LONG",
                "source_signals": ["news_consensus", "news_flash_sentiment"],
                "confidence": 0.85,
            },
        }])
```

### 5.2 R02: 新闻爆发 + LLM 利好(双确认)

```python
@SignalRegistry.register
class RuleR02NewsburstLlmDoubleConfirm(SignalBase):
    """R02: 个股新闻爆发 + LLM 公告利好同向 → 强买入 (双确认)"""
    name = "rule_r02_newsburst_llm_double_confirm"
    signal_type = "decision_rule"
    timeframe = "intraday"
    description = "个股新闻爆发 + LLM 公告利好同向 → 强买入"
    tags = ["rule", "news", "llm", "double_confirm"]

    def __init__(self, data_source=None):
        super().__init__(data_source)
        self._burst = StockNewsBurstSignal(data_source=data_source)
        self._llm = LLMAnnouncementAlert(data_source=data_source)

    def detect(self, symbol, end_date=None):
        burst_df = self._burst.detect(symbol, end_date)
        llm_df = self._llm.detect(symbol, end_date)
        if burst_df.empty or llm_df.empty:
            return _EMPTY
        b, l = burst_df.iloc[0], llm_df.iloc[0]
        if (b.strength < 0.6 or l.strength < 0.6 or
            b.direction != "buy" or l.direction != "buy"):
            return _EMPTY
        return pd.DataFrame([{
            "date": end_date or datetime.now().strftime("%Y-%m-%d"),
            "type": "rule_r02_newsburst_llm_double_confirm",
            "direction": "buy",
            "strength": min(b.strength, l.strength),
            "metadata": {
                "rule_id": "R02",
                "action": "OPEN_LONG",
                "source_signals": ["stock_news_burst", "llm_announcement_alert"],
                "confidence": 0.9,
                "burst_ratio": b.metadata.get("burst_ratio"),
            },
        }])
```

### 5.3 R03: 政策利好 + 行业 sentiment > 0

```python
@SignalRegistry.register
class RuleR03PolicyPlusIndustry(SignalBase):
    """R03: 政策利好 + 行业 sentiment > 0 → 行业级买入候选"""
    name = "rule_r03_policy_plus_industry"
    signal_type = "decision_rule"
    timeframe = "daily"
    description = "政策利好 + 行业 sentiment > 0 → 行业级买入候选"
    tags = ["rule", "policy", "industry"]

    def __init__(self, data_source=None):
        super().__init__(data_source)
        self._policy = PolicyBenefitSignal(data_source=data_source)

    def detect(self, symbol, end_date=None):
        policy_df = self._policy.detect(symbol, end_date)
        if policy_df.empty:
            return _EMPTY
        p = policy_df.iloc[0]
        if p.strength < 0.5:
            return _EMPTY
        # 行业 sentiment 从 data_source 拿(若支持)
        industry = self._get_industry(symbol)
        industry_sent = self._get_industry_sentiment(industry, end_date)
        if industry_sent is None or industry_sent <= 0:
            return _EMPTY
        return pd.DataFrame([{
            "date": end_date or datetime.now().strftime("%Y-%m-%d"),
            "type": "rule_r03_policy_plus_industry",
            "direction": "buy",
            "strength": p.strength,
            "metadata": {
                "rule_id": "R03",
                "action": "OPEN_LONG",
                "scope": "industry",
                "industry": industry,
                "industry_sentiment": industry_sent,
                "source_signals": ["policy_benefit"],
                "confidence": 0.7,
            },
        }])

    def _get_industry(self, symbol):
        if hasattr(self.data_source, "get_industry"):
            return self.data_source.get_industry(symbol)
        return None

    def _get_industry_sentiment(self, industry, end_date):
        if not industry or not hasattr(self.data_source, "get_industry_sentiment"):
            return None
        return self.data_source.get_industry_sentiment(industry, end_date)
```

### 5.4 R04: 全市场快讯速率飙升 + 活跃

```python
@SignalRegistry.register
class RuleR04NewsIntensitySurge(SignalBase):
    """R04: 全市场快讯速率飙升 + 活跃度高 → 加 watchlist 权重"""
    name = "rule_r04_news_intensity_surge"
    signal_type = "decision_rule"
    timeframe = "intraday"
    description = "全市场快讯速率飙升 + 活跃度高 → 加 watchlist 权重"
    tags = ["rule", "market", "news"]

    MARKET_SYMBOL = "__market__"

    def __init__(self, data_source=None):
        super().__init__(data_source)
        self._rate = NewsFlashRateSignal(data_source=data_source)
        self._intensity = MarketNewsIntensitySignal(data_source=data_source)

    def detect(self, symbol, end_date=None):
        rate_df = self._rate.detect(self.MARKET_SYMBOL, end_date)
        intensity_df = self._intensity.detect(self.MARKET_SYMBOL, end_date)
        if rate_df.empty or intensity_df.empty:
            return _EMPTY
        r, i = rate_df.iloc[0], intensity_df.iloc[0]
        if r.strength < 0.7 or i.strength < 0.5 or i.direction != "buy":
            return _EMPTY
        return pd.DataFrame([{
            "date": end_date or datetime.now().strftime("%Y-%m-%d"),
            "type": "rule_r04_news_intensity_surge",
            "direction": "hold",  # 市场级,不是买卖方向
            "strength": min(r.strength, i.strength),
            "metadata": {
                "rule_id": "R04",
                "action": "BOOST_WATCHLIST",
                "scope": "market",
                "source_signals": ["news_flash_rate", "market_news_intensity"],
                "confidence": 0.75,
                "total_flash": r.metadata.get("total_flash"),
            },
        }])
```

### 5.5 R05: 业绩超预期 + 分析师上调

```python
@SignalRegistry.register
class RuleR05EarningsAnalystDoubleConfirm(SignalBase):
    """R05: 业绩预告超预期 + 分析师上调评级 → 双重确认买入"""
    name = "rule_r05_earnings_analyst_double_confirm"
    signal_type = "decision_rule"
    timeframe = "daily"
    description = "业绩超预期 + 分析师上调 → 双重确认买入"
    tags = ["rule", "earnings", "analyst", "double_confirm"]

    def __init__(self, data_source=None):
        super().__init__(data_source)
        self._earnings = PerformanceExpressSurpriseSignal(data_source=data_source)
        self._upgrade = AnalystUpgradeSignal(data_source=data_source)

    def detect(self, symbol, end_date=None):
        e_df = self._earnings.detect(symbol, end_date)
        u_df = self._upgrade.detect(symbol, end_date)
        if e_df.empty or u_df.empty:
            return _EMPTY
        e, u = e_df.iloc[0], u_df.iloc[0]
        if (e.strength < 0.6 or u.strength < 0.6 or
            e.direction != "buy" or u.direction != "buy"):
            return _EMPTY
        return pd.DataFrame([{
            "date": end_date or datetime.now().strftime("%Y-%m-%d"),
            "type": "rule_r05_earnings_analyst_double_confirm",
            "direction": "buy",
            "strength": min(e.strength, u.strength),
            "metadata": {
                "rule_id": "R05",
                "action": "OPEN_LONG",
                "source_signals": ["performance_express_surprise", "analyst_upgrade"],
                "confidence": 0.9,
            },
        }])
```

### 5.6 R06: 解禁 + PB > 5 → 规避

```python
@SignalRegistry.register
class RuleR06UnlockHighPB(SignalBase):
    """R06: 限售解禁 + PB > 5 → 解禁高估值, 规避"""
    name = "rule_r06_unlock_high_pb"
    signal_type = "decision_rule"
    timeframe = "daily"
    description = "解禁 + PB > 5 → 规避"
    tags = ["rule", "event", "valuation", "avoid"]

    PB_THRESHOLD = 5.0

    def __init__(self, data_source=None):
        super().__init__(data_source)
        self._unlock = RestrictedUnlockSignal(data_source=data_source)

    def detect(self, symbol, end_date=None):
        unlock_df = self._unlock.detect(symbol, end_date)
        if unlock_df.empty:
            return _EMPTY
        u = unlock_df.iloc[0]
        if u.strength < 0.4:
            return _EMPTY
        # 拉 PB 因子
        pb = self._get_pb_ratio(symbol, end_date)
        if pb is None or pb <= self.PB_THRESHOLD:
            return _EMPTY
        return pd.DataFrame([{
            "date": end_date or datetime.now().strftime("%Y-%m-%d"),
            "type": "rule_r06_unlock_high_pb",
            "direction": "hold",  # 规避,不是买卖
            "strength": u.strength,
            "metadata": {
                "rule_id": "R06",
                "action": "AVOID",
                "source_signals": ["restricted_unlock"],
                "confidence": 0.85,
                "pb_ratio": pb,
                "unlock_pct": u.metadata.get("unlock_shares_pct"),
            },
        }])

    def _get_pb_ratio(self, symbol, end_date):
        if hasattr(self.data_source, "get_factor"):
            return self.data_source.get_factor("pb_ratio", symbol, end_date)
        return None
```

### 5.7 R07: 股权质押风险 → 黑名单

```python
@SignalRegistry.register
class RuleR07PledgeBlacklist(SignalBase):
    """R07: 股权质押风险触发 → 加入黑名单"""
    name = "rule_r07_pledge_blacklist"
    signal_type = "decision_rule"
    timeframe = "daily"
    description = "股权质押风险 → 黑名单"
    tags = ["rule", "event", "risk", "blacklist"]

    def __init__(self, data_source=None):
        super().__init__(data_source)
        self._pledge = EquityPledgeSignal(data_source=data_source)

    def detect(self, symbol, end_date=None):
        pledge_df = self._pledge.detect(symbol, end_date)
        if pledge_df.empty:
            return _EMPTY
        p = pledge_df.iloc[0]
        if p.strength < 0.5:
            return _EMPTY
        return pd.DataFrame([{
            "date": end_date or datetime.now().strftime("%Y-%m-%d"),
            "type": "rule_r07_pledge_blacklist",
            "direction": "hold",
            "strength": p.strength,
            "metadata": {
                "rule_id": "R07",
                "action": "BLACKLIST",
                "source_signals": ["equity_pledge"],
                "confidence": 0.95,
                "pledge_ratio": p.metadata.get("pledge_ratio"),
            },
        }])
```

### 5.8 R08: LLM 公告强利空

```python
@SignalRegistry.register
class RuleR08LlmStrongNegative(SignalBase):
    """R08: LLM 评分 |score| > 0.7 负向 → 强卖出候选"""
    name = "rule_r08_llm_strong_negative"
    signal_type = "decision_rule"
    timeframe = "intraday"
    description = "LLM 强利空 → 强卖出候选"
    tags = ["rule", "llm", "sell"]

    def __init__(self, data_source=None):
        super().__init__(data_source)
        self._llm = LLMAnnouncementAlert(data_source=data_source)

    def detect(self, symbol, end_date=None):
        llm_df = self._llm.detect(symbol, end_date)
        if llm_df.empty:
            return _EMPTY
        l = llm_df.iloc[0]
        if l.strength < 0.7 or l.direction != "sell":
            return _EMPTY
        return pd.DataFrame([{
            "date": end_date or datetime.now().strftime("%Y-%m-%d"),
            "type": "rule_r08_llm_strong_negative",
            "direction": "sell",
            "strength": l.strength,
            "metadata": {
                "rule_id": "R08",
                "action": "OPEN_SHORT",
                "source_signals": ["llm_announcement_alert"],
                "confidence": 0.85,
                "llm_score": l.metadata.get("llm_score"),
            },
        }])
```

### 5.9 R09: 新闻真空 + 弱走势

```python
@SignalRegistry.register
class RuleR09NewsDroughtWeak(SignalBase):
    """R09: 新闻真空 + 5d 收益 < -2% → 关注度衰减, 减仓"""
    name = "rule_r09_news_drought_weak"
    signal_type = "decision_rule"
    timeframe = "daily"
    description = "新闻真空 + 5d 弱走势 → 减仓"
    tags = ["rule", "news", "drought", "reduce"]

    RETURN_THRESHOLD = -0.02

    def __init__(self, data_source=None):
        super().__init__(data_source)
        self._drought = NewsDroughtSignal(data_source=data_source)

    def detect(self, symbol, end_date=None):
        drought_df = self._drought.detect(symbol, end_date)
        if drought_df.empty:
            return _EMPTY
        d = drought_df.iloc[0]
        if d.strength < 0.5:
            return _EMPTY
        ret_5d = self._get_5d_return(symbol, end_date)
        if ret_5d is None or ret_5d >= self.RETURN_THRESHOLD:
            return _EMPTY
        return pd.DataFrame([{
            "date": end_date or datetime.now().strftime("%Y-%m-%d"),
            "type": "rule_r09_news_drought_weak",
            "direction": "sell",  # 减仓=反向
            "strength": d.strength,
            "metadata": {
                "rule_id": "R09",
                "action": "REDUCE",
                "source_signals": ["news_drought"],
                "confidence": 0.6,
                "stock_5d_return": ret_5d,
                "drought_days": d.metadata.get("drought_days"),
            },
        }])

    def _get_5d_return(self, symbol, end_date):
        if hasattr(self.data_source, "get_factor"):
            return self.data_source.get_factor("stock_5d_return", symbol, end_date)
        return None
```

### 5.10 R10: 市场级事件密度 + StateRouter.attack

```python
@SignalRegistry.register
class RuleR10EventDensityAttack(SignalBase):
    """R10: 市场级事件密度 surge + router.attack → 全市场加仓信号"""
    name = "rule_r10_event_density_attack"
    signal_type = "decision_rule"
    timeframe = "daily"
    description = "市场级事件密度 surge + router.attack → 全市场加仓"
    tags = ["rule", "market", "event_density", "regime"]

    MARKET_SYMBOL = "__market__"

    def __init__(self, data_source=None):
        super().__init__(data_source)
        self._density = MarketEventDensitySignal(data_source=data_source)

    def detect(self, symbol, end_date=None):
        density_df = self._density.detect(self.MARKET_SYMBOL, end_date)
        if density_df.empty:
            return _EMPTY
        d = density_df.iloc[0]
        if d.strength < 0.7:
            return _EMPTY
        # 检查 StateRouter 状态
        if self._current_state() != "attack":
            return _EMPTY
        return pd.DataFrame([{
            "date": end_date or datetime.now().strftime("%Y-%m-%d"),
            "type": "rule_r10_event_density_attack",
            "direction": "hold",  # 市场级
            "strength": d.strength,
            "metadata": {
                "rule_id": "R10",
                "action": "MARKET_ALERT",
                "scope": "market",
                "source_signals": ["market_event_density"],
                "confidence": 0.9,
                "state_router": "attack",
                "density_5d": d.metadata.get("density_5d"),
            },
        }])

    def _current_state(self) -> str:
        if hasattr(self.data_source, "current_market_state"):
            return self.data_source.current_market_state()
        return "normal"
```

---

## 6. action 映射

VotingAggregator 只认 `buy / sell / hold`,9 种 action 用 metadata 表达:

| 规则 | direction | metadata.action | PositionMonitor 含义 |
|---|---|---|---|
| R01/R02/R05 | `buy` | `OPEN_LONG` | 候选入场做多 |
| R08 | `sell` | `OPEN_SHORT` | 候选入场做空 |
| R09 | `sell` | `REDUCE` | 减仓 |
| R06 | `hold` | `AVOID` | 规避(等同 ALERT) |
| R07 | `hold` | `BLACKLIST` | 加入黑名单 |
| R03 | `buy` | `OPEN_LONG` (industry scope) | 行业级候选 |
| R04 | `hold` | `BOOST_WATCHLIST` | 加 watchlist 优先级 |
| R10 | `hold` | `MARKET_ALERT` | 市场级警告 |

---

## 7. 集成到 TimingEngine

### 7.1 注册 + 权重

```python
# analysis_v2/timing_engine/config.py

# 加进现有信号列表
INTRADAY_SIGNALS = (
    ...,
    # 决策规则
    "rule_r01_consensus_positive_sentiment",
    "rule_r02_newsburst_llm_double_confirm",
    "rule_r04_news_intensity_surge",
    "rule_r08_llm_strong_negative",
    "rule_r10_event_density_attack",
)

AFTER_HOURS_NEWS_SIGNALS = (
    ...,
    # 决策规则
    "rule_r03_policy_plus_industry",
    "rule_r05_earnings_analyst_double_confirm",
    "rule_r06_unlock_high_pb",
    "rule_r07_pledge_blacklist",
    "rule_r09_news_drought_weak",
)

# 权重(与基础信号平等)
SIGNAL_WEIGHTS = {
    ...,
    # 决策规则
    "rule_r01_consensus_positive_sentiment": 1.5,
    "rule_r02_newsburst_llm_double_confirm": 1.8,
    "rule_r03_policy_plus_industry": 1.2,
    "rule_r04_news_intensity_surge": 1.0,
    "rule_r05_earnings_analyst_double_confirm": 1.8,
    "rule_r06_unlock_high_pb": 1.5,
    "rule_r07_pledge_blacklist": 2.0,  # 风控权重高
    "rule_r08_llm_strong_negative": 1.8,
    "rule_r09_news_drought_weak": 0.8,
    "rule_r10_event_density_attack": 1.5,
}
```

### 7.2 不需要改 `engine.py`

`SignalOrchestrator.detect_all()` 自动并发跑所有信号(含规则),返回 `SignalResult` 列表。
`VotingAggregator.aggregate()` 自动按 SIGNAL_WEIGHTS 加权投票。
`SignalAccumulator` 自动 cooldown。
`CrossValidator` 自动共振。
`PositionMonitor.update()` 自动按 metadata.action 处理。

---

## 8. 文件改动清单

### 删除

```
analysis_v2/event_mining/   # 整个包 (4 个文件)
```

### 新增(只有 1 个文件)

```
analysis_v2/signals/decision_rules.py    # R01-R10 全部 SignalBase 子类 (~400 行)
```

### 修改

```
analysis_v2/signals/__init__.py             # 注册 10 个新规则
analysis_v2/timing_engine/config.py        # 加规则到 SIGNAL_WEIGHTS / INTRADAY_SIGNALS / AFTER_HOURS_NEWS_SIGNALS
docs/design/event_mining_plan.md            # 本文
docs/tasks/event_mining.md                  # Agent 手册更新
scripts/event_mining_demo.py                # 用 SignalOrchestrator + 规则名列表
```

### 不需要新建

- ❌ `timing_engine/decision_types.py`(零新数据类)
- ❌ `timing_engine/decision_rules.py`(规则在 signals/)
- ❌ `analysis_v2/event_mining/` 整个包

---

## 9. 实施步骤(P0 ~400 行)

| # | 任务 | 行数 | 验证 |
|---|---|---:|---|
| P0.1 | 写 `signals/decision_rules.py` (R01-R10) | ~400 | `SignalRegistry.get("rule_r01_...")` OK |
| P0.2 | `signals/__init__.py` 注册 | ~20 | `SignalRegistry.list_by_type("decision_rule")` 列出 10 条 |
| P0.3 | `timing_engine/config.py` 加权重 | ~15 | `analysis-v2 signal list` 显示规则 |
| P0.4 | 删 `analysis_v2/event_mining/` | -360 | `import analysis_v2.event_mining` 失败 |
| P0.5 | 改 demo 用 `SignalOrchestrator` | ~100 | demo 跑通,8/10 触发 |
| P0.6 | `tests/test_decision_rules.py` | ~150 | pytest 全绿 |

---

## 10. 验证方法

### 10.1 单元测试

```python
# tests/test_decision_rules.py

from analysis_v2.signals.decision_rules import (
    RuleR01ConsensusPositiveSentiment,
    RuleR07PledgeBlacklist,
    RuleR10EventDensityAttack,
)

def test_r01_triggers_on_both_signals():
    """R01 需要 news_consensus + news_flash_sentiment 双 buy 才触发。"""
    rule = RuleR01ConsensusPositiveSentiment(data_source=MockDataSource(
        signal_results={
            ("600519.SH", "news_consensus"): SignalResult(
                symbol="600519.SH", signal_name="news_consensus",
                direction="buy", strength=0.7),
            ("600519.SH", "news_flash_sentiment"): SignalResult(
                symbol="600519.SH", signal_name="news_flash_sentiment",
                direction="buy", strength=0.6),
        }
    ))
    df = rule.detect("600519.SH", end_date="2026-07-08")
    assert not df.empty
    assert df.iloc[0]["direction"] == "buy"
    assert df.iloc[0]["metadata"]["rule_id"] == "R01"

def test_r07_blacklist_on_pledge():
    rule = RuleR07PledgeBlacklist(data_source=MockDataSource(...))
    df = rule.detect("002415.SZ", end_date="2026-07-08")
    assert df.iloc[0]["metadata"]["action"] == "BLACKLIST"

def test_r10_requires_attack_state():
    """R10 在 state=normal 时不触发, attack 时触发。"""
    rule_normal = RuleR10EventDensityAttack(data_source=MockDataSource(
        current_state="normal", density_strength=0.8))
    assert rule_normal.detect("__market__", "2026-07-08").empty

    rule_attack = RuleR10EventDensityAttack(data_source=MockDataSource(
        current_state="attack", density_strength=0.8))
    assert not rule_attack.detect("__market__", "2026-07-08").empty
```

### 10.2 端到端

```bash
# 1. 列出所有规则
uv run analysis-v2 signal list --category decision_rule
# 期望: 10 条 rule_r0X_*

# 2. 跑 demo
uv run python scripts/event_mining_demo.py
# 期望: data_cache/temp/event_mining/demo_<ts>/{result.json,report.md,manifest.json}
# 期望: 8/10 触发

# 3. 真实集成
uv run analysis-v2 timing scan --symbol 600519.SH
# 期望: VoteSummary 含 rule_* 信号
# 期望: OutputBus 含 metadata.action
```

---

## 11. 不做的事(范围外)

- ❌ 新建 `analysis_v2/event_mining/` 包
- ❌ 引入 `DecisionContext` / `Action` 数据类
- ❌ 改 `SignalOrchestrator` / `VotingAggregator` / `PositionMonitor` 内部
- ❌ 改 `SIGNAL_WEIGHTS` 默认值的已有部分(只追加,不覆盖)
- ❌ 重写 `MultiSignalConfirmSignal` / `EnsembleSignal` 等已有复合信号
- ❌ 跨市场(港股/美股)适配

---

## 12. v1 → v2 → v3 演进对比

| 维度 | v1 | v2 | v3 |
|---|---|---|---|
| 架构 | 5 层 | 3 层 | **3 层** |
| 规则形态 | dataclass + Engine 类 | 函数 + 数据类 | **SignalBase 子类** |
| 包位置 | `event_mining/` | `timing_engine/decision_rules.py` | **`signals/decision_rules.py`** |
| 新数据类 | 3 个 | 2 个 | **0 个** |
| 引擎类 | `RuleEngine` | `evaluate_decision_rules` 函数 | **零 — 复用 SignalOrchestrator** |
| 投票权重 | 单独机制 | 单独机制 | **SIGNAL_WEIGHTS 统一** |
| cooldown | 自己实现 | 自己实现 | **SignalAccumulator 复用** |
| 共振验证 | 自己实现 | 自己实现 | **CrossValidator 复用** |
| 持仓管理 | 自己实现 | 自己实现 | **PositionMonitor 复用** |
| 输出 | 自己实现 | 自己实现 | **OutputBus 复用** |
| 总代码 | 1080 行 / 5 文件 | ~660 行 / 4 文件 | **~600 行 / 1 新文件** |
| 复用现成 | 0% | ~40% | **100%** |

---

**方案版本**: v3 (2026-07-08)
**下一步**: 用户确认 → 删 `event_mining/` → 写 `signals/decision_rules.py` (1 个文件 400 行) → 改 demo → 跑通
