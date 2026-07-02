# 新闻数据源调研与信号构造方案
> **状态**: 活跃 | **类别**: 领域设计 | **更新**: 2026-07-02

## 目标

补齐新闻数据管道 + 修复已知问题，使 18 个新闻信号全部可运行。

## 数据源现状

### 新闻获取来源

| 数据源 | 类型 | 覆盖内容 | 历史能力 |
|--------|------|----------|----------|
| **NewsNow** (newsnow.busiyi.world) | 聚合 API | 华尔街见闻、财联社、金十数据、格隆汇、雪球 等 11 个金融源 | 仅最新，无历史 |
| **AKShare** | Python SDK | 个股新闻、快讯、研报、内部交易、重大合同、热度、公告、业绩预告 | 有历史 |
| **Tushare Pro** | Python SDK | 快讯、研报、公告、政策新闻 | 有历史 |

### 数据流

```
auto_update (daily)
  ├─ stock_news → AKShare (ak.stock_news_em)
  ├─ news_flash → AKShare (多源聚合)
  ├─ analyst_report → AKShare + Tushare
  ├─ insider_trade → AKShare (ak.stock_inner_trade_xq)
  ├─ major_contract → AKShare (ak.stock_zdhtmx_em)
  ├─ stock_hot_rank → AKShare (ak.stock_hot_rank_detail_realtime_em) [有 bug]
  ├─ stock_announcement → AKShare / Tushare
  ├─ performance_forecast → AKShare (ak.stock_profit_forecast_em) [日期参数未用]
  ├─ policy_news → Tushare (pro.npr) [AKShare 是 stub]
  ├─ news_sentiment_daily → NewsNow Pipeline (fetch → link → score → aggregate)
  ├─ industry_news_sentiment → 基于 news_sentiment_daily 聚合
  └─ concept_sentiment → LLM 概念 + NewsNow 关键词匹配
```

## 信号依赖关系

| 信号 | 依赖的数据表 | 依赖的数据源 |
|------|-------------|-------------|
| NewsBurstSignal, NewsDroughtSignal | news_sentiment_daily | NewsNow Pipeline |
| SentimentSurgeSignal, SentimentCrashSignal, SentimentReversalSignal | news_sentiment_daily | NewsNow Pipeline |
| HotStockEntrySignal, HotStockExitSignal | stock_hot_rank | AKShare |
| AnalystUpgradeSignal, AnalystDowngradeSignal, AnalystCoverInitSignal | analyst_report | AKShare / Tushare |
| InsiderClusterBuySignal, InsiderLargeSellSignal | insider_trade | AKShare |
| MajorContractSignal | major_contract | AKShare |
| PerformanceWarningSignal | performance_forecast | AKShare |
| AnnouncementBurstSignal | stock_announcement | AKShare / Tushare |
| PolicyBenefitSignal, PolicyRiskSignal | policy_news | Tushare (仅) |
| RealtimeNewsSpikeSignal | realtime_news (实时) | NewsNow Pipeline |

## 实施计划

### P0: 管道基础

**1. 实体链接自动生成**

- `entity_linking.py` 已存在 `load_stock_dict_from_cache()`，从 Parquet 读取 `stock_info` 表
- 问题：`stock_info` 表的 `name` 列是完整公司名，新闻标题中常使用简称
- 需要：从 `get_stock_list` 或现有股票池生成全量 `{名称→代码}` 映射，保留现有硬编码别名表（~300 只）作为兜底
- 验证：模拟 50+ 条新闻标题，确认匹配率

**2. 情感评分接口抽象**

- 提取 `SentimentScorer(ABC)`，包含 `score(text) -> float` 和 `batch_score(texts) -> list[float]`
- 当前 `sentiment_scorer.py` 的实现包装为 `RuleSentimentScorer`
- Pipeline 改为依赖接口而非具体实现

### P1: 数据修复

**3. 修 `stock_hot_rank` bug**

- 文件: `akshare_adapter.py` line ~4312
- 现象: `symbol="SZ000665"` 硬编码，返回的 `symbol` 列全是湖北广电
- 修复: 调用 `ak.stock_hot_rank_detail_realtime_em()` 时去掉硬编码 symbol，或确认该参数是 API 的必填占位符（如果是，则在返回后重新映射 symbol 列）

**4. 补 `policy_news` AKShare 实现**

- 文件: `akshare_adapter.py` line ~4384
- 当前: 仅 log warning 返回空 DataFrame
- 修复: 调用 `ak.stock_info_policy_news()` 或 `ak.news_policy()`（需确认 akshare 可用 API）

**5. 修 `performance_forecast` 日期过滤**

- 文件: `akshare_adapter.py` line ~2869
- 现象: 接收 start_date/end_date 参数但未应用过滤
- 修复: 获取数据后按日期列过滤

### P2: 接入验证

**6. 确认 auto_update 覆盖**

- 确认 `news_sentiment_daily` 等 9 个 news table 在 `auto_update` 的 Pass 1 中被处理
- 确认 `daily_only=True` 时不会跳过 news 表（当前会跳过 `ttl_hours > 0` 的表）

**7. 端到端验证**

- 运行 `analysis-v2 data sync daily` 或 `analysis-v2 data auto-update`
- 对每张 news 表检查 Parquet 文件是否生成
- 运行 `analysis-v2 signal list --category news` 确认 18 个信号均已注册
- 对核心信号运行 detect 验证输出格式正确
