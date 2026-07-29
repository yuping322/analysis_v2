# 新闻情绪 Alpha 设计方案（换信息源路线·以复用为唯一原则）

> **状态**: 设计方案（采集定时化已落地，kill-gate 2026-07-29 PASS，数据累积中） | **创建**: 2026-07-27 | **Kill-Gate 结果**: PASS (增量信息通过) → 详见 `docs/research/news_sentiment_kill_gate_20260729.md`
> **上游**: `docs/research/ammo_exhaustion_and_dimension_pivot_20260727.md` §4.2
> **姊妹方案**: `auction_minute_data_plan_20260723.md`、`announcement_pit_plan_20260723.md`
>   （同属"前向采集先行"的数据工程，共用 cron 基建）
> **边界**: 全部研究在 analysis_v2 内完成，不修改 short-alpha-admission 仓库。

---

## 0. 一句话结论

新闻情绪的因子、实体链接、情感打分、聚合管道**全部已经开发完毕**（6300 行因子 +
完整 `data/news/` 管道），**唯一真正缺的是数据历史深度**——akshare 社区源只给滚动
30–60 天，无法回测。所以本方案的核心不是开发，而是**把已有的 PIT 采集器定时化、
前向累积历史**，且并入竞价/公告 PIT 已建的 cron，不建第三套。这是一个"现在按一个
低成本按钮、6–12 个月后才能收获"的慢变量项目。

---

## 1. 已有基础设施盘点（证明：零因子开发）

用户要求"不要重复开发、尽量复用"。勘察结论是**几乎不需要开发新代码**。三层全在：

### 1.1 数据采集层（已是 PIT 采集器）

`analysis_v2/data/news/raw_collector.py`：
- 数据源：**akshare `get_news_flash()` 五源快讯（cls/em/sina/futu/ths，无需 token）**
  + tushare（需高积分，无权限静默跳过）；
- **按到达时间落盘**到 `news_raw` 表（`market_data/daily/news_raw/date=YYYY-MM-DD/`），
  `content_hash` 主键去重——这天然就是 PIT（到达时间即 known_at），无前视风险；
- 意味着：**只要每天跑，就能前向累积任意深度的历史**。

### 1.2 加工管道层（entity linking + 情感打分全实现）

`analysis_v2/data/news/`：

| 文件 | 职责 | 状态 |
|---|---|---|
| `news_sentiment_pipeline.py` | raw → 实体链接 → 情感打分 → 日频聚合 → 滚动标准化 | ✅ 端到端 |
| `entity_linking.py` | 新闻 → 股票 | ✅ |
| `sentiment_scorer.py` / `llm_scorer.py` / `llm_client.py` | rule / llm / hybrid 三模式打分 | ✅ |
| `concept_extractor.py` / `sector_aggregator.py` | 概念/板块级聚合 | ✅ |
| `classifier.py` | 新闻分类 | ✅ |

产物面板：`news_sentiment_daily`（个股级：sentiment_mean/std、news_volume、
positive_ratio、source_count、sentiment_zscore）、`industry_news_sentiment`、
`concept_sentiment`。

> **修正上游战略文档**：`ammo_exhaustion_and_dimension_pivot_20260727.md` §4.2 曾称
> 新闻情绪"缺 entity linking + 情感打分"。本次勘察证实这两者**早已实现**，该判断
> 过时，以本文为准。真正缺的只有数据历史深度。

### 1.3 因子层（6300 行、几十个已注册因子）

| 模块 | 行数 | 内容 |
|---|---|---|
| `news_factors.py` | 869 | 情感/热度/分析师/内部交易/合同公告/互动/政策 |
| `news_alpha_factors.py` | 1020 | 情感深化 + 新闻vs价格背离 + 漂移 + 复合 |
| `news_v2_factors.py` | 1095 | 进阶情感派生因子（向量化） |
| `news_event_factors.py` | 497 | 分层事件因子（从 5 列聚合派生） |
| `news_structure_factors.py` | 604 | 新闻结构因子 |
| `sector_news_factors.py` | 419 | 板块/概念新闻因子 |
| `sentiment.py` / `defense_sentiment*.py` | 1200+ | 情绪因子（部分防御向） |

全部通过 `FactorRegistry.register` + `compute_batch` 向量化，可直接进 evaluation。

**盘点结论**：数据源、管道、因子三层都在。要做的是"跑起来 + 评估 + 筛选"，
不是"开发"。

## 2. 唯一真瓶颈：数据历史深度（附证据）

`docs/research/news_sentiment_ic_report.md`（07-19）已经暴露了这个死结：

- **数据范围仅 2026-05-20 ~ 2026-07-17，42 个交易日**；
- akshare 东财社区 API "只提供最近 ~30-60 交易日"，历史不可回补；
- 5d IC 只有 4–11 个 date 的样本；**20d horizon 直接 nan（样本不足）**；
- 初步信号方向对但不可信：`daily_sentiment` 5d Full IC 0.052 / IR 0.494、
  `sentiment_5d_ma` 5d Full IC 0.041；`sentiment_5d_change` 为负（反转迹象）。

**这与竞价数据是同一个病**：不是因子不行，是没有可回测的历史。区别于可转债
（token 解锁即得多年历史、可快速证伪），新闻情绪是**只能靠时间前向累积的慢变量**。

## 3. 唯一动作：定时化前向累积（复用，不新建）

### 3.1 每日采集 job

复用现成入口，配定时任务：

```text
每交易日（建议盘中多档 + 盘后一次）：
  1. raw_collector 拉 akshare 五源快讯 → news_raw 表（PIT，content_hash 去重）
  2. news_sentiment_pipeline：raw → entity linking → 情感打分(rule 默认/hybrid) →
     news_sentiment_daily 日频聚合 + 滚动标准化
产物按 date 分区累积，known_at = 到达时间，无前视
```

### 3.2 并入已有 cron，不建第三套

竞价（`scripts/auction_minute_data/`）和公告 PIT（`scripts/research/announcement_pit/`）
已经各自建立了"前向采集 + 定时任务"基建。新闻采集**并入同一套调度**（同一批
launchd/cron），共享失败告警、缺日不伪造、PIT lineage 分离的原则。这是本方案
"复用"要求在工程层的落地——三条数据线一套采集骨架。

### 3.3 打分模式选择（成本控制）

- 默认 `rule`（词典法）：零成本、可长期无人值守跑，先把量攒起来；
- `hybrid`/`llm`：仅在数据攒够、进入评估期后，对**历史 raw 重打分**一次即可
  （raw 已落盘，打分可离线回溯，不需要实时 LLM）。这样避免每日 LLM 调用成本。

## 4. 数据攒够之后的评估 → 迁入路线（复用因子）

积累到足够 lockbox 深度（保守 ≥ 12 个月、≥ 200 交易日）后启动，全程复用现有因子：

```text
E1  短线口径 IC 重评（复用现有几十个因子 + evaluation/conditional_ic）
    宽可交易 universe × 5d/10d，逐因子 IS/OOS IC/IR/FDR
E2  去重快检（kill-gate）
    与已迁量价/事件因子（pv_short_cycle、cgo、lhb、pead）的截面秩相关
    |ρ|≥0.6 → 该因子无增量，砍
E3  短线建仓 + 可成交性
    日频 top 组合、D5/D10、T+1 一字板剔除、成本 0/15/30bp
E4  trial census + 迁入包草案（仅当 E1-E3 过）
    strategy_card + import_package，对齐 STRATEGY_IMPORT_GUIDE
```

**Kill gate**：
- Kill A（数据）：累积 < 200 交易日 → 不进入评估，继续攒；
- Kill B（增量）：所有情感因子与已迁因子 |ρ|≥0.6 → 无信息源增量，关闭；
- Kill C（短窗）：宽 universe 5d/10d IC 消失或 IS/OOS 翻向 → 窄口径产物，砍；
- Kill D（可成交）：扣成本后 net Sharpe < 0 或收益集中 → 纸面信号，砍。

## 5. 战略定位：慢变量，排在可转债之后，但现在就该启动采集

| 维度 | 可转债 | 新闻情绪 |
|---|---|---|
| 数据历史 | 可回补（token 即得多年） | **不可回补，只能前向累积** |
| 到结论的时间 | 4–5 周（快速证伪） | 6–12 个月（等样本） |
| 主要投入 | 研究精力（因子/回测） | **一次性配 cron，然后等** |
| 因子开发 | 需新建可转债因子 | **零开发（已全有）** |
| 现在该做 | 配 token → 启动 Phase 0 | **配 cron → 开始累积** |

两者不冲突：可转债花研究精力做快变量；新闻情绪现在只按"启动采集"一个低成本
按钮，让时间替你积累。**启动越早越好**——今天不采，今天的新闻就永远没了，和竞价
同理。等 6 个月后想评估时才发现没数据，才是真正的浪费。

## 6. 分阶段计划

```text
Phase N0  采集定时化（1-2 天工程，现在就做）
  ├─ raw_collector + news_sentiment_pipeline 接入已有 cron（复用竞价/公告 PIT 调度）
  ├─ rule 模式默认，零成本长期跑
  └─ 缺日不伪造，PIT lineage=forward_capture
Phase N1  静默累积（6-12 个月，无人值守）
  └─ 每日产出 news_sentiment_daily，按 date 分区攒历史
Phase N2  评估（累积 ≥ 200 交易日后，复用 §4 E1-E4）
  └─ 现有因子直接进 evaluation，不开发新因子
Phase N3  迁入（仅当 N2 全过）
  └─ 迁入包草案交 short-alpha 准入
```

## 7. 诚实声明

1. **这是慢变量，不要期待近期产出**。它的正确姿势是"现在花 1-2 天配好采集，然后
   忘掉它 6-12 个月"，而不是马上出策略。把它和可转债并列做"近期弹药"是误解——
   可转债才是近期能出结论的，新闻是长线布局。
2. **情感因子信噪比历史就低**（业内锚 IC +0.02~0.04），即使数据攒够，大概率也是
   小权重 overlay 而非主仓。评估期的 Kill B（与已迁因子去重）很可能砍掉一批——
   短线量价里已经隐含了大量情绪信息。
3. **akshare 免费源长期稳定性不可承诺**：五源快讯接口可能改版/限流，N0 要包含
   断供告警和降级路径（同竞价方案）。
4. **rule 词典打分 vs LLM 打分的口径差异**：长期用 rule 攒量、评估期用 LLM 重打分
   历史 raw，两套 sentiment 序列必须分列存、标注打分器版本，不可混用。
5. **本方案勘察修正了上游战略文档 §4.2 的一处过时判断**（"缺 entity linking +
   情感打分"）——那两者早已实现，实际缺口只有数据历史。
