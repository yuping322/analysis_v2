# 实时事件基础设施技术方案 — 数据正确 + 信号账本 + 盘后流水线

> **状态**: 设计稿 v1 | **类别**: 基础设施 | **更新**: 2026-07-13
> **前提**: 不迭代架构、不写新因子；全部构建在现有模块之上。
> **路线**: 武器库齐全 + 数据正确 → paper trading 记录一切 → 事后归因 + 主观决策。

---

## 0. 总览

| 编号 | 工作项 | 优先级 | 工作量 | 依赖 |
|---|---|---|---:|---|
| W1 | 原始新闻事件落盘 `news_raw` | P0 | ~1 天 | 无 |
| W2 | 信号账本 `signal_ledger`（含 judgment_log 随机数地雷修复） | P0 | 2-3 天 | 无 |
| W3 | 数据质量修复收尾 + CI 防复发 | P0 | 2-3 天 | 无 |
| W4 | 实体链接金标准测试集 | P1 | 0.5-1 天 | W1（取样本） |
| W5 | LLM 打分可复现（版本化缓存 + fallback 标记） | P1 | ~1 天 | 无 |
| W6 | 盘后公告 → 次日开盘流水线（第一个消费方） | P1 | 2 天 | W2, W5 |
| W7 | 管线健康监控 `data health` | P2 | ~1 天 | W1 |
| W8 | 结构化事件历史复盘器（可选） | P2 | ~1 天 | W2 |

节奏建议：第 1 周 W1+W5+W2 开工；第 2 周 W2 收尾 + W6；第 3 周 W3+W4+W7。
W1 最优先——**落盘晚开始一天，实时方向就少一天可复盘的历史**。

---

## W1. 原始新闻事件落盘（news_raw）

### 现状问题

`data/newsnow_adapter.py` 的 `get_all_news()` 纯内存返回，无落盘、无到达时间戳、无去重。
系统"当时看到了什么、什么时候看到的"事后不可复现 → 无复盘、无审计、无延迟测量。

### 表设计

在 `core/schemas/news_event.py` 按现有 `TableSchema` 模式注册：

```
name         = "news_raw"
primary_key  = ["content_hash"]
columns:
    content_hash   str   md5(source_id + "|" + title)，主键去重
    cluster_id     str   md5(normalize(title))，跨源同事件聚类（回声检测）
    source_id      str   newsnow 源 ID / "ak_news_flash" / "ak_policy_news"
    source_name    str
    column         str   源分类（finance / hottest ...）
    title          str
    url            str
    pub_date       ts    源声称的发布时间（UTC+8）
    first_seen_at  ts    本系统首次抓到的时间（UTC+8，写入时 now()）
    extra          str   JSON
```

`normalize(title)`：去空白/标点/常见源后缀（如"| 华尔街见闻"），小写。v1 用精确
normalized-hash 聚类即可，不引入 simhash——先跑起来，聚类精度后续用金标准集（W4）评估再定。

时区统一 Asia/Shanghai（复用 `data/event_live.py` 的 `_SH_TZ` 常量，建议上移到
`core/config.py` 供两处引用）。

### 采集器

新文件 `analysis_v2/data/news/raw_collector.py`（~150 行）：

```
poll_once(sources: list[str] | None) -> int:
    1. NewsNowDataSource.get_all_news()           # 已有
    2. AkshareDataSource.get_news_flash()          # 已有，东财快讯，双源互备
    3. AkshareDataSource.get_policy_news()         # 已有
    4. 计算 content_hash / cluster_id / first_seen_at
    5. 载入近 3 日已存 hash 集合 → 过滤已见条目
    6. 新条目 append 到当日分区
    返回新增条数
```

存储路径沿用 `event_live` 的分区约定：
`data_cache/market_data/daily/news_raw/date=YYYY-MM-DD/data.parquet`。
当日追加 = 读当日文件 + concat + drop_duplicates(content_hash) + 覆写
（单日几千行，每 5 分钟重写一次成本可忽略，不引入新存储引擎）。

### CLI 与调度

```
analysis-v2 data news-poll               # 单次
analysis-v2 data news-poll --loop --interval 300   # 常驻轮询
```

注册进 `cli_commands/`（挂在 data 命令组下）。调度：交易日 08:30-16:00 每 5 分钟、
16:00-23:00 每 30 分钟（盘后公告窗口不能停）。用系统 cron 或既有 Routine 机制。

### 验收

- [ ] 连续轮询 1 小时，重复率 0（同 hash 不重复入库）
- [ ] `first_seen_at - pub_date` 延迟分布可查询（这是后续所有时效性分析的基础）
- [ ] 单元测试：去重、标题归一化、时区、当日追加幂等性

---

## W2. 信号账本（signal_ledger）

### 现状问题

1. `timing_engine/output.py` 的 `SQLiteHandler` 只落 scan 级汇总（方向/置信度），
   **不落单信号明细**，无法按 signal_name 归因。
2. `attribution/judgment_log.py` 已有 judgments + outcomes（多 horizon 事后验证）的
   完整模式，但只服务主题研究。
3. **地雷（必须修）**：`judgment_log.py` outcomes 回填在无行情数据时走
   `np.random.seed(...); fwd_ret = np.random.randn() * 0.05` 的模拟兜底，
   写入的假收益与真实收益**无任何字段区分**。

### 修复（P0，先于新建）

- `judgment_log.py`：删除模拟兜底分支，改为跳过 + `logger.warning`，
  未回填的 judgment 保持无 outcome 状态（可查询"待回填"清单）。
  若测试依赖模拟路径，测试改用注入的 mock 行情，不许污染生产表。

### 新表设计

新文件 `analysis_v2/attribution/signal_ledger.py`（复刻 judgment_log 的 DuckDB 模式），
库文件 `CACHE_DIR / "signal_ledger.duckdb"`（`core/config.py` 加常量 `SIGNAL_LEDGER_PATH`）：

```
triggers:
    id             BIGINT PK
    ts             TIMESTAMP   触发时间（信号产生时刻，非收盘）
    symbol         TEXT
    signal_name    TEXT        SignalResult.signal_name / rule 名
    direction      TEXT        buy/sell/hold
    strength       REAL
    source         TEXT        timing_scan | afterhours | manual
    is_llm         BOOLEAN
    llm_fallback   BOOLEAN     LLM 打分是否为词典兜底（W5 透传）
    metadata       TEXT(JSON)  rule_id / action / prompt_version / 关联 news content_hash
    UNIQUE(ts, symbol, signal_name)

outcomes:
    trigger_id     BIGINT
    horizon_days   INTEGER     1 / 5 / 20
    entry_date     DATE        T+1 开盘日
    forward_return REAL
    benchmark_return REAL      中证全指同窗口
    excess_return  REAL
    max_drawdown   REAL
    filled_at      TIMESTAMP
    PRIMARY KEY(trigger_id, horizon_days)
```

**无模拟兜底路径**：行情缺失 → 不写 outcome，`ledger-report` 单列"未回填数及原因"。

### 写入路径

新增 `LedgerHandler`（订阅 `OutputBus`，与 SQLiteHandler 并存互不影响）：
从 scan 事件中逐条提取 SignalResult 写 triggers。盘后流水线（W6）直接调用
`SignalLedger.record()` 写入，source="afterhours"。

### 回填与报表 CLI

```
analysis-v2 attribution ledger-backfill        # 回填已到期 horizon 的 outcomes
analysis-v2 attribution ledger-report --window 30
```

- 回填口径：entry = 触发次日开盘（ts 在 15:00 前算当日收盘后 → 仍是次日开盘），
  与 `docs/spec_forward_returns_20260706.md` 对齐；基准 = 中证全指。
- 报表：按 signal_name 聚合 → 触发数 / 命中率 / 平均超额 / 分布分位 / llm_fallback 占比，
  markdown 输出到 `TEMP_REPORTS_DIR`。**这张周报就是 paper trading 的核心产出物。**
- 调度：每交易日 `data sync daily` 之后跑 backfill。

### 验收

- [ ] timing scan 一次，triggers 表出现全部触发信号明细
- [ ] 构造 20 个历史时间戳的假 trigger，backfill 后 outcomes 数值与手算一致
- [ ] judgment_log 模拟分支已删，`grep "random" attribution/judgment_log.py` 无生产路径命中

---

## W3. 数据质量收尾 + CI 防复发

`docs/data_quality_remediation_plan.md`（07-08 扫描：114 表 102 有问题）已有完整方案，
读侧防御 `core/store/normalize.py` 已落地。本工作项 = 把该文档执行到 P2 全绿：

1. **P1 收尾**：dual-write 合并（17 表）、字段映射修复、游离 parquet 清理，按原文档执行。
2. **CI 防复发（新增部分）**：
   - `analysis-v2 schema audit`（`schema_cmds.py` 已有基础）输出 JSON 结果；
   - 新增 pytest 用例 `tests/test_data_quality_gate.py`：对**最近 30 天有写入的表**跑
     schema 一致性 + 主键重复率 + 空值率阈值断言，标记 `@pytest.mark.slow`；
   - 每日 cron 在 sync 后跑一次 audit，非零退出即在 `data health`（W7）里报警。
3. **SOURCELESS_TABLES 清零**：`news_sentiment_daily` / `policy_news` 由 W1+现有
   fetcher handler 供数后从清单移除；其余各表要么补 adapter 要么显式标注"接受无源"。

验收：重跑全量扫描，P0/P1 问题数 = 0；audit 进入每日 cron。

---

## W4. 实体链接金标准测试集

新闻→股票映射（`data/news/entity_linking.py`）是所有实时新闻信号的第一环，无准确率
度量 = 整条链路精度未知。

1. 从 news_raw 首周数据抽 150-200 条（分层：快讯/公告类/政策类/热榜）；
2. LLM 预标注 → 人工复核，存 `tests/golden/entity_linking_golden.jsonl`
   （字段：title, expected_symbols, note）；
3. `tests/test_entity_linking_golden.py`：precision ≥ 0.95、recall ≥ 0.80 断言
   （阈值首轮实测后校准）。改 entity_linking 必须过此闸。

---

## W5. LLM 打分可复现

现状：`llm_factors.py` 的缓存 key 只有文本 hash；fallback 词典分（confidence=0.3）
与真 LLM 分无结构化区分；打分结果散落 JSON。

1. `LLMScorer` 及四个子类加类属性 `PROMPT_VERSION: str`（如 "forecast_v1"）；
2. 缓存/存储 key = `md5(model + prompt_version + text)`；
3. `LLMDetailedScore` 加 `is_fallback: bool` 字段，fallback 路径显式置 True
   （替代"confidence==0.3"这种隐式约定）；
4. 打分结果统一落 Parquet 表 `llm_scores`（注册进 schema 体系）：
   `domain, content_hash, model, prompt_version, emotional_score, event_type,
   magnitude, urgency, confidence, is_fallback, reasoning, scored_at`，
   主键 `(domain, content_hash, model, prompt_version)`；
5. `llm_factors.py` 各因子 compute() 改为**只读 llm_scores 表**，不再在因子路径内
   现调 API（打分由 W6 离线批处理负责）。这不是架构迭代，是把已有的"缓存优先"
   意图落实——两个口子（`_LLM_CACHE`、StorageDataSource）代码里都已留好。

验收：同一文本重复打分 0 API 调用；换 PROMPT_VERSION 后自动视为新 key；
账本与评估侧可按 `is_fallback` 过滤。

---

## W6. 盘后公告 → 次日开盘流水线（第一个消费方）

把 W1/W2/W5 串成第一条端到端产出线。选它先行的理由：A 股重磅公告集中在盘后，
有一整晚给 LLM 打分——**无盘中延迟竞赛，是实时库中"不会翻车"程度最高的一条**。

### 晚间批次（19:00 与 22:00 各一次，幂等）

```
analysis-v2 research afterhours-scan --date today
    1. get_stock_announcement(当日) + get_performance_forecast/express 增量   # 已有接口
    2. AnnouncementLLMScorer / ForecastLLMScorer 批打分 → llm_scores          # 已有 scorer
    3. 规则分层:
       - 强正面(score>+0.6, 非fallback) → 次日观察单 watchlist
       - 强负面 → 若在持仓/自选 → 退出警报（对应 R08 语义）
    4. 写 signal_ledger (source=afterhours, metadata 带 content_hash)
    5. markdown 报告 → TEMP_REPORTS_DIR/afterhours/YYYY-MM-DD.md
```

### 早盘确认（09:26，可选第二期）

watchlist 标的拉集合竞价（`get_call_auction` 已有）：竞价超额强度达标 → watchlist
升级为"关注执行"，否则降级。升降级同样写账本——让"竞价确认是否有增量"三个月后
自己用账本数据回答。

### 与主观决策的接口

报告 + 账本就是决策输入。人工最终动作可用
`analysis-v2 attribution judge`（judgment_log 已有的 judgments 表）登记，
与信号账本共用 outcomes 回填口径，三个月后可对比"系统信号 vs 人工判断"命中率。

### 成本

每日公告 + 预告约 200-800 条文本，DeepSeek 约 0.5-2 元/日，忽略不计。

---

## W7. 管线健康监控

```
analysis-v2 data health
    - news_raw 各源最近 first_seen_at 距今时长（源断供检测）
    - 轮询间隔分布（cron 掉了没）
    - 当日 schema audit 结果（W3）
    - llm_scores 当日 fallback 占比（API 挂了没）
    输出终端表格；任一红线 → 非零退出（供 cron 告警）
```

---

## W8.（可选）结构化事件历史复盘器

预告/解禁/回购/质押有全历史 + 公告日期，**不需要等数据积累**即可复盘：

```
analysis-v2 research event-study --table performance_forecast --group 预告类型
    事件前后 -20d ~ +60d 超额收益曲线，分年份/市值/子类型切片
    复用 evaluation/ 前向收益 + W2 的回填口径
```

一天工作量，产出即用于"武器库里哪些事件因子先信、哪些后信"的主观判断输入。

---

## 明确不做

- 不改 SignalOrchestrator / VotingAggregator / engine.py 内部（W2 只挂新 Handler）
- 不写新因子、新信号
- 不做公告 PDF 全文抓取（标题 + 预告变动原因文本先行；全文是 W6 验证有效后的下一站）
- 不引入消息队列/新数据库（DuckDB + Parquet + cron 足够当前量级）
- 不做盘中秒级抢跑类信号（散户无此优势，W6 的盘后窗口才是）

## 风险

| 风险 | 缓解 |
|---|---|
| NewsNow 公共实例单点 | W1 双源（+akshare 快讯）；base_url 可配，必要时自托管 |
| akshare 接口变更 | W3 的 CI audit + W7 健康监控当日发现 |
| LLM 打分不可复现 | W5 版本化 key；温度已固定 0.05 |
| 账本被模拟数据污染 | W2 删除随机兜底；is_fallback 全链路透传 |
