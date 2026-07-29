# 新闻情绪前向采集运维说明（launchd 调度）

> **创建**: 2026-07-28 | **状态**: 已接入 launchd | **lineage**: forward_capture

## 1. 调度配置

| 配置项 | 值 | 说明 |
|---|---|---|
| 调度器 | launchd (macOS) | 与竞价/公告 PIT 用同一套调度骨架 |
| 触发时点 | 每交易日 16:30 CST (Asia/Shanghai) | 盘后采集，akshare 社区源稳定 |
| 默认打分 | `rule` (词典法) | 零成本、零 token、可无人值守长期跑 |
| 缺日处理 | 缺日→不伪造→日志标记"缺日" | 与竞价方案一致 |
| lineage | `forward_capture` | 仅向前累积，不可回补 |

## 2. 每日产出

```
data_cache/market_data/daily/news_raw/date=YYYY-MM-DD/          # PIT 原始快讯
data_cache/market_data/daily/news_sentiment_daily/date=YYYY-MM-DD/  # 个股日频情绪
data_cache/market_data/daily/industry_news_sentiment/date=YYYY-MM-DD/  # 行业聚合
```

## 3. 管理命令

```bash
# 安装定时任务
cd /Users/fengzhi/Downloads/git2/analysis_v2
scripts/news_sentiment/setup-launchd.sh install

# 验证状态
scripts/news_sentiment/setup-launchd.sh verify

# 查看日志（实时 tail）
scripts/news_sentiment/setup-launchd.sh logs

# 手动触发一次（测试 / 补采）
uv run python scripts/news_sentiment/daily_collect.py --date 2026-07-28 \
  --with-sentiment --with-industry --mode rule

# 只拉 raw 不跑情感（极快，用于网络抖动时补 raw）
uv run python scripts/news_sentiment/daily_collect.py --date 2026-07-28 --no-sentiment

# 移除定时任务
scripts/news_sentiment/setup-launchd.sh remove
```

## 4. 断供告警

### 4.1 自动检查（每周一跑一次）

```bash
# 检查是否有最近 5 个交易日缺日（>3Δ 天断供 → 人工介入）
scripts/news_sentiment/check_collection_health.py --threshold-days 3
```

### 4.2 告警触发条件

| 告警级别 | 条件 | 动作 |
|---|---|---|
| **WARN** | 单日 raw_new_items < 10 | 记录日志，次日观察 |
| **WARN** | 连续 3 个交易日 raw_new_items = 0 | 检查 akshare 服务状态，手动补采 |
| **CRITICAL** | 连续 5 个交易日 raw_new_items = 0 | akshare 接口可能已改版/限流，启动降级路径 |
| **CRITICAL** | news_sentiment_daily 覆盖率 0% | 检查 entity_linking / sentiment_scorer 是否报错 |

### 4.3 健康检查脚本

```bash
uv run python scripts/news_sentiment/check_collection_health.py \
  --check-raw --check-sentiment --check-coverage --min-coverage 0.05
```

## 5. 降级路径

### 路径 A: akshare 仅剩单源可用

```bash
# 切换为仅用单源（避免网络抖动变成双源都挂）
uv run python scripts/news_sentiment/daily_collect.py \
  --date 2026-07-28 --mode rule --no-industry
```

### 路径 B: akshare 完全不可用

1. raw 层无数据 → news_sentiment_daily 当日为空
2. **不需要伪造数据** — 缺日不伪造原则
3. 日志记录 `WARNING no_raw_for_YYYY-MM-DD`
4. 后续 pv_short_cycle/cgo/lhb 等因子走各自降级，不依赖新闻层

### 路径 C: entity_linking 或 sentiment_scorer 坏了

```bash
# 检查 raw 层是否正常（raw 无问题 → 情感处理有问题）
uv run python scripts/news_sentiment/daily_collect.py \
  --date 2026-07-28 --no-sentiment

# 如果 raw 正常但情感为空 → 检查 entity_linking.log / sentiment_scorer.log
# 临时降级：用 rule 模式（比 hybrid/llm 更稳），跳过 industry aggregation
```

### 路径 D: 磁盘满 / 写入失败

1. 旧分区清理：`find data_cache/market_data/daily/news_raw/ -mtime +90 -type d` 人工确认后删
2. 临时目录挪到 `data_cache/temp/news_sentiment_overflow/`（不落正式分区）
3. 修复后合并：`StoreManager.upsert_write()` 会去重

## 6. LLM 重打分（不混用）

规则：rule 词典打分与 LLM 打分的两套序列**分列存、标注打分器版本**。

```bash
# rule 模式（日常，零成本，daily_collect.py 默认）
--mode rule

# LLM 重打分历史 raw（仅在评估期需要对历史数据重打分时做一次）
--mode llm
# 输出表结构不同，llm 视图不走 news_sentiment_daily 主表

# hybrid（rule + llm 混合，评估期备选）
--mode hybrid
```

**永远不要在 daily_collect.py 里混用 rule 和 llm 结果写入同一张表**。

## 7. 与竞价/公告 PIT 共用日志

三条前向采集管线共用 `logs/` 目录和 `setup-launchd.sh` 骨架：

| 管线 | plist 标签 | 触发时点 | 日志 |
|---|---|---|---|
| 竞价 | `com.example.analysis_v2.auction-0925` | 09:25:30 | `logs/auction-0925.err` |
| 竞价 | `com.example.analysis_v2.open-0930` | 09:30:30 | `logs/auction-0930.err` |
| 公告 PIT | 无 launchd（手动触发为主） | - | `logs/announcement_pit.log` |
| **新闻** | **`com.example.analysis_v2.news-sentiment-collect`** | **16:30** | **`logs/news_sentiment_collect.err`** |

## 8. 数据恢复

```bash
# 查看已采集日期
ls data_cache/market_data/daily/news_sentiment_daily/date=*

# 补采缺日（手动，补日期不超过 5 天，避免重复劳动）
for d in 2026-07-25 2026-07-26 2026-07-27; do
  uv run python scripts/news_sentiment/daily_collect.py \
    --date "$d" --with-sentiment --with-industry --mode rule
done
```

## 9. 预期量级

| 指标 | 典型值 | 说明 |
|---|---|---|
| raw_new_items/日 | 5 ~ 200 | akshare 五源快讯，盘后高峰期可达 200+ |
| sentiment_rows/日 | 3 ~ 178 | entity linking 过滤后剩余 |
| sentiment_symbols/日 | 3 ~ 178 | 有情感得分的股票数 |
| industry_rows/日 | 1 ~ 25 | 行业数（31 个 SW-L1 行业） |
