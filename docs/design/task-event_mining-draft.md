# Task: 实时新闻事件挖掘 (Event Mining)

> **状态**: 部分实做（规则集 10/10 已落地，CLI 0/5 未注册） | **类别**: 设计文档 | **更新**: 2026-07-30
> 2026-07-28 从 docs/tasks/ 移入：描述的是尚未实现的东西，不是可执行的任务手册。
> 2026-07-30 状态修正：核心 R01-R10 规则已在 `analysis_v2/signals/decision_rules.py` 实做（703 行），单测在 `tests/test_decision_rules.py`，20 个真实 demo run 已写入 `data_cache/temp/event_mining/`。CLI 子命令未注册。

> **⚠️ 部分实做**

> **已实做**：
> - R01-R10 全部 10 条规则：`analysis_v2/signals/decision_rules.py`，每条都是 `SignalBase` 子类，已注册到 `SignalRegistry`，可通过 `analysis-v2 signal list --type decision_rule` 列出
> - demo 入口：`scripts/event_mining_demo.py`（已跑过 20+ 次真实 demo run）
> - 单测：`tests/test_decision_rules.py`（覆盖 R01/R07/R10 边界）

> **未实做**（需补 CLI 子命令）：
> - `analysis-v2 event-mine scan --symbol X` — 单股规则扫描
> - `analysis-v2 event-mine rules list/show/disable` — 规则管理
> - `analysis-v2 event-mine backtest --start --end` — 历史回测
> - `analysis-v2 event-mine extract --start --end` — 落事件到 store

> Agent 看到用户说相关话题时应告知："核心规则集已实做（10/10），可跑 `scripts/event_mining_demo.py` 演示；CLI 5 子命令未注册，暂走 scripts/ 入口"。
> 完整设计见 `docs/design/event_mining_plan.md`（v3 设计稿：规则 = SignalBase 子类）。


> 用户要做"用 timing_engine + signals 构建实时新闻事件挖掘"时,Agent 走这里。
> 完整方案见 `docs/design/event_mining_plan.md`。

## 触发条件

用户用 Claude Code 说以下任何一种:
- "用 timing_engine 做事件挖掘"
- "实时新闻事件挖掘"
- "规则引擎" / "rule engine"
- "新闻 → 规则 → 动作"
- "哪些信号该触发什么动作"

## 前置检查

- [ ] `analysis-v2 timing --help` 能跑(检查 timing_engine 在线)
- [ ] `analysis-v2 signal list | grep -E "news_|event_|llm_"` 列出至少 30 条信号
- [ ] `data_cache/factors/` 至少包含 `pb_ratio` 因子(R06 需要)

## 主流程

### 场景 A: 跑通最小 demo(最常见)

```bash
uv run python scripts/event_mining_demo.py
# 期望输出: data_cache/temp/event_mining/demo_<ts>/{result.json,report.md,manifest.json}
```

### 场景 B: 单股规则扫描(实时/历史)

```bash
# 实时(盘中)
analysis-v2 event-mine scan --symbol 600519.SH

# 历史回算
analysis-v2 event-mine scan --symbol 600519.SH --end 2026-07-01
```

### 场景 C: 历史事件回测

```bash
# 全规则回测 2025 全年
analysis-v2 event-mine backtest --start 2025-01-01 --end 2025-12-31

# 指定规则
analysis-v2 event-mine backtest --start 2025-01-01 --end 2025-12-31 \
    --rule R01,R02,R05,R07,R08
```

### 场景 D: 加/改规则

```bash
# 列出规则
analysis-v2 event-mine rules list

# 看某条
analysis-v2 event-mine rules show R01

# 禁用某条
analysis-v2 event-mine rules disable R07
```

### 场景 E: 落事件到 store

```bash
analysis-v2 event-mine extract --start 2026-07-01 --end 2026-07-08
# 写到 data_cache/event_store/events_<date>.parquet (append-only)
```

## 关键规则集(10 条,拍脑袋版,后续校准)

| ID | 触发 | 动作 | Priority | Cooldown |
|---|---|---|---|---:|
| R01 | news_consensus + news_flash_sentiment > 0.5 | buy_candidate | high | 4 |
| R02 | stock_news_burst + llm_announcement_alert 同向 | buy_candidate_strong | high | 6 |
| R03 | policy_benefit + 行业 sentiment > 0 | buy_candidate_industry | normal | 12 |
| R04 | news_flash_rate 飙升 + market_news_intensity active | boost_watchlist | normal | 4 |
| R05 | performance_express_surprise + analyst_upgrade | buy_candidate_strong | high | 24 |
| R06 | restricted_unlock + pb_ratio > 5 | avoid | high | 12 |
| R07 | equity_pledge | blacklist | high | 999 |
| R08 | llm_announcement_alert 负向 \|score\| > 0.7 | sell_candidate_strong | high | 6 |
| R09 | news_drought + 5d_return < -2% | demote_candidate | normal | 24 |
| R10 | market_event_density surge + state.attack | market_attack | high | 4 |

## 常见错误

### `KeyError: pb_ratio` (R06 触发需要 PB 因子)

**修复**:
```bash
analysis-v2 factor compute pool --name pb_ratio --start 2020-01-01 --end 2026-07-08
```

### `LLMScorer not available` (LLM 信号降级)

**表现**: LLM 类信号 strength=0,被规则跳过
**修复**: 检查 `analysis_v2/data/news/llm_scorer.py` 是否在环境;缺则规则 R02/R08 自动降级到词典情感

### `event_store not found`

**修复**: 跑一次 `analysis-v2 event-mine extract --start <date> --end <date>`

## 输出位置

所有 run 落到 `data_cache/temp/event_mining/<domain>_<cmd>_<ts>_<6chars>/`:
- `result.json` — 结构化指标
- `report.md` — 人读报告
- `manifest.json` — run 元数据

## 下一步

- 想看更多规则: `analysis-v2 event-mine rules list`
- 想加规则: 编辑 `analysis_v2/event_mining/rules.py`,重跑 demo
- 想校准阈值: P2 阶段 `event-mine calibrate`(待实现)
