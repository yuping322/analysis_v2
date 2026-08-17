# Task: 每日例行（Daily Routine）
> **状态**: 活跃 | **类别**: 任务手册 | **更新**: 2026-07-30
>
> 公共约定（输出路径 / 后台任务 / 退出码 / **并发红线**）见 [`_common.md`](_common.md)。
> 本手册用到的命令在 [`docs/reference/cli_command_map.md`](../reference/cli_command_map.md)
> 的 S2.B1–S2.B6 / S2.W / S2.M 节登记。

## 设计前提：这里没有 `analysis-v2 daily` 命令，也不会有

例行流程是**五个独立的块**，块与块之间全是判断：数据体检没过还要不要往下算因子？
只有 3 个因子坏了要不要整批停？今天数据源挂了要不要跳过评估？

把这些判断固化成代码，等于每次判断变化都要改代码——所以**编排留在这份文档里，
由 agent 每次按当天实际情况组装**。块本身都是现成 CLI，不需要新代码。

> 判据见 `docs/research/code_config_doc_boundary_20260728.md` §3.4：
> 代码只放"业务上本来就是一步"的块（中间状态不可见、必须原子）。
> 多块串联是编排，归这里。

## 触发条件

- "跑一下今天的例行" / "每日流程" / "daily"
- "更新数据然后算因子" / "走一遍完整流程"
- 定时触发（cron / launchd / GitHub Actions 调用 agent）

## 可用的块

每个块都是独立可跑、可单独重跑的。**不要假设必须按顺序全跑完**。

**B0（看状态）不在下表里**：开工前先跑 [`state_check.md`](state_check.md) S1.1 决定
今天要做什么。例行的每一个"要不要跑下一块"的判断，判据都来自那本。

| # | 块 | 频率 | 前置条件 | 典型耗时 |
|---|---|---|---|---|
| B1 | 取数 | 每日 | `.env` 有 token；无其他 sync 在跑 | 30min–6h |
| B2 | 体检（**闸门**） | 每日 | B1 完成（或跳过 B1 只看现状） | <1min |
| B3 | 算因子 / 维度 | 每日 | B2 通过；**无其他因子计算在跑** | 10min–2h |
| B4 | 信号与观察单 | 每日（盘后） | B3 完成 | 1–20min |
| B5 | 建仓 / 调仓 | 按策略调仓频率 | B3 完成；策略有部署证书 | 1–15min |
| B6 | 报告与归因 | 每日 / 按需 | B4 或 B5 完成 | <5min |
| W | 周块 | 每周 | 一周的 B1–B3 已完成 | 10–60min |
| M | 月块 | 每月 | — | <10min |

### B1 取数

```bash
analysis-v2 data sync --dry-run                      # 先看要下什么，别直接开跑
analysis-v2 data sync daily --background --timeout 7200
analysis-v2 news collect-raw                         # 快讯/政策新闻原始流落盘
analysis-v2 market sentiment collect                 # 当日涨停/跌停池
```

`data sync` 的档位：`daily` / `bulk` / `event` / `funds` / `news` / `static` /
`concepts` / `ondemand` / `all`。日常只跑 `daily`；财务、宏观走 `bulk`（周块）。

**`data sync` 本身就是增量的**：不加 `--force` 时只补缺失日期，不重下已有分区
（`should_skip` / `incremental_range` 增量判断，见 `data_download/incremental.py`）。
需要重下时才加 `--force`——"数据被修正过"或"发现历史有洞"的场景。

> 2026-08-07（P6-B1）起没有 `data auto-update` 了：旧 `DataFetcher.auto_update`
> 随旧栈 adapter 一起退役，而 `data sync` 不加 `--force` 的行为与它等价，
> 不需要单独一个子命令。

### B2 体检（闸门）

**这是唯一的闸门。没过就不要往下算因子。**

```bash
analysis-v2 data freshness                           # 关键表到没到目标日
analysis-v2 data qa inventory                        # 缓存清单 + 异常检测
tail -20 data_cache/temp/audit/quality_gate/$(date +%F).jsonl
```

判据不明确时再往下查：

```bash
analysis-v2 data qa quality                          # 五维数据质量评分卡
analysis-v2 data qa validate                         # 多源交叉验证
analysis-v2 data qa compare                          # 数据源对比
analysis-v2 data qa spot                             # 抽查具体几行
```

体检没过 → **停下修数据**，不要"先算着看看"：

```bash
analysis-v2 data fix                                 # schema 漂移：统一类型 / 补缺列 / large_string
analysis-v2 data backfill                            # 回填因子 parquet 的缺失列
```

修不动的走 [`data_sync.md`](data_sync.md) 的失败处理。

### B3 算因子 / 维度

```bash
analysis-v2 factor factor-batch --start-date <起> --end-date <止>   # 主入口
analysis-v2 factor pool                              # 90+ 因子向量化批算 + IC
analysis-v2 dim build                                # 全量构建 dim_scores 缓存
analysis-v2 theme cache                              # 重建 themes.parquet + 失效主题缓存
```

**这四个都不能互相并行，也不能与 B1 并行**（`_common.md` §一）。
`dim build` 和 `theme cache` 依赖 `factor-batch` 的产出，放它后面。

### B4 信号与观察单

```bash
analysis-v2 signal scan --symbol <代码>              # 扫描标的上的所有信号
analysis-v2 signal entry-overlay --symbol <代码>     # 入场叠加：15 TA 因子 + 打分
analysis-v2 timing scan                              # 择时引擎单次扫描
analysis-v2 timing live                              # 盘中持续扫描（实盘，长驻）
analysis-v2 news afterhours-scan                     # 盘后公告 LLM 打分 → 次日观察单 + 信号账本
analysis-v2 news discover-concepts                   # LLM 从近期新闻发现热点概念
analysis-v2 dt predict                               # 预测 T+1 龙虎榜 net buy top-K
```

**`timing live` 是长驻进程**，不是一次性命令——盘中起、收盘停，不要放进 cron 的
每日串行流程里。

**`news afterhours-scan` 写信号账本**，B6 的归因要用它，别跳过。

### B5 建仓 / 调仓

**只对拿到部署证书的策略跑**（证书从 [`research_loop.md`](research_loop.md) G7 来）。

```bash
analysis-v2 strategy run --name <策略名>             # 运行单个在册策略
analysis-v2 backtest strategy-a                      # Strategy A：质量多因子，每日选股
analysis-v2 etf run                                  # ETF 轮动 + 个股选择
analysis-v2 beta run                                 # Beta 轮动
analysis-v2 ml build-weights                         # ScorePanel → 门控建仓 → Weights
```

**`ml build-weights` 的产物不会自己进主链**：它落 `data_cache/ml_data/`，
要用必须人工搬运进 `backtesting.execute_weights`（ADR-0009）。这是设计。

调仓前看一眼拥挤度（[`state_check.md`](state_check.md) S1.4 的 `score crowding`）——
拥挤度高时加仓是在给别人抬轿。

### B6 报告与归因

```bash
analysis-v2 attribution ledger-backfill              # 回填信号账本前向收益（缺行情则跳过）
analysis-v2 attribution verify                       # 计算事后验证结果
analysis-v2 attribution report                       # 归因 Markdown 报告
analysis-v2 attribution record --file <judgments.json>   # 批量导入人工判断
analysis-v2 viz chart                                # 生成图表
```

**顺序是 `ledger-backfill` → `verify` → `report`**：没回填前向收益，验证是空的。
`verify` / `report` 默认读缓存，数据更新过要加 `--refresh`。

报告的完整组合见 [`report.md`](report.md)——**没有统一报告入口**，按场景拼。

### W 周块

```bash
analysis-v2 data sync bulk --background --timeout 7200   # 财务、宏观（周频足够）
analysis-v2 data audit weekly                        # 周度 gap report：聚合 7 天 manifest + audit_log
analysis-v2 data meta method-audit                   # 适配器方法质量：real / notimpl / 静默空壳
analysis-v2 data field audit                         # schema ↔ alias 覆盖率体检
analysis-v2 data field cross-check                   # 反查未被保护的字段
analysis-v2 data field docs-check                    # .md 映射文档漂移检测
analysis-v2 eval weekly --latest 5                   # 跨多日截面因子维度深度分析
analysis-v2 market dims                              # 多预设维度收益 + 显著性检验
analysis-v2 market assess                            # 维度显著性 + 框架验证 + 因子审计 + 盲点
analysis-v2 attribution ledger-report                # 信号账本归因周报（按 signal_name 聚合）
analysis-v2 strategy decay-check --name <策略名>     # 滚动 OOS 对比证书基线
```

**`strategy decay-check` 是下线开关**：跌破证书基线的策略要停，不是调参救。
`data field *` 三条是一组，任何一条报漂移都说明 schema 与文档/别名不同步。

### M 月块

```bash
analysis-v2 data refresh-symbols                     # 刷新全市场股票列表（all_symbols.txt）
analysis-v2 schema dictionary                        # 从 schema 生成数据字典 Markdown
```

新股上市、退市在 `refresh-symbols` 之后才会进池——月初跑一次。

## 组装原则（agent 按这些判断，不要机械跑完五步）

### 1. B2 是闸门

**数据体检没过就不要往下算因子。** 这是 2026-07-25 事故的教训——
坏数据算出来的因子会污染因子层，而因子层重建成本远高于重拉数据。

体检不过的判断依据：
- `data freshness` 显示关键表（`stock_daily` / `stock_valuation`）没更新到目标日
- `data qa inventory` 报告异常
- 当日质量门告警：`tail -20 data_cache/temp/audit/quality_gate/$(date +%F).jsonl`

不过 → **停下，先修数据**，走 [`data_sync.md`](data_sync.md) 的失败处理。
不要"先算着看看"。

### 2. 失败不要整批重跑

B1 单表失败 → 用 `--tables <表名>` 单独补那张表，不要整批重来（烧 API 配额）。
B3 部分因子失败 → 看 `_partial_*` 隔离文件与 `BatchResult.warnings`，
只重算失败的因子/日期。

### 3. 串行，不要并行

见 [`_common.md`](_common.md) §一。B1 和 B3 都不能与自己或对方并行。
起跑前确认：

```bash
ps aux | grep -E "analysis-v2 (data|factor|eval)" | grep -v grep
```

### 4. 长任务后台跑，但要能查

B1/B3 加 `--background --timeout <秒>`，用 `analysis-v2 pipeline status --run-id <id>`
查进度（见 `_common.md` §三）。**后台任务提交后不要立刻假设它成功了**。

### 5. 增量优先

日常例行只需要增量：B1 默认走增量（已存在分区不重写）；
B3 用 `--start-date`/`--end-date` 限定到新增的几天，不要全量重算。
只有在数据被修正过、或发现历史数据有问题时才回算历史。

## 一个典型的顺利日（供参考，不是模板）

```bash
# B0. 先看状态，决定今天要做什么
analysis-v2 data freshness
analysis-v2 pipeline list

# B1. 取数（后台，因为可能几小时）
analysis-v2 data sync --dry-run
analysis-v2 data sync daily --background --timeout 7200

# B2. 等完成后体检 —— 这是闸门
analysis-v2 data freshness
analysis-v2 data qa inventory
tail -20 data_cache/temp/audit/quality_gate/$(date +%F).jsonl

# B3. 体检通过才算因子（只算新增日期）
analysis-v2 factor factor-batch --start-date <上次结束日> --end-date <今天>
analysis-v2 dim build

# B4. 盘后信号与观察单
analysis-v2 signal scan --symbol <代码>
analysis-v2 news afterhours-scan

# B5. 调仓日才跑
analysis-v2 strategy run --name <策略名>

# B6. 归因 —— 顺序不能反
analysis-v2 attribution ledger-backfill
analysis-v2 attribution verify
analysis-v2 attribution report
```

**这不是脚本，不要照抄执行。** 每一步都要看上一步的实际输出再决定下一步。
B5 只在调仓日跑，B4 的 `timing live` 是盘中长驻进程、不属于这条串行链。

## 常见的"不顺利日"分支

| 情况 | 怎么办 |
|---|---|
| B1 被限流卡死（进程在但无新分区产出） | 杀掉，看 manifest 确认进度，用 `--tables` 补未完成的表。见 `data_sync.md` |
| B1 完成但某几天缺数据 | 节假日属正常，跳过；否则用 `--start`/`--end` 单独补 |
| B2 发现某表行数骤降 | **停**。这是数据源部分响应，走 `data_sync.md` 的失败处理，不要往下算 |
| B3 报 `_partial_` 隔离文件 | 说明合并失败，真实文件未被破坏。看 warnings 定位原因，修完只重算受影响的因子 |
| B4 today 没有任何信号 | **不是故障**，就是今天没有。不要放宽阈值凑出信号 |
| B5 拥挤度高 | 先看 `score crowding`（[`state_check.md`](state_check.md) S1.4）。拥挤时加仓是给别人抬轿 |
| B6 `verify` 结果是空的 | 忘了先 `attribution ledger-backfill`，或行情缺失被跳过 |
| 周块 `strategy decay-check` 跌破基线 | **停掉该策略**，不是调参救。走 [`research_loop.md`](research_loop.md) 重新定证 |
| 因子 IC 不显著 | **这不是错误**，也不属于例行。先 `factor diagnose` 分流数据问题 vs 因子本身弱，见 [`research_loop.md`](research_loop.md) G3 |
| 任何步骤报错 | 先读 [`error_recovery.md`](error_recovery.md)，不要凭直觉重试 |

## 调度载体

仓库**不提供**调度器。用 cron / launchd / GitHub Actions 定时唤起 agent 并让它读本文件即可。
每个块本身是幂等的（B1 增量跳过、B3 有 `--force` 才重算），中断后重跑安全。

## 参考

- 开工前的状态判断：[`state_check.md`](state_check.md)
- 造新因子/新策略（不属于例行）：[`research_loop.md`](research_loop.md)
- 各块的详细手册：[`data_sync.md`](data_sync.md)、[`factor_eval.md`](factor_eval.md)、[`report.md`](report.md)
- 本手册用到的命令与全量命令的对账：[`docs/reference/cli_command_map.md`](../reference/cli_command_map.md)
- 错误处理：[`error_recovery.md`](error_recovery.md)
- 为什么没有 `daily` 命令：`docs/research/code_config_doc_boundary_20260728.md` §3.4
- 数据事故复盘（B2 为什么是闸门）：`docs/design/data_bulk_corruption_postmortem_20260725.md`
