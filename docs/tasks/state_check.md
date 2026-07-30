# Task: 看状态（State Check）

> **状态**: 活跃 | **类别**: 任务手册 | **更新**: 2026-07-30
>
> 公共约定（输出路径 / 后台任务 / 退出码 / **并发红线**）见 [`_common.md`](_common.md)。
> 本手册用到的命令在 [`docs/reference/cli_command_map.md`](../reference/cli_command_map.md)
> 的 S1.1–S1.5 节登记。

## 这本手册是什么

**只读**。回答"现在是什么情况"，不写任何数据、不触发任何计算。

这是三个场景里唯一可以随便跑、跑错也没有后果的一本——所以它同时是另外两本的
**前置**：例行开工前跑一遍（决定今天要做什么），研究开工前跑一遍（决定手里有什么），
出错排查时跑一遍（决定坏在哪一层）。

## 触发条件

- "现在什么情况" / "看一下状态" / "有什么因子" / "数据到哪天了"
- "昨天那个任务跑完了吗" / "上次评估结果在哪"
- 任何例行或研究任务的**第一步**
- 报错排查时的**第一步**（先看状态再看日志，见 [`error_recovery.md`](error_recovery.md)）

## 五个面

状态不是一个数，是五个互不重叠的面。**按需只看你关心的那一面**，不要五个全跑。

| 面 | 回答什么 | 何时看 |
|---|---|---|
| [S1.1 数据面](#s11-数据面) | 数据到哪天了、源还活着吗 | 例行开工前（必看） |
| [S1.2 因子面](#s12-因子面) | 有哪些因子、覆盖多少、健康吗 | 研究开工前、IC 异常时 |
| [S1.3 市场面](#s13-市场面) | 今天市场什么状态、有什么信号 | 每日决策前 |
| [S1.4 组合面](#s14-组合面) | 在册策略有哪些、拥挤吗、权重是什么 | 建仓前、调仓前 |
| [S1.5 运行面](#s15-运行面) | 上次跑到哪、账本里有什么 | 续跑前、找历史产物时 |

---

### S1.1 数据面

```bash
analysis-v2 data freshness                  # 各表更新到哪天 —— 最常用的一条
analysis-v2 data qa inventory               # 缓存清单：表目录 / 存储审计 / 异常检测
analysis-v2 data meta list-sources          # 有哪些适配器
analysis-v2 data meta list-providers        # 各适配器提供哪些方法
analysis-v2 data qa availability            # 各数据源当前是否可用（活性探测）
analysis-v2 data qa scan                    # 数据存储扫描（磁盘视角）
analysis-v2 data pool --name HS300          # 股票池成分
analysis-v2 data field list                 # 注册字段清单（schema view）
analysis-v2 schema report                   # schema 质量分析报告
```

**预期输出**：`data freshness` 给出每表的最新分区日期。关键表是 `stock_daily` 与
`stock_valuation`——这两张表落后于目标日，下游一切都不用看了。

**怎么判读**：

| 现象 | 含义 | 下一步 |
|---|---|---|
| 关键表落后目标日 | 数据没同步 | 走 [`daily_routine.md`](daily_routine.md) B1 |
| 某表行数骤降 | 数据源部分响应 | **停**，走 [`data_sync.md`](data_sync.md) 失败处理 |
| `list-sources` 有源但 `qa availability` 不可用 | token 过期或限流 | 见 [`error_recovery.md`](error_recovery.md) |
| 非交易日没更新 | 正常 | 跳过 |

> `data qa availability` 会真的打数据源，**别在同步进行中跑**（浪费配额）。

### S1.2 因子面

```bash
analysis-v2 data manifest                   # 因子清单：名字 / 覆盖区间 / 更新日期（schema-only，不加载数据）
analysis-v2 factor list --cache             # 缓存里实际有哪些因子
analysis-v2 factor list --audit             # 注册表审计：注册了但没实现 / 实现了没注册
analysis-v2 factor info --name pb_ratio     # 单因子详情
analysis-v2 factor series --factor pb_ratio # 单因子时序
analysis-v2 factor diagnose --factor pb_ratio  # NaN 率 / 取值分布 / 计算耗时 / 依赖链
analysis-v2 factor audit                    # 因子审计报告
analysis-v2 factor external list            # 外部回流因子（qsearch 等）
analysis-v2 factor api                      # FactorAPI 实时查询
analysis-v2 dim list                        # 13 个维度
analysis-v2 dim scores --dim value          # 某维度 z-score 时序
```

**先 `data manifest` 再 `factor list --cache`**：前者只扫 schema 不加载数据（秒级），
后者要读盘。想知道"某因子有没有、覆盖到哪天"用前者就够。

**`factor diagnose` 是分流器**：IC 不显著时先跑它，区分"数据问题"（NaN 率高、覆盖低）
和"因子本身弱"（数据健康但预测力低）。后者**不是错误**，见 `_common.md` §四第 4 条。

### S1.3 市场面

```bash
analysis-v2 market state report              # 当前市场状态（regime）报告
analysis-v2 assess-run --preset 4d           # 四维度收益 + 因子可用性（规范入口）
analysis-v2 signal list                      # 所有已注册信号
analysis-v2 signal detect --symbol 000001.SZ --signal golden_cross
analysis-v2 news concept-heat                # 概念热度排名
analysis-v2 news sector-rank                 # 板块新闻排名
analysis-v2 theme list                       # 已注册主题
analysis-v2 theme info --theme <名>          # 主题详情：篮子 / 重叠 / 数据可用性
```

> `assess-run` 是规范入口，`market assess-run` 是它的别名，效果相同——新代码用前者。
> `signal *` 同理，`timing signal *` 是别名。

**`assess-run --preset` 有 4d/8d/15d 三档**：日常看 4d 就够，8d/15d 是研究口径。

### S1.4 组合面

```bash
analysis-v2 strategy list                    # 在册策略（ALL_STRATEGIES）
analysis-v2 score portfolio                  # 四维度组合评估
analysis-v2 score crowding                   # 策略拥挤度 —— 加仓前必看
analysis-v2 score etf                        # ETF 综合评价
analysis-v2 score fund                       # 主动基金综合评价
analysis-v2 etf score                        # ETF 轮动得分
analysis-v2 beta list                        # 可用 Beta 配置
analysis-v2 ml list-scores                   # 已落盘的 ScorePanel
analysis-v2 ml list-weights                  # 已落盘的 Weights
```

**`ml list-scores` / `ml list-weights` 看到的东西不会自己进主链**。ml 是旁挂的分数工厂
（ADR-0009），产物落 `data_cache/ml_data/`，要用必须**人工搬运**进
`backtesting.execute_weights`——不存在自动连接两者的代码路径。这是设计，不是缺陷。

**`score crowding` 是加仓闸门**：拥挤度高说明同一 alpha 上人多，此时加仓是在给别人抬轿。

### S1.5 运行面

```bash
analysis-v2 pipeline list                    # 所有历史后台任务
analysis-v2 pipeline status --run-id <id>    # 某任务状态
analysis-v2 pipeline logs --run-id <id>      # 某任务日志
analysis-v2 pipeline wait --run-id <id>      # 阻塞等待完成
analysis-v2 pipeline cancel --run-id <id>    # 取消运行中的任务
analysis-v2 eval evaluation list             # 评估批次状态
analysis-v2 eval evaluation ledger           # 评估账本（哪些因子已定证）
```

查不到时的文件兜底见 `_common.md` §三。

**`eval evaluation ledger` 是唯一有证据效力的记录**。`eval evaluation scan` 那种粗筛
结果不进账本，别拿它当结论。

---

## 失败处理

状态命令是只读的，失败基本只有三种原因：

| 现象 | 原因 | 处理 |
|---|---|---|
| 命令本身报错 / traceback | 代码或环境问题 | 读 [`error_recovery.md`](error_recovery.md)，**不要重试超过 2 次** |
| 返回空列表 / 空表 | 真的没有数据，不是故障 | 如实告诉用户"目前没有"，不要换参数硬凑出东西 |
| 卡住不返回 | 撞上正在写盘的长任务 | 先 `pipeline list` 看有没有任务在跑，等它结束 |

**不要为了"让状态好看"去跑写操作。** 看状态发现缺东西，是去场景 2 或场景 3 补，
不是在这本手册里就地修。

## 下一步

| 状态显示 | 去哪 |
|---|---|
| 数据落后 | [`daily_routine.md`](daily_routine.md) B1 |
| 数据到位但因子没算 | [`daily_routine.md`](daily_routine.md) B3 |
| 因子够用，想找新 alpha | [`research_loop.md`](research_loop.md) G1 |
| 策略在册但没跑今天 | [`daily_routine.md`](daily_routine.md) B5 |
| 有任务卡着 | `pipeline logs` 定位，再读 [`error_recovery.md`](error_recovery.md) |
