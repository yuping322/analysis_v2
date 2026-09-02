# Task: 研究与生成（Research Loop）

> **状态**: 活跃 | **类别**: 任务手册 | **更新**: 2026-07-30
>
> 公共约定（输出路径 / 后台任务 / 退出码 / **并发红线**）见 [`_common.md`](_common.md)。
> 本手册用到的命令在 [`docs/reference/cli_command_map.md`](../reference/cli_command_map.md)
> 的 S3.G1–S3.G7 与 S3.R 节登记。

## 这本手册是什么

造新东西：**新因子、新策略、新数据字段**。与例行的区别是——例行推进已知的东西，
研究产生未知的东西，因此每一步都可能"没结果"，而**没结果是正常结局**。

核心纪律一条：

> **筛选可以随便跑，定证只能跑一次。**
> 粗筛（`eval evaluation scan`）不写账本、无证据效力，想跑几遍跑几遍。
> 一旦 `eval evaluation submit` 写进账本，这个因子的样本就被消耗了——
> 再回头换参数重筛就是在挖自己的坟（多重检验）。

## 触发条件

- "找个新因子" / "试试这个表达式" / "这个想法有没有 alpha"
- "把 qsearch 产出的因子导进来"
- "做一个新策略" / "把这个因子做成策略"
- "我要用一个现在没有的数据字段"

## 七步闭环

```
G1 摸家底与取数 ──► G2 生成候选 ──► G3 筛选 ──► G4 定证
                                                      │
                            G7 上线对账 ◄── G6 策略化 ◄┴─ G5 回流入库
                                    │
                                    └──► 进入 daily_routine.md B5/B6
```

**不要跳步**。尤其不要从 G2 直接跳到 G6——没过 G3/G4 的因子拿去做策略，回测数字
好看只说明过拟合得好。

---

### G1 摸家底与取数

**先查现成的，再造新的。** 这一步的产出是"我手上有什么、缺什么"。

```bash
analysis-v2 cheatsheet                       # agent 快速参考：现成设施清单
analysis-v2 api                              # 统一 API 层函数清单（analysis_v2.api.do 的 task 列表）
analysis-v2 data manifest                    # 已有因子及其覆盖区间
```

家底不够，要新数据：

```bash
analysis-v2 data fetch --source tushare --method stock_daily   # 单次取数
analysis-v2 data event --table fund_portfolio                  # 事件驱动数据，按需实时拉
analysis-v2 data field plan --field <新字段>                    # 加字段前的 dry-run，绝不写盘
```

**`data event` 不进 daily sync**，是按需实时拉的；不要把它加进例行 B1。

**`data field plan` 永远先跑**：新字段进 schema 会影响下游所有读路径，dry-run 给出
影响清单。看完再决定改不改。

> 顺序铁律：**现成 CLI → `analysis_v2.api` → 才考虑写脚本**。
> 写脚本前用 `analysis-v2 doctor <path>` 扫一遍反模式。

### G2 生成候选

四条产生候选的路子，按成本从低到高：

```bash
# 1. 手写表达式（最快，适合验证一个具体想法）
analysis-v2 factor expr compute --expr "rank(close/ma(close,20))"
analysis-v2 factor expr functions                     # 可用算子清单

# 2. 已有因子的组合 / 融合
analysis-v2 factor composite --pool HS300             # 聚类去重 + 枚举寻优
analysis-v2 fusion combine --factors a,b,c            # 融合为单一 alpha 信号
analysis-v2 fusion compare --factors a,b,c            # 对比两种融合方法

# 3. 成组发现（6 阶段管道：类别发现→组内去重→组内合成→跨类去重→IC→回测）
analysis-v2 eval discover-groups

# 4. ML 学出来的组合
analysis-v2 mine ml --train-end 2025-12-31 --test-end 2026-06-30
analysis-v2 factor cluster                            # 因子值聚类出隐含概念板块
```

**GA 挖掘已退役**（ADR-0006）。用户说"挖因子"时，仓库内可用的近似能力是
`eval discover-groups`；真正的因子发现在独立的 **qsearch** 项目，产物通过
因子文件契约回流（见 G5）。

**ML 产出的是分数不是仓位**：`mine ml` 的产物是 ScorePanel，落 `data_cache/ml_data/`，
不会自动进主链。要用走 `ml build-weights`（场景 2 B5），且收益/成本/指标必须委托
`backtesting.execute_weights`（ADR-0005）。

### G3 筛选

**先粗后细，粗筛不留痕。**

```bash
# 粗筛 —— 不写账本、结果不具证据效力，随便跑
analysis-v2 eval evaluation scan

# 细筛 —— 单因子全面评估
analysis-v2 eval run --factor <名> --start <起> --end <止>
analysis-v2 eval evaluation comprehensive              # IC / 分组收益 / IC 衰减
analysis-v2 eval eval-by-index --index HS300           # 按指数分组，看是不是只在某个池里有效
analysis-v2 eval conditional-ic                        # 行业内条件 IC + FDR 多重检验校正

# 一条龙：IC 初筛→逐年稳定→WFO→单因子回测→冗余度→组合对比，输出一页报告
analysis-v2 research pipeline --factor <名>

# 批量候选
analysis-v2 eval evaluation evaluate-batch

# 去冗余 —— 新因子与已有因子高相关就没有增量价值
analysis-v2 eval dedup --factors <a,b,c>

# 出图给人看
analysis-v2 eval full-report --factor <名>             # 评估 + 回测 + Plotly 仪表盘
analysis-v2 eval html-report --factor <名>
analysis-v2 eval tear-sheet --factor <名>
```

**筛选的判据不是"IC 高"，是这四条同时成立**：

1. IC 显著（`eval run`），且**经 FDR 校正后仍显著**（`eval conditional-ic`）——
   筛了 500 个因子挑出最好的那个，未校正的 p 值毫无意义
2. 逐年稳定，不是靠某一年的极端行情撑起来的（`research pipeline`）
3. 不是只在一个池里有效（`eval eval-by-index` 跨 HS300/ZZ500/ZZ1000）
4. 与已有因子不冗余（`eval dedup`）

**四条里挂了任何一条就停在这里，不要进 G4。** 结果不显著是事实不是故障——
不要反复换股票池、换 horizon 硬挤显著性（`_common.md` §四第 4 条）。

### G4 定证

**这一步写账本、出证书，是不可逆的。** 进这一步前确认 G3 四条判据都过了。

```bash
analysis-v2 eval evaluation submit                     # 正式提交：写账本 + 出证书
analysis-v2 eval evaluation baseline                   # 跑 BASELINE-1 端到端评估作参照
analysis-v2 eval evaluation ledger                     # 回看账本
```

没有 baseline 对照的证书没有意义——`baseline` 给出"什么都不做"的参照水平。

### G5 回流入库

外部产出（qsearch 等）和自产的表达式因子，都要经这一步才算进库。

```bash
# 外部因子回流
analysis-v2 mine sync                                  # champion JSON → FactorRegistry
analysis-v2 factor external import --file <path.json>  # 从 JSON 导入
analysis-v2 factor external unregister --name <名>     # 注销

# 门禁 + 固化
analysis-v2 factor ingest --name <名>                  # OOS/DSR/PBO/中性IC 门禁，签 Schema v2 证书
analysis-v2 factor graduate --name <名>                # 表达式因子固化为 FactorBase 子类
```

**`factor ingest` 是外部因子的唯一入口**，四道门禁（OOS / DSR / PBO / 中性化后 IC）
一道不过就不入库。外部因子用 `ext_` 前缀命名空间，避免与自产因子撞名——
schema 见 [`docs/reference/factor_file_contract.md`](../reference/factor_file_contract.md)。

**`factor graduate` 是性能优化不是晋升**：把表达式因子编译成 Python 类，语义不变、
算得更快。已经在生产用的表达式因子才值得 graduate。

### G6 策略化与回测

因子过了 G4 才谈得上做策略。

```bash
analysis-v2 strategy add --name <名>                   # 生成策略模板并注册
analysis-v2 backtest run --strategy <名> --start <起> --end <止>
analysis-v2 strategy eval --alpha <名> --start <起> --end <止> \
    --params 'selection.top_k=10,20,30'                # 一组参数 → 一行结果；扫描即多行
analysis-v2 backtest analyze                           # 组合分析
analysis-v2 backtest risk                              # 凯利公式仓位
analysis-v2 backtest report                            # Markdown 报告
analysis-v2 strategy compare --strategies <a,b>        # 多策略多周期对比
analysis-v2 trace --run-id <id> --date <调仓日>        # 追踪某个调仓日到底为什么选中这些股
```

专用回测入口（同一执行核心的不同建仓层）：

```bash
analysis-v2 theme backtest                             # 主题参数网格搜索
analysis-v2 etf backtest                               # ETF 轮动（Beta+Alpha 全量）
analysis-v2 beta etf-alpha                             # ETF+Alpha 两层策略
analysis-v2 dt backtest                                # 龙虎榜截面因子 long/short
```

**所有回测走同一个执行核心**（`backtesting/strategy_runner.py::execute_weights`，
ADR-0005）。上面这些是建仓层的差异，不是第二套收益计算——如果你发现某处在重新
实现收益/成本/turnover，那是 bug。

**`trace` 是回测出怪数字时的第一工具**：直接看某个调仓日的选股决策，比读代码快。

### G7 上线与对账

```bash
analysis-v2 strategy certify --name <名>               # 单策略 OOS 部署证书
analysis-v2 strategy parity --name <名>                # execute_weights vs qsearch 自报数字对账
```

**`strategy parity` 是跨项目信任的基础**（ADR-0012）：qsearch 自己算的数字和主链
`execute_weights` 算出来的必须一致，不一致说明两边对成本或调仓假设的理解有分歧，
**以主链为准**。

拿到证书后策略进入例行：调仓与建仓走 [`daily_routine.md`](daily_routine.md) B5，
衰减监控走 B-周块的 `strategy decay-check`。

---

## S3.R 一次性验证（冻结，不进例行）

这些命令是**已完成研究的复现入口**，不是日常流程的一部分。结论已经沉淀进设计文档，
只在质疑结论或数据基础变化时重跑。

```bash
analysis-v2 timing calibrate                  # 信号校准流水线 collect → calibrate → golden
analysis-v2 timing golden                     # 校准结果 → 引擎配置 golden_config.json
analysis-v2 timing replay                     # 回放验证
analysis-v2 market state run                  # 市场状态完整验证
analysis-v2 market sentiment verify           # 情绪周期核心结论验证
analysis-v2 market sentiment s1               # S1 溢价率动量传导
analysis-v2 market sentiment s2               # S2 封板质量因子
analysis-v2 market sentiment cross-section    # regime-conditioned 截面 IC
analysis-v2 market sentiment real-data        # 阈值校准 + IC + 结论
analysis-v2 market sentiment tushare          # Tushare 口径的同一套验证
analysis-v2 theme verify                      # 主题验证管线（5 阶段）
analysis-v2 dt alpha                          # 龙虎榜 IC + regime 分层
```

**`timing calibrate` → `timing golden` 是有序的**：先校准出 `pipeline_result.json`，
再生成引擎配置。单独跑 `golden` 会用到上一次的校准结果。

## 失败处理

| 现象 | 含义 | 处理 |
|---|---|---|
| G3 全部候选 IC 不显著 | **正常结局** | 如实上报"这批没有 alpha"，回 G2 换思路，不要调参硬挤 |
| G3 通过但 G4 baseline 没拉开差距 | 因子的增量价值被基线覆盖 | 停，不要 submit |
| `factor ingest` 门禁不过 | 四道门禁之一失败 | 看是哪一道：PBO 高 = 过拟合，OOS 差 = 不稳定。**不要放宽阈值** |
| `strategy parity` 对不上 | 两边假设不一致 | 以主链为准，查 qsearch 侧的成本/调仓设定 |
| 回测数字好得离谱 | 大概率前视偏差 | 用 `trace` 看具体调仓日；见 `docs/plans/audit_lookahead_fullscan_20260723.md` |
| 任何步骤报错 | — | 先读 [`error_recovery.md`](error_recovery.md) |

## 下一步

| 走到哪 | 去哪 |
|---|---|
| 因子拿到证书 | G6 做策略，或直接进 [`daily_routine.md`](daily_routine.md) B3 的计算列表 |
| 策略拿到部署证书 | [`daily_routine.md`](daily_routine.md) B5 |
| 这批没结果 | 回 G1 重新看家底，或换数据源取新数据 |
| 想知道现在在册的有什么 | [`state_check.md`](state_check.md) S1.2 / S1.4 |
