# CLI 命令覆盖表（按用法编排）

> **状态**: 活跃 | **类别**: 参考文档 | **创建**: 2026-07-30

本文档是**全量 CLI 命令 → 使用场景**的映射账。目的只有一个：让每一条注册进
argparse 的命令都有归属——要么落在某个场景的某一步里，要么被明确标注为别名或
开发自检工具。**没有"孤儿命令"**。

命令树共 **228** 条叶子命令 / 31 个域，其中 40 条是别名（同一能力的第二个入口）、
3 条是开发自检工具，**185 条是三个场景里的真实能力**。

## 三个场景

| 场景 | 我在干什么 | 手册 | 命令数 |
|---|---|---|---|
| **场景 1 · 看状态** | 只读。回答"现在是什么情况"，不产生新数据 | [`docs/tasks/state_check.md`](../tasks/state_check.md) | 56 |
| **场景 2 · 例行** | 按日/周/月推进数据与产出，有闸门、可续跑 | [`docs/tasks/daily_routine.md`](../tasks/daily_routine.md) | 49 |
| **场景 3 · 研究与生成** | 造因子/造策略/取新数据，走"筛选→定证→回流→上线" | [`docs/tasks/research_loop.md`](../tasks/research_loop.md) | 80 |

三个场景不是并列的三条路，而是**互相喂**的：

```
场景 1（看状态）
   │  开工前读它，收工后也读它
   ▼
场景 2（例行）──── 产出因子面板 / 观察单 / 归因账本 ────┐
   ▲                                                    │
   │  证书通过的因子和策略进入例行                       ▼
   └──────────────── 场景 3（研究与生成）◄──── 状态告诉你缺什么
```

## 怎么读这张表

- **步骤号**（`S1.1`/`S2.B3`/`S3.G4`）指向手册里的同名小节，手册里写"为什么这一步、
  失败怎么办"，本表只写"有哪些命令"。
- **别名**列出的命令没有独立能力，是历史上域划分变化留下的第二入口。手册里一律
  只用规范入口；别名保留是为了不破坏已有脚本，新代码不要再用。
- 参数不在本表范围内，`--help` 是唯一真相源。

## 防漂移

`tests/test_cli_command_coverage.py` 断言 argparse 树里的每一条叶子命令都在本表登记，
且本表不引用已不存在的命令。**新增/删除 CLI 命令 = 同一个提交里改本表**，否则测试红灯。

这和 `tests/test_docs_task_commands.py`（校验手册里的命令真实存在）是两个方向的守护：
一个防"文档引用了死命令"，一个防"新命令没人知道该在什么时候用"。

---

## 覆盖明细

### S1.1 — 场景1 · 数据面（11 条）

| 命令 | 作用 | 备注 |
|---|---|---|
| `analysis-v2 data doctor` | 数据层健康总览：聚合 audit + field audit + freshness，单输出单退出码 |  |
| `analysis-v2 data field list` | 列出注册字段（schema view） |  |
| `analysis-v2 data freshness` | 检查所有数据表的新鲜度 | 同时是 S2.2 闸门判据 |
| `analysis-v2 data meta describe` | 一处看完一张表：schema/主键/分区 + 读实现在哪 + 各源下载实现在哪 + 同步计划 |  |
| `analysis-v2 data meta list-providers` | 列出各数据适配器提供的方法 |  |
| `analysis-v2 data meta list-sources` | 列出所有可用数据适配器 |  |
| `analysis-v2 data pool` | 查看股票池：按名称列出成分股代码 |  |
| `analysis-v2 data qa availability` | 检查所有数据源可用性（is_available） |  |
| `analysis-v2 data qa inventory` | 缓存清单与健康检查：表目录/存储审计/异常检测 | 同时是 S2.2 闸门判据 |
| `analysis-v2 data qa scan` | 数据存储扫描 |  |
| `analysis-v2 schema report` | 动态生成 schema 质量分析报告 |  |

### S1.2 — 场景1 · 因子面（19 条）

| 命令 | 作用 | 备注 |
|---|---|---|
| `analysis-v2 data manifest` | 生成因子清单（schema-only 扫描：因子名/覆盖区间/更新日期，不加载数据） | schema-only 扫描，不加载数据 |
| `analysis-v2 dim list` | 列出 13 个维度 |  |
| `analysis-v2 dim scores` | 导出某维度的 z-score 时序 |  |
| `analysis-v2 eval diagnose` | 三层链路健康度定位 (data / factor / strategy) | 比 factor diagnose 高一层，定位 data/factor/strategy 哪层出问题 |
| `analysis-v2 factor api` | FactorAPI实时查询 |  |
| `analysis-v2 factor audit` | 因子审计报告 |  |
| `analysis-v2 factor availability` | 因子可用性扫描 |  |
| `analysis-v2 factor diagnose` | Diagnose single factor: NaN ratio, value distribution, compute time, dependency chain, schema location | 同时是 S2.4 的 IC 不显著分流工具 |
| `analysis-v2 factor external list` | 列出已注册的外部因子 |  |
| `analysis-v2 factor get` | 获取单个因子面板 |  |
| `analysis-v2 factor get-many` | 获取多个因子面板 |  |
| `analysis-v2 factor info` | 查看因子详细信息 |  |
| `analysis-v2 factor list` | 列出因子（--cache 查看缓存, --audit 审计注册） |  |
| `analysis-v2 factor list-cached` | 列出有缓存数据的因子（区别于 list 列注册因子） |  |
| `analysis-v2 factor monitor` | 检查缓存因子数据完整性 |  |
| `analysis-v2 factor panels` | 加载 OHLCV 行情面板 |  |
| `analysis-v2 factor rank` | 因子 IC/IR 排行榜 |  |
| `analysis-v2 factor series` | 单因子时序 |  |
| `analysis-v2 factor with-returns` | 获取因子面板 + 对齐的日收益率 |  |

### S1.3 — 场景1 · 市场面（8 条）

| 命令 | 作用 | 备注 |
|---|---|---|
| `analysis-v2 assess-run` | 市场评估（4d/8d/15d 预设）：四个维度收益 + 可用性检查 | 规范入口 |
| `analysis-v2 market state report` | 输出当前市场状态报告 |  |
| `analysis-v2 news concept-heat` | 查看概念热度排名 |  |
| `analysis-v2 news sector-rank` | 查看板块新闻排名 |  |
| `analysis-v2 signal detect` | 检测单个信号 |  |
| `analysis-v2 signal list` | 列出所有信号 |  |
| `analysis-v2 theme info` | 主题详情：篮子股票、跨主题重叠、数据可用性、模糊匹配 |  |
| `analysis-v2 theme list` | 列出所有已注册主题（带分类统计、尺寸分布、跨主题覆盖） |  |

### S1.4 — 场景1 · 组合面（11 条）

| 命令 | 作用 | 备注 |
|---|---|---|
| `analysis-v2 beta list` | 列出可用 Beta 配置 |  |
| `analysis-v2 etf score` | 查看 ETF 轮动得分 |  |
| `analysis-v2 ml inspect` | 查看模型 manifest |  |
| `analysis-v2 ml list` | 列出模型版本 |  |
| `analysis-v2 ml list-scores` | 列出已保存的 ScorePanel |  |
| `analysis-v2 ml list-weights` | 列出已保存的 Weights |  |
| `analysis-v2 score crowding` | 策略拥挤度分析 |  |
| `analysis-v2 score etf` | ETF 综合评价 |  |
| `analysis-v2 score fund` | 主动基金综合评价 |  |
| `analysis-v2 score portfolio` | 四维度组合评估 |  |
| `analysis-v2 strategy list` | 列出所有可用策略 |  |

### S1.5 — 场景1 · 运行面（7 条）

| 命令 | 作用 | 备注 |
|---|---|---|
| `analysis-v2 eval evaluation ledger` | 查看评估账本 |  |
| `analysis-v2 eval evaluation list` | 查看评估目录中所有批次状态 |  |
| `analysis-v2 pipeline cancel` | 取消运行中的任务 |  |
| `analysis-v2 pipeline list` | 列出所有历史任务 |  |
| `analysis-v2 pipeline logs` | 查看任务日志 |  |
| `analysis-v2 pipeline status` | 查看任务状态 |  |
| `analysis-v2 pipeline wait` | 等待任务完成 |  |

### S2.1 — 场景2 · B1 取数（3 条）

| 命令 | 作用 | 备注 |
|---|---|---|
| `analysis-v2 data sync` | 同步数据：daily/bulk/event/funds/news/static/concepts/all | 不加 `--force` 默认就是增量，只补缺失日期 |
| `analysis-v2 market sentiment collect` | 采集涨停池数据：从 akshare 获取今日实际涨停/跌停池，缓存至本地 | 涨停池当日采集 |
| `analysis-v2 news collect-raw` | 采集快讯/政策新闻原始流(akshare+tushare)落盘 news_raw |  |

### S2.2 — 场景2 · B2 体检闸门（7 条）

| 命令 | 作用 | 备注 |
|---|---|---|
| `analysis-v2 data backfill` | 回填因子 parquet 的缺失列 | 闸门未过时的修复手段 |
| `analysis-v2 data fix` | 修复数据 schema 漂移：统一类型/补全缺失列/修复 large_string | 闸门未过时的修复手段 |
| `analysis-v2 data qa compare` | 数据源对比 |  |
| `analysis-v2 data qa coverage` | 字段覆盖率检查：对比各表关键字段覆盖率与阈值 |  |
| `analysis-v2 data qa quality` | 五维数据质量评分卡 |  |
| `analysis-v2 data qa spot` | 数据抽查 |  |
| `analysis-v2 data qa validate` | 数据校验：多源交叉验证 |  |

### S2.3 — 场景2 · B3 算因子（4 条）

| 命令 | 作用 | 备注 |
|---|---|---|
| `analysis-v2 dim build` | 全量构建 dim_scores 缓存 |  |
| `analysis-v2 factor factor-batch` | 因子离线批量计算（新引擎） | 主计算入口 |
| `analysis-v2 factor pool` | 因子池：向量化算90+因子+IC评估 | 90+ 因子向量化批算 |
| `analysis-v2 theme cache` | 重建 themes.parquet 缓存 + 失效所有主题缓存 | 重建 themes.parquet |

### S2.4 — 场景2 · B4 信号与观察单（8 条）

| 命令 | 作用 | 备注 |
|---|---|---|
| `analysis-v2 dt predict` | 预测 T+1 龙虎榜 net buy top-K |  |
| `analysis-v2 news afterhours-scan` | 盘后公告 LLM 打分 → 次日观察单 + 信号账本 | 盘后公告 → 次日观察单 |
| `analysis-v2 news discover-concepts` | LLM 从近期新闻发现热点概念 |  |
| `analysis-v2 signal entry-overlay` | 入场叠加分析（15 TA 因子 + 打分系统） |  |
| `analysis-v2 signal routine` | 按股票池批量运行已注册信号（一次性、无长期持久化） |  |
| `analysis-v2 signal scan` | 扫描标的上的所有信号 |  |
| `analysis-v2 timing live` | 持续扫描（实盘） | 盘中持续扫描 |
| `analysis-v2 timing scan` | 单次扫描 |  |

### S2.5 — 场景2 · B5 建仓（5 条）

| 命令 | 作用 | 备注 |
|---|---|---|
| `analysis-v2 backtest strategy-a` | Strategy A: 质量多因子组合 — 每日选股/回测 | 已上线策略的每日选股 |
| `analysis-v2 beta run` | 运行 Beta 轮动回测 |  |
| `analysis-v2 etf run` | 执行 ETF 轮动 + 个股选择 |  |
| `analysis-v2 ml build-weights` | ScorePanel → 门控建仓 → Weights（TopNEqualWeight） | ScorePanel → Weights，人工搬运进主链 |
| `analysis-v2 strategy run` | 运行单个策略 |  |

### S2.6 — 场景2 · B6 报告与归因（10 条）

| 命令 | 作用 | 备注 |
|---|---|---|
| `analysis-v2 attribution ledger-backfill` | 回填信号账本前向收益（无模拟数据，缺行情则跳过） |  |
| `analysis-v2 attribution record` | 从 JSON 文件批量导入判断 |  |
| `analysis-v2 attribution report` | 生成归因 Markdown 报告（优先读缓存，--refresh 强制重算） |  |
| `analysis-v2 attribution verify` | 计算事后验证结果（优先读缓存，--refresh 强制重算） |  |
| `analysis-v2 notify send` | 发送一条告警到指定通道 |  |
| `analysis-v2 notify test` | smoke test：log 通道发一条测试消息 |  |
| `analysis-v2 report compare` | 对比多次运行结果 |  |
| `analysis-v2 report market` | 生成综合市场健康报告 |  |
| `analysis-v2 report weekly` | 周度因子表现摘要 |  |
| `analysis-v2 viz chart` | 生成图表 |  |

### S2.W — 场景2 · 周块（10 条）

| 命令 | 作用 | 备注 |
|---|---|---|
| `analysis-v2 attribution ledger-report` | 信号账本归因周报（按 signal_name 聚合） |  |
| `analysis-v2 data audit weekly` | 生成周度 gap report：聚合最近 7 天 sync manifest + audit_log |  |
| `analysis-v2 data field audit` | schema ↔ alias dict 覆盖率体检：missing/dead/key_col 风险 |  |
| `analysis-v2 data field cross-check` | 反查 schema 字段被哪些别名 dict 引用，找未保护字段 |  |
| `analysis-v2 data field docs-check` | .md 映射文档中是否引用 schema/alias 之外的 token（漂移检测） |  |
| `analysis-v2 data meta method-audit` | 方法实现质量审计：real/notimpl/静默空壳 + 单源支撑 + md 契约漂移 |  |
| `analysis-v2 eval weekly` | 周度因子研究管道 |  |
| `analysis-v2 market assess` | 市场评估：维度显著性 + 框架验证 + 因子审计 + 盲点验证 |  |
| `analysis-v2 market dims` | 标准化市场评估：多预设维度收益 + 显著性检验 + 市场状态 |  |
| `analysis-v2 strategy decay-check` | 衰减下线检查：跑滚动 OOS 并对比证书基线 | 对比证书基线，衰减下线 |

### S2.M — 场景2 · 月块（2 条）

| 命令 | 作用 | 备注 |
|---|---|---|
| `analysis-v2 data refresh-symbols` | 从数据源刷新全市场股票列表（all_symbols.txt） |  |
| `analysis-v2 schema dictionary` | 从 schema 定义生成数据字典 (Markdown) |  |

### S3.1 — 场景3 · G1 摸家底与取数（5 条）

| 命令 | 作用 | 备注 |
|---|---|---|
| `analysis-v2 api` | Browse analysis_v2.api functions |  |
| `analysis-v2 cheatsheet` | Agent 快速参考：现成设施查询 | 开工前先查现成设施 |
| `analysis-v2 data event` | 按需实时拉取事件驱动数据（不依赖本地缓存，不写 daily sync） | 事件数据按需拉，不进 daily sync |
| `analysis-v2 data fetch` | 获取数据 |  |
| `analysis-v2 data field plan` | 预览（dry-run）：新字段加入 schema 的影响清单（绝不写盘） | 加字段前的 dry-run，绝不写盘 |

### S3.2 — 场景3 · G2 生成候选（10 条）

| 命令 | 作用 | 备注 |
|---|---|---|
| `analysis-v2 eval discover-groups` | 因子组发现6阶段管道: 类别发现→组内去重→组内合成→跨类去重→IC评估→回测 | 6 阶段因子组发现管道 |
| `analysis-v2 factor cluster` | 因子聚类选股：通过因子值将股票聚类为隐含概念板块 |  |
| `analysis-v2 factor composite` | 因子组合：聚类去重+枚举寻优 |  |
| `analysis-v2 factor expr` | 表达式引擎 (compile/compute/functions) |  |
| `analysis-v2 factor orthogonalize` | 因子正交化: PCA / Gram-Schmidt / Cholesky 白化 |  |
| `analysis-v2 fusion combine` | 融合多因子为单一 alpha 信号 |  |
| `analysis-v2 fusion compare` | 对比两种融合方法的结果 |  |
| `analysis-v2 ml predict` | 使用已注册模型生成预测因子 |  |
| `analysis-v2 ml train` | 按 JSON 配置训练并生成 OOF | 生成 ScorePanel 的训练入口，独立于 `mine ml` |
| `analysis-v2 mine ml` | ML因子组合训练 (LightGBM) |  |

### S3.3 — 场景3 · G3 筛选（27 条）

`eval ic`/`ir`/`decay`/... 是 `FactorEval` 单个方法的 CLI 直出（见
`cli_commands/eval_cmds.py::_register_eval_aliases` docstring），比 `eval run`
细粒度，用于筛选阶段单独看某一项指标。

| 命令 | 作用 | 备注 |
|---|---|---|
| `analysis-v2 eval adversarial` | 对抗检验 |  |
| `analysis-v2 eval capacity` | 容量分析 |  |
| `analysis-v2 eval conditional-ic` | 行业内条件 IC 扫描：在 Beta+Alpha 选中行业 ∩ HS300 PIT 截面上评估候选因子，FDR 多重检验校正，产出 W1.2 全库榜单 |  |
| `analysis-v2 eval decay` | IC 衰减 |  |
| `analysis-v2 eval dedup` | 因子去重 (IC相关性) |  |
| `analysis-v2 eval eval-by-index` | 按指数分组评估因子（支持 HS300, ZZ500, ZZ1000 等） |  |
| `analysis-v2 eval event-study report` | 事件研究 report | 占位：指向 `EventStudyAnalyzer` Python API |
| `analysis-v2 eval event-study run` | 事件研究 run | 占位：指向 `EventStudyAnalyzer` Python API |
| `analysis-v2 eval evaluation comprehensive` | 全面因子评估（IC/分组收益/IC衰减），替代 comprehensive_factor_eval_v1..v7 |  |
| `analysis-v2 eval evaluation evaluate-batch` | 批量评估候选因子并生成证书 |  |
| `analysis-v2 eval evaluation scan` | 快速粗筛（不写账本，结果不具证据效力） | 粗筛，不写账本、无证据效力 |
| `analysis-v2 eval full-report` | 单因子完整报告：评估 + 回测 + Plotly HTML 仪表盘 |  |
| `analysis-v2 eval group-returns` | 分组收益 |  |
| `analysis-v2 eval html-report` | 生成交互式 HTML 因子报告（Plotly），支持文件/缓存两种模式 |  |
| `analysis-v2 eval ic` | 截面 IC |  |
| `analysis-v2 eval ir` | 滚动 IR |  |
| `analysis-v2 eval long-short` | 多空收益 |  |
| `analysis-v2 eval neutralized-ic` | 中性化 IC |  |
| `analysis-v2 eval oos-certificate` | OOS 证书 |  |
| `analysis-v2 eval orthogonality` | 正交性检验 |  |
| `analysis-v2 eval quality` | 因子质量 |  |
| `analysis-v2 eval quick` | 快速 IC 摘要 |  |
| `analysis-v2 eval run` | 因子全面评估：校验 + IC + 多空收益 + 稳定性 + 商业对比 + 相关性 |  |
| `analysis-v2 eval significance` | 显著性检验 |  |
| `analysis-v2 eval tear-sheet` | 生成因子 Tear Sheet |  |
| `analysis-v2 eval temporal-score` | 时序评分 |  |
| `analysis-v2 research pipeline` | 因子流水线：IC初筛→逐年稳定→WFO→单因子回测→冗余度→组合对比，输出一页报告 | IC→稳定→WFO→回测→冗余，一页报告 |

### S3.4 — 场景3 · G4 定证（3 条）

| 命令 | 作用 | 备注 |
|---|---|---|
| `analysis-v2 eval evaluation baseline` | 运行 BASELINE-1 端到端评估 |  |
| `analysis-v2 eval evaluation submit` | 正式提交因子评估（写账本+出证书） | 写账本 + 出证书 |
| `analysis-v2 ml promote` | 将 candidate 指定为 champion |  |

### S3.5 — 场景3 · G5 回流入库（5 条）

| 命令 | 作用 | 备注 |
|---|---|---|
| `analysis-v2 factor external import` | 从 JSON 文件导入因子 |  |
| `analysis-v2 factor external unregister` | 注销外部因子 |  |
| `analysis-v2 factor graduate` | 冠军毕业：把 CompoundExpressionFactor 固化为 FactorBase 子类 | 表达式因子固化为 FactorBase 子类 |
| `analysis-v2 factor ingest` | 冠军因子回流：跑 OOS/DSR/PBO/中性IC 门禁，签 Schema v2 证书 | OOS/DSR/PBO 门禁 + Schema v2 证书 |
| `analysis-v2 mine sync` | 手动同步冠军因子 JSON → FactorRegistry | 外部 champion JSON → FactorRegistry |

### S3.6 — 场景3 · G6 策略化与回测（16 条）

| 命令 | 作用 | 备注 |
|---|---|---|
| `analysis-v2 backtest analyze` | 组合分析 |  |
| `analysis-v2 backtest evolution` | 组合结构演化 |  |
| `analysis-v2 backtest impact` | 市场冲击估计 |  |
| `analysis-v2 backtest optimize` | 组合优化 |  |
| `analysis-v2 backtest report` | 生成回测 Markdown 报告 |  |
| `analysis-v2 backtest risk` | 风控分析（仅剩凯利公式仓位计算） |  |
| `analysis-v2 backtest run` | 回测运行（单因子/批量/对比/步进/策略） |  |
| `analysis-v2 backtest sizing` | 仓位 sizing（Kelly） |  |
| `analysis-v2 backtest sparse` | 稀疏信号分析 |  |
| `analysis-v2 beta etf-alpha` | ETF+Alpha 两层策略回测 (ETF轮动→行业→选股+止损) |  |
| `analysis-v2 dt backtest` | DT 截面因子 long/short 回测 |  |
| `analysis-v2 etf backtest` | 跑 ETF 轮动策略回测（Beta+Alpha 全量） |  |
| `analysis-v2 strategy add` | 注册新策略 (生成模板) |  |
| `analysis-v2 strategy compare` | 多策略多周期对比 |  |
| `analysis-v2 theme backtest` | 参数回测：网格搜索验证最优参数组合 |  |
| `analysis-v2 trace` | 回测决策追踪：分析调仓日选股决策 | 调仓日选股决策追踪 |

### S3.7 — 场景3 · G7 上线与对账（2 条）

| 命令 | 作用 | 备注 |
|---|---|---|
| `analysis-v2 strategy certify` | 单策略生成 OOS 部署证书 | OOS 部署证书 |
| `analysis-v2 strategy parity` | qsearch parity 对照：execute_weights vs qsearch 自报数字 | execute_weights vs qsearch 自报数字 |

### S3.R — 场景3 · 一次性验证（冻结，不进例行）（12 条）

| 命令 | 作用 | 备注 |
|---|---|---|
| `analysis-v2 dt alpha` | DT 截面因子 IC + regime-aware 分层 |  |
| `analysis-v2 market sentiment cross-section` | 情绪周期截面验证实验：regime-conditioned 因子IC分析 |  |
| `analysis-v2 market sentiment real-data` | 情绪周期真实数据验证：阈值校准+IC分析+结论 |  |
| `analysis-v2 market sentiment s1` | S1溢价率动量传导验证：溢价率→涨停家数预测力 |  |
| `analysis-v2 market sentiment s2` | S2 封板质量因子验证：封板质量→次日溢价预测力 |  |
| `analysis-v2 market sentiment tushare` | 情绪周期 Tushare 真实数据验证：校准+传导链+截面IC+结论 |  |
| `analysis-v2 market sentiment verify` | 情绪周期核心结论验证：数据源、proxy vs 真实数据、IC分析 |  |
| `analysis-v2 market state run` | 运行完整市场状态验证 |  |
| `analysis-v2 theme verify` | 运行完整主题验证管线（5 个阶段：主题配置→行情概览→共振分析→事件研究→归因分析） |  |
| `analysis-v2 timing calibrate` | 信号校准流水线 (collect → calibrate → golden) |  |
| `analysis-v2 timing golden` | 从校准结果(pipeline_result.json)生成引擎配置(golden_config.json) | 校准结果 → 引擎配置 |
| `analysis-v2 timing replay` | 回放验证 |  |

### ALIAS — 别名（无独立能力）（40 条）

| 命令 | 作用 | 备注 |
|---|---|---|
| `analysis-v2 data qa spot-check` | 数据抽查 (同 spot，向后兼容) | → data qa spot |
| `analysis-v2 eval comprehensive` | 全面因子评估（IC/分组收益/IC衰减），替代 comprehensive_factor_eval_v1..v7 | → eval evaluation comprehensive |
| `analysis-v2 factor eval` | 因子全面评估：校验 + IC + 多空收益 + 稳定性 + 商业对比 + 相关性 | → eval run |
| `analysis-v2 factor eval-by-index` | 按指数分组评估因子（支持 HS300, ZZ500, ZZ1000 等） | → eval eval-by-index |
| `analysis-v2 factor full-report` | 单因子完整报告：评估 + 回测 + Plotly HTML 仪表盘 | → eval full-report |
| `analysis-v2 market assess-run` | 市场评估（4d/8d/15d 预设）：四个维度收益 + 可用性检查 | → assess-run |
| `analysis-v2 market news afterhours-scan` | 盘后公告 LLM 打分 → 次日观察单 + 信号账本 | → news afterhours-scan |
| `analysis-v2 market news collect-raw` | 采集快讯/政策新闻原始流(akshare+tushare)落盘 news_raw | → news collect-raw |
| `analysis-v2 market news concept-heat` | 查看概念热度排名 | → news concept-heat |
| `analysis-v2 market news discover-concepts` | LLM 从近期新闻发现热点概念 | → news discover-concepts |
| `analysis-v2 market news sector-rank` | 查看板块新闻排名 | → news sector-rank |
| `analysis-v2 market preset` | 标准化市场评估：多预设维度收益 + 显著性检验 + 市场状态 | → market dims |
| `analysis-v2 market score crowding` | 策略拥挤度分析 | → score crowding |
| `analysis-v2 market sentiment real` | 情绪周期真实数据验证：阈值校准+IC分析+结论 | → market sentiment real-data |
| `analysis-v2 market sentiment run` | 情绪周期核心结论验证：数据源、proxy vs 真实数据、IC分析 | → market sentiment verify |
| `analysis-v2 market sentiment sentiment-collect` | 采集涨停池数据：从 akshare 获取今日实际涨停/跌停池，缓存至本地 | → market sentiment collect |
| `analysis-v2 market sentiment sentiment-real` | 情绪周期真实数据验证：阈值校准+IC分析+结论 | → market sentiment real-data |
| `analysis-v2 market sentiment sentiment-run` | 情绪周期核心结论验证：数据源、proxy vs 真实数据、IC分析 | → market sentiment verify |
| `analysis-v2 market sentiment sentiment-s1` | S1溢价率动量传导验证：溢价率→涨停家数预测力 | → market sentiment s1 |
| `analysis-v2 market sentiment sentiment-s2` | S2 封板质量因子验证：封板质量→次日溢价预测力 | → market sentiment s2 |
| `analysis-v2 market sentiment sentiment-tushare` | 情绪周期 Tushare 真实数据验证：校准+传导链+截面IC+结论 | → market sentiment tushare |
| `analysis-v2 market sentiment sentiment-verify` | 情绪周期核心结论验证：数据源、proxy vs 真实数据、IC分析 | → market sentiment verify |
| `analysis-v2 market sentiment-collect` | 采集涨停池数据：从 akshare 获取今日实际涨停/跌停池，缓存至本地 | → market sentiment collect |
| `analysis-v2 market sentiment-real` | 情绪周期真实数据验证：阈值校准+IC分析+结论 | → market sentiment real-data |
| `analysis-v2 market sentiment-run` | 情绪周期核心结论验证：数据源、proxy vs 真实数据、IC分析 | → market sentiment verify |
| `analysis-v2 market sentiment-s1` | S1溢价率动量传导验证：溢价率→涨停家数预测力 | → market sentiment s1 |
| `analysis-v2 market sentiment-s2` | S2 封板质量因子验证：封板质量→次日溢价预测力 | → market sentiment s2 |
| `analysis-v2 market sentiment-tushare` | 情绪周期 Tushare 真实数据验证：校准+传导链+截面IC+结论 | → market sentiment tushare |
| `analysis-v2 market sentiment-verify` | 情绪周期核心结论验证：数据源、proxy vs 真实数据、IC分析 | → market sentiment verify |
| `analysis-v2 market score etf` | ETF 综合评价 | → score etf |
| `analysis-v2 market score fund` | 主动基金综合评价 | → score fund |
| `analysis-v2 market score portfolio` | 四维度组合评估 | → score portfolio |
| `analysis-v2 research dedup` | 因子去重 (IC相关性) | → eval dedup |
| `analysis-v2 research html-report` | 生成交互式 HTML 因子报告（Plotly），支持文件/缓存两种模式 | → eval html-report |
| `analysis-v2 research tear-sheet` | 生成因子 Tear Sheet | → eval tear-sheet |
| `analysis-v2 timing signal detect` | 检测单个信号 | → signal detect |
| `analysis-v2 timing signal entry-overlay` | 入场叠加分析（15 TA 因子 + 打分系统） | → signal entry-overlay |
| `analysis-v2 timing signal list` | 列出所有信号 | → signal list |
| `analysis-v2 timing signal routine` | 按股票池批量运行已注册信号（一次性、无长期持久化） | → signal routine |
| `analysis-v2 timing signal scan` | 扫描标的上的所有信号 | → signal scan |

### DEV — 开发自检（不属三场景）（3 条）

| 命令 | 作用 | 备注 |
|---|---|---|
| `analysis-v2 doctor` | Scan .py files for anti-patterns and suggest replacements | 扫脚本反模式 |
| `analysis-v2 task create` | Generate a script from a template | 从 docs/tasks 模板生成脚本 |
| `analysis-v2 task list` | List available templates |  |