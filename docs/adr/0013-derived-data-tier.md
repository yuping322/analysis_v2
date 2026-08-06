# ADR-0013: 派生数据层（Derived Tier）—— 衍生列是数据不是因子

> **状态**: 草案（待 @fengzhi 采纳；按本目录 README，采纳后改为「已采纳」，
> 否决则移入 `docs/research/`）| **类别**: ADR | **日期**: 2026-08-06

**决策者**: @fengzhi

## 背景

`data_download/` 下有三个"非纯下载"模块：

| 文件 | 行数 | 实际在做什么 |
|---|---:|---|
| `compute_derived_columns.py` | 342 | DuckDB 跑 200 行 SQL 合成 ps/pcf/peg/dv/turnover，整表重算后 rename 目录顶掉 `stock_valuation` 和 `stock_daily` |
| `compute_index_valuation.py` | 395 | 一半是 tushare `index_dailybasic` 直连下载，一半是成分股加权调和平均聚合 |
| `consensus_snapshot.py` | 165 | 每日拉分析师预期快照（真下载），落盘前 `iloc[0]` 取最新年份 |

两者挂在 `downloader.py:268-280` 的 post-sync hook 上，被 `try/except` 吞异常。
`docs/design/data_download_business_logic_audit.md` 判定它们是 Layer 0 的业务越界，
`tests/data_download/test_no_business_leak_in_write_paths.py:173` 的断言消息据此写死了
"请把派生挪到 factors 层"。

但"挪到 factors"有三个问题：

1. **重复计算** —— 原始数据被每个消费方各自临时算一遍；
2. **口径分裂**（更严重）—— pcf 的 TTM 还原公式（`compute_derived_columns.py:107-117`
   的注释记录：早期直接 SUM 四期 YTD 累计值，系统性高估约 2.5 倍）如果散在因子层，
   每个消费方都可能各写一份、各错各的；
3. **消费方体验** —— `pe_ratio` 是数据、`peg_ratio` 是因子，用户要在两个入口取同一张
   估值表的相邻两列。

与此同时，`docs/design/data_download_view_stable_kernel_technical_design_20260802.md`
（v2 稳定内核）的管线止于 `Raw → Canonical`（§3 架构图、§15 目录、§16 不变量），
**没有任何位置容纳"从别的表算出来的表"**。不给它一个正式位置，这三个模块在 v2 迁移中
只有两个去向：继续赖在下载层（重复今天的越界），或散进因子层（口径分裂）。

## 决策

**在 `data_platform` 内设立第三个数据生产者类型：Derived Tier。它与下载产出的
Canonical 共用 TableContract、存储布局、catalog/snapshot 和 UnifiedDataView 读取路径，
唯一区别是输入来自其它 Canonical 表而非远程 Source。**

### 1. 准入判据

同时满足四条才进 Derived Tier，否则归因子层：

| 判据 | 说明 |
|---|---|
| 无自由参数 | 没有窗口长度、阈值、标准化方式等研究可调项 |
| 同粒度 | 输出主键与输入一致（如 `(symbol, date)`），不做降维/升维 |
| 有正式字段名 | 在数据字典中有条目，是"这个字段的定义"而非"某个研究的中间量" |
| 确定性可重放 | 同一份输入 snapshot 必然产出同一结果，不联网、不依赖运行时刻 |

按此判据：`peg_ratio` / `pcf_ratio` / `dv_ratio` / 指数 PE-PB 属于数据（会计定义），
`momentum_20d` / 横截面 z-score 属于因子。

**边界口径必须显式化**：指数聚合的 P1~P99 缩尾 + 市值加权调和平均
（`compute_index_valuation.py:180-201`）确有口径选择。这类表必须把口径写进
TableContract 并附 `_method` 列；换口径 = 提 schema major version + rematerialize，
不允许原列名静默改义（v2 设计文档第 428 行已有此要求）。

### 2. 现状三文件的四路拆分

现有代码混了四类操作，v2 中去向不同——**不是"三个下载表变三个派生表"**：

| 类别 | 现址 | v2 归属 |
|---|---|---|
| A. 同字段多源回填：`COALESCE(ps_ratio, daily_basic.ps_ttm)`、`turnover_ratio ← turnover_rate`、`stock_daily.turnover_rate ← turnover_rate_f` | `compute_derived_columns.py:189,220,267` | **MergeEngine + 字段级 provenance**（设计文档 §10.3 已有能力），不需要 Derived Tier |
| B. 单表内确定性公式：`amplitude = (high-low)/pre_close` | `compute_derived_columns.py:262` | Derived Tier（保持 Canonical = 供应商原字段） |
| C. 跨表公式：peg（`financial_income` LAG(4)）、pcf（cashflow TTM 还原）、dv_ratio（dividend 365d 滚动）、指数成分股聚合 | `compute_derived_columns.py`、`compute_index_valuation.py::compute_aggregation` | **Derived Tier** |
| D. 纯下载：tushare `index_dailybasic`、akshare 分析师预期日快照 | `compute_index_valuation.py:55-99`、`consensus_snapshot.py` | **DownloadSource**（它们本来就是下载，误归类了） |

### 3. 目标表清单

| 表 | 类型 | 输入 |
|---|---|---|
| `stock_daily` / `stock_valuation` | canonical | 供应商字段；跨源回填由 merge policy 负责 |
| `index_dailybasic` | canonical **下载** | tushare（7 个指数） |
| `analyst_forecast`（全年份、`date` 分区快照） | canonical **下载** | akshare |
| `stock_valuation_derived`（peg/pcf/dv_ratio/dv_ttm） | **derived** | stock_valuation + financial_income + financial_cashflow + dividend |
| `index_valuation`（pe/pb/dividend_yield + `_method`） | **derived** | index_dailybasic + stock_valuation + index_components |
| ~~`consensus_latest`~~ | **不建表** | "取最新年份"是一行 groupby，因子层从 `analyst_forecast` 自取 |

`analyst_forecast` 必须每日快照落盘：akshare 该接口只返回当前值、无历史，
不落盘即永久丢失——这是下载层职责，与 `iloc[0]` 的口径选择无关。

### 4. 三条不变量

作为 v2 设计文档 §16 的增补：

19. **Derived 只读 Canonical**，不联网、不读 Raw；
20. **Derived 不得回写输入表**——新字段进新表，由 DataView 按主键 join 呈现为一张
    逻辑表；
21. **Derived 是 routine 的显式 stage**，与下载共用 catalog commit / current pointer，
    失败即整个 run 不发布。

第 20 条针对现状最严重的问题：`compute_derived_columns.py:302-305` 把整个
`stock_valuation` 重算进 staging 再 rename 顶掉正式目录，等于下载层与派生层同时是该表的
写者，违反 v2 不变量 4（Canonical 可追溯 Raw）与 15（任一时刻只有一个正式写者），
也正是它必须整表重算 + swap + 那 20 行回滚兜底（`:311-337`）的根因。

第 21 条针对 `downloader.py:268-280`：现在派生计算失败只写一行 exception 日志，
catalog 里看不出 derived 分区是否已脏。

### 5. 失效范围与增量重算

**这是本 ADR 真正的工程难点，不解决则换到哪层都一样。**

Derived 表的输入更新会污染**超出该分区**的输出：`dv_ratio` 是 365 天滚动，
`pcf/peg` 按 `report_date` 区间 join——一条新分红或新财报到达，会让未来一整段
derived 分区全部变脏。

因此每个 recipe 必须声明 invalidation window：

```text
DerivedRecipe.invalidates(input_table, input_partition) -> PartitionRange
# dividend 分区 X          -> 失效 [X, X + 365d]
# financial_cashflow 分区 X -> 失效 [X, 下一份财报日)
```

不声明就只剩两个选择：整表重算（今天的做法，慢）或静默不一致（更糟）。

此外，derived 的时间 join 必须走 v2 的 `available_time / knowledge_time`
而非 `report_date`，否则把现有的前视风险原样搬进新栈。

### 6. 目录与注册

对齐设计文档 §6 的 Stable Kernel / Extensions 分法：

```text
analysis_v2/data_platform/
├── kernel/derive.py              # DerivedRecipe 协议 + 失效判定（发布后不变）
└── extensions/derived/
    ├── stock_valuation.py        # 具体配方（常变）
    └── index_valuation.py
```

Recipe 与 Source 一样走声明式注册（§6.3），准入判据由注册期校验 + 机械看守测试执行。

## 替代方案

| 方案 | 否决理由 |
|---|---|
| 挪到 `factors/` | 口径分裂：pcf 的 TTM 还原、dv 的 365d 滚动会被各消费方各写一份；且用户要在两个入口取同一张估值表的相邻列 |
| 留在下载层（现状） | 违反 v2 不变量 4/15；下载层需要懂"净利润同比怎么算"；已被 audit 判定越界 |
| 作为 DataView 的读时计算（视图，不落盘） | 每次读都重算跨表 window 函数；且 DataView 按 §2.1 是只读、不做业务变换 |
| 塞进 MergeEngine | Merge 的语义是"同一字段的多源取舍"，承载跨表公式会让 merge policy 变成第二个因子层。A 类操作走 merge，C 类不走 |
| 不区分，全部叫 Canonical | Canonical 承诺可追溯 Raw（不变量 4）；派生结果追溯不到任何一次远程请求 |

## 后果

- **正面**：口径唯一——每个衍生字段只有一处定义，改公式 = 改一个 recipe + rematerialize，
  不联网。
- **正面**：消费方无感——derived 与下载数据共用 UnifiedDataView 与 snapshot 语义，
  用户"当成一样的数据用"。
- **正面**：下载层回到纯粹的 `取数 → normalize → 写盘 → 调度`，audit 的 2/3/4 三项
  越界一次性归位。
- **负面**：新增一个生产者类型，Kernel 表面积变大（多 1 个协议 + 失效判定）；
  设计文档 §3 架构图、§15 目录、§16 不变量、§17 实施顺序均需增补。
- **风险（主要）**：Derived Tier 会成为"什么都能塞"的垃圾场。缓解：准入判据四条
  由注册期校验 + 测试强制，新增 recipe 需在 PR 中逐条对照。
- **风险**：invalidation window 声明错误会产生静默不一致（比整表重算更难发现）。
  缓解：每个 recipe 必须有"全量重算 vs 增量重算结果一致"的对拍测试。

## 迁移影响清单

1. `schemas/daily.py:406` 的 `INDEX_VALUATION` 带 `provider_method="get_index_valuation"`，
   看起来像可下载表实则由计算产生 —— 拆为 `index_dailybasic`（download）+
   `index_valuation`（derived）。
2. `consensus_snapshot` 写 `data_cache/consensus_snapshots/`，而 `ANALYST_FORECAST`
   又在 `schemas/quarterly.py:304` 按 `report_date` 注册在 TABLES —— 两个事实来源，
   合并为一张 `date` 分区快照表。
3. `tests/data_download/test_no_business_leak_in_write_paths.py:173` 的断言消息
   "请把派生挪到 factors 层" 与本 ADR 冲突，需改为"请改用 data_platform 的
   Derived Tier"。该测试本身两条路线都通过——它只禁止写入路径掺业务。
4. `docs/design/data_download_business_logic_audit.md` 的处置结论需同步更新
   （越界判定不变，去向从 factors 改为 Derived Tier）。
5. v2 技术设计文档需增补 Derived Tier 一节及不变量 19-21。

本 ADR 只确立归属与不变量，**不改代码**。实施排在 v2 设计文档 §17 的第 5 步
（多源 merge + repair/rematerialize）之后——Derived 依赖 merge 与 catalog 就位。

## 引用

- ADR-0011（数据适配层与下载层的边界）
- `docs/design/data_download_view_stable_kernel_technical_design_20260802.md` §3/§6/§10.3/§15/§16/§17
- `docs/design/data_download_business_logic_audit.md`（越界审计，§2 派生指标合成）
