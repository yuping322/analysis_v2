# v3 天级策略调研与落地设计文档

> Status: living

> 目标：在 `v3/` 目录中建设“天级（Daily）策略研究框架”，与现有 `v2/` **完全解耦**。不复用运行时依赖链，不做跨目录 import；如需复用能力，采用**复制实现**并在 `v3/` 内维护。

---

## 1. 目标与边界

## 1.1 业务目标

- 把当前周级策略研究流程升级为天级研究流程。
- 采用 **ML + Rule 一体化架构**：ML 负责收益排序，Rule 负责排雷与约束。
- 保留“因子生成 → 过滤 → 组合构建 → 回测评估 → 稳定性验证”的主链路。
- 以 OSS 为唯一数据源（当前阶段假设数据可直接读取且可用）。
- 支持后续平滑扩展至半实时（日内收盘后 T+0/T+1 执行）流程。

## 1.2 技术目标

- `v3/` 目录自洽、可独立运行，不依赖 `v2/` 任意模块。
- 目录内模块低耦合，高内聚；通过“数据契约（schema）+ 文件边界”通信。
- 所有关键产物可追溯（参数、输入快照、版本、输出摘要）。

## 1.3 非目标（当前版本）

- 不处理分钟级/tick 级研究。
- 不处理复杂在线撮合和交易网关对接。
- 不与 v2 做兼容层（避免隐式依赖与技术债）。

---

## 2. 核心设计原则

1. **目录级隔离**：`v3/` 不 import `v2/`。
2. **复制优先于引用**：确需复用时，直接复制代码到 `v3/common/` 并显式改名。
3. **契约先行**：模块间只通过标准化 parquet/csv + metadata json 交互。
4. **可复现**：同参数、同输入快照可重复产出相同结果。
5. **天级特化**：所有默认参数、窗口、换仓、风控都以交易日频率为基准。
6. **职责分离**：ML 只做排序与打分；Rule 只做可交易性、安全性、合规和组合约束。
7. **防止规则反客为主**：对规则强度做预算和监控，避免“规则太重截断 ML alpha”。

---

## 3. v3 目录与模块规划（建议）

```text
v3/
  DESIGN_DAILY_STRATEGY.md      # 本设计文档
  README.md                     # 使用说明
  pyproject.toml / requirements.txt

  common/
    config.py                   # 配置加载（yaml/env）
    calendar.py                 # 交易日历与对齐
    schema.py                   # 数据契约定义
    io_oss.py                   # OSS 读写封装
    logging_utils.py
    seed.py

  data/
    ingest_daily.py             # 从 OSS 抓取原始日频数据
    build_base_panel.py         # 标准化成研究底表
    quality_checks.py           # 数据质量校验

  factors/
    factor_registry.py
    price_volume_factors.py
    fundamental_factors.py
    factor_postprocess.py       # 去极值/标准化/中性化

  ml/
    label_builder.py            # 天级标签构建
    feature_store.py            # 训练/推理特征读取
    model_training.py           # 训练与验证
    model_inference.py          # 截面打分（排序）

  rules/
    rule_registry.py            # 规则注册与编排
    tradability_rules.py        # 停牌/涨跌停/ST/流动性
    risk_guard_rules.py         # 风险排雷（财务/事件/黑名单）
    constraint_rules.py         # 组合约束规则
    rule_diagnostics.py         # 规则命中率与alpha截断分析

  signals/
    signal_builder.py           # 因子/特征→ML打分→候选信号
    signal_filter.py            # Rule过滤（非优化约束）

  portfolio/
    optimizer.py                # 权重优化（约束）
    rebalance.py                # 日频调仓计划
    risk_model_proxy.py         # 简化风险暴露控制

  backtest/
    engine_daily.py             # 天级回测引擎
    transaction_cost.py         # 滑点/冲击/费率
    corporate_action.py         # 分红送转、停复牌处理

  evaluation/
    metrics_daily.py
    attribution.py
    stability.py
    report_daily.py

  pipelines/
    run_research_daily.py       # 端到端离线研究
    run_backtest_daily.py

  tests/
    test_calendar.py
    test_data_contracts.py
    test_backtest_daily.py
```

---

## 4. 周级 → 天级：需要变化的关键点（重点）

以下是从周级策略迁移到天级时，必须明确改造的部分：

## 4.1 数据频率与对齐

- **输入频率**：由周 K / 周因子改为日 K / 日因子。
- **时间对齐**：
  - 周级通常“周五收盘后统一更新”；
  - 天级需改为“每个交易日收盘后更新，次日生效”或“当日收盘撮合”。
- **缺失处理策略改变**：日频缺失更常见（停牌、异常成交），需细化填补/剔除规则。

## 4.2 信号刷新节奏

- 周级：每周一次信号刷新。
- 天级：每天刷新，会显著提高换手与噪声暴露。
- 需新增：
  - 信号平滑（EMA、持仓衰减）；
  - 最小持有期约束（如 3~5 个交易日）；
  - 调仓阈值（权重变动小于阈值不交易）。

## 4.3 交易成本模型

- 周级成本影响相对可控；天级下交易频率上升，成本成为核心约束。
- 必须将成本拆分：
  - 显性成本：佣金、印花税、过户费；
  - 隐性成本：滑点、冲击成本（可按 ADV/成交额比例建模）。
- 评估指标需增加“成本后 IR/Sharpe、单位换手收益”。

## 4.4 回测引擎语义

- 明确执行时点：
  - `T` 日信号在 `T+1` 开盘执行，或 `T` 收盘执行（二选一，配置化）。
- 明确价格字段：open/vwap/close 哪个用于成交模拟。
- 明确停牌、涨跌停不可成交逻辑。
- 明确企业行为（分红、拆并股）对收益与仓位的影响。

## 4.5 风险控制与组合约束

天级策略更容易出现高频抖动，需要更强约束：

- 单票权重上限、行业偏离约束；
- 风格暴露上限（beta/size/value/momentum proxy）；
- 日换手上限与成交量约束（如不超过当日成交额 x%）；
- 黑名单/风险警示股票过滤。

## 4.6 评估体系变化

周级常见指标在天级要重标定：

- 年化方式按日频重算（252 交易日假设）；
- 最大回撤的观测密度更高，需关注尾部风险；
- 新增“日胜率、连续亏损天数、波动聚集”指标；
- 稳定性验证改为按月/季度滚动窗口统计。

## 4.7 计算与存储成本

- 数据量从周频切到日频后增大约 5 倍以上（视字段和历史长度）。
- 需要：
  - 分区存储（按 `trade_date` / `year`）；
  - 计算缓存（中间因子面板）；
  - 增量更新（仅处理新交易日）。

## 4.8 ML + Rule 一体化下的日频特有变化

- 周级中规则通常较少、较粗；天级中规则命中显著增加（停牌、涨跌停、流动性骤降）。
- 需要把“规则应用时机”明确为三层：
  1) **Pre-ML Universe Rule**：训练/推理前样本可用性过滤（避免脏样本）；
  2) **Post-ML Safety Rule**：ML 排序后风险排雷（避免高分高雷）；
  3) **Portfolio Constraint Rule**：建仓阶段约束（行业/风格/换手/容量）。
- 每层规则都要输出“拦截率 + alpha 损耗”指标，避免规则静态加码。

---

## 5. OSS 数据接入设计（当前假设）

## 5.1 路径规范建议

- 原始层（Raw）：`oss://bucket/project/v3/raw/{dataset}/{dt}.parquet`
- 标准层（Standardized）：`oss://bucket/project/v3/std/{table}/trade_date={YYYY-MM-DD}/part-*.parquet`
- 特征层（Feature）：`oss://bucket/project/v3/feature/{factor_name}/trade_date={YYYY-MM-DD}/...`
- 结果层（Result）：`oss://bucket/project/v3/result/{run_id}/...`

## 5.2 数据契约（核心字段）

最小底表建议字段：

- 主键：`trade_date`, `instrument`
- 行情：`open`, `high`, `low`, `close`, `volume`, `amount`, `vwap`
- 状态：`is_suspended`, `is_limit_up`, `is_limit_down`, `is_st`
- 企业行为：`adj_factor`, `dividend_flag`
- 元信息：`ingest_time`, `data_version`

## 5.3 质量校验

每个交易日入库后执行：

- 主键唯一性检查；
- 字段空值率检查；
- 价格/成交量非负与上下界检查；
- 交易日覆盖率检查；
- 与上一版本差异摘要（新增/删除/异常跳变）。

---

## 6. 端到端流程设计

1. **数据拉取**：从 OSS 读取原始数据到本地临时区。
2. **底表构建**：清洗并生成标准日频 panel。
3. **特征与标签准备**：构建 ML 训练/推理样本并做样本规则过滤。
4. **ML 排序**：输出截面分数（只做排序，不做硬过滤）。
5. **Rule 排雷**：对 ML 候选池做可交易性与风险排雷。
6. **组合构建**：在约束条件下优化权重（容量/风格/换手）。
7. **日频回测**：执行撮合、费用扣减、持仓演进。
8. **评估报告**：输出收益风险 + 规则诊断 + alpha 截断分析。
9. **产物归档**：写 OSS result 层并固化 run manifest。

### 6.1 ML 与 Rule 的职责边界（强约束）

- ML 模块输出：`instrument, trade_date, ml_score, score_rank`。
- Rule 模块输出：`instrument, trade_date, pass_flag, reject_reason, rule_id`。
- 组合模块只消费“ML 排序 + Rule 结果 + 风险约束参数”，禁止反向改写 ML 分数。
- 禁止在 Rule 中直接写“收益预测逻辑”（防止规则偷渡成第二模型）。

### 6.2 防止“规则主导、ML陪跑”的机制

- **规则预算（Rule Budget）**：
  - 目标：单日总体拦截率不超过阈值（如 20%~35%，按市场状态动态）。
  - 若超预算：先下调软规则强度，再评估是否保留硬规则。
- **阈值弹性化**：
  - 固定阈值改为分位数阈值/波动自适应阈值（如按最近 60 日分布）。
- **双轨评估**：
  - `ML-only`、`ML+Rule` 同时回测；
  - 强制输出：收益差、换手差、最大回撤差、命中差、容量差。
- **规则损耗归因**：
  - 对每条规则计算 `blocked_alpha = E[r|blocked] - E[r|kept]`（可分层到行业/市值）。
  - 若长期正向阻断 alpha（即“错杀多于排雷”），进入降权/下线候选。
- **规则分级**：
  - L1 硬规则（合规、不可交易）不可放松；
  - L2 风险规则（可参数化）可动态；
  - L3 偏好规则（可选）默认弱化，避免影响主排序。

---

## 7. 配置与实验管理

## 7.1 配置分层

- `base.yaml`：全局默认。
- `data_daily.yaml`：数据与 OSS 路径。
- `strategy_daily.yaml`：信号、约束、调仓频率。
- `backtest_daily.yaml`：撮合与成本。

## 7.2 关键配置项（示例）

- `execution_lag_days`: 0 / 1
- `rebalance_frequency`: daily
- `min_holding_days`: 3
- `turnover_cap_daily`: 0.2
- `cost_model`: fixed + impact
- `universe`: 全市场/中证500/自定义白名单

## 7.3 实验追踪

- `run_id`（时间戳+哈希）唯一标识；
- 保存输入数据版本、git commit id、参数快照；
- 输出 summary json（核心指标 + 失败原因 + 运行耗时）。
- 额外输出 rule_report json（规则命中、拦截率、分层 alpha 损耗、预算使用率）。

---

## 8. 解耦策略（避免互相依赖）

## 8.1 代码层解耦

- 绝对禁止：`from v2... import ...`
- 绝对禁止：跨模块循环依赖（例如 `factors` 反向 import `portfolio`）。
- 采用单向依赖：`common -> data/factors/signals -> portfolio -> backtest -> evaluation`

## 8.2 数据层解耦

- 仅通过落盘数据交换，不通过对象互传。
- 每层输出固定 schema，读取方只依赖 schema，不依赖上游实现细节。

## 8.3 复用策略

- 若 v2 中某功能成熟：
  1) 复制到 `v3/common/legacy_copied/`；
  2) 改命名与注释，标记来源与复制日期；
  3) 增加针对 v3 的单测，确保后续独立演进。

---

## 9. 风险清单与应对

- **高换手导致收益被成本吞噬**：提高调仓阈值、增加持有期约束。
- **日频噪声导致信号不稳**：使用稳健标准化、分层打分、信号平滑。
- **数据质量问题放大**：引入每日自动 QC gate，不通过则阻断回测。
- **回测偏差（未来函数）**：统一使用 `asof_date` 与执行滞后约束。
- **运行时间增长**：增量计算 + 并行化 + 因子缓存。
- **规则过重截断 alpha**：设 rule budget、阈值动态化、执行 ML-only 对照与规则损耗归因。

---

## 10. 里程碑计划（建议）

- M1（1~2 天）：完成 v3 目录初始化、OSS 读取、底表 schema 与 QC。
- M2（2~4 天）：完成 3~5 个核心日频因子与信号生成。
- M3（2~3 天）：完成天级回测引擎（含基本成本模型）。
- M4（1~2 天）：完成评估报告与稳定性分析。
- M5（1 天）：完成基准策略对照与参数回归测试。

---

## 11. 验收标准（Definition of Done）

- `v3/` 可独立执行：`run_research_daily` 全链路可跑通。
- 无任何对 `v2/` 的 import 依赖。
- 对最近 N 年日频数据能稳定产出回测报告。
- 报告含：收益、风险、换手、成本后表现、归因、稳定性。
- 报告含：`ML-only` vs `ML+Rule` 对照与规则损耗归因。
- 关键模块具备基础单测与数据契约校验。

---

## 12. 下一步建议

在该设计确认后，建议按以下顺序推进实现：

1. 初始化 `v3/` 代码骨架与配置模板；
2. 先打通“数据→信号→简化回测”最小闭环；
3. 再引入风险约束与成本增强模型；
4. 最后做参数网格与稳健性研究。
