# 设计方案：冻结评估流水线 + 诚实基线 + 溢价收取组合
> **状态**: 活跃 | **类别**: 领域设计 | **更新**: 2026-07-02

> 日期: 2026-07-02
> 前置结论: `docs/alpha_autopsy_complete.md`（1293 因子 → 独立维度 10-15 → 可实现 alpha 1-2）
> 本文回答两个问题：
> 1. 如何建立**一条**冻结的评估流水线和**一个**诚实的基线（Part A）
> 2. 如何构建"纪律化收取溢价 + 小资金容量优势"的实盘组合（Part B）

---

## 0. 设计哲学

系统当前最大的敌人不是"缺少好因子"，而是**研究流程本身产生假阳性**：

- `evaluation/` 中并存多套评估器（`core.Evaluator`(已废弃)、`UnifiedEvaluator`、
  `fast_batch_evaluator`、`full_evaluator`、`eight_dimensions`），每套的股票池、
  成本假设、时间窗口都不同 → 同一个因子换个评估器就能"变好"
- 根目录堆积约 10 个 `factor_validation*.py` 变体 → 每个变体是一次
  "换个方法再试试"，每次重试都在无记账地消耗多重检验预算
- 已有的两个"好结果"（ML 年化 30%、复合因子 OOS IC 0.126）都来自
  规则可变的评估环境（等权基准、无成本、53 天样本、15 天 OOS）

因此本方案的核心不是新算法，而是**制度**：

| 制度 | 类比 | 作用 |
|------|------|------|
| 冻结协议 (Protocol) | 法律条文 | 评估规则版本化，改规则必须留痕 |
| 评审流水线 (Court) | 法庭 | 唯一入口，唯一裁决 |
| 提交账本 (Ledger) | 案卷 | append-only 记录每次尝试，为 DSR 提供真实 N |
| 诚实基线 (Baseline) | 尺子 | 任何新东西打不过它就扔 |
| 策略生命周期 (Lifecycle) | 晋升制度 | research → paper → live，逐级 gate |

---

# Part A — 冻结评估流水线 + 诚实基线

## A1. 评估协议 EvalProtocol v1.0（冻结项）

协议以声明式配置存放于 `analysis_v2/evaluation/protocol/v1.yaml`，
所有数值由单元测试锁定（改参数 = 挂测试 = 强制 bump 版本号并留痕）。

### A1.1 股票池（PIT）

| 项 | 值 | 理由 |
|----|-----|------|
| 池 | 中证 800（HS300+ZZ500）**历史成分股** | 容量大、成本可控；PIT 消除幸存者偏差 |
| 成分股来源 | `core.symbols.get_stock_pool(pool, date=调仓日)` → tushare `index_weight` 月度快照 | 管线已存在，需补历史数据落盘 |
| 过滤 | 上市 > 120 交易日；非 ST/*ST；非停牌；调仓日非一字板（复用 `backtesting/execution.check_price_limit`）| 可交易性 |

**数据前置任务**：`data_download/` 增加 `index_membership` 计划，
按月落盘 2015-01 至今的 HS300/ZZ500/ZZ800/ZZ1000 成分股快照到
`data_cache/market_data/index_membership/`。这是 Part A 唯一的新数据依赖。

### A1.2 时间窗口

| 项 | 值 | 理由 |
|----|-----|------|
| 总区间 | 2015-01-01 至今 | 覆盖 2015 股灾、2016 熔断、2018 熊、2019-21 结构牛、2022-24 熊、2025 牛——至少 3 种市场结构 |
| 验证方式 | walk-forward（复用 `backtesting/walk_forward.py`），train ≥ 36 个月，test 6 个月，step 6 个月，embargo 1 个月 | 杜绝固定切分的"挑切点" |
| 分段报告 | 强制输出分年度 IC / 收益，任何单一年份贡献 > 50% 总 alpha → 自动降级为 WEAK | 防单一 regime 依赖 |

### A1.3 成本模型（保守取整，宁可错杀）

| 成本项 | 值 |
|--------|-----|
| 佣金 | 双边 0.025% |
| 印花税 | 卖出 0.05% |
| 滑点+冲击 | 按流动性分桶：日均成交额 > 5 亿：单边 0.10%；1-5 亿：0.20%；< 1 亿：0.35%（复用 `backtesting/market_impact.py`，参数写入协议）|
| 合计参考 | 月频调仓、换手 50%/月 → 年化成本约 3-4% |

**规则**：所有 certificate 上的收益一律为**费后**。费前数字不出现在任何报告正文。

### A1.4 基准

| 项 | 值 |
|----|-----|
| 基准 | 对应**官方指数全收益**（中证 800 全收益 H00906），不是成分股等权 |
| 超额 | 费后策略收益 − 指数全收益 |
| 禁止 | 等权成分股基准、自选基准（这是 ML 30% 报告虚高的第一来源）|

### A1.5 统计检验（全部已有组件，只做编排）

| 检验 | 组件 | 通过线 |
|------|------|--------|
| rank IC + Newey-West t | `evaluation/ic_stability.py` | \|t\| ≥ 3.0（Harvey-Liu-Zhu）|
| 中性化 IC | `evaluation/neutralized_ic.py`（市值+行业中性后）| 中性化后 IC 仍 > 0.015 |
| FDR 校正 | `evaluation/fdr.py::FDRController`（BHY）| 校正后 q < 0.05 |
| 过拟合检验 | `evaluation/overfitting.py` + `anti_overfit.py`（DSR，N 取自账本真实提交次数）| DSR > 0.5 |
| 多头端收益 | 仅统计 long-only 超额 | A 股无融券，long-short spread 一律不作为通过依据 |
| 容量 | `evaluation/capacity_analysis.py` | 声明容量下限 |

### A1.6 裁决输出

复用 `evaluation/certificate.py` / `oos_certificate.py`，扩展为三级：

```
PASS  — 全部 gate 通过，进入 lifecycle: candidate
WEAK  — IC 显著但依赖单一时段/成本敏感，仅可作为组合内配料，不可单独成策略
FAIL  — 任一硬 gate 未过，写入账本，同一因子（表达式 hash 相同）180 天内不得重新提交
```

Certificate 必须包含：protocol 版本、代码 git hash、配置 hash、
数据快照日期、账本序号。**没有 certificate 的结果 = 不存在**。

## A2. 提交账本（Ledger）

新增 `data_cache/evaluation/ledger.jsonl`（append-only，禁止改写）：

```json
{"seq": 137, "ts": "2026-07-02T10:00:00", "kind": "factor",
 "name": "sue_saw", "expr_hash": "a3f9...", "protocol": "v1.0",
 "git": "ec895d7", "verdict": "PASS", "oos_ic": 0.031, "nw_t": 3.4}
```

用途：
1. **DSR 的真实 N**：每次计算 Deflated Sharpe 时，N = 账本中同类提交总数，
   而不是"本轮实验的候选数"。这是防自欺的核心。
2. **重复提交追踪**：同一 `expr_hash` 的多次提交自动关联，第二次起 DSR 罚项加倍。
3. **研究漏斗统计**：接入已有 `evaluation/strategy_lifecycle/funnel.py`。

## A3. 冻结机制（防止自己改规则）

1. **协议版本化**：`protocol/v1.yaml` 中每个数值由
   `tests/test_protocol_freeze.py` 断言锁定。想改 → 测试挂 → 必须新建 `v2.yaml`
   并在文件头写明改动理由；旧 certificate 永远标注其 protocol 版本。
2. **唯一入口**：CLI 只保留一个正式评审命令：
   ```bash
   analysis-v2 evaluation submit --factor sue_saw          # 因子评审
   analysis-v2 evaluation submit --pool s1.yaml      # 策略评审
   analysis-v2 evaluation ledger --tail 20                             # 查账本
   analysis-v2 evaluation baseline                                     # 跑基线并更新尺子
   ```
   实现挂在 `cli_commands/evaluation.py`，内部编排 `UnifiedEvaluator`。
3. **评估器收敛**（做减法）：
   - 保留：`UnifiedEvaluator` 作为唯一编排器；`fdr / neutralized_ic /
     ic_stability / overfitting / capacity_analysis / certificate` 作为其内部组件
   - 删除：根目录全部 `factor_validation*.py`、`factor_sample_validation*.py`、
     `numerical_audit_*.py` 等约 15 个脚本变体（一次性脚本，按 CLAUDE.md 规范本就不应提交）
   - 标记废弃并限期移除：`evaluation/core.Evaluator`（已有 deprecation warning）、
     `fast_batch_evaluator` 与 `full_evaluator` 的独立入口（降级为 UnifiedEvaluator 内部实现）
4. **快速迭代豁免**：研究期允许用 `analysis-v2 evaluation scan`（现 `quick_scan`）
   做粗筛，明确标注"结果不具证据效力"，且 scan 结果不写账本、不产生 certificate——
   但**一旦要写报告/上组合，必须走 submit**。

## A4. 诚实基线 BASELINE-1（尺子）

### A4.1 定义（刻意无聊，不许调参）

```yaml
name: BASELINE-1
universe: ZZ800 (PIT)
factors:                  # 三个 10/10 共识存活因子，等权 rank 合成
  - low_vol:   -rank(volatility_60)
  - quality:    rank(roe_ttm) + rank(-ACCA)        # 各 0.5
  - ind_mom:    rank(industry_momentum_3m)
neutralize: [log_market_cap, sw_industry_l1]        # 复用 neutralized_ic 的回归中性化
combine: equal-weight rank sum
rebalance: 月频，月末最后交易日收盘计算，次月首日成交
portfolio: Top 50 等权，long-only，满仓
cost: 协议 A1.3
benchmark: 中证800全收益
```

### A4.2 作用与预期

- 预期形态（校准锚，不是承诺）：费后年化超额 **3-6%**，跟踪误差 5-8%，
  IR 0.5-0.9，超额最大回撤 8-15%。若回测结果显著高于此区间，
  **优先怀疑流水线有 bug**（幸存者、前视、成本漏算），而不是庆祝。
- 所有 certificate 自动并排显示 vs BASELINE-1 的四个数：
  超额年化 / IR / 超额回撤 / 换手。**打不过基线的复杂方案一律 FAIL**，
  无论其绝对收益多高。
- 基线每季度用最新数据重跑一次留档，形成自身的 OOS 追踪记录——
  基线本身也是被持续审判的对象。

### A4.3 交付验收标准

1. `analysis-v2 evaluation baseline` 一条命令端到端跑通（数据→因子→组合→费后净值→certificate）
2. 分年度报告覆盖 2015-2026，无任何年份数据缺失
3. 用两个已知答案自检：
   - 把 `low_vol` 换成随机数因子 → 超额应≈0 且 FDR 不通过（阴性对照）
   - 把调仓日成交价改为当日收盘（引入前视）→ 收益应显著虚高（阳性对照，验证流水线对偏差敏感）

---

# Part B — 溢价收取 + 小容量组合

## B1. 总体结构：核心-卫星双层

A 股个人账户约束：只能做多、T+1、无实际融券能力、资金规模小（这是唯一优势）。

```
资金 100%
├── Sleeve-C 核心（70-80%）: 风险溢价收取     —— 赚"愿意承担"的钱
│     低波 + 质量 + 行业动量（+价值可选），月频，ZZ800
│     regime 风险预算覆盖层（只调仓位，不预测方向）
│
└── Sleeve-S 卫星（20-30%）: 小容量事件/反转   —— 赚"机构做不了"的钱
      S1 PEAD/SUE    S2 内部人增持    S3 回购/事件    S4 散户反转
      每个子策略独立 certificate，独立仓位上限 ≤ 10%
```

两层分开记账、分开评审、分开淘汰。核心的存在意义是**活得久**，
卫星的存在意义是**在小资金上把年化超额从个位数推向两位数**。

## B2. Sleeve-C 核心：溢价收取

### B2.1 信号 = BASELINE-1 + 至多两个增强

核心策略即基线的实盘化。允许的增强（每项必须单独过冻结流水线且提升基线 IR ≥ 0.1 才准入）：

| 增强 | 内容 | 现有组件 |
|------|------|----------|
| E1 价值配料 | rank(BP)，行业中性化后 | `factors/` 已有 bp |
| E2 SUE/PEAD 配料 | 季节性随机游走 SUE（P0 缺失，需新建）| `events.performance_surprise` 可先用 |
| E3 ML 合成器 | 用 Ridge 替代等权合成（输入仍是这 4-5 个正交配料，不是 30 个同质因子）| `ml/v2` walk-forward 管线 |

明确不做：GA 冠军因子入核心、Alpha101/191 入核心、非线性模型（LightGBM）第一年不上。

### B2.2 Regime 覆盖层：只做风险预算，不做方向预测

复用 `ml/v2/synthesis/regime_overlay.py` 的挂载点，但规则重写为透明的两维状态机：

```
维度1 波动状态: 中证800 已实现波动率(60d) 相对自身 5 年分位
     高波(>80分位) / 正常 / 低波(<20分位)
维度2 趋势状态: 指数 efficiency_ratio_20（已有因子）
     趋势 / 震荡
```

| 状态 | 动作（只有仓位和配料权重，无择股变化）|
|------|------|
| 高波 | 总仓位 100% → 60%；低波配料权重 ×1.5 |
| 正常 | 满仓，基线权重 |
| 低波+趋势 | 满仓；行业动量配料权重 ×1.5 |

规则总数 ≤ 5 条，全部写死在配置里。验收方式：regime 层加上后，
核心策略费后 IR 不降、超额最大回撤收窄 ≥ 2pp；若做不到，**删掉 regime 层**
（它是可选优化，不是信仰）。

### B2.3 纪律条款（事前写下，写进配置，不许盘中改）

这是"纪律化"三个字的实体：

```yaml
discipline:
  # 不弃坑条款 —— 以下情况必须继续执行，禁止停策略：
  hold_through:
    - 超额回撤 ≤ 15%           # 溢价的代价，事前已定价
    - 连续跑输基准 ≤ 12 个月    # 价值/低波的正常周期
  # 停止条款 —— 只有结构性证据才能停：
  kill_if:
    - 任一配料 rolling 3y IC 的 NW t-stat < 0（连续 2 个季度）
    - 成分股成交结构变化导致成本模型失效（换手成本实测 > 回测 2 倍）
  # 修改条款：
  amend: 任何参数修改走 evaluation submit 重新评审，新旧版本并行 paper 3 个月
```

## B3. Sleeve-S 卫星：小容量策略

共同规范：每个子策略独立配置文件、独立 certificate、独立账本记录；
单策略资金 ≤ 总资金 10%；持仓分散 ≥ 10 只或事件数 ≥ 20/年才有统计意义。

### S1 PEAD / SUE（优先级最高）

- **信号**：SUE = (本季净利 − 4 季前净利) / std(过去 8 季差分)；
  公告后次日开盘入场，持有 40-60 交易日
- **需新建**：SUE 因子（P0，`factors/events.py` 扩展）+ 财报公告日 PIT 对齐
  （`pit_audit.py` 已有审计工具）
- **容量逻辑**：机构在小票上做 PEAD 受冲击成本限制，个人 10-50 万级别不受限
- **通过线**：事件研究框架下，公告后 CAR(1,60) 费后 > 1.5%，分年度稳定

### S2 内部人增持

- **信号**：`insider_buy_intensity`、`insider_net_ratio`（已有），
  高管/大股东真金白银增持 → 持有 1-3 月
- **过滤**：剔除被动增持（质押补仓、维稳承诺），只留主动真金增持
- **风险**：数据源可靠性需先审计（覆盖率、公告时滞）

### S3 回购 / 解禁事件

- **信号**：`repurchase_intensity`（正向）、`restricted_unlock_impact`（规避型：解禁前减仓）
- 事件频率低，作为 S1/S2 的补充配料而非独立策略

### S4 散户结构反转（谨慎，最后做）

- **信号**：`reversal_10` + 极端情绪过滤（PSY < 25 或 VR 极低）+ 流动性下限（日成交 > 1 亿）
- **风险**：换手最高、成本最敏感的一条；必须在协议成本模型下费后为正才准入，
  预期大概率过不了——过不了就放弃，这正是流水线的功能

### 卫星层组合规则

- 各 PASS 的卫星策略间按波动率倒数配权，月度再平衡
- 任一卫星连续 6 个月费后跑输现金 → 降级回 paper；再 6 个月 → kill
- 卫星总敞口与核心的相关系数月度监控（`evaluation/factor_correlation.py`），
  > 0.6 说明卫星在重复收核心的溢价 → 削减

## B4. 生命周期治理（复用 `evaluation/strategy_lifecycle/`）

```
research ──evaluation submit PASS──▶ candidate ──paper 3-6个月──▶ live ──监控──▶ retired
   │                              │        （模拟盘费后跟踪         │
   └──FAIL: 账本留痕，180天冷却    │         误差 vs 回测 < 2pp）    └─ kill_if 触发
                                  └──stuck > 90天: funnel 报告标红
```

月度监控例行公事（接入已有 `evaluation/monitoring.py` + `crowding/`）：

| 监控项 | 工具 | 动作阈值 |
|--------|------|---------|
| 配料 rolling IC | `ic_stability` | t<0 连续 2 季 → kill 条款 |
| 拥挤度 | `crowding/` | 配料拥挤分位 > 90% → 权重减半 |
| 实盘 vs 回测偏差 | `strategy_comparator` | 费后年化偏差 > 3pp → 停新增资金，查成本模型 |
| 换手/成本 | `trade_analyzer` | 实测成本 > 回测 1.5 倍 → 降频 |

## B5. 收益预期（写下来，防止未来自欺）

| 层 | 费后年化超额（vs 中证800全收益）| 置信度 |
|----|------|--------|
| Sleeve-C 核心 | 3-6% | 高（30 年学术 + 全球验证）|
| regime 覆盖 | +0-1%（主要是回撤收窄）| 中 |
| Sleeve-S 卫星（摊到总资金）| +2-5% | 中（依赖执行纪律与数据质量）|
| **合计** | **5-10%，超额回撤 10-15%** | — |

任何阶段的回测/实盘数字显著超出此区间 → 先查 bug，再查运气，最后才是庆祝。

---

# Part C — 实施路线图

原则：每个里程碑有可验证的验收标准；M1 未验收前不开始 M3 之后的工作。

## M1（第 1-2 周）：清理 + 数据前置

1. 删除根目录 15 个一次性验证脚本（git 历史留档，无需备份）
2. `data_download` 增加 `index_membership` 计划，回补 2015 至今月度成分股
3. 验证 `get_stock_pool(pool, date)` 对历史日期返回的确是当期成分股
   - 验收：抽查 2018-06、2021-12 两个快照与中证官网公告一致

## M2（第 2-4 周）：冻结流水线

1. `evaluation/protocol/v1.yaml` + `tests/test_protocol_freeze.py`
2. `cli_commands/evaluation.py` 增加 `submit / ledger / baseline` 子命令，
   编排 UnifiedEvaluator + fdr + neutralized_ic + overfitting + capacity + certificate
3. Ledger 落盘 + DSR 的 N 接账本
4. 阴性/阳性对照测试（A4.3 第 3 条）
   - 验收：随机因子 FAIL；前视注入被检出；同一因子重复提交 DSR 罚项生效

## M3（第 4-6 周）：BASELINE-1

1. 三配料因子在 factor_batch 引擎跑通 2015-2026 全量
2. 中性化 + 月频组合 + 费后回测 + certificate
3. 出第一份基线报告（分年度）
   - 验收：`analysis-v2 evaluation baseline` 单命令端到端 < 30 分钟；
     结果落在 A4.2 预期区间，或偏离原因被定位

## M4（第 6-8 周）：核心策略实盘化

1. regime 覆盖层（B2.2），做加法测试：不达标就删
2. 纪律条款写入配置；核心策略以 candidate 进 lifecycle，开始 paper
   - 验收：paper 首月跟踪误差归因报告

## M5（第 8-12 周）：卫星第一批

1. SUE 因子 + 公告日 PIT 对齐（唯一的新因子开发）
2. S1 PEAD、S2 内部人分别 evaluation submit
3. PASS 者进 paper；S4 反转做一次评审，预期 FAIL 则关闭该方向
   - 验收：每个卫星有 certificate（无论 PASS/FAIL），账本完整

## 明确不做清单（本方案的负空间）

- 不再批量注册新因子（现有 ~1262 → 按尸检报告降到 ~100，另行小任务执行）
- 不重启 GA 挖掘，直到接入全新数据源（搜索量/供应链/社媒）
- 不做日内/高频（28 个 intraday 因子保持 skip）
- 不做非线性 ML（LightGBM/XGBoost）直到线性核心 live 满 6 个月
- 不做任何依赖融券空头端的策略评审

---

## 附录：设计 → 现有代码映射

| 设计组件 | 现有代码 | 状态 |
|----------|----------|------|
| 唯一评估编排器 | `evaluation/unified.py::UnifiedEvaluator` | 复用，收编其余评估器 |
| FDR | `evaluation/fdr.py::FDRController` | 复用 |
| 中性化 IC | `evaluation/neutralized_ic.py` | 复用 |
| IC 稳定性/NW-t | `evaluation/ic_stability.py` | 复用 |
| DSR/过拟合 | `evaluation/overfitting.py`, `anti_overfit.py` | 复用，N 改接账本 |
| 容量 | `evaluation/capacity_analysis.py` | 复用 |
| Certificate | `evaluation/certificate.py`, `oos_certificate.py` | 扩展三级裁决 |
| Walk-forward | `backtesting/walk_forward.py` | 复用 |
| 成本/冲击 | `backtesting/market_impact.py`, `execution.py` | 参数化进协议 |
| PIT 股票池 | `core/symbols.get_stock_pool(pool, date)` + tushare `index_weight` | 复用 + 补历史数据 |
| 生命周期 | `evaluation/strategy_lifecycle/`（tracker/funnel/reporter）| 复用 |
| 监控/拥挤 | `evaluation/monitoring.py`, `crowding/` | 复用 |
| regime 挂载点 | `ml/v2/synthesis/regime_overlay.py` | 规则重写为 5 条状态机 |
| 事件因子 | `factors/events.py`（performance_surprise 等）| 扩展 SUE |
| Ledger | 无 | **新建**（jsonl append-only）|
| 协议冻结 | 无 | **新建**（yaml + freeze test）|
| CLI submit/baseline | `cli_commands/evaluation.py` | **扩展** |
