# 实施计划：冻结评估流水线 + 诚实基线 + 溢价收取组合
> **状态**: 活跃 | **类别**: 计划 | **更新**: 2026-07-02

> 创建日期: 2026-07-02
> 源方案: pasted-text-1.txt (附件)
> 前置结论: `docs/alpha_autopsy_complete.md`
> 跟踪方式: plan tool + 本文档

## 0. 原则

- 每个里程碑有可验证的验收标准；M1 未验收前不开始 M3 之后的工作
- 改 EvalProtocol 任何数值 = 挂测试 = 强制 bump 版本号并留痕
- 评估裁决走 `UnifiedEvaluator`；其他评估器入口打 deprecated
- 任何阶段的回测/实盘数字显著超出 B5 预期区间 → 先查 bug，再查运气

---

# Part A — 冻结评估流水线 + 诚实基线

## A1. 评估协议 EvalProtocol v1.0（冻结项）

落盘位置: `analysis_v2/evaluation/protocol/v1.yaml`
锁定测试: `tests/test_protocol_freeze.py`（改任意值 = 挂）

### A1.1 股票池（PIT）
- 池: 中证 800（HS300+ZZ500）**历史成分股**
- 成分股来源: `core.symbols.get_stock_pool(pool, date=调仓日)` → tushare `index_weight` 月度快照
- 过滤: 上市 > 120 交易日；非 ST/*ST；非停牌；调仓日非一字板（复用 `backtesting/execution.check_price_limit`）

### A1.2 时间窗口
- 总区间: 2015-01-01 至今（覆盖 2015 股灾 / 2016 熔断 / 2018 熊 / 2019-21 结构牛 / 2022-24 熊 / 2025 牛）
- 验证方式: walk-forward（复用 `backtesting/walk_forward.py`），train ≥ 36 个月，test 6 个月，step 6 个月，embargo 1 个月
- 分段报告: 强制输出分年度 IC / 收益，单一年份贡献 > 50% 总 alpha → 自动 WEAK

### A1.3 成本模型（保守取整）
- 佣金: 双边 0.025%
- 印花税: 卖出 0.05%
- 滑点+冲击: 按流动性分桶（日均成交额 >5亿→0.10% / 1-5亿→0.20% / <1亿→0.35%）；复用 `backtesting/market_impact.py`
- 参考合计: 月频调仓、换手 50%/月 → 年化成本约 3-4%

### A1.4 基准
- 基准: 中证 800 全收益 H00906（官方指数全收益，不是成分股等权）
- 超额: 费后策略收益 − 指数全收益
- 禁止: 等权成分股基准、自选基准

### A1.5 统计检验
| 检验 | 组件 | 通过线 |
|------|------|--------|
| rank IC + Newey-West t | `evaluation/ic_stability.py` | \|t\| ≥ 3.0 |
| 中性化 IC | `evaluation/neutralized_ic.py`（市值+行业）| 中性化后 IC > 0.015 |
| FDR 校正 | `evaluation/fdr.py::FDRController`（BHY）| 校正后 q < 0.05 |
| 过拟合 | `evaluation/overfitting.py` + `anti_overfit.py`（DSR，N 来自账本）| DSR > 0.5 |
| 多头端 | long-only 超额（A 股无融券）| — |
| 容量 | `evaluation/capacity_analysis.py` | 声明容量下限 |

### A1.6 裁决输出
三级裁决: PASS / WEAK / FAIL（复用 `evaluation/certificate.py` / `oos_certificate.py` 扩展）

## A2. Walk-forward + 分段报告
- 复用 `backtesting/walk_forward.py`
- 强制输出: 分年度 IC 序列、分年度收益、超额贡献热力图
- 任意单一年份贡献 > 50% → 自动 WEAK（防单一 regime 依赖）

## A3. 评审流水线（Court）+ 账本（Ledger）

### CLI 子命令（挂在 `cli_commands/evaluation.py`）
```
analysis-v2 evaluation submit --factor X --pool ZZ800 --start 2015-01-01
analysis-v2 evaluation ledger --tail 20
analysis-v2 evaluation baseline
analysis-v2 evaluation scan      # 粗筛，明确标注"不具证据效力"，不写账本
```

### 评估器收敛（做减法）
- 保留: `UnifiedEvaluator`（唯一编排器）+ fdr / neutralized_ic / ic_stability / overfitting / capacity_analysis / certificate（作为内部组件）
- 删除: 根目录全部 `factor_validation*.py` / `factor_sample_validation*.py` / `numerical_audit_*.py` / `compute_all_factors.py` 等 17 个变体
- 标记废弃: `evaluation/core.Evaluator`、`fast_batch_evaluator`、`full_evaluator` 独立入口 → `@deprecated`

### 快速迭代豁免
研究期可用 `evaluation scan` 粗筛，结果不写账本、不产生 certificate；一旦要写报告/上组合，必须走 `submit`。

## A4. 诚实基线 BASELINE-1（尺子）

### A4.1 定义
```yaml
name: BASELINE-1
universe: ZZ800 (PIT)
factors:
  - low_vol:    -rank(volatility_60)
  - quality:     rank(roe_ttm) + rank(-ACCA)        # 各 0.5
  - ind_mom:     rank(industry_momentum_3m)
neutralize: [log_market_cap, sw_industry_l1]
combine: equal-weight rank sum
rebalance: 月频，月末最后交易日收盘计算，次月首日成交
portfolio: Top 50 等权，long-only，满仓
cost: 协议 A1.3
benchmark: 中证800全收益
```

### A4.2 预期形态（校准锚，不是承诺）
- 费后年化超额 3-6%，跟踪误差 5-8%，IR 0.5-0.9，超额最大回撤 8-15%
- 显著超出此区间 → 优先怀疑流水线有 bug（幸存者/前视/成本漏算）
- 所有 certificate 自动并排显示 vs BASELINE-1 四数（年化/IR/超额回撤/换手）
- 打不过基线的复杂方案一律 FAIL
- 基线每季度用最新数据重跑一次留档（自身也是被持续审判的对象）

### A4.3 验收
1. `analysis-v2 evaluation baseline` 一条命令端到端跑通 < 30 分钟
2. 分年度报告覆盖 2015-2026，无任何年份数据缺失
3. 阴性对照: `low_vol` 换随机数因子 → 超额≈0 且 FDR 不通过
   阳性对照: 调仓日成交价改收盘（引入前视）→ 收益显著虚高

---

# Part B — 溢价收取 + 小容量组合

## B1. 核心-卫星双层
```
资金 100%
├── Sleeve-C 核心（70-80%）: 风险溢价收取（活得久）
│     low_vol + quality + 行业动量 + (可选价值/PEAD/ML合成器)
│     regime 风险预算覆盖层（只调仓位，不预测方向）
└── Sleeve-S 卫星（20-30%）: 小容量事件/反转（小资金容量优势）
      S1 PEAD/SUE    S2 内部人增持    S3 回购/事件    S4 散户反转
      每个子策略独立 certificate、独立仓位上限 ≤ 10%
```

## B2. Sleeve-C 核心

### B2.1 信号 = BASELINE-1 + 至多两个增强
| 增强 | 内容 | 现有组件 |
|------|------|----------|
| E1 价值 | rank(BP) 行业中性化 | `factors/` 已有 bp |
| E2 SUE/PEAD | 季节性随机游走 SUE（P0 缺失，需新建）| `events.performance_surprise` 先用 |
| E3 ML 合成器 | Ridge 替代等权（输入仍是 4-5 个正交配料）| `ml/v2` walk-forward 管线 |

明确不做: GA 冠军因子入核心 / Alpha101-191 入核心 / LightGBM 第一年不上。

### B2.2 Regime 覆盖层（≤5 条规则）
- 维度1 波动: 中证800 已实现波动率(60d) 相对自身 5 年分位（高波/正常/低波）
- 维度2 趋势: 指数 efficiency_ratio_20（趋势/震荡）

| 状态 | 动作 |
|------|------|
| 高波 | 总仓位 100% → 60%；低波配料权重 ×1.5 |
| 正常 | 满仓，基线权重 |
| 低波+趋势 | 满仓；行业动量配料权重 ×1.5 |

规则总数 ≤ 5，全部写配置。加 regime 后核心费后 IR 不降、超额最大回撤收窄 ≥ 2pp，否则**删掉 regime 层**。

### B2.3 纪律条款（写进配置，不许盘中改）
```yaml
discipline:
  hold_through:
    - 超额回撤 ≤ 15%
    - 连续跑输基准 ≤ 12 个月
  kill_if:
    - 任一配料 rolling 3y IC 的 NW t-stat < 0（连续 2 个季度）
    - 成分股成交结构变化导致成本模型失效（换手成本实测 > 回测 2 倍）
  amend: 任何参数修改走 evaluation submit 重新评审，新旧版本并行 paper 3 个月
```

## B3. Sleeve-S 卫星
共同规范: 每个子策略独立配置 / 独立 certificate / 独立账本 / 独立仓位上限 ≤ 10%。

## B4. 生命周期 + 监控
- 复用 `evaluation/strategy_lifecycle/`（tracker/funnel/reporter）
- 监控: `evaluation/monitoring.py` + `crowding/`
  - rolling IC t<0 连续 2 季 → kill
  - 拥挤分位 > 90% → 权重减半
  - 实盘 vs 回测偏差 > 3pp → 停新增资金
  - 实测成本 > 回测 1.5 倍 → 降频

## B5. 收益预期（防自欺）
| 层 | 费后年化超额 | 置信度 |
|---|----|--------|
| Sleeve-C 核心 | 3-6% | 高 |
| regime 覆盖 | +0-1%（主要是回撤收窄）| 中 |
| Sleeve-S 卫星（摊到总资金）| +2-5% | 中 |
| **合计** | **5-10%，超额回撤 10-15%** | — |

---

# Part C — 实施路线图

每个里程碑 = 一组任务（plan tool 中追踪）。

## M1（第 1-2 周）：清理 + 数据前置
- M1.1 审计根目录 17 个一次性验证脚本并列入删除清单
- M1.2 新增 `data_download/plans/index_membership.py`：调度 tushare `index_weight` 月度快照，落盘 `data_cache/market_data/index_membership/`
- M1.3 回补 2015-01 至今 HS300/ZZ500/ZZ800/ZZ1000 月度成分股到 `market_data/index_membership/`
- M1.4 验证 `get_stock_pool(pool, date)` PIT 返回当期成分股（含 120d/非ST/非停牌/非一字板过滤）
- M1.5 抽 2018-06、2021-12 快照与中证官网对照，写 `tests/test_stock_pool_pit.py`
- M1.6 删除根目录 17 个脚本 + `git commit` + 更新 `AGENTS.md`

## M2（第 2-4 周）：冻结流水线
- M2.1 `evaluation/protocol/v1.yaml` 五块数值化 + `tests/test_protocol_freeze.py` 锁定
- M2.2 `evaluation/ledger.py`：append-only jsonl + 哈希链，落盘 `data_cache/evaluation/ledger.jsonl`
- M2.3 `cli_commands/evaluation.py` 扩 4 子命令：`submit / ledger / baseline / scan`
- M2.4 `evaluation/overfitting.py` 与 `anti_overfit.py` 的 DSR N 改接账本
- M2.5 标 `core.Evaluator` / `fast_batch_evaluator` / `full_evaluator` 入口为 `@deprecated`；证书三级裁决
- M2.6 阴性（随机因子 FAIL）+ 阳性（前视注入检出）+ 重复提交 DSR 罚项三组对照测试

## M3（第 4-6 周）：BASELINE-1
- M3.1 三配料在 factor_batch 跑通 2015-2026
- M3.2 中性化 + 月频 Top50 + 费后回测 + 三级证书
- M3.3 第一份分年度基线报告 + `evaluation baseline` 端到端 < 30 分钟

## M4（第 6-8 周）：核心策略实盘化
- M4.1 `regime_overlay.py` 重写为 ≤5 条规则的二维状态机（加法测试：不能改善则删）
- M4.2 编码 `discipline.yaml` + 核心策略以 candidate 进 lifecycle 开始 paper
- M4.3 paper 首月跟踪误差归因报告

## M5（第 8-12 周）：卫星第一批
- M5.1 SUE 因子 + 公告日 PIT 对齐
- M5.2 S1 PEAD、S2 内部人增持各自 evaluation submit
- M5.3 S4 散户反转 evaluation submit（预期 FAIL → 关闭并留痕）
- M5.4 PASS 卫星进 paper；最终 funnel 报告

## 明确不做清单
- 不批量注册新因子（~1262 → ~100 另行小任务）
- 不重启 GA 挖掘（直到接入新数据源）
- 不做日内/高频（28 个 intraday 因子保持 skip）
- 不做非线性 ML（LightGBM/XGBoost 直到线性核心 live 满 6 个月）
- 不评审任何依赖融券空头端的策略

## 附录：设计 → 现有代码映射

| 设计组件 | 现有代码 | 状态 |
|----------|----------|------|
| 唯一评估编排器 | `evaluation/unified.py::UnifiedEvaluator` | 复用，收编其余 |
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
