# M4-M5 设计文档：Regime 覆盖层 + 纪律条款 + 卫星策略
> **状态**: 活跃 | **类别**: 领域设计 | **更新**: 2026-07-02

> 日期: 2026-07-02
> 前置: `docs/plan_20260702_freeze_baseline.md`
> 代码映射: `docs/plan_20260702_freeze_baseline.md` 附录

---

## 1. M4.1 — Regime 覆盖层重写

### 当前状态

`ml/v2/synthesis/regime_overlay.py` 的 `SoftRegimeOverlay` 类提供通用软性调节层：
- 输出单一全局调节系数 `adj_t ∈ [0.9, 1.1]`
- 参数 `a,b` 通过内循环拟合
- Phase 1 默认关闭

### 改造目标

重写为 **透明二维状态机**，规则 ≤5 条，全部写死在配置中。

### 设计

```
维度1 波动状态: 中证800 已实现波动率(60d) 相对自身 5 年分位
    高波(>80分位) / 正常 / 低波(<20分位)
维度2 趋势状态: 指数 efficiency_ratio_20 (已有因子)
    趋势 / 震荡

状态表（≤5 条）:
  ┌─────────┬───────┬─────────────────────────────┐
  │ 波动     │ 趋势   │ 动作                         │
  ├─────────┼───────┼─────────────────────────────┤
  │ 高波     │ 任意   │ 总仓位 100% → 60%；低波配料×1.5 │
  │ 正常     │ 任意   │ 满仓，基线权重                │
  │ 低波     │ 趋势   │ 满仓；行业动量配料权重 ×1.5    │
  │ 低波     │ 震荡   │ 满仓，基线权重                │
  └─────────┴───────┴─────────────────────────────┘
```

### 代码位置

```
analysis_v2/ml/v2/synthesis/regime_overlay.py  (重写)
```

新的 `DiscreteRegimeOverlay` 类替代 `SoftRegimeOverlay`：
- 入参: 中证800日收益率序列 (60d rolling vol + 5yr percentile)
- 输出: `{ "position_pct": 1.0, "factor_weights": {"low_vol": 1.0, "ind_mom": 1.5} }`
- 状态完全透明（可打印当前状态、原因、动作）
- 验收: 加到 BASELINE-1 后，费后 IR 不降、超额回撤收窄 ≥ 2pp
- 不达标则删除（硬性条件）

### 不做

- 不预测方向
- 不改变择股逻辑（只调仓位和配料权重）
- 不做 ML（规则是确定的）

---

## 2. M4.2 — 纪律条款 + Lifecycle paper

### discipline.yaml

```
analysis_v2/evaluation/discipline/v1.yaml
```

内容:

```yaml
# 纪律条款 — 核心策略遵守，盘中不许改
discipline_v1:
  hold_through:
    # 以下情况必须继续执行
    - condition: "max_excess_drawdown <= 0.15"
      label: "超额回撤 ≤ 15%"
    - condition: "consecutive_underperform_months <= 12"
      label: "连续跑输基准 ≤ 12 个月"

  kill_if:
    # 只有结构性证据才能停
    - condition: "any_component_3y_ic_nw_t < 0 for 2 consecutive quarters"
      label: "任一配料 rolling 3y IC 的 NW t-stat < 0（连续2季）"
    - condition: "realized_turnover_cost > 2 * backtest_cost"
      label: "实测成本 > 回测 2 倍"

  amend:
    # 任何参数修改走 eval submit 重新评审
    condition: "旧版本和新版本并行 paper 3 个月"
```

### Lifecycle paper 阶段

现有 `strategy_lifecycle/` 的 Stage 枚举需要扩展为方案中的 **research → candidate → paper → live**：

```python
# 扩展 Stage 枚举
class Stage(Enum):
    RESEARCH = "research"      # 研究
    CANDIDATE = "candidate"    # 候选（证书 PASS 后进入）
    PAPER = "paper"            # 模拟盘
    LIVE = "live"              # 实盘
```

晋升条件:

| 阶段 | 条件 | 验收 |
|------|------|------|
| RESEARCH → CANDIDATE | EvalProtocol 证书 PASS | 证书文件存在 + Ledger 记录 |
| CANDIDATE → PAPER | 审批通过 + pipeline 就绪 | config/paper_ready: true |
| PAPER → LIVE | 模拟盘跟踪误差 < 2pp 连续 3 月 | monitoring 报告 |
| LIVE (持续) | rolling IC t<0 连续 2 季 → KILL | monitoring 触发 kill_if |
| LIVE → KILLED | kill_if 条件触发 | 标记 killed，账本留痕 |

### 监控接入

复用现有 `evaluation/monitoring.py` + `crowding/`：

| 监控项 | 来源 | kill 阈值 |
|--------|------|-----------|
| 配料 rolling IC | `ic_stability` | t<0 连续 2 季 |
| 拥挤度 | `crowding/` | 分位 > 90% → 权重减半 |
| 实盘 vs 回测偏差 | `strategy_comparator` | > 3pp → 停新增资金 |
| 换手/成本 | `trade_analyzer` | > 1.5 倍 → 降频 |

---

## 3. M5 — 卫星策略

### 架构

```
Sleeve-S (20-30% 资金)
├── S1 PEAD/SUE (≤10%)   — 盈余公告后漂移
├── S2 内部人增持 (≤10%)  — 内部人增持信号
├── S3 回购 (≤10%)        — 回购事件
└── S4 散户反转 (≤10%)    — 散户情绪反转（预期 FAIL）
```

### 3.1 SUE 因子（已有）

**文件**: `analysis_v2/factors/events.py` → `SUEFactor`

**算法**: 季节性随机游走 SUE
```
E[EPS_t] = EPS_{t-4} + drift
drift = rolling_mean(EPS_t - EPS_{t-4}) over 8 quarters
sigma = rolling_std(EPS_t - EPS_{t-4}) over 8 quarters
SUE = (EPS_t - E[EPS_t]) / sigma
```

**状态**: ✅ 已实现。通过 `FactorRegistry.get("eps")` 自动依赖 eps 因子。

**待办**: 公告日 PIT 对齐。当前 SUE 按 EPS 的披露日期而非公告日对齐。需要对照 `eps.publish_date` 或 `ann_date` 做 forward-fill 而非 backfill。

### 3.2 S1 PEAD

**定义**: 利用 SUE 因子做多高 SUE（正向意外）的股票，持有 3-6 个月（经典 PEAD 窗口）。

**实现方式**: 不需要新因子，复用已有 `sue` 因子：
```python
spec = FactorSpec(
    name="PEAD_S1",
    universe="ZZ800",
    factors=["sue"],
    neutralize=["log_market_cap", "sw_industry_l1"],
    rebalance="monthly",
    portfolio="Top 20 equal-weight (long only, no short)",
)
```

用 `evaluation submit --factor PEAD_S1 ...` 产生 certificate。

**验收**: PASS 则进 paper；FAIL 则分析失败原因。

### 3.3 S2 内部人增持

**因子状态**: 检查 `insider_trade` 数据

**实现**: 
- 已有 `analysis_v2/data/abstract_data_source.py` 声明了 `get_insider_trade` / `get_insider_holdings`
- `insider_signal` factor 可能已注册（需确认）
- 如果否，用现有 `shareholder_count_change` 作为近似（筹码集中）

**验收**: PASS 进 paper，FAIL 分析。

### 3.4 S3 回购

**因子状态**: `repurchase_intensity` 已注册（`analysis_v2/factors/events.py`）

直接用现有因子:
```python
spec = FactorSpec(name="REPO_S3", universe="ZZ800", factors=["repurchase_intensity"], ...)
```

**验收**: PASS 进 paper，FAIL 分析。

### 3.5 S4 散户反转（预期 FAIL）

**设计理念**（方案原文）:
> "S4 散户反转"是方案中明确写的反证设计。
> 散户反转在 A 股已被广泛研究，已知效果弱/负。
> 跑一遍 eval submit 留证 FAIL，关闭该方向。

**实现**: 
```python
spec = FactorSpec(
    name="RETAIL_REVERSAL_S4",
    universe="ZZ800",
    factors=["-ret_1d"],   # 简单反转（散户追涨杀跌的反面）
    rebalance="weekly",    # 反转策略需要更高频
)
```

**验收**: FAIL（预期），证书留痕。

---

## 4. 验收时间表

| 批次 | 内容 | 最长运行 | 依赖 |
|------|------|---------|------|
| M4.1 | Regime 重写 | 1d | BASELINE-1 证书 |
| M4.2 | discipline + lifecycle | 0.5d | 无 |
| M5.1 | SUE PIT 对齐 | 1d | eps 数据公告日 |
| M5.2a | S1 PEAD eval submit | 1h | SUE 因子运行 |
| M5.2b | S2 内部人 eval submit | 1h | 内部人数据 |
| M5.2c | S3 回购 eval submit | 1h | 回购数据 |
| M5.3 | S4 反转 eval submit | 1h | 无 |
| M5.4 | Funnel 报告 | 0.5d | 全部证书 |

## 5. 代码映射清单

| 任务 | 文件 | 动作 |
|------|------|------|
| M4.1 | `ml/v2/synthesis/regime_overlay.py` | 重写 `SoftRegimeOverlay` → `DiscreteRegimeOverlay` |
| M4.1 | `ml/v2/synthesis/regime_overlay_cfg.yaml` | **新建** 规则配置 |
| M4.2 | `analysis_v2/evaluation/discipline/v1.yaml` | **新建** 纪律条款 |
| M4.2 | `analysis_v2/evaluation/strategy_lifecycle/config.py` | 扩展 Stage enum (CANDIDATE + PAPER) |
| M4.2 | `analysis_v2/evaluation/strategy_lifecycle/tracker.py` | 扩展晋升条件 |
| M5.1 | `analysis_v2/factors/events.py` → `SUEFactor.compute` | 修改：公告日对齐 |
| M5.2 | 均为已有因子 spec submit | CLI 执行 |
| M5.3 | 同 M5.2 | CLI 执行 |
| M5.4 | `strategy_lifecycle/funnel.py` | 扩展至卫星策略 |

## 6. 明确不做

- S4 不做任何实质性因子优化（预期 FAIL 后关闭方向）
- M5 不做任何新因子开发（SUE 已经在 M1 前实现）
- 不做 GA/ML 入卫星（第一年不上）
- 不做日内/高频
