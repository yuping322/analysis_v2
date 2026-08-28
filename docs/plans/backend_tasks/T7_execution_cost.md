# T7 · 执行成本与可交易性回流

> **依赖**: 无 | **可并行**: 是 | **规模**: M | **层**: Layer 2
> **一句话**: 把 short-alpha-admission 已经写好且验证过的执行仿真与成本拆解搬回 analysis_v2——**性价比最高的一个任务，建议第一个做**。

---

## 1. 问题

### 1.1 analysis_v2 现状

```python
# backtesting/cost_model.py:26-30
commission: float = 0.0003   # 常数 3bp
slippage:   float = 0.0005   # 常数 5bp
stamp_tax:  float = 0.0005

# apply_costs 输出单一合并的 cost 序列
cost = turnover * (commission + slippage) + stamp_tax * turnover.clip(lower=0) / 2
```

- 滑点是**常数**，不随流动性变化；
- `backtesting/market_impact.py:66` 有 Almgren-Chriss 实现，**从未接入成本路径**；
- `backtesting/execution.py:11-18` 有涨跌停判定与成交量可行性函数，**从未接入执行核心**——`execute_weights` 目前不看涨跌停也不看停牌，权重说给就给；
- 成本合并成一个数，30 倍与 150 倍换手下的成本结构差异看不出来。

**后果**：当前所有回测的净收益都带系统性偏差，且偏差随换手率放大。在此基础上做的 alpha 结论不可信。

### 1.2 现成的解法

`yuping322/short-alpha-admission` @ `72628d9` 的 `src/short_alpha_admission/execution/simulator.py` 已实现且经测试：

| 能力 | 实现 |
|---|---|
| 滑点分档 | ADV 流动性百分位 → bps：≥0.9→15，≥0.7→25，≥0.5→35，≥0.3→50，其余 80 |
| 容量 | `participation_rate` + 按流动性自适应最小成交额（百分位 <0.3 要求 2 倍、<0.5 要求 1.5 倍） |
| 涨跌停 | `entry_limit_up_locked` / `entry_limit_down_locked` 阻断建仓 |
| 停牌 | `entry_is_suspended` 阻断 |
| 开盘跳空 | `max_open_gap=0.07` 过滤 |
| 整手 | `lot_size=100` |
| 防未来函数 | ADV20 显式 `shift(1)`；截面百分位只用当日可观测证券（代码有注释说明为何不用全样本百分位） |
| 成本拆解 | `daily_pnl` schema：commission / tax / impact 三项独立 + `fill_ratio` + requested vs filled notional |

---

## 2. 目标与非目标

**目标**
1. 成本模型支持按流动性分档，冲击成本接入成本路径；
2. 成本输出从单一序列扩展为四分项（commission / stamp_tax / impact / slippage）；
3. 涨跌停与停牌在权重进入执行核心**之前**生效。

**非目标**
- **不改 `execute_weights` 的签名**（ADR-0005：唯一执行原语，签名稳定）；
- 不做批次会计（那是 short-alpha 的事件模型，与目标组合模型不同范式）；
- 不做日内执行、拆单仿真。

---

## 3. 设计

### 3.1 成本模型扩展（保持签名不变）

```python
@dataclass(frozen=True)
class TradingCosts:              # 既有，完全不动
    commission: float = 0.0003
    slippage: float = 0.0005
    stamp_tax: float = 0.0005
    ...

@dataclass(frozen=True)
class LiquidityAwareCosts(TradingCosts):     # 新增子类
    adv_panel: pd.DataFrame | None = None    # date × symbol 的 ADV20
    impact_model: Literal["none", "adv_tier", "almgren_chriss"] = "adv_tier"
    participation_cap: float | None = None
```

`apply_costs` 增加一条分支：传入 `LiquidityAwareCosts` 且带 ADV 面板时，按逐股票的**成交额占 ADV 比例**计算滑点与冲击成本。

- `adv_tier` 模式：直接移植 short-alpha 的五档表（15/25/35/50/80 bps）；
- `almgren_chriss` 模式：复用 `market_impact.py:66` 已实现的函数，**不重写**。

### 3.2 成本四分项

`ExecutionResult` 增加分项字段（**扩展而非改变**，既有 `cost` 字段保留为四项之和，向后兼容）：

```python
@dataclass
class ExecutionResult:
    gross_returns: pd.Series
    net_returns: pd.Series
    cost: pd.Series                    # 既有，= 四项之和
    turnover: pd.Series
    executed_weights: pd.DataFrame
    # 新增
    cost_commission: pd.Series | None = None
    cost_stamp_tax: pd.Series | None = None
    cost_slippage: pd.Series | None = None
    cost_impact: pd.Series | None = None
```

### 3.3 可交易掩码（关键设计决定）

涨跌停与停牌的处理放在**权重进入执行核心之前**，不放进 `execute_weights` 内部。

```
Strategy.generate() → weights
   ↓
RiskPipeline 环节：apply_tradability_mask(weights, prev_weights, status_panel)
   ├─ 不可买入的股票：权重不得高于前一日
   ├─ 不可卖出的股票：权重不得低于前一日（冻结）
   └─ 停牌：权重冻结在前一日
   ↓
execute_weights(masked_weights, returns, costs)
```

**理由**：执行核心保持纯粹（只做权重×收益−成本的会计），可交易性是组合构建的约束而非会计规则。这与 T4 的优化器停牌冻结约束是同一件事在两个层面的体现——优化器里是事前约束，这里是事后兜底。

判定函数复用 `backtesting/execution.py` 已有的四板块阈值常量与 `check_price_limit`。

---

## 4. 实施步骤

1. 移植 ADV 分档表 + ADV20 计算（含 `shift(1)` 防未来函数）；
2. 扩展 `TradingCosts` → `LiquidityAwareCosts`，`apply_costs` 增加分支；
3. `ExecutionResult` 增加四个分项字段；
4. 实现 `apply_tradability_mask`，接进 RiskPipeline；
5. 用 T0 的基线策略跑新旧对比，量化差异。

---

## 5. 验收判据

| # | 检查 | 判据 |
|---|---|---|
| 1 | 签名不变 | `execute_weights` 的参数列表与迁移前逐字相同 |
| 2 | 向后兼容 | 传入普通 `TradingCosts` 时，结果与改造前**逐值一致** |
| 3 | 分档生效 | 构造高低流动性两只股票，断言滑点分别为 15bp 与 80bp |
| 4 | 成本可复核 | 四分项之和 == `cost` 字段，误差 < 1e-12 |
| 5 | 涨跌停生效 | 构造涨停日，断言当日无法建仓（权重不高于前日） |
| 6 | 停牌冻结 | 构造停牌日，断言权重等于前日 |
| 7 | 防未来函数 | ADV20 在 T 日用的是 T-1 及之前的数据（单测断言） |
| 8 | **新旧差异量化** | 对高换手与低换手两个策略，给出净超额差异数值 |

判据 8 是本任务的**真正产出**：如果差异很大（预期在高换手策略上会很大），说明此前的结论都要重估。

---

## 6. 测试计划

- **等价测试**：普通 `TradingCosts` 路径逐值不变（判据 2）；
- **分档测试**：参数化五个 ADV 百分位区间，断言对应 bps；
- **恒等式测试**：四分项之和 == 总成本；
- **可交易性测试**：涨停/跌停/停牌三种场景各一；
- **防未来函数测试**：构造 ADV 在 T 日跳变的数据，断言 T 日用的是跳变前的值。

---

## 7. 风险与回滚

| 风险 | 应对 |
|---|---|
| **回测结果显著变差** | 这是预期且正确的——之前的数字本就偏乐观。判据 8 就是为了量化这个差异并留档 |
| ADV 数据缺失导致大量 NaN | 参照 short-alpha 的做法：`capacity_amount_cny` 用 ADV20 缺失时回落到当日成交额；百分位缺失填 0.5 |
| 移植时引入未来函数 | 判据 7 + 单测专门守这一条 |

**回滚**：新旧成本模型并存（`TradingCosts` 路径完全不动），不传 `LiquidityAwareCosts` 即回到原行为。
