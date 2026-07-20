# 行业轮动后续工作 — 详细技术方案

**日期**: 2026-07-13
**状态**: 方案设计完成，待评审
**依赖**: Phase 1-4 研究成果（`00_research_plan.md` / `04_final_report.md` / `output_*`）

---

## 概览

### 已有研究的真实状态

| 维度 | 当前状态 | 离实盘的距离 |
|------|---------|-------------|
| 行业层反转信号 (composite_3f) | IC=-0.114, IR=-19.86, t=-19.86 | 信号扎实，可用 |
| 个股层因子对比 | DMI IC=+0.119 最强，EPS 提供基本面锚 | 有统计证据，但 OOS 验证有问题 |
| 策略回测 | N_eps_dmi Sharpe 1.197 (2020-2026) | **不可信**：grid search 在全周期上选参，OOS Sharpe 3.0 是过拟合 |
| 三份报告一致性 | 推荐结果互不一致 (H vs N vs O) | 必须锁定一个 |
| 概念级轮动 (H2) | 数据基础设施缺失，完全未验证 | 阻塞中 |
| 成本/风控 | 0.2%/单边 + 无回撤控制 | 偏理想化 |

### 核心结论转达

整个研究最稳健的发现是 **行业层的反转信号**：A 股行业层面显著均值回归，跌多的行业反弹概率高，涨多的行业回调概率高。这是 IC 负值稳定、t-stat 绝对值 > 19 的强信号。

个股层的 DMI/EPS/MFS 因子都有统计显著性，但在不同脚本版本间推荐结果不一致，说明策略对实现细节敏感，需要在锁定配置后做一次严格的 walk-forward 复核。

---

## 工作流总览（6 条工作线）

| ID | 工作线 | 优先级 | 预计工作量 | 产出 |
|:--:|--------|:------:|-----------|------|
| W1 | **True Walk-Forward 复核** | **P0** | 3-4 天 | 无数据窥探的 OOS 绩效 + 参数稳定性评估 |
| W2 | **策略锁定 & 配置冻结** | **P0** | 1 天 | 单一策略 YAML 配置 + 注册到 `backtesting/strategies/` |
| W3 | **现实成本 & 流动性压力测试** | P1 | 2 天 | 可变冲击成本模型 + 不同资金规模下的容量评估 |
| W4 | **回撤控制层** | P1 | 2 天 | 回撤阈值减仓/空仓规则 + 波动率目标仓位 |
| W5 | **H2 概念级数据基础设施** | P2 | 5-7 天 | 概念 PIT 快照数据 + 概念级轮动可行性评估 |
| W6 | **量化+基本面混合框架** | P3 | 设计先行 | 行业信号输出接口 + 人工选股叠加层 |

### 依赖关系

```
W1 (Walk-Forward) --> W2 (策略锁定)
                          |
             ┌────────────┼────────────┐
             v            v            v
        W3 (成本)    W4 (回撤)    W6 (混合框架)
                                        |
                                   W5 (概念数据)
```

W1 是 W2 的前提（必须先验证参数 OOS 稳定性再锁定）。W3/W4/W6 在 W2 锁定后可并行推进。W5 为独立数据工程工作，可与 W1-W4 并行，但 W6 的混合框架设计需要 W5 的部分结论。

---

## W1: True Walk-Forward 复核（P0）

### 问题诊断

当前 `01_industry_rotation_v2.py` 的 grid search 逻辑：

```
for N in [2,3,4]:      # 行业数
  for K in [5,10,15]:  # 每行业选股数
    for R in [5,10,20]: # 调仓频率
      for w in [0.3,0.5,0.7]: # EPS权重
        sharpe = backtest(全周期 2020-2026)
        # 参数选择见过 OOS 数据

best = argmax(sharpe)
report(best 在 OOS 2025-2026 的表现)  # 循环论证
```

这是典型的数据窥探。正确流程应该是：

1. 只用 IS 数据选参数
2. 固定参数，在从未见过的 OOS 数据上测一次
3. 如果要调参，必须基于 OOS 表现回头调整 IS 选择逻辑——这在新一轮 OOS 数据上再测

### 方案：Purged Walk-Forward Cross-Validation

复用 `analysis_v2.backtesting.walk_forward` 中已有的 `PurgedWalkForwardConfig`：

```python
from analysis_v2.backtesting.walk_forward import (
    PurgedWalkForwardConfig,
    PurgedWalkForwardResult,
)
```

#### 具体设计

**时间轴分割**（以 2020-2026 为例）：

```
Window 1:  [Train: 2020-01 ~ 2021-12] [Purge: 5d] [Test: 2022-01 ~ 2022-06]
Window 2:  [Train: 2020-01 ~ 2022-06] [Purge: 5d] [Test: 2022-07 ~ 2022-12]
Window 3:  [Train: 2020-01 ~ 2022-12] [Purge: 5d] [Test: 2023-01 ~ 2023-06]
Window 4:  [Train: 2020-01 ~ 2023-06] [Purge: 5d] [Test: 2023-07 ~ 2023-12]
Window 5:  [Train: 2020-01 ~ 2023-12] [Purge: 5d] [Test: 2024-01 ~ 2024-06]
Window 6:  [Train: 2020-01 ~ 2024-06] [Purge: 5d] [Test: 2024-07 ~ 2024-12]
Window 7:  [Train: 2020-01 ~ 2024-12] [Purge: 5d] [Test: 2025-01 ~ 2025-06]
Window 8:  [Train: 2020-01 ~ 2025-06] [Purge: 5d] [Test: 2025-07 ~ 2025-12]
Window 9:  [Train: 2020-01 ~ 2025-12] [Purge: 5d] [Test: 2026-01 ~ 2026-06]
```

- **每窗口 6 个月 test**，共 9 个窗口
- **Expanding window**（train 累积，不用 rolling）
- **Purge 5 天**：避免 train/test 边界重叠（因因子计算用了 MA20/MA60，lag 可能渗透）
- **Embargo 不需要**（rebalance 频率 10-20d，不会在 purge 后立即交易同批股票）

**每个窗口内做什么**：

1. 在 train 区间做 grid search（参数空间见下）
2. 选出 train 上 Sharpe 最优的参数组合
3. 固定该参数，在 test 区间跑一次回测
4. 记录 test 区间的 Sharpe / AR / MDD / Turnover

**参数空间**（锁定策略变种为 N_eps_dmi，避免在变种间再选）：

| 参数 | 搜索范围 | 说明 |
|------|---------|------|
| N (行业数) | [2, 3, 4, 5] | |
| K (每行业选股) | [5, 10] | 缩小范围（15 太分散） |
| R (调仓周期) | [10, 20] | 交易日 |
| w_eps (EPS权重) | [0.2, 0.3, 0.5] | 缩小范围 |

总计 4 × 2 × 2 × 3 = 48 个组合/窗口，9 窗口 = 432 次回测。单次回测约 3-5s（backtest_strategy 现有性能），预计总耗时 ~30 min。

**优化**：如果速度不够，先跑 N_eps_dmi 一个变种，确认结果后再跑 H_eps_reversal 和 O_eps_mfs_reversal 做对比。

#### 输出指标

| 指标 | 含义 | 判断标准 |
|------|------|---------|
| `avg_oos_sharpe` | 9 窗口 OOS Sharpe 均值 | > 0.5 可用，> 1.0 优秀 |
| `oos_sharpe_std` | 跨窗口 Sharpe 标准差 | 越小越稳定，< 0.5 优秀 |
| `sharpe_drop` | IS Sharpe - OOS Sharpe 均值 | < 0.5 不过拟合，< 1.0 可接受 |
| `stability_score` | OOS Sharpe > 0 的窗口占比 | > 70% 基本稳定 |
| `param_stability` | 各窗口最优参数的一致性 | 用 mode / entropy 量化 |

#### 关键决策点

Walk-forward 结果出来后，进入决策分支：

- **如果 avg_oos_sharpe > 0.5 且 stability > 70%**：策略通过复核，进入 W2 锁定
- **如果 avg_oos_sharpe > 0.5 但 stability < 70%**：策略在某些 regime 上失效，需做 regime 条件化（只在有利 regime 交易），或加 regime filter
- **如果 avg_oos_sharpe < 0.3**：策略在真正 OOS 上不成立，退回研究阶段。考虑只保留行业层信号（composite_3f），个股层改用等权或人工选择

#### 实现文件

新建 `scripts/research/industry_rotation_walkforward.py`：

```
scripts/research/industry_rotation_walkforward.py
  - 复用 01_industry_rotation_v2.py 的因子计算 + 回测函数
  - 新增 walkforward_validate() 函数
  - 输出到 data_cache/temp/research/industry_wf_<run_id>/
```

**验证清单**：
- [ ] 9 窗口 × 48 参数组合全部跑通
- [ ] avg_oos_sharpe 及稳定性指标计算正确
- [ ] 与当前单次 IS/OOS 结果做对比（量化过拟合程度）
- [ ] 输出三件套（result.json / report.md / manifest.json）

---

## W2: 策略锁定 & 配置冻结（P0）

### 目标

W1 通过后，从三个冲突版本（H/N/O）中选出一个，冻结所有参数，不再调整。

### 锁定什么

```yaml
# config/strategies/industry_rotation_production.yaml
strategy:
  name: "industry_rotation_v1"
  version: "1.0.0"
  frozen_date: "2026-07-XX"

  industry_layer:
    signal: "composite_3f"
    formula: "z(momentum_60d) - z(crowding_davol20) + 0.5 * z(prosperity_yoy)"
    direction: "bottom"          # 选低分 = 反转
    n_industries: 4              # W1 锁定

  stock_layer:
    primary_factor: "dmi"       # PDI - MDI + ADX, TA-Lib, 参数 (14, 14) 锁定
    secondary_factor: "yoy_eps" # ffill 90d, 来自 fina_indicator
    blend_weight: 0.3            # w_eps, W1 锁定
    rank: "cross_sectional"      # 行业内截面排名

  portfolio:
    stocks_per_industry: 5       # K, W1 锁定
    rebalance_days: 10           # R, W1 锁定
    weighting: "equal"
    max_positions: 20            # 4 x 5

  filters:
    min_price: 2.0
    liquidity_pct: 0.7           # top 70% by 20d ADV
    st_removal: true             # 剔除 ST
    new_stock_embargo: 60        # 上市不满 60 天不交易

  costs:
    commission: 0.0003           # 万三
    stamp_duty: 0.0005           # 千分之五（卖出）
    slippage_model: "almgren_chriss"  # W3 替换固定滑点
    slippage_params:
      eta: 0.1
      sigma: 0.01
      volume_profile: "adv_20d"

  risk_controls:                  # W4 配置
    max_drawdown_exit: 0.25       # 回撤 > 25% 空仓
    drawdown_reduce_50: 0.15      # 回撤 > 15% 减半仓
    volatility_target: null       # W4 可选
    max_sector_exposure: 0.40     # 单行业不超过 40%
```

### 注册到策略注册表

当前 `backtesting/strategies/registry.py` 管理的策略注册模式：

1. 新增 `backtesting/strategies/industry_rotation_prod.py`
2. 继承 `backtesting/strategies/base.py` 的 `BaseStrategy`
3. 在 `registry.py` 注册

这带来两个好处：
- 后续回测/paper trading 统一走 `backtesting/runner.py`
- 因子变更自动触发 `quarterly_reeval.py` 绩效回归测试

### W2 锁定后的铁律

**参数锁定后禁止修改**，除非：
1. 出现连续 6 个月 OOS Sharpe < 0 或回撤 > 历史最大回撤 1.5x
2. 因子底层数据源发生不可逆变化（如行业分类标准从申万 2021 切换到 2024）
3. 通过正式的参数变更流程：提出假设 -> 在扩展 holdout 上验证 -> 审批 -> 更新配置版本号

---

## W3: 现实成本 & 流动性压力测试（P1）

### 问题诊断

当前回测的成本模型有两个问题：

1. **固定 0.2%/单边**：对大盘股（贵州茅台）和小盘股（市值 < 50 亿）一视同仁。小盘股实盘滑点远高于此。
2. **没有考虑仓位规模**：策略买的是行业内的"反转+DMI 强势"股，天然偏向波动大、流动性相对差的标的。当资金规模增大时，冲击成本非线性上升。

### 方案：Almgren-Chriss 临时冲击成本模型

替换当前固定滑点 `SLIP=0.1%` 为：

```python
from analysis_v2.backtesting.market_impact import estimate_market_impact_series

# 当前实现是 sqrt 模型，不够精细。扩展为 Almgren-Chriss:
def almgren_chriss_impact(
    trade_value: float,        # 交易金额（元）
    adv_20d: float,            # 20 日均成交额（元）
    daily_volatility: float,   # 日波动率
    eta: float = 0.1,          # 临时冲击系数
    gamma: float = 2.5e-6,     # 永久冲击系数（小市值更高）
) -> float:
    """Almgren-Chriss 临时冲击成本（bps）."""
    X = trade_value / adv_20d   # 参与率
    sigma = daily_volatility
    # 临时冲击: eta * sigma * sqrt(X)
    temp_impact = eta * sigma * np.sqrt(X)
    # 永久冲击: gamma * X
    perm_impact = gamma * X
    return temp_impact + perm_impact
```

### 压力场景矩阵

每个场景独立跑一次回测，记录对 Sharpe 和 MDD 的影响：

| 场景 | 资金规模 | 成本模型 | 流动性过滤 | 预期影响 |
|------|---------|---------|-----------|---------|
| 基准 | 100 万 | 固定 0.2%/边 | top 70% ADV | 当前回测结果 |
| S1 成本升级 | 100 万 | Almgren-Chriss | top 70% ADV | Sharpe 降 0.1-0.3 |
| S2 规模扩大 | 500 万 | Almgren-Chriss | top 70% ADV | Sharpe 降 0.2-0.5 |
| S3 规模扩大+收紧 | 500 万 | Almgren-Chriss | top 50% ADV | Sharpe 降幅缓解，选股空间缩小 |
| S4 极端 | 2000 万 | Almgren-Chriss | top 30% ADV | 评估策略容量上限 |
| S5 小盘暴露 | 100 万 | 固定高滑点 (0.5%/边) | top 90% ADV | 模拟买小票的真实成本 |

**每个场景的额外监控指标**：
- 无法全额成交的 rebalance 比例（参与率 > 10%）
- 冲击成本占收益的比例
- 按市值分组的实际滑点分布

### 容量评估

基于 S1-S4 的结果，估算策略的 AUM 容量上限：

```
capacity = min_AUM_where(Sharpe < 0.5 * baseline_Sharpe)
```

### 实现文件

扩展 `01_industry_rotation_v2.py` 的 `backtest_strategy()` cell，新增 `cost_model` 参数：

```python
def backtest_strategy(
    ...
    cost_model: Literal["fixed", "almgren_chriss"] = "fixed",
    aum: float = 1_000_000,
) -> pd.Series:
```

---

## W4: 回撤控制层（P1）

### 问题诊断

2014-2026 全区间 MDD -51.6%，这在实际管理资金中不可接受。当前的策略是"满仓轮动"，没有现金仓位管理——熊市里行业轮动再准，所有行业都跌的时候仍然满仓硬扛。

### 方案：三层风控叠加

**不修改因子层的信号**（保持 composite_3f + N_eps_dmi 不变），只在仓位管理层叠加：

#### Layer 1: 回撤止损线

```
if current_drawdown < -25%:
    position = 0%（空仓）
elif current_drawdown < -15%:
    position = max_positions x 0.5（减半仓）
else:
    position = max_positions（正常）

# 恢复条件：回撤回到 -10% 以内重新逐步加仓
```

**回撤计算**：滚动 252 日峰值回撤（不是固定起点的回撤，避免 2015 年高点永久锁仓）。

#### Layer 2: 波动率目标仓位

参考 target volatility 策略，用市场整体波动率（中证 800 或全部持仓等权的 20d 波动率）缩放仓位：

```
target_vol = 0.20  # 年化波动率目标
current_vol = portfolio_20d_volatility
vol_scale = min(1.0, target_vol / current_vol)
position = base_position x vol_scale
```

这在高波动市场（如 2015 年股灾、2022 年成长杀）自动减仓，低波动时保持满仓。

#### Layer 3: 行业集中度上限

```
max_single_industry = 0.40  # 单行业不超过 40%
if any industry_weight > 0.40:
    rescale that industry down, redistribute to others or cash
```

### 回测对照

跑以下变种对比：

| 变种 | Layer 1 | Layer 2 | Layer 3 | 目标 |
|------|:--:|:--:|:--:|------|
| 无风控 (baseline) | - | - | - | 当前结果复现 |
| 仅止损 | Y | - | - | 看纯回撤止损能降多少 MDD |
| 仅波动率 | - | Y | - | 看波动率缩放对 Sharpe 的影响 |
| 仅集中度 | - | - | Y | 看集中度约束的成本 |
| 全开 | Y | Y | Y | 综合效果 |

**关键注意力**：不仅要看 MDD 降低多少，还要看 Sharpe 是否因频繁减仓/加仓而大幅恶化。如果止损 Layer 1 导致反复"低位割肉->反弹踏空"，参数需要调整。

### 参数选择

止损阈值不做 grid search（W2 锁定后禁止调参）。参数选择原则是"控制风险但不追求优化"：
- `max_drawdown_exit: 0.25` 来自历史 MDD 的 50 分位（比最差情况 -51% 保守一半）
- `drawdown_reduce_50: 0.15` 是 exit 阈值的 60%
- `volatility_target: 0.20` 对标中证 500 长期波动率

---

## W5: H2 概念级数据基础设施（P2）

### 问题诊断

1. **概念代码体系不匹配**：`concept_list`（BK 代码，486 个概念）与 `concept_member`（.TI 代码，1324 个概念）零交集，无法做概念到成分股的映射。
2. **无 PIT 快照**：`concept_member` 只有 2026-07-08 一个 fetch_date 分区，`include_date` 全 NaT。无法知道 2018 年"液冷概念"包含哪些股票（当时还没有液冷概念），也无法知道某只股票何时加入/退出了一个概念板块。
3. **AKShare 概念 API 不稳定**：`akshare_adapter` 的 `get_ln_list()` / `get_ln_constituents()` 返回结构与 tushare 不一致，且历史接口经常变更。

### 方案设计

#### Step 1: 统一概念代码体系

从东方财富（AKShare 底层源）重新拉取概念列表和成分股：

```python
# 统一概念数据拉取
import akshare as ak

# 概念列表（东方财富行业板块）
# 返回 code (BK0001), name (液冷), stock_count
concept_list_df = ak.stock_board_concept_name_em()

# 每个概念的成分股
concept_df = ak.stock_board_concept_cons_em(symbol="BK1138")
# 返回 code, name, 涨跌幅等（成分股+行情，非历史成分变更）
```

**关键发现**：东方财富 API 返回的是"当前"成分股列表，不提供历史快照。这意味着如果需要 PIT（2018 年的液冷概念成分股），AKShare 帮不上忙，需要用别的方法。

#### Step 2: 构建概念 PIT 快照（核心难点）

方案 A：**从 tushare `concept_detail` 接口尝试**（如果有 token）

```python
import tushare as ts
pro = ts.pro_api(token)
# concept_detail(trade_date='20180131') -> 历史上某日的概念-股票映射
concept_detail = pro.concept_detail(trade_date='20180131')
```

如果 tushare 接口可用，按季度拉取 2014-2026 的快照（~50 个季度），每个快照 ~5000 条记录，存储量 ~250K rows，完全可控。

方案 B：**从东方财富历史网页抓取**（如果 tushare 不行）

东方财富概念板块页面有历史成分股变动公告，但需要爬虫 + NLP 解析，工作量大且脆弱。

方案 C：**接受单一快照，用概念成立日期做截断**（折中方案）

如果方案 A 和 B 都不可行，退一步：
- 用当前快照作为成分股列表
- 每个概念标注"成立日期"（从概念名称/代码推断，或手动标注）
- 回测时，概念成立日期之前该概念不参与轮动
- 回测报告中明确标注"PIT 快照缺失，概念成分假设不变"

这不能解决"成分股变动导致的泄露"，但至少避免了"用 2026 年的 AI 概念选 2018 年的股"。

#### Step 3: 概念轮动框架

数据就绪后，构建两层嵌套：

```
L1: 申万一级行业轮动 (composite_3f)
  -> 选出 bottom-3 行业

L2: 概念级子轮动（在选中的一级行业内）
  -> 对该行业下属概念板块做动量轮动（20d change_pct 排序）
  -> 每行业选 top-2 概念

L3: 概念内选股
  -> N_eps_dmi 或人工选择
```

**概念动量因子**：不直接算概念指数的收益率（概念指数由东财维护，可能有计算偏差），用概念成分股的"涨幅超阈值的比例"做代理：

```python
def concept_momentum(
    concept_members: list[str],
    close: pd.DataFrame,
    threshold: float = 0.03,  # 3%
    lookback: int = 5,
) -> float:
    """概念板块动量强度：过去N天涨幅超阈值的成分股占比."""
    ret = close[concept_members].pct_change(lookback).iloc[-1]
    return (ret > threshold).mean()
```

这个代理因子的好处是不依赖东财概念指数的计算方式，直接从成分股层面聚合，可控且可复现。

#### Step 4: 验证

2023-2026 AI 行情做对比回测：
- 方案 A（基准）：SW L1 轮动 + N_eps_dmi
- 方案 B（测试）：SW L1 轮动 -> 概念子轮动 -> N_eps_dmi

超额收益部分是否显著高于基准？如果概念级不能显著提升 Sharpe，说明 SW L1 行业轮动已经捕获了足够的信息粒度，概念级细分是增加的噪声而非 alpha。

### 实现文件

```
scripts/data/build_concept_pit.py        # PIT 快照构建
scripts/data/build_concept_mapping.py    # 概念->成分股映射
scripts/research/concept_rotation_test.py # 概念级轮动回测
```

---

## W6: 量化+基本面混合框架（P3）

### 定位

这不是一条立即动手的工作线，而是一个设计文档。目标是定义一个清晰的接口，让量化系统输出"行业配置建议"，人来做最终的个股选择判断。

### 问题

当前系统的个股层选股（DMI + EPS）本质上是"统计惯性下注"——买的是过去强势/盈利好的股票，期望惯性延续。它选不出"下一个贵州茅台"——当贵州茅台还没有表现出 DMI 强势或 EPS 高增长时，策略不会买；等它表现出强势时，已经涨了很多。

但在行业层面，反转信号的逻辑是清晰的：资金在行业间高低切换，跌多的行业会反弹。行业配置是一个更宏观、更慢速、更结构化的决策，比个股选择更适合量化。

### 混合框架设计

```
+--------------------------------------------------+
|              量化系统 (analysis_v2)                |
|                                                    |
|  +------------------+   +----------------------+  |
|  | 行业轮动引擎      |   | 人工选股输入          |  |
|  | composite_3f      |   | (CSV/Excel/数据库)    |  |
|  | -> bottom-4 行业   |   |                      |  |
|  | -> 权重建议        |   | 行业A: [个股1,2,3]    |  |
|  +-------+----------+   | 行业B: [个股4,5]      |  |
|          |               +----------+-----------+  |
|          |         +----------------+              |
|          v         v                               |
|  +-----------------------------+                  |
|  | 组合构建器                    |                  |
|  | - 量化选行业 (N_eps_dmi 自动) │                  |
|  | - 人工选行业 (用户指定个股)   |                  |
|  | - 混合模式 (部分行业人工)     │                  |
|  | - 统一风控 (回撤/波动率/集中度)│                  |
|  +-----------------------------+                  |
|                                                    |
+--------------------------------------------------+
                         |
          +--------------+--------------+
          v              v              v
     回测验证      paper trading    实盘信号
```

### 接口定义

#### 输出接口：行业信号数据

```python
# analysis_v2/api/industry_signal.py (新增)

@dataclass
class IndustrySignal:
    """每日行业轮动信号，供人工决策参考."""
    date: str                          # 信号日期
    industry_code: str                 # SW L1 代码
    industry_name: str                 # 申万一级行业名称
    composite_score: float             # composite_3f 分数（越低 = 越超跌 = 越应关注）
    momentum_60d: float                # 60d Sharpe
    crowding: float                    # DAVOL20 拥挤度
    prosperity: float                  # netprofit_yoy 行业中位数
    rank: int                          # 排名（1 = 最超跌）
    recommended: bool                  # 是否在 bottom-N 中

def generate_industry_signals(date: str) -> list[IndustrySignal]:
    """生成某日的行业轮动信号."""
    ...

def export_signals_csv(start: str, end: str, path: str) -> None:
    """导出信号历史为 CSV，供人工分析."""
    ...
```

#### 输入接口：人工选股覆盖

```python
# analysis_v2/api/human_picks.py (新增)

@dataclass
class HumanStockPick:
    """人工指定某行业内看好的个股."""
    industry_code: str
    symbol: str                       # 000001.SZ
    weight_override: Optional[float]  # 覆盖默认等权
    rationale: str                    # 选择理由（记录用）

def load_human_picks(path: str, date: str) -> dict[str, list[HumanStockPick]]:
    """加载人工选股配置.

    path: CSV/Excel 文件路径
    date: 适用日期

    返回: {industry_code: [HumanStockPick, ...]}
    """
    ...
```

#### 组合构建器

```python
# analysis_v2/backtesting/strategies/hybrid_rotation.py (新增)

def build_hybrid_portfolio(
    date: str,
    industry_signals: list[IndustrySignal],
    human_picks: dict[str, list[HumanStockPick]],
    mode: Literal["quant_only", "human_only", "hybrid"] = "hybrid",
) -> Portfolio:
    """
    mode='quant_only': 纯量化，N_eps_dmi 选股
    mode='human_only': 纯人工，行业信号 + 人工选股，但用系统风控
    mode='hybrid': 行业指定人工选股，其余行业量化选股
    """
    ...
```

### 为什么先做设计不做实现

W6 的价值取决于 W1-W4 的结论：
- 如果 W1 发现量化选股在真正 OOS 上仍然有效（avg_oos_sharpe > 0.5），人工选股就不是必须的
- 如果 W1 发现个股层失效但行业层仍然稳健（composite_3f IC 不变），那么混合框架就变成 P0——量化负责行业配置，人工负责行业内选股
- W5 的概念级数据如果打通，混合框架可以有"概念"作为中间粒度（行业 -> 概念 -> 人工选个股）

所以 W6 先出设计文档和接口定义代码（不带实盘对接），在 W1/W3/W4 完成后根据结论决定优先级。

---

## 实施时间线

```
Week 1-2 (P0)
  |-- W1: Walk-Forward 复核（3-4 天）
  |     Day 1-2: 写 walkforward_validate() + 适配现有回测函数
  |     Day 3:   跑全部 432 次回测（~30 min 计算 + 结果分析）
  |     Day 4:   输出报告 + 决策（通过 / 退回 / regime 条件化）
  |
  +-- W2: 策略锁定（1 天，W1 通过后立即执行）
        Day 5: 创建 YAML 配置 + 注册策略类 + baseline test lock

Week 3-4 (P1)
  |-- W3: 成本 & 流动性压力测试（2 天）
  |     Day 1: 实现 Almgren-Chriss + 5 场景回测
  |     Day 2: 容量评估 + 报告
  |
  +-- W4: 回撤控制层（2 天）
        Day 1: 实现 3 层风控 + 5 变种回测
        Day 2: 参数效果分析 + 报告

Week 5-7 (P2, 可能与 W3/W4 并行)
  +-- W5: 概念级数据基础设施（5-7 天）
        Day 1-2: 概念代码体系统一（AKShare/东财拉取 + BK<->.TI 映射）
        Day 3-4: PIT 快照构建（选方案 A/B/C）
        Day 5-6: 概念级轮动回测（vs SW L1 基准）
        Day 7:   报告 + 决策（概念级是否值得接）

Week 8+  (P3, 设计先行)
  +-- W6: 混合框架设计文档 + 接口代码
        Day 1-2: 设计文档
        Day 3:   接口定义代码 + 单元测试
        Day 4-5: （按 W1/W3/W4 结论调整优先级）
```

---

## 风险与开放问题

### 技术风险

| 风险 | 概率 | 影响 | 缓解 |
|------|:--:|------|------|
| W1 walk-forward 显示 OOS Sharpe < 0.3 | 中 | 策略退回到行业层 only，个股层放弃 | 提前准备好 Plan B：纯行业轮动（ETF 替代个股） |
| W5 AKShare 概念 API 变更/下线 | 高 | PIT 构建方案 A 被堵，只能用折中方案 C | 方案 C 的"概念成立日期截断"已在设计中预留 |
| W3 冲击成本模型参数 (eta, gamma) 缺少 A 股校准 | 中 | 成本估计不准，实盘滑点可能高于预期 | 用 S5（高滑点场景）做 upper bound，确保 worst case 可控 |
| W4 止损层导致频繁交易，反而恶化绩效 | 中 | 风控反而成为收益拖累 | 在 W4 回测中先跑"仅止损"变种，独立评估止损本身的成本 |

### 方法论风险

- **行业反转信号的 regime 依赖性**：如果未来市场从"存量博弈（反转主导）"切换到"增量趋势（动量主导）"，composite_3f 的方向可能需要翻转。目前没有做 regime 检测，假设反转持续成立。
- **DMI 的因子衰减**：DMI IC=+0.119 是基于 2020-2026 的回测。如果更多资金开始使用类似策略，因子可能衰减。W1 的 walk-forward 可以部分检测衰减（后期窗口 Sharpe 是否持续下降）。

### 开放决策

1. **Plan B 是否现在设计**：如果 W1 显示个股层失效，要不要提前准备"行业 ETF 轮动"作为替代方案？
   - 建议：W1 跑完后根据结果决定。ETF 方案已有 `etf_rotation_rsrs_strategy.py` 可以参考，不需要预先设计。

2. **实盘对接方式**：最终信号输出是 API、CSV 还是直接对接交易终端？
   - 建议：先输出 CSV 给人工审核，至少跑 3 个月 paper trading 确认无运营问题后，再考虑自动化执行。

---

## 成功标准

| 里程碑 | 标准 |
|--------|------|
| W1 通过 | avg_oos_sharpe > 0.5 且 stability > 70% |
| W2 完成 | 单一策略 YAML + 注册 + baseline test 跑通 |
| W3 通过 | 策略容量 >= 500 万（Sharpe 衰减 < 30%） |
| W4 通过 | MDD 从 -51.6% 降到 -35% 以下，Sharpe 衰减 < 0.2 |
| W5 通过 | 概念级轮动能在 2023-2026 AI 行情上跑出超额 |
| W6 完成 | 设计文档 + 接口代码通过 code review |

最终目标：一套**参数锁定、OOS 验证通过、成本现实、回撤可控**的行业轮动策略，附带清晰的实盘条件和不做的红线。

---

*生成日期: 2026-07-13*
*前置研究: docs/research/industry_rotation_research/00_research_plan.md ~ 04_final_report.md*
