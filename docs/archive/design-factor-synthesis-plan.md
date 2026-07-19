# 因子合成方案（Factor Synthesis Plan）
> **状态**: 活跃 | **类别**: 领域设计 | **更新**: 2026-07-02

> 只做合成，不加基础设施。用现有表达式 DSL + 现有的 composite 枚举。
> 时间：2026-07-01

---

## 0. 核心结论

**所有必要的"基础设施"已经存在**。代码库审计结果：

| 需要的能力 | 现有实现 | 文件 |
|---------|---------|------|
| 表达式 DSL（77+ 函数） | `EXPRESSION_FUNCS` | `factors/expression/functions.py` |
| Panel 模式 + 多列输入 | `evaluate_panel_expression(raw_columns=...)` | `factors/expression/evaluator.py` |
| 跨因子引用 | `CompoundExpressionFactor` | `factors/compound.py` |
| 时序残差化 | `vector_neut(y, x)` | `factors/expression/phase2_ops.py` |
| 时序回归 | `ts_regression(y, x, w, rettype)` | `factors/expression/phase2_ops.py` |
| 行业中性化 | `indneutralize(y, industry)` | `factors/expression/phase2_ops.py` |
| 多列向量平均/求和 | `vec_avg(*series)`, `vec_sum(*series)` | `factors/expression/phase2_ops.py` |
| 多列截面 rank | `rank()` | `factors/expression/functions.py` |
| 因子聚类 | `cluster_factors` | `evaluation/composite/clustering.py` |
| 并行枚举加权组合 | `run_enumeration` | `evaluation/composite/evaluation.py` |
| 端到端 CLI | `analysis-v2 factor compute composite` | `cli_commands/factor/_compute_cmds.py` |
| 表达式 CLI | `analysis-v2 factor compute expr` | `cli_commands/factor/_compute_cmds.py` |
| IC/ICIR 评估 | `Evaluator` | `evaluation/core.py` |

**本方案不需要新模块**。把现有能力用起来就行。

---

## 1. 正确的语法

使用现有表达式 DSL，**完整语法定义在 `factors/expression/`**。下表是核心子集：

### 1.1 标识符

- **常量**：`CLOSE` / `OPEN` / `HIGH` / `LOW` / `VOLUME` / `AMOUNT`（大小写不敏感）
- **因子名**：面板中所有列名（即任何已注册的因子或缓存里的列），**直接用名字引用**。例：`rsi_14`、`amount_ma_5`、`market_cap`
- **辅助列**：`VWAP`（成交额/成交量）、`returns`（pct_change）、`CAP`（市值）

### 1.2 函数分类

| 类别 | 函数 | 用途 |
|------|------|------|
| 时序滚动 | `SMA(s, w)`、`EMA(s, w)`、`STD(s, w)`、`ts_mean`/`ts_std`/`ts_zscore`/`ts_rank`/`ts_corr`/`ts_cov`/`ts_delta`/`ts_shift` | 因子在时间维度的变换 |
| 时序回归 | `ts_regression(y, x, w, rettype)` | y 对 x 滚动回归，rettype=0 残差 / 1 alpha / 2 beta |
| 残差化 | `vector_neut(y, x)` | y 在截面上对 x 做中性化 |
| 多列向量 | `vec_avg(*s)`、`vec_sum(*s)`、`vec_min(*s)`、`vec_max(*s)` | 多个因子同时聚合 |
| 截面 rank | `rank(s)` | 截面百分位排名 |
| 截面 zscore | `zscore(s)` | 截面标准化 |
| 分组中性 | `indneutralize(y, industry)`、`group_neutralize(y, group)` | 行业/分组中性化 |
| 分组排序 | `group_rank(s, group)` | 组内百分位排名 |
| 离散化 | `bucket(s, n)`、`quantile(s, q, w)`、`pasteurize(s)` | 因子离散化 |
| 比较/条件 | `where(cond, tv, fv)`、`between`、`if` | 条件组合 |
| 算术 | `+ - * / ** log sqrt exp sign abs clip sign_power` | 基本运算 |

**完整列表**：`factors/expression/functions.py` 77 个函数 + `phase2_ops.py` 24 个 phase2 函数。

### 1.3 合法表达式示例（合成新因子）

```python
# A. 残差化（去冗余）
"vector_neut(momentum_20, market_cap)"            # 扣市值后的动量
"vector_neut(quality_roe, industry)"              # 行业中性化的质量
"ts_regression(momentum_20, volatility_60, 252, rettype=0)"  # 时序回归残差

# B. 多窗口聚合
"vec_avg(rank(SMA(close, 5)), rank(SMA(close, 20)), rank(SMA(close, 60)))"
"rank(EMA(rsi_14, 5) - EMA(rsi_14, 20))"           # RSI 短期/长期差

# C. 截面统计
"group_rank(amount_ma_5, industry)"                # 行业内资金流排名
"rank(momentum_20) - rank(market_cap)"             # 动量 - 市值（残差近似）

# D. 因子收益动量（时序）
"ts_mean(returns, 20) * momentum_20"               # 短期波动率加权动量
"ts_zscore(momentum_20, 60)"                       # 60日时序 zscore

# E. 交互
"rank(roe_ttm) * rank(gross_profit_margin)"        # 质量双因子
"rank(momentum_20) * rank(amount_ma_5)"            # 动量 × 资金流
"where(rank(volatility_60) > 0.8, momentum_20, 0)" # 高波动时只留动量

# 复合：技术 + 基本面
"vec_avg(rank(momentum_20), rank(roe_ttm), rank(amount_ma_5)) - 0.5"
```

**AST 合法性**：所有表达式走 `is_safe()` 白名单验证（`factors/expression/evaluator.py`），只允许算术/比较/函数调用/属性访问，禁掉所有 import/lambda/循环/赋值。

### 1.4 因子引用解析

- **基础因子**（已写入 `data_cache/factors/{date}/factors.parquet` 的列）：表达式中直接用列名
- **新因子**（通过 `CompoundExpressionFactor` 注册）：注册后用名字引用
- **命名约定**：`{父因子}_{算子}_{窗口}`，如 `momentum_20_neut_cap`、`rsi_14_ma5`

---

## 2. 可探索的"有价值"组合模式

按经济含义分 7 类。**每类先列经济直觉，再给出可批量探索的语法模板**。

### 2.1 类别 1：正交化（去市值/行业残差）

**直觉**：扣除已知定价因子后，剩余的预测力更纯。

**模板**：
```
vector_neut(F, market_cap)                # 扣市值
vector_neut(F, industry)                  # 行业中性
vector_neut(F, vec_avg(rank(market_cap), rank(industry)))  # 双重中性
ts_regression(F, F_benchmark, 252, rettype=0)            # 时序扣基准
```

**典型应用**：扣市值动量、扣行业质量、扣波动率动量。

### 2.2 类别 2：多窗口聚合（短长周期信号聚合）

**直觉**：同一逻辑在 5/20/60 日的"投票"比单窗口更鲁棒。

**模板**：
```
vec_avg(rank(SMA(close, 5)), rank(SMA(close, 20)), rank(SMA(close, 60)))
ts_mean(F, 5) - ts_mean(F, 60)             # 短长差
vec_max(rank(rsi_5), rank(rsi_14), rank(rsi_30))   # 多周期 RSI 投票
```

**典型应用**：均线收敛度、MACD 截距、自适应动量。

### 2.3 类别 3：截面统计（横截面信息）

**直觉**：因子在截面上的分布特征（分散度/偏度/极端值）本身是信号。

**模板**：
```
group_rank(F, industry)                    # 行业内排名
group_zscore(F, industry)                  # 行业内 zscore
sign(F) * abs(F - group_mean(F, industry)) # 行业内偏离度
where(rank(abs(F - group_mean(F, industry))) > 0.95, sign(F), 0)  # 极端值
```

**典型应用**：行业内 alpha、行业动量轮动。

### 2.4 类别 4：时序双因子回归

**直觉**：用一阶因子解释二阶因子，残差是"新信号"。

**模板**：
```
ts_regression(y, x, 60, rettype=0)        # 滚动 60 日回归残差
ts_regression(y, x, 252, rettype=0)       # 年化
ts_corr(y, x, 60)                          # 滚动相关（信号本身）
```

**典型应用**：动量与波动率的 beta-neutral 残差、质量与价值的相关性。

### 2.5 类别 5：交互

**直觉**：两个低相关因子同时为极值时是强信号。

**模板**：
```
rank(F1) * rank(F2)                        # 同向极值
rank(F1) - rank(F2)                        # 差（等价于残差化）
sign(F1) == sign(F2)                       # 同号条件
where(rank(F1) > 0.7, rank(F2), 0)         # F1 极值时 F2 才有效
```

**典型应用**：低估值 × 高质量、动量 × 资金流、价值 × 反转。

### 2.6 类别 6：多因子投票（已有 `composite` 枚举）

**直觉**：把 N 个低相关因子用 IC/ICIR 加权平均（这是原 `composite` 模块的活儿）。

**模板**：不需要写表达式 — 用 CLI：
```bash
analysis-v2 factor compute composite --icir 0.1 --max-k 4
```
自动选独立因子 → 枚举 K 因子组合 → EW/ICIR/IR 加权 → 输出 score 排序。

### 2.7 类别 7：因子本身的时序统计

**直觉**：因子 IC 的稳定性 / 自相关 / 漂移都含有市场状态信息。

**模板**：
```
ts_zscore(F, 60)                           # 60日时序标准化
ts_rank(F, 252)                            # 因子在自身 252 日内的百分位
ts_mean(F, 5) - ts_mean(F, 60)             # 因子加速
sign(F) * ts_std(F, 60)                    # 不稳定反向加权重
```

---

### 2.8 类别 8：高阶时序统计量（2026-07-01 新增）

**直觉**：因子分布的 3/4 阶矩（偏度/峰度）和信噪比（IR）包含了因子水平本身没有的信息。偏度刻画尾部方向，峰度刻画极端值集中度，IR 刻画稳定性。

**模板**：
```
ts_ir({F}, 60)                            # 因子信息比率（均值/标准差），稳定性本身是信号
ts_skewness({F}, 20)                      # 因子偏度，尾部驱动信号
ts_kurtosis({F}, 20)                      # 因子峰度，肥尾风险信号
```

**典型应用**：动量因子的稳定性筛选（ts_ir），质量因子的尾部风险（skewness），波动率因子的极端值模式（kurtosis）。

### 2.9 类别 9：时序择时与极值信号（2026-07-02 新增）

**直觉**：因子在时间轴上的加速、拐点和极值位置本身是独立于因子截面水平的信号。ts_av_diff 测加速度，decay_linear 给近期更高权重。

**模板**：
```
decay_linear({F}, 20)                     # 线性衰减加权，近因效应
ts_av_diff({F}, 20)                       # 因子加速（F 与自身 20 日均值的差）
```

**典型应用**：动量衰减检测、因子惯性、趋势强度。

### 2.10 类别 10：非线性变换（2026-07-02 新增）

**直觉**：非线性变换可以改变因子的分布特征，产生与原始因子低相关的新信号。tanh 做有界压缩，sign_power 做极端值放大，clip 做稳健截断。

**模板**：
```
tanh(ts_zscore({F}, 20))                  # 双曲正切在 [-1, 1] 有界压缩（保留符号）
sigmoid({F})                              # sigmoid 在 [0, 1] 压缩
sign_power({F}, 2)                        # 保留符号的平方放大（vs 已有的立方去中心版本）
clip(ts_zscore({F}, 20), -3, 3)           # 截断极值后的 zscore
pasteurize({F})                           # 去极值后的因子
normalize({F})                            # L2 归一化
```

**典型应用**：去极值、分布调整、非线性映射。

### 2.11 类别 11：进阶残差化与协变结构（2026-07-02 新增）

**直觉**：简单的残差化（vector_neut 单截面回归）过于粗糙。更精细的变体用 ts_regression 扣市值趋势（而非截面水平）、用 group_vector_neut 做行业内扣市值、用 ts_cov 提取协变量级信息（区别于相关系数）。

**模板**：
```
ts_regression({F}, ts_mean(market_cap, 20), 60, 0)    # 扣市值趋势（时序，非截面）
group_vector_neut({F}, market_cap, industry)           # 行业内扣市值（比全市场更精确）
ts_cov({F}, returns, 20)                              # 滚动协方差（量级含信息）
autocorr({F}, 5)                                       # 因子自相关（持续性）
humpdecay({F}, 0.5)                                    # 驼峰衰减权重
```

**典型应用**：去冗余因子（组内扣市值）、因子持续性识别、因子与收益的协变。

---

## 3. 探索工作流

### 3.1 一键运行（按现有 CLI）

```bash
# 步骤 1：跑因子池评估（获取 IC/ICIR）—— 已有命令
analysis-v2 factor compute pool --start 2024-01-01 --end 2026-06-30

# 步骤 2a：枚举"加权组合"型新因子（自动聚类 + 并行）
analysis-v2 factor compute composite --icir 0.1 --corr 0.5 --max-k 4

# 步骤 2b：探索"操作型"新因子（残差、交互、聚合）
analysis-v2 factor compute expr compile "vector_neut(momentum_20, market_cap)"
analysis-v2 factor compute expr compute "vector_neut(momentum_20, market_cap)" \
    --symbol-pool HS300

# 步骤 3：注册有价值的合成因子（写入 FactorRegistry）
analysis-v2 factor compute api register \
    --name momentum_20_neut_cap \
    --expression "vector_neut(momentum_20, market_cap)" \
    --category compound

# 步骤 4：评估入库的合成因子
analysis-v2 factor compute series momentum_20_neut_cap
analysis-v2 factor eval qg momentum_20_neut_cap
```

**所有命令都是现有 CLI**。没有新代码。

### 3.2 批量探索的最小胶水（30-50 行的脚本）

如果手动跑太慢，可以写一个**纯脚本**（不是新模块）批量探索 2.1-2.5 类的表达式：

```python
# scripts/research/factor_synthesis_scan.py  ← 一键脚本，可丢弃
import itertools
from analysis_v2.factors.expression.evaluator import evaluate_panel_expression
from analysis_v2.evaluation.core import Evaluator

# 1. 选定高 IC 因子集
seed_factors = ['momentum_20', 'roe_ttm', 'amount_ma_5', 'volatility_60', ...]

# 2. 应用 7 类模板（按 2.1-2.5 给出的模板）
TEMPLATES = {
    'residualize_cap': lambda f: f"vector_neut({f}, market_cap)",
    'residualize_industry': lambda f: f"vector_neut({f}, industry)",
    'multi_window_rsi': "vec_avg(rank(rsi_5), rank(rsi_14), rank(rsi_30))",
    'interaction_value_momentum': "rank(momentum_20) * rank(value_pe)",
    # ...
}

# 3. 在 panel 上 evaluate
# 4. 跑 Evaluator 拿 IC/ICIR
# 5. 按阈值入库
```

**注意**：这个脚本不注册成新 CLI。它是一次性 scan 工具，丢在 `scripts/research/` 即可。**不进入主包**。

### 3.3 入库规则

合成因子入库（成为正式因子）需要满足：
1. `|IC| > 0.02`（评估期 >= 1 年）
2. `|ICIR| > 0.3`
3. `max_corr < 0.7`（与所有现有因子）
4. `n_stocks > 50`（覆盖率）

**评估**用现有 `Evaluator`，**入库**走 `FactorRegistry.register_expression` 或 `register_compound`。

---

## 4. 与现有系统的对接表

| 任务 | 复用什么 |
|------|---------|
| 表达式解析 | `factors/expression/parser.py` |
| 安全求值 | `factors/expression/evaluator.py:is_safe` |
| Panel 模式（截面计算） | `evaluate_panel_expression(panel, raw_columns={...})` |
| 跨因子引用 | `factors/compound.py:CompoundExpressionFactor` |
| 因子注册 | `FactorRegistry.register_expression` / `register_compound` |
| 加载历史因子 | `data_cache/factors/{date}/factors.parquet` |
| 聚类去重 | `evaluation/composite/clustering.py` |
| 加权组合枚举 | `evaluation/composite/evaluation.py:run_enumeration` |
| IC/ICIR 评估 | `evaluation/core.py:Evaluator` |
| Quality gate | `evaluation/quality_gate.py` |
| 综合评分 | `evaluation/scoring.py:FactorScorer` |
| CLI 入口 | `cli_commands/factor/_compute_cmds.py` |
| Backtest 接入 | `backtesting/multi_factor.py`（无需改动） |
| 因子存档 | `data_cache/factors/derived/`（按日期 parquet） |

**没有要新写的"基础设施"**。如果要写，只是 §3.2 那个 ~30 行的探索脚本。

---

## 5. 探索优先级

按"经济直觉强 / 实施成本低 / 入库率高"排序：

| 优先级 | 类别 | 理由 |
|--------|------|------|
| **P0** | 类别 6（`composite` 枚举） | 零成本，已就绪，输出结果质量高 |
| **P0** | 类别 1（扣市值/行业） | 经济直觉强，模板少，覆盖大多数低相关对 |
| **P1** | 类别 2（多窗口聚合） | 模板少，效果显著 |
| **P1** | 类别 5（交互） | 经济直觉清楚，需筛低相关对 |
| **P2** | 类别 4（时序回归） | 算力消耗略大，效果取决于 IC 时变性 |
| **P2** | 类别 3（截面统计） | 适合组合而非单因子 |
| **P3** | 类别 7（因子时序统计） | 信号最弱，仅作辅助 |

---

## 6. 风险与边界

1. **过拟合**：合成容易堆出在样本内表现好但实盘差的伪因子。**缓解**：用 4 年数据，前 3 年训练、后 1 年测试（已有 `evaluation/panel_utils` 的 train/test 切分能力）。
2. **多重比较**：1200 因子 x 12 模板 = 14400 候选，假阳性率极高。**缓解**：门槛从严（ICIR > 0.3），多窗口验证。
3. **依赖循环**：A 引用 B，B 引用 A。**缓解**：`compound.py:_check_dependency_cycles` 已实现。
4. **命名爆炸**：合成因子名容易长。**缓解**：用 `{父因子}_{算子}_{窗口}` 约定，限制组合深度 ≤ 2 阶。

---

## 7. 下一步

**先做一件小事验证**（半天内）：

1. 挑 20 个高 IC 因子
2. 用 2.1 的 4 个模板（扣市值/行业/双中性/时序扣基准）批量生成 80 个候选
3. 在 1 年数据上跑 Evaluator
4. 看入库率

如果入库率 > 10%，说明这个方向值得继续；否则收敛太快，方案不实用。

**真正动手前，方案先评审。**


---

## 8. 候选扩展模板（2026-07-02 新增）

> 现有 11 类模板涵盖 32 个 DSL 函数。DSL 共 162 个函数，以下 13 类新模板将覆盖范围扩展到 57 个，新增 25 个高价值函数。

### 8.1 类别 12：极值时机（Extreme Timing）

**直觉**：极值的时机和量级携带正交信息。ts_argmax/ts_argmin 给出 TIMING，与 HHV/ts_max 正交。

**新增函数**：ts_argmax, ts_argmin

**模板**：
```
ts_argmax(F, 60) / 60
(60 - ts_argmin(F, 60)) / 60
where(ts_argmax(F, 60) < 5, F, 0)
```

### 8.2 类别 13：条件门控（Conditional Gating）

**直觉**：用 CROSS/BETWEEN/EVERY 做条件门控，因子状态决定另一因子是否激活。

**新增函数**：CROSS, BETWEEN, EVERY, EXIST

**模板**：
```
CROSS(ts_zscore(volatility_60, 60), 1.5) * momentum_20
F1 * where(BETWEEN(ts_zscore(F2, 60), -1, 1), 1, 0)
EVERY(ts_zscore(F, 60) > 1, 5) * ts_zscore(F, 60)
```

### 8.3 类别 14：滚动因子间相依（Inter-Factor Dependence）

**直觉**：ts_corr(F1, F2, w) 捕获因子对的时变关系，与因子水平正交。

**新增用法**：ts_corr 的 F x F 用法，autocorr 加权

**模板**：
```
ts_corr(momentum_20, volatility_60, 60)
ts_corr(F, returns, 21)
autocorr(F, 5) * ts_zscore(F, 60)
```

### 8.4 类别 15：斜率加速度剖面（Slope Acceleration）

**直觉**：SLOPE 用 OLS 回归比 ts_av_diff 更稳健，变化速率与因子水平正交。

**新增函数**：SLOPE

**模板**：
```
SLOPE(rank(F), 20)
SLOPE(ts_zscore(F, 60), 10)
SLOPE(rank(F), 5) - SLOPE(rank(F), 20)
```

### 8.5 类别 16：动态自适应平滑（Adaptive Smoothing）

**直觉**：DMA 允许 alpha 随因子信噪比动态调整。

**新增函数**：DMA

**模板**：
```
DMA(F, abs(ts_corr(F, returns, 20)))
DMA(F, clip(1 / (1 + ts_std(F, 60)), 0.05, 0.5))
DMA(F, 0.5 * abs(autocorr(F, 5)))
```

### 8.6 类别 17：状态持续时间（State Persistence）

**直觉**：因子在极端区域停留的时间长度是置信度度量，与因子水平正交。

**新增函数**：BARSLASTCOUNT, BARSLAST, DAYS_FROM_LAST_CHANGE, LAST_DIFF_VALUE, COUNT

**模板**：
```
BARSLASTCOUNT(rank(F) > 0.8)
BARSLAST(CROSS(ts_zscore(F, 60), 0))
COUNT(ts_zscore(F, 60) > 1, 60) / 60
```


### 8.7 类别 18：区间位置归一化（Stochastic Position）

**直觉**：因子在其自身 N 日最高-最低区间的相对位置，本质是"因子本身的强弱状态量"。与 ts_zscore（矩估计，对离群值敏感）不同，区间位置天然绑定在 [0,1] 区间内，对 3-sigma 级别的极端值完全鲁棒。一个因子接近 60 日高点的经济含义天然强于"它在时序上偏离均值 X 个标准差"。

**新增函数**：HHV, LLV

**模板**：
```
(F - LLV(F, 60)) / (HHV(F, 60) - LLV(F, 60) + 0.001) - 0.5
(F - LLV(F, 20)) / (HHV(F, 20) - LLV(F, 20) + 0.001) - 0.5
where(HHV(F, 60) - LLV(F, 60) > ts_std(F, 60) * 3, (F - LLV(F, 60)) / (HHV(F, 60) - LLV(F, 60) + 0.001), 0)
```

### 8.8 类别 19：极值多因子聚合（Extremum Ensemble）

**直觉**：多因子组合时，min/avg/max 的经济含义完全不同。VEC_AVG 给出"共识"（所有因子均摊），而 VEC_MIN 给出"最悲观信号"（短板效应），VEC_MAX 给出"最乐观信号"（一票通过）。三者差异（max - min）本身是因子间"分歧度"的度量，与共识正交。

**新增函数**：VEC_MIN, VEC_MAX

**模板**：
```
VEC_MIN(rank(momentum_20), rank(quality_roe), rank(amount_ma_5))
VEC_MAX(rank(momentum_20), rank(quality_roe), rank(amount_ma_5))
VEC_MAX(rank(F1), rank(F2), rank(F3)) - VEC_MIN(rank(F1), rank(F2), rank(F3))
```

### 8.9 类别 20：方向性分解（Directional Decomposition）

**直觉**：因子变化的上升成分和下降成分往往有不对称的预测力——一个因子"在涨"和"在跌"传递不同的经济信号。UP(n) 和 DOWN(n) 将因子值分解为"上涨日"和"下跌日"分量，可以构造方向条件化的信号。

**新增函数**：UP, DOWN

**模板**：
```
F * UP(F, 1)                # 仅保留因子上涨日的值
F * DOWN(F, 1)              # 仅保留因子下跌日的值
ts_mean(UP(F, 1), 20) - ts_mean(DOWN(F, 1), 20)  # 净上涨日比率（[−1, 1]）
```

### 8.10 类别 21：分位数对齐（Quantile Alignment）

**直觉**：rank() 给出均匀分布 [0,1]，ts_zscore() 给出 N(0,1) 正态——两者都是固定形态。QUANTILE 允许任意分位数映射，比如只关注极端尾部、或对标某个目标分布做对齐。TS_QUANTILE 则是时序滚动分位数，作为动态阈值（类似布林带的下轨/上轨）。

**新增函数**：QUANTILE, TS_QUANTILE

**模板**：
```
QUANTILE(F, 0.9)                                    # 截面 90% 分位值（极端值定义）
TS_QUANTILE(F, 60, 0.1)                             # 时序滚动 10% 分位（下轨）
QUANTILE(F, 0.95) - QUANTILE(F, 0.05)               # 截面分位跨度（离群值鲁棒的离散度）
rank(F) - TS_QUANTILE(F, 252, 0.5)                   # 相对长期中位数的偏移
```


### 8.11 类别 22：泛化分组中性化（Group-Wise Neutralization）

**直觉**：INDNEUTRALIZE 只对行业分组做均值去除，但实际中还有大量有价值的分组方式——市值五分位组、波动率三分位组、自定义聚类标签等。GROUP_NEUTRALIZE 支持任意分组标签，解锁"组内相对强弱"型因子。

**新增函数**：GROUP_NEUTRALIZE

**模板**：
```
group_neutralize(F, size_quintile)              # 扣市值组均值（与 vector_neut 扣连续市值互补）
group_neutralize(F, vol_tercile)                # 扣波动率组均值（同一波动率水平内的相对信号）
group_neutralize(F, industry_sector)            # 等同 indneutralize（冗余，但语义更通用）
group_neutralize(F, cluster_label)              # 扣自定义聚类均值（如风格聚类、主题聚类）
```

### 8.12 类别 23：波动率标架位置（Volatility-Scaled Band Position）

**直觉**：C18 用 HHV/LLV（极值框架）度量因子的区间位置，但极值易受"陈旧极端值"污染（若 60 天前的一个极端值仍是最高点，HHV 不会更新）。BOLL_UPPER/MID/LOWER 用滚动均值 ± k×滚动标准差（矩框架），对分布变化更敏感、更自适应。两者的经济信息互补。

**新增函数**：BOLL_UPPER, BOLL_MID, BOLL_LOWER

**模板**：
```
(F - BOLL_MID(F, 20, 2)) / (BOLL_UPPER(F, 20, 2) - BOLL_LOWER(F, 20, 2) + 0.001)
BOLL_UPPER(F, 60, 2) - BOLL_LOWER(F, 60, 2)                # 带宽本身（波动率扩张/收缩信号）
where(F > BOLL_UPPER(F, 20, 2), 1, where(F < BOLL_LOWER(F, 20, 2), -1, 0))  # 突破信号
```

### 8.13 类别 24：乘法路径累积（Multiplicative Path Accumulation）

**直觉**：TS_MEAN（窗口平均）是加法累积，对"中等稳定的信号"和"短期爆发后归零的信号"给出相同的均值。TS_PRODUCT（窗口乘积）则能区分两者——持续中等正值产生健康累积，而一次零值会将累积拉至零。这捕获了"信号质量稳定性"这一独立维度。

**约束**：仅对非负值因子有意义（rank、概率、比率等）。对含负值的因子，乘积符号不定且数值不稳定。

**新增函数**：TS_PRODUCT

**模板**：
```
ts_product(rank(F), 20)                                 # 连续 20 日秩值的乘积（信号一致性）
ts_product(clip(ts_zscore(F, 60), 0, 3) + 1, 10)       # 正值偏移后的乘法累积
ts_product(ts_zscore(F, 60) > 0, 20)                    # 信号为正天数的乘积衰减（快速归零）
```
