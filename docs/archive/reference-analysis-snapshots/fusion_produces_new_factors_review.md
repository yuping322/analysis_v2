# 调研补充：融合方案的正确性与系统集成设计
> **状态**: 活跃 | **类别**: 分析报告 | **更新**: 2026-07-02

> 对 `fusion_produces_new_factors.md` 的独立验证
> 基于代码库实际代码 + 数据跑出的定量分析

---

## 1. 方案正确性评估

### 1.1 核心论点：正确

**"融合能产生新因子"** — 正确。理论推导（命题 2.1）是标准的线性代数结论：两个 IC 差异的因子必然能通过线性组合产生新 IC 曲面。

### 1.2 12 种算子分类：正确

A（正交化）、B（多窗口聚合）、C（截面统计）、D（因子收益）、E（交互）覆盖了从去冗余到构建新信号的主流手段。唯一可讨论的是 D 类（因子收益动量）在实践中信号弱于其他类，但逻辑上没问题。

### 1.3 评估门槛：合理

| 门槛 | 评价 |
|------|------|
| \|ic_mean\| > 0.02 | 合理，太松则噪声入库 |
| \|icir\| > 0.3 | 合理，对应 t-stat ≈ 1.96（4 年数据） |
| max_corr < 0.7 | 合理，确保新因子有独特信息 |
| ic_win_rate > 0.55 | 合理，避免"偶尔准"的伪因子 |

### 1.4 防过拟合设计：正确

只用线性模型（无非线性自由参数）+ 多窗口验证（6/12/24m）是有效的。

---

## 2. 验证性分析（基于实际数据跑出的定量结果）

### 2.1 当前因子库规模

| 指标 | 数值 |
|------|------|
| 数据中的因子列 | **1410 个** |
| 覆盖率 >= 20% 的因子 | **1202 个** |
| 覆盖率 >= 50% 的因子 | ~1100 个 |
| 覆盖率 100% 的因子 | 635 个 |

> 报告说"200+ 基础因子"严重低估。实际有 **~1200 个可用因子**。

### 2.2 因子冗余度（500 因子抽样的 Spearman 相关分析）

```
|corr| < 0.10:  40.9%   ← 完全不相关
|corr| 0.1-0.3: 35.0%   ← 弱相关
|corr| 0.3-0.7: 12.1%   ← 中等相关
|corr| 0.7-0.85: 1.1%   ← 高相关
|corr| > 0.85:  10.9%   ← 近乎重复

平均 |corr|: 0.2485
中位数 |corr|: 0.1380
```

**关键结论**：因子库整体是比较正交的（中位数相关仅 0.14），但有 ~11% 的因子对几乎重复（|corr| > 0.85），主要是命名变体（`ema_10` vs `EMA10`、`growth` vs `inc_revenue_yoy` vs `SGI`）。

### 2.3 有效独立因子估计

用贪心去冗余（剔除 |corr| > 0.85 的因子，保留覆盖率最高者）：

```
原始因子 (>20% coverage): 1202 个
去冗余后独立因子:         340 个
冗余率:                    71.7%
去冗余后平均 |corr|:      0.094  ← 高度正交
```

**去重后的 340 个因子之间的平均相关仅 0.094**，说明这些因子已经高度正交化。

### 2.4 同家族内相关性

| 家族 | 因子数 | 族内平均 |corr| | 同族 >0.7 比例 |
|------|--------|---------|-------------|
| risk | 13 | 0.596 | 40% | ← 风险因子冗余最高 |
| technical | 16 | 0.392 | 28% |
| pershare | 12 | 0.410 | 14% |
| basics | 29 | 0.367 | 18% |
| momentum | 32 | 0.362 | 21% |
| growth | 8 | 0.365 | 11% |
| emotion | 28 | 0.313 | 17% |
| style | 17 | 0.274 | 4% | ← 风格因子最正交 |
| quality | 58 | 0.213 | 5% | ← 质量因子最正交 |

### 2.5 对融合方案的影响

**好消息**：去重后 340 个独立因子，平均相关 0.094 → 任取两个做残差化或交互，都有大量"未重叠的信息"可以提取。

**坏消息**：基础因子本身已经比较正交了 → 一阶派生因子（残差化、交互）的增量 IC 会比预期小。配对中只有 ~12% 是 |corr| > 0.3 的，残差化收益最大的是这些中度相关对。

**修正后的预期**：

```
Round 1（340 个独立因子）:
  340 因子 x 12 算子 = 4080 候选
  通过 IC > 0.02 + ICIR > 0.3 + max_corr < 0.7: 
  保守估计 20-40 个入库（不是报告中的 50-80 个）
  
Round 2:
  增量 < 10 个（因基础因子已经很正交，二阶叠加收益递减更快）
```

---

## 3. 原报告的问题

### 3.1 引用的组件不存在

原报告在 `/Users/fengzhi/Downloads/git/webcli` 仓库中写成，引用了：

| 报告引用 | 在当前系统中 |
|----------|------------|
| `WeakFactorPortfolio` | 不存在 |
| `run_iteration` | 不存在 |
| `strategy_template` | 不存在 |
| `factor_search` | 不存在 |

**"与现有系统集成"的方案需要重新设计。**

### 3.2 因子数量偏差

报告说"200+ 基础因子"，实际有 **1202 个**（覆盖率 > 20%），去冗余后仍有 **340 个独立因子**。

### 3.3 N 阶迭代预期偏高

报告预测 Round 2 还能产生 30-50 个。由于基础因子平均相关仅 0.094，二阶派生收益递减更快。

### 3.4 被忽略的一个机会

报告忽略了**截面时序混合**：当前 1202 个因子中很多是技术因子（momentum/volume），这些因子的**时序 IC 波动**本身可以作为新特征（因子 IC 的自相关等）——这比单纯做截面融合可能产生更高信噪比的信号。

---

## 4. 与当前系统的集成方案（可执行版）

### 4.1 架构图

```
┌──────────────────────────────────────────────────────┐
│  CLI: analysis-v2 factor fusion [run|list|eval]      │
├──────────────────────────────────────────────────────┤
│                                                      │
│  factors/fusion_ops.py        ← 12 个纯函数算子     │
│  factors/fusion_pipeline.py   ← 调度 + 筛选 + 入库   │
│                                                      │
├─────────── 复 用 现 有 基 础 设 施 ──────────────────┤
│                                                      │
│  factor_batch/                                        │
│  ├── batch_engine.py     ← _BatchCollector 延迟 concat│
│  ├── panel_store.py      ← Parquet 读写              │
│  └── panel_utils.py      ← panel 操作                │
│                                                      │
│  evaluation/                                          │
│  ├── core.py → Evaluator ← IC/ICIR/IC 时序           │
│  ├── scoring.py → FactorScorer ← 综合评分            │
│  └── quality_gate.py    ← 质量门（已含 IC 计算）     │
│                                                      │
│  core/config.py → FACTOR_CACHE_DIR ← 路径常量        │
│                                                      │
├─────────── 消 费 端 ─────────────────────────────────┤
│                                                      │
│  backtesting/multi_factor.py  ← IC_IR 加权组合回测   │
│  mining/genetic.py            ← 遗传算法的因子池     │
│  mining/weekly_pipeline.py    ← 周度流水线           │
│  cli_commands/pool.py         ← 因子池查询           │
└──────────────────────────────────────────────────────┘
```

### 4.2 新增文件

#### `analysis_v2/factors/fusion_ops.py` — 纯函数算子

```python
# 每个算子签名: (A: pd.Series, ...) -> pd.Series
# 输入/输出均是 MultiIndex (date, symbol) 格式

def residualize(A, B):              # A - cov(A,B)/var(B) * B
def cs_demean(A):                   # A - groupby(date).mean()
def multi_window_mean(A, windows):  # (A_5d + A_20d + A_60d) / 3
def window_slope(A, short, long):   # (A_long - A_short) / (long-short)
def interaction(A, B):              # rank(A) * rank(B)
def cs_dispersion(A):               # groupby(date).std()
def cs_skewness(A):                 # groupby(date).skew()
def cs_quantile(A, q):              # groupby(date).quantile(q)
def factor_momentum(A, ret):        # rolling(20).mean() of A_daily_returns
def factor_vol(A, ret):             # rolling(60).std() of A_daily_returns
def conditional(A, B, threshold):   # A * (B > threshold)
def multi_window_ic_weight(A, ret, windows):  # sum(w_t * A_t)
```

#### `analysis_v2/factors/fusion_pipeline.py` — 调度流水线

```python
class FusionPipeline:
    def generate(independent_factors: list[str],
                 returns_panel: pd.DataFrame,
                 ops: list[str] = ALL_OPS) -> pd.DataFrame
        # 1. 对每对 (factor, op) 生成候选，用 joblib.Parallel
        # 2. 返回候选 DataFrame（MultiIndex）

    def filter(candidates: pd.DataFrame,
               returns: pd.DataFrame,
               ic_threshold=0.02,
               icir_threshold=0.3,
               max_corr=0.7) -> pd.DataFrame
        # 1. 调用 Evaluator.evaluate_batch() 批量评估
        # 2. 按门槛筛选
        # 3. 与现有因子库去重（max_corr < 0.7）

    def update_pool(new_factors: pd.DataFrame,
                    meta: dict) -> None
        # 写入 FACTOR_CACHE_DIR / "derived_factors.parquet"
        # 记录元数据：父因子、算子、入库日期、IC/ICIR
```

### 4.3 评估体系复用

不重新实现评估逻辑。直接使用：

```python
from analysis_v2.evaluation.core import Evaluator
from analysis_v2.evaluation.panel_utils import (
    build_factor_panel, build_returns_panel,
)

evaluator = Evaluator()
panel = build_factor_panel(candidate, close_panel)
returns = build_returns_panel(close_panel, periods=[5, 10, 21])
result = evaluator.evaluate(panel, returns, factor_name="resid_ABC")
```

### 4.4 入库格式

```
data_cache/factors/derived/
├── meta.json              # 映射：派生因子名 -> {parent, operator, date, ic, icir}
└── 2026-01-06.parquet     # 与基础因子同一格式（date, symbol, col1, col2, ...）
```

### 4.5 CLI 接口

基于现有的 `cli_commands/factor/` 扩展：

```bash
analysis-v2 factor fusion run                           # 跑一轮融合
analysis-v2 factor fusion run --ops residualize,interaction  # 指定算子
analysis-v2 factor fusion list                          # 列出全部派生因子
analysis-v2 factor fusion eval <factor_name>            # 评估单个派生因子
analysis-v2 factor fusion status                        # 查看融合流水线状态
```

### 4.6 是否需要修改现有代码

| 文件 | 是否需要修改 | 修改内容 |
|------|------------|---------|
| `factors/__init__.py` | 是 | 注册 `FusionPipeline` |
| `cli_commands/factor/` | 是 | 新增 `fusion` 子命令 |
| `backtesting/multi_factor.py` | 否 | 只扩展因子池输入 |
| `mining/genetic.py` | 否 | 只扩展候选因子空间 |
| `evaluation/core.py` | 否 | 完全复用 |
| `factor_batch/panel_store.py` | 否 | 完全复用 |

---

## 5. 工期估算

| 阶段 | 内容 | 工期 |
|------|------|------|
| P0 | `fusion_ops.py` — 12 个算子实现 + 单元测试 | 0.5 天 |
| P1 | `fusion_pipeline.py` — 调度 + 筛选 + 入库 | 1 天 |
| P2 | CLI 集成 + 配置 | 0.5 天 |
| P3 | 验证运行（1 轮 340 x 12 候选） | 0.5 天 |
| **合计** | | **2.5-3 天** |

> 比原报告的 5-8 天少，因为 evaluation 和 factor_batch 层完全复用，不需要重写。

---

## 6. 可行性总结

### 可以做的（推荐）

1. **残差化**（Residualization）— 对中高度相关对（|corr| 0.3-0.7，约 12%），提取正交分量
2. **跨窗口聚合** — 同一因子不同周期（EMA_5 + EMA_20 + EMA_60）的加权组合
3. **截面离散度** — 因子分化程度本身是有效的市场状态信号
4. **简单交互** — 低相关因子对（|corr| < 0.3，占 ~76%）的 rank 乘积

### 需要谨慎的

1. **N 阶迭代** — 预期要调低：Round 1 预计 20-40 个入库，Round 2 可能只有个位数
2. **D 类因子收益动量** — 信号最弱，优先级放最后
3. **条件因子** — 参数 `threshold` 需要滚动优化，过拟合风险较高

### 不做也能受益的

光是对现有 1202 个因子做**去冗余聚类**（reduce 1202 → 340 独立因子），就已经能提升回测效率——减少组合搜索空间，降低多重比较惩罚。

---

## 7. 下一步行动

如果需要推进实施，建议：

1. **先跑一个轻量验证** — 选 30 个高 IC 独立因子，跑残差化和交互 2 个算子，约 900 个候选，看 IC 分布
2. **看入库率** — 如果首批 900 候选中有 5+ 个通过 IC > 0.02 + ICIR > 0.3 → 全量推进
3. **决定是否在 340 个独立因子上跑**（推荐）还是全量 1202 个（算力够就全量）

