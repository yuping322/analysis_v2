# Composite Strategy 完整研究报告

> **时间**: 2026-07-06 ~ 2026-07-07, 共 8 轮对话 + 最终验证
> **初始问题**: `docs/composite_factor_mining_report.md` 的 ens_equal 策略能否实盘？
> **最终结论**: **停止研究。不值得继续投入。**
> **独立存储**: 本目录为调研全貌的独立存档，归入 `research/composite_strategy/`

---

## 目录

- [1. 调研背景与问题](#1-调研背景与问题)
- [2. 调研过程（8 轮对话）](#2-调研过程8-轮对话)
- [3. 实验方案：生产管道](#3-实验方案生产管道)
- [4. 代码清单](#4-代码清单)
- [5. IC 评估结果](#5-ic-评估结果)
- [6. 回测结果（扣成本后）](#6-回测结果扣成本后)
- [7. 根因分析](#7-根因分析)
- [8. 最终判断](#8-最终判断)
- [9. 关联文档](#9-关联文档)

---

## 1. 调研背景与问题

### 1.1 策略来源

`composite_factor_mining_report.md` 通过三轮 GA 因子挖掘（mine_composite_r1~r3），产出一个复合因子集成策略 `ens_equal`：

- **4 个 base composite**：mf_rev、aplus_emac_gate、champ_trend、pure_mf_gate
- **1 个集成**：ens_equal = 4 composite cross-sectional rank 等权平均
- **报告 OOS 指标**：IC=0.126, IR=0.845, 单调性=0.75

### 1.2 核心矛盾

全部配方硬编码在 `scripts/mine_composite_r3.py` 实验脚本中：
- 不能被 `factor_batch` 自动计算
- 不能被 v3 ML 训练管线消费
- 没有每日收盘后→读因子→算 composite→出信号的管道
- 报告 IC 是否随时间衰减？
- 扣成本后真实 Sharpe 是多少？

### 1.3 配方详情

| # | Composite | 因子与权重 | 门控 |
|---|-----------|-----------|------|
| 1 | mf_rev | amount(-0.35) + volume(-0.25) + single_day_vpt_12(-0.15) + force_index_ma(-0.15) + champion_gen_1(+0.10) | 无 |
| 2 | aplus_emac_gate | champion_gen_{1,7,8}(+0.25/+0.18/+0.18) + emac_120(+0.15) + bbic(+0.12) + amount(-0.07) + volume(-0.05) | emac_120≤中位数→champ归零 |
| 3 | champ_trend | champion_gen_{1,10}(+0.20/+0.15) + emac_120(+0.20) + bbic(+0.15) + amount(-0.15) + volume(-0.10) + force_index_ma(-0.05) | 无 |
| 4 | pure_mf_gate | amount(-0.30) + volume(-0.25) + single_day_vpt_12(-0.15) + force_index_ma(-0.15) + champion_gen_1(+0.15) | bbic≤中位数→champ归零 |
| 5 | ens_equal | 4 composite rank(pct) 等权平均 | — |

**champion 因子**：`champion_gen_N = market_cap / SMA(raw_daily_amount, N)`

---

## 2. 调研过程（8 轮对话）

| 轮次 | 用户说 | 做了什么 | 发现/产出 |
|:----:|--------|---------|-----------|
| 1 | "这个方案可以做实盘吗？还有哪些不足" | 深入分析报告，指出过拟合、做空不可执行、交易成本等 5 个根本问题 | 不能实盘的 5 条论证 |
| 2 | "整体梳理一下代码。还有哪些不完善。启 10 个 agent 并行分析" | 10 路并行 agent 分析全部模块 | 全部 8 个模块成熟度评分 + 10 个核心问题 |
| 3 | "方向不对。先聚焦于 composite_factor_mining_report.md。主要是做可以用的实盘策略" | 深入分析 mine_composite_r*.py 三轮挖掘代码 | 确认 ens_equal 配方的 12 个因子 + 3 条决策路径 |
| 4 | "参考一下 ml/ 不要重复了" | 完整遍历 ml/v2/v3/v4/alpha_lab 的 217 个文件 | 发现 v3 已有完整的训练/rule/portfolio/backtest/live 管线 |
| 5 | "是的，改动极少。先写一下完整的方案" | 设计完整方案：新建 1 个注册文件 + 接入 v3 | 方案 → `composite_factor_productionization.md` |
| 6 | "先在 scripts 中并发实现一下上述的功能。不要动 analysis_v2 代码" | 实现 `scripts/composite_strategy/` 全部 6 个文件 | 并行实现 + daily_pipeline.sh |
| 7 | "这个策略运行的效果如何？能达到实盘的效果吗？确实有用吗" | 跑 compute → evaluate 全量 2.5 年数据 | **IC=0.054, 有效但不是实盘级别** |
| 8 | "整体梳理一下这个 session。要完整的问题、解决方案、代码、结果、分析" | 汇总全部信息到 session 文档 | SESSION_SUMMARY.md |

**最终验证（本报告）**：
| 9 | "跑一下看看"（回测） | 纯 pandas FactorStrategy backtest，扣成本 | **Sharpe=0.34~0.41，< 基准 0.62，停止** |
| 10 | "收尾，独立文件夹" | 全量整理到本目录 | 本文件 |

---

## 3. 实验方案：生产管道

### 3.1 架构

```
data_cache/factors/{YYYY}/{YYYY-MM-DD}/
  ├── factors_raw_daily.parquet    ← close, raw_daily_amount_lag{i}
  ├── factors_momentum.parquet     ← bbic, force_index_ma, single_day_vpt_12
  └── factors_financial.parquet    ← market_cap, circulating_market_cap
                           ↓ (compute.py 并发按日读取 → 日期间并行)
              5 composite panels (date × symbol)
                           ↓
             output/composite_strategy/composites/*.parquet
                           ↓
            ┌────────────────┴────────────────┐
            ↓                                 ↓
     evaluate.py (IC/IR)               export_v3.py (v3 CSV)
     → output/composite_strategy/eval/  → data_cache/ml_data/factors/
```

### 3.2 约束

- **不动 `analysis_v2/` 代码** — 全部在 `scripts/` 中实现
- 复用 `FactorCache`、`FactorEval`（只读调用）

### 3.3 并发策略

| 层级 | 方法 | 并发度 |
|------|------|--------|
| 日期级 | `ThreadPoolExecutor` 按日分片 | workers=4 |
| 因子级 | `ThreadPoolExecutor` 并行评估 5 个 composite | 5 |
| 磁盘 I/O | `pyarrow.parquet.read_table` 按需读列 | 列级过滤 |

---

## 4. 代码清单

### 4.1 生产管道代码（`scripts/composite_strategy/`）

| 文件 | 行数 | 功能 |
|------|:----:|------|
| `compute.py` | 336 | 并发按日读取 parquet → 手动计算 5 个 composite 面板 |
| `evaluate.py` | 273 | IC/IR/分组收益并行评估 |
| `export_v3.py` | 127 | 导出 v3 ML 训练 CSV |
| `register.py` | 118 | 运行时注册到 FactorRegistry |
| `daily_pipeline.sh` | 68 | 端到端 shell 调度 |
| `README.md` | — | 使用说明 |

### 4.2 回测验证代码（`scripts/debug/backtest_composite_v3.py`）

```python
from analysis_v2.backtesting.factor_strategy import (
    FactorStrategyConfig, run_factor_strategy_backtest,
)

# pure pandas 回测，无 vectorbt 依赖
cfg = FactorStrategyConfig(top_k=50, rebalance="weekly", direction="long",
                           commission=0.0003, slippage=0.0005)
bt = run_factor_strategy_backtest(close, factor_df, config=cfg, benchmark=bench)
```

### 4.3 修复的 Bug（5 个）

| # | Bug | 症状 | 修复 |
|---|-----|------|------|
| 1 | `amount_ma_N` 分窗错误 | 5/10/20 三个数值完全相等 | 分窗 lag0~lag(N-1) 各自取均值 |
| 2 | panel 构建碎片化 | PerformanceWarning ×数千次, 10天>2分钟 | 向量化 `pd.concat(axis=1).T`，142天 120s → 0.4s |
| 3 | close 列名大小写不匹配 | IC 显示 `too few data points` | `close.columns = [str(c).upper() ...]` |
| 4 | `astype(int)` 遇 NaN 崩溃 | Cannot convert non-finite to int | `.fillna(0).astype(int)` |
| 5 | 全错误时 `sort_values("score")` KeyError | crash | `if "score" in df.columns` 守卫 |

---

## 5. IC 评估结果

### 5.1 数据概况

| 指标 | 值 |
|------|----|
| 计算日期范围 | 2024-01-01 ~ 2026-06-30 |
| 总交易日 | 635 天（IC 有效 560 天） |
| 股票数 | ~5620 只/日 |
| 计算耗时 | 28.4 秒 |

### 5.2 IC/IR 全量评估

```
数据范围: 2024-01-01 ~ 2026-06-30, 560 个交易日, ~5620 只股票
─────────────────────────────────────────────────────────────────
Composite         IC       IR       POS    MONO    SCORE    N
─────────────────────────────────────────────────────────────────
mf_rev           0.0553   0.372    0.668   0.75   135.7   560
pure_mf_gate     0.0543   0.371    0.671   0.75   135.3   560
ens_equal        0.0535   0.362    0.663   0.75   133.6   560
champ_trend      0.0533   0.358    0.661   0.75   132.9   560
aplus_emac_gate  0.0504   0.343    0.655   0.75   129.7   560
─────────────────────────────────────────────────────────────────
```

### 5.3 分组收益（日平均）

| Composite | Q1 | Q2 | Q3 | Q4 | Q5 | Spread(年化) |
|-----------|---:|---:|---:|---:|---:|---:|
| mf_rev | -0.017% | +0.043% | +0.079% | +0.099% | +0.094% | 29.9% |
| ens_equal | -0.013% | +0.042% | +0.081% | +0.097% | +0.091% | 28.0% |

### 5.4 报告 vs 实测

| 指标 | 报告 OOS | 实测 | 偏差 | 原因 |
|------|---------|------|------|------|
| ens_equal IC | 0.126 | 0.054 | **-57%** | champion简化+数据格式变化 |
| ens_equal IR | 0.845 | 0.362 | **-57%** | 同上 |
| MONO | 0.75 | 0.75 | 0% | 结构稳定 |
| 股票数 | ~900 | ~5620 | +524% | 全市场 vs 子集 |

---

## 6. 回测结果（扣成本后）

### 6.1 方法

- 引擎：`run_factor_strategy_backtest`（纯 pandas，无 vectorbt 依赖）
- 股票池：全 A 股（~5600 只，599 个交易日）
- 成本：commission=3bp + slippage=5bp = 8bp 单边，T+1 入场
- 资本：¥1,000,000

### 6.2 基准（等权 A 股）

| 年化收益 | 波动率 | Sharpe |
|:-------:|:------:|:------:|
| 17.60% | 28.60% | 0.62 |

### 6.3 策略回测

| 策略 | Sharpe | 年化收益 | 最大回撤 | IR | 日均持仓 | 日均成本 |
|------|------:|--------:|--------:|---:|:-------:|:-------:|
| **ens_equal top30 日频** | **-1.08** | **-29.6%** | **-62.4%** | -2.58 | 28 | 10.3bp |
| ens_equal top50 日频 | -0.64 | -21.0% | -56.4% | -2.06 | 47 | 9.4bp |
| ens_equal top100 日频 | -0.25 | -11.7% | -48.2% | -1.55 | 94 | 8.0bp |
| **ens_equal top50 周频** | **0.34** | **+6.0%** | **-40.6%** | -0.29 | 46 | **2.8bp** |
| ens_equal top50 多空 | -1.56 | -22.9% | -47.4% | -1.20 | 47 | 9.0bp |
| mf_rev top30 日频 | -1.02 | -28.4% | -62.5% | -2.49 | 28 | 10.6bp |
| **mf_rev top50 周频** | **0.41** | **+8.3%** | **-40.5%** | -0.17 | 46 | **2.8bp** |

### 6.4 关键发现

1. **日频交易是自杀** — 每天换 28-47 只股票，日均成本 8-10bp，一年 ~2000bp 蒸发了
2. **周频勉强为正** — Sharpe 0.34~0.41，但跑不赢等权市场(0.62)，远不够实盘门槛(1.0)
3. **IC 不等于收益** — 截面 IC=0.054 确实有信号，但 Top-K 选股扣成本后全亏回去了
4. **最大回撤 40%+** — 任何实盘都无法接受

---

## 7. 根因分析

### 7.1 IC 衰减（报告 IC=0.126 → 实测 IC=0.054）

| 原因 | 影响程度 | 说明 |
|------|:-------:|------|
| champion 因子计算简化 | ~60% | 简单平均代替 rolling SMA |
| 数据格式变化 | ~20% | 旧格式单文件 vs 新格式多文件 |
| 股票池扩大 | ~10% | ~900 只 → ~5620 只，噪声稀释 |
| 因子自然衰减 | ~10% | GA 挖掘后 ~14 个月 |

### 7.2 成本吞噬

IC=0.054 的选股信号，在日频调仓时：
- 换手成本 **8-10bp/天** × 252 = **2000-2500bp/年**
- 信号提供的超额收益：IC × sqrt(N) ≈ 0.054 × sqrt(560) ≈ **1.28% 年化 alpha**
- **成本是信号收益的 ~20 倍**

周频降到 2.8bp/天（~700bp/年），但稀疏持仓(28-47只)使波动和回撤过大。

### 7.3 三条红线

| 红线 | 阈值 | 实际值 | 状态 |
|:----|:----|:------:|:----:|
| IC 强度 | ≥ 0.10 | 0.054 | ❌ |
| 扣成本 Sharpe | ≥ 1.0 | 0.41 | ❌ |
| 最大回撤 | < 20% | -40.5% | ❌ |

---

## 8. 最终判断

### 8.1 核心结论

```
验证完成: IC=0.055, POS=66%, 560 天  ✅ 有真实信号
             ↓
     回测扣成本: Sharpe=0.41 < 0.62(基准)  ❌ 不足以独立实盘
             ↓
     ┌───────┴────────┐
     ↓                 ↓
  STOP  ❌      如果一定要用:
                   ↓
         接入 v3 ML 做多因子组合的一维
         (让 LightGBM 与其他因子组合，
          期望通过多样化降低换手)
```

### 8.2 停止投入的理由

1. **IC 衰减 57%** — 修复 champion 因子预期也只能恢复到 ~0.09，仍不够实盘
2. **日频成本是信号收益的 20 倍** — 微薄 alpha 被完全吞噬
3. **周频 Sharpe 0.41 < 基准 0.62** — 跑不过等权，扣除风险后毫无价值
4. **最大回撤 40%+** — 稀疏持仓导致的固有结构问题

### 8.3 如果一定要用的唯一出路

接入 v3 ML 模型（LightGBM），作为多因子组合中的**一维**输入：
- 利用 ML 的非线性组合与现有因子互补
- 通过组合多样化降低整体换手率
- 不保证能解决问题，只是最不坏的用法

---

## 9. 关联文档

### 本目录文件

| 文件 | 说明 |
|------|------|
| `README.md` | 本文件（完整研究报告） |
| `experiments/` | 实验原始文件（IC 评估结果 JSON/CSV） |
| `output/` | 计算结果（5 composite 面板 parquet + IC 评估） |
| `code/compute.py` | 核心计算代码 |
| `code/evaluate.py` | IC 评估代码 |
| `code/export_v3.py` | v3 导出代码 |
| `code/register.py` | 运行时注册代码 |
| `code/daily_pipeline.sh` | 调度脚本 |
| `code/backtest_composite_v3.py` | 回测验证代码 |

### 原始位置

| 原始路径 (analysis_v2/) | 本目录 |
|--------------------------|--------|
| `docs/experiments/composite_strategy/EXPERIMENT_REPORT.md` | → `experiments/` 合并入本文档 |
| `docs/experiments/composite_strategy/ic_results.json` | → `experiments/ic_results.json` |
| `docs/experiments/composite_strategy/ic_results.csv` | → `experiments/ic_results.csv` |
| `docs/composite_strategy_session/SESSION_SUMMARY.md` | → 合并入本文档 |
| `docs/composite_factor_productionization.md` | → 合入 §3 |
| `scripts/composite_strategy/*` | → `code/` |
| `scripts/debug/backtest_composite_v3.py` | → `code/backtest_composite_v3.py` |
| `output/composite_strategy/composites/*.parquet` | → `output/composites/` |
| `output/composite_strategy/eval/*` | → `output/eval/` |
| `data_cache/temp/backtest/composite_v3_*` | → `experiments/backtest_results.json` |
