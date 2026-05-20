# v3 天级策略研究框架 - 使用指南

> Status: living

## 概述

v3 是一个**天级（Daily）策略研究框架**，与 v2 完全解耦，采用 ML + Rule 一体化架构。

- **ML 模块**：负责收益排序和打分
- **Rule 模块**：负责排雷与约束（可交易性、风险控制）
- **Portfolio 模块**：权重优化与组合构建
- **Backtest 模块**：天级回测引擎

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 运行测试

```bash
python3 -m pytest v3/tests/test_daily_pipeline.py -v
```

### 3. 使用示例

```python
import pandas as pd
from v3.pipelines.run_research_daily import run_research_daily

# 准备数据（必须包含以下字段）
df = pd.DataFrame({
    'trade_date': [...],
    'instrument': [...],
    'close': [...],
    'volume': [...],
    'is_suspended': [...],
    'is_st': [...],
    'risk_flag': [...],
    'future_return_1d': [...],
    'feat_mom': [...],  # 特征1
    'feat_quality': [...]  # 特征2
})

# 运行研究流程
result = run_research_daily(
    df=df,
    feature_cols=['feat_mom', 'feat_quality']
)

# 查看结果
print(result['performance'])
print(result['rule_report'])
```

## 数据要求

### 必需字段

| 字段 | 类型 | 说明 |
|------|------|------|
| `trade_date` | str/date | 交易日期 |
| `instrument` | str | 股票代码 |
| `close` | float | 收盘价 |
| `volume` | float | 成交量 |
| `is_suspended` | int | 是否停牌 (0/1) |
| `is_st` | int | 是否ST (0/1) |
| `risk_flag` | int | 风险标记 (0/1) |
| `future_return_1d` | float | 未来1日收益率 |

### 特征字段

除必需字段外，需要提供至少一个特征字段用于 ML 打分。

## 配置参数

可以通过 `DailyConfig` 自定义配置：

```python
from v3.common.config import DailyConfig

config = DailyConfig(
    execution_lag_days=1,           # 执行延迟天数
    rebalance_frequency='daily',    # 调仓频率
    min_holding_days=3,             # 最小持有天数
    turnover_cap_daily=0.2,         # 日换手上限
    transaction_cost_bps=8.0,       # 交易成本（基点）
    max_position_weight=0.05,       # 单票最大权重
    top_k=50,                       # 选股数量
    rule_budget_max_block_rate=0.35 # 规则拦截率上限
)

result = run_research_daily(df, feature_cols=['feat1', 'feat2'], config=config)
```

## 输出结果

`run_research_daily` 返回一个字典，包含：

- `config`: 使用的配置参数
- `score`: ML 打分结果（包含 ml_score 和 score_rank）
- `rule`: 规则过滤结果（包含 pass_flag 和 reject_reason）
- `weights`: 组合权重
- `performance`: 回测表现（包含 gross_return、turnover、cost、net_return）
- `rule_report`: 规则诊断报告（包含拦截率、alpha 损耗等）

## 目录结构

```
v3/
├── common/          # 通用工具（配置、日历、IO、schema）
├── ml/              # ML 模块（模型推理、打分）
├── rules/           # 规则模块（可交易性、风险、约束、诊断）
├── portfolio/       # 组合构建（优化器）
├── backtest/        # 回测引擎（天级回测、交易成本）
├── pipelines/       # 端到端流程
└── tests/           # 测试
```

## 核心设计原则

1. **目录级隔离**：v3 不依赖 v2，完全独立
2. **契约先行**：模块间通过标准化数据格式交互
3. **可复现**：同参数、同输入可重复产出相同结果
4. **职责分离**：ML 只做排序，Rule 只做过滤和约束
5. **防止规则反客为主**：对规则强度做预算和监控

## 下一步开发

根据设计文档 `DESIGN_DAILY_STRATEGY.md`，以下模块尚未完整实现：

### 待实现模块

1. **data/** - 数据摄取与质量检查
   - `ingest_daily.py` - 从 OSS 抓取原始日频数据
   - `build_base_panel.py` - 标准化成研究底表
   - `quality_checks.py` - 数据质量校验

2. **factors/** - 因子工程
   - `factor_registry.py` - 因子注册
   - `price_volume_factors.py` - 价量因子
   - `fundamental_factors.py` - 基本面因子
   - `factor_postprocess.py` - 去极值/标准化/中性化

3. **ml/** - ML 训练
   - `label_builder.py` - 天级标签构建
   - `feature_store.py` - 训练/推理特征读取
   - `model_training.py` - 训练与验证

4. **signals/** - 信号处理
   - `signal_builder.py` - 因子/特征→ML打分→候选信号
   - `signal_filter.py` - Rule过滤

5. **portfolio/** - 组合优化增强
   - `rebalance.py` - 日频调仓计划
   - `risk_model_proxy.py` - 简化风险暴露控制

6. **backtest/** - 回测增强
   - `corporate_action.py` - 分红送转、停复牌处理

7. **evaluation/** - 评估体系
   - `metrics_daily.py` - 天级指标
   - `attribution.py` - 归因分析
   - `stability.py` - 稳定性验证
   - `report_daily.py` - 报告生成

8. **pipelines/** - 完整流程
   - `run_backtest_daily.py` - 回测流程

## 已知问题

### 1. 换手率计算不准确

**位置**: `v3/backtest/engine_daily.py`

```python
gross["turnover"] = gross["gross_return"].diff().abs().fillna(0.0)  # MVP 近似
```

**问题**: 当前使用收益率差值的绝对值作为换手率的近似，这是不准确的。

**正确做法**: 应该计算相邻两期持仓权重的变化：

```python
# 需要追踪每期的持仓权重
turnover = weights.groupby('trade_date').apply(
    lambda x: calculate_turnover(x, prev_weights)
)
```

### 2. ML 模型过于简化

**位置**: `v3/ml/model_inference.py`

```python
scored["ml_score"] = scored[feature_cols].mean(axis=1)
```

**问题**: 当前只是简单地对特征取平均，没有真正的 ML 模型。

**建议**: 实现真实的 ML 训练和推理流程，如 LightGBM、XGBoost 等。

### 3. 缺少数据摄取模块

**问题**: 设计文档中提到从 OSS 读取数据，但 `data/` 目录完全缺失。

**影响**: 用户需要自己准备符合 schema 的数据，无法直接从数据源获取。

### 4. 缺少因子工程模块

**问题**: `factors/` 目录完全缺失，无法自动生成因子。

**影响**: 用户需要自己计算所有特征，无法利用框架的因子库。

### 5. 规则拦截率监控不完善

**位置**: `v3/rules/rule_diagnostics.py`

**问题**: 虽然计算了 `block_rate` 和 `over_budget`，但没有实际的预警或调整机制。

**建议**: 
- 当超过预算时，自动降低软规则强度
- 提供规则分层（硬规则/软规则）
- 输出每条规则的单独拦截率

### 6. 缺少企业行为处理

**问题**: 回测中没有处理分红、送转、拆并股等企业行为。

**影响**: 回测结果可能不准确，特别是在分红密集期。

### 7. 缺少评估报告模块

**问题**: `evaluation/` 目录完全缺失。

**影响**: 只能看到原始的回测结果，缺少专业的评估指标和报告。

## 与 v2 的区别

| 维度 | v2 | v3 |
|------|----|----|
| 频率 | 周级 | 天级 |
| 架构 | 混合 | ML + Rule 分离 |
| 依赖 | 与其他模块耦合 | 完全独立 |
| 数据源 | 多种 | OSS 为主 |
| 规则管理 | 隐式 | 显式预算和监控 |
| 成本模型 | 简化 | 更精细（计划中）|

## 参考文档

- [DESIGN_DAILY_STRATEGY.md](./DESIGN_DAILY_STRATEGY.md) - 完整设计文档
