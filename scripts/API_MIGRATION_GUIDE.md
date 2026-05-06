# analysis_v2 API 迁移指南

## 概述

本指南说明了如何使用 `analysis_v2` 内置的 API 替换原有的脚本文件，这些脚本文件的功能都可以通过调用标准 API 来完成。

## 脚本替换对照表

| 脚本文件 | 问题 | 替代方案 |
|---------|------|---------|
| `advanced_analysis.py` | 内联计算 13 个因子 | `FactorAPI.get_factors()` + `Evaluator` |
| `mid_cap_test.py` | `advanced_analysis.py` 的复制品，仅股票范围不同 | 同上，通过 securities 参数筛选 |
| `rolling_wf_validation.py` | 同样的 13 个因子逻辑 | `OverfittingDetector` |
| `multi_period_test.py` | 同样的 13 个因子逻辑 | `Evaluator` 的多周期参数 |
| `yearly_ic.py` | 同样的 13 个因子逻辑 | 使用已有 IC 分析功能 |
| `evaluate_full.py` | 从零算 ~190 个因子 | `analysis_v2.factors` 已包含全部因子 |
| `fast_factor_pool.py` | 内联计算 80+ 因子 | `FactorPipeline` + `Evaluator` |
| `compare_factors.py` | 手写 batch_compute | 用 `FactorAPI` 结果直接对比 |

## FactorAPI 使用示例

```python
from analysis_v2 import FactorAPI, Evaluator

# 初始化 API
api = FactorAPI()

# 1. 获取所有可用因子列表
all_factors = api.get_all_factors()
print(f"Available factors: {len(all_factors)}")

# 2. 查询因子数据
result = api.get_factors(
    securities=["000001.SZ", "000002.SZ"],  # 股票列表
    factors=["size", "momentum_20", "rsi_14", "volatility_20"],  # 因子列表
    start_date="2025-01-01",
    end_date="2026-04-30",
    winsorize=True,  # 可选：去极值
    standardize=True,  # 可选：标准化
)

# 3. 链式调用风格
result = (api.query()
    .securities("000001.SZ", "000002.SZ")
    .factors("ma_5", "rsi_14")
    .date_range("2025-01-01", "2026-04-30")
    .winsorize()
    .standardize()
    .run())

# 4. 转换为宽表/长表
wide_df = result.to_wide()  # date × (symbol, factor)
long_df = result.to_long()  # date, symbol, factor, value

# 5. 评估因子
evaluator = Evaluator()
eval_result = evaluator.evaluate(
    factor_panel=result.to_wide(),  # 因子数据
    returns_panel=build_returns_panel(prices),  # 收益率数据
    factor_name="my_factor"
)

# 6. 查看评估结果
print(eval_result.ic_analysis.ic_mean)  # IC 均值
print(eval_result.ic_analysis.ic_ir)    # ICIR
```

## 各脚本迁移方案

### 1. advanced_analysis.py → FactorAPI + Evaluator

**原脚本功能：**
- 加载原始数据
- 内联计算 13 个因子
- 计算 IC 相关矩阵
- 多因子复合
- Walk-Forward 验证

**迁移方案：**

```python
from analysis_v2 import FactorAPI, Evaluator, QualityGate
from analysis_v2.evaluation.data import build_returns_panel

# 步骤 1: 使用 FactorAPI 获取因子
api = FactorAPI()

# 13 个因子的 API 对应名称
factors_13 = [
    "size", "vwap_ratio", "ma_20_bias", "volatility_20", 
    "skew_60", "kurtosis_60", "dollar_volume_ma_20", "volume_ma_20",
    "momentum_20", "rsi_14", "body_ratio", "earnings_yield", "money_flow_net"
]

result = api.get_factors(
    securities=top_800_stocks,
    factors=factors_13,
    start_date="2024-01-01",
    end_date="2026-04-30",
)

# 步骤 2: 构建收益率面板
returns_panel = build_returns_panel(prices, periods=[1])

# 步骤 3: 评估因子
evaluator = Evaluator()
results = {}
for factor_name in factors_13:
    factor_data = result.get_factor(factor_name)
    eval_result = evaluator.evaluate(factor_data, returns_panel, factor_name)
    results[factor_name] = eval_result

# 步骤 4: 使用 QualityGate 进行质量筛选
qg = QualityGate({"min_periods": 10, "groups": 5})
quality_results = qg.validate_batch(results)
```

### 2. rolling_wf_validation.py → OverfittingDetector

**原脚本功能：**
- Walk-Forward 验证
- 检测过拟合

**迁移方案：**

```python
from analysis_v2 import OverfittingDetector

# 初始化过拟合检测器
detector = OverfittingDetector()

# 进行 Walk-Forward 验证
wf_result = detector.walk_forward_validation(
    factor_panel=factor_data,
    returns_panel=returns_panel,
    window_size=60,  # 训练窗口
    step_size=20,    # 滚动步长
    n_quantiles=5,   # 分组数
)

# 查看结果
print(wf_result.is_annual)
print(wf_result.in_sample_metrics)
print(wf_result.out_of_sample_metrics)

# 生成报告
report = detector.generate_report(wf_result)
```

### 3. multi_period_test.py → Evaluator 多周期

**原脚本功能：**
- 多周期 IC 测试

**迁移方案：**

```python
from analysis_v2 import Evaluator
from analysis_v2.evaluation.data import build_returns_panel

# 构建多周期收益率面板
returns_panel = build_returns_panel(prices, periods=[1, 5, 10, 20])

# 一次性评估多个周期
evaluator = Evaluator()
eval_result = evaluator.evaluate(
    factor_panel=factor_data,
    returns_panel=returns_panel,  # 包含多个周期
    factor_name="multi_period_test"
)

# 查看各周期结果
for period in [1, 5, 10, 20]:
    print(f"Period {period}: IC={eval_result.ic_analysis_by_period[period].ic_mean}")
```

### 4. evaluate_full.py → FactorRegistry + FactorPipeline

**原脚本功能：**
- 计算 ~190 个因子
- 批量评估

**迁移方案：**

```python
from analysis_v2 import FactorAPI, FactorScorer, FactorSelector
from analysis_v2.factors import FactorRegistry

# 获取所有可用因子
all_factor_names = FactorRegistry.list_factors()
print(f"Total factors available: {len(all_factor_names)}")

# 按类别获取
category_factors = FactorRegistry.list_factors(category="technical")

# 或者使用 FactorPipeline 批量计算
from analysis_v2.factors.pipeline import FactorPipeline, PostProcessStep

pipeline = FactorPipeline()
result = pipeline.run(
    factors=all_factor_names[:100],  # 前 100 个因子
    symbols=universe,
    end_date="2026-04-30",
    postprocess=[
        PostProcessStep("winsorize"),
        PostProcessStep("neutralize"),  # 行业市值中性化
        PostProcessStep("standardize"),
    ],
)

# 批量评估和评分
scorer = FactorScorer()
scores = scorer.score_batch(evaluation_results)

# 筛选优质因子
selector = FactorSelector()
selected = selector.select(
    scores, 
    min_ic=0.02, 
    min_icir=0.3,
    max_correlation=0.7
)
```

### 5. fast_factor_pool.py → FactorPipeline + Evaluator

**原脚本功能：**
- 快速计算 80+ 因子
- 快速 IC 评估

**迁移方案：**

```python
from analysis_v2.factors.pipeline import FactorPipeline
from analysis_v2 import Evaluator

# 快速批量计算
pipeline = FactorPipeline()
factors = pipeline.run(
    factors=["momentum_*", "volatility_*", "technical_*"],  # 支持通配符
    symbols=universe,
    count=252,
)

# 快速评估
evaluator = Evaluator()
results = evaluator.evaluate_batch(factors, returns_panel)

# 获取 IC 排序
sorted_factors = sorted(
    results.items(), 
    key=lambda x: x[1].ic_analysis.ic_ir, 
    reverse=True
)
```

### 6. compare_factors.py → FactorAPI 直接对比

**原脚本功能：**
- 对比两个数据源的因子

**迁移方案：**

```python
from analysis_v2 import FactorAPI
import pandas as pd

# 获取两组因子数据
api = FactorAPI()
result1 = api.get_factors(securities, factors, data_source="source1")
result2 = api.get_factors(securities, factors, data_source="source2")

# 对比
df1 = result1.to_long()
df2 = result2.to_long()

merged = pd.merge(df1, df2, on=["date", "symbol", "factor"], suffixes=("_1", "_2"))

# 计算相关系数
correlation = merged.groupby("factor").apply(
    lambda g: g["value_1"].corr(g["value_2"])
)
```

## 完整工作流示例

```python
"""
使用 analysis_v2 API 的完整因子研究工作流
"""
from analysis_v2 import (
    FactorAPI, 
    Evaluator, 
    OverfittingDetector,
    FactorScorer,
    FactorSelector,
    create_tear_sheet,
)
from analysis_v2.evaluation.data import build_returns_panel

# ──────────────────────────────────────────────
# 1. 数据准备
# ──────────────────────────────────────────────

# 获取股票列表
from analysis_v2 import get_index_components
universe = get_index_components("000300.SH")  # 沪深300

# 获取价格数据
from analysis_v2 import get_stock_daily
prices = get_stock_daily(universe, count=500)

# ──────────────────────────────────────────────
# 2. 因子计算
# ──────────────────────────────────────────────

api = FactorAPI()

# 预定义的因子列表
factor_list = [
    "size", "momentum_20", "momentum_60",
    "volatility_20", "rsi_14", "ma_20_bias",
    "earnings_yield", "book_to_price",
]

# 获取因子
factor_result = api.get_factors(
    securities=universe,
    factors=factor_list,
    count=500,
    winsorize=True,
    standardize=True,
)

# ──────────────────────────────────────────────
# 3. 因子评估
# ──────────────────────────────────────────────

# 构建收益率
returns_panel = build_returns_panel(prices, periods=[1, 5, 10])

# 评估
evaluator = Evaluator()
eval_results = {}

for factor_name in factor_list:
    factor_data = factor_result.get_factor(factor_name)
    eval_result = evaluator.evaluate(factor_data, returns_panel, factor_name)
    eval_results[factor_name] = eval_result

# ──────────────────────────────────────────────
# 4. 因子筛选
# ──────────────────────────────────────────────

# 评分
scorer = FactorScorer()
scores = scorer.score_batch(eval_results)

# 筛选
selector = FactorSelector()
selected = selector.select(
    scores,
    min_ic=0.02,
    min_icir=0.2,
    max_correlation=0.6,
)

print(f"Selected {len(selected)} factors")

# ──────────────────────────────────────────────
# 5. 过拟合检测
# ──────────────────────────────────────────────

detector = OverfittingDetector()

for factor_name in selected:
    factor_data = factor_result.get_factor(factor_name)
    wf_result = detector.walk_forward_validation(
        factor_data, returns_panel, window_size=60, step_size=20
    )
    if not wf_result.is_overfit:
        print(f"✅ {factor_name}: Passed walk-forward validation")

# ──────────────────────────────────────────────
# 6. 生成报告
# ──────────────────────────────────────────────

for factor_name in selected[:3]:
    create_tear_sheet(
        eval_results[factor_name],
        title=f"{factor_name} Analysis",
        save_path=f"output/{factor_name}_tearsheet.png"
    )
```

## 优势总结

使用 API 替代脚本的优势：

| 方面 | 脚本方式 | API 方式 |
|-----|---------|---------|
| 代码复用 | 每个脚本独立 | 统一模块，重复利用 |
| 维护成本 | 高，多处修改 | 低，单一来源 |
| 测试覆盖 | 难以测试 | 已有完整测试 |
| 功能完整性 | 部分功能 | 完整功能集 |
| 性能优化 | 手动优化 | 内置优化 |
| 文档 | 缺失或零散 | 完整文档和示例 |
| 错误处理 | 不完善 | 完善的异常处理 |

## 迁移检查清单

- [ ] 删除 `advanced_analysis.py`，使用 `FactorAPI` + `Evaluator`
- [ ] 删除 `mid_cap_test.py`，使用 `securities` 参数筛选股票池
- [ ] 删除 `rolling_wf_validation.py`，使用 `OverfittingDetector`
- [ ] 删除 `multi_period_test.py`，使用 `Evaluator` 的多周期功能
- [ ] 删除 `yearly_ic.py`，使用已有 IC 分析功能
- [ ] 删除 `evaluate_full.py`，使用 `FactorRegistry` + `FactorPipeline`
- [ ] 删除 `fast_factor_pool.py`，使用 `FactorPipeline` + 快速评估
- [ ] 删除 `compare_factors.py`，使用 `FactorAPI` 结果直接对比
- [ ] 更新文档和示例
- [ ] 验证结果一致性

## 参考资料

- `examples/read_factors.py` - 因子读取示例
- `examples/integration_demo.py` - 集成示例
- `REFACTOR_V2_DESIGN.md` - 架构设计文档
- `analysis_v2/evaluation/` - 评估模块源码
