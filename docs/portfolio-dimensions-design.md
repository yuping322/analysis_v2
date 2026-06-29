# 四维度组合模块设计方案

> 版本: v1.0 — 2026-06-29

## 设计目标

将现有分散在四个维度的因子（防御底仓、进攻 Alpha、小盘暴露、短线题材）组合为可直接用于组合构建的**复合得分**，提供因子级到维度级的完整评估 pipeline。

### 四个维度

| 维度 | 名称 | 目标 | 默认子因子数 |
|------|------|------|-------------|
| DEFENSE | 防御底仓 | 好公司 + 便宜 + 稳定 + 分红 | 15 |
| ALPHA | 进攻 alpha | 趋势 + 信息 + 机构 + 分析师 | 17 |
| SIZE | 小盘暴露 | 直接用 size 因子 | 1 |
| THEME | 短线题材 | 情绪 + 资金 + 形态 + 板块联动 | 17 |

## 架构

```
portfolio/
├── __init__.py    # 对外 API 导出
├── types.py       # SubFactor, Dimension, BuildResult, EvaluateResult
├── dimensions.py  # 4 个维度的默认配置（因子名称 + 权重 + 方向）
├── builder.py     # build_dimension_panel() — 合成 panel
├── evaluate.py    # evaluate_dimension() — IC 评估 + 子因子去重
└── report.py      # render_report() — EvaluateResult → Markdown
```

## 使用方式

```python
from analysis_v2.evaluation.portfolio import (
    DEFENSE, ALPHA, SIZE, THEME,
    build_dimension_panel, evaluate_dimension, render_report,
)

# 1) 合成单个维度的 panel
panel = build_dimension_panel(DEFENSE, start="2023-01-01", end="2024-12-31")

# 2) IC 评估
result = evaluate_dimension(DEFENSE, start="2023-01-01", end="2024-12-31")

# 3) 渲染报告
print(render_report([result]))

# 4) 跨维度混合
from evaluation.portfolio import mix_dimensions
all_in_one = mix_dimensions({
    "defense": build_result.panel,
    "alpha": alpha_result.panel,
    "size": size_result.panel,
    "theme": theme_result.panel,
})
```

## 合成逻辑 (build_dimension_panel)

1. **拉取**: FactorAPI.get_factors() 一次性拉所有子因子面板
2. **对齐**: 取所有非空 panel 的日期 × 股票交集
3. **标准化**: 每日期截面 z-score（复用 `factor_batch/_cross_sectional_kernels._cross_sectional_zscore`）
4. **方向**: `short` → -panel，`long` → panel，`auto` → 暂等于 long
5. **加权求和**: 按 config weight 加权后再次 z-score
6. **缺失处理**: 覆盖率 < 30% 的子因子跳过（记入 missing_subfactors）

## 评估逻辑 (evaluate_dimension)

1. `build_dimension_panel()` → 合成 panel
2. `_load_returns_panel()` → 从 data_cache 构建远期收益面板
3. `fast_ic_eval()` → IC / IR / 分组收益 / 多空利差 / 最大回撤 / turnover / 综合分
4. `compute_factor_correlation()` → 子因子相关性矩阵 & 高相关 pairs

## 新增子因子清单

### 防御底仓 — 分红派生 (portfolio_dividend.py, 4 个)

| 因子 | 注册名 | 窗口 | 方向 |
|------|--------|------|------|
| 分红比例 | dividend_payout_ratio | 12M | long |
| 分红连续性 | dividend_consistency_3y | 3年 | long |
| 分红增长率 | dividend_growth_3y | 3年 | long |
| 分红覆盖率 | dividend_coverage | 12M | short |

### 进攻 alpha — 行业动量 (portfolio_industry_momentum.py, 3 个)

| 因子 | 注册名 | 窗口 | 方向 |
|------|--------|------|------|
| 行业相对动量 20 | industry_relative_momentum_20 | 20日 | long |
| 行业相对动量 60 | industry_relative_momentum_60 | 60日 | long |
| 行业轮动分位 | industry_rotation_score | 20日 | long |

### 进攻 alpha — 信息离散度 (portfolio_info_asymmetry.py, 3 个)

| 因子 | 注册名 | 方向 |
|------|--------|------|
| PIN 近似 | pin_20 | short |
| VPIN | vpin_20 | short |
| 订单流不平衡 | order_flow_imbalance_20 | long |

### 短线题材 — 板块联动 (portfolio_theme.py, 3 个)

| 因子 | 注册名 | 方向 |
|------|--------|------|
| 题材持续性 | theme_persistence_20 | long |
| 板块相对强度 | sector_relative_strength_20 | long |
| Baker-Wurgler 情绪 | baker_wurgler_sentiment | long |

## 子因子方向约定

- `long`: 因子值越大越偏多头（如 dividend_yield），直接加权和
- `short`: 因子值越大越偏空头（如 volatility_60），builder 中取反
- `auto`: 留作接口占位；必要时可由 evaluate.py 按 IC 符号自动取反

## 默认权重设计

| 维度 | 原则 |
|------|------|
| DEFENSE | 偏价值与分红 (30/30/20/20) |
| ALPHA | 动量 30% + 行业动量 20% + 信息离散度 15% + 机构 15% + 分析师 20% |
| SIZE | 直接暴露 (100% size) |
| THEME | 情绪 26% + 资金 24% + 形态 20% + 板块联动 30% |

权重可通过 `Dimension.sub_factors` 直接调整。

## 依赖设施

| 设施 | 位置 |
|------|------|
| FactorAPI | factors/api/core.py |
| 截面 z-score | factor_batch/_cross_sectional_kernels.py |
| fast_ic_eval | evaluation/fast_batch_evaluator.py |
| factor_correlation | evaluation/factor_correlation.py |

## 待实现

1. **限价单题材因子**: limit_up_consecutive, limit_up_intensity_20 待实现
2. **分析师信号**: AnalystUpgradeSignal 是 SignalBase 子类，需转为因子形式
3. **行业动量信号**: IndustryMomentumSignal 同需转为因子形式
4. **权重自适应**: 基于 IC 衰减/滚动窗口动态重配权
5. **混合维度**: mix_dimensions 支持多层嵌套
6. **Baker-Wurgler 自适应**: 换手 + 新高新低差 + 涨停占比 + 行业集中度的权重可调
