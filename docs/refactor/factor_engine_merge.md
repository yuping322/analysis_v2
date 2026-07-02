# 因子引擎合并与 factors/ 重组方案

---

## 1. 现状

### 1.1 引擎重复

表达式求值在三处重复实现：

| 文件 | 层 | 职能 |
|---|---|---|
| `core/expr_eval.py` | L0 | `safe_eval()`，纯胶水，委託到 factors/expression |
| `factors/expression/evaluator.py` | L1 | 统一前端：`evaluate_expression` / `evaluate_formula` / `evaluate_panel_expression` |
| `factor_batch/expr_evaluator.py` | L1/L2 | 独立 ExprEvaluator 类，自己有 AST 遍历 + OPERATOR_MAP |

### 1.2 factors/ 目录扁平

`factors/*.py` 75 个文件平铺在顶层，引擎基础设施（base, factory, pipeline…）与因子定义（momentum, volume, style…）混在一起。

---

## 2. 目标

```
factors/
├── __init__.py              # 公开 API（代理导入保证向后兼容）
├── core/                    # 引擎基建（16 文件从平铺移入）
│   ├── base.py              # FactorBase, FactorMeta
│   ├── factory.py           # FactorRegistry
│   ├── pipeline.py          # ComputePipeline
│   ├── preprocess.py        # winsorize_panel, standardize_panel
│   ├── batch_compute.py
│   ├── compound.py / consolidation.py / custom.py / events.py
│   ├── data_loaders.py / panel_ctx.py / vectorize.py
│   └── …
├── expression/              # 表达式引擎（不变）
├── api/                     # 因子查询 API（不变）
├── library/                 # 因子定义（按家族分组）
│   ├── momentum/
│   ├── volume/
│   ├── volatility/
│   ├── style/
│   ├── intraday/
│   ├── technical/
│   ├── fundamental/
│   ├── quantitative/
│   ├── alternative/
│   └── cross_sectional/
├── external/                # 外部因子适配器（不动）
└── commercial/              # 商业因子（不动）
```

---

## 3. 引擎合并

### 3.1 删除 `core/expr_eval.py`

- `evaluation/cap_stratification.py` 改为直接使用 `factors/expression/evaluator.evaluate_panel_expression()`
- 删除 `core/expr_eval.py`

### 3.2 裁剪 `factor_batch/expr_evaluator.py`

| 留 | 删 |
|---|---|
| OPERATOR_MAP（numba kernel 路由表） | `_ALLOWED_NODES`, `_validate()` |
| `_apply_elementwise / _apply_timeseries / _apply_cross_sectional` | `ExprEvaluator` 类的 AST 遍历 + 分发 |
| `_ELEMENTWISE_BINARY / _ELEMENTWISE_UNARY` | `evaluate()`, `evaluate_batch()` |

保留后约剩 200 行（路由表 + 调度 + 工具函数），不复有前端求值功能。

### 3.3 提取公共工具到 `core/panel.py`

`ExprEvaluator` 中的 ts-reorder / cs-group 逻辑抽出为纯函数，供 `factor_batch` 和 `factors/expression` 共用。

### 3.4 远期桥接

`factors/expression/compute.py` 可加 `enable_numba_backend()` 开关，将密集运算路由到 factor_batch 的 numba kernel。默认关闭。

---

## 4. factors/library/ 迁移

### 4.1 引擎基础设施 → `factors/core/`

| 原文件 | 目标 |
|---|---|
| `base.py`, `factory.py`, `context.py`, `pipeline.py` | `core/` |
| `panel_base.py`, `preprocess.py`, `processors.py` | `core/` |
| `batch_compute.py`, `compound.py`, `consolidation.py`, `custom.py`, `events.py`, `run_validation.py` | `core/` |
| `_data_loaders.py`, `_panel_ctx.py`, `_vectorize.py` | `core/`（去下划线前缀） |

### 4.2 因子定义 → `factors/library/<family>/`

| 家族 | 文件 |
|---|---|
| momentum | `momentum.py`, `cross_asset_momentum.py`, `trend_efficiency.py`, `return_derived.py`, `portfolio_industry_momentum.py` |
| volume | `volume.py`, `volume_extended.py`, `money_flow.py` |
| volatility | `volatility_extended.py`, `risk.py`, `cross_asset_volatility.py`, `statistical_arbitrage.py` |
| style | `style_growth.py`, `style_quality.py`, `style_value.py`, `barra.py`, `size_derived.py`, `industry.py`, `portfolio_composite.py`, `portfolio_theme.py` |
| intraday | `intraday.py` + `intraday_utils.py` → `core.py`, `intraday_autocorr.py`, `intraday_distribution.py`, `intraday_pattern.py`, `intraday_price_volume.py`, `intraday_volatility.py` |
| technical | `technical.py` + `technical_talib.py` → `core.py`, `candlestick.py`, `signal_factors.py`, `stat_factors.py` |
| fundamental | `financials.py`, `analyst.py`, `macro.py`, `macro_base.py`, `macro_beta.py`, `portfolio_dividend.py` |
| quantitative | `qlib_alpha.py`, `qlib_factors.py`, `gs_quant_factors.py`, `guosheng.py`, `pca_factors.py`, `independent_alpha_eval.py` |
| alternative | `sentiment.py`, `news_factors.py` + `news_sentiment_factor.py` + `sector_news_factors.py` → `news.py`, `northbound.py`, `price_position.py`, `ai_gen_factors.py`, `portfolio_info_asymmetry.py`, `champion_factors.py`, `task_plan.py` |
| cross_sectional | `cross_sectional.py`, `cross_sectional_transforms.py` |

### 4.3 向后兼容

在 `factors/__init__.py` 中为每个家族添加代理导入：

```python
from analysis_v2.factors.library.momentum import momentum
from analysis_v2.factors.library.volume import volume
# ...
```

所有现有 `from analysis_v2.factors import momentum` 继续可用。

---

## 5. 执行顺序

| Phase | 操作 | 可逆？ |
|---|---|---|
| 1 | 删 `core/expr_eval.py` + 改 `cap_stratification.py` 调用 | 是 |
| 2 | 裁剪 `factor_batch/expr_evaluator.py` | 是 |
| 3 | 提取公共工具到 `core/panel.py` | 是 |
| 4 | 新建 `factors/core/`，移动 16 个引擎文件 | 否（需更新所有导入） |
| 5 | 新建 `factors/library/` 家族目录，移动 ~50 个因子定义 | 否（需更新所有导入） |
| 6 | 更新 `factors/__init__.py` 代理导入 | — |
| 7 | 更新 `tests/` 导入 | — |
