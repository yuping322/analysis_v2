# prod_* 因子迁移方案

## 背景

28 个 `prod_*` 因子原定义在 `analysis_v2/factors/production.py`（FactorRegistry 注册类，带 `compute` / `compute_batch`），但 `compute_batch` 有 numpy/pandas API 兼容 Bug（在 PanelContext 的 numpy array 上调用了 `.rolling()` / `.pct_change()` 等 pandas API）。

我们通过 `scripts/compute_prod_factors.py` 用纯 pandas 向量化方式计算并缓存到 `data_cache/factors/`。现需要将此工作正式迁移到 `analysis_v2/` 包内，使其：
1. 可通过标准接口（`FactorCache.get()`）访问 ± 已达成
2. 可作为 `StrategyMeta` 权重引用（用于 CLI backtest） ± 已在 `production_strategies.py` 注册
3. 可与 `analysis_v2.ml`（ML pipeline）互操作

---

## 当前状态

### 已缓存

```
data_cache/factors/*/factors_production.parquet
├── col: prod_amt_std               # 已缓存, 843d × 5670 stocks
├── col: prod_pv_anomaly_std        # 已缓存
├── col: prod_indneut_ret_amt_std   # 已缓存
├── ... (28 total)
```

所有 28 个因子可通过 `FactorCache.get("prod_amt_std", start, end)` 直接读取。

### 已注册的策略

- `P1_ConcentratedV1` (6 factor) — `analysis_v2/strategies/production/__init__.py`
- `P1_PConcentratedV2` (6 factor + risk)
- `P2_PConcentratedV3` (8 factor)
- `P4_BestV5` (24 factor composite)
- `P5_TrimmedV1` (10 factor)
- `P6_DiErGongZiV1` (4 stable factors)
- `P7_MarketCap` (小市值)
- `P10_QualityValue` (F_SCORE + PB)
- `P11_DividendLowVol` (分红低波, 7 factor)

### 已完成的评估

| 文件 | 内容 |
|---|---|
| `data_cache/temp/evaluation/prod_top5_eval/` | eval run 评分 (B/B+) |
| `data_cache/temp/evaluation/composite_backtest/` | 策略回测对比 |
| `data_cache/temp/evaluation/prod_factors_eval/` | 28 因子 IC 排名 |

### 关键发现

- 最佳 factor: `prod_amt_std` (IC=+0.120, IR=0.787, 78% 正比例)
- 最佳策略: F_hybrid_t5+t2 (夏普 1.662, 年化 44.84%)
  - 因子: prod_amt_std, prod_pv_anomaly_std, prod_indneut_ret_amt_std, prod_vwap_vol_combo, prod_intraday_ret_std + mom60, reversal_1y
- prod_* 与现有动量因子相关性: -0.32 ~ -0.13 (低度 → 良好互补)

---

## 迁移步骤

### Step 1: 修复 production.py 的 compute_batch Bug （可选）

当前问题：
```python
# production.py L25
def _rolling_std(df: pd.DataFrame, w: int, ddof: int = 1) -> pd.DataFrame:
    return df.rolling(window=w, min_periods=1).std(ddof=ddof)
    # ^^ fails when df is np.ndarray (from PanelContext)
```

修复方案：给 helper 函数加类型分支

```python
def _rolling_std(df: pd.DataFrame | np.ndarray, w: int, ddof: int = 1) -> pd.DataFrame:
    if isinstance(df, np.ndarray):
        # numpy 处理
        return pd.DataFrame(...)
    return df.rolling(window=w, min_periods=1).std(ddof=ddof)
```

但考虑到：
- 数据已缓存，FactorCache 可读取
- `compute_batch` 只在 batch pipeline 中调用（目前被跳过）
- `compute()` 单股路径无 Bug

**建议**: 暂时不修（除非 batch pipeline 需要跑 5000+ 股）。后续若需批量重算时再修。

### Step 2: 将新发现的 H 复合策略注册到策略注册表

**新增文件**: `analysis_v2/strategies/production/hybrid_strategies.py`

```python
"""Hybrid strategies — prod_* + existing factor composites."""
from analysis_v2.strategies.config import StrategyMeta
from analysis_v2.strategies.production import PRODUCTION_STRATEGIES, _register

_HYBRID_A_PRODUCT_WEIGHTS = {
    "prod_amt_std": 1/5,
    "prod_pv_anomaly_std": 1/5,
    "prod_indneut_ret_amt_std": 1/5,
    "prod_vwap_vol_combo": 1/5,
    "prod_intraday_ret_std": 1/5,
}
_HYBRID_A_FACTORS = list(_HYBRID_A_WEIGHTS.keys())

_register(StrategyMeta(
    name="H1_ProdTop5",
    display="H1 Prod* Top5 (独立alpha)",
    weights=_HYBRID_A_WEIGHTS,
    factors_needed=_HYBRID_A_FACTORS,
    description=(
        "Top-5 prod_* 因子等权组合。独立 alpha 源。\n"
        "IC=+0.08~0.12, 覆盖 843d × 5670 只股票。\n"
        "回测 (2023-01 ~ 2026-07): 夏普=0.933, 年化=24.72%, MDD=-38.97%"
    ),
    group="hybrid",
    category="momentum_volume",
))

_HYBRID_F_WEIGHTS = {
    "prod_amt_std": 1/7,
    "prod_pv_anomaly_std": 1/7,
    "prod_indneut_ret_amt_std": 1/7,
    "prod_vwap_vol_combo": 1/7,
    "prod_intraday_ret_std": 1/7,
    "mom60": 1/7,
    "reversal_1y": 1/7,
}
_HYBRID_F_FACTORS = list(_HYBRID_F_WEIGHTS.keys())

_register(StrategyMeta(
    name="H2_ProdTop5_Mom60_Rev1y",
    display="H2 混合: Prod*Top5+mom60+reversal_1y",
    weights=_HYBRID_F_WEIGHTS,
    factors_needed=_HYBRID_F_FACTORS,
    description=(
        "Hybrid 复合策略：prod_* top5 + mom60 + reversal_1y。\n"
        "回测 (2023-01 ~ 2026-07): 夏普=1.662, 年化=44.84%, MDD=-25.07%"
    ),
    group="hybrid",
    category="momentum_volume",
))
```

同时修改 `analysis_v2/strategies/production/__init__.py`：
- 在文件末尾 import hybrid 模块
- hybrid 策略自动注册到 PRODUCTION_STRATEGIES

### Step 3: 在 FactorRegistry 中确认 prod_* 已注册

已在 `analysis_v2/factors/production.py` 中通过 `@FactorRegistry.register()` 注册。
验证：

```python
from analysis_v2.factors.base import FactorRegistry
from analysis_v2.factors import production  # force-load
assert len([f for f in FactorRegistry.list_factors() if f.startswith('prod_')]) == 28
```

### Step 4: ML 对接

`analysis_v2.ml` 通过 `load_factor_panel()` 加载因子数据：

```python
from analysis_v2.ml.platform.data import load_factor_panel
panel = load_factor_panel("prod_amt_std", start="2023-01-01", end="2026-07-06")
# 返回 DataFrame(date × symbol)
```

prod_* 数据已缓存为 `factors_production.parquet`，与 load_factor_panel 的读取路径兼容（底层都走 FactorCache / StoreManager）。

对于 ML 训练：

```python
# 1. 加载 prod_* 因子作为特征
from analysis_v2.core import FactorCache
cache = FactorCache()
features = ["prod_amt_std", "prod_pv_anomaly_std", "prod_indneut_ret_amt_std"]
X = {f: cache.get(f, "2023-01-01", "2026-07-06") for f in features}

# 2. 对齐日期和股票
common_dates = sorted(set.intersection(*[set(df.index) for df in X.values()]))
common_stocks = sorted(set.intersection(*[set(df.columns) for df in X.values()]))

# 3. 构造 ML 输入 (feature matrix)
# 可复用 analysis_v2.ml.factor_combo.build_features()
```

### Step 5: 确保与 existing eval 同口径比较

当前 eval_run CLI 的 `--full` 选项崩溃（缺少商业对比 CSV）。可用 `--quick` 或手动 FactorEval：

```python
from analysis_v2.evaluation.unified import FactorEval
eval = FactorEval()
ic = eval.ic(factor_panel, returns_panel)
summary = eval.ic_summary(ic)
```

---

## 文件变更清单

| 操作 | 文件 | 说明 |
|---|---|---|
| **新增** | `analysis_v2/strategies/production/hybrid_strategies.py` | H1-H2 复合策略注册 |
| **修改** | `analysis_v2/strategies/production/__init__.py` | 末尾 import hybrid 模块 |
| **新增** | `scripts/compute_prod_factors.py` | (已存在) 计算+缓存脚本 |
| **保留** | `analysis_v2/factors/production.py` | 因子类注册（已有） |
| **保留** | `analysis_v2/core/cache/store.py` | FactorStore 写路径 |
| **保留** | `analysis_v2/core/factor_cache.py` | FactorCache 读路径 |
| **保留** | `analysis_v2/evaluation/unified.py` | FactorEval 评估 API |
| **保留** | `analysis_v2/ml/platform/data.py` | ML 因子加载 |

---

## 与 ML 的比较方法

迁移完成后，比较方案如下：

### 方案 1: 因子层面

```python
# prod_* 因子回归 vs ML 模型预测
from sklearn.metrics import mean_squared_error
from scipy.stats import spearmanr

# 取 prod_amt_std 作为 baseline
prod_signal = cache.get("prod_amt_std", start, end)

# 取 ML 模型预测 (假设已有 saved model)
from analysis_v2.ml.factor_combo import load_data, build_prediction_panel
ml_signal = build_prediction_panel(model, X_df, feature_cols)

# 比较截面秩相关 (每日)
common_dates = sorted(set(prod_signal.index) & set(ml_signal.index))
corrs = []
for dt in common_dates:
    both = pd.concat({"prod": prod_signal.loc[dt], "ml": ml_signal.loc[dt]}, axis=1).dropna()
    corrs.append(spearmanr(both["prod"], both["ml"]).statistic)
```

### 方案 2: 回测层面

用 `analysis_v2.backtesting` 统一回测引擎，对 ML 策略和 prod_* 策略使用相同参数：

```python
ret = close.pct_change(20).shift(-20)
# prod 策略
prod_composite = ...  # 因子 z-score 均值
prod_top30 = prod_composite.nlargest(30).index
prod_ret = ret[prod_top30].mean(axis=1)

# ML 策略
ml_pred = ...  # model.predict(X)
ml_top30 = ml_pred.nlargest(30).index
ml_ret = ret[ml_top30].mean(axis=1)

# 比较夏普、最大回撤、IC
```

### 方案 3: 组合投资组合

prod_* 和 ML 信号可能互补。相关性检测：

```python
corr = prod_top30_ret.corr(ml_top30_ret)  # 时间序列相关性
# < 0.5 → 可组合
```

---

## 相关产出文件

| 文件 | 内容 |
|---|---|
| `scripts/compute_prod_factors.py` | 因子计算+缓存脚本 |
| `scripts/smart_money_comparison.py` | 聪明钱 S1 vs vol_10 对比 |
| `data_cache/temp/evaluation/prod_top5_eval/factor_evaluation_results.csv` | eval run 评估 |
| `data_cache/temp/evaluation/prod_factors_eval/prod_factors_ic_h20.csv` | 28 因子 IC 排名 |
| `data_cache/temp/evaluation/composite_backtest/summary.csv` | 策略回测对比 |
