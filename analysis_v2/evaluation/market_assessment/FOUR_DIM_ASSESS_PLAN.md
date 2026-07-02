# 四维度市场评估标准化方案

## 1. 背景

现有 `market_assessment/` 模块包含：

| 已有 | 功能 | 输入 |
|------|------|------|
| `dim_significance.py` | 13/8 维度 t-test + FDR 显著性 | `merged_daily_alpha.csv` |
| `dim_framework.py` | PCA + 正交性 + 滚动稳定性 | `market_analysis_summary.csv` |
| `factor_audit.py` | 因子盘点/冗余/IC 汇总 | `factor_dimension_mapping.csv` |
| `blind_spot.py` | 盲点验证 | `blind_spot_validation/` |
| `charts.py` | 6 张维度分析图 | `dim_daily_alpha.csv`, `dim_daily_scores.csv` |
| `analyst_supplement.py` | 分析师数据检查 | 多源 |

**缺失的核心能力**：直接从 Parquet 缓存加载因子 → 合成维度得分 → 评估当前市场状态。现有模块依赖预处理好的 `merged_daily_alpha.csv` 等中间产物，不是从因子层开始的端到端流水线。

## 2. 目标架构

新增 3 个模块，在 `market_assessment/` 内部形成清晰流水线：

```
factor_loader.py    → dim_scorer.py    → four_dim_report.py
   (加载因子)           (合成维度得分)       (生成评估报告)
```

与现有模块的关系：
```
                        ┌─ dim_significance.py ─── 历史显著性检验
factor_loader ──→ dim_scorer ──→ four_dim_report
                        │              │
                        ├─ charts.py   │
                        └─ dim_framework.py
```

## 3. 模块设计

### 3.1 `factor_loader.py` — 因子加载

**职责**：
- 从 `data_cache/factors/YYYY/MM-DD/factors.parquet` 加载缓存的因子
- 按维度分类因子
- 支持日期范围过滤

**四个维度的因子映射**：

| 维度 | 因子列表 | 来源 |
|------|---------|------|
| **Defense** (防御底仓) | `book_to_price_ratio`, `earnings_yield`, `cash_flow_to_price_ratio`, `roe_ttm`, `roa_ttm`, `profit_margin_ttm`, `residual_volatility`, `raw_beta`, `dividend_yield_trailing`, `dividend_payout_ratio`, `dividend_consistency_3y`, `dividend_growth_3y`, `dividend_coverage` | `factors/` parquet + `portfolio_dividend.py` |
| **Alpha** (进攻Alpha) | `momentum`, `ROC60`, `ROC120`, `ROC20`, `TRIX10`, `BBIC`, `sharpe_ratio_60`, `north_net_inflow`, `north_flow_ratio`, `north_momentum`, `BlockDealMomentum`, `analyst_eps_growth`, `AnalystUpgradeSignal` | `factors/` parquet |
| **SMB** (小盘暴露) | `size`, `non_linear_size`, `cube_of_size` | `factors/` parquet |
| **Theme** (短线题材) | `money_flow_20`, `PSY`, `turnover_volatility`, `AR`, `BR`, `bear_power`, `CMF_20`, `force_index`, `OBV_slope`, 12 种 K 线形态 | `factors/` parquet |

**核心 API**：

```python
def load_dimension_factors(
    dim: str,
    start: str = "2026-01-01",
    end: str = "2026-07-01",
    cache_dir: str = "data_cache",
    min_factors: int = 2,
) -> dict[str, pd.DataFrame]:
    """加载指定维度的所有因子面板。返回 {因子名: DataFrame(date×symbol)}"""

def load_all_dimensions(
    start: str = "2026-01-01",
    end: str = "2026-07-01",
) -> dict[str, dict[str, pd.DataFrame]]:
    """加载全部 4 维度的因子。返回 {维度名: {因子名: DataFrame}}"""
```

### 3.2 `dim_scorer.py` — 维度得分合成

**职责**：
- 对每个维度的子因子做横截面 z-score 标准化
- 等权（或 ICIR 加权）合成维度复合得分
- 对需要反向的因子（如 volatility → 值越低越好）做符号反转

**核心 API**：

```python
def compute_dim_scores(
    factor_panels: dict[str, pd.DataFrame],
    method: str = "ew",
    winsorize: float = 5.0,
) -> pd.DataFrame:
    """对每个维度的因子做标准化 → 合成 → 返回 date×dimension 得分面板"""

def get_latest_scores(
    scores: pd.DataFrame,
    n_days: int = 5,
) -> pd.DataFrame:
    """取最近 N 天的维度得分快照"""

def get_dim_trend(
    scores: pd.DataFrame,
    windows: list[int] = [5, 20, 60],
) -> pd.DataFrame:
    """计算每个维度在不同时间窗口上的趋势方向"""
```

**合成方法**：
| 方法 | 说明 | 适用场景 |
|------|------|---------|
| `ew` (等权) | 所有子因子等权重 | 默认，稳健 |
| `icir` (ICIR加权) | 按历史 ICIR 权重 | 历史数据充足时 |
| `pca` (主成分) | PC1 作为维度得分 | 子因子高度相关时 |

### 3.3 `four_dim_report.py` — 市场评估报告

**职责**：
- 取最新维度得分
- 计算周/月动量变化
- 生成 Markdown 评估报告
- 整合到 `run_all.py`

**核心 API**：

```python
def assess_market(
    start: str = "2026-01-01",
    end: str = "2026-07-01",
    out_dir: str | None = None,
) -> dict:
    """
    完整流水线：
    1. factor_loader.load_all_dimensions()
    2. dim_scorer.compute_dim_scores()
    3. 计算最新快照 + 趋势
    4. 生成 report.md
    """

def report_to_markdown(result: dict) -> str:
    """将评估结果格式化为 Markdown 报告"""

def plot_dim_scores(scores: pd.DataFrame, out_dir: Path) -> list[str]:
    """维度得分时间序列图"""
```

## 4. 与现有基础设施的集成

### 4.1 因子数据来源

已有基础设施：

1. **`data_cache/factors/`** — 日频 Parquet 缓存，按 `YYYY/MM-DD/factors.parquet` 组织
2. **`fast_batch_evaluator._load_cached_factors()`** — 已实现从 Parquet 缓存加载因子的逻辑
3. **`composite/builder.load_panels()`** — 已实现因子面板加载（含 OHLCV + 合成计算）

`factor_loader` 直接复用 `_load_cached_factors()` 的核心逻辑，不需要重写 Parquet 加载。

### 4.2 已有维度定义

- `eight_dimensions.py` 中的 `EIGHT_DIMENSIONS` dict 已有 Quality/Value/LowVol/Momentum/Size/Sentiment 等维度定义
- `charts.py` 中的 `DIM_PROXIES` 已有每个维度的代理因子列表

`factor_loader` 的因子映射将直接引用这两个来源作为基础，再扩展分红因子。

### 4.3 市场状态分类

已有 `regime/market_state.py` 实现了 4 状态分类器（抱团上行/轮动妖股/普跌避险/平静）。
`four_dim_report` 可以复用这个分类器，将维度得分作为输入。

## 5. 输出格式

### 5.1 数据文件

```
data_cache/evaluation/market_analysis/<run_id>/
├── dim_scores.csv           # 维度得分时间序列
├── dim_scores_latest.csv    # 最近一周维度得分
├── dim_trends.csv           # 维度趋势 (5d/20d/60d 变动)
├── report.md                # Markdown 评估报告
├── dim_score_timeline.png   # 维度得分时间序列图
└── manifest.json            # Run 元数据
```

### 5.2 Markdown 报告模板

```markdown
# 四维度市场评估报告

## 1. 最新快照 (最近 5 个交易日)

| 维度 | 当前值 | 5d变动 | 20d变动 | 百分位 | 解读 |
|------|--------|--------|---------|--------|------|
| Defense | +0.35 | +0.05 | -0.12 | 68% | 防御资产偏贵，配置价值下降 |
| Alpha   | -0.22 | -0.08 | +0.15 | 35% | 进攻动量减弱，短期谨慎 |
| SMB     | -0.45 | -0.12 | -0.30 | 22% | 小盘持续跑输，回避 |
| Theme   | +0.52 | +0.18 | +0.40 | 82% | 题材异常活跃，短线机会 |

## 2. 维度趋势
...

## 3. 市场状态判断
...

## 4. 配置建议
...
```

## 6. 实施计划

### 6.1 模块清单

| # | 文件 | 估算行数 | 依赖 | 说明 |
|---|------|---------|------|------|
| 1 | `factor_loader.py` | ~200 | `fast_batch_evaluator._load_cached_factors`, `portfolio_dividend` | 因子加载 + 维度分类 |
| 2 | `dim_scorer.py` | ~250 | `factor_loader` | z-score 标准化 + 合成 |
| 3 | `four_dim_report.py` | ~200 | `factor_loader`, `dim_scorer`, `regime/market_state` | 端到端评估 + 报告 |
| 4 | 更新 `__init__.py` | ~10 | — | 导出新 API |
| 5 | 更新 `run_all.py` | ~30 | 以上全部 | 纳入统一入口 |

总新增行数约 **700 行**。

### 6.2 实施步骤

1. **`factor_loader.py`** — 实现因子加载和维度分类（复用 `_load_cached_factors`）
2. **`dim_scorer.py`** — 实现 z-score + 合成逻辑（复用 `composite/core.build_composite`）
3. **`four_dim_report.py`** — 端到端流水线 + Markdown 报告
4. 更新 `__init__.py` 导出和 `run_all.py` 统一入口
5. 运行验证，对比结果与历史预期

### 6.3 复用优先级

| 已有代码 | 复用方式 |
|---------|---------|
| `fast_batch_evaluator._load_cached_factors()` | 直接调用，包装为维度和日期过滤 |
| `composite/core.build_composite()` | 直接调用，传入维度内因子列表 |
| `charts.DIM_PROXIES` | 作为因子→维度映射的基础 |
| `eight_dimensions.EIGHT_DIMENSIONS` | 参考维度的因子列表定义 |
| `regime/market_state.classify_market_state()` | 可选，用于市场状态判断 |

### 6.4 测试策略

- 每个新模块的 `__main__` 可直接运行验证
- `run_all.py` 运行后检查 `report.md` 内容完整性
- 对比 `factor_loader` 输出与 `fast_batch_evaluator` 的因子面板行数/列数一致

## 7. 后续扩展方向

1. **分红因子激活**：完成后可独立评估分红因子的 IC，确认其预测能力
2. **题材动量**：在 Theme 维度中增加连板后的持续性度量因子
3. **Baker-Wurgler 情绪指数**：构建综合情绪指数作为 Theme 维度的补充
4. **防御得分复合因子**：将 Defense 的 4 个子维度（质量+估值+低波+分红）合成单一得分
5. **行业动量轮动因子**：将现有的 `IndustryMomentumSignal` 转为因子形式加入 Alpha 维度
