# 四/十八维度市场评估标准化方案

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

已有维度框架：

| 框架 | 维度数 | 来源 |
|------|-------|------|
| **4 维 (核心)** | Defense, Alpha, SMB, Theme | 用户定义，市场分析主线 |
| **8 维 (精简)** | 4 维 + CashFlow, Leverage, Efficiency, Liquidity | `__init__.py` `DIMENSION_8` |
| **13 维 (全)** | 8 维 + Activity, Oscillator, Growth, Accounting, Analyst | `__init__.py` `DIMENSION_13` |
| **15+ 维 (因子分类)** | 4 维 + VolumePrice, VolatilityRisk, Pattern, Trend, Volume, Technical, Dividend, Growth, Macro, Sector, Flow, Liquidity | `evaluate_defense_alpha_theme.py` `categorize()` |

**缺失的核心能力**：
- 直接从 Parquet 因子缓存加载因子 → 合成**任意维度集**的得分 → 评估市场状态
- 现有模块依赖预处理好的 `merged_daily_alpha.csv`，不是从因子层开始的端到端流水线
- 4 维和 15+ 维之间没有统一的因子加载/评分/报告机制

## 2. 目标架构

新增 3 个模块，支持**任意维度集**（4 维 / 8 维 / 13 维 / 15+ 维）：

```
factor_loader.py    → dim_scorer.py    → four_dim_report.py
   (按维度集加载因子)    (合成维度得分)       (生成评估报告)
```

可配置维度集：

```python
PRESET_4D = ["Defense", "Alpha", "SMB", "Theme"]
PRESET_8D = ["Defense", "Alpha", "SMB", "Theme", "CashFlow", "Leverage", "Efficiency", "Liquidity"]
PRESET_15D = ["Defense", "Alpha", "SMB", "Theme", "VolumePrice", "VolatilityRisk",
              "Pattern", "Trend", "Volume", "Technical", "Dividend",
              "Growth", "Macro", "Sector", "Flow", "Liquidity"]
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

### 3.1 `factor_loader.py` — 因子加载 ~250 行

**职责**：
- 从 `data_cache/factors/` 加载缓存的 Parquet 因子面板
- 按**可配置的维度→因子映射**分组
- 支持 3 种预设维度集 + 自定义
- 支持日期范围过滤

**维度→因子映射表**（统一维护）：

```python
# 每个维度包含: 因子列表 + 需要反向的因子 + 最少需要 N 个有效因子
DIMENSION_FACTOR_MAP: dict[str, dict] = {
    "Defense": {
        "factors": [
            "profitability", "roe_ttm", "roa_ttm", "profit_margin_ttm",  # Quality
            "book_to_price_ratio", "earnings_yield", "cash_flow_to_price_ratio",  # Value
            "residual_volatility", "raw_beta",  # LowVol
            "dividend_yield_trailing", "dividend_payout_ratio",
            "dividend_consistency_3y", "dividend_growth_3y",
            "dividend_coverage",
        ],
        "invert": ["residual_volatility", "raw_beta"],
        "min_factors": 2,
    },
    "Alpha": {
        "factors": [
            "momentum", "ROC60", "ROC120", "ROC20", "TRIX10",
            "BBIC", "sharpe_ratio_60",
            "north_net_inflow", "north_flow_ratio", "north_momentum",
            "BlockDealMomentum", "DragonTigerSignal",
            "analyst_eps_growth", "AnalystUpgradeSignal",
            "vpin", "smart_money_flow",
        ],
        "invert": [],
        "min_factors": 2,
    },
    "SMB": {
        "factors": ["size", "non_linear_size", "cube_of_size"],
        "invert": [],  # size already negated for SMB purpose
        "min_factors": 1,
    },
    "Theme": {
        "factors": [
            "AR", "BR", "PSY", "VR", "WVAD", "VMACD",
            "CMF_20", "force_index", "OBV_slope",
            "body_ratio", "upper_shadow_ratio", "close_location_value",
            "money_flow_20", "turnover_volatility",
        ],
        "invert": [],
        "min_factors": 2,
    },
    # ... 扩展到 15+ 维度
}
```

**预设维度集**：
```python
PRESETS: dict[str, list[str]] = {
    "4d":  ["Defense", "Alpha", "SMB", "Theme"],
    "8d":  ["Defense", "Alpha", "SMB", "Theme", "CashFlow", "Leverage", "Efficiency", "Liquidity"],
    "15d": ["Defense", "Alpha", "SMB", "Theme", "VolumePrice", "VolatilityRisk",
            "Pattern", "Trend", "Volume", "Technical", "Dividend",
            "Growth", "Macro", "Sector", "Flow", "Liquidity"],
}
```

**核心 API**：

```python
def load_dimensions(
    dims: list[str],
    start: str = "2026-01-01",
    end: str = "2026-07-01",
    cache_dir: str = "data_cache",
) -> dict[str, dict[str, pd.DataFrame]]:
    """
    加载指定维度列表的所有因子。
    返回 {维度名: {因子名: DataFrame(date×symbol)}}
    示例: load_dimensions(PRESETS["4d"])
          load_dimensions(PRESETS["15d"])
    """

def get_preset(preset_name: str) -> list[str]:
    """获取预设维度列表。"""
```

### 3.2 `dim_scorer.py` — 维度得分合成 ~300 行

**职责**：
- 对每个维度的子因子做横截面 z-score 标准化
- 处理符号反转（`invert` 列表中的因子取负值）
- 等权/ICIR加权/PCA 合成
- 输出 `date × dimension` 得分面板

**核心 API**：

```python
def compute_dim_scores(
    factor_panels: dict[str, dict[str, pd.DataFrame]],
    dim_config: dict[str, dict] = DIMENSION_FACTOR_MAP,
    method: str = "ew",
    winsorize: float = 5.0,
) -> pd.DataFrame:
    """
    对指定维度集的每个维度，合成复合得分。
    返回 DataFrame(date × dim)，其中 dim 是维度名。

    方法:
      - "ew":  等权合成
      - "icir": 按已计算的 ICIR 加权
      - "pca": PC1 作为维度得分（因子高度相关时）
    """

def get_latest_scores(
    scores: pd.DataFrame,
    n_days: int = 5,
) -> pd.DataFrame:
    """取最近 N 天的维度得分快照。"""

def get_dim_trend(
    scores: pd.DataFrame,
    windows: list[int] = [5, 20, 60],
) -> pd.DataFrame:
    """
    计算每个维度在不同窗口上的趋势方向。
    返回 {dim: {window: change}} 增量/方向。
    """

def compute_score_percentile(
    scores: pd.DataFrame,
    lookback: int = 252,
) -> pd.DataFrame:
    """计算每个维度在历史滚动窗口中的百分位位置。"""
```

### 3.3 `four_dim_report.py` — 市场评估报告 ~300 行

**职责**：
- 端到端流水线：加载因子 → 合成得分 → 快照 → 趋势 → 报告
- 支持多维度集：**4 维顶层摘要 + 15 维详细展开**
- 输出 Markdown 报告 + CSV 数据 + 图表
- 整合到 `run_all.py`

**报告结构**：

```
1. 核心 4 维快照         ← 一页纸摘要
2. 15 维详细展开          ← 每个维度的子因子贡献
3. 维度趋势 (5d/20d/60d) ← 方向与速度
4. 市场状态判断           ← 基于 regim/market_state
5. 配置建议               ← 基于维度得分 + 趋势
```

**核心 API**：

```python
def assess_market(
    preset: str = "4d",          # "4d" 顶层 / "15d" 详细
    start: str = "2026-01-01",
    end: str = "2026-07-01",
    out_dir: str | None = None,
) -> dict:
    """
    完整流水线:
    1. factor_loader.load_dimensions(dims)
    2. dim_scorer.compute_dim_scores(factors)
    3. 计算快照 + 趋势
    4. 生成 report.md + CSV
    """

def report_to_markdown(
    result: dict,
    preset: str = "4d",
) -> str:
    """格式化为 Markdown。4d 模式显示 4 维摘要 + 可选 15 维附录。"""

def plot_dim_scores(
    scores: pd.DataFrame,
    out_dir: Path,
    title: str = "维度得分时间序列",
) -> list[str]:
    """维度得分时间序列图 (折线图+热力图)。"""
```

## 4. 与现有基础设施的集成

### 4.1 因子数据来源

| 来源 | 路径 | 使用方式 |
|------|------|---------|
| 缓存的 Parquet 因子 | `data_cache/factors/YYYY/MM-DD/factors.parquet` | 主来源 |
| 分红因子 | `factors/portfolio_dividend.py` | 独立计算后合并 |
| 技术因子 | `fast_batch_evaluator.make_factors()` | 需要时实时合成 |

`factor_loader` 核心逻辑复用 `fast_batch_evaluator._load_cached_factors()`。

### 4.2 已有维度定义的复用

| 已有代码 | 复用方式 |
|---------|---------|
| `evaluate_defense_alpha_theme.py` 的 `categorize()` | 从中提取因子→维度映射关系，整理为 `DIMENSION_FACTOR_MAP` |
| `charts.py` 的 `DIM_PROXIES` | 对照验证因子映射完整性 |
| `eight_dimensions.py` 的 `EIGHT_DIMENSIONS` | 参考维度的因子列表定义 |
| `regime/market_state.py` | 可选，用维度得分替代原输入进行市场状态分类 |

### 4.3 多维度集共存方案

同一份 `DIMENSION_FACTOR_MAP` 同时支持 4 维和 15+ 维：

```python
# 4 维 = 只取 4 个核心维度的因子
dim_scores_4d = compute_dim_scores(factors_4d)  # 4 columns

# 15 维 = 取全部维度的因子，但 4 个核心维度在报告中置顶
dim_scores_15d = compute_dim_scores(factors_15d)  # 15+ columns
```

报告中：
- **顶层**只显示 4 维（Defense, Alpha, SMB, Theme）
- **详细**展开到 15 维（可折叠/附录）

## 5. 输出格式

### 5.1 数据文件

```
data_cache/evaluation/market_analysis/<run_id>/
├── factor_values/           # 各维度子因子最新值
│   ├── Defense_factors.csv
│   ├── Alpha_factors.csv
│   └── Theme_factors.csv    # 等
├── dim_scores_4d.csv        # 4 维得分时间序列
├── dim_scores_15d.csv       # 15 维得分时间序列
├── dim_scores_latest.csv    # 最近一周维度得分 (4d + 15d)
├── dim_trends.csv           # 维度趋势 (5d/20d/60d 变动)
├── report_4d.md             # 4 维摘要报告
├── report_15d.md            # 15 维详细报告
├── dim_score_timeline.png   # 4 维得分时间序列图
├── dim_score_15d_heatmap.png # 15 维热力图
└── manifest.json            # Run 元数据
```

### 5.2 Markdown 报告模板 (4d 模式)

```markdown
# 四维度市场评估报告

## 1. 核心维度快照 (最近 5 个交易日)

| 维度 | 当前值 | 5d变动 | 20d变动 | 历史% | 子因子有效数 | 解读 |
|------|--------|--------|---------|-------|------------|------|
| Defense | +0.35 | +0.05 | -0.12 | 68% | 9/13 | 防御资产偏贵 |
| Alpha   | -0.22 | -0.08 | +0.15 | 35% | 7/14 | 进攻动量减弱 |
| SMB     | -0.45 | -0.12 | -0.30 | 22% | 3/3  | 小盘持续跑输 |
| Theme   | +0.52 | +0.18 | +0.40 | 82% | 8/12 | 题材异常活跃 |

## 2. 15 维详细展开 (4 维的补充维度)
| 维度 | 当前值 | 5d变动 | 解读 |
|------|--------|--------|------|
| VolumePrice | +0.28 | +0.10 | 量价配合良好 |
| Dividend   | -0.15 | -0.05 | 分红因子偏弱 (低利率环境) |
| VolatilityRisk | -0.30 | -0.08 | 波动率上升，风险偏好下降 |
| ... |

## 3. 市场状态判断
基于 4 维得分 + 历史百分位 + 趋势方向。

## 4. 配置建议
基于当前市场状态的资产配置方向。
```

## 6. 实施计划

### 6.1 模块清单

| # | 文件 | 估算行数 | 说明 |
|---|------|---------|------|
| 1 | `factor_loader.py` | ~250 | 因子加载 + 维度映射表 + 3 个预设 |
| 2 | `dim_scorer.py` | ~300 | z-score + 合成 + 趋势 + 百分位 |
| 3 | `four_dim_report.py` | ~300 | 端到端流水线 + 双模式报告 |
| 4 | 更新 `__init__.py` | ~15 | 导出新 API + 预设常量 |
| 5 | 更新 `run_all.py` | ~40 | 纳入统一入口，默认跑 4d |

总新增行数约 **900 行**。

### 6.2 实施顺序

1. **`factor_loader.py`** — 因子加载 + `DIMENSION_FACTOR_MAP` 映射表 + 预设定义
2. **`dim_scorer.py`** — z-score 标准化 + 三种合成方法 + 趋势/百分位
3. **`four_dim_report.py`** — 端到端流水线 + 双模式 Markdown 报告
4. 更新 `__init__.py` 和 `run_all.py` — 导出 + 统一入口

### 6.3 测试验证

- 每个模块独立可运行（`__main__`）
- `run_all.py` 执行后检查输出目录完整性
- 4d 模式 vs 15d 模式的核心 4 维得分一致
- 与 `eight_dimensions.py` 的评分结果做交叉验证


## 7. 因子可用性审核 (2026-07-02)

### 7.1 数据源审计

#### 生产级文件（5500+ stocks，全日期覆盖）

| 文件 | 关键因子 | 覆盖度 | 说明 |
|------|---------|-------|------|
| `factors_financial.parquet` | 19 列：price_1m, price_3m, pb/pe/ps_ratio, plrc_*, bbic, bull_power, dividend_yield_ratio, natural_log_of_mcap, non_linear_size, cube_of_size, close_max_div_min_1m | ✅ 4000-5600 stocks (68-99%) | momentum/mom_1y 列名存在但 0 notna |
| `factors_risk_factors.parquet` | 7 列：volatility_20/60, downside_risk, var_95_20, max_drawdown_20 | ✅ 4300-5287 stocks (77-95%) | volatility_120 不存在; beta_raw_extra 仅 5 notna |
| `factors_sentiment.parquet` | 7 列：ar, br, psy, force_index, vr, obv_slope, vmacd | ⚠️ 4352 stocks (ar/br/psy/force_index), 1169 (vr), 109 (obv_slope), 7 (vmacd) | obv_slope 和 vmacd 覆盖过低 |
| `factors_technical.parquet` | 6 列：body_ratio, upper/lower_shadow_ratio, close_location_value, close_open_ratio, high_low_ratio | ✅ 5491-5520 stocks (99%) | 高覆盖 |
| `factors_volume.parquet` | 5 列：cmf_20, mawvad, money_flow_20, volume_ratio_20, wvad | ✅ 5491-5513 stocks (99%) | 高覆盖 |

#### 批处理文件（42-46 stocks，2026-06-23 之后）

| 文件 | 关键因子 | 覆盖度 | 说明 |
|------|---------|-------|------|
| `factors_momentum.parquet` | 26 列：trix_5/10, cr_20, factor_momentum, cci_*, aroon_*, mass, price_1y, reversal_* | ⚠️ 45/46 stocks | 仅在后期日期可用 |
| `factors_barra.parquet` | non_linear_size_cs | ⚠️ 42/42 stocks | Barra 风格 |
| `factors_volatility.parquet` | volatility_120, variance_*, kurtosis_*, skewness_*, garman_klass, parkinson | ⚠️ 45/46 stocks | 波动率拓展 |
| `factors_return_derived.parquet` | price_momentum_strength, momentum_acceleration, log_return_*, reversal_10 | ⚠️ 45/46 stocks | 收益衍生 |
| `factors_gs_quant.parquet` | GS 量化因子 | ⚠️ 45/46 stocks | GS |

### 7.2 完全不可用的因子

| 因子 | 原分配维度 | 原因 |
|------|-----------|------|
| ACCRUAL | Defense | 不存在于任何文件 |
| retained_earnings | Defense | 不存在 |
| peg_ratio | Defense | 不存在 |
| dividend_consistency_3y | Defense, Dividend | 不存在 |
| momentum | Alpha | 列名存在，0 notna |
| mom_1y | Alpha | 列名存在，0 notna |
| vpin_20 | Alpha | 不存在 |
| obv_slope | Theme | 仅 109 notna |
| vmacd | Theme | 仅 7 notna |
| size | SMB | 不存在（使用 natural_log_of_market_cap 替代） |
| 所有 8D/15D 扩展因子 | CashFlow/Leverage/Efficiency/Liquidity/VolumePrice/Trend/Growth/Macro | 均不存在 |

### 7.3 修复内容

**Defense** 维度:
- 移除: ACCRUAL, retained_earnings, peg_ratio → 质量因子完全缺失
- 移除: volatility_120 → 仅批处理文件存在
- 移除: beta_raw_extra → 仅 5 notna
- 移除: dividend_consistency_3y → 不存在
- 保留: 10 个生产级因子 (pb/pe/ps_ratio, dividend_yield_ratio, close_max_div_min_1m, volatility_20/60, downside_risk, var_95_20, max_drawdown_20)

**Alpha** 维度:
- 移除: momentum, mom_1y → 0 notna
- 移除: price_1y, factor_momentum, trix_5/10, cr_20 → 仅批处理存在
- 移除: price_momentum_strength, momentum_acceleration → 仅批处理存在
- 移除: vpin_20 → 不存在
- 保留: 7 个生产级因子 (price_1m, price_3m, plrc_6/12/24, bbic, bull_power)
- 注意: 当前 Alpha 为纯价格动量维度，机构行为/聪明钱因子尚未接入

**SMB** 维度:
- 移除: size → 不存在
- 移除: non_linear_size_cs → 仅批处理存在
- 保留: 3 个生产级因子 (natural_log_of_market_cap, non_linear_size, cube_of_size)

**Theme** 维度:
- 移除: obv_slope → 仅 109/5534 notna
- 移除: vmacd → 仅 7/5534 notna
- 保留: 14 个生产级因子

**8D/15D 扩展维度**:
- 空维度 (保留框架): Leverage, Efficiency, Liquidity, VolumePrice, Trend, Growth, Macro
- 半空维度: CashFlow(1), VolatilityRisk(6), Pattern(3), Dividend(1), Flow(6)
- 完整维度: Sector(31 行业)
## 8. 数据质量修复记录 (2026-07-03)

### 8.1 核心 Bug 修复

#### Bug 1: `_detect_flat_dates_raw()` 调用不存在函数

**问题**: `_load_factor_panels()` 调用 `_detect_flat_dates_raw(raw)`，但该函数在重构中被替换为了 `_detect_flat_dates_raw_v2()`。运行时直接 NameError。

**修复**: 改为调用 `_detect_flat_dates_raw_v2(all_dirs)`，传入日期目录列表而非原始DataFrame。

**鉴证**: 修复后成功移除 14 个平板日期（2026-05-06 ~ 2026-05-29），这些日期的因素缓存被批处理管道损坏。

#### Bug 2: `_check_market_data_gaps()` 扫描全部市场数据

**问题**: 该函数比较 factor_dirs 与 ALL market_data 分区（2013年起），导致数千个"假空缺"日期被检测到。

**修复**: 在 gap-filling 代码中加入 s_dt / e_dt 日期范围过滤，只检测分析时间窗口内的空缺。

**鉴证**: 过滤后实际空缺日为 8 个（2026-06-01~06-05, 06-18, 06-22, 07-02），而非数千个。

#### Bug 3: OHLCV 回退计算未集成

**问题**: `_compute_missing_factor_panels()`、`_load_ohlcv_for_dates()`、`_compute_factors_from_ohlcv()` 函数已编写但从未被调用。

**修复**: 在 `_load_factor_panels()` 中集成 gap-filling 逻辑。

**鉴证**: 成功计算了 8 个空缺日期的 24 个因子面板。

### 8.2 当前限制

#### OHLCV 回退无法计算的因素

| 维度 | 不可回退的因素 | 原因 |
|------|---------------|------|
| Defense | pb_ratio, pe_ratio, ps_ratio, dividend_yield_ratio, close_max_div_min_1m | 需财务数据和估值 |
| SMB | natural_log_of_market_cap, non_linear_size, cube_of_size | 需市值数据 |
| Alpha | —（全部可从价格计算） | ✅ |
| Theme | —（全部可从量价计算） | ✅ |

### 8.3 市场评估结果（2026-05-01 → 2026-07-03）

| 指标 | 修复前 | 修复后 |
|------|-------|-------|
| 有效交易日 | 19（含损坏数据） | 41 个交易日 |
| 因子覆盖率 | 维度缺失 | Defense 10/10, Alpha 7/7, SMB 3/3, Theme 14/14 |
| 高 NaN 因子 | 多个 | 仅 1/69（vr） |
| 维度覆盖 | 部分可用 | 4/4 全部 100% |

#### 核心维度收益

| 维度 | 均值(%/d) | t值 | p值 | Nominal显著 |
|------|:--------:|:---:|:---:|:----------:|
| Defense | -0.02 | -0.21 | 0.833 | |
| Alpha | +0.76 | +2.32 | 0.027 | ● |
| SMB | -0.60 | -1.14 | 0.266 | |
| Theme | +0.27 | +1.67 | 0.106 | |

#### 近期趋势（最后 5 天 vs 前 5 天）

| 维度 | 趋势 (%/d) | 方向 |
|------|:---------:|:----:|
| Defense | +0.21 | ↑ 转防御强势 |
| Alpha | -2.16 | ↓ 动能衰竭 |
| SMB | +2.37 | ↑ 小盘猛烈反转 |
| Theme | +0.14 | → 中性 |

### 8.4 下一步计划

| # | 任务 | 优先级 | 说明 |
|---|------|-------|------|
| 1 | SMB 因子回退增强 | P2 | 从 market_data 估算市值 |
| 2 | 8D 空维度填充 | P3 | CashFlow/Leverage/Efficiency/Liquidity 需要财务数据 |
| 3 | 因子计算管道扩展 | P2 | 为 gap dates 自动触发批处理而非 OHLCV 回退 |
