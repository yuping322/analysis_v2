# eval-backtest 重构设计
> **状态**: 活跃 | **类别**: 架构 | **更新**: 2026-07-02

评估/回测/可视化模块的功能对标与架构治理。

> 对比基准：[AlphaPurify](https://github.com/) 的 `FactorAnalyzer` / `Exposures` / `AlphaPurifier` 三个核心模块。

---

## 1. 目标

| 维度 | 当前状态 | 目标状态 |
|------|---------|---------|
| 报告入口 | 出完整报告需跨 5 模块手动编排 | `FactorReport.run_all(factor, price) → 一个 HTML` |
| 可视化 | matplotlib 静态图 | Plotly 交互式，一次产出完整仪表盘 |
| 诊断工具 | 没有 cross-sectional 调试 | `trace()` 快照诊断 |
| 回测引擎 | 4 条独立代码路径 | 统一 Signal 抽象，一条路径 |
| 指标计算 | 两处独立实现 | 唯一实现 `calculate_metrics()` |
| 配置系统 | 3 种模式并存 | 统一 Pydantic 配置 |
| 命名冲突 | `data.py` + `data/` 用 importlib 黑魔法 | 重命名为 `panel_utils.py` |

---

## 2. 现状问题清单

### P0 — 用户感知到的体验问题

| # | 问题 | 涉及文件 |
|---|------|---------|
| P0-1 | 单因子完整报告无统一入口，需依次调用 QualityGate → Evaluator → single_factor_backtest → BacktestFramework → 再手动拼报告 | `evaluation/core.py`, `backtesting/engine.py`, `backtesting/framework.py` |
| P0-2 | 全项目只输出 matplotlib 静态 PNG，无法交互式探索 | `evaluation/reporting.py`, `visualization/charts.py` |
| P0-3 | 没有 cross-sectional 诊断工具（AlphaPurify 的 `trace()`） | （缺失功能） |
| P0-4 | 6 个图表函数在 `reporting.py` 和 `charts.py` 里各写了一遍，样式不同 | `evaluation/reporting.py`, `visualization/charts.py` |
| P0-5 | 因子相关性的可视化只有 matplotlib heatmap，没有时间序列 + 分布直方图 | `visualization/charts.py:plot_correlation_heatmap` |

### P1 — 代码重复/分裂导致维护负担

| # | 问题 | 涉及文件 |
|---|------|---------|
| P1-1 | 4 条回测路径：`single_factor_backtest`(vectorbt) / `daily_hold_backtest`(纯Python) / `csv_signal_backtest` / `run_sparse_backtest`，没有统一抽象 | `backtesting/engine.py`, `backtesting/sparse_signal.py` |
| P1-2 | `_extract_metrics()` 用 numpy 重算了一遍 sharpe/max_dd/vol，无视 `calculate_metrics()` | `backtesting/framework.py:293`, `backtesting/metrics.py:33` |
| P1-3 | `evaluation/data.py` 与 `evaluation/data/` 包名冲突，用 `importlib.util.spec_from_file_location` 黑魔法绕过 | `evaluation/data/__init__.py:1-22` |
| P1-4 | `create_summary_table()` 和 `EvaluationResult.summary()` 逐行相同地解包 QualityGateResult | `evaluation/reporting.py:396`, `evaluation/types.py:275` |
| P1-5 | `META_COLUMNS` / `CSV_NON_FACTOR_COLUMNS` 在两个文件各定义一次，26 个元素完全相同 | `evaluation/cli/loader.py:23`, `evaluation/cli/discovery.py:20` |
| P1-6 | `backtesting/engine.py`(498行) 和 `backtesting/framework.py`(449行) 都是"单因子回测"，但代码路径完全不同 | (见上) |

### P2 — 架构风格不一致

| # | 问题 | 涉及文件 |
|---|------|---------|
| P2-1 | 配置系统 3 种模式：dict+defaults / 裸dict+.get() / Pydantic | `quality_gate.py`, `core.py`, `cli/config.py` |
| P2-2 | `defaults.update(config or {})` 模板在 3 个类中各写一遍，没有基类 | `quality_gate.py:177`, `overfitting.py:38`, `fdr.py:35` |
| P2-3 | `win_rate` 在 4 个 dataclass 里含义各不相同（daily spread winning / trading days / portfolio daily return / round-trip） | `evaluation/types.py:248`, `core/types.py:418`, `backtesting/metrics.py:20`, `backtesting/trade_analyzer.py:33` |
| P2-4 | `DYNAMIC_THRESHOLDS` 在 `scoring.py` 和 `cli/config.py` 各自维护，版本不一致（9 维 vs 5 维） | `evaluation/scoring.py:24`, `evaluation/cli/config.py:61` |
| P2-5 | `backtesting/sparse_signal.py` 833 行，信号生成/组合状态/回测循环全混一起 | `backtesting/sparse_signal.py` |
| P2-6 | `evaluation/factor_comparison/commercial_compare.py` 811 行 | `evaluation/factor_comparison/commercial_compare.py` |

### 可视化功能差距

| 功能 | AlphaPurify | 当前 |
|------|------------|------|
| 单因子完整报告 | `run()` → `create_single_fac_full_sheet()` 一次调用 | 需手动编排 5 个模块 |
| IC 时序 + 滚动均值 + 红色参考线 | ✅ 一行一个 horizon | `reporting.py` 有但样式固定 |
| IC 累计和 | ✅ 看结构漂移 | ❌ |
| IC 自相关散点 | ✅ | ❌ |
| 收益日历热力图 (年×月) | ✅ 长/短/多空三组 | `reporting.py` 有但只输出月度 IC pivot |
| 季节性 alpha 分布 (月 box-whisker) | ✅ 12 组 box | ❌ |
| 统计指标热力图 (指标×周期) | ✅ | ❌ |
| **trace() 交叉截面快照** | ✅ heatmap+散点+贡献柱+权重哑铃 | ❌ |
| **行业收益率横向柱状图** | ✅ per-industry mean return | ❌ |
| 换手率散点+均值线 | ✅ | ❌ |
| **暴露时序 + 双轴收益图** | ✅ Exposures 模块 | ❌ (只有静态 heatmap) |
| **因子相关性三面板** (时序/均值/矩阵/直方图) | ✅ | ❌ (只有 plot_correlation_heatmap) |
| Q-Q 图 (IC normality) | ✅ | ✅ (但在 `reporting.py` 独立调用) |

---

## 3. P0 实施：统一报告入口 + 可视化升级

### 3.1 新增 `FactorReport` 顶层入口

文件位置：`analysis_v2/evaluation/factor_report.py`（新建）

```python
class FactorReport:
    """
    一站式单因子评估 + 回测 + 可视化入口。

    用法:
        report = FactorReport(
            factor_data=factor_panel,
            price_data=close_panel,
            factor_name="momentum_20d",
        )
        report.run()                    # IC + quantile + backtest 全算
        report.create_full_sheet()      # 产出单个 Plotly HTML

    对标 AlphaPurify 的 FactorAnalyzer.run() + create_single_fac_full_sheet()
    """
```

**内部编排流程：**

```
FactorReport.run()
├── Phase 1: 评估 (复用现有)
│   ├── QualityGate.validate_factor() → QualityGateResult
│   ├── FDRController.correct_multiple_testing() → FDRResult
│   ├── OverfittingDetector.detect_overfitting() → OverfittingResult
│   └── FactorScorer.score() → FactorScore
│
├── Phase 2: 回测 (统一入口，见 §4)
│   └── BacktestRunner.run() → UnifiedBacktestResult
│
├── Phase 3: 相关性 & 风格分析
│   ├── compute_factor_correlation() → FactorCorrelationResult
│   └── compute_factor_orthogonality() → orthogonality scores
```

```
FactorReport.create_full_sheet()
├── 面板 A: IC 分析 (4 行/每 horizon)
│   ├── IC 时序 + 滚动均线 + 均值参考线
│   ├── IC 累计和 (检测结构漂移)
│   ├── IC 自相关散点
│   └── IC Q-Q 图
│
├── 面板 B: 分档收益 (3 行/每周期)
│   ├── 多空累计收益曲线 (gross + net)
│   ├── 换手率散点 + 均值线
│   └── 季节性 alpha box-whisker (12 组)
│
├── 面板 C: 回测绩效 (3 行)
│   ├── 净值曲线 + benchmark 叠加 + 回撤区域
│   ├── 月度收益热力图 (年×月)
│   └── 滚动指标 (Sharpe/vol/drawdown/win rate)
│
├── 面板 D: 相关性 & 暴露 (2 行)
│   ├── 暴露时序 + 双轴收益 (纯因子组合)
│   └── 因子相关性矩阵热力图 + 分布直方图
│
├── 面板 E: 统计汇总 (1 行)
│   └── Heatmap: 指标 × (周期/horizon)
│
└── 面板 F: 行业分解 (条件，1-2 行)
    ├── 行业多空收益率横向柱状图
    └── 行业 IC 贡献 (weight-assigned)
```

### 3.2 Plotly 迁移

新增 `analysis_v2/visualization/plotly_charts.py`（新建）：

- 所有 Plotly 图表函数放这里
- 返回 `go.Figure`，支持 `staticPlot=True` (CI 渲染) 和 `return_fig=True` (交互调试)
- 统一色彩方案: 深绿色 = 收益曲线，红色虚线 = 参考线/均值，RdYlGn = 热力图
- 统一布局参数: 标题 Arial 24pt, 副标题 Arial 22pt, 坐标轴 Arial 18pt, Legend Arial 16pt

**图表函数清单：

```python
# IC 类
plot_ic_timeseries(ic_series, rolling_window=20) -> go.Figure
plot_ic_cumulative(ic_series) -> go.Figure
plot_ic_autocorrelation(factor_ranks) -> go.Figure
plot_ic_qq(ic_series) -> go.Figure
plot_ic_heatmap(monthly_ic_panel) -> go.Figure
plot_ic_stats_heatmap(ic_stats_panel) -> go.Figure

# 收益类
plot_cumulative_returns(returns_dict, period, cost_adj=False) -> go.Figure
plot_turnover_scatter(turnover_series, period) -> go.Figure
plot_seasonal_box(monthly_returns, period) -> go.Figure

# 回测类
plot_equity_drawdown(equity, benchmark=None) -> go.Figure
plot_monthly_returns_heatmap(returns) -> go.Figure
plot_rolling_metrics(returns, window=60) -> go.Figure

# 暴露/相关类
plot_exposure_returns(exposure_df, cumulative_returns_df) -> go.Figure
plot_correlation_matrix(corr_matrix, names) -> go.Figure
plot_correlation_histograms(corr_series_dict) -> go.Figure

# 行业类
plot_industry_ic_contributions(industry_ic_dict) -> go.Figure
plot_industry_returns_bar(industry_returns) -> go.Figure

# 汇总类
plot_stats_heatmap(stats_panel) -> go.Figure

# 布局辅助
make_single_col_layout(n_rows, title) -> go.Figure   # 单列多行布局
```

**不应删除现有的 `visualization/charts.py`**：它被 `BacktestFramework._generate_charts()` 和 CLI `viz.py` 使用，删除会破坏现有调用。重构策略：
- 新建 `plotly_charts.py` 作为新的图表主力
- `FactorReport` 使用 Plotly
- `charts.py` 标记 `# deprecated`，其使用者改成调 `plotly_charts.py` 的 `to_image()` 方法（Plotly 可以导出静态 PNG）

### 3.3 `trace()` Cross-Sectional 诊断

新增 `analysis_v2/evaluation/trace.py`（新建，对标 AlphaPurify `FactorAnalyzer.trace()`）

```python
def trace_snapshot(
    factor_panel: pd.DataFrame,
    price_panel: pd.DataFrame,
    date: str,
    n_quantiles: int = 5,
    position: str = "l",     # "l"=top quantile long, "s"=bottom quantile short
    n_dates: int = 5,        # ±2 天窗围绕 target date
) -> go.Figure:
    """
    交叉截面快照诊断：

    报告布局 (n_bins 行，每行 4 列)：
    ├── 列 0: 收益热力图 — date × quantile 的净收益矩阵
    ├── 列 1: 权重-收益散点 — 每支股票 (weight, return) 散点，按收益着色
    ├── 列 2: 收益贡献柱状图 — weight * return 按股票排序
    └── 列 3: 换仓权重哑铃 — rebalance 前后 weight 变化 (仅 reb 日)

    使用场景：
    - 因子某天异常回撤，快速定位哪些持仓股票导致的
    - 验证 rebalance 日的换手是否合理
    - 检查是否有单一股票主导组合收益
    """
```

关键细节：
- 散点图的 marker text = stock symbol（hover 可见）
- 使用 scipy 计算 quantile 归一化
- rebalance 日才显示权重哑铃图（非 reb 日显示红色 `no_rebalance` 占位符）
- 权重哑铃：圈=旧权重，菱形=新权重，线连接

### 3.4 现有 `evaluation/reporting.py` 处理

- 保持不变但整体标记 `# deprecated since vX`
- 现有调用方不改，仅新增 `plotly_charts.py` 和 `FactorReport` 作为新入口

---

## 4. P1 实施：消除重复代码

### 4.1 统一回测引擎

目标：4 条路径 → 1 条路径。

**设计原则**：所有回测统一到 **Signal 抽象**：

```python
# 新增: analysis_v2/backtesting/runner.py

@dataclass
class BacktestConfig:
    initial_capital: float = 1_000_000
    commission: float = 0.0003
    slippage: float = 0.0003
    stamp_tax: float = 0.001
    stamp_tax_direction: str = "sell"   # "buy" | "sell" | "both"
    t_plus_1: bool = True
    rebalance_freq: str = "M"           # "D" | "W" | "M" | "Q" | "H" | "Y"

@dataclass
class UnifiedBacktestResult:
    """统一回测结果，替代 BacktestResult + BacktestMetrics 分散定义"""
    # 收益
    equity_curve: pd.Series
    daily_returns: pd.Series
    total_return: float
    annual_return: float
    volatility: float     # 年化

    # 风险调整收益
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float

    # 风险
    max_drawdown: float   # 负数
    var_95: float
    cvar_95: float

    # 交易
    win_rate: float        # 组合日收益率 > 0 比例
    profit_factor: float
    turnover: float        # 平均换手率

    # 参考
    benchmark: BenchmarkMetrics | None

    # 扩展
    trade_analysis: TradeAnalysisResult | None
    period_breakdown: PeriodBreakdown | None
    rolling_metrics: RollingMetrics | None
    significance: SignificanceResult | None

    def summary(self) -> pd.DataFrame: ...
    def to_dict(self) -> dict: ...


class BacktestRunner:
    """
    统一回测入口。根据输入类型内部分发：

    - factor panel → quantile 分档 → vectorbt 回测 (原 engine.py)
    - signal mask + factor → SparseSignal 回测 (原 run_sparse_backtest)
    - signal list (CSV) → daily_hold 回测 (原 daily_hold_backtest)

    但输出统一为 UnifiedBacktestResult。
    """

    def run(
        self,
        ohlcv: pd.DataFrame,
        *,
        factor: pd.DataFrame | None = None,
        signals: pd.DataFrame | None = None,   # True/False mask
        signal_list: dict[str, list[str]] | None = None,  # date → codes
        config: BacktestConfig | None = None,
        benchmark: pd.Series | None = None,
        n_quantiles: int = 5,
    ) -> UnifiedBacktestResult:
        ...
```

**迁移策略：**

1. 新增 `runner.py` + `runner_types.py`（`UnifiedBacktestResult` + `BacktestConfig`）
2. `BacktestRunner.run()` 内部先改调 `engine.single_factor_backtest()` 和 `sparse_signal.run_sparse_backtest()`，用 adapter 转成 `UnifiedBacktestResult`
3. 标注 `engine.py` / `sparse_signal.py` / `framework.py` 为 deprecated
4. `FactorReport` 只调 `BacktestRunner` 不直接调旧引擎
5. 后续逐步内联 adapter 逻辑，最终删除旧引擎

### 4.2 消除 `_extract_metrics()` 重复

**现状**：`backtesting/framework.py:293` 的 `_extract_metrics()` 用 numpy 独立算了一遍指标。

**动作**：
- `_extract_metrics()` 改为调 `metrics.calculate_metrics()`，返回 `UnifiedBacktestResult`（或 `BacktestMetrics`）
- `framework.py` 标注 deprecated，不应有新调用方

### 4.3 解决 `evaluation/data.py` 命名冲突

**动作**：

1. 将 `evaluation/data.py` → `evaluation/panel_utils.py`
2. 更新 `evaluation/data/__init__.py` → 删除 importlib 黑魔法，改为正常：
   ```python
   from analysis_v2.evaluation.panel_utils import (
       build_factor_panel,
       build_returns_panel,
       align_panels,
       panel_to_multiindex,
       multiindex_to_panel,
   )
   ```
3. `evaluation/__init__.py` 的 import 路径同步更新
4. 全局搜索 `from analysis_v2.evaluation.data import` 替换为 `from analysis_v2.evaluation.panel_utils import`
5. 删除 `evaluation/data.py`

### 4.4 消除扁平化代码重复

**现状**：`reporting.py:create_summary_table()` 和 `types.py:EvaluationResult.summary()` 逐行解包相同字段。

**动作**：
- `create_summary_table()` 改为调 `result.summary()` 的 `EvaluationResult` 版本
- 保留接口兼容性（`create_summary_table` 仍接受 `QualityGateResult | EvaluationResult`，内部转到 `.summary()`）

### 4.5 常量去重

**动作**：
- 在 `evaluation/_constants.py`（新建）定义 `META_COLUMNS` 和 `CSV_NON_FACTOR_COLUMNS`
- `loader.py` 和 `discovery.py` 从 `_constants` import

---

## 5. P2 实施：架构统一

### 5.1 统一配置系统

新增 `analysis_v2/core/eval_config.py`（新建）：

```python
from pydantic import BaseModel, Field

class ICRetryConfig(BaseModel):
    """IC 分析配置，合并 ic_stability.py 和 quality_gate.py 的参数"""

class GroupReturnConfig(BaseModel):
    """分档收益配置"""

class StabilityConfig(BaseModel):
    """稳定性分析配置"""

class CapacityConfig(BaseModel):
    """容量分析配置"""

class QualityGateConfig(BaseModel):
    """合并 quality_gate.py / overfitting.py / fdr.py 的 config dict 为统一 pydantic model"""
    ic: ICRetryConfig = Field(default_factory=ICRetryConfig)
    group: GroupReturnConfig = Field(default_factory=GroupReturnConfig)
    stability: StabilityConfig = Field(default_factory=StabilityConfig)
    capacity: CapacityConfig = Field(default_factory=CapacityConfig)

class FactorReportConfig(BaseModel):
    """FactorReport 的完整配置"""
    quality_gate: QualityGateConfig = Field(default_factory=QualityGateConfig)
    backtest: BacktestConfig = Field(default_factory=BacktestConfig)
    # ... 其他配置项
```

**迁移策略**：逐模块替换。`QualityGate(config: dict)` → `QualityGate(config: QualityGateConfig)`，旧 dict 调用方用 `QualityGateConfig().dict()` 或直接传 pydantic model。

### 5.2 抽公共配置基类

新增 `analysis_v2/core/config_base.py`：

```python
class ConfigurableMixin:
    """消除 quality_gate/overfitting/fdr 里 3 处重复的 defaults.update 模板"""

    @classmethod
    @abstractmethod
    def get_default_config(cls) -> dict: ...

    def _init_config(self, config: dict | None) -> dict:
        defaults = self.get_default_config()
        if config:
            defaults.update(config)
        return defaults
```

`QualityGate` / `OverfittingDetector` / `FDRController` 改为 `ConfigurableMixin` 子类，`__init__` 只保留一行 `self.config = self._init_config(config)`。

最终目标：全部迁移到 Pydantic 后删除 `ConfigurableMixin`。

### 5.3 `win_rate` 语义消歧

| 当前 dataclass | 字段 | 语义 | 建议重命名 |
|---------------|------|------|-----------|
| `RollingMonitorResult` | `win_rate` | 多空日收益 > 0 比例 | `spread_daily_win_rate` |
| `BacktestResult` (core/types) | `win_rate` | vectorbt 计算的交易日胜率 | `trading_day_win_rate` |
| `BacktestMetrics` | `win_rate` | 组合日收益 > 0 比例 | `daily_win_rate` |
| `TradeAnalysisResult` | `win_rate` | 完成交易的胜率 | `round_trip_win_rate` |

**动作**：
- `UnifiedBacktestResult.win_rate` = 组合日收益 > 0（最常用语义）
- `UnifiedBacktestResult.trade_win_rate` = round-trip 胜率
- 旧 dataclass 不改（避免 break），仅新 `UnifiedBacktestResult` 遵循此规范

### 5.4 `DYNAMIC_THRESHOLDS` 统一源

- `cli/config.py:ScoringConfig.thresholds` 作为唯一源（Pydantic）
- `scoring.py` 改为导入 `ScoringConfig` 的默认值

### 5.5 大文件拆分

| 文件 | 当前行数 | 拆分方案 |
|------|---------|---------|
| `backtesting/sparse_signal.py` | 833 | `sparse_signal/signals.py` (信号生成) + `sparse_signal/state.py` (PortfolioState) + `sparse_signal/backtest.py` (回测循环)，用 `__init__.py` 重导出保持兼容 |
| `evaluation/factor_comparison/commercial_compare.py` | 811 | `commercial_compare/core.py` (compute) + `commercial_compare/pipeline.py` (编排) + `commercial_compare/report.py` |
| `evaluation/family_map.py` | 775 | 保留（数据驱动文件） |
| `evaluation/quality_gate.py` | 605 | `quality_gate/ic.py` + `quality_gate/group.py` + `quality_gate/stability.py` + `quality_gate/capacity.py`，`__init__.py` 重导出 |
| `evaluation/overfitting.py` | 557 | `overfitting/comparison.py` + `overfitting/stability.py` + `overfitting/robustness.py` + `overfitting/walk_forward.py` |

---

## 6. 可视化升级详细方案

### 6.1 颜色 / 布局统一

```python
# analysis_v2/visualization/theme.py (新建)

# 颜色方案
COLOR_PROFIT      = "rgb(0,80,40)"      # 深绿色：收益/多头曲线
COLOR_PROFIT_LINE = "rgb(0,120,60)"     # 绿色：净值曲线
COLOR_LOSS        = "rgb(180,40,40)"    # 红色：亏损/空头
COLOR_BENCHMARK   = "rgb(80,80,80)"     # 灰色：基准
COLOR_MEAN_LINE   = "rgb(200,50,50)"    # 红色虚线：均值/参考线
COLOR_FILL_ALPHA  = 0.15

# 热力图
HEATMAP_COLORSCALE = "RdYlGn"

# 字体
FONT_FAMILY = "PingFang SC, Microsoft YaHei, Arial, sans-serif"
FONT = dict(
    title_size    = 24,
    subtitle_size = 22,
    axis_title    = 18,
    legend        = 16,
    tick          = 14,
    annotation    = 12,
)

# 布局常数
ROW_CONTENT_PX = 550
ROW_GAP_PX     = 350
```

### 6.2 图表优先级

| 优先级 | 图表 | 依赖 |
|--------|------|------|
| **Phase A** (立即) | `plot_ic_timeseries`, `plot_cumulative_returns`, `plot_equity_drawdown`, `plot_stats_heatmap`, `plot_monthly_returns_heatmap` | 无 |
| **Phase B** (紧随) | `plot_ic_cumulative`, `plot_ic_autocorrelation`, `plot_ic_qq`, `plot_turnover_scatter`, `plot_seasonal_box`, `plot_rolling_metrics` | Phase A |
| **Phase C** (进阶) | `plot_exposure_returns`, `plot_correlation_matrix`, `plot_correlation_histograms` | `factor_correlation.py` 对接 |
| **Phase D** (完整) | `plot_industry_ic_contributions`, `plot_industry_returns_bar`, trace() | 行业数据 |

### 6.3 FactorReport 数据结构

```python
@dataclass
class FactorReportResult:
    """一次 run_all() 的完整产出"""
    factor_name: str
    factor_id: str

    # 评估
    quality_gate: QualityGateResult
    fdr: FDRResult | None
    overfitting: OverfittingResult | None
    score: FactorScore | None

    # 回测
    backtest: UnifiedBacktestResult

    # 额外分析
    correlation: FactorCorrelationResult | None
    orthogonality: dict | None

    # 报告输出
    def to_full_sheet(self, output_path: str | None = None) -> go.Figure: ...
    def to_ic_sheet(self) -> go.Figure: ...
    def to_return_sheet(self, position: str = "ls") -> go.Figure: ...
    def to_html(self, path: str) -> None: ...
    def to_json(self, path: str) -> None: ...
```

---

## 7. 文件变更清单

### 新增文件

| 文件 | 说明 |
|------|------|
| `analysis_v2/evaluation/factor_report.py` | FactorReport 统一入口，编排评估+回测+报告 |
| `analysis_v2/evaluation/trace.py` | cross-sectional 快照诊断 |
| `analysis_v2/evaluation/panel_utils.py` | 从 evaluation/data.py 重命名而来 |
| `analysis_v2/evaluation/_constants.py` | META_COLUMNS / CSV_NON_FACTOR_COLUMNS 常量 |
| `analysis_v2/backtesting/runner.py` | BacktestRunner 统一回测入口 + UnifiedBacktestResult |
| `analysis_v2/backtesting/runner_types.py` | BacktestConfig + UnifiedBacktestResult 定义 |
| `analysis_v2/visualization/plotly_charts.py` | 所有 Plotly 图表函数 |
| `analysis_v2/visualization/theme.py` | 统一配色/字体/布局常量 |
| `analysis_v2/core/eval_config.py` | 统一 Pydantic 配置 |
| `analysis_v2/core/config_base.py` | ConfigurableMixin 过渡基类 |
| `docs/eval-backtest-refactor-design.md` | 本文档 |

### 修改文件

| 文件 | 变更 |
|------|------|
| `evaluation/__init__.py` | 加 FactorReport, trace_snapshot 导出；更新 data → panel_utils import |
| `evaluation/data/__init__.py` | 删除 importlib 黑魔法，正常 import |
| `evaluation/reporting.py` | 顶部加 `# deprecated` 标记，加导入兼容层 |
| `evaluation/types.py` | `EvaluationResult.summary()` 改为 FactorReportResult 的内部实现 |
| `evaluation/scoring.py` | DYNAMIC_THRESHOLDS 改为从 cli/config 导入 |
| `evaluation/cli/loader.py` | META_COLUMNS 从 _constants 导入 |
| `evaluation/cli/discovery.py` | CSV_NON_FACTOR_COLUMNS 从 _constants 导入 |
| `evaluation/quality_gate.py` | 继承 ConfigurableMixin（过渡） |
| `evaluation/overfitting.py` | 继承 ConfigurableMixin（过渡） |
| `evaluation/fdr.py` | 继承 ConfigurableMixin（过渡） |
| `backtesting/__init__.py` | 加 BacktestRunner, UnifiedBacktestResult 导出 |
| `backtesting/framework.py` | `_extract_metrics()` 改为调 `calculate_metrics()` |
| `visualization/__init__.py` | 加 plotly_charts 导出 |
| `visualization/charts.py` | 顶部加 `# deprecated` 标记 |

### 删除文件（最终状态，非立即）

| 文件 | 说明 |
|------|------|
| `evaluation/data.py` | 重命名为 panel_utils.py |

---

## 8. 实施计划

### Phase 1: 地基（1-2 周）

- [ ] 新建 `core/eval_config.py`（统一 Pydantic 配置）
- [ ] 新建 `core/config_base.py`（ConfigurableMixin 过渡）
- [ ] 新建 `visualization/theme.py`
- [ ] 新建 `visualization/plotly_charts.py` Phase A 图表
- [ ] 新建 `backtesting/runner_types.py`

### Phase 2: 消除重复（1 周）

- [ ] `evaluation/data.py` → `panel_utils.py` 重命名
- [ ] `data/__init__.py` importlib 黑魔法 → 正常 import
- [ ] `_constants.py` + loader/discovery 去重
- [ ] `_extract_metrics()` → `calculate_metrics()` 统一
- [ ] `create_summary_table()` → `EvaluationResult.summary()` 统一

### Phase 3: 统一回测（1-2 周）

- [ ] `BacktestRunner` + `UnifiedBacktestResult` 实现
- [ ] 内部适配现有 4 条路径，输出统一类型
- [ ] `FactorReport` 只调 `BacktestRunner`
- [ ] 标注旧引擎 deprecated

### Phase 4: 报告 + 可视化（2 周）

- [ ] `FactorReport.run_all()` 实现
- [ ] Phase A+B 图表函数
- [ ] `create_full_sheet()` 完整仪表盘
- [ ] `trace()` 实现

### Phase 5: 架构统一（后续）

- [ ] Phase C+D 图表
- [ ] Pydantic 配置全量迁移
- [ ] `config_base.py` 删除
- [ ] 大文件拆分（sparse_signal, quality_gate, commercial_compare）
- [ ] `win_rate` 语义沉淀到 `UnifiedBacktestResult`
