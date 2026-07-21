# Strategy Layer Design — 补全 analysis_v2 的策略级分析盲区
> **状态**: 活跃 | **类别**: 领域设计 | **更新**: 2026-07-02

**来源**: QuantGPT `output/strategy_map_analysis/` 的 10 份报告
**目标**: 将 QuantGPT 的策略级分析能力移植到 analysis_v2，不重复已有功能
**日期**: 2026-06-20

---

## 1. 现状对比

| 能力 | QuantGPT `strategy_map_analysis` | analysis_v2 现状 | 结论 |
|------|----------------------------------|-----------------|------|
| 因子相关性 + 冗余检测 | `01_correlation_clustering.md` | `factor_correlation.py` ✅ | **已有，更强** |
| 因子正交化 | 报告中建议 | `orthogonality.py` ✅ | **已有** |
| 因子家族映射 | 报告中聚类 | `family_map.py` 9家族 ✅ | **已有，更强** |
| 组合优化 (MV/RP/MD) | `02_portfolio_construction.md` | `backtesting/optimization.py` ✅ | **已有** |
| 多策略比较 | `03_pairwise_overlap.md` | `strategy_comparator.py` ✅ | **已有** |
| Brinson + 因子归因 | `08_attribution_framework.md` L0/L2 | `backtesting/attribution.py` ✅ | **已有基础** |
| 因子监控 (IC衰减) | `09_monitoring_system.md` 部分 | `monitoring.py` ✅ | **已有基础** |
| **策略生命周期漏斗** | `06_lifecycle_funnel.md` | ❌ 不存在 | **新增** |
| **Regime × 策略热力图** | `04_regime_heatmap.md` | ❌ 不存在 | **新增** |
| **拥挤度仪表盘 (5维)** | `07_crowding_dashboard.md` | ❌ 不存在 | **新增** |
| **小盘低波专项拥挤** | `10_smallcap_crowding.md` | ❌ 不存在 | **新增** |
| **L3 选股归因 + L4 成本归因** | `08_attribution_framework.md` | ❌ 不存在 | **扩展 attribution.py** |
| **R1/R2/R3 策略级监控 + 应急SOP** | `09_monitoring_system.md` | ❌ 不存在 | **扩展 monitoring.py** |
| 生产路线图 | `05_production_roadmap.md` | ❌ 不存在 | **文档，不做代码** |

---

## 2. 新增模块设计

### 2.1 策略生命周期漏斗 (`evaluation/strategy_lifecycle/`)

**回答的问题**: 我的策略卡在哪个阶段？有多少通过了验证但没进入生产？

```
analysis_v2/evaluation/strategy_lifecycle/
├── __init__.py          # 公开 API
├── funnel.py            # 漏斗计算 + 断流点分析
├── tracker.py           # 策略状态追踪 (Research → Verified → Production → Live)
├── reporter.py          # ASCII 漏斗图 + 滞留明细报告
└── config.py            # 阶段定义 + 晋升条件
```

**核心数据结构**:

```python
@dataclass
class StrategyLifecycle:
    name: str
    stage: Literal["research", "verified", "production", "live"]
    profit_potential: int          # 1-5 赚钱潜力
    stuck_reason: str              # 滞留原因
    stuck_since: datetime | None   # 滞留时长
    evidence: dict[str, Any]       # 关键证据 (Sharpe, OOS pass, etc.)
    bottleneck: str                # 瓶颈分类: "data_infra" | "no_pipeline" | "no_live_channel" | "strategy_flaw"

@dataclass
class FunnelReport:
    stages: dict[str, list[StrategyLifecycle]]
    conversion_rates: dict[tuple[str, str], float]
    bottleneck_analysis: dict[str, list[str]]
    stuck_strategies: list[StrategyLifecycle]
    recommendations: list[str]
```

**关键函数**:

```python
def compute_funnel(strategies: list[StrategyLifecycle]) -> FunnelReport
def render_funnel_ascii(report: FunnelReport) -> str
def find_bottleneck(report: FunnelReport) -> dict[str, Any]
```

**依赖**: 无外部依赖，纯 Python + dataclasses。

---

### 2.2 Regime 分析 (`evaluation/regime/`)

**回答的问题**: 我的策略在牛市/熊市/震荡/高波动中分别表现如何？

```
analysis_v2/evaluation/regime/
├── __init__.py
├── classifier.py        # 市场状态分类 (牛市/熊市/震荡/高波动)
├── heatmap.py           # Regime × Strategy 热力图 + 评分
├── all_weather.py       # 全天候策略检测 + 极端依赖检测
└── config.py            # Regime 阈值定义
```

**核心数据结构**:

```python
@dataclass
class RegimeConfig:
    bull_threshold: float = 0.20        # 年化 >20% = 牛市
    bear_threshold: float = -0.15       # 年化 <-15% = 熊市
    high_vol_percentile: float = 0.80   # 波动率 >80%分位 = 高波动
    lookback_days: int = 60

class Regime(Enum):
    BULL = "bull"
    BEAR = "bear"
    SIDEWAYS = "sideways"
    HIGH_VOL = "high_vol"

@dataclass
class RegimeHeatmap:
    matrix: pd.DataFrame                # strategy × regime 评分矩阵
    all_weather: list[str]              # 全天候策略 (4 regime 均 >= 0)
    extreme_dependent: list[str]        # 极端依赖策略 (仅1个 regime 有效)
    top5_regime_exposure: dict[str, float]  # Top5 组合在各 regime 的预期表现
```

**关键函数**:

```python
def classify_regime(
    market_returns: pd.Series,
    config: RegimeConfig | None = None,
) -> pd.Series  # date -> Regime

def compute_regime_heatmap(
    strategy_returns: dict[str, pd.Series],
    regime_series: pd.Series,
    strategy_styles: dict[str, list[str]] | None = None,  # 策略风格标签，用于推断
) -> RegimeHeatmap

def render_heatmap_ascii(heatmap: RegimeHeatmap) -> str
```

**依赖**: `pandas`, `numpy`。

---

### 2.3 拥挤度分析 (`evaluation/crowding/`)

**回答的问题**: 我的多策略组合是否过度集中在少数风格/因子上？拥挤退出前能否预警？

```
analysis_v2/evaluation/crowding/
├── __init__.py
├── metrics.py           # 5 维度指标计算
│   ├── weight_concentration()     # HHI + CR_n
│   ├── style_exposure()           # 风格暴露集中度
│   ├── correlation_inflation()    # 相关性膨胀 R_avg / R_inflate
│   ├── volatility_expansion()     # 波动率膨胀 VE
│   └── liquidity_crowding()       # 流动性拥挤 (持仓重叠)
├── dashboard.py         # 综合评分 + ASCII 仪表盘
├── alerts.py            # 三级警报 (L1注意/L2警告/L3行动)
├── smallcap.py          # 小盘低波专项拥挤分析
├── reporter.py          # 日报/周报生成
└── config.py            # 阈值 + 权重配置
```

**核心数据结构**:

```python
@dataclass
class CrowdingMetrics:
    hhi: float                          # Herfindahl-Hirschman Index
    cr3: float                          # 前3策略权重占比
    cr5: float                          # 前5策略权重占比
    max_style_exposure: float           # 最大单一风格暴露
    style_exposures: dict[str, float]   # 各风格暴露
    r_avg: float                        # 平均策略间相关性
    r_inflate: float                    # 相关性膨胀倍数
    r_max: float                        # 最大策略间相关性
    ve: float                           # 波动率膨胀倍数
    overlap_ratio: float                # 持仓重叠度

@dataclass
class CrowdingScore:
    total: float                        # 0-100 综合评分
    components: dict[str, float]        # 各维度得分
    level: Literal["low", "medium", "high", "critical"]
    alerts: list[str]
    recommendations: list[str]

@dataclass
class SmallCapCrowdingReport:
    avg_correlation: float
    crowding_days_pct: float
    current_level: str
    crash_scenarios: pd.DataFrame       # 历史崩溃情景
    mitigation_plan: list[str]
```

**关键函数**:

```python
def compute_crowding_metrics(
    strategy_weights: dict[str, float],
    strategy_returns: dict[str, pd.Series],
    style_exposures: dict[str, dict[str, float]] | None = None,
    holdings_overlap: pd.DataFrame | None = None,
    window: int = 60,
) -> CrowdingMetrics

def compute_crowding_score(metrics: CrowdingMetrics) -> CrowdingScore

def render_dashboard_ascii(score: CrowdingScore, metrics: CrowdingMetrics) -> str

def analyze_smallcap_crowding(
    factor_returns: dict[str, pd.Series],
    smallcap_lowvol_factors: list[str],
) -> SmallCapCrowdingReport
```

**依赖**: `pandas`, `numpy`, `scipy`。

---

### 2.4 扩展归因 (`backtesting/attribution.py` 追加)

**已有**: Brinson (`brinson_attribution`) + 因子归因 (`factor_attribution`)
**追加**:

```python
# ── L3: 选股能力归因 ──
@dataclass
class StockSelectionAttribution:
    strategy_name: str
    total_selection: float
    top_stocks: list[dict]          # [{code, weight, contribution}]
    bottom_stocks: list[dict]
    t_stat: float
    p_value: float
    hit_rate: float
    win_loss_ratio: float

def stock_selection_attribution(
    strategy_returns: pd.Series,
    factor_attrib: FactorAttribution,   # L2 结果
    holdings: pd.DataFrame,             # date × stock 持仓权重
    stock_returns: pd.DataFrame,        # date × stock 日收益
) -> StockSelectionAttribution


# ── L4: 交易成本归因 ──
@dataclass
class TransactionCostAttribution:
    strategy_name: str
    turnover: float
    total_cost: float
    impact_cost: float
    commission: float
    stamp_tax: float
    slippage: float
    cost_as_pct_of_return: float

def transaction_cost_attribution(
    trades: pd.DataFrame,               # 逐笔成交记录
    nav_series: pd.Series,              # 策略净值
    config: dict | None = None,
) -> TransactionCostAttribution


# ── 日内/隔夜拆分 ──
@dataclass
class IntradayOvernightSplit:
    strategy_name: str
    overnight_return: float
    intraday_return: float
    attributed_return: float            # 按策略类型归属的收益
    overnight_pct: float
    intraday_pct: float

def split_intraday_overnight(
    daily_returns: pd.Series,
    open_prices: pd.Series,
    close_prices: pd.Series,
    strategy_type: Literal["overnight_signal", "intraday_signal", "overnight_hold"],
) -> IntradayOvernightSplit


# ── 跨策略重叠归因 (prorate) ──
def prorate_overlap(
    stock_returns: pd.Series,
    style_exposures: pd.DataFrame,
    strategy_positions: dict[str, pd.Series],
    unique_threshold: float = 0.90,
) -> dict[str, dict]:
    """按仓位比例分配重叠持仓的归因。"""
```

---

### 2.5 扩展监控 (`evaluation/monitoring.py` 追加)

**已有**: `FactorMonitor` — IC 衰减、覆盖率、换手率、分布漂移、连续亏损
**追加**: 策略级 R1/R2/R3 三线监控 + 应急 SOP

```python
# ── 策略级监控 ──
@dataclass
class StrategyHealth:
    strategy_name: str
    r1_performance: Literal["green", "yellow", "red"]   # Rolling Sharpe / IC
    r2_risk: Literal["green", "yellow", "red"]           # Rolling MDD / Vol
    r3_logic: Literal["green", "yellow", "red"]          # 策略特有逻辑
    overall: Literal["green", "yellow", "red"]
    details: dict[str, Any]

class StrategyMonitor:
    """策略级 R1/R2/R3 三线监控器"""

    def __init__(self, config: dict | None = None): ...

    def check_r1_performance(
        self, returns: pd.Series, window: int = 60
    ) -> tuple[str, float]: ...

    def check_r2_risk(
        self, returns: pd.Series, window: int = 252
    ) -> tuple[str, float]: ...

    def check_r3_logic(
        self, strategy_name: str, factor_values: pd.DataFrame,
        market_data: pd.DataFrame,
    ) -> tuple[str, str]: ...

    def evaluate(self, strategy_name: str, returns: pd.Series,
                 factor_values: pd.DataFrame | None = None,
                 market_data: pd.DataFrame | None = None) -> StrategyHealth: ...


# ── 应急 SOP ──
@dataclass
class EscalationAction:
    level: Literal["watch", "alarm", "critical"]
    action: Literal["reduce_50", "pause", "retire", "none"]
    reason: str
    recovery_condition: str

def determine_escalation(health: StrategyHealth) -> EscalationAction

def render_daily_check_ascii(healths: list[StrategyHealth]) -> str
```

---

## 3. 文件结构总览

```
analysis_v2/evaluation/
├── strategy_lifecycle/          # [NEW] 策略生命周期漏斗
│   ├── __init__.py
│   ├── funnel.py
│   ├── tracker.py
│   ├── reporter.py
│   └── config.py
├── regime/                      # [NEW] Regime 分析
│   ├── __init__.py
│   ├── classifier.py
│   ├── heatmap.py
│   ├── all_weather.py
│   └── config.py
├── crowding/                    # [NEW] 拥挤度分析
│   ├── __init__.py
│   ├── metrics.py
│   ├── dashboard.py
│   ├── alerts.py
│   ├── smallcap.py
│   ├── reporter.py
│   └── config.py
├── backtesting/attribution.py   # [EXTEND] +L3选股 +L4成本 +日内隔夜 +prorate
├── evaluation/monitoring.py     # [EXTEND] +StrategyMonitor +R1/R2/R3 +SOP
└── tests/
    ├── test_strategy_lifecycle.py
    ├── test_regime.py
    ├── test_crowding.py
    ├── test_attribution_extended.py
    └── test_monitoring_extended.py
```

---

## 4. 实现优先级

| 优先级 | 模块 | 理由 | 预估工时 |
|--------|------|------|---------|
| **P0** | `crowding/` | 直接解决 QuantGPT 发现的"假分散"核心问题，可立即用于诊断 | 3天 |
| **P1** | `regime/` | 补充策略在不同市场环境的表现评估，指导仓位调整 | 2天 |
| **P2** | `strategy_lifecycle/` | 解决"验证→生产"管道堵塞的可见性问题 | 1.5天 |
| **P3** | `attribution.py` 扩展 | L3/L4 归因 + 日内隔夜拆分，完善归因体系 | 2天 |
| **P4** | `monitoring.py` 扩展 | R1/R2/R3 + SOP，完善监控体系 | 2天 |

---

## 5. 与现有模块的关系

```
                    ┌──────────────────────────────┐
                    │   strategy_lifecycle (NEW)    │
                    │   追踪策略从研究到实盘的全流程  │
                    └──────────────┬───────────────┘
                                   │ 使用
                    ┌──────────────▼───────────────┐
                    │   regime (NEW)                │
                    │   市场状态分类 + 策略适配评估   │
                    └──────────────┬───────────────┘
                                   │ 使用
    ┌──────────────────────────────┼──────────────────────────────┐
    │                              │                              │
    ▼                              ▼                              ▼
┌──────────────┐    ┌──────────────────────┐    ┌──────────────────────┐
│ crowding     │    │ attribution (EXTEND) │    │ monitoring (EXTEND)  │
│ (NEW)        │    │ L0 Brinson + L1策略   │    │ R1/R2/R3 + SOP       │
│ 5维拥挤度    │    │ L2因子 + L3选股       │    │ 策略级健康检查       │
│ 小盘专项     │    │ L4成本 + 日内隔夜     │    │ 自动升级逻辑         │
└──────┬───────┘    └──────────┬───────────┘    └──────────┬───────────┘
       │                       │                           │
       │ 使用                  │ 使用                      │ 使用
       ▼                       ▼                           ▼
┌──────────────────────────────────────────────────────────────────┐
│                        已有模块 (不变)                             │
│  factor_correlation.py  orthogonality.py  family_map.py           │
│  strategy_comparator.py  optimization.py  gates/                  │
│  full_evaluator.py  unified.py  quality_gate.py                   │
└──────────────────────────────────────────────────────────────────┘
```

---

## 6. 关键设计决策

1. **不重复 factor_correlation / orthogonality / family_map** — analysis_v2 已有更完整的实现
2. **crowding 模块使用已有模块的输出** — `factor_correlation.py` 的 `correlation_matrix` 直接输入给 `correlation_inflation()`
3. **regime 分类器是纯规则引擎** — 不引入 ML，保持可解释性（与 QuantGPT 报告一致）
4. **strategy_lifecycle 是数据追踪层** — 不改变 pipeline 逻辑，只做状态记录和可视化
5. **attribution 扩展保持向后兼容** — 新增函数，不修改已有 `brinson_attribution` / `factor_attribution` 签名
6. **monitoring 扩展使用 StrategyMonitor 新类** — 不修改已有 `FactorMonitor`
