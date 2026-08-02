# ETF 领域研究框架设计

> 状态：框架设计与首版实现 v1.2<br>
> 日期：2026-07-31<br>
> 范围：ETF 研究、轮动、择时、配置、风控和回测编排<br>
> 约束：本方案只新增 `analysis_v2/domain/etf/` 边界域；不搬迁、不重构、不修改现有 `data/`、`core/`、`factors/`、`signals/`、`timing_engine/`、`backtesting/`。

## 1. 结论

ETF 方向应抽象为 `analysis_v2` 内的独立边界域，而不是继续增加彼此自包含的策略脚本，也暂时不拆成独立仓库。

核心形式是：

```text
ETF 策略 =
    候选池
  + 可交易过滤
  + 特征图
  + 评分与排名
  + 择时门控
  + 选取规则
  + 权重分配
  + 风险覆盖
  + 调仓策略
  + 执行策略
```

其中流水线、类型、时点约束、目标权重、成交会计和诊断输出保持稳定；ETF 列表、因子、参数、门控、组合器、策略业务规则和执行假设可以变化。

`domain/etf` 的职责不是重复实现通用数据、因子和回测设施，而是：

1. 定义 ETF 领域对象和稳定接口。
2. 把现有通用能力组装成 ETF 决策流水线。
3. 隔离 ETF 特有的分类、同指数去重、折溢价、跨境日历和现金替代等规则。
4. 通过抽象基类固定子能力接口，通过继承实现 ETF 子能力和完整策略。
5. 允许完整策略保留少量纯业务重复，使策略可以独立阅读、独立测试和独立迁移。

首版代码映射如下：`types.py` 保存稳定值对象，`base.py` 保存继承扩展点和
统一决策模板，`adapters/` 保存 ETF 专用数据、特征、信号、组合和执行适配器，
`strategies/` 保存可独立构造的完整策略类，`registry.py`/`api.py` 提供 Python
注册和远端 manifest 导出。外部项目只需实现或替换这些 ABC，不需要 YAML。

首版内置完整策略（均可由 `create_strategy()` 构造）包括：

- `etf_momentum_return`：普通 trailing-return + 低波轮动基线。
- `etf_momentum_rotation`：R² 动量 + 低波轮动。
- `etf_momentum_rsrs`：R² 动量 + 修正 RSRS Gate + 止损覆盖。
- `etf_broad_bbi`：宽基/风格 ETF 的 BBI 距离轮动。
- `etf_industry_rotation`：行业类别约束下的 R² 动量轮动。
- `etf_low_corr_epo`：低相关选择 + EPO 配置。
- `etf_premium_discount`：滞后 NAV 折溢价策略。

## 2. 对 analysis_v2 现有能力的调研

### 2.1 已有 ETF 策略

| 策略/模块 | 已有能力 | 对新框架的价值 | 不能直接作为稳定接口的原因 |
|---|---|---|---|
| `etf_rotation_rsrs_strategy.py` | 20 日动量、Top-N、RSRS 缩放 | Ranker、Gate、Allocator 的参考实现 | RSRS 原始 slope 和标准分语义混合；策略类同时做计算和组合 |
| `etf_momentum_gated.py` | 27 ETF 动量、北向/RSRS 门、现金代码、止损参数 | 全局门控和现金策略的参考 | 止损状态没有进入最终目标权重；依赖私有 API；池重复定义 |
| `etf_kalman_rotation.py` | 动量时序平滑、Top-N、周频 | Feature transform 插件 | 可选依赖缺失时行为变化，需要能力清单和版本记录 |
| `etf_alpha_two_layer.py` | ETF Beta → 行业 → 个股 Alpha | 多层/桥接策略参考 | 不属于纯 ETF 轮动，应作为独立完整策略类 |
| `Strat02_ETF_Momentum_EPO` | R² 动量、EPO、协方差收缩 | AllocationProvider 的重要来源 | ETF 池和数据加载仍内嵌；选择与优化耦合 |
| `Strat01_ETF_Premium` | 前一日 NAV、折溢价、流动性过滤 | ETF 特有 Feature 和套利策略族 | 自己遍历 Parquet；动态阈值带状态；不属于普通轮动 |
| `Strat03_RSRS_Timing` | 钝化 RSRS、动量、动态止损、现金 ETF | Gate 和 RiskOverlay 参考 | 自包含 `run()` 绕过统一策略协议；BUY/SELL/KEEP 语义不充分 |
| `strategies/etf_rotation.py` | Beta、Beta+Alpha、AlphaOnly 元数据 | 策略目录和消融实验参考 | `StrategyMeta` 只能描述因子权重，不能描述完整 ETF 流水线 |

### 2.2 已有 ETF 直接因子

当前明确以 ETF 命名或注册的因子主要有：

| 因子 | 公式/含义 | 可复用位置 |
|---|---|---|
| `etf_vol_rank` | 低波动率截面排名 | 风险/防御特征 |
| `etf_trend_r2` | 价格对时间回归的 R² 排名 | 趋势质量特征 |
| `etf_vol_trnd_score` | 低波排名 50% + 趋势 R² 50% | Beta 轮动 baseline |
| `etf_r2_momentum` | 对数价格斜率年化收益 × R² | 方向性动量特征 |
| `etf_alpha_score` | R² 动量与低波合成 | 复合评分参考 |

现有大量通用 OHLCV 因子也可应用于 ETF，但必须先标记适用域，而不能默认所有股票因子都适用于 ETF：

- 动量：多周期收益、PLRC、动量加速度、相对强弱。
- 趋势：MA 多头排列、KAMA、效率比、BBI/BBIC、突破强度。
- 风险：波动率、下行风险、VaR、Sharpe、偏度、峰度、ATR。
- 量价：成交量比、成交额趋势、OBV、CMF、VWMA、价量相关。
- 横截面结构：相关性、低相关筛选、行业轮动分位。
- 跨资产：股债、商品、汇率及波动状态。
- 择时：RSRS、市场宽度、情绪状态、北向资金。

### 2.3 已有 ETF 质量评价

`analysis_v2/scoring/etf/` 已经覆盖六类 ETF 质量信息：

1. 收益。
2. 风险。
3. 流动性。
4. 成本。
5. 稳定性。
6. 跟踪质量。

这部分不应与择时排名混为一个总分。新框架将其拆成两个用途：

- `EligibilityProvider`：上市时间、流动性、规模、数据完整度等硬过滤。
- `InstrumentQualityProvider`：同一跟踪指数存在多个 ETF 时，选择交易载体。

即：先决定“要暴露于哪个指数/行业”，再决定“用哪只 ETF 承载该暴露”。管理费和跟踪误差通常用于载体选择，不应直接与短期动量混合。

### 2.4 已有通用能力

| 现有模块 | 可供 `domain/etf` 复用的能力 |
|---|---|
| `core.run_context` | run_id、输出路径、审计上下文 |
| `core.types` | Bar/Quote/Tick、Position、BacktestResult |
| `factors.FactorRegistry` | 因子注册、输入字段、参数和批量计算 |
| `strategies.protocol` | `generate(...) -> date × symbol weight matrix` 的输出方向可参考；ETF 领域接口改用 ABC 继承 |
| `backtesting.strategy_compose` | 等权、IC 加权、排名合成、PCA 等因子组合 |
| `backtesting.multi_asset` | 资产配置、调仓日历、成本和现金处理 |
| `timing_engine.state_router` | 市场状态 → 权益/债券/动量/现金预算 |
| `timing_engine.position_monitor` | 状态变化、退出/减仓/加仓动作 |
| `signals.rsrs` | RSRS 信号基础实现 |
| `evaluation` | 收益、风险、归因、策略生命周期和报告 |

### 2.5 从现有代码发现的设计风险

新框架不能简单把现有实现原样包一层，必须通过接口约束消除以下问题：

1. **趋势方向缺失**：`etf_trend_r2` 只衡量拟合质量，稳定下跌也可能得到高分；必须把 slope 和 R² 分开记录，方向由配置明确。
2. **缺失数据被奖励**：部分低波计算先把缺失值填成 0，再做“低波越好”排名，新上市 ETF 可能被错误评为最好；缺失策略必须显式配置。
3. **合成量纲不一致**：`etf_alpha_score` 实现直接合成年化动量和 `1-vol`，而描述写的是 rank 合成；每个特征必须声明 normalization 和 version。
4. **非时点化过滤**：现有 `age_filter` 使用 `datetime.today()`；历史回测必须使用决策日 `as_of`。
5. **分类依赖名称关键字**：名称分类可以兜底，但正式研究必须使用跟踪指数、资产类别和结构化标签。
6. **跟踪质量未完成**：当前 tracking score 中 TD/TE 仍是占位值；不能把它当生产因子。
7. **策略池重复**：多个策略各自维护默认 ETF 池，代码、后缀和实际数量不一致。
8. **门控语义不统一**：RSRS 有全局门、逐 ETF 门、前置过滤和后置缩放四种用法，必须通过 scope 和 mode 明确。
9. **状态风险未进入目标权重**：声明 hard/trailing stop 不等于实际执行；RiskOverlay 必须返回修改后的完整权重。
10. **研究与成交耦合**：部分策略计算因子后直接下单，无法统一验证时点、成本和未成交。

## 3. 框架边界

### 3.1 目录结构

首版实现只新增以下领域目录；现有目录保留原位：

```text
analysis_v2/
├── data/                         # 现有通用数据源、缓存、适配器，不移动
├── core/                         # 现有 RunContext、配置、通用类型，不移动
├── factors/                      # 因子实现唯一位置，不移动
├── signals/                      # 通用信号实现，不移动
├── timing_engine/                # 通用实时择时设施，不移动
├── backtesting/                  # 通用撮合、成本、指标，不移动
└── domain/
    └── etf/
        ├── __init__.py
        ├── api.py                # ETF 领域公开入口
        ├── types.py              # ETF 领域值对象
        ├── base.py               # 各子能力 ABC + BaseETFStrategy
        ├── registry.py           # ETF 子类和策略类注册表
        ├── adapters/             # 当前确认只由 ETF 使用的具体子能力
        │   ├── features.py       # ETF Feature 子类；因子公式仍在 factors/
        │   ├── instruments.py    # ETF 主数据仓库
        │   ├── market_data.py    # 内存/Parquet 数据适配器
        │   ├── portfolio.py      # Allocation/Risk/Rebalance/Execution
        │   ├── signals.py        # Gate/Ranker/Selector
        │   └── universe.py       # 候选池、资格过滤、载体选择
        ├── strategies/           # 每个策略一个完整 Python 子类
        │   ├── momentum.py
        │   ├── industry.py
        │   ├── broad_bbi.py
        │   ├── low_corr_epo.py
        │   └── premium.py
        └── （后续按真实复用情况再增加 factor/timing/backtest/legacy 适配器）
```

### 3.2 依赖方向

```text
domain.etf
  ├── 可依赖 core/data/factors/signals/timing_engine/backtesting/evaluation
  └── 不允许通用层反向依赖 domain.etf
```

`domain/etf` 是编排和领域规则层，不是第二套全市场因子注册表或第二套回测会计引擎。

`adapters/` 不只允许放“薄适配器”。如果某项通用实现目前确定只有 ETF 使用，例如 ETF Parquet 面板加载、同指数载体选择、ETF 交易成本、跨境日历对齐或 ETF RSRS 面板适配，可以先完整放在 `domain/etf/adapters/`。只有被其他领域实际复用后，再评估上提到通用层，避免为了抽象而抽象。

### 3.3 不纳入同一决策流水线的策略

“ETF 大全”是共同领域平台，不等于所有 ETF 策略都用同一个决策算法：

- 轮动：走本文完整流水线。
- 资产配置/EPO：共享 Universe、Feature、Risk、Execution，使用组合优化 Allocator。
- 折溢价套利：共享数据、过滤、风险和执行，但使用独立 PremiumFeature 和更高频调仓。
- 网格、T+0：属于 execution strategy，不应伪装成截面轮动。
- ETF → 行业 → 个股：属于多层 pipeline，ETF 决策结果是下一层 Universe 输入。

### 3.4 继承和业务冗余原则

框架使用两级继承：

1. **子能力继承**：Universe、Feature、Gate、Ranker、Selector、Allocator、Risk、Rebalance、Execution 都有稳定 ABC；具体实现继承对应基类。
2. **完整策略继承**：每个可运行策略继承 `BaseETFStrategy`，在一个策略类中完整声明自己使用的子能力、参数、状态和决策顺序。

允许复制的代码：

- 某个策略独有的 ETF 池和分类规则。
- 简短而高度业务化的评分公式。
- 某策略特有的阈值、Gate 组合顺序和 fallback。
- 为保证策略可独立阅读而重复的少量组装代码。

不允许复制的代码：

- 数据时点和未完成 bar 处理。
- 上市/退市的 point-in-time 判断。
- 目标权重到订单的转换。
- 交易成本、成交、现金和净值会计。
- RunContext、manifest 和 BacktestResult 输出。
- 相同数学能力的长实现，例如 EPO 求解器、RSRS 滚动计算和协方差估计。

判断标准不是“有没有重复”，而是“重复是否属于纯业务表达”。业务表达可以适度重复；会影响正确性和一致性的基础设施只能有一个实现。

## 4. 稳定流水线

```text
DecisionContext
    ↓
UniverseProvider.build
    ↓
MarketDataProvider.load
    ↓
EligibilityProvider.apply
    ↓
FeatureProvider.compute / FeatureGraph
    ↓
GateProvider.evaluate
    ↓
Ranker.rank
    ↓
Selector.select
    ↓
Allocator.allocate
    ↓
RiskOverlay.apply
    ↓
RebalancePolicy.evaluate
    ↓
TargetPortfolio
    ↓
ExecutionPlanner.plan
    ↓
BacktestAdapter / Live Adapter
```

固定原则：

1. 任何组件不得直接下单。
2. 任何组件不得读取晚于 `DecisionContext.as_of` 的数据。
3. 每一步都返回结构化结果和诊断信息。
4. 最终策略输出是完整目标权重，不是零散 BUY/SELL。
5. 缺失、降级和 fallback 必须进入 diagnostics 和 manifest。

## 5. 核心类型

以下签名同时是首版实现契约。`*Spec` 是 Python 参数值对象，用于类型检查、诊断和 manifest；它们由具体子类在构造函数中创建，不作为外部策略装配语言。

### 5.1 DecisionContext

```python
@dataclass(frozen=True)
class DecisionContext:
    run_id: str
    as_of: pd.Timestamp
    decision_time: pd.Timestamp
    execution_time: pd.Timestamp
    frequency: Literal["1d", "60m", "30m", "15m", "5m", "1m"] = "1d"
    mode: Literal["research", "backtest", "paper", "live"] = "research"
    calendar: str = "XSHG"
    data_version: str | None = None
    timezone: str = "Asia/Shanghai"
    seed: int = 42
```

约束：

- `decision_time <= execution_time`。
- 未完成 bar 默认不可见。
- 回测和实盘使用同一上下文，只更换数据与执行适配器。

### 5.2 ETFInstrument

```python
@dataclass(frozen=True)
class ETFInstrument:
    symbol: str
    name: str
    exchange: Literal["XSHG", "XSHE"]
    listing_date: date
    delisting_date: date | None
    fund_type: str
    asset_class: Literal[
        "equity", "bond", "commodity", "cash", "reit", "cross_border"
    ]
    sleeve: Literal[
        "broad", "style", "industry", "theme", "defensive", "diversifier"
    ]
    category: str
    tracking_index: str | None
    exposure_key: str
    clone_group: str | None
    currency: str = "CNY"
    cross_border: bool = False
    cash_equivalent: bool = False
    lot_size: int = 100
    management_fee: float | None = None
    custodian_fee: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
```

`exposure_key` 表示真正想持有的风险暴露，通常是跟踪指数；同一个 `exposure_key` 下可以有多只 ETF，由载体选择器选择一只。

### 5.3 UniverseSpec 与 UniverseSnapshot

```python
@dataclass(frozen=True)
class UniverseSpec:
    name: str
    sleeves: tuple[str, ...] = ()
    categories: tuple[str, ...] = ()
    include_symbols: tuple[str, ...] = ()
    exclude_symbols: tuple[str, ...] = ()
    include_asset_classes: tuple[str, ...] = ()
    min_listing_days: int = 120
    min_adv_amount: float = 10_000_000.0
    adv_window: int = 20
    min_aum: float | None = None
    max_abs_premium: float | None = None
    require_tracking_index: bool = False
    required_history: int = 0
    dedup_key: Literal["none", "tracking_index", "exposure_key", "clone_group"] = "exposure_key"
    representative_policy: Literal[
        "liquidity", "tracking", "cost", "composite"
    ] = "composite"
    max_per_exposure: int = 1
```

```python
@dataclass(frozen=True)
class UniverseSnapshot:
    as_of: pd.Timestamp
    instruments: tuple[ETFInstrument, ...]
    eligible_symbols: tuple[str, ...]
    exposure_to_symbol: Mapping[str, str]
    exclusions: pd.DataFrame
    metadata: Mapping[str, Any]
```

`exclusions` 至少包含 `symbol, stage, reason_code, reason_detail`，用于审计幸存者偏差和过滤效果。

### 5.4 MarketDataRequest 与 MarketDataBundle

```python
@dataclass(frozen=True)
class MarketDataRequest:
    symbols: tuple[str, ...]
    fields: tuple[str, ...]
    start: pd.Timestamp
    end: pd.Timestamp
    frequency: str = "1d"
    adjustment: Literal["none", "qfq", "hfq"] = "none"
    source: str = "auto"
    include_partial_bar: bool = False
    align_calendar: Literal["union", "intersection", "primary"] = "union"
    fill_policy: Literal["none", "ffill_price", "strict"] = "strict"
```

```python
@dataclass(frozen=True)
class MarketDataBundle:
    panels: Mapping[str, pd.DataFrame]
    availability: pd.DataFrame
    source_map: Mapping[str, str]
    field_units: Mapping[str, str]
    quality_report: pd.DataFrame
    last_complete_bar: pd.Timestamp
```

禁止通过 `fillna(0)` 伪造价格、波动率或成交额。`availability` 是一等数据，供因子和过滤器判断是否具备历史长度。

### 5.5 FeatureSpec 与 FeatureBundle

```python
@dataclass(frozen=True)
class FeatureSpec:
    name: str
    params: Mapping[str, Any] = field(default_factory=dict)
    scope: Literal["instrument", "cross_section", "sleeve", "global"] = "instrument"
    direction: Literal["higher", "lower", "neutral"] = "higher"
    normalization: Literal[
        "none", "rank", "percentile", "zscore", "robust_zscore", "winsor_zscore"
    ] = "none"
    normalize_within: Literal["all", "sleeve", "category", "exposure"] = "all"
    missing_policy: Literal["exclude", "neutral", "worst", "error"] = "exclude"
    min_history: int = 0
    lag_bars: int = 0
    version: str = "1"
```

```python
@dataclass(frozen=True)
class FeatureBundle:
    values: Mapping[str, pd.DataFrame]
    effective_at: Mapping[str, pd.Timestamp]
    valid_mask: Mapping[str, pd.DataFrame]
    lineage: Mapping[str, Mapping[str, Any]]
```

因子公式仍注册在 `analysis_v2.factors.FactorRegistry`；`domain/etf` 只保存 ETF 对该因子的方向、归一化、分组和缺失规则。

### 5.6 GateSpec 与 GateDecision

```python
class GateState(str, Enum):
    RISK_ON = "risk_on"
    NEUTRAL = "neutral"
    RISK_OFF = "risk_off"

@dataclass(frozen=True)
class GateSpec:
    name: str
    params: Mapping[str, Any] = field(default_factory=dict)
    scope: Literal["global", "sleeve", "instrument"] = "global"
    mode: Literal["filter", "scale", "state"] = "state"
    reference: str | None = None
    on_threshold: float | None = None
    off_threshold: float | None = None
    neutral_policy: Literal["hold", "allow", "block", "keep_scale"] = "hold"
    missing_policy: Literal["open", "closed", "neutral", "error"] = "neutral"
    lag_bars: int = 0
    priority: int = 100
```

```python
@dataclass(frozen=True)
class GateDecision:
    state: GateState
    exposure_scale: float
    eligible_mask: pd.Series | None
    effective_at: pd.Timestamp
    reason_codes: tuple[str, ...]
    values: Mapping[str, float]
    diagnostics: Mapping[str, Any]
```

多个 Gate 的组合由单独配置决定：

```python
@dataclass(frozen=True)
class GateCompositionSpec:
    method: Literal["all", "any", "weighted", "veto", "min_scale"] = "veto"
    weights: Mapping[str, float] = field(default_factory=dict)
    veto_states: tuple[GateState, ...] = (GateState.RISK_OFF,)
```

这能表达 JK2BT 中的全局 RSRS、逐 ETF RSRS、北向 veto、BBI 过滤及股债 exposure scale，而无需复制策略主循环。

### 5.7 ScoreSpec、RankingResult 与 SelectionSpec

```python
@dataclass(frozen=True)
class ScoreComponent:
    feature: str
    weight: float = 1.0
    transform: Literal["identity", "rank", "zscore", "clip", "sign"] = "identity"
    params: Mapping[str, Any] = field(default_factory=dict)

@dataclass(frozen=True)
class ScoreSpec:
    components: tuple[ScoreComponent, ...]
    method: Literal[
        "weighted_sum", "weighted_rank", "multiplicative", "lexicographic",
        "ic_weighted", "regime_conditional"
    ] = "weighted_rank"
    group_by: Literal["all", "sleeve", "category"] = "sleeve"
    min_components: int = 1
    final_normalization: Literal["none", "rank", "percentile", "zscore"] = "rank"
```

```python
@dataclass(frozen=True)
class RankingResult:
    scores: pd.Series
    ranks: pd.Series
    component_contributions: pd.DataFrame
    eligible_mask: pd.Series
    diagnostics: Mapping[str, Any]

@dataclass(frozen=True)
class SelectionSpec:
    top_k: int = 3
    min_score: float | None = None
    require_positive: bool = False
    max_per_sleeve: int | None = None
    max_per_category: int | None = None
    max_per_exposure: int = 1
    correlation_cap: float | None = None
    correlation_lookback: int = 120
```

### 5.8 AllocationSpec 与 PortfolioConstraints

```python
@dataclass(frozen=True)
class PortfolioConstraints:
    long_only: bool = True
    min_weight: float = 0.0
    max_weight: float = 1.0
    gross_exposure: float = 1.0
    max_turnover: float | None = None
    sleeve_budgets: Mapping[str, float] = field(default_factory=dict)
    category_caps: Mapping[str, float] = field(default_factory=dict)
    asset_class_caps: Mapping[str, float] = field(default_factory=dict)
    cash_min: float = 0.0
    cash_max: float = 1.0
```

```python
@dataclass(frozen=True)
class AllocationSpec:
    method: Literal[
        "equal", "score", "linear_rank", "inverse_vol", "risk_parity",
        "min_variance", "max_diversification", "epo"
    ] = "equal"
    lookback: int = 120
    score_power: float = 1.0
    covariance_method: Literal["sample", "ledoit_wolf", "ewma"] = "sample"
    risk_aversion: float = 10.0
    shrinkage: float = 0.2
    anchor: Literal["equal", "inverse_variance", "previous"] = "inverse_variance"
    constraints: PortfolioConstraints = field(default_factory=PortfolioConstraints)
    fallback: Literal["equal", "inverse_vol", "cash", "error"] = "equal"
```

### 5.9 RiskSpec、PortfolioState 与 RiskDecision

```python
@dataclass(frozen=True)
class PortfolioState:
    as_of: pd.Timestamp
    nav: float
    cash: float
    current_weights: pd.Series
    entry_prices: Mapping[str, float]
    high_water_prices: Mapping[str, float]
    entry_dates: Mapping[str, pd.Timestamp]
    portfolio_peak_nav: float
    last_rebalance_at: pd.Timestamp | None
    last_gate_states: Mapping[str, GateState]
```

```python
@dataclass(frozen=True)
class RiskRuleSpec:
    name: Literal[
        "hard_stop", "trailing_stop", "profit_target", "portfolio_drawdown",
        "volatility_target", "correlation_spike", "premium_limit",
        "liquidity_exit", "cooldown"
    ]
    scope: Literal["instrument", "sleeve", "portfolio"]
    params: Mapping[str, Any]
    priority: int = 100
    reentry_cooldown_bars: int = 0

@dataclass(frozen=True)
class RiskSpec:
    rules: tuple[RiskRuleSpec, ...] = ()
    conflict_policy: Literal["most_defensive", "priority", "multiply"] = "most_defensive"
    residual_cash_policy: Literal["cash", "cash_etf", "renormalize"] = "cash_etf"
    cash_symbol: str | None = "511880.SH"
```

```python
@dataclass(frozen=True)
class RiskDecision:
    target_weights: pd.Series
    blocked_symbols: tuple[str, ...]
    exposure_scale: float
    triggered_rules: pd.DataFrame
    cooldown_until: Mapping[str, pd.Timestamp]
```

RiskOverlay 必须实际返回修改后的 `target_weights`。只记录“触发止损”但不改变权重视为接口失败。

### 5.10 RebalanceSpec

```python
@dataclass(frozen=True)
class RebalanceSpec:
    mode: Literal["fixed", "drift", "signal_change", "conditional", "hybrid"] = "fixed"
    frequency: Literal["daily", "weekly", "biweekly", "monthly", "quarterly"] = "weekly"
    trading_day: int = 1
    decision_time: str = "15:00"
    min_interval_bars: int = 1
    max_interval_bars: int | None = None
    weight_drift_threshold: float | None = None
    score_rank_change_threshold: int | None = None
    min_target_turnover: float = 0.0
    force_on_risk_event: bool = True
```

### 5.11 ExecutionSpec、TargetPortfolio 与 TradePlan

```python
@dataclass(frozen=True)
class ExecutionSpec:
    signal_at: Literal["previous_close", "close", "bar"] = "close"
    execute_at: Literal["next_open", "next_close", "vwap", "bar"] = "next_open"
    lag_bars: int = 1
    price_field: str = "open"
    commission_bps: float = 3.0
    stamp_duty_bps: float = 0.0
    slippage_model: Literal["fixed_bps", "spread", "participation"] = "fixed_bps"
    slippage_bps: float = 5.0
    max_participation: float = 0.10
    min_trade_value: float = 1_000.0
    enforce_lot_size: bool = True
    limit_check: bool = True
    partial_fill: bool = True
    unfilled_policy: Literal["carry", "cancel", "retry_next_bar"] = "carry"
```

```python
@dataclass(frozen=True)
class TargetPortfolio:
    effective_at: pd.Timestamp
    weights: pd.Series
    cash_weight: float
    source_scores: pd.Series
    decision_hash: str
    diagnostics: Mapping[str, Any]

@dataclass(frozen=True)
class TradePlan:
    execute_at: pd.Timestamp
    orders: pd.DataFrame
    expected_turnover: float
    expected_cost: float
    residual_cash: float
    diagnostics: Mapping[str, Any]
```

## 6. 稳定抽象基类

所有可扩展子能力使用 ABC。注册表保存具体子类，策略通过构造函数直接实例化子类，不使用结构化配置文件生成策略。

```python
from abc import ABC, abstractmethod
```

### 6.1 主数据与候选池

```python
class BaseInstrumentRepository(ABC):
    @abstractmethod
    def get(self, symbol: str, as_of: pd.Timestamp) -> ETFInstrument | None: ...

    @abstractmethod
    def list(
        self,
        as_of: pd.Timestamp,
        *,
        asset_classes: Sequence[str] | None = None,
        sleeves: Sequence[str] | None = None,
        categories: Sequence[str] | None = None,
    ) -> Sequence[ETFInstrument]: ...

class BaseUniverseProvider(ABC):
    @abstractmethod
    def build(
        self,
        context: DecisionContext,
        *,
        repository: BaseInstrumentRepository,
        market_data: MarketDataBundle | None = None,
    ) -> UniverseSnapshot: ...
```

### 6.2 数据

```python
class BaseMarketDataProvider(ABC):
    @abstractmethod
    def load(
        self,
        context: DecisionContext,
        request: MarketDataRequest,
    ) -> MarketDataBundle: ...
```

数据 Provider 只负责读取和统一口径，不负责候选池过滤、因子计算或 forward fill 决策。

### 6.3 可交易性与载体质量

```python
class BaseEligibilityProvider(ABC):
    @abstractmethod
    def apply(
        self,
        context: DecisionContext,
        universe: UniverseSnapshot,
        data: MarketDataBundle,
    ) -> UniverseSnapshot: ...

class BaseInstrumentQualityProvider(ABC):
    @abstractmethod
    def choose_representatives(
        self,
        context: DecisionContext,
        universe: UniverseSnapshot,
        data: MarketDataBundle,
    ) -> UniverseSnapshot: ...
```

### 6.4 因子

```python
class BaseFeature(ABC):
    spec: FeatureSpec

    @abstractmethod
    def required_fields(self) -> set[str]: ...

    @abstractmethod
    def required_history(self) -> int: ...

    @abstractmethod
    def compute(
        self,
        context: DecisionContext,
        universe: UniverseSnapshot,
        data: MarketDataBundle,
    ) -> pd.DataFrame: ...

class BaseFeatureProvider(ABC):
    @abstractmethod
    def required_fields(self, features: Sequence[BaseFeature]) -> set[str]: ...

    @abstractmethod
    def required_history(self, features: Sequence[BaseFeature]) -> int: ...

    @abstractmethod
    def compute(
        self,
        context: DecisionContext,
        universe: UniverseSnapshot,
        data: MarketDataBundle,
        features: Sequence[BaseFeature],
    ) -> FeatureBundle: ...
```

具体 ETF Feature 可继承 `BaseFeature`，内部调用现有 `FactorRegistry`，也可以调用只服务 ETF 的 adapter。`BaseFeatureProvider` 负责批量编排、归一化和组装 `FeatureBundle`。

### 6.5 门控

```python
class BaseGate(ABC):
    spec: GateSpec

    @abstractmethod
    def evaluate(
        self,
        context: DecisionContext,
        universe: UniverseSnapshot,
        data: MarketDataBundle,
        features: FeatureBundle,
        state: PortfolioState,
    ) -> GateDecision: ...
```

Gate 可以读取历史状态以实现 BUY/KEEP/SELL 状态机，但不得修改仓位。

### 6.6 排名、选择和配置

```python
class BaseRanker(ABC):
    @abstractmethod
    def rank(
        self,
        context: DecisionContext,
        universe: UniverseSnapshot,
        features: FeatureBundle,
        gates: Sequence[GateDecision],
    ) -> RankingResult: ...

class BaseSelector(ABC):
    @abstractmethod
    def select(
        self,
        context: DecisionContext,
        universe: UniverseSnapshot,
        ranking: RankingResult,
    ) -> tuple[str, ...]: ...

class BaseAllocator(ABC):
    @abstractmethod
    def allocate(
        self,
        context: DecisionContext,
        selected: Sequence[str],
        ranking: RankingResult,
        data: MarketDataBundle,
        state: PortfolioState,
    ) -> pd.Series: ...
```

### 6.7 风控、调仓和执行

```python
class BaseRiskOverlay(ABC):
    @abstractmethod
    def apply(
        self,
        context: DecisionContext,
        proposed_weights: pd.Series,
        universe: UniverseSnapshot,
        data: MarketDataBundle,
        gates: Sequence[GateDecision],
        state: PortfolioState,
    ) -> RiskDecision: ...

class BaseRebalancePolicy(ABC):
    @abstractmethod
    def evaluate(
        self,
        context: DecisionContext,
        current_weights: pd.Series,
        target_weights: pd.Series,
        ranking: RankingResult,
        state: PortfolioState,
    ) -> tuple[bool, tuple[str, ...]]: ...

class BaseExecutionPlanner(ABC):
    @abstractmethod
    def plan(
        self,
        context: DecisionContext,
        target: TargetPortfolio,
        state: PortfolioState,
        data: MarketDataBundle,
    ) -> TradePlan: ...
```

### 6.8 领域流水线

```python
class BaseETFStrategy(ABC):
    """完整 ETF 策略基类。

    decide() 是固定模板方法；子类完整提供各子能力实例并可覆盖业务步骤。
    """

    name: str
    version: str
    family: str
    benchmark: str | None = None

    def __init__(
        self,
        *,
        instrument_repository: BaseInstrumentRepository,
        market_data_provider: BaseMarketDataProvider,
        execution_planner: BaseExecutionPlanner,
        feature_provider: BaseFeatureProvider | None = None,
    ) -> None:
        self.instrument_repository = instrument_repository
        self.market_data_provider = market_data_provider
        self.execution_planner = execution_planner
        self.feature_provider = feature_provider or StandardETFFeatureProvider()

    @abstractmethod
    def universe_provider(self) -> BaseUniverseProvider: ...

    @abstractmethod
    def eligibility_provider(self) -> BaseEligibilityProvider: ...

    @abstractmethod
    def features(self) -> Sequence[BaseFeature]: ...

    @abstractmethod
    def gates(self) -> Sequence[BaseGate]: ...

    @abstractmethod
    def ranker(self) -> BaseRanker: ...

    @abstractmethod
    def selector(self) -> BaseSelector: ...

    @abstractmethod
    def allocator(self) -> BaseAllocator: ...

    @abstractmethod
    def risk_overlay(self) -> BaseRiskOverlay: ...

    @abstractmethod
    def rebalance_policy(self) -> BaseRebalancePolicy: ...

    def decide(
        self,
        context: DecisionContext,
        state: PortfolioState,
    ) -> TargetPortfolio:
        """稳定模板流程，基类实现。"""
        universe = self.universe_provider().build(
            context,
            repository=self.instrument_repository,
        )
        request = self.required_data(context, universe)
        data = self.market_data_provider.load(context, request)
        universe = self.eligibility_provider().apply(context, universe, data)
        feature_bundle = self.feature_provider.compute(
            context,
            universe,
            data,
            self.features(),
        )
        gate_decisions = [
            gate.evaluate(context, universe, data, feature_bundle, state)
            for gate in self.gates()
        ]
        ranking = self.ranker().rank(
            context,
            universe,
            feature_bundle,
            gate_decisions,
        )
        selected = self.selector().select(context, universe, ranking)
        proposed = self.allocator().allocate(
            context,
            selected,
            ranking,
            data,
            state,
        )
        risk = self.risk_overlay().apply(
            context,
            proposed,
            universe,
            data,
            gate_decisions,
            state,
        )
        should_rebalance, reasons = self.rebalance_policy().evaluate(
            context,
            state.current_weights,
            risk.target_weights,
            ranking,
            state,
        )
        return self._build_target_portfolio(
            context=context,
            state=state,
            ranking=ranking,
            risk=risk,
            should_rebalance=should_rebalance,
            rebalance_reasons=reasons,
        )

    def validate(self) -> list[ValidationIssue]:
        """基类校验公共契约；子类追加纯业务校验。"""
        ...

    def required_data(
        self,
        context: DecisionContext,
        universe: UniverseSnapshot,
    ) -> MarketDataRequest:
        """根据全部子能力汇总字段和历史长度。"""
        ...

    def to_manifest(self) -> dict[str, Any]:
        """输出类名、版本、构造参数、能力类和代码版本。"""
        ...

class BaseETFBacktestAdapter(ABC):
    @abstractmethod
    def run(
        self,
        strategy: BaseETFStrategy,
        *,
        start: str,
        end: str,
        initial_capital: float = 1_000_000.0,
        benchmark: str | None = None,
        data_version: str | None = None,
    ) -> BacktestResult: ...
```

## 7. 完整策略类模型

每个策略必须是可直接实例化和运行的 Python 类。组件参数仍可使用 dataclass，但这些参数由策略构造函数创建，不从外部声明文件装配。

```python
class MomentumRSRSEtfStrategy(BaseETFStrategy):
    name = "etf_momentum_rsrs"
    version = "1.0.0"
    family = "rotation"
    benchmark = "000300.SH"

    def __init__(
        self,
        instrument_repository: BaseInstrumentRepository,
        market_data_provider: BaseMarketDataProvider,
        execution_planner: BaseExecutionPlanner,
        *,
        momentum_window: int = 25,
        top_k: int = 3,
        rsrs_n: int = 18,
        rsrs_m: int = 600,
        rsrs_threshold: float = 0.7,
        cash_symbol: str = "511880.SH",
    ) -> None:
        super().__init__(
            instrument_repository=instrument_repository,
            market_data_provider=market_data_provider,
            execution_planner=execution_planner,
        )
        self.momentum_window = momentum_window
        self.top_k = top_k
        self.rsrs_n = rsrs_n
        self.rsrs_m = rsrs_m
        self.rsrs_threshold = rsrs_threshold
        self.cash_symbol = cash_symbol

        # 完整策略明确持有自己的子能力实例。
        self._universe = CoreETFUniverse(...)
        self._eligibility = StandardETFEligibility(...)
        self._features = [
            R2MomentumFeature(window=momentum_window),
            VolatilityFeature(window=20),
        ]
        self._gates = [
            CorrectedR2RSGate(
                reference="000300.SH",
                n=rsrs_n,
                m=rsrs_m,
                buy_threshold=rsrs_threshold,
                sell_threshold=-rsrs_threshold,
            )
        ]
        self._ranker = MomentumLowVolRanker(momentum_weight=0.7)
        self._selector = SleeveAwareTopKSelector(top_k=top_k, max_per_sleeve=1)
        self._allocator = InverseVolAllocator(lookback=60, max_weight=0.4)
        self._risk = MomentumRSRSRiskOverlay(cash_symbol=cash_symbol)
        self._rebalance = WeeklyOrRiskEventRebalance(min_turnover=0.10)

    def universe_provider(self) -> BaseUniverseProvider:
        return self._universe

    def eligibility_provider(self) -> BaseEligibilityProvider:
        return self._eligibility

    def features(self) -> Sequence[BaseFeature]:
        return self._features

    def gates(self) -> Sequence[BaseGate]:
        return self._gates

    def ranker(self) -> BaseRanker:
        return self._ranker

    def selector(self) -> BaseSelector:
        return self._selector

    def allocator(self) -> BaseAllocator:
        return self._allocator

    def risk_overlay(self) -> BaseRiskOverlay:
        return self._risk

    def rebalance_policy(self) -> BaseRebalancePolicy:
        return self._rebalance
```

### 7.1 策略完整性的定义

一个策略类要被视为“完整”，必须在类内明确：

1. 策略名称、版本、family 和 benchmark。
2. 构造参数及默认值。
3. 使用哪个候选池和过滤器。
4. 使用哪些 Feature 及其参数。
5. Gate 的 scope、阈值、状态行为和组合顺序。
6. 排名、选择、权重、风险、调仓和现金规则。
7. 依赖的数据字段和最少历史长度。
8. fallback 行为。
9. 策略特有状态及重置方式。
10. 校验规则和 manifest 输出。

策略不能只登记一个因子权重字典，也不能依赖外部文件才知道完整逻辑。

### 7.2 参数校验

```python
@dataclass(frozen=True)
class ValidationIssue:
    level: Literal["error", "warning", "info"]
    path: str
    code: str
    message: str
```

`BaseETFStrategy.validate()` 至少校验：

- 因子是否存在、是否支持 ETF 所需字段。
- 权重、窗口、阈值范围是否合法。
- `min_history` 是否覆盖所有因子、Gate 和 Allocator。
- 跨境 ETF 是否配置溢价/日历规则。
- 多个同指数 ETF 是否开启去重。
- Gate 的 scope 与 reference 是否匹配。
- risk off 后剩余资金是否有明确去向。
- signal/execution 时点是否存在未来数据风险。

### 7.3 策略继承与注册

策略注册表只保存 Python 类，不保存一棵外部参数树：

```python
class ETFStrategyRegistry:
    _classes: dict[str, type[BaseETFStrategy]] = {}

    @classmethod
    def register(cls, strategy_class: type[BaseETFStrategy]) -> None:
        cls._classes[strategy_class.name] = strategy_class

    @classmethod
    def create(cls, name: str, **constructor_kwargs: Any) -> BaseETFStrategy:
        return cls._classes[name](**constructor_kwargs)


ETFStrategyRegistry.register(MomentumRSRSEtfStrategy)
```

同族策略既可以直接继承 `BaseETFStrategy`，也可以继承一个已完整实现的策略，再显式替换业务能力：

```python
class MomentumRSRSConservativeStrategy(MomentumRSRSEtfStrategy):
    name = "etf_momentum_rsrs_conservative"
    version = "1.0.0"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, top_k=2, rsrs_threshold=0.9, **kwargs)
        self._allocator = InverseVolAllocator(lookback=120, max_weight=0.35)
        self._risk = ConservativeMomentumRiskOverlay(
            cash_symbol=self.cash_symbol,
            portfolio_drawdown_pct=0.08,
        )
```

如果两个策略只有十几行评分或 Gate 顺序相同，可以各自保留这段业务代码，不要求为了消除重复再制造一层抽象。

## 8. 子能力继承示例

```python
class R2MomentumFeature(BaseFeature):
    def __init__(self, window: int = 25) -> None:
        self.window = window
        self.spec = FeatureSpec(
            name="etf_r2_momentum",
            params={"window": window},
            direction="higher",
            normalization="percentile",
            normalize_within="sleeve",
            missing_policy="exclude",
            min_history=window,
            version="1",
        )

    def required_fields(self) -> set[str]:
        return {"close"}

    def required_history(self) -> int:
        return self.window

    def compute(
        self,
        context: DecisionContext,
        universe: UniverseSnapshot,
        data: MarketDataBundle,
    ) -> pd.DataFrame:
        return FactorRegistryETFAdapter.compute(
            factor_name="etf_r2_momentum",
            panel=data.panels["close"],
            as_of=context.as_of,
            params={"window": self.window},
        )


class CorrectedR2RSGate(BaseGate):
    def __init__(
        self,
        reference: str,
        n: int = 18,
        m: int = 600,
        buy_threshold: float = 0.7,
        sell_threshold: float = -0.7,
    ) -> None:
        self.reference = reference
        self.n = n
        self.m = m
        self.buy_threshold = buy_threshold
        self.sell_threshold = sell_threshold
        self.spec = GateSpec(
            name="rsrs_corrected",
            params={"n": n, "m": m, "r2_adjust": True},
            scope="global",
            mode="state",
            reference=reference,
            on_threshold=buy_threshold,
            off_threshold=sell_threshold,
            neutral_policy="hold",
            missing_policy="neutral",
            priority=10,
        )

    def evaluate(
        self,
        context: DecisionContext,
        universe: UniverseSnapshot,
        data: MarketDataBundle,
        features: FeatureBundle,
        state: PortfolioState,
    ) -> GateDecision:
        return ETFRSRSAdapter.evaluate_state(
            reference=self.reference,
            high=data.panels["high"],
            low=data.panels["low"],
            as_of=context.as_of,
            n=self.n,
            m=self.m,
            buy_threshold=self.buy_threshold,
            sell_threshold=self.sell_threshold,
            previous_state=state.last_gate_states.get("rsrs_corrected"),
        )


class MomentumLowVolRanker(BaseRanker):
    def __init__(self, momentum_weight: float = 0.7) -> None:
        self.momentum_weight = momentum_weight

    def rank(
        self,
        context: DecisionContext,
        universe: UniverseSnapshot,
        features: FeatureBundle,
        gates: Sequence[GateDecision],
    ) -> RankingResult:
        # 这是策略业务公式，允许在其他完整策略中出现少量重复。
        momentum = features.values["etf_r2_momentum"]
        low_vol = features.values["volatility_20"]
        score = (
            momentum.rank(pct=True) * self.momentum_weight
            + low_vol.rank(pct=True, ascending=False)
            * (1.0 - self.momentum_weight)
        )
        return build_ranking_result(score, universe, gates)


class MomentumRSRSRiskOverlay(BaseRiskOverlay):
    def __init__(
        self,
        cash_symbol: str = "511880.SH",
        hard_stop_pct: float = 0.08,
        trailing_activation: float = 0.03,
        trailing_distance: float = 0.02,
    ) -> None:
        self.cash_symbol = cash_symbol
        self.hard_stop_pct = hard_stop_pct
        self.trailing_activation = trailing_activation
        self.trailing_distance = trailing_distance

    def apply(
        self,
        context: DecisionContext,
        proposed_weights: pd.Series,
        universe: UniverseSnapshot,
        data: MarketDataBundle,
        gates: Sequence[GateDecision],
        state: PortfolioState,
    ) -> RiskDecision:
        # 完整策略可保留自己的业务优先级，但必须返回真实目标权重。
        return apply_momentum_rsrs_risk_rules(
            proposed_weights=proposed_weights,
            gates=gates,
            state=state,
            prices=data.panels["close"],
            cash_symbol=self.cash_symbol,
            hard_stop_pct=self.hard_stop_pct,
            trailing_activation=self.trailing_activation,
            trailing_distance=self.trailing_distance,
        )
```

## 9. 宽基与行业 ETF 的固定差异

框架统一，但研究模型不能强行统一。

| 维度 | 宽基/风格 ETF | 行业/主题 ETF |
|---|---|---|
| 核心风险 | 市场 Beta、大小盘、价值成长 | 行业周期、拥挤、政策和集中度 |
| 排名范围 | 可在 broad/style 袖套内比较 | 必须在 industry/theme 袖套内比较 |
| 主要因子 | 市场趋势、风格强弱、估值、宽度、低波 | 相对强弱、行业宽度、量价、拥挤、估值分位 |
| Gate reference | 沪深300/中证全指等全局指数 | 全局 Gate + 行业自身 Gate |
| 持仓数量 | 通常 1-3 | 建议分散 2-5，并限制单行业主题簇 |
| 去重 | 同跟踪指数 ETF 去重 | 同行业指数和高相关主题双重去重 |
| 失效风险 | 风格长期逆风 | 主题退潮和成分高度集中 |

因此固定的是 `FeatureSpec.normalize_within`、`ScoreSpec.group_by` 和 sleeve budget 接口；变化的是每个 sleeve 使用的因子和阈值。

## 10. 因子目录建议

### 10.1 第一批可直接接入或适配

| 因子组 | 因子示例 | 用途 |
|---|---|---|
| 方向动量 | `etf_r2_momentum`、多周期收益、相对强弱 | 轮动主分数 |
| 趋势质量 | slope、R²、效率比、MA/BBI | 过滤噪声趋势 |
| 风险 | 20/60 日波动、下行风险、MDD、ATR | 低波、风险预算 |
| 流动性 | ADV、成交额稳定、价差近似、Amihud | 候选池与容量 |
| 量价 | OBV、CMF、VWMA、量价相关 | 行业 ETF 辅助信号 |
| 相关性 | 相关矩阵、平均绝对相关、聚类 | 低相关选择与去重 |
| 市场状态 | RSRS、宽度、情绪、北向、跨资产波动 | 全局 Gate 和 sleeve budget |
| 结构成本 | 管理费、跟踪误差、折溢价 | ETF 载体选择 |

### 10.2 ETF 研究仍缺的因子

1. **跟踪暴露层**：ETF 收益相对跟踪指数的 TD/TE，不能继续使用占位值。
2. **份额与资金流**：基金份额变化、净申赎、规模变化速度。
3. **实时折溢价**：IOPV/NAV 的 point-in-time 版本，尤其是跨境 ETF。
4. **指数内部宽度**：成分股站上 MA、上涨占比、创新高占比、权重集中度。
5. **行业拥挤**：成交额占比、换手分位、同类 ETF 资金流、主题相关性簇。
6. **估值与盈利**：跟踪指数的 PE/PB/ERP、盈利修正和估值分位。
7. **跨境特征**：海外交易日历、隔夜期货/现货、汇率、额度与溢价。
8. **债券 ETF**：久期、期限利差、信用利差、carry、roll-down。
9. **商品 ETF**：现货/期货基差、期限结构和展期收益。
10. **复制品选择**：同一指数 ETF 的流动性、成本、跟踪和规模综合质量。

这些因子实现时仍进入 `analysis_v2/factors/`；`domain/etf` 只定义如何在 ETF 策略中使用。

## 11. JK2BT 策略族到继承组件的映射

| JK2BT 策略族 | Universe | Feature | Gate | Allocation/Risk |
|---|---|---|---|---|
| 普通动量 | 固定或时点池 | pct/log-slope/R² momentum | 无 | Top-K 等权 |
| 动量 + RSRS | 固定池 | momentum | global/instrument RSRS | 等权 + cash ETF |
| Kalman/低通 | 固定池 | momentum + smoother transform | 可叠 RSRS | Top-K |
| 宽基 BBI | broad sleeve | BBI distance/relative strength | market confirmation | Top1/Top2 |
| 行业轮动 | industry sleeve | relative strength/breadth/volume | global + sleeve gate | 分散和行业上限 |
| 低相关 | 多资产袖套 | volatility/correlation/momentum | 可选 | min-corr selector |
| EPO | 多资产袖套 | expected return signal | 可选 | EPO allocator |
| 动态成交量选池 | 全市场 | ADV/amount stability | market gate | UniverseProvider 动态过滤 |
| 股债平衡 | equity+defensive | momentum/regime | RSRS+北向 | sleeve budget + risk parity |
| 盘中止损 | 任意 | 日内价格状态 | risk event | RiskOverlay + forced rebalance |

同一策略族的新版本应新增完整策略子类，或者继承已有完整策略类并覆盖少量业务方法。不要通过外部配置文件隐藏策略差异。

## 12. 扩展规则

### 12.1 增加 ETF

只需要：

1. 在 InstrumentRepository 增加 ETF 主数据。
2. 填写 `exposure_key/clone_group/sleeve/category`。
3. 确认数据 Provider 能提供所需字段。
4. 通过时点、流动性和历史长度过滤。

主数据中的 ETF 不需要修改策略代码。若某个完整策略刻意固定研究池，可以在该策略类中显式保留池定义；这种纯业务重复允许存在，但必须使用统一代码格式和时点过滤基类。

### 12.2 增加因子

1. 因子公式注册到现有 `FactorRegistry`。
2. 声明 input fields、min_history、version。
3. 新建或继承 `BaseFeature`，在构造函数的 `FeatureSpec` 中声明 direction、normalization、scope、missing policy。
4. 增加 point-in-time 和合成量纲测试。

### 12.3 增加策略

优先级：

1. 新建一个完整 `BaseETFStrategy` 子类。
2. 直接复用已有子能力子类，或继承并覆盖它们。
3. 纯业务评分、阈值组合和策略固定池可以在完整策略类内保留少量重复。
4. 新数学算法才抽成新的 Feature/Gate/Allocator/Risk 子类。
5. 只有流水线顺序本身发生根本变化时才新增 strategy family 或覆盖 `decide()`。

### 12.4 增加回测机器

领域框架应支持只生成运行清单：

```python
def export_run_manifest(
    strategy: BaseETFStrategy,
    *,
    start: str,
    end: str,
    parameter_grid: Mapping[str, Sequence[Any]] | None = None,
    strategy_params: Mapping[str, Any] | None = None,
    output: Path,
) -> Path: ...
```

远端机器只需相同代码版本和数据版本，回传 `result.json`、`report.md`、`manifest.json`，本机无需下载全量数据。

## 13. 诊断与可复现输出

每个决策日应能回答：

1. 当时有哪些 ETF，哪些被排除，原因是什么。
2. 每个 ETF 的各因子值、标准化值和总分贡献。
3. Gate 为何处于 risk_on/neutral/risk_off。
4. 为什么选中这些 ETF，没有选中哪些接近候选。
5. 权重如何从 score 变成 proposed，再如何被 risk 修改。
6. 为什么需要或不需要调仓。
7. 理论目标和实际成交之间的差异。

建议 `TargetPortfolio.diagnostics` 至少包含：

```text
universe_summary
exclusion_reasons
feature_values
score_contributions
gate_decisions
selected_symbols
allocation_before_risk
risk_adjustments
rebalance_reasons
fallbacks
data_quality
```

## 14. 测试契约

首阶段不需要大量历史数据，可用小型 fixtures 完成框架验证。

### 14.1 单元测试

- 时点候选池不包含尚未上市 ETF。
- 同指数多个 ETF 只保留指定数量。
- 缺历史的新 ETF 不会因低波缺失而获得最高分。
- 下跌趋势的高 R² 不会被误当作正动量。
- Gate 三状态和 neutral policy 行为明确。
- RiskOverlay 触发后目标权重真实变化。
- residual cash 正确进入现金或现金 ETF。
- 相同输入和 seed 产生相同 decision_hash。

### 14.2 组件契约测试

- 每个 Feature 输出 shape、index、columns、effective_at 一致。
- 每个 Allocator 在约束内输出有限值，权重和不超过 gross exposure。
- 每个 Gate 的 exposure_scale 位于 `[0, 1]`。
- TargetPortfolio 权重非负且总和与 cash 一致。
- ExecutionPlanner 不使用 execution_time 之后的价格。

### 14.3 小样本端到端测试

使用 6-10 只 ETF、约 1000 个交易日的小型固定数据，验证：

```text
Universe → Feature → Gate → Rank → Allocate → Risk → Rebalance → TradePlan
```

大规模收益验证可以在其他机器执行，不应阻塞接口定型。

## 15. 分阶段实施建议

### P0：接口冻结

- 评审本文类型、ABC 和目录边界。
- 冻结 `BaseETFStrategy` 模板方法和各子能力抽象方法。
- 确定代码后缀统一格式和 exposure taxonomy。

### P1：只建立领域骨架

- 新建 `domain/etf` 的 types/specs/base/registry/pipeline。
- 写 fake provider 和小样本契约测试。
- 不接真实数据，不修改旧策略。

### P2：接入现有能力

- data adapter 接 ETF panel。
- factor adapter 接现有 ETF 因子。
- signal adapter 接统一 RSRS。
- backtest adapter 接 multi-asset/backtesting。

### P3：首版完整策略类（已落地，继续扩展）

1. 普通动量。
2. R² 动量。
3. 动量 + RSRS。
4. 宽基 BBI。
5. 行业轮动。
6. 低相关 + EPO。
7. 折溢价。

### P4：远端大回测

- 参数敏感性。
- ETF 池和上市偏差敏感性。
- 宽基与行业分开验证。
- 成本、容量和跨境溢价压力测试。

## 16. 本版设计决策

1. **不拆仓库**：先在 monorepo 内建立独立边界，便于复用数据和回测。
2. **不搬旧代码**：通过 adapters 逐步接入；旧策略作为对照和回归样本。
3. **因子不放进 domain**：遵守 `factors/` 是因子实现唯一位置的规则。
4. **质量评分与择时评分分离**：前者选择 ETF 载体，后者选择风险暴露。
5. **先按 sleeve 排名**：避免债券、黄金、宽基和行业用同一截面分数硬比较。
6. **Gate 有 scope 和 mode**：统一全局、袖套和单 ETF 门控。
7. **Risk 返回目标权重**：确保止损和降仓真正作用于组合。
8. **状态外置**：PortfolioState 由框架管理，策略组件尽量确定性。
9. **继承优先、策略完整**：子能力继承稳定 ABC；每个策略是完整 Python 类，允许少量纯业务冗余。
10. **本地轻量、远端重算**：接口和小样本测试在本机，历史大回测通过 manifest 外送。

## 17. 首版实现验证

当前首版使用 `tests/domain/etf/` 的 11 个小样本契约用例验证：

```bash
uv run pytest -q --no-cov tests/domain/etf
uv run python -m compileall -q analysis_v2/domain/etf tests/domain/etf
uv run ruff check --select E9,F analysis_v2/domain/etf tests/domain/etf
```

覆盖范围包括类型校验、点时数据、内存/Parquet Provider、ETF 去重与资格过滤、
代表 ETF、全部内置特征、RSRS/低相关择时、全部配置与风控适配器、执行成本与整手、
七个完整策略、registry 和远端 JSON manifest。历史大回测和收益评估不在本地契约测试中执行。
