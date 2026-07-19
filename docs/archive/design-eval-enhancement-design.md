# evaluation 模块能力增强设计
> **状态**: 已取代 | **类别**: 架构 | **更新**: 2026-07-03
>
> ⚠️ **此设计文档引用的 evaluation/core.py 已在架构收敛重构中删除。**
> **当前架构见 docs/evaluation_reorganization.md。**

参考 QuantGPT 的评估体系，补充 analysis_v2 缺失的 6 项核心评估能力。

> 对比基准：`QuantGPT/quantgpt/` — `anti_overfit.py`, `adversarial_validator.py`, `attribution.py`, `market_regime.py`, `wq_simulate.py`

---

## 1. 能力差距总览

| # | 能力 | analysis_v2 现状 | QuantGPT 对标 | 优先级 |
|---|------|:---:|:---:|:---:|
| 1 | Adversarial Validation | 无 | AdversarialValidator — 4 项对抗检验 (0-100 分) | **P0** |
| 2 | Anti-Overfit 多维度检验 | OverfittingDetector — IS/OOS + bootstrap | AntiOverfitDetector — 4 项统计检验 + IC 稳定性/子样本/安慰剂/半衰期 | **P0** |
| 3 | PBO + Deflated Sharpe | 无 | (业界标准 Bailey/Lopez de Prado 方法) | **P0** |
| 4 | Factor Attribution | 部分 (partial_ic) | 留一法边际 IC 贡献 + IC 相关性矩阵 | **P1** |
| 5 | Regime-Conditional 评估 | 仅经济周期二分 (扩张/衰退) | 趋势/高波动/震荡 + 风格(大小盘/动量) + 风险等级 | **P1** |
| 6 | WQ BRAIN 模拟 | 无 | dollar-neutral 组合模拟 + IS 门控 | **P1** |
| 7 | Bayesian Shrinkage | 无 | IC/IR 向先验收缩 | **P2** |
| 8 | Factor Redundancy (VIF) | 条件数/特征值已算，未封装 | 边际贡献 + 相关性矩阵 | **P2** |

---

## 2. 模块设计

### 2.1 Adversarial Validator（新增）

> 文件：`analysis_v2/evaluation/adversarial.py`
>
> 参考：`QuantGPT/quantgpt/adversarial_validator.py`

**Motivation**：现有 `OverfittingDetector` 基于交叉验证思路（IS/OOS split、bootstrap、walk-forward），缺少"对抗性"思维——主动破坏数据结构来验证因子是否依然有效。

**输入规范**：与现有评估链对齐，使用 `(trade_date, stock_code, factor_value, daily_ret)` 格式。

```python
@dataclass
class AdvTestResult:
    name: str          # 检验名称
    passed: bool       # 是否通过
    details: dict      # 详细指标

@dataclass
class AdversarialResult:
    score: float                 # 0-100
    recommendation: str          # "通过"/"基本通过"/"存疑"/"高风险"
    tests: list[AdvTestResult]
    passed_count: int
    total_count: int = 4

    def to_dict(self) -> dict: ...
```

#### 2.1.1 四项对抗检验

**Test 1: Label Permutation（标签置换 30% 权重）**

```
原理：打乱 forward return 的 cross-sectional 顺序。
如果因子 IC 仍显著 > 随机打乱后的 IC，说明因子不依赖真实信号。

算法：
  1. 计算真实的每日 Spearman IC，取均值 real_ic
  2. 取 1/3 交易日采样（控制计算量），每日期内 shuffle fwd_ret（50 次）
  3. 每轮计算打乱后的 IC，取 95 分位数 perm_95
  4. pass = |real_ic| > perm_95

参数：n_perms=50, sample_stride=3
输出：real_ic, perm_95th_abs, perm_mean_abs, n_perms
```

**Test 2: Temporal Shuffle（时序打乱 25% 权重）**

```
原理：将时间序列切块后打乱块顺序。
如果因子 IC 高度依赖特定的时间结构，打乱后 IC 应大幅下降。

算法：
  1. 计算真实 IC 绝对值 real_ic_abs
  2. 按 block_size=20 天将交易日分块
  3. 30 轮打乱块顺序 → 重组 trade_date → 重新计算 fwd_ret → 重新计算 IC
  4. ratio = real_ic_abs / mean(shuffled_ic_abs)
  5. pass = ratio > 1.5

参数：block_size=20, n_trials=30
输出：real_ic_abs, shuffled_ic_abs_mean, ratio, n_shuffles
```

**Test 3: Random Universe（随机股票池 25% 权重）**

```
原理：随机采样 30% 股票构成子池，检验 IC 符号是否一致。
稳健的因子不应该只在特定股票组合上有效。

算法：
  1. 计算全市场 IC 符号 real_sign
  2. 30 轮，每轮随机抽取 30% 股票，计算子池 IC
  3. consistency = sign(子池IC) == real_sign 的比例
  4. pass = consistency >= 0.7

参数：n_trials=30, sample_frac=0.3
输出：real_ic, consistency, subset_ic_mean, subset_ic_std
```

**Test 4: Noise Injection（噪声注入 20% 权重）**

```
原理：向因子值注入多级别高斯噪声，检验 IC 的退化程度。
过拟合因子往往对微小扰动极其敏感。

算法：
  1. 计算真实 IC 绝对值 real_ic_abs
  2. 噪声级别：[0.1x, 0.2x, 0.5x, 1.0x, 2.0x] × factor_std
  3. 注入后重新计算各噪声级别的 IC
  4. retention_50 = noise_IC(0.5x) / real_IC
  5. pass = retention_50 >= 0.5

参数：noise_levels=[0.1, 0.2, 0.5, 1.0, 2.0]
输出：real_ic_abs, noise_ics{level: ic}, retention_at_0.5x
```

#### 2.1.2 评分与建议

```
score = passed_count / 4 × 100

≥ 80  → "通过"      — 因子通过全部对抗检验
≥ 60  → "基本通过"  — 需关注未通过的项目
≥ 40  → "存疑"      — 存在过拟合风险
< 40  → "高风险"    — 强烈过拟合嫌疑
```

---

### 2.2 Enhanced Anti-Overfit Detector（增强 + 新增统计检验）

> 文件：`analysis_v2/evaluation/anti_overfit.py`（新增，与现有 `overfitting.py` 互补）
>
> 参考：`QuantGPT/quantgpt/anti_overfit.py`

**Motivation**：现有 `OverfittingDetector` 侧重交叉验证框架（IS/OOS、walk-forward、purged k-fold），缺少因子层面的统计稳健性检验。新增模块提供 IC 导向的 4 项统计检验。

```python
@dataclass
class AntiOverfitResult:
    score: float              # 0-100
    recommendation: str       # "推荐"/"谨慎"/"需改进"/"不推荐"
    tests: list[TestResult]
    passed_count: int
    total_count: int = 4

class AntiOverfitDetector:
    def __init__(self, factor_df: pd.DataFrame, holding_period: int = 5): ...

    def run_all(self) -> AntiOverfitResult: ...
    def test_ic_stability(self) -> TestResult: ...
    def test_subsample_stress(self) -> TestResult: ...
    def test_placebo(self) -> TestResult: ...
    def test_half_life(self) -> TestResult: ...
```

#### 2.2.1 四项统计检验

**Test 1: IC Stability（IC 稳定性 25% 权重）**

```
Pass 条件（三项全满足）：
  1. IC 胜率（>0 比例） >= 55%
  2. |IC| 均值 >= 0.02
  3. 无年度 IC 反转（所有年度 IC 符号一致）

输出：ic_mean, positive_rate, yearly_ic{dict}, has_reversal
```

**Test 2: Sub-sample Stress（子样本压力 25% 权重）**

```
按两种维度切分子样本：
  A. 市场状态（基于 60 日累计收益）：
     - 牛市：cum60 > +5%
     - 熊市：cum60 < -5%
     - 震荡：其他
  B. 波动率（基于 60 日滚动 std，中位数分割）：
     - 高波动 / 低波动

Pass 条件：>= 60% 子样本 IC 符号与全样本一致

输出：overall_ic_sign, sub_sample_ics{dict}, consistency
```

**Test 3: Placebo Test（安慰剂检验 25% 权重）**

```
子检验 A — 置换检验：
  1. 日期内 shuffle factor_value（每 5 日采样，20 次）
  2. Pass: |real_IC| > |perm_95th_IC|

子检验 B — 时间偏移检验：
  1. 将因子值偏移 5/10/20 天
  2. 原信号滞后后 IC 应单调下降
  3. Pass: 所有偏移 IC 绝对值 < 原始 IC 绝对值

Pass 条件：A 且 B 均通过

输出：real_ic, perm_95th, perm_pass, shift_ics{dict}, decay_ok
```

**Test 4: Half-life Estimation（半衰期估计 25% 权重）**

```
算法：
  1. 计算 6 个前瞻期 (1/2/5/10/20/40 天) 的 IC
  2. scipy.curve_fit 拟合指数衰减：IC(t) = a × exp(-b × t)
  3. 若拟合失败则用首尾期线性近似估算
  4. half_life = ln(2) / b

Pass 条件：half_life > 5 个交易日

输出：half_life_days, period_ics{dict}
```

#### 2.2.2 与现有 `OverfittingDetector` 的关系

| 维度 | OverfittingDetector (现有) | AntiOverfitDetector (新增) |
|------|:---:|:---:|
| 侧重点 | 模型级交叉验证 | 因子级统计稳健性 |
| 方法 | IS/OOS split, walk-forward, bootstrap, purged k-fold, 经济周期 | IC 胜率、子样本应力、安慰剂、半衰期 |
| 输出 | is_overfitted (bool) + confidence | score (0-100) + recommendation |
| 使用场景 | 回测后验证 | 因子初筛 + 迭代中快速诊断 |

两者互补，`Evaluator.evaluate()` 中并行执行，结果汇总到 `EvaluationResult`。

---

### 2.3 PBO + Deflated Sharpe Ratio（新增）

> 文件：`analysis_v2/evaluation/pbo.py`
>
> 参考：Bailey & Lopez de Prado (2012, 2014) — PSR / PBO / DSR

**Motivation**：因子挖掘中多重检验（回测大量候选策略）会导致选择偏差（selection bias）。标准做法是计算 Probabilistic Sharpe Ratio (PSR) 和 Probability of Backtest Overfitting (PBO)。

```python
@dataclass
class PBOResult:
    pbo: float                    # Probability of Backtest Overfitting (0-1)
    psr: float                    # Probabilistic Sharpe Ratio
    dsr: float                    # Deflated Sharpe Ratio (Haircut)
    haircut: float                # Sharpe haircut factor
    min_track_length: float       # 最小回测长度（年）
    is_overfit_likely: bool       # PBO > 0.5
    recommendation: str

class PBODetector:
    def compute_pbo(
        self,
        sharpe_grid: np.ndarray,   # shape (n_trials, n_combinations), 各组合 Sharpe
        n_boot: int = 1000,
    ) -> PBOResult: ...

    def compute_psr(
        self,
        sr: float,                 # 观测 Sharpe
        sr_benchmark: float,       # 基准 Sharpe（如 0）
        skew: float,               # 收益偏度
        kurtosis: float,           # 收益峰度
        n_periods: int,            # 样本量
    ) -> float: ...

    def compute_deflated_sharpe(
        self,
        observed_sr: float,
        sr_grid: np.ndarray,       # 所有候选策略的 Sharpe 分布
        skew: float,
        kurtosis: float,
        n_periods: int,
    ) -> float: ...

    def min_backtest_length(
        self,
        target_sr: float,
        skew: float,
        kurtosis: float,
        variance: float,
    ) -> float: ...
```

#### 2.3.1 核心公式

**Probabilistic Sharpe Ratio (PSR)**

```
PSR = Φ( (SR - SR*) × √(T - 1) / √(1 - γ₃ × SR + (γ₄ - 1)/4 × SR²) )

其中：
  SR   = 观测 Sharpe ratio（年化）
  SR*  = 基准 Sharpe (默认 0)
  T    = 观测数量
  γ₃   = 收益偏度
  γ₄   = 收益峰度
  Φ    = 标准正态 CDF

输出：[0, 1]，接近 1 表示 Sharpe 在统计上显著优于基准
```

**Deflated Sharpe Ratio (DSR)**

```
DSR = Φ( (SR - SR**) × √(T - 1) / √(1 - γ₃ × SR + (γ₄ - 1)/4 × SR²) )

其中 SR** = E[max{SR}] 为考虑 N 次试验后的 Haircut 基准：

SR** = √(Var[SR]) × ( (1 - γ) × Φ⁻¹(1 - 1/N) + γ × Φ⁻¹(1 - 1/(N × e)) )

γ ≈ 0.5772 (Euler-Mascheroni 常数)
N   = 独立试验次数
```

**Probability of Backtest Overfitting (PBO)**

```
PBO = (1 / M) × Σᵢ [ Rank(ω*) < Rank(ω̄) ]

其中：
  M   = bootstrap 次数
  ω*  = 各组合在 IS 中的表现排名
  ω̄  = 各组合在 OOS 中的表现排名

PBO > 0.5 → 大概率过拟合，回测结果不可信
```

#### 2.3.2 使用场景

```
FactorScorer 中集成：
  1. 单个因子回测后 → PSR 检验 (SR 是否显著)
  2. 批量因子比较后 → DSR 检验 (考虑多重比较)
  3. 遗传算法挖掘后 → PBO 检验 (选择偏差检测)
```

---

### 2.4 Factor Attribution（新增）

> 文件：`analysis_v2/evaluation/attribution.py`
>
> 参考：`QuantGPT/quantgpt/attribution.py`

```python
@dataclass
class MarginalContribution:
    label: str
    marginal_ic: float            # 留一法 IC 下降
    contribution_pct: float       # 占总 IC 的比例 (%)

@dataclass
class AttributionResult:
    factors: list[dict]                        # 各子因子指标
    ic_correlation: dict[str, dict[str, float]] # IC 相关性矩阵
    contributions: list[MarginalContribution]  # 边际贡献排名
    composite: dict | None                     # 复合因子指标

class FactorAttribution:
    def compute_marginal_contributions(
        self,
        factor_panel: pd.DataFrame,      # (trade_date, stock_code) MultiIndex
        sub_factors: dict[str, pd.Series], # {name: factor_values}
        forward_returns: pd.Series,
    ) -> list[MarginalContribution]: ...

    def compute_ic_correlation_matrix(
        self, factor_ic_series: dict[str, pd.Series],
    ) -> pd.DataFrame: ...

    def variance_decomposition(
        self,
        factor_panel: pd.DataFrame,
        sub_factors: dict[str, pd.Series],
    ) -> dict[str, float]: ...
```

#### 2.4.1 留一法边际 IC 贡献

```
算法：
  1. 对所有子因子等权合成 composite = mean(factor₀, factor₁, ...)
  2. 计算 composite 的全市场 Rank IC → full_ic
  3. 对每个子因子 i：
     - 计算去掉 i 后的 partial composite
     - partial_ic = rank_ic(partial, forward_ret)
     - marginal_ic = full_ic - partial_ic
     - contribution_pct = marginal_ic / |full_ic| × 100
  4. 按 |marginal_ic| 降序排列

输出示例：
  Label       marginal_ic   contribution_pct
  momentum_20  +0.012       45.2%
  volatility   +0.008       30.1%
  turnover     +0.005       18.8%
  liquidity    +0.002        5.9%
```

#### 2.4.2 因子冗余检测（封装）

将现有 `factor_correlation.py` 中分散的计算封装：

```python
class FactorRedundancy:
    def compute_vif(self, factor_values: pd.DataFrame) -> pd.Series: ...
    def compute_condition_number(self, corr_matrix: pd.DataFrame) -> float: ...
    def detect_redundant_pairs(self, corr_matrix: pd.DataFrame, threshold: float = 0.7) -> list[tuple[str, str, float]]: ...
    def redundancy_report(self, factor_panel: pd.DataFrame) -> dict: ...
```

---

### 2.5 Regime-Conditional Evaluation（新增 + 增强）

> 文件：`analysis_v2/evaluation/regime.py`（新增核心）+ 修改 `scoring.py`
>
> 参考：`QuantGPT/quantgpt/market_regime.py`

**Motivation**：现有 `EconomicRobustness` 仅做 expansion/recession 二分，对于 A 股的多种市场状态覆盖不足。

```python
class RegimeLabel(Enum):
    TREND_UP = "趋势上行"
    TREND_DOWN = "趋势下行"
    HIGH_VOL = "高波动"
    SIDEWAYS = "震荡"
    REVERSAL = "反转"

class StyleLabel(Enum):
    LARGE_CAP = "大盘"
    SMALL_CAP = "小盘"
    BALANCED = "均衡"
    MOMENTUM = "动量驱动"
    REVERSAL_DRIVE = "反转驱动"

@dataclass
class RegimeClassification:
    regime: RegimeLabel
    style: StyleLabel
    risk_level: str            # "高"/"中"/"低"
    regime_score: float        # 0-1 置信度
    details: dict

class RegimeDetector:
    def classify_from_prices(
        self,
        market_returns: pd.Series,    # 等权市场日收益
        index_changes: dict | None = None,  # {csi1000_change, hs300_change}
    ) -> RegimeClassification: ...

    def classify_from_factors(
        self,
        factor_signals: list[dict],    # [{category, signal_strength, direction, percentile_20d}]
    ) -> RegimeClassification: ...

@dataclass
class RegimeConditionedScore:
    """按市场状态分解的评分"""
    overall_score: float
    regime_scores: dict[str, float]    # {"趋势上行": 78, "震荡": 65, ...}
    regime_stability: float            # 各状态评分的标准差(低=稳定)
    best_regime: str
    worst_regime: str

    def is_regime_robust(self, threshold: float = 0.6) -> bool:
        """是否 >= 60% 的状态下评分 >= 40"""
```

#### 2.5.1 状态分类算法

**方法 A：从价格推导（无需因子数据）**

```
输入：等权市场日收益序列

1. 计算 60 日滚动累计收益 cum60、60 日滚动波动率 vol60
2. 分类：
   - cum60 > +5%  → "趋势上行"
   - cum60 < -5%  → "趋势下行"
   - |cum60| ≤ 5% 且 vol60 > median → "高波动"
   - |cum60| ≤ 5% 且 vol60 ≤ median → "震荡"
3. 风格：csi1000 与 hs300 日收益差 > 0.3% → 小盘，< -0.3% → 大盘
```

**方法 B：从因子信号推导（需要因子数据，对标 QuantGPT）**

```
输入：因子信号列表 [{name, category, signal_strength, percentile_20d}]

1. 趋势因子平均 strength ≥ 1.0 且均值 percentile ≥ 60 → 趋势市
2. 波动率因子平均 strength ≤ -1.0 → 高波动
3. 否则 → 震荡市

风险等级：
  - 转弱因子 >= 60% → +1 风险分
  - 波动率因子 percentile <= 30 → +1 风险分
  - 高分化因子 >= 3 个 → +1 风险分
  总分 >= 2 → 高风险，>= 1 → 中风险，0 → 低风险
```

#### 2.5.2 与评分系统集成

修改 `FactorScorer` 增加制度条件评分：

```python
class FactorScorer:
    # 现有方法保持不变
    def score(self, metrics: QualityGateResult) -> FactorScore: ...

    # 新增
    def score_by_regime(
        self,
        factor_df: pd.DataFrame,
        market_returns: pd.Series,
        regime_detector: RegimeDetector,
    ) -> RegimeConditionedScore:
        """
        1. 按 regime 拆分 factor_df
        2. 每个 regime 内独立调用 QualityGate → 评分
        3. 汇总为 RegimeConditionedScore
        """
```

---

### 2.6 WQ BRAIN Simulation（新增）

> 文件：`analysis_v2/evaluation/wq_simulate.py`
>
> 参考：`QuantGPT/quantgpt/wq_simulate.py`

```python
@dataclass
class WQSimResult:
    wq_sharpe: float       # WQ 年化 Sharpe
    wq_turnover: float     # 平均单边换手率
    wq_returns: float      # 年化收益（半仓等效）
    wq_fitness: float      # sharpe × sqrt(|returns| / turnover)
    wq_max_weight: float   # 单票最大权重
    wq_rating: str         # Spectacular/Excellent/Good/Average/Needs Improvement
    margin_bps: float      # 每 bp 收益成本
    submittable: bool      # 是否通过所有 IS 门控
    sub_universe: dict     # 子域 Sharpe 检验结果
    wq_is_tests: dict      # 6 项 IS 门控明细

def wq_simulate(
    factor_df: pd.DataFrame,          # [trade_date, stock_code, factor_value, daily_ret]
    rebalance_dates: list[str],
    trading_days_per_year: int = 252,
) -> WQSimResult: ...
```

#### 2.6.1 组合构建

```
因子值 cross-sectional 中心化 → 除以绝对值和归一化
→ dollar-neutral portfolio (权重和为 0, 绝对值和为 1)

组合收益：Σ(权重 × 个股日收益)
组合收益 = pnl / 0.5 (因为净仓位 50%)

WQ Fitness = Sharpe × sqrt(|年化收益| / 年化换手率)
```

#### 2.6.2 6 项 IS 门控

| 检验项 | 阈值 | 说明 |
|--------|------|------|
| Sharpe | ≥ 1.25 | 年化 Sharpe ratio |
| Fitness | ≥ 1.0 | WQ 综合 fitness |
| Returns | ≥ 6.3% | 年化收益率 |
| Turnover | ∈ [1%, 70%] | 日度换手率 |
| Max Weight | ≤ 10% | 单票最大权重 |
| Sub-Universe Sharpe | ≥ threshold | 股票池半分各算 Sharpe, 取 min |

---

### 2.7 Bayesian Shrinkage Scoring（新增）

> 文件：`analysis_v2/evaluation/bayesian.py`

```python
@dataclass
class BayesianScore:
    original_score: float
    shrunk_score: float
    shrinkage_intensity: float    # 0-1, 越大收缩越强
    prior_ic: float
    prior_ir: float
    effective_n: int              # 有效样本量

class BayesianShrinker:
    def shrink_ic(
        self,
        observed_ic: float,
        observed_n: int,
        prior_ic: float = 0.01,    # 先验 IC 均值
        prior_weight: float = 60,   # 伪观测数
    ) -> tuple[float, float]:      # (shrunk_ic, intensity)
        """
        James-Stein 型收缩：
        shrunk_ic = (1 - λ) × observed_ic + λ × prior_ic
        λ = prior_weight / (prior_weight + observed_n)
        """

    def shrink_score(
        self,
        factor_score: FactorScore,
        n_observations: int,
        prior_score: float = 50.0,
        prior_weight: float = 100,
    ) -> BayesianScore:
        """
        将 FactorScore 向先验分数收缩。
        样本越少、IC 噪声越大，收缩越强。
        """
```

---

## 3. 类型定义扩展

> 修改文件：`analysis_v2/evaluation/types.py`

```python
# ── 新增 Dataclasses ──

@dataclass
class AdvTestResult:
    name: str
    passed: bool
    details: dict = field(default_factory=dict)

@dataclass
class AdversarialResult:
    score: float
    recommendation: str
    tests: list[AdvTestResult] = field(default_factory=list)
    passed_count: int = 0
    total_count: int = 4

@dataclass
class AntiOverfitTestResult:
    name: str
    passed: bool
    details: dict = field(default_factory=dict)

@dataclass
class AntiOverfitStatsResult:
    score: float
    recommendation: str
    tests: list[AntiOverfitTestResult] = field(default_factory=list)
    passed_count: int = 0
    total_count: int = 4

@dataclass
class PBOResult:
    pbo: float
    psr: float
    dsr: float
    haircut: float
    min_track_length: float
    is_overfit_likely: bool
    recommendation: str

@dataclass
class MarginalContribution:
    label: str
    marginal_ic: float
    contribution_pct: float

@dataclass
class AttributionResult:
    factors: list[dict] = field(default_factory=list)
    ic_correlation: dict[str, dict[str, float]] | None = None
    contributions: list[MarginalContribution] = field(default_factory=list)
    composite: dict | None = None

@dataclass
class RegimeConditionedScore:
    overall_score: float
    regime_scores: dict[str, float] = field(default_factory=dict)
    regime_stability: float = 0.0
    best_regime: str = ""
    worst_regime: str = ""

@dataclass
class WQSimResult:
    wq_sharpe: float = 0.0
    wq_turnover: float = 0.0
    wq_returns: float = 0.0
    wq_fitness: float = 0.0
    wq_max_weight: float = 0.0
    wq_rating: str = "Needs Improvement"
    margin_bps: float = 0.0
    submittable: bool = False
    sub_universe: dict = field(default_factory=dict)
    wq_is_tests: dict = field(default_factory=dict)

@dataclass
class BayesianScore:
    original_score: float
    shrunk_score: float
    shrinkage_intensity: float
    prior_ic: float = 0.01
    prior_ir: float = 0.05
    effective_n: int = 0


# ── EvaluationResult 扩展 ──

@dataclass
class EvaluationResult:
    # ... 现有字段保持不变 ...

    # 新增字段
    adversarial: AdversarialResult | None = None
    anti_overfit_stats: AntiOverfitStatsResult | None = None
    pbo: PBOResult | None = None
    attribution: AttributionResult | None = None
    regime_score: RegimeConditionedScore | None = None
    wq_simulation: WQSimResult | None = None
    bayesian: BayesianScore | None = None


# ── 新增枚举 ──

class RegimeLabel(Enum):
    TREND_UP = "趋势上行"
    TREND_DOWN = "趋势下行"
    HIGH_VOL = "高波动"
    SIDEWAYS = "震荡"
    REVERSAL = "反转"

class StyleLabel(Enum):
    LARGE_CAP = "大盘"
    SMALL_CAP = "小盘"
    BALANCED = "均衡"
```

---

## 4. Evaluator 集成

> 修改文件：`analysis_v2/evaluation/core.py`

```python
class Evaluator:
    def __init__(self, config: dict | None = None):
        self.gate = QualityGate(...)
        self.fdr = FDRController(...)
        self.overfitting = OverfittingDetector(...)
        self.scorer = FactorScorer(...)
        # 新增
        self.adversarial = AdversarialValidator(...)
        self.anti_overfit = AntiOverfitDetector(...)
        self.pbo = PBODetector(...)
        self.attribution = FactorAttribution(...)
        self.regime_detector = RegimeDetector(...)
        self.bayesian = BayesianShrinker(...)

    def evaluate(
        self,
        factor_df: pd.DataFrame,
        *,
        do_adversarial: bool = True,
        do_anti_overfit: bool = True,
        do_pbo: bool = True,
        do_attribution: bool = False,     # 默认关 (需要多因子)
        do_regime: bool = True,
        do_bayesian: bool = True,
        market_returns: pd.Series | None = None,
        sub_factors: dict | None = None,  # 归因分析用
        holding_period: int = 5,
    ) -> EvaluationResult:
        """统一评估入口 — 扩展版"""
        # Phase 1: 现有评估链
        gate_result = self.gate.validate_factor(factor_df, holding_period)
        fdr_result = self.fdr.correct_multiple_testing(...)
        overfit_result = self.overfitting.detect_overfitting(factor_df)

        # Phase 2: QualityGate → Scoring
        score = self.scorer.score(gate_result)

        # Phase 3: 新增 — 对抗验证
        adv_result = None
        if do_adversarial:
            validator = AdversarialValidator(factor_df, holding_period)
            adv_result = validator.run_all()

        # Phase 4: 新增 — 统计稳健性
        ao_stats = None
        if do_anti_overfit:
            detector = AntiOverfitDetector(factor_df, holding_period)
            ao_stats = detector.run_all()

        # Phase 5: 新增 — PBO
        pbo_result = None
        if do_pbo and overfit_result:
            # 需要因子回测的收益序列
            ...

        # Phase 6: 新增 — 归因
        attr_result = None
        if do_attribution and sub_factors:
            attr = FactorAttribution()
            attr_result = attr.compute_marginal_contributions(
                factor_df, sub_factors, ...
            )

        # Phase 7: 新增 — 制度条件评分
        regime_score = None
        if do_regime and market_returns is not None:
            regime = self.regime_detector.classify_from_prices(market_returns)
            regime_score = self.scorer.score_by_regime(
                factor_df, market_returns, self.regime_detector,
            )

        # Phase 8: 新增 — 贝叶斯收缩
        bayesian = None
        if do_bayesian and score:
            n_obs = gate_result.ic_analysis.rolling_ic.nunique()
            bayesian = self.bayesian.shrink_score(score, n_obs)

        return EvaluationResult(
            # 现有字段
            factor_name=...,
            quality_gate=gate_result,
            fdr=fdr_result,
            overfitting=overfit_result,
            score=score,
            # 新增字段
            adversarial=adv_result,
            anti_overfit_stats=ao_stats,
            pbo=pbo_result,
            attribution=attr_result,
            regime_score=regime_score,
            bayesian=bayesian,
        )
```

---

## 5. __init__.py 导出变更

> 修改文件：`analysis_v2/evaluation/__init__.py`

```python
# 新增导入
from .adversarial import AdversarialValidator, AdversarialResult, AdvTestResult
from .anti_overfit import AntiOverfitDetector, AntiOverfitStatsResult
from .pbo import PBODetector, PBOResult
from .attribution import FactorAttribution, AttributionResult, MarginalContribution
from .regime import RegimeDetector, RegimeLabel, StyleLabel, RegimeConditionedScore
from .wq_simulate import wq_simulate, WQSimResult
from .bayesian import BayesianShrinker, BayesianScore

# __all__ 追加
__all__ += [
    "AdversarialValidator", "AdversarialResult", "AdvTestResult",
    "AntiOverfitDetector", "AntiOverfitStatsResult",
    "PBODetector", "PBOResult",
    "FactorAttribution", "AttributionResult", "MarginalContribution",
    "RegimeDetector", "RegimeLabel", "StyleLabel", "RegimeConditionedScore",
    "wq_simulate", "WQSimResult",
    "BayesianShrinker", "BayesianScore",
]
```

---

## 6. 文件变更清单

### 新增文件

| 文件 | 行数估算 | 优先级 | 说明 |
|------|:---:|:---:|------|
| `analysis_v2/evaluation/adversarial.py` | ~320 | P0 | AdversarialValidator + 4 项对抗检验 |
| `analysis_v2/evaluation/anti_overfit.py` | ~370 | P0 | AntiOverfitDetector + 4 项统计检验 |
| `analysis_v2/evaluation/pbo.py` | ~300 | P0 | PBODetector (PBO/PSR/DSR) |
| `analysis_v2/evaluation/attribution.py` | ~180 | P1 | FactorAttribution + FactorRedundancy |
| `analysis_v2/evaluation/regime.py` | ~220 | P1 | RegimeDetector + RegimeConditionedScore |
| `analysis_v2/evaluation/wq_simulate.py` | ~270 | P1 | WQ BRAIN dollar-neutral 模拟 |
| `analysis_v2/evaluation/bayesian.py` | ~120 | P2 | BayesianShrinker |
| `tests/evaluation/test_adversarial.py` | ~200 | P0 | 对抗验证单元测试 |
| `tests/evaluation/test_anti_overfit.py` | ~200 | P0 | 统计稳健性单元测试 |
| `tests/evaluation/test_pbo.py` | ~150 | P0 | PBO 单元测试 |
| `tests/evaluation/test_attribution.py` | ~120 | P1 | 归因分析单元测试 |
| `tests/evaluation/test_regime.py` | ~100 | P1 | 制度检测单元测试 |

### 修改文件

| 文件 | 变更内容 |
|------|---------|
| `evaluation/types.py` | 新增 ~10 个 dataclass + 2 个枚举；`EvaluationResult` 新增 6 个字段 |
| `evaluation/core.py` | `Evaluator.__init__` 新增子模块；`evaluate()` 新增 Phase 3-8 |
| `evaluation/__init__.py` | 新增 13 个导出项 |
| `evaluation/scoring.py` | `FactorScorer` 新增 `score_by_regime()` 方法 |

---

## 7. 实施计划

### Phase 1: P0 模块（2 周）

```
Week 1: adversarial.py + anti_overfit.py + 类型定义
  ├── adversarial.py — AdversarialValidator 完整实现
  ├── anti_overfit.py — AntiOverfitDetector 完整实现
  ├── types.py — 新增 dataclass (AdvTestResult, AdversarialResult, AntiOverfitTestResult, AntiOverfitStatsResult)
  └── tests/ — test_adversarial.py, test_anti_overfit.py

Week 2: pbo.py + Evaluator 集成
  ├── pbo.py — PBODetector 实现 + 参考验证（mit gplearn 或手工验证 PBO 公式）
  ├── types.py — 新增 PBOResult
  ├── core.py — Evaluator.evaluate() 集成 adversarial + anti_overfit + pbo
  └── tests/ — test_pbo.py
```

### Phase 2: P1 模块（2 周）

```
Week 3: attribution.py + regime.py
  ├── attribution.py — FactorAttribution + FactorRedundancy
  ├── regime.py — RegimeDetector + RegimeConditionedScore
  ├── types.py — 新增 AttributionResult, RegimeConditionedScore, RegimeLabel, StyleLabel
  └── tests/ — test_attribution.py, test_regime.py

Week 4: wq_simulate.py + scoring 增强 + 整体集成
  ├── wq_simulate.py — wq_simulate() 实现
  ├── scoring.py — FactorScorer.score_by_regime()
  ├── core.py — Evaluator.evaluate() 集成 attribution + regime + wq
  └── __init__.py — 全部导出项更新
```

### Phase 3: P2 模块（1 周）

```
Week 5: bayesian.py + 端到端测试
  ├── bayesian.py — BayesianShrinker 实现
  ├── types.py — 新增 BayesianScore
  └── 端到端测试 — 完整评估链测试
```

---

## 8. 验收标准

每个模块完成后需满足：

1. **ruff check + format** 通过
2. **mypy strict** 通过
3. **pytest -v tests/evaluation/** 全部通过
4. 用真实因子数据跑一次完整 `Evaluator.evaluate()`，所有新增模块可单独开启/关闭
5. 输出 `EvaluationResult.to_dict()` 可 JSON 序列化（供 `FactorReport` 后续使用）
