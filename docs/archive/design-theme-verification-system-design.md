# 主题验证系统设计
> **状态**: 活跃 | **类别**: 架构 | **更新**: 2026-07-02

## 1. 概述与目标

### 1.1 背景

现有 analysis_v2 是一套因子驱动的量化研究框架：因子计算 → IC 评估 → 回测 → ML 组合 → 选股。

这套框架擅长处理"统计模式识别"类问题，但在以下场景存在结构性缺失：

- 市场叙事/主题驱动投资（如"AI 基础设施"主题的产业链传导）
- LLM 生成的结构性假设的验证与跟踪
- 因果归因（判断对了是因为逻辑对还是碰巧对）
- 跨股票协同效应（主题内部共振检测）

### 1.2 设计目标

在不改变现有"算因子 → 评估 → 回测"三层管道的前提下，新增四个验证组件，补齐以下能力：

| 组件 | 解决的问题 | 形态 | 定位 |
|------|-----------|------|------|
| 共识修正追踪 | 分析师预期是否在验证 LLM 的结构判断？ | 因子 | 算因子层 |
| 事件研究 | 确认事件后真受益者是否跑赢伪暴露？ | 评估工具 | 评估层 |
| 跨股票协同 | 同一主题内多只股票是否同步确认？ | 因子 + 信号 | 因子层 + 信号层 |
| 成败归因矩阵 | 哪些判断对了？哪些错了？为什么？ | 分析工具 | 独立模块 |

### 1.3 设计原则

1. **不破坏现有管道**：新组件作为增量添加，现有"因子→IC→回测"路径不受影响
2. **复用优先**：优先复用现有 FactorBase、SignalBase、Evaluator 抽象
3. **LLM 假设 + 数学验证**：LLM 生成可证伪的结构性假设，数学提供验证和纪律
4. **先记录后验证**：所有判断写入不可篡改日志，事后可追溯归因

---

## 2. 系统架构全景

```
                            LLM 引擎 (外部)
                                 │
                    ┌────────────┼────────────┐
                    │ 主题定义    │ 结构判断    │ 因果链         │
                    ▼            ▼            ▼
              ┌─────────────────────────────────────┐
              │         JudgmentLog (SQLite)         │  ★ 新增
              │  不可篡改判断记录 + 事后验证结果    │
              └─────────────────────────────────────┘
                                 │
        ┌────────────────────────┼────────────────────────┐
        │                        │                        │
        ▼                        ▼                        ▼
┌───────────────┐     ┌──────────────────┐     ┌──────────────────┐
│  算因子层      │     │  评估层           │     │  回测层           │
│ (factors/)    │     │ (evaluation/)    │     │ (backtesting/)   │
├───────────────┤     ├──────────────────┤     ├──────────────────┤
│ ★ 共识修正因子 │     │ 质量门（已有）    │     │ 单/多因子回测     │
│ ★ 主题共振因子 │     │ ★ 事件研究        │     │ 组合优化（已有）  │
│ ★ 市场确认因子 │     │ 策略比较（已有）  │     │ walk-forward     │
│ 估值因子（已有）│     │ FDR控制（已有）   │     └──────────────────┘
│ 动量因子（已有）│     │ ★ 条件IC评估      │
│ 分析师因子（已有)│    │ ★ 共识修正追踪    │
└───────────────┘     └──────────────────┘
                                              ┌──────────────────┐
                     ★ 新增                    │ attribution/     │  ★ 新增
                                              │ 成败归因矩阵     │
                                              │ 收益分解         │
                                              │ 失败案例归因     │
                                              └──────────────────┘
```

### 2.1 数据流

```
T日：LLM 产生结构判断
    │
    ├──→ JudgmentLog (记录判断，不可改)
    │
    ├──→ 因子编码（exposure_score, confirmation_score, resonance_score）
    │        │
    │        ▼
    │    FactorRegistry → FactorComputer → Parquet 存储
    │
    ├──→ 信号编码（synergy signal）
    │        │
    │        ▼
    │    SignalRegistry → SignalDetector
    │
    └──→ T+N 日后（验证时间）
             │
             ├──→ EventStudyAnalyzer（事件维度验证）
             ├──→ AttributionMatrix（判断维度验证）
             └──→ 条件IC/回测（统计维度验证）
```

---

## 3. 组件一：共识修正追踪因子

### 3.1 数据基础

**已有能力**：`get_analyst_forecast()` 返回每只股票当前的分析师一致预期：
- `eps_mean`（EPS 均值）
- `eps_min` / `eps_max`（分歧范围）
- `num_analysts`（覆盖机构数）

**缺失**：历史快照。当前只返回最新值，无历史数据用于计算"修正方向与幅度"。

### 3.2 数据基础设施：历史快照存储

新增 `data_cache/consensus_snapshots/{YYYY-MM-DD}/analyst_forecast.parquet`：

```
列: symbol, year, eps_mean, eps_min, eps_max, num_analysts
行: 全市场有覆盖的股票 (约 2000~3000 只)
频率: 每日（交易日），通过定时任务写入
```

```python
# data_download/consensus_snapshot.py
class ConsensusSnapshotDownloader:
    """每日下载分析师一致预期快照并存储为 Parquet"""

    def run(self, date: str, symbols: list[str] | None = None):
        """
        对每个 symbol 调用 get_analyst_forecast(symbol)，
        合并为全市场 DataFrame，写入:
          data_cache/consensus_snapshots/{date}/analyst_forecast.parquet
        """
```

### 3.3 因子定义

```
analysis_v2/factors/consensus_revision.py   （新文件）
```

**4 个因子**，均继承 `FactorBase`，category=`"sentiment"`：

| 因子名 | 公式 | 含义 |
|--------|------|------|
| `consensus_eps_revision_5d` | `(eps_mean_t - eps_mean_{t-5}) / |eps_mean_{t-5}|` | 近 5 日 EPS 一致预期修正幅度 |
| `consensus_eps_revision_20d` | `(eps_mean_t - eps_mean_{t-20}) / |eps_mean_{t-20}|` | 近 20 日 EPS 一致预期修正幅度 |
| `consensus_coverage_change_20d` | `num_analysts_t - num_analysts_{t-20}` | 覆盖机构数变化（+N 表示新增关注） |
| `consensus_dispersion_change_20d` | `dispersion_t - dispersion_{t-20}`，其中 `dispersion = eps_std / |eps_mean|` | 分歧度变化（负值 = 分歧缩小 = 共识增强） |

**数据加载逻辑**：

```python
class ConsensusRevisionFactor(FactorBase):
    """从历史快照 Parquet 读取前后两个日期的分析师一致预期，计算修正值"""

    error_policy: ClassVar[str] = "tolerant"
    category = "sentiment"

    def __init__(self, name: str, lookback_days: int, metric: str):
        """
        name: 因子名
        lookback_days: 回看天数
        metric: "eps_revision" | "coverage_change" | "dispersion_change"
        """
        self._lookback = lookback_days
        self._metric = metric

    def compute_batch(self, symbols, end_date=None, **kwargs) -> pd.DataFrame:
        date = pd.Timestamp(end_date)
        past_date = date - pd.Timedelta(days=self._lookback)

        df_now = self._load_consensus(date)
        df_past = self._load_consensus(past_date)

        if self._metric == "eps_revision":
            result = (df_now["eps_mean"] - df_past["eps_mean"]) / df_past["eps_mean"].abs()
        elif self._metric == "coverage_change":
            result = df_now["num_analysts"] - df_past["num_analysts"]
        elif self._metric == "dispersion_change":
            disp_now = (df_now["eps_max"] - df_now["eps_min"]) / df_now["eps_mean"].abs()
            disp_past = (df_past["eps_max"] - df_past["eps_min"]) / df_past["eps_mean"].abs()
            result = disp_now - disp_past

        return pd.DataFrame({sym: result.get(sym, float("nan"))
                            for sym in symbols}, index=[date])

    def _load_consensus(self, date) -> pd.Series:
        path = (CACHE_DIR / "consensus_snapshots"
                / date.strftime("%Y-%m-%d") / "analyst_forecast.parquet")
        if not path.exists():
            return pd.Series(dtype=float)
        df = pd.read_parquet(path)
        return df.set_index("symbol")["eps_mean"]  # or other columns
```

### 3.4 融入现有管道

```python
# 注册到 FactorRegistry
register_factor(ConsensusRevisionFactor(
    "consensus_eps_revision_5d", lookback_days=5, metric="eps_revision"
))
# ... 其余 3 个同理

# 参与批量计算（factor_batch pipeline）
# 分类为 sentiment 文件组，走路径 B

# IC 评估
# 预期：在财报季（3-4月、8-9月、10月）IC 显著为正
# 非财报季 IC 可能趋近于 0
evaluator.evaluate(factor_data, close_data, "consensus_eps_revision_20d")
```

### 3.5 配置

```python
# core/config.py 新增：
CONSENSUS_SNAPSHOT_DIR = Path("data_cache/consensus_snapshots")
```

---

## 4. 组件二：事件研究引擎

### 4.1 定位

事件研究是评估层的新模块，**不产生因子**，而是验证方法。它回答："当确认事件发生时，LLM 判断的真受益者是否显著跑赢伪暴露？"

### 4.2 架构

```
analysis_v2/evaluation/event_study.py   （新文件）
```

```python
@dataclass
class EventStudyConfig:
    """事件研究配置"""
    event_dates: pd.DataFrame
    # 列: [symbol, event_date, event_type]
    # event_type: "analyst_upgrade", "price_breakout", "earnings_beat", ...

    pre_window: int = 10              # 事件前窗口（天）
    post_window: int = 60             # 事件后窗口（天）
    estimation_window: int = 120      # 估计窗口（天，用于市场模型）
    benchmark_method: str = "market"  # "market" | "industry" | "constant_mean"
    min_estimation_days: int = 60     # 最少估计期交易日数

@dataclass
class EventStudyResult:
    """事件研究输出"""
    car_series: dict[str, pd.DataFrame]
    # {group_name: DataFrame(cum_abnormal_return, date)}

    bhar_series: dict[str, pd.DataFrame]
    # {group_name: DataFrame(buy_hold_abnormal_return, date)}

    stats: pd.DataFrame
    # 列: group, mean_car, mean_bhar, t_stat, p_value, n_events, positive_ratio

    cross_sectional_test: dict
    # {period: {t_stat, p_value}} — 各窗口期组间差异检验

class EventStudyAnalyzer:
    """事件研究核心分析器"""

    def __init__(self, config: EventStudyConfig):
        self.config = config

    def run(
        self,
        returns_panel: pd.DataFrame,       # date × symbol 日收益矩阵
        factor_panel: pd.DataFrame,        # date × symbol 因子值（暴露分类）
        group_mapping: dict[int, str],     # {factor_value: group_name}
        benchmark_returns: pd.Series | None = None,  # 市场指数日收益
    ) -> EventStudyResult:
        """主入口：按因子分组，计算各组 CAR/BHAR，做显著性检验"""
```

### 4.3 核心算法

#### 异常收益计算

```python
def compute_abnormal_returns(self, symbol, event_date, returns, benchmark_returns):
    """市场模型法计算异常收益"""
    estimation_start = event_date - self.config.estimation_window
    estimation_end = event_date - self.config.pre_window

    # 估计窗口回归：R_i = alpha + beta * R_m + epsilon
    est_returns = returns.loc[estimation_start:estimation_end]
    est_benchmark = benchmark_returns.loc[estimation_start:estimation_end]

    X = sm.add_constant(est_benchmark)  # statsmodels
    model = sm.OLS(est_returns, X).fit()
    alpha, beta = model.params

    # 事件窗口：AR = actual - (alpha + beta * market)
    event_returns = returns.loc[event_start:event_end]
    event_benchmark = benchmark_returns.loc[event_start:event_end]
    expected = alpha + beta * event_benchmark
    ar = event_returns - expected

    return ar

def compute_car(self, ar_series):
    """CAR = 异常收益的累计和"""
    return ar_series.cumsum()

def compute_bhar(self, returns, benchmark_returns):
    """BHAR = (1+R_i)的连乘积 - (1+R_m)的连乘积"""
    stock_bh = (1 + returns).prod() - 1
    bench_bh = (1 + benchmark_returns).prod() - 1
    return stock_bh - bench_bh
```

#### 显著性检验

```python
def patell_z_test(self, car_matrix, ar_std):
    """
    Patell Z 检验（标准化异常收益的横截面 t 检验）
    H0: 事件窗口内 CAR = 0
    """
    std_car = car_matrix.div(ar_std, axis=0)  # 标准化 CAR
    z = std_car.mean(axis=1) * np.sqrt(len(std_car.columns))
    p_value = 2 * (1 - norm.cdf(abs(z)))
    return z, p_value

def bmp_test(self, ar_data):
    """
    BMP (Boehmer-Musumeci-Poulsen) 检验
    允许事件导致的方差增加
    """
    # 横截面方差调整后的 t 检验
    n = len(ar_data.columns)
    sar = ar_data / ar_data.std(axis=0)  # 标准化
    t = sar.mean(axis=1) \
        / sar.std(axis=1).div(np.sqrt(n))
    return t, 2 * (1 - t.cdf(abs(t), df=n-1))
```

#### 组间差异检验

```python
def compare_groups(self, result: EventStudyResult,
                   group_a: str, group_b: str) -> dict:
    """
    检验 group_a (真受益者) 的 CAR 是否显著大于 group_b (伪暴露)
    """
    car_a = result.car_series[group_a]
    car_b = result.car_series[group_b]

    diff = car_a - car_b
    t_stat = diff.mean() / (diff.std() / np.sqrt(len(diff)))
    p_value = 2 * (1 - t.cdf(abs(t_stat), df=len(diff)-1))

    return {
        "mean_car_diff": diff.mean(),
        "t_stat": t_stat,
        "p_value": p_value,
        "significant": p_value < 0.05,
    }
```

### 4.4 确认事件的类型与数据源

| 事件类型 | 事件定义 | 数据源 | 现有支持 |
|----------|---------|--------|---------|
| 分析师上调 | 至少 1 家机构上调 EPS 预期 | `get_analyst_forecast()` + 快照对比 | 部分（需快照） |
| 价格突破 | 收盘价突破 N 日高点 | `signals/breakthrough.py` `BreakoutSignal` | **已有** |
| 量价共振 | 放量突破 + RSI 强势 | `signals/composite.py` 组合 | **已有** |
| 财报验证 | 实际 EPS > 一致预期 + 调升指引 | `get_financial_data()` + `get_analyst_forecast()` | 部分 |
| 机构增持 | 前十大流通股东增持 | `get_fund_holding()` | **已有** |
| 主题共振 | 主题篮子内 ≥30% 股票同步突破 | 组件三（跨股票协同） | **新增** |

### 4.5 可视化

```python
    def plot(self, result: EventStudyResult, output_path: str):
        """3×2 矩阵图"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))

        # (0,0) CAR 曲线：各组对比
        for group, car in result.car_series.items():
            axes[0, 0].plot(car.index, car.values, label=group)
        axes[0, 0].axhline(0, color='gray', linestyle='--')
        axes[0, 0].set_title("CAR by Group")
        axes[0, 0].legend()

        # (0,1) CAR 差值：（真受益 - 伪暴露）
        axes[0, 1].plot(car_diff.index, car_diff.values, color='darkgreen')
        axes[0, 1].fill_between(car_diff.index, 0, car_diff.values, alpha=0.3)
        axes[0, 1].set_title("CAR Spread (True Beneficiary - Pseudo)")

        # (0,2) BHAR 分布：各组直方图
        for group, bhar in result.bhar_series.items():
            axes[0, 2].hist(bhar.values, alpha=0.5, label=group, bins=30)
        axes[0, 2].set_title("BHAR Distribution by Group")

        # (1,0) CAR 时间演变热力图
        # (1,1) 统计表
        # (1,2) 组间差异检验结果
```

### 4.6 融入现有管道

```python
# 不参与"算因子"管道（它不是因子）
# 参与"评估"管道 — 作为 Evaluator 的可选分析步骤

# 1. 已有因子（LLM exposure 分类）
exposure = compute_factor("madog_ai_exposure", date)

# 2. 已有确认信号（从信号体系获取）
confirmation_events = detect_confirmation_events(symbols, date)
# → DataFrame: symbol, event_date, event_type

# 3. 事件研究验证
config = EventStudyConfig(
    event_dates=confirmation_events,
    pre_window=10, post_window=60
)
analyzer = EventStudyAnalyzer(config)
result = analyzer.run(
    returns_panel=daily_returns,
    factor_panel=exposure,
    group_mapping={1: "真受益", 0: "伪暴露", -1: "真受损"},
    benchmark_returns=index_returns
)

# 4. 输出
result.plot("output/event_study_AI_20260525.png")
summary = result.stats  # 统计表
```

---

## 5. 组件三：跨股票协同信号

### 5.1 设计理念

传统的信号/因子是**单股票视角**：对每只股票独立计算，互不影响。

跨股票协同从**主题篮子视角**：当同一主题内多只股票同时满足确认条件，该信号的置信度远高于孤立信号。

### 5.2 实现形态：双层设计

```
┌─────────────────────────────────────────────┐
│  signals/synergy.py          (信号层)        │
│  ThemeResonanceSignal(SignalBase)           │
│  → 实时检测主题共振事件                      │
│  → 输出: buy/sell 信号（被 SignalDetector 管理)│
├─────────────────────────────────────────────┤
│  factors/synergy_factor.py    (因子层)       │
│  ThemeResonanceFactor(FactorBase)           │
│  → 提前计算主题共振分数 (0~1)                │
│  → 输出: per-stock 标量值（被 IC/回测/ML 消费)│
└─────────────────────────────────────────────┘
```

**信号层**：实时检测，跟现有 `SignalDetector` 的 `detect_all()` 投票机制协同。

**因子层**：离线批量计算，跟 `FactorComputer` 的 Parquet 存储协同，走完整的 IC/回测/ML 管道。**这是主要形态**。

### 5.3 因子定义

```
analysis_v2/factors/synergy_factor.py   （新文件）
```

| 因子名 | 值域 | 含义 |
|--------|------|------|
| `theme_resonance_5d` | 0~1 | 过去 5 天，主题篮子内同时触发突破信号的股票比例 |
| `theme_resonance_20d` | 0~1 | 过去 20 天，主题篮子内同时触发突破信号的股票比例 |
| `theme_coherence` | 0~1 | 主题篮子内日收益的横截面相关性（均值），高 = 同步运动 |
| `theme_leader_score` | -1~1 | 该股票在主题中的"领头羊"分数（最先突破、累计涨幅最大） |

```python
class ThemeResonanceFactor(FactorBase):
    """
    主题共振因子：该股票所在主题篮子中，同时触发确认信号的比例。

    compute_batch 逻辑:
    1. 从主题配置获取该 symbol 所属的主题篮子
    2. 对篮子中每只股票检测是否触发确认信号（如收盘价突破 20 日高点）
    3. 统计触发比例 = 触发股票数 / 篮子总股票数
    4. 返回该 symbol 对应的共振分数
    """

    category = "synergy"
    error_policy: ClassVar[str] = "tolerant"

    def __init__(self, name: str, theme_name: str, window: int = 5,
                 confirmation_type: str = "breakout"):
        self._theme = theme_name
        self._window = window
        self._confirmation = confirmation_type

    def compute_batch(self, symbols, end_date=None, **kwargs) -> pd.DataFrame:
        # 1. 根据 theme_name 获取篮子股票列表
        basket = ThemeRegistry.get_basket(self._theme, end_date)

        # 2. 对篮子中每只股票检测确认信号
        firing = self._count_confirmations(basket, end_date, self._window)

        # 3. 计算共振分数
        resonance = firing / max(len(basket), 1)

        # 4. 返回每个 symbol 的共振分数（同一篮子内所有股票得分相同）
        date = pd.Timestamp(end_date)
        values = {sym: resonance for sym in symbols if sym in basket}
        return pd.DataFrame(values, index=[date])
```

### 5.4 主题管理

```
analysis_v2/core/theme_config.py   （新文件）
```

```python
@dataclass
class Theme:
    """主题定义"""
    name: str                              # 如 "AI_基础设施"
    display_name: str                      # 如 "AI 基础设施"
    description: str                       # LLM 生成的主题描述
    start_date: str                        # 首次识别日期
    lifecycle_stage: str                   # emerging/confirming/overheated/weakening/falsified
    stocks: list[str]                      # 候选股票池
    exposure: dict[str, int]               # {symbol: exposure_type}
    # exposure_type: 1=真受益, -1=真受损, 0=伪暴露/中性
    causal_chains: dict[str, str]          # {symbol: "因果链描述"}

class ThemeRegistry:
    """主题注册表 — 管理所有主题的定义和篮子股票"""

    _themes: ClassVar[dict[str, Theme]] = {}

    @classmethod
    def register(cls, theme: Theme):
        cls._themes[theme.name] = theme

    @classmethod
    def get_basket(cls, theme_name: str, date=None) -> list[str]:
        """获取某主题在指定日期的篮子股票列表"""
        theme = cls._themes[theme_name]
        return theme.stocks  # 后续可支持动态篮子

    @classmethod
    def get_exposure(cls, theme_name: str, symbol: str) -> int:
        """获取某股票在某主题下的暴露分类"""
        theme = cls._themes[theme_name]
        return theme.exposure.get(symbol, 0)  # 默认中性
```

### 5.5 确认信号的定义

```python
def _count_confirmations(self, basket, end_date, window):
    """
    确认信号：收盘价突破 N 日高点 + 放量
    复用现有 signals/breakthrough.py 的 BreakoutSignal
    """
    count = 0
    for symbol in basket:
        signal_df = BreakoutSignal(
            lookback_days=20, volume_mult=1.5
        ).detect(symbol, end_date)
        if not signal_df.empty and signal_df["direction"].iloc[-1] == "buy":
            count += 1
    return count
```

### 5.6 作为信号的实时检测（辅助形态）

```python
# signals/synergy.py

class ThemeResonanceSignal(SignalBase):
    """
    实时检测：该股票所在主题是否处于共振状态。

    当 detect(symbol, end_date) 被调用：
    1. 查询该 symbol 的主题归属
    2. 计算共振分数
    3. 如果 resonance >= 0.3，返回 buy 信号
    """
    name = "theme_resonance"
    signal_type = "synergy"

    def detect(self, symbol, end_date=None):
        resonance = ThemeResonanceFactor(
            "theme_resonance_5d", theme_name=self._resolve_theme(symbol), window=5
        ).compute(symbol, end_date)

        if resonance > 0.3:
            return pd.DataFrame([{
                "date": end_date,
                "type": "synergy_resonance",
                "direction": "buy",
                "strength": float(resonance),
                "metadata": {"confirmed_stocks": self._get_firing_stocks()}
            }])
```

### 5.7 融入现有管道

```python
# 因子路径：跟所有其他因子一样
theme_resonance_factor → FactorComputer → Parquet
    → Evaluator.quality_gate → 条件IC（resonance > 0 的子集）
    → single_factor_backtest → 回测（共振高时加仓，低时减仓）

# 信号路径：跟所有其他信号一样
ThemeResonanceSignal → SignalDetector
    → VotingAggregator（参与多信号投票）
    → TimingEngine.scan()（参与实时扫描）
```

---

## 6. 组件四：成败归因矩阵

### 6.1 定位

成败归因矩阵是**独立的后分析模块**，不参与实时因子计算或回测。它操作的对象是"历史判断记录 + 事后市场数据"。

### 6.2 架构

```
analysis_v2/attribution/                  （新目录）
├── __init__.py          # 公开: JudgmentLog, AttributionMatrix, run_attribution()
├── judgment_log.py      # JudgmentRecord 存储 (SQLite, 只追加)
├── matrix.py            # 混淆矩阵构建 + 失败分类
├── decomposition.py     # 收益归因分解 (Brinson 风格)
├── reporting.py         # 归因报告生成 (Markdown)
└── cli.py               # CLI 子命令
```

### 6.3 核心数据类型

```python
# attribution/judgment_log.py

@dataclass
class JudgmentRecord:
    """单条 LLM 结构判断 — 不可篡改"""
    run_id: str                   # 唯一运行ID
    date: str                     # 判断日期 YYYY-MM-DD
    symbol: str                   # 股票代码
    theme: str                    # 主题名
    exposure: str                 # "true_beneficiary"|"true_loser"|"pseudo"|"neutral"
    causal_chain: str             # LLM 因果链（文本）
    confidence: float             # LLM 判断置信度 (0~1)
    confirmation_score: float     # 当时的市场确认分数 (0~1)
    action: str                   # "操作"|"观望"|"回避"|"失效"
    metadata: dict | None         # 附加信息（提示词、模型名等）

@dataclass
class OutcomeRecord:
    """事后验证结果 — 根据行情数据计算"""
    judgment_id: int              # 关联 JudgmentRecord 的 ID
    horizon_days: int             # 验证周期 (如 20, 60, 120 天)
    forward_return: float         # 前向收益
    benchmark_return: float       # 基准收益
    excess_return: float          # 超额收益
    max_drawdown: float           # 期间最大回撤
    confirmed: bool               # 确认信号是否在其间触发
    confirmation_date: str | None # 确认触发的具体日期
    exit_reason: str | None       # 如果超额为负，原因
```

### 6.4 JudgmentLog 存储设计

```sql
-- SQLite: data_cache/judgment_log.db
-- 只追加，创建后不修改

CREATE TABLE judgments (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id      TEXT NOT NULL,
    date        TEXT NOT NULL,           -- YYYY-MM-DD
    symbol      TEXT NOT NULL,
    theme       TEXT NOT NULL,
    exposure    TEXT NOT NULL,
    causal_chain TEXT,
    confidence  REAL,
    confirmation_score REAL,
    action      TEXT NOT NULL,
    metadata    TEXT,                    -- JSON
    created_at  TEXT DEFAULT (datetime('now')),
    UNIQUE(run_id, date, symbol, theme)
);

CREATE TABLE outcomes (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    judgment_id INTEGER REFERENCES judgments(id),
    horizon_days INTEGER NOT NULL,
    forward_return REAL,
    benchmark_return REAL,
    excess_return REAL,
    max_drawdown REAL,
    confirmed   INTEGER DEFAULT 0,      -- boolean
    confirmation_date TEXT,
    exit_reason TEXT,
    computed_at TEXT DEFAULT (datetime('now'))
);

-- 索引
CREATE INDEX idx_judgments_date ON judgments(date);
CREATE INDEX idx_judgments_theme ON judgments(theme);
CREATE INDEX idx_judgments_symbol ON judgments(symbol);
CREATE INDEX idx_outcomes_judgment ON outcomes(judgment_id);
```

```python
class JudgmentLog:
    """判断日志 CRUD"""

    def __init__(self, db_path: str = None):
        self.db_path = db_path or str(TEMP_AUDIT_DIR / "judgment_log.db")
        self._ensure_tables()

    def record(self, judgments: list[JudgmentRecord]) -> list[int]:
        """批量写入判断记录，返回 ID 列表。已存在则跳过。"""
        ...

    def get_by_date(self, date: str) -> list[JudgmentRecord]:
        """查询某日所有判断"""
        ...

    def get_by_theme(self, theme: str, start: str = None, end: str = None):
        """查询某主题的历史判断"""
        ...

    def compute_outcomes(
        self, judgment_ids: list[int],
        horizons: list[int] = [20, 60, 120]
    ):
        """对指定判断，计算事后验证结果并写入 outcomes 表"""
        ...

    def mark_exit(self, judgment_id: int, reason: str):
        """标记某判断已退出（如因果链断裂）"""
        ...
```

### 6.5 归因矩阵

```python
# attribution/matrix.py

class AttributionMatrix:
    """四象限成败归因"""

    def __init__(self, judgment_log: JudgmentLog):
        self.log = judgment_log

    def build(
        self,
        date_range: tuple[str, str],
        horizon: int = 60                # 验证周期
    ) -> dict:
        """
        构建混淆矩阵:

                      市场确认 (+)    市场未确认 (-)
        LLM 判断:
        真受益者 ✅    TP (操作成功)    FP (看错/太早)
        伪暴露/中性 ✗   FN (错过机会)    TN (成功回避)

        返回:
        {
            "matrix": [[TP, FP], [FN, TN]],
            "precision": TP / (TP+FP),
            "recall": TP / (TP+FN),
            "accuracy": (TP+TN) / total,
            "excess_return": {  # 各象限平均超额收益
                "TP": 0.12, "FP": -0.03, "FN": 0.05, "TN": 0.00
            }
        }
        """
        ...

    def classify_failure(self, judgment: JudgmentRecord,
                         outcome: OutcomeRecord) -> str:
        """
        假阳性（FP: 判断真受益但结果亏损）归因：

        - "LLM_判断错误"：公司根本不受益于该主题
        - "时序太早"：逻辑对但市场还没开始确认
        - "因果链断裂"：判断时有道理但后来失效（如政策变化）
        - "确认信号假阳性"：确认信号误触发了
        - "宏观冲击"：系统性风险，非个股原因
        """
        ...

    def summary(self) -> pd.DataFrame:
        """按主题、按暴露类型、按行动决策汇总统计"""
        ... 
```

### 6.6 收益归因分解

```python
# attribution/decomposition.py

class ReturnDecomposer:
    """
    Brinson 风格的收益归因：把策略收益分解为结构来源。

    总收益 = 主题 Beta 收益 + 结构 Alpha + 确认时机收益 + 残差
    """

    def decompose(
        self,
        portfolio_returns: pd.Series,      # 组合日收益
        benchmark_returns: pd.Series,      # 基准收益（如沪深300）
        factor_exposures: pd.DataFrame,    # date × factor 暴露矩阵
        theme_exposures: pd.DataFrame,     # date × theme 暴露矩阵
    ) -> dict:
        return {
            "total_return": ...,
            "beta_return": ...,             # 市场 Beta 贡献
            "theme_beta_return": ...,       # 主题 Beta 贡献
            "structure_alpha": ...,         # 真受益 vs 伪暴露的选择 Alpha
            "timing_alpha": ...,            # 确认时机 Alpha
            "residual": ...,
        }
```

### 6.7 可视化报告

```python
# attribution/reporting.py

def generate_attribution_report(
    log: JudgmentLog,
    date_range: tuple[str, str],
    output_dir: str
) -> str:
    """生成完整的归因 Markdown 报告"""
```

报告结构：
```
# 主题验证归因报告

## 1. 总览
- 覆盖主题: 3 个
- 总判断数: 450 条
- 验证周期: 60 天

## 2. 成败矩阵
- TP: 120 (26.7%)   → 操作成功
- FP: 35 (7.8%)     → 需要归因
- TN: 250 (55.6%)   → 成功回避
- FN: 45 (10.0%)    → 错失机会

## 3. 假阳性归因
- LLM_判断错误: 12 (34%)
- 时序太早: 15 (43%)
- 因果链断裂: 5 (14%)
- 宏观冲击: 3 (9%)

## 4. 收益分解
- 总收益: +15.2%
- Beta 贡献: +8.1%
- 主题 Beta: +3.2%
- 结构 Alpha: +5.8%
- 确认时机: -1.9%
```

### 6.8 CLI 接口

```python
# attribution/cli.py

# 写入判断
# analysis-v2 attribution record \
#   --theme "AI_基础设施" \
#   --date 2026-05-25 \
#   --input judgments.json

# 计算事后验证
# analysis-v2 attribution verify \
#   --date-range 2026-01-01 2026-06-01 \
#   --horizon 60

# 生成归因报告
# analysis-v2 attribution report \
#   --date-range 2026-01-01 2026-06-01 \
#   --output output/attribution_report.md
```

---

## 7. 数据流与存储设计

### 7.1 存储层全景

```
data_cache/
├── consensus_snapshots/           ★ 新增 — 分析师预期历史快照
│   ├── 2026-05-25/
│   │   └── analyst_forecast.parquet
│   └── ...
│
├── themes/                        ★ 新增 — 主题定义与判断
│   ├── AI_基础设施/
│   │   ├── theme.json            # 主题元数据
│   │   ├── exposure.parquet      # date × symbol 暴露分类
│   │   └── confirmation.parquet  # date × symbol 确认分数
│   ├── 电力瓶颈/
│   └── ...
│
├── factors/                       [已有] — 因子计算结果
│   └── sentiment/                 # 共识修正因子写到此文件组
│       └── factors.parquet
│
└── judgment_log.db               ★ 新增 — 判断日志 (SQLite)
```

### 7.2 数据流总览

```
T日: 运行周期

1. [外部] LLM 引擎生成结构判断
   → 写入 JudgmentLog（不可篡改）
   → 写入 themes/{theme}/exposure.parquet（作为因子数据）

2. [因子计算] FactorComputer / factor_batch pipeline
   → 共识修正因子从 consensus_snapshots/ 读取
   → 主题共振因子从 themes/ 读取篮子
   → 所有因子写入 factors/*.parquet

3. [IC 评估] Evaluator
   → 条件IC：只计算确认信号触发的子集
   → 事件研究：当确认事件发生时触发
   → 常规IC/质量门/评分

4. [回测] single_factor_backtest / multi_factor_backtest
   → 因子作为选股信号
   → 共振分数作为仓位权重乘数

5. [归因] （定期，如每月）
   → 加载 JudgmentLog 的历史判断
   → 计算事后验证 OutcomeRecord
   → 构建归因矩阵 + 失败分类
   → 生成归因报告
```

### 7.3 路径常量

```python
# core/config.py 新增：

# 共识快照
CONSENSUS_SNAPSHOT_DIR = Path("data_cache/consensus_snapshots")

# 主题数据
THEME_DATA_DIR = Path("data_cache/themes")

# 判断日志
JUDGMENT_LOG_PATH = Path("data_cache/judgment_log.db")
```

---

## 8. 实现计划

### 8.1 分阶段实施

| 阶段 | 范围 | 文件 | 预估工作量 |
|------|------|------|-----------|
| **Phase 1** | 共识修正追踪 | `data_download/consensus_snapshot.py`<br>`factors/consensus_revision.py`<br>`core/config.py` (+配置) | 2~3 天 |
| **Phase 2** | 事件研究 | `evaluation/event_study.py`<br>`tests/test_event_study.py` | 2 天 |
| **Phase 3** | 跨股票协同 | `core/theme_config.py`<br>`factors/synergy_factor.py`<br>`signals/synergy.py` | 2 天 |
| **Phase 4** | 成败归因矩阵 | `attribution/` 完整模块 | 3~4 天 |
| **Phase 5** | 集成测试 + CLI | `cli_commands/attribution.py`<br>端到端测试 | 2 天 |

### 8.2 文件清单

```
analysis_v2/
├── core/
│   ├── config.py              # 修改: 新增 CONSENSUS_SNAPSHOT_DIR, THEME_DATA_DIR, JUDGMENT_LOG_PATH
│   └── theme_config.py        # 新增: Theme/ThemeRegistry 数据类
│
├── data_download/
│   └── consensus_snapshot.py  # 新增: 分析师预期快照下载器
│
├── factors/
│   ├── consensus_revision.py  # 新增: 共识修正因子 (4个)
│   └── synergy_factor.py      # 新增: 主题共振因子 (4个)
│
├── signals/
│   └── synergy.py             # 新增: 主题共振信号 SignalBase
│
├── evaluation/
│   ├── event_study.py         # 新增: 事件研究分析器
│   └── conditional_ic.py      # 新增: 条件IC计算（可选，可集成到 quality_gate）
│
├── attribution/               # 新增目录
│   ├── __init__.py
│   ├── judgment_log.py        # JudgmentLog (SQLite CRUD)
│   ├── matrix.py              # AttributionMatrix
│   ├── decomposition.py       # ReturnDecomposer
│   ├── reporting.py           # 报告生成
│   └── cli.py                 # CLI 子命令
│
├── cli_commands/
│   └── attribution.py         # 修改: 注册 attribution 子命令
│
└── tests/
    ├── test_consensus_revision.py
    ├── test_event_study.py
    ├── test_synergy_factor.py
    └── test_attribution.py
```

### 8.3 配置修改

```python
# core/config.py 在 FACTOR_CACHE_DIR 后添加：

# ── 主题验证系统 ──
THEME_DATA_DIR = CACHE_DIR / "themes"
CONSENSUS_SNAPSHOT_DIR = CACHE_DIR / "consensus_snapshots"
JUDGMENT_LOG_PATH = CACHE_DIR / "judgment_log.db"
```

---

## 9. 验证方法

### 9.1 每个组件的验证维度

| 组件 | 验证方法 | 成功标准 |
|------|---------|---------|
| 共识修正 | 条件IC（财报季 vs 非财报季） | 财报季 IC ≥ 0.03, 非财报季 IC ≈ 0 |
| 事件研究 | CAR 组间差异 t 检验 | 真受益者 CAR > 伪暴露 CAR, p < 0.05 |
| 跨股票协同 | 条件IC（共振高 vs 共振低子集） | 共振高时因子 IC 显著大于共振低时 |
| 成败归因 | 混淆矩阵 + 超额收益对比 | 操作类胜率 > 观望类胜率 > 回避类准确率 |

### 9.2 系统级端到端验证

```python
def test_end_to_end():
    """
    完整回测验证链:

    1. 取历史区间 [2023-01, 2026-05]
    2. 对区间内每个月:
       a. 模拟 LLM 产生结构判断（或使用规则引擎替代）
       b. 写入 JudgmentLog
       c. 计算共识修正因子的 IC
       d. 计算主题共振因子的条件 IC
    3. 事件研究：取区间内所有确认事件，验证组间 CAR 差异
    4. 归因矩阵：对所有判断做事后验证
    5. 回测：按"真受益+高确认"入选，等权组合

    成功标准:
    - 条件IC: IC_confirmed > IC_unconfirmed（差值显著）
    - 事件研究: 真受益 CAR spread > 0（统计显著）
    - 回测: "操作"组合 Sharpe > 主题等权 Sharpe > "回避"组合 Sharpe
    - 归因: 假阳性率 < 30%, 且可归因（非随机）
    """
```

### 9.3 前向偏差控制

```python
def test_forward_bias():
    """
    验证 LLM 判断无前向偏差:

    1. 使用规则引擎生成"伪-LLM"判断（无前向偏差）
    2. 对比 LLM 判断 vs 规则判断的绩效差异
    3. 差异不应系统性地归因于 LLM 训练数据的前向信息

    如果差异显著，说明 LLM 判断中包含了训练数据中的前向信息，
    需要用确认信号做筛选（只有被市场确认的判断才用于交易）。
    """
```

---

## 10. 与现有系统的关系

### 10.1 与 ai_gen_factors 的关系

现有 `ai_gen_factors.py` 把 LLM 当"另类数据生成器"——生成 per-stock per-date 标量值，用 IC 检验。

本系统的新增因子（共识修正、主题共振、市场确认）同样生成标量值，同样注册为 `FactorBase`，同样走 IC/回测管道。

**关键差异**：这些因子的评估需要**条件化**（按确认状态分层），因为它们的有效区间取决于市场确认阶段，而非全时段。

### 10.2 对现有模块的影响

| 现有模块 | 影响 |
|----------|------|
| `factors/` | 新增 8 个因子类，不影响现有因子 |
| `signals/` | 新增 1 个信号类，不影响现有信号 |
| `evaluation/` | 新增 event_study 模块，不影响现有评估器 |
| `backtesting/` | **无修改** — 新因子通过标准接口进入回测 |
| `factor_batch/` | 共识修正因子归入 sentiment 文件组，共振因子归入 synergy 文件组 |
| `core/config.py` | 新增 3 个路径常量 |
| `data_download/` | 新增共识快照下载器 |

### 10.3 不依赖 LLM 的可独立运行路径

所有四个组件在设计上**不强制依赖 LLM**：

| 组件 | 无 LLM 时的替代方案 |
|------|-------------------|
| 共识修正 | 仅依赖分析师一致预期数据（已有数据源） |
| 事件研究 | 事件可由规则引擎定义（价格突破、财报公布等） |
| 跨股票协同 | 主题篮子可通过行业分类 + 关键词规则构建 |
| 成败归因 | JudgmentRecord 可来自规则引擎或手动标注 |

这确保了即便 LLM 集成未完成，各组件仍可独立开发、测试和验证。

---

## 附录 A：条件 IC 计算方法

```python
# evaluation/conditional_ic.py

def compute_conditional_ic(
    factor_panel: pd.DataFrame,     # date × symbol 因子值
    returns_panel: pd.DataFrame,    # date × symbol 未来收益
    condition_mask: pd.DataFrame,   # date × symbol 布尔掩码
) -> dict:
    """
    计算条件 IC：只在 condition_mask 为 True 的样本上计算 IC

    对比:
    - ic_full: 全样本 IC（含噪音区间）
    - ic_conditional: 条件 IC（仅确认区间）
    - ic_diff: ic_conditional - ic_full
    - n_conditional: 条件区间样本数
    """
    masked_factor = factor_panel.where(condition_mask)
    masked_returns = returns_panel.where(condition_mask)

    ic_conditional = masked_factor.corrwith(masked_returns, method="spearman", axis=1)
    ic_full = factor_panel.corrwith(returns_panel, method="spearman", axis=1)

    return {
        "ic_full_mean": ic_full.mean(),
        "ic_conditional_mean": ic_conditional.mean(),
        "ic_diff": ic_conditional.mean() - ic_full.mean(),
        "n_conditional": condition_mask.sum().sum(),
        "conditional_pct": condition_mask.mean().mean() * 100,
    }
```

## 附录 B：Brinson 收益归因公式

```
总收益 = Σ w_i × R_i

     = Σ w_i_b × R_i_b          (Beta: 基准配置收益)
     + Σ Δw_i × R_i_b           (配置: 行业/主题超配收益)
     + Σ w_i_b × (R_i - R_i_b)  (选股: 行业内个股选择收益)
     + 交互项                     (残差)

其中:
  w_i = 实际权重    w_i_b = 基准权重
  R_i = 实际收益    R_i_b = 基准收益

特定于 Mad Dog Alpha 的扩展:
  theme_beta = Σ w_theme × R_theme           (主题 Beta)
  structure_alpha = Σ (w_true - w_all) × R   (真受益 vs 主题等权)
  timing_alpha = Σ w × (R_with_conf - R_without_conf)  (确认时机)
```
