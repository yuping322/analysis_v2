# Alpha 后端详细设计

> **状态**: 详细设计 | **类别**: 架构 | **日期**: 2026-08-20
> **前置**: `quant_manager_capability_gap_20260820.md`（差什么）· `quant_alpha_platform_reuse_plan_20260820.md`（挂点与组件契约）· `capability_positioning_and_strategy_20260820.md`（战略定位）
> **任务拆分**: `docs/plans/backend_tasks/`（11 个可独立开工验收的组件任务）
> **范围**: 后端三层的详细设计——Provider 层、风险模型层、组合构建层，外加成本与归因的接线改造。只给设计与契约，不含实现。
> **对标**: 衍复路线（周频、低换手、极致分散、强约束、强归因），见战略文档 §5
>
> ⚠️ **2026-09-01 起本文 §3 / §4 / §6 已失效**：按
> [ADR-0014](../adr/0014-single-strategy-scope.md)，风险模型、组合构建层、
> 因子归因整体移出主链到 `portfolio_lab/`（项目定位收敛为单策略研究平台）。
> 这三节描述的能力仍然存在，只是不在 `analysis_v2/` 里——实现见
> `portfolio_lab/{risk_model,portfolio,attribution.py}`。
> §2（Provider 层）与 §5（成本模型）仍然有效，留在主链。

---

## 0. 设计目标与非目标

**目标**：让主链具备"从打分面板到合规权重矩阵"的完整能力，且同一套代码通过配置差异支撑多条产品线。

**非目标**（明确不做，避免范围蔓延）：
- 不做日内多次调仓的执行语义（受 ADR-0005 约束，另行决策）
- 不做实盘下单、撮合、柜台
- 不做交易所合规监控（撤单率/申报速率/自成交）
- 不做因子挖掘（ADR-0006 已迁出 qsearch）

**成功判据**：同一份 ScorePanel + 两份约束配置 → 跑出两条产品线，所有约束项在输出权重上可逐条验证成立，且预测跟踪误差通过偏误检验。

---

## 1. 模块树

```
analysis_v2/
├── data/
│   └── providers/                  【新增】Layer 0
│       ├── __init__.py
│       ├── universe.py             AShareUniverse
│       ├── status.py               AShareStatus
│       ├── industry.py             MultiIndustry
│       └── benchmark.py            IndexWeights
│
├── factors/
│   ├── barra.py                    【复用】暴露载荷
│   └── risk_model/                 【新增】Layer 1
│       ├── __init__.py
│       ├── exposures.py            B 矩阵组装与标准化
│       ├── factor_returns.py       横截面 WLS 回归
│       ├── covariance.py           Σf 估计
│       ├── specific.py             Δ 估计
│       ├── registry.py             RiskModelRegistry
│       └── types.py                RiskModel 数据类
│
├── backtesting/
│   ├── portfolio/                  【新增】Layer 2
│   │   ├── __init__.py
│   │   ├── constraints.py          ConstraintSet
│   │   ├── builder.py              PortfolioBuilder
│   │   ├── backends.py             求解器后端
│   │   └── diagnostics.py          约束违反诊断
│   ├── cost_model.py               【改造】接入冲击成本
│   ├── strategy_runner.py          【不动】execute_weights 签名不变
│   └── attribution.py              【扩展】多期归因链
│
└── strategies/
    ├── config.py                   【扩展】StrategyMeta 增加 constraints 字段
    └── context.py                  【扩展】StrategyContext 增加 benchmark_provider
```

**改动范围统计**：新增 3 个包（14 个文件），改造 4 个既有文件，`execute_weights` 与 `Strategy.generate()` 契约不变。

---

## 2. Provider 层详细设计

### 2.1 协议

前三个协议**已在** `strategies/context.py:42-64` 声明（注释标注 "M5 prerequisite — real impl deferred"），本设计只补实现。第四个新增，形状与前三个同构。

```python
# 已有，不改
class UniverseProvider(Protocol):
    def members(self, date: pd.Timestamp, universe_name: str) -> set[str]: ...

class SecurityStatusProvider(Protocol):
    def at(self, date: pd.Timestamp) -> pd.Series: ...      # symbol -> status code

class IndustryProvider(Protocol):
    def at(self, date: pd.Timestamp, level: int) -> pd.Series: ...  # symbol -> industry code

# 新增，同构
class BenchmarkProvider(Protocol):
    def weights(self, date: pd.Timestamp, index_code: str) -> pd.Series: ...   # symbol -> weight
    def buckets(self, date: pd.Timestamp, index_code: str) -> pd.Series: ...   # symbol -> bucket label
```

`buckets` 服务衍复式分桶约束：对中证全指，bucket ∈ {csi300, csi500, csi1000, other}；对其他指数可返回全 `in`/`out` 两值，退化为成分内外二分。

### 2.2 语义规则（三条，不可违反）

1. **as-of 语义**：给定日期返回**当日快照**，绝不返回"最新"。这是防幸存者偏差的唯一手段。
2. **缺失即失败**：查询日期早于数据起始或晚于末端时抛 `ProviderDataMissing`，**不返回最近可得值**。静默回退是幸存者偏差的主要来源。
3. **只读**：Provider 不做任何写入或缓存失效。

### 2.3 universe_name 取值表

| 取值 | 含义 | 来源 |
|---|---|---|
| `all` | 全 A 剔除不可交易 | 行情表 |
| `top{N}` | 按当日总市值前 N | 市值面板 |
| `csi300` / `csi500` / `csi1000` / `csi2000` / `csiA500` / `csi_all` | 指数成分 | `get_index_components` |
| `wind_smallcap` / `star_chinext` | 概念/板块域 | 板块映射 |

**统一叠加的排除项**（可配置开关）：ST/\*ST、上市未满 N 日、退市整理期、市值上下限、显式黑名单。

### 2.4 数据落库

这一层的**真正工作量在数据不在代码**。需落库的 PIT 表：

| 表 | 粒度 | 关键点 |
|---|---|---|
| `index_constituent_weight` | (date, index_code, symbol) | 逐日权重；A500/中证全指/万得小市值必须覆盖 |
| `security_status` | (date, symbol) | ST/停牌/退市/涨跌停 |
| `industry_map` | (date, symbol, scheme, level) | scheme ∈ {sw, citic}，带历史版本 |
| `index_total_return` | (date, index_code) | 全收益口径（红利指增对标必需） |

存储复用 `factor_batch/store.py` 的分区与写入路径，不新建存储层。

### 2.5 验收

- 任取历史日期，四个 Provider 均返回当日快照；
- 用它们跑一遍现有策略，结果与改造前**逐值一致**（回归保护，防止 Provider 引入意外过滤）；
- 边界日期（数据起点、终点、非交易日）抛出明确异常而非静默返回。

---

## 3. 风险模型层详细设计

### 3.1 数据结构

产出物形状**已被消费端定死**——`risk_decomp.factor_risk_decomposition(weights, factor_loadings, factor_cov, specific_risk)`。照此定义：

```python
@dataclass(frozen=True)
class RiskModel:
    date: pd.Timestamp
    exposures: pd.DataFrame      # B: index=symbol, columns=factor  (n×k)
    factor_cov: pd.DataFrame     # Σf: index=columns=factor         (k×k)
    specific_risk: pd.Series     # Δ 的对角线（标准差口径）: index=symbol (n)
    factor_returns: pd.Series | None = None   # 当日因子收益，诊断用
    meta: dict[str, Any] = field(default_factory=dict)  # 模型名、估计窗口、样本数
```

**口径约定**（写死在契约里，避免歧义）：
- `specific_risk` 存**标准差**不是方差，日频口径；
- `factor_cov` 存**日频协方差**，年化在消费端做；
- `exposures` 已标准化（见 3.2）。

### 3.2 Step 1 — 暴露矩阵 B

**因子集合**：
```
风格因子   复用 factors/barra.py 十因子
           Beta / Momentum / Size / NonLinearSize / BookToPrice /
           EarningsYield / Growth / Profitability / ResidualVolatility / Liquidity
行业因子   IndustryProvider 出的哑变量（sw_l1 或 citic_l1，按模型配置）
国家因子   全 1 列（可选，与行业因子共线时需加约束）
自建因子   按 FactorBase 写，打 risk_factor 标签，走同一 FactorRegistry
```

**标准化流程**（顺序不可换）：
1. 去极值：按截面 MAD 或分位截断；
2. 缺失填充：行业内中位数；
3. 标准化：**市值加权去均值 + 等权标准差**（Barra 标准做法——保证市值加权组合在风格因子上暴露为 0）；
4. 行业哑变量不标准化。

**共线性处理**：行业因子与国家因子共线，需施加"行业因子的市值加权和为 0"的约束，或去掉国家因子。设计上选**保留国家因子 + 约束回归**，因为这样国家因子吸收市场收益，风格因子解释更干净。

### 3.3 Step 2 — 因子收益（横截面 WLS）

对每个交易日 t：

```
r_t = B_{t-1} · f_t + u_t
```

- `r_t`：当日个股收益（**已复权**）；
- `B_{t-1}`：**前一日**的暴露（避免同期信息泄漏，这是最容易写错的地方）；
- 权重：`sqrt(市值)`（Barra 标准，降低小盘噪声主导）；
- 约束：行业因子的市值加权和为 0（若保留国家因子）；
- 求解：带线性约束的加权最小二乘，闭式解或 `scipy.optimize.lsq_linear`。

**设计矩阵构建复用** `evaluation/neutralization.py:145` 的 `_build_design_matrix`。**理由**：中性化与风险模型用的是同一个设计矩阵，两套实现必然漂移，届时"中性化后的因子"与"风险模型的残差"对不上，归因就不可信。

**输出**：`factor_returns` 面板（date × factor）+ 残差面板 `u` （date × symbol），两者都落盘。

### 3.4 Step 3 — Σf 估计

三步串联，每步都有明确目的：

```
① EWMA 协方差
   Σ_raw[i,j] = Σ_τ λ^τ · (f_i,t-τ - μ_i)(f_j,t-τ - μ_j) / Σ_τ λ^τ
   波动与相关分别设半衰期（波动半衰期短、相关半衰期长，行业标准做法）

② Newey-West 自相关调整
   加上滞后项的加权和，修正因子收益的序列相关
   （日频因子收益普遍存在一阶自相关，不修正会低估长周期风险）

③ 特征值调整
   蒙特卡洛：用估计的 Σf 生成模拟因子收益 → 重新估计 → 比较特征值
   得到偏误因子后放大被低估的特征值方向
   （目的：QP 优化器会系统性地在最小特征值方向上超配——这是优化器
     "吃掉"估计误差的必然结果，不修正则实际 TE 稳定高于预测 TE）
```

第 ③ 步是**必需项不是可选项**：没有它，优化出的组合预测 TE 会系统性偏低，衍复那种"跟踪误差控制在 1.5% 以内"的承诺无法兑现。

### 3.5 Step 3b — Δ 特异风险

```
① 残差波动 EWMA        σ_u,i 的指数加权估计
② 结构化模型            对样本不足或残差异常的股票，用
                        log(σ_u) ~ 市值 + 流动性 + 行业 回归填补
③ 贝叶斯收缩            向同市值分组均值收缩，收缩强度与样本量反相关
```

### 3.6 多模型注册

```python
class RiskModelRegistry(Registry):   # core/registry.py::Registry 子类，与 FactorRegistry 同款
    _items: dict[str, RiskModelSpec] = {}
```

注册项示例：`barra_cn`（标准风格 + 中信一级）、`inhouse_v1`（自研因子集）。

**口径折算**（衍复做法：自研模型控制，Barra 口径对外报告）不是新机制——就是对同一组合用两个模型各算一次暴露，输出一张对照表。

### 3.7 验收

1. 三元组能直接喂进 `risk_decomp.factor_risk_decomposition` 不报错；
2. **偏误检验**：对历史组合序列，计算 `实际收益 / 预测波动` 的标准化残差，其样本标准差应接近 1.0（显著大于 1 说明低估风险，小于 1 说明高估）；
3. 因子收益序列的经济合理性抽查（如市场下跌日 Beta 因子收益为负）。

---

## 4. 组合构建层详细设计

### 4.1 ConstraintSet

声明式描述，与求解方法完全解耦。

```python
@dataclass(frozen=True)
class ConstraintSet:
    # ── 基准 ──
    benchmark: str | None = None            # 指数代码；None = 绝对收益模式

    # ── 个股 ──
    active_stock_dev: float | None = None   # |w - w_b| ≤ δ
    abs_stock_cap: float | pd.Series | None = None   # 标量或按 symbol 的向量（支持市值分层）
    abs_stock_floor: float = 0.0

    # ── 风格 ──
    style_bounds: float | dict[str, float] | None = None   # σ 口径；标量或按因子
    style_penalty: float | None = None      # 软惩罚系数；与 bounds 可并用

    # ── 行业 ──
    industry_dev: float | None = None
    industry_overrides: dict[str, tuple[float, float]] | None = None  # 定向规则

    # ── 结构 ──
    constituent_min: float | None = None    # 成分股权重占比下限
    bucket_fit: float | None = None         # 分桶权重比例拟合上限（标准差口径）

    # ── 持仓 ──
    min_holdings: int | None = None
    max_holdings: int | None = None
    mcap_bounds: tuple[float, float] | None = None   # 市值上下限（亿元）
    blacklist: set[str] | None = None

    # ── 交易 ──
    turnover_limit: float | None = None
    tc_penalty_l1: float = 0.0
    tc_penalty_l2: float = 0.0

    # ── 目标 ──
    objective: Literal["utility", "sharpe", "alpha_max"] = "utility"
    risk_aversion: float = 1.0
    te_target: float | None = None

    # ── 方向（见组件契约 §9.5：CTA/多空的唯一放宽点）──
    allow_short: bool = False
```

**九家的配置映射举例**：

| 管理人产品线 | 配置 |
|---|---|
| 蒙玺 A500 指增 | `active_stock_dev=0.01, style_bounds=0.3, industry_dev=0.02, constituent_min=0.80, min_holdings=300, max_holdings=600` |
| 量派 300 中性多头腿 | `style_bounds=0.1, industry_dev=0.02, abs_stock_cap=0.01, constituent_min=0.80, objective="sharpe"` |
| 衍复 中证全指指增 | `active_stock_dev=0.02, style_bounds=0.3, bucket_fit=0.25, min_holdings=4000, turnover_limit=...` |
| 龙旗 双创精选 | `abs_stock_cap=分层Series(1000亿以上0.05/500-1000亿0.03/其余0.01), style_penalty=..., benchmark=None` |
| 聚宽 2000 指增 | `abs_stock_cap=0.005, style_bounds={"Size":0.2,"*":0.5}, industry_dev=0.05, mcap_bounds=(20e8, inf)` |

**这张表是 ConstraintSet 字段设计的验收标准**：九家任一产品线都能只靠配置表达，不写代码。

### 4.2 PortfolioBuilder 接口

```python
class PortfolioBuilder:
    def __init__(self, constraints: ConstraintSet, backend: str = "cvxpy"): ...

    def build(
        self,
        alpha: pd.Series,                  # index=symbol
        risk_model: RiskModel,
        *,
        benchmark_weights: pd.Series | None = None,
        prev_weights: pd.Series | None = None,
        tradable: pd.Series | None = None,   # bool, 不可交易的冻结在 prev
        industry: pd.Series | None = None,
        buckets: pd.Series | None = None,
        mcap: pd.Series | None = None,
    ) -> BuildResult: ...

@dataclass(frozen=True)
class BuildResult:
    weights: pd.Series
    status: str                       # optimal / optimal_inaccurate / infeasible
    diagnostics: ConstraintDiagnostics    # 每条约束的实际取值与松紧
    objective_value: float
```

**逐日调用，外层循环组装成 date×symbol 矩阵**，交给 `Strategy.generate()` 返回——回到既有契约。

### 4.3 求解的关键技术点：n≈5000 怎么解

这是能否支撑衍复式产品线的分水岭。

**朴素写法的问题**：`cp.quad_form(w, Sigma)` 需要 5000×5000 稠密协方差——约 200MB，且 OSQP 的 KKT 分解会退化。

**解法：用因子结构展开风险项。** 既然 `Σ = BΣf Bᵀ + Δ`：

```
wᵀΣw  =  wᵀBΣfBᵀw + wᵀΔw
      =  quad_form(Bᵀw, Σf)  +  sum_squares(sqrt(diag(Δ)) ⊙ w)
         └── k×k, k≈40 ──┘      └──── 对角, O(n) ────┘
```

规模从 O(n²)=25,000,000 降到 O(nk)=200,000，**两个数量级**。

这也是 §3 必须先于 §4 落地的硬性原因：**没有因子结构的风险模型，就没有可解的大规模优化**。

### 4.4 约束的数学表达

统一引入主动权重 `a = w − w_b`，所有相对约束施加在 `a` 上：

| 约束 | 表达式 |
|---|---|
| 预算 | `sum(w) == 1`（多空模式下 `sum(w) == 0` 或按需） |
| 个股主动偏离 | `-δ ≤ a ≤ δ` |
| 个股绝对上限 | `0 ≤ w ≤ cap`（cap 可为向量，天然支持分层） |
| 风格暴露 | `-s ≤ Bstyleᵀ a ≤ s` |
| 行业偏离 | `-d ≤ Hᵀ a ≤ d`，H 为行业哑变量 |
| 行业定向 | 对指定行业单独收紧上下界 |
| 成分占比 | `mᵀ w ≥ θ`，m 为成分掩码 |
| 分桶拟合 | 对每个桶 `\|Σ_bucket w − Σ_bucket w_b\| ≤ β`；β 由 `bucket_fit` 换算 |
| 换手 | `norm1(w − w_prev) / 2 ≤ τ`（引入辅助变量线性化） |
| 停牌冻结 | `w[i] == w_prev[i]` for i in 不可交易 |
| 跟踪误差 | `quad_form(Bᵀa, Σf) + sum_squares(sqrt(Δ)⊙a) ≤ te²` |

**持仓数不用基数约束**（那是整数规划，n=5000 时不可解）。改用两段式：
1. 优化时用 `abs_stock_floor` 施加最小权重阈值（软化），
2. 事后调用 `strategies/risk/min_holdings.py::enforce_min_holdings` 兜底。

### 4.5 目标函数

```
utility     max  αᵀw − (λ/2)·risk(w) − tc_l1·‖w−w_prev‖₁ − tc_l2·‖w−w_prev‖₂²
sharpe      max  αᵀw / sqrt(risk(w))     → 转为 SOCP，或固定 risk 上界后最大化 αᵀw 的等价形式
alpha_max   max  αᵀw  s.t. TE ≤ te_target
```

量派"优化目标夏普最高"对应第二种。工程上用"固定风险预算最大化 alpha"的等价形式求解，避免分式规划。

### 4.6 失败处理（重要）

**现有 `ml/platform/.../qp_optimizer.py:96` 的静默回退等权 TopN 是必须废弃的反模式**——回测不报错但结果完全不是一回事，比崩溃危险得多。

新设计的失败策略：

| 情形 | 处理 |
|---|---|
| cvxpy 未安装 | 启动即 `ImportError`，不回退 |
| 求解 infeasible | 抛 `InfeasibleConstraints`，附带**诊断**：逐条报告哪些约束互斥 |
| 求解 inaccurate | 记 warning，返回结果并在 `status` 中标注，由调用方决定 |
| 数值不稳定 | 自动松弛顺序：先松 `te_target` → 再松 `turnover_limit` → 记录松弛量；**风格与行业约束永不自动松弛** |

`ConstraintDiagnostics` 需报告每条约束的实际取值与剩余余量——这既服务调试，也直接产出尽调所需的合规证明。

### 4.7 配置化：一份 YAML = 一条产品线

`ConstraintSet` 挂在 `strategies/config.py::StrategyMeta` 上，注册进 `ALL_STRATEGIES`（ADR-0004）。九家的"一套模型 + 不同约束 = N 条产品线"结构由此天然表达。

---

## 5. 成本模型改造

**原则：`execute_weights` 签名不变**，成本作为注入项升级。

```python
@dataclass(frozen=True)
class TradingCosts:            # 既有，保持兼容
    commission: float = 0.0003
    slippage: float = 0.0005
    stamp_tax: float = 0.0005
    ...

@dataclass(frozen=True)
class LiquidityAwareCosts(TradingCosts):    # 新增
    adv_panel: pd.DataFrame | None = None      # date × symbol 的 ADV
    impact_model: Literal["none", "sqrt", "almgren_chriss"] = "sqrt"
    participation_cap: float | None = None
```

`apply_costs` 增加一条分支：当传入 `LiquidityAwareCosts` 且带 ADV 面板时，按**逐股票的成交额占 ADV 比例**计算冲击成本，复用 `market_impact.py:66` 已实现的 Almgren-Chriss，而不是重写。

**成本分项拆解**（对齐尽调所需的口径）：输出从单一 `cost` 序列扩展为 `commission / stamp_tax / impact / slippage` 四项，因为 30 倍与 150 倍换手下的成本结构完全不同，合并成一个数就看不出问题所在。

**可交易掩码**：涨跌停与停牌的处理放在权重进入执行核心**之前**（RiskPipeline 环节），复用 `backtesting/execution.py` 已有的判定函数。执行核心保持纯粹。

---

## 6. 归因与诊断改造

### 6.1 多期归因链

现有 `attribution.py` 是单期。扩展为：

```
每日：超额收益 = Σ_style 暴露×因子收益 + Σ_industry 暴露×因子收益 + 特异收益 − 交易成本
多期：几何链接 + Carino 调整（保证各期贡献之和等于总超额）
```

**Pure Alpha 口径**（写进文档，避免各说各话）：
```
Pure Alpha = 特异收益累计 / 总超额累计
```
即扣除全部风格与行业暴露贡献后的残差部分。

### 6.2 持仓结构诊断

这是**差异化能力**（战略文档 §5：850 亿的衍复自己算不出 Pure Alpha）。输出一张表，覆盖九家尽调里被问到的每个数字：

| 诊断项 | 计算方式 | 谁在问 |
|---|---|---|
| 市值分层分布 | 按 mcap 分档 groupby 权重和 | 衍复（50/30/20 分布） |
| 成分内外分布 | 成分掩码 groupby | 明汯 90%、聚宽 60% |
| 宽基桶权重拟合度 | 各桶权重比例与基准的偏差标准差 | 衍复（0.2–0.3） |
| 行业分布与偏离 | IndustryProvider groupby | 全部九家 |
| 风格暴露时序 | `Bᵀa` 逐日 | 全部九家 |
| 有效持仓数 | 权重 > 1‰ 的股票数 | 明汯（300–400 中约 200 只） |
| 超额修复天数 | 超额净值创新高所需交易日 | 衍复、聚宽 |
| 超额月/周胜率 | 超额为正的期数占比 | 衍复（月 83–90%） |

前三项与最后两项当前系统**完全不产出**，而它们恰是行业实际在比的指标。

---

## 7. 测试策略

沿用仓库既有的四类测试，不发明新机制：

| 类型 | 内容 | 已有先例 |
|---|---|---|
| **契约测试** | `RiskModel` 三元组形状、`ConstraintSet` 字段合法性、`BuildResult` 结构 | `tests/contract/`、`core/contracts.py` |
| **架构测试** | 禁止 `backtesting/portfolio` import `ml`；禁止绕过 `execute_weights`；禁止 Provider 返回"最近可得值" | `tests/test_architecture.py` 20+ 条 |
| **数值测试** | 约束逐条验证（构造已知解）；因子结构展开与稠密写法在小规模上结果一致；风险模型偏误检验 | — |
| **回归测试** | Provider 接入后现有策略结果逐值不变 | `tests/regression/` |

**最关键的一条数值测试**：对同一问题，用 `quad_form(w, BΣfBᵀ+Δ)` 与因子结构展开分别求解（n 取 200 使稠密可行），验证两者权重差异在数值误差内。这是 §4.3 那个优化的正确性保证。

---

## 8. 分期与验收

| 阶段 | 内容 | 验收判据 |
|---|---|---|
| **P1** | Provider 四实现 + PIT 落库 | 任取历史日返回当日快照；现有策略结果逐值不变；边界日期抛异常 |
| **P2** | 风险模型三步 + Registry | 三元组喂进 `risk_decomp` 不报错；偏误检验标准化残差标准差 ≈ 1.0 |
| **P3** | ConstraintSet + PortfolioBuilder | 九家配置映射表中任取两条产品线可跑通；n=4000 收敛；约束逐条验证成立；因子结构展开与稠密解一致 |
| **P4** | 成本改造 + 可交易掩码 | 30 倍与 150 倍换手下成本四分项可复核；涨跌停日不可建仓的股票不计入收益 |
| **P5** | 归因链 + 结构诊断 | §6.2 八项诊断全部产出；Carino 调整后各期贡献之和等于总超额 |

**P1–P3 是不可分割的包**：三者缺一，产品线跑不通。

---

## 9. 待决策项

| # | 问题 | 建议 |
|---|---|---|
| 1 | cvxpy / osqp 转正式依赖？ | 转，并**废弃静默回退** |
| 2 | `ml/platform` 那份 QP 下沉后如何处置？ | ml 侧改为引用主链（`ml → backtesting` 方向合法），删除副本，避免两份漂移 |
| 3 | 风险模型放 `factors/` 还是 `evaluation/`？ | `factors/risk_model/`——Layer 1 计算层被 Layer 2 消费，符合 ADR-0003 |
| 4 | 是否新增 ADR？ | 建议新增《组合构建层归属与约束契约》：ConstraintSet 挂 StrategyMeta、优化器落 backtesting、产品线 = 注册项 |
| 5 | 因子缺失时 fail-fast 还是降级？ | 与仓库既有待决策项（见 `docs/plans/factor_missing_dependency_policy_20260818.md`）一并决策；本设计倾向 fail-fast |
