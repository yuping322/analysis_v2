# 商业多因子风险模型（Barra/Axioma/Northfield/PORT/券商自研）在本系统的现状与落地设计

> **状态**: 提议（未实施）| **类别**: 领域设计 | **更新**: 2026-08-20
> 触发问题："Axioma / Northfield / Bloomberg PORT / Wolfe / 券商自研这些模型，系统里实现了吗？"
> 一句话答案：**都没有实现**。系统里有的是"Barra 风格因子的自建暴露"和几块散落的风险模型零件，
> 没有"风险模型"这个一等对象（B / f / F / Δ 的统一生产 + 落盘 + 版本 + 校验）。
>
> **已定设计输入（2026-08-20 拍板）**：
> ① 行业分类固定**申万一级**（31 个行业），不做二级；
> ② **不做 Northfield 两步法、不做统计因子模型**，只做 Barra-like 一条主链；
> ③ 回溯区间**近 5 年**（约 1200 个交易日）；
> ④ 股票池**全部扫描**（现有 13 个池，分层跑，见 §10）。

---

## 0. 结论速览

| 商业模型 | 系统内是否实现 | 实际情况 |
|---|---|---|
| **Barra CNE5/CNE6** | ❌ 模型未实现，✅ **风格因子暴露已自建** | `factors/barra.py`（1701 行）实现了 11 个 CNE5/CNE6 口径的风格**因子值**：beta / momentum / residual_volatility / liquidity_barra / earnings_yield / book_to_price / size / non_linear_size / profitability / growth / leverage。但这只是暴露矩阵 **B** 的一部分，没有因子收益 **f**、因子协方差 **F**、特质风险 **Δ** 的正式生产链 |
| **Axioma** | ❌ 完全没有 | 无多版本模型（AXIOMA_4_FACTOR 之类）、无统计因子模型、无稳健回归、无 Axioma 式约束求解器 |
| **Northfield** | ❌ 完全没有 | 无两步截面回归、无"新股/短历史无需收益数据即可估计"的机制、无 11 基本面 + 55 行业的因子集 |
| **Bloomberg PORT** | ❌ 完全没有 | 无终端接入，也无对应因子集/约束体系 |
| **Wolfe Research** | ❌ 完全没有 | 卖方模型，无数据也无实现 |
| **券商自研（东方/国君/中信/衡泰等）** | ❌ 完全没有 | `factors/guosheng.py` 是"国盛研报因子"的复刻（单因子），不是券商风险模型；`factors/commercial/` 是商业**因子数据源的名称映射**，不是风险模型 |

即：**本系统目前有的是"因子库"，不是"风险模型"。** 差的不是几个因子，
而是把因子变成风险模型的那条工业化流水线。

---

## 1. 先说清楚：风险模型到底是用来做什么的

一句话：**风险模型不预测收益，它预测"结构"** —— 把 N 只股票的共同波动压缩成
K 个因子（K ≈ 40 ≪ N ≈ 5000），从而回答"这个组合的风险从哪来、有多大、怎么控"。

它的产物只有四样东西：

| 符号 | 名字 | 形状 | 含义 |
|---|---|---|---|
| **B** | 暴露矩阵 (exposure/loading) | 每日 N × K | 每只股票在每个因子上的敞口。size 暴露 +1.5 = 比全市场均值大 1.5 个标准差 |
| **f** | 因子收益 (factor return) | T × K | 每个因子每天"赚了多少"。由截面回归解出，**不是给定的** |
| **F** | 因子协方差 | 每日 K × K | 因子之间怎么一起动 |
| **Δ** | 特质风险 (specific risk) | 每日 N 对角 | 每只股票不能被因子解释的那部分波动 |

组合风险 = `√(w'BFB'w + w'Δw)`，前一项是"你赌的共同因子"，后一项是"你赌的个股"。

### 1.1 六个具体用途（以及本系统现在能不能做）

| # | 用途 | 具体问句 | 本系统现状 |
|---|---|---|---|
| 1 | **事前风险预测** | "我这 50 只股票，未来一年相对沪深300 的跟踪误差是多少？" | ❌ 做不了。`backtesting/metrics.py` 算的全是**事后**已实现波动，回答的是"过去发生了什么"，不是"接下来会怎样" |
| 2 | **组合优化的风险项** | 优化器里的 Σ 从哪来？ | ⚠️ 只有样本/Ledoit-Wolf 资产协方差（见 §1.2，这条是风险模型存在的**根本原因**） |
| 3 | **约束与中性化** | "我要行业中性 + beta 中性 + size 敞口不超过 ±0.1，只赌我的 alpha" | ❌ `OptimizationConstraints` 里只有权重/持仓数/行业/换手/目标波动，**没有因子暴露约束** |
| 4 | **归因** | "这个月赚的 8%，是我选股本事，还是踩中了小盘风格？" | ⚠️ `attribution.py::factor_attribution` 是组合收益对因子收益的**时序回归**，给不出"风格 3.1% / 行业 1.2% / 特质 3.7%"这种逐日截面拆解 |
| 5 | **Alpha 纯化（因子研究）** | "我这个新因子的 IC，是不是只是 size 的马甲？" | ⚠️ `evaluation/neutralization.py` 能中性化，但用的是自带的简版风格库，与 `barra.py` 口径**不一致** |
| 6 | **风控限额与压力测试** | "对 2015 股灾/2020 熔断情景，这个组合亏多少？" | ⚠️ `risk_stress_test.py` 有情景框架，但没有因子结构，只能整体冲击，说不出"是 value 敞口害的" |

### 1.2 为什么必须是"因子模型"，而不是直接算股票协方差

这是风险模型不可替代的技术理由，值得单独说：

- 全 A 约 **N = 5000** 只股票，样本协方差矩阵 Σ 有 `5000 × 5001 / 2 ≈ 1250 万` 个待估参数。
- 要让 Σ 满秩（可逆，优化器才能用），至少需要 **T > N**，即 5000 个交易日 ≈ **20 年**日频数据 ——
  而 20 年前的市场结构和今天没有可比性，估出来的也是垃圾。
- T < N 时 Σ **必然奇异**，MVO 会把权重全押在"看起来零风险"的虚假方向上（经典的
  error maximization：优化器专挑估计误差最大的地方下注）。
- 因子模型把参数量从 1250 万降到 `N×K + K×K/2 + N ≈ 5000×40 + 800 + 5000 ≈ 20 万`，
  **降了 60 倍**，且 K×K 的因子协方差用 2~3 年数据就能稳定估出来。

`backtesting/optimization.py::ledoit_wolf_shrinkage` 是这个问题的**缓解**手段（把 Σ 往
对角阵收缩，保证正定），但它只解决了"能不能求解"，没解决"风险从哪来"——收缩后的矩阵
没有经济含义，做不了 §1.1 里的第 3、4、6 项。

### 1.3 一句话对照

> **现在**：我能告诉你"这个策略过去 3 年年化 12%、最大回撤 18%"。
> **有了风险模型**：我还能告诉你"你现在这个持仓，未来一年预测跟踪误差 4.2%，其中
> size 敞口贡献 1.8%、电子行业贡献 1.1%、个股特质 3.5%；把 size 敞口压到 0 之后，
> 预测跟踪误差降到 3.1%，而预期 alpha 只损失 0.3%" —— 并且这个预测数字在 12 个月
> 滚动 bias 检验里站得住。

---

## 2. 现状盘点：已有的零件

盘点范围为 `analysis_v2/`（不含 `scripts/`、`research_old_backup/`）。

| 零件 | 位置 | 现状 | 与工业风险模型的差距 |
|---|---|---|---|
| 风格因子暴露 | `factors/barra.py` | 11 个 CNE5/CNE6 口径因子，含 `compute_batch` 向量化 | 缺描述子→风格因子的**合成层**（Barra 每个风格由若干 descriptor 加权合成）、缺市值加权标准化、缺去极值口径统一 |
| 行业暴露 | `factors/industry.py::IndustryDummyFactor` | 行业哑元因子已注册 | 没有被任何截面回归真正使用；无"行业收益市值加权零和"约束 |
| 因子协方差 | `factors/risk.py::get_factor_cov` | sample / Ledoit-Wolf shrinkage / EWMA 三种 | 缺 Newey-West 自相关调整、缺 vol 与 corr 分离半衰期、缺 **Eigenfactor risk adjustment**、缺 **Volatility Regime Adjustment** |
| 因子收益估计 | `factors/risk.py::compute_style_factor_returns_real` | 逐日截面回归（Fama-MacBeth 口径） | 问题较多：① 只用 4 个风格（`CNE6_STYLE_FACTORS = beta/momentum/volatility/liquidity`）；② `industry` 参数文档明写 "not used currently"，**没有行业哑元**；③ **等权 OLS**，非 √市值 加权 WLS；④ 无去极值、无稳健回归；⑤ 硬编码 `max_stocks = 100` 随机抽样；⑥ 逐日在 Python 循环里重算暴露（`_calculate_factor_exposures` 另起炉灶算 beta/momentum/volatility/liquidity，**与 `barra.py` 的口径不一致**）；⑦ 只吐因子收益，**不吐残差**，所以拿不到特质风险 |
| 因子风险分解 | `backtesting/risk_decomp.py::factor_risk_decomposition` | 已按 `w'BFB'w + w'Δw` 实现，接口正确 | B / F / Δ **要调用方自己准备**——而系统里没有任何地方能产出这三样东西的一致版本 |
| 组合优化 | `backtesting/optimization.py` | MVO / 风险平价 / Black-Litterman / 有效前沿；资产层 Ledoit-Wolf | 风险项是**资产协方差 Σ**，不是因子模型的 `BFB'+Δ`；`OptimizationConstraints` 只有权重/持仓数/行业/换手/目标波动，**没有因子暴露约束**（做不了 §1.1 第 3 项） |
| 归因 | `backtesting/attribution.py::factor_attribution` | 组合收益对因子收益的**时序 OLS** | 不是 Barra 式的**截面归因**（按持仓暴露 × 当期因子收益逐日拆解），没有特质收益项、没有多期累计口径 |
| 中性化 | `evaluation/neutralization.py` | 中性化管道 + 简版 `StyleFactorLibrary` | 与 `barra.py` 又是**第三套**风格因子口径 |
| 商业数据对照 | `factors/commercial/factor_mapping.py` | 商业源因子名 ↔ 本系统因子名的映射表 | 是**因子数据源**对齐，不是风险模型对齐 |

**同一件事三套口径**（`barra.py` / `risk.py::_calculate_*` / `neutralization.py::StyleFactorLibrary`）
是这次要一并收敛的核心问题。

---

## 3. 差距分析：工业模型标配里我们缺什么

按"一个能用的风险模型"的最小完备清单：

1. **模型定义（spec）作为一等对象** — 因子清单、行业标准、加权方案、估计参数、版本号。目前完全没有。
2. **截面回归的工业细节** — √流通市值 加权 WLS、行业哑元 + 行业收益零和约束、去极值（MAD 3σ）、市值加权均值 0 / 等权标准差 1 的标准化、非线性市值对 size 正交、共线性诊断、稳健回归（Huber）。目前一样都没有。
3. **协方差调整链** — Newey-West → EWMA（vol/corr 分离半衰期）→ Eigenfactor adjustment → Volatility Regime Adjustment。目前只有裸 EWMA/shrinkage。
4. **特质风险模型** — 残差 EWMA + NW + 贝叶斯收缩 + 结构化模型（用暴露预测缺失股票的特质波动）。目前**完全没有**（连残差都没落盘）。
5. **新股 / 短历史处理** — Northfield 的核心卖点（两步法）。目前没有 →
   本设计**不做两步法**，改由结构化特质风险模型兜底（见 §6 末尾）。
6. **统计因子 / 混合模型** — Axioma 的统计因子模型（PCA/APT 型）。`factors/risk.py::eigenvalue_decomposition` 只是个孤立工具，没接进模型 →
   本设计**不做**（2026-08-20 决策）；该函数仍会被 eigenfactor adjustment 复用。
7. **多时域模型** — short-horizon / medium-horizon 两套参数。没有（本期也不做，`CovSpec` 的半衰期可配，需要时加 spec 变体即可）。
8. **模型质量校验** — bias statistics、Q-statistic、因子收益 t 值显著率、截面 R²、预测跟踪误差 vs 实际跟踪误差。没有。
9. **优化器接入** — 因子暴露上下限约束、因子风险预算、跟踪误差约束。没有。

---

## 4. 目标与非目标

**目标**
- 把"风险模型"变成系统里可构建、可落盘、可版本化、可对比的一等对象。
- 用**同一套引擎 + 不同 spec + 不同股票池**复刻 Barra-like 公开方法论的若干变体
  （CNE5-like / CNE6-like / 券商 10 风格 like / CAPM 基线），并支持
  **spec × universe 二维横向对比** —— 这正是 "multi-factor model comparison" 的落点。
- 收敛三套风格因子口径为一套。
- **最大化复用**：新代码只写"现在真的没有"的那部分（见 §8，净新增算法 ≈ 500 行）。

**非目标（明确不做）**
- ❌ 不复刻任何厂商的**专有细节**（未公开的描述子权重、专有协方差参数），只实现公开文献口径，并在 spec 里注明"like"。
- ❌ **不做 Northfield 两步法、不做 Axioma 式统计因子模型**（2026-08-20 决策）。引擎里不留
  `estimator` 分支——真需要时再作为新 spec 类型加入，而不是现在留一个空壳抽象。
- ❌ **不做申万二级行业**。31 个一级行业在近 5 年 × 各池上都能保证每行业有足够样本；
  二级（134 个）在 HS300 这类窄池上会大量出现单股行业，回归不稳。
- ❌ 不承诺接入需要 license 的商业模型数据（Barra/Axioma/PORT 数据源）；若用户后续有数据，走**适配器**读入，不改引擎。
- ❌ 不引入 qsearch 耦合（ADR-0006），对外只经 `api/` 门面。
- ❌ 不在 `ml/` 里重造执行核心（ADR-0005）。

---

## 5. 架构落位

### 5.1 新包 `analysis_v2/risk_model/`（Layer 1，与 `factors` 平级偏上）

依赖方向：`risk_model → factors / indicators / data / core / schemas`；
被 `backtesting`（组合优化、风险分解、归因）、`evaluation`、`cli_commands` 消费。

`tach.toml` 新增：

```toml
# Layer 1: 计算层
[[modules]]
path = "analysis_v2.risk_model"
depends_on = [
    {path = "analysis_v2.core"}, {path = "analysis_v2.data"},
    {path = "analysis_v2.factors"}, {path = "analysis_v2.indicators"},
    {path = "analysis_v2.schemas"},
]
```

并在 `analysis_v2.backtesting.depends_on` 里加入 `analysis_v2.risk_model`。

> **为什么不塞进 `factors/` 或 `backtesting/`**：塞进 `factors/` 会让"算一个因子值"和
> "估一整套模型"混住（`risk.py` 今天已经是这个下场：1527 行里前 850 行是模型零件、
> 后 680 行是 12 个 Sharpe/Variance/Skew/Kurt 因子类）；塞进 `backtesting/` 则违反
> "回测层不产生数据资产"的既有习惯，且 `evaluation`/`ml` 也要用。

### 5.2 目录结构

```
analysis_v2/risk_model/
├── __init__.py          # 对外只暴露 build_risk_model / load_risk_model / RiskModel
├── spec.py              # RiskModelSpec（dataclass，可 YAML 序列化）+ 内置 spec 注册表
├── protocol.py          # RiskModel 协议 + RiskModelArtifacts 数据类
├── exposures.py         # B：读因子缓存 → 去极值/标准化/正交 → 风格合成 → 行业哑元
├── regression.py        # 逐日截面 WLS（约束求解）→ 因子收益 f + 残差 u + 截面 R²/t
├── factor_cov.py        # F：NW → EWMA → eigen adjustment → vol regime adjustment
├── specific_risk.py     # Δ：残差 EWMA + NW + 贝叶斯收缩 + 结构化填补（含新股）
├── store.py             # 落盘/读取/版本 manifest（薄壳，包在 factor_batch/store 之上）
├── validate.py          # bias stat / Q-stat / R² / t 显著率
└── compare.py           # spec × universe 横向对比报告
```

### 5.3 核心契约

```python
# protocol.py
@dataclass(frozen=True)
class RiskModelArtifacts:
    model_id: str                      # e.g. "barra_like_cne6@ZZ800"
    spec_id: str                       # "barra_like_cne6"
    universe: str                      # "ZZ800"（STOCK_POOL_CONFIG 的键）
    dates: pd.DatetimeIndex
    exposures: pd.DataFrame            # MultiIndex(date, symbol) × factor  -> B
    factor_returns: pd.DataFrame       # date × factor                     -> f
    factor_cov: dict[pd.Timestamp, pd.DataFrame]   # 每日 factor × factor  -> F
    specific_risk: pd.DataFrame        # date × symbol                     -> sqrt(diag Δ)
    diagnostics: pd.DataFrame          # date × {r2, n_stocks, cond_number, ...}
    spec_hash: str

class RiskModel(Protocol):
    def exposures(self, date) -> pd.DataFrame: ...
    def factor_cov(self, date) -> pd.DataFrame: ...
    def specific_risk(self, date) -> pd.Series: ...
    def factor_returns(self, start=None, end=None) -> pd.DataFrame: ...
```

`backtesting/risk_decomp.py::factor_risk_decomposition` 的签名**已经**吃
`(weights, factor_loadings, factor_cov, specific_risk)`，所以接线是零改动的：
`RiskModel` 的三个方法正好喂进去。

### 5.4 spec 驱动 —— 各家模型只是不同的 spec

**关键设计：spec 与 universe 解耦。** spec 描述"模型长什么样"，universe 是 build 时参数，
因为同一套方法论要在多个池子上跑（用户明确要求"池子都比比看看"）。
`model_id = f"{spec_id}@{universe}"`。

```python
@dataclass(frozen=True)
class RiskModelSpec:
    spec_id: str
    style_factors: list[StyleFactorSpec]   # 每个风格 = 若干 descriptor + 权重
    industry_scheme: str | None            # 固定 "sw_l1"（申万一级 31 行业）；None = 无行业因子
    include_country: bool                  # 国家因子（Barra 有，早期 CAPM-like 无）
    weighting: Literal["sqrt_mcap", "equal", "mcap"]
    winsorize: Literal["mad3", "quantile", "none"]
    standardize: Literal["mcap_weighted", "equal"]
    regression: Literal["wls", "huber"]
    constraints: list[str]                 # ["industry_sum_zero"]
    cov: CovSpec                           # NW lags / halflife / eigen / VRA 开关
    specific: SpecificSpec                 # halflife / bayes shrink / structural fill
    # 注意：没有 universe 字段（见上），也没有 estimator 字段——
    # 只有一步法截面回归这一条路径，不留空壳分支
```

内置 spec（全部标"-like"，只用公开方法论）：

| spec_id | 对应 | 关键设定 |
|---|---|---|
| `barra_like_cne5` | Barra CNE5 | 10 风格 + 申万一级行业 + 国家因子，√市值 WLS，行业零和约束 |
| `barra_like_cne6` | Barra CNE6 | 在 CNE5 上加 profitability / growth / leverage / 长短期反转拆分（**主模型**） |
| `broker_like_10` | 券商自研 | 10 风格、无国家因子 —— 用来验证"拟合度接近 CNE5"这一说法 |
| `capm_like` | 基线 | 只有 beta + 国家，作为对比下界 |

共 **4 个 spec**（Northfield-like 与 statistical_pca 按 2026-08-20 决策不做）。

---

## 6. 估计流程（一次 build 的六步）

**默认区间：近 5 年**（滚动 `end_date - 5y`，约 1200 个交易日）。因子暴露的原料因子本身
需要更长的回看窗口（Barra momentum 用 504 日、beta 用 252 日），这部分由 `FactorCache`
读历史面板解决，不额外拉长回归区间。

```
1. 取 universe + 停牌/ST/新股过滤 + 当日流通市值 w_i = sqrt(circ_mv_i)
        → verify: 覆盖率 ≥ 95%，无未来数据（PIT 校验复用 evaluation/statistics/audit）
2. 暴露矩阵 B_t
     从 FactorCache 读已算好的 barra 因子面板（§8，不重算）
     → 去极值(MAD3) → 市值加权均值0/等权标准差1 → 风格合成 → 非线性市值对 size 正交
     → 拼接行业哑元 + 国家因子列
        → verify: 各列 |mean_mcap_weighted| < 1e-8，条件数 < 阈值
3. 逐日截面回归  r_t = B_t f_t + u_t，WLS 权重 sqrt(mcap)，
   约束 Σ_industry (mcap_share × f_industry) = 0
        → verify: 截面 R² 中位数落在 0.15~0.45；因子收益 |t|>2 占比记录
4. 因子协方差 F_t：Newey-West(lag=2) → EWMA(vol h=90 / corr h=480)
   → Eigenfactor adjustment（模拟法求偏误系数）→ Volatility Regime Adjustment
        → verify: F_t 正定；bias stat ∈ [0.9, 1.1]
5. 特质风险 Δ_t：残差 EWMA(h=90) + NW → 贝叶斯收缩（按市值分组）
   → 结构化模型填补（用 B 回归 ln σ_u 预测缺失/新股）
        → verify: 覆盖率 100%（含新股），bias stat ∈ [0.9, 1.1]
6. 落盘 + manifest（spec_hash / universe / 数据快照日期 / 代码 commit）
        → verify: 重跑同 spec 同池同区间，产物 hash 一致
```

**新股怎么办**（原本 Northfield 两步法要解决的问题）：本设计不做两步法，改由第 5 步的
**结构化特质风险模型**兜底 —— 对历史不足 60 日的股票，用 `ln σ_u ~ B` 的截面回归系数
（由有充足历史的股票估出）× 该新股的暴露，直接预测其特质波动。因子部分的风险
（`w'BFB'w`）本来就只需要暴露不需要个股历史收益，所以新股天然覆盖。
效果不如 Northfield 的正式两步法，但省掉一整个 `estimator` 分支，且覆盖率同样是 100%。

**近 5 年区间的两个代价**（必须知情）：
- **VRA（波动率制度调整）** 依赖足够长的历史来估计制度切换幅度，5 年（含 2022 熊市、
  2024 波动）勉强够用，但参数会比 10 年区间更敏感；
- **12 个月滚动 bias 检验**在 5 年里只有约 4 组不重叠样本，统计力有限。验收时
  bias stat 的判定按"月度滚动窗口全序列"看分布，而不是只看 4 个点。

---

## 7. 落盘契约

`core/config.py` 新增（遵守"禁止硬编码路径"）：

```python
RISK_MODEL_DIR = CACHE_DIR / "risk_models"          # 稳定数据层，长期保留
TEMP_RISK_MODEL_DIR = TEMP_DIR / "risk_model"       # 实验性 spec / 扫描输出
```

```
data_cache/risk_models/<spec_id>/<universe>/<build_date>/
├── manifest.json          # spec 全文 + spec_hash + universe + 数据快照 + commit + 耗时
├── exposures.parquet      # date, symbol, <factor...>   （分区: date 年月）
├── factor_returns.parquet # date, <factor...>
├── factor_cov.parquet     # date, factor_i, factor_j, value（长表，避免每日一文件）
├── specific_risk.parquet  # date, symbol, sigma_u
└── diagnostics.parquet    # date, r2, n_stocks, cond_number, bias_stat
```

表结构同时登记到 `analysis_v2/schemas/contracts/`（Layer -1 契约层，新增 `risk_model.py`），
与既有表一视同仁。

> 多池扫描会让目录数量 = spec 数 × 池数。正式模型进 `RISK_MODEL_DIR`，
> **扫描性质的实验产物一律进 `TEMP_RISK_MODEL_DIR`**（CLAUDE.md 的稳定/临时分类原则）。

---

## 8. 怎么复用现有基础设施（本设计的成本控制核心）

结论先行：**这套东西约 80% 是拼装现有零件，真正要新写的算法只有 4 个，合计约 510 行。**

### 8.1 直接复用（零改动，import 即用）

| 需求 | 复用什么 | 怎么用 |
|---|---|---|
| **股票池** | `core/symbols.py::STOCK_POOL_CONFIG`（13 个池）+ `data/stock_pools.py::get_stock_pool(pool, date)` | universe 参数直接吃池名（`HS300`/`ZZ500`/`ZZ800`/`SZ50`/`ZZ1000`/`KC50`/`CYBZ`/`CYBZ_ALL`/`ZXBZ`/`A`/`AA`/`SMALL`/`GZ2000`），"都比比看看"零成本 |
| **暴露 B 的原料** ⭐ | `factors/barra.py` 的 11 个因子都实现了 `compute_batch`，且 `barra` 类别不在 `factor_batch/config.py::DEFAULT_EXCLUDE_CATEGORIES` 里 —— 批量跑完会落到 `data_cache/factors/` 的 `financial` 文件组（`_LEGACY_MAP: "barra" → "financial"`）；再用 `core/factor_cache.py::FactorCache.get(name, start, end)` 读出 **date × symbol 宽面板** | **不重算任何因子**。这是最大的一块复用，也是不能重蹈 `risk.py` 覆辙（逐日拉数 + `max_stocks=100`）的原因 |
| **去极值** | `core/preprocess.py::winsorize_panel(panel, factor_cols, n=3.0)` | 已是 MAD×1.4826 口径、已按 date 分组、已吃 MultiIndex(date,symbol) 长表 —— 正好是第 2 步要的 |
| **标准化（等权）** | `core/preprocess.py::standardize_panel` | 等权 z-score 直接用；市值加权版见 §8.2 |
| **面板构建/对齐** | `core/panel.py::build_factor_panel / build_returns_panel / align_panels / panel_to_multiindex / multiindex_to_panel` | 宽表 ↔ 长表转换、日期对齐全部现成 |
| **收益面板** | `core/panel.py::build_returns_panel` + `backtesting/data_prep.py::prepare_close` | 截面回归的因变量 r_t |
| **行业分类** | `data/domains/index_industry.py::get_industry_classification` + `factors/industry.py::IndustryDummyFactor` | 行业哑元列 |
| **市值/流通市值** | tushare valuation 域已有 `total_mv → market_cap`、`circ_mv → circulating_market_cap`、`float_share → circulating_shares`（`data/sources/_tushare_valuation.py`） | WLS 权重 √circ_mv 与市值加权标准化的原料 |
| **协方差第一层** | `factors/risk.py::get_factor_cov(method="ewma"/"shrinkage")` + `_ewma_cov` / `_ledoit_wolf_shrinkage` | 作为 F 的基础估计，NW/eigen/VRA 包在它外面 |
| **特征值分解** | `factors/risk.py::eigenvalue_decomposition` | eigenfactor adjustment 的第一步现成 |
| **落盘/读取** | `factor_batch/store.py::get_factor_store` + `factor_batch/duckdb_parquet.py::get_shared_connection` | Parquet 写入 + DuckDB 共享连接，不要另起一套 IO |
| **表契约** | `schemas/base.py::TableDef / TABLES` 注册表 | 新增 `schemas/contracts/risk_model.py` 走同一套注册 |
| **并行** | `core/parallel.py::get_thread_pool / get_process_pool` | spec × universe 扫描的并行执行 |
| **PIT / 前视校验** | `evaluation/statistics/audit/pit_audit.py`、`lookahead_audit.py` | 直接跑在暴露面板上，不用新写审计 |
| **风险分解** | `backtesting/risk_decomp.py::factor_risk_decomposition` | 签名已是 `(weights, B, F, Δ)`，**零改动接入** |
| **组合层验证** | `backtesting/strategy_runner.py::execute_weights(weights, returns, costs, execution_lag)` | ADR-0005 强制：对比用的最小方差/随机组合回测必须走它，`risk_model` 自己不算收益/成本 |
| **CLI 接线** | `cli_commands/__init__.py::_DOMAIN_SPECS` + `_LazyDomain` 懒加载约定 | 加一行 `("risk", f"{_PACKAGE}.risk")`，模块内实现 `register(subparsers)` 即可 |
| **路径常量** | `core/config.py` 现有 `CACHE_DIR` / `TEMP_DIR` 体系 | 加两个常量，不硬编码路径 |
| **测试数据** | `data/mock_adapter.py::MockDataSource` + `DataSourceContext` | 单测无需真实数据源，与 `tests/test_equivalence_barra_events.py` 同套路 |

### 8.2 小幅扩展现有函数（向后兼容，不破坏调用方）

| 函数 | 扩展 | 改动量 |
|---|---|---|
| `core/preprocess.py::standardize_panel` | 加可选 `weights: pd.Series \| None = None` 参数，实现**市值加权均值 / 等权标准差**（Barra 标准口径）。不传 weights 时行为完全不变 | ~15 行 |
| `backtesting/optimization.py::OptimizationConstraints` | 加 `factor_exposure_bounds: dict[str, tuple[float,float]] \| None = None` | ~5 行 |
| `backtesting/optimization.py::_mvo_solve` | 支持传 `(B, F, Δ)` 代替 Σ 构造风险项 + 暴露约束 | ~40 行 |
| `factors/barra.py` | 不改算法，只在模块里补一张 descriptor→风格 的合成权重表（供 spec 引用） | ~30 行（数据） |

### 8.3 必须新写的（没有可复用的东西）

| 模块 | 内容 | 估计行数 |
|---|---|---|
| `regression.py` | 带线性约束的加权最小二乘（行业收益零和），numpy 解正规方程 + 拉格朗日项 | ~80 |
| `factor_cov.py` | Newey-West 调整 + Eigenfactor risk adjustment（蒙特卡洛模拟求偏误系数）+ Volatility Regime Adjustment | ~200 |
| `specific_risk.py` | 残差 EWMA + 贝叶斯收缩 + 结构化模型填补 | ~150 |
| `validate.py` | bias statistic / Q-statistic / 跟踪误差比 | ~80 |
| `spec.py` / `protocol.py` / `store.py` / `exposures.py` / `compare.py` | 拼装 + 序列化 + 报告 | ~380 |

**合计新增约 900 行，其中真正的新算法约 510 行**，其余是拼装和 IO。
（砍掉 Northfield 两步法与统计因子后，比初版少约 200 行，也少一个 `estimator` 抽象。）
对照 `factors/risk.py` 现在那 850 行"半成品模型零件"，净复杂度是下降的。

### 8.4 反面清单：**不要**复用什么

| 不要用 | 原因 |
|---|---|
| `factors/risk.py::_calculate_factor_exposures` 及其 `_calculate_beta/_calculate_momentum/...` | 与 `barra.py` 口径不一致的第二套实现，且逐日拉数据；应随 `compute_style_factor_returns_real` 一起 deprecate |
| `evaluation/neutralization.py::StyleFactorLibrary` | 第三套风格口径 |
| `compute_style_factor_returns_real` 的逐日 Python 循环结构 | 它是 `max_stocks=100` 抽样的根因；新实现必须一次性把整段 B 面板读进内存再向量化回归 |
| `cross_section_ops.ind_neutralize` | 它对**因子排名**做行业中性（研究用途），不是风险模型的截面回归；口径不同，别混用 |

---

## 9. 与现有代码的接线（改动清单）

| 位置 | 改动 | 性质 |
|---|---|---|
| `backtesting/risk_decomp.py` | 不改函数体；新增 `decompose_with_model(weights, model, date)` 薄壳 | 加法 |
| `backtesting/optimization.py` | 见 §8.2（默认行为不变） | 扩展 |
| `backtesting/attribution.py` | 新增 `cross_sectional_attribution(holdings, model)`，产出 风格/行业/特质 三段拆解 | 加法 |
| `core/preprocess.py` | `standardize_panel` 加 `weights` 参数 | 扩展 |
| `factors/risk.py` | `compute_style_factor_returns_real` 标 deprecated，内部转调 `risk_model`；12 个 Sharpe/Variance/Skew/Kurt 因子类不动 | 收敛 |
| `evaluation/neutralization.py` | `StyleFactorLibrary` 标 deprecated，中性化改用 `risk_model` 的 B | 收敛 |
| `cli_commands/` | 新增 `analysis-v2 risk build / list / validate / compare / sweep` | 加法 |
| `api/__init__.py` | 导出 `build_risk_model` / `load_risk_model`（对外门面，ADR-0006） | 加法 |
| `schemas/contracts/risk_model.py` | 4 张表的 TableDef | 加法 |
| `core/config.py` / `tach.toml` | 路径常量 + 模块注册 | 配置 |

---

## 10. 对比方法：spec × universe 二维

用户要求"池子都比比看看"，所以对比是**二维网格**，`compare.py` 输出的是矩阵而非列表。

### 10.1 分层扫描（不要一上来跑满 78 格）

4 个 spec × 13 个池 = 52 次 build。回归区间已收到近 5 年（约 1200 个截面），
单次 build 的算力可控，但仍建议三层递进，避免 P1 阶段就被扫描淹没：

| 层 | 网格 | 目的 |
|---|---|---|
| **L1 核心网格**（P1 就跑） | 3 spec (`barra_like_cne6` / `broker_like_10` / `capm_like`) × 3 池 (`HS300` / `ZZ800` / `A`) = 9 | 先确认大盘/中盘/全A 三档上模型是否成立 |
| **L2 全池扫描**（P2） | `barra_like_cne6` × 全部 13 池 | 回答"哪个池子上这套模型最稳"、"小盘池是不是需要不同的半衰期" |
| **L3 全网格**（P3） | 4 spec × 13 池 = 52 | 完整矩阵，后台跑，产物进 `TEMP_RISK_MODEL_DIR` |

### 10.2 估计域 vs 评估域要分开

工业做法：**用宽池估因子收益，用窄池做评估**。原因是窄池（如 SZ50，50 只股票）
做截面回归时 N 太小，40 个因子会直接过拟合甚至不可解。所以 build 接口是两个参数：

```python
build_risk_model(spec, estimation_universe="A", coverage_universe="HS300", ...)
```

`coverage_universe ⊆ estimation_universe` 时才有意义；`SZ50` / `KC50` / `CYBZ` 这类
小池**只能做 coverage，不能做 estimation**（`spec.py` 里硬性校验：
estimation universe 的日均股票数 < 10 × 因子数 时直接报错，不允许静默跑出垃圾）。

### 10.3 对比指标

| 维度 | 指标 | 判定 | 跨池可比？ |
|---|---|---|---|
| 解释力 | 截面 R² 中位数、调整 R² | 越高越好 | ❌ **不可比**（池子股票数不同，R² 天然不同；只能同池比 spec） |
| 显著性 | 因子收益 \|t\|>2 占比 | 越高越好 | ⚠️ 弱可比 |
| 风险预测准确性 | **Bias statistic**（分组组合，12 个月滚动）、Q-statistic | ∈ [0.9, 1.1] 合格 | ✅ **可比**（无量纲） |
| 组合层面 | 预测跟踪误差 / 实际跟踪误差（最小方差组合 + 100 个随机组合） | 比值 ∈ [0.85, 1.15] | ✅ **可比** |
| 稳健性 | 因子收益自相关、暴露换手率、协方差条件数 | 越低越稳 | ✅ 可比 |
| 新股覆盖 | 上市 < 60 日股票的特质风险覆盖率与 bias（走 §6 的结构化填补） | 覆盖率 100%；bias 允许比全样本宽（[0.8, 1.25]） | ✅ 可比 |
| 商业口径一致性 | 若有商业因子数据（`data_cache/ml_data/factors/`，见 `factors/commercial/factor_mapping.py`），做暴露的截面相关性 | 风格相关性 > 0.8 视为对齐 | ✅ 可比 |

**跨池对比只看后五行**（无量纲指标）；R² 只在同池内比 spec。这一条会写进 `compare.py`
的报告注释里，避免读表的人误比。

组合层面的回测**必须**委托 `backtesting/strategy_runner.py::execute_weights`（ADR-0005）。

---

## 11. 分期实施

| 阶段 | 内容 | 验收 |
|---|---|---|
| **P0** 骨架 | `spec.py` / `protocol.py` / `store.py` / tach + config 常量 + schemas 契约；`barra_like_cne6` spec 定义 | `pytest tests/risk_model/test_spec.py` 通过；`tach check` 绿 |
| **P1** 主链 | `exposures.py`（走 FactorCache）+ `regression.py` + `factor_cov.py`（NW+EWMA）+ `specific_risk.py`（EWMA+收缩）；**L1 核心网格 3×3**，近 5 年 | 9 格全部跑通；截面 R² 中位数 > 0.15；产物可重现（hash 一致） |
| **P2** 工业调整 | eigen adjustment、VRA、结构化特质风险（含新股填补）、`validate.py`；**L2 全池扫描** | bias stat ∈ [0.9, 1.1]；预测/实际跟踪误差比 ∈ [0.85, 1.15]；13 池对比表出炉 |
| **P3** 对比 | `compare.py` + CLI `sweep`；**L3 全网格 4×13** | 52 格矩阵出炉；新股特质风险覆盖率 100% |
| **P4** 接线 | 优化器因子约束、截面归因、中性化收敛、api 导出 | 现有回测/评估测试全绿；三套风格口径收敛为一套 |

P0+P1 是最小可用（能替代今天 `compute_style_factor_returns_real` 的一切用途且更正确）；
P2 之后才敢用于实盘风控口径。

---

## 12. 风险与待决策

**风险**
1. **数据质量**：申万行业历史成分（PIT）、自由流通市值、退市股回填 —— 缺一个，模型就有幸存者偏差。落地前需先跑一遍 `analysis-v2 data doctor` 口径体检。
2. **算力**：多池扫描是乘法放大（52 格）。缓解手段：① 暴露矩阵按 estimation universe 算一次，多个 coverage universe 复用；② `core/parallel.py` 并行；③ L3 全网格只在后台跑；④ 区间已收到近 5 年。
3. **口径收敛的回归风险**：`neutralization.py` 的旧风格口径被现存评估结果依赖，切换会让历史 IC 数字变化，需要保留旧口径一个版本周期并标注。
4. **窄池误用**：SZ50/KC50 这类池做 estimation 会静默产出垃圾 —— 已用 §10.2 的硬校验挡掉。

5. **5 年区间的统计力**：见 §6 末尾两条（VRA 参数敏感、bias 检验不重叠样本少）。若 P2 验收时 bias stat 反复不达标，第一优先排查的不是算法而是区间——届时把 `barra_like_cne6@A` 单格拉长到 10 年做对照，确认是区间问题还是实现问题。

**已定（2026-08-20）**

| 决策项 | 结论 |
|---|---|
| 行业分类 | **申万一级（31）**，不做二级 |
| Northfield 两步法 / 统计因子模型 | **不做**，引擎不留 `estimator` 分支；新股由结构化特质风险兜底 |
| 回溯区间 | **近 5 年**（滚动，约 1200 个截面） |
| 股票池 | **全部 13 个池扫描**，分 L1/L2/L3 三层推进 |

**仍待决策（1 项）**
1. **是否有商业风险模型数据可用于校验**（§10.3 最后一行）。没有的话，"与 Barra 拟合度"只能靠自证（bias stat + 跟踪误差比），这不影响开工，P2 验收前给答案即可。

---

## 附：为什么不是"加几个因子就行"

`factors/barra.py` 已经把 CNE6 的 11 个风格因子算出来了 —— 但它给的是 **B 的一列列数字**。
风险模型真正卖的是 **F 和 Δ**：给定任意组合，能说出"你未来一年的跟踪误差是 4.2%，其中
风格贡献 1.8%、行业 1.1%、特质 3.5%"，并且这个数字在 12 个月滚动 bias 检验里站得住。
本设计的 P2 才是这句话的兑现点，P0/P1 只是把地基铺平。
