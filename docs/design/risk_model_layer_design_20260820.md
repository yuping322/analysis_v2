# 商业多因子风险模型（Barra/Axioma/Northfield/PORT/券商自研）在本系统的现状与落地设计

> **状态**: 提议（未实施）| **类别**: 领域设计 | **更新**: 2026-08-20
> 触发问题："Axioma / Northfield / Bloomberg PORT / Wolfe / 券商自研这些模型，系统里实现了吗？"
> 一句话答案：**都没有实现**。系统里有的是"Barra 风格因子的自建暴露"和几块散落的风险模型零件，
> 没有"风险模型"这个一等对象（B / f / F / Δ 的统一生产 + 落盘 + 版本 + 校验）。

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

## 1. 现状盘点：已有的零件

盘点范围为 `analysis_v2/`（不含 `scripts/`、`research_old_backup/`）。

| 零件 | 位置 | 现状 | 与工业风险模型的差距 |
|---|---|---|---|
| 风格因子暴露 | `factors/barra.py` | 11 个 CNE5/CNE6 口径因子，含 `compute_batch` 向量化 | 缺描述子→风格因子的**合成层**（Barra 每个风格由若干 descriptor 加权合成）、缺市值加权标准化、缺去极值口径统一 |
| 行业暴露 | `factors/industry.py::IndustryDummyFactor` | 行业哑元因子已注册 | 没有被任何截面回归真正使用；无"行业收益市值加权零和"约束 |
| 因子协方差 | `factors/risk.py::get_factor_cov` | sample / Ledoit-Wolf shrinkage / EWMA 三种 | 缺 Newey-West 自相关调整、缺 vol 与 corr 分离半衰期、缺 **Eigenfactor risk adjustment**、缺 **Volatility Regime Adjustment** |
| 因子收益估计 | `factors/risk.py::compute_style_factor_returns_real` | 逐日截面回归（Fama-MacBeth 口径） | 问题较多：① 只用 4 个风格（`CNE6_STYLE_FACTORS = beta/momentum/volatility/liquidity`）；② `industry` 参数文档明写 "not used currently"，**没有行业哑元**；③ **等权 OLS**，非 √市值 加权 WLS；④ 无去极值、无稳健回归；⑤ 硬编码 `max_stocks = 100` 随机抽样；⑥ 逐日在 Python 循环里重算暴露（`_calculate_factor_exposures` 另起炉灶算 beta/momentum/volatility/liquidity，**与 `barra.py` 的口径不一致**）；⑦ 只吐因子收益，**不吐残差**，所以拿不到特质风险 |
| 因子风险分解 | `backtesting/risk_decomp.py::factor_risk_decomposition` | 已按 `w'BFB'w + w'Δw` 实现，接口正确 | B / F / Δ **要调用方自己准备**——而系统里没有任何地方能产出这三样东西的一致版本 |
| 组合优化 | `backtesting/optimization.py` | MVO / 风险平价 / Black-Litterman / 有效前沿；资产层 Ledoit-Wolf | 风险项是**资产协方差 Σ**，不是因子模型的 `BFB'+Δ`；`OptimizationConstraints` 只有权重/持仓数/行业/换手/目标波动，**没有因子暴露约束**（做不了"风格中性/beta 中性/size 敞口 ±0.1"这类商业模型的核心用法） |
| 归因 | `backtesting/attribution.py::factor_attribution` | 组合收益对因子收益的**时序 OLS** | 不是 Barra 式的**截面归因**（按持仓暴露 × 当期因子收益逐日拆解），没有特质收益项、没有多期累计口径 |
| 中性化 | `evaluation/neutralization.py` | 中性化管道 + 简版 `StyleFactorLibrary` | 与 `barra.py` 又是**第三套**风格因子口径 |
| 商业数据对照 | `factors/commercial/factor_mapping.py` | 商业源因子名 ↔ 本系统因子名的映射表 | 是**因子数据源**对齐，不是风险模型对齐 |

**同一件事三套口径**（`barra.py` / `risk.py::_calculate_*` / `neutralization.py::StyleFactorLibrary`）
是这次要一并收敛的核心问题。

---

## 2. 差距分析：工业模型标配里我们缺什么

按"一个能用的风险模型"的最小完备清单：

1. **模型定义（spec）作为一等对象** — 因子清单、行业标准、universe、加权方案、估计参数、版本号。目前完全没有。
2. **截面回归的工业细节** — √流通市值 加权 WLS、行业哑元 + 行业收益零和约束、去极值（MAD 3σ）、市值加权均值 0 / 等权标准差 1 的标准化、非线性市值对 size 正交、共线性诊断、稳健回归（Huber）。目前一样都没有。
3. **协方差调整链** — Newey-West → EWMA（vol/corr 分离半衰期）→ Eigenfactor adjustment → Volatility Regime Adjustment。目前只有裸 EWMA/shrinkage。
4. **特质风险模型** — 残差 EWMA + NW + 贝叶斯收缩 + 结构化模型（用暴露预测缺失股票的特质波动）。目前**完全没有**（连残差都没落盘）。
5. **新股 / 短历史处理** — Northfield 的核心卖点（两步法：不依赖个股历史收益也能给出风险预测）。目前没有。
6. **统计因子 / 混合模型** — Axioma 的统计因子模型（PCA/APT 型）。`factors/risk.py::eigenvalue_decomposition` 只是个孤立工具，没接进模型。
7. **多时域模型** — short-horizon / medium-horizon 两套参数。没有。
8. **模型质量校验** — bias statistics、Q-statistic、因子收益 t 值显著率、截面 R²、预测跟踪误差 vs 实际跟踪误差。没有。
9. **优化器接入** — 因子暴露上下限约束、因子风险预算、跟踪误差约束。没有。

---

## 3. 目标与非目标

**目标**
- 把"风险模型"变成系统里可构建、可落盘、可版本化、可对比的一等对象。
- 用**同一套引擎 + 不同 spec** 复刻各家模型的**公开方法论**：Barra-like、Northfield-like（两步 + 新股）、
  券商 10 风格 like、统计因子（Axioma 风格的 statistical model），并支持横向对比 —— 这正是
  "multi-factor model comparison" 的落点。
- 收敛三套风格因子口径为一套。

**非目标（明确不做）**
- ❌ 不复刻任何厂商的**专有细节**（未公开的描述子权重、专有协方差参数），只实现公开文献口径，并在 spec 里注明"like"。
- ❌ 不承诺接入需要 license 的商业模型数据（Barra/Axioma/PORT 数据源）；若用户后续有数据，走**适配器**读入，不改引擎。
- ❌ 不引入 qsearch 耦合（ADR-0006），对外只经 `api/` 门面。
- ❌ 不在 `ml/` 里重造执行核心（ADR-0005）。

---

## 4. 架构落位

### 4.1 新包 `analysis_v2/risk_model/`（Layer 1，与 `factors` 平级偏上）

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

### 4.2 目录结构

```
analysis_v2/risk_model/
├── __init__.py          # 对外只暴露 build_risk_model / load_risk_model / RiskModel
├── spec.py              # RiskModelSpec（dataclass，可 YAML 序列化）+ 内置 spec 注册表
├── protocol.py          # RiskModel 协议 + RiskModelArtifacts 数据类
├── exposures.py         # B：描述子 → 风格合成 → 去极值/标准化/正交 → 行业哑元拼接
├── regression.py        # 逐日截面 WLS（约束求解）→ 因子收益 f + 残差 u + 截面 R²/t
├── factor_cov.py        # F：NW → EWMA → eigen adjustment → vol regime adjustment
├── specific_risk.py     # Δ：残差 EWMA + NW + 贝叶斯收缩 + 结构化填补
├── two_step.py          # Northfield-like 两步法（新股/短历史）
├── statistical.py       # 统计因子模型（PCA / 异步 APT），Axioma-like
├── store.py             # 落盘/读取/版本 manifest
├── validate.py          # bias stat / Q-stat / R² / t 显著率
└── compare.py           # 多模型横向对比报告
```

### 4.3 核心契约

```python
# protocol.py
@dataclass(frozen=True)
class RiskModelArtifacts:
    model_id: str                      # e.g. "barra_like_cne6_v1"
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

### 4.4 spec 驱动 —— 各家模型只是不同的 spec

```python
@dataclass(frozen=True)
class RiskModelSpec:
    model_id: str
    style_factors: list[StyleFactorSpec]   # 每个风格 = 若干 descriptor + 权重
    industry_scheme: str | None            # "sw_l1" | "sw_l2" | None
    include_country: bool                  # 国家因子（Barra 有，早期 CAPM-like 无）
    universe: str                          # "hs300" | "zz800" | "zzqz" | 自定义
    weighting: Literal["sqrt_mcap", "equal", "mcap"]
    winsorize: Literal["mad3", "quantile", "none"]
    standardize: Literal["mcap_weighted", "equal"]
    regression: Literal["wls", "huber"]
    constraints: list[str]                 # ["industry_sum_zero"]
    cov: CovSpec                           # NW lags / halflife / eigen / VRA 开关
    specific: SpecificSpec                 # halflife / bayes shrink / structural fill
    estimator: Literal["one_step", "two_step", "statistical"]
```

内置 spec（全部标"-like"，只用公开方法论）：

| spec | 对应 | 关键设定 |
|---|---|---|
| `barra_like_cne5` | Barra CNE5 | 10 风格 + 申万一级行业 + 国家因子，√市值 WLS，行业零和约束 |
| `barra_like_cne6` | Barra CNE6 | 在 CNE5 上加 profitability / growth / leverage / 长短期反转拆分 |
| `broker_like_10` | 券商自研 | 10 风格、无国家因子、行业用申万一级 —— 用来验证"拟合度接近 CNE5"这一说法 |
| `northfield_like` | Northfield | `estimator="two_step"`，基本面因子 + 行业，短历史股票不依赖个股收益 |
| `statistical_pca` | Axioma 统计模型 | `estimator="statistical"`，K 个主成分，K 可配 |
| `capm_like` | 基线 | 只有 beta + 国家，作为对比下界 |

同一个引擎跑六套 spec，产出可直接进 `compare.py` 做横向对比。

---

## 5. 估计流程（一次 build 的六步）

```
1. 取 universe + 停牌/ST/新股过滤 + 当日流通市值 w_i = sqrt(circ_mv_i)
        → verify: 覆盖率 ≥ 95%，无未来数据（PIT 校验复用 evaluation/statistics/audit）
2. 暴露矩阵 B_t
     descriptor（复用 factors/barra.py 的 compute_batch）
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
6. 落盘 + manifest（spec_hash / 数据快照日期 / 代码 commit）
        → verify: 重跑同 spec 同区间，产物 hash 一致
```

Northfield-like 的差异在第 3、5 步：第一步先用**可观测特征**（基本面 + 行业）做截面回归得因子收益，
第二步对历史不足的股票直接用其暴露 × 因子协方差给出风险预测，不需要个股收益序列 ——
这正是它"适用于新股"的来源，在本设计里落在 `two_step.py`，是 `estimator` 的一个分支而非另一套系统。

---

## 6. 落盘契约

`core/config.py` 新增（遵守"禁止硬编码路径"）：

```python
RISK_MODEL_DIR = CACHE_DIR / "risk_models"          # 稳定数据层，长期保留
TEMP_RISK_MODEL_DIR = TEMP_DIR / "risk_model"       # 实验性 spec 的输出
```

```
data_cache/risk_models/<model_id>/<build_date>/
├── manifest.json          # spec 全文 + spec_hash + 数据快照 + 代码 commit + 构建耗时
├── exposures.parquet      # date, symbol, <factor...>   （分区: date 年月）
├── factor_returns.parquet # date, <factor...>
├── factor_cov.parquet     # date, factor_i, factor_j, value（长表，避免每日一文件）
├── specific_risk.parquet  # date, symbol, sigma_u
└── diagnostics.parquet    # date, r2, n_stocks, cond_number, bias_stat
```

表结构同时登记到 `analysis_v2/schemas/`（Layer -1 契约层），与既有表一视同仁。

---

## 7. 与现有代码的接线（改动清单）

| 位置 | 改动 | 性质 |
|---|---|---|
| `backtesting/risk_decomp.py` | 不改函数体；新增一个 `decompose_with_model(weights, model, date)` 薄壳 | 加法 |
| `backtesting/optimization.py` | `OptimizationConstraints` 增加 `factor_exposure_bounds: dict[str, tuple[float,float]] \| None`；`_mvo_solve` 支持用 `BFB'+Δ` 代替 Σ | 扩展（默认行为不变） |
| `backtesting/attribution.py` | 新增 `cross_sectional_attribution(holdings, model)`，产出 风格/行业/特质 三段拆解 | 加法 |
| `factors/risk.py` | `compute_style_factor_returns_real` 标 deprecated，内部转调 `risk_model`；12 个 Sharpe/Variance/Skew/Kurt 因子类不动 | 收敛 |
| `evaluation/neutralization.py` | `StyleFactorLibrary` 标 deprecated，中性化改用 `risk_model` 的 B | 收敛 |
| `cli_commands/` | 新增 `analysis-v2 risk build --spec / list / validate / compare` | 加法 |
| `api/__init__.py` | 导出 `build_risk_model` / `load_risk_model`（对外门面，ADR-0006） | 加法 |
| `tach.toml` | 注册新模块 | 配置 |

---

## 8. 模型对比方法（本分支主题）

`compare.py` 对同一 universe / 同一区间的 N 个 spec 输出一张表：

| 维度 | 指标 | 判定 |
|---|---|---|
| 解释力 | 截面 R² 中位数、因子收益 \|t\|>2 占比 | 越高越好，但要防过拟合（因子数多天然 R² 高，需看调整 R²） |
| 风险预测准确性 | **Bias statistic**（分组组合，12 个月滚动）、Q-statistic | bias ∈ [0.9, 1.1] 合格 |
| 组合层面 | 预测跟踪误差 vs 实际跟踪误差（最小方差组合 / 随机组合各 100 个） | 比值接近 1 |
| 稳健性 | 因子收益自相关、暴露换手率、协方差矩阵条件数 | 越低越稳 |
| 新股覆盖 | 上市 < 250 日股票的风险预测覆盖率与 bias | Northfield-like 应显著优于 one-step |
| 与商业口径一致性 | 若有商业因子数据（`data_cache/ml_data/factors/`，见 `factors/commercial/factor_mapping.py`），做暴露的截面相关性 | 风格相关性 > 0.8 视为口径对齐 |

组合层面的回测**必须**委托 `backtesting/strategy_runner.py::execute_weights`（ADR-0005），
`risk_model` 自己不算收益/成本/指标。

---

## 9. 分期实施

| 阶段 | 内容 | 验收 |
|---|---|---|
| **P0** 骨架 | `spec.py` / `protocol.py` / `store.py` / tach + config 常量；`barra_like_cne6` spec 定义 | `pytest tests/risk_model/test_spec.py` 通过；`tach check` 绿 |
| **P1** 一步法主链 | `exposures.py` + `regression.py` + `factor_cov.py`（NW+EWMA）+ `specific_risk.py`（EWMA+收缩） | 能跑通 hs300 近 3 年；截面 R² 中位数 > 0.15；产物可重现（hash 一致） |
| **P2** 工业调整 | eigen adjustment、VRA、结构化特质风险、`validate.py` | bias stat ∈ [0.9, 1.1]；预测/实际跟踪误差比 ∈ [0.85, 1.15] |
| **P3** 变体与对比 | `two_step.py`（Northfield-like）、`statistical.py`（PCA）、`compare.py`、CLI | 六套 spec 出一张对比表；新股覆盖率 100% |
| **P4** 接线 | 优化器因子约束、截面归因、中性化收敛、api 导出 | 现有回测/评估测试全绿；三套风格口径收敛为一套 |

P0+P1 是最小可用（能替代今天 `compute_style_factor_returns_real` 的一切用途且更正确）；
P2 之后才敢用于实盘风控口径。

---

## 10. 风险与待决策

**风险**
1. **数据质量**：申万行业历史成分（PIT）、自由流通市值、退市股回填 —— 缺一个，模型就有幸存者偏差。落地前需先跑一遍 `data doctor` 口径体检。
2. **算力**：全 A × 10 年 × 每日回归，暴露矩阵是 ~5000 × 40 的稠密矩阵。必须走 `factors/_vectorize.py` 的批量路径，**不能**沿用今天 `risk.py` 里逐日 Python 循环 + 逐日拉数据的写法（那是 `max_stocks=100` 抽样的真正原因）。
3. **口径收敛的回归风险**：`neutralization.py` 的旧风格口径被现存评估结果依赖，切换会让历史 IC 数字变化，需要保留旧口径一个版本周期并标注。

**待决策（需要用户拍板）**
1. **universe 默认取哪个**：hs300 / zz800 / 全 A（含 ST 与否）？影响因子收益的可比性。
2. **行业标准**：申万一级（31）还是二级（134）？二级更贴 Northfield 的"55 行业"量级，但对全 A 以外的池子容易出现空行业。
3. **是否需要 Northfield-like 与统计因子模型**（P3），还是只要一条 Barra-like 主链就够？若只做主链，P3 可整段砍掉。
4. **是否有商业风险模型数据可用于校验**（第 8 节最后一行）。没有的话，"与 Barra 拟合度"只能靠自证。

---

## 附：为什么不是"加几个因子就行"

`factors/barra.py` 已经把 CNE6 的 11 个风格因子算出来了 —— 但它给的是 **B 的一列列数字**。
风险模型真正卖的是 **F 和 Δ**：给定任意组合，能说出"你未来一年的跟踪误差是 4.2%，其中
风格贡献 1.8%、行业 1.1%、特质 3.5%"，并且这个数字在 12 个月滚动 bias 检验里站得住。
本设计的 P2 才是这句话的兑现点，P0/P1 只是把地基铺平。
