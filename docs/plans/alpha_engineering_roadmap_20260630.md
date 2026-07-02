# Alpha 工程路线图：验证闸门 + 主干收敛 + 两腿架构
> **状态**: 活跃 | **类别**: 计划 | **更新**: 2026-07-02

> 日期：2026-06-30
> 状态：设计方案 (v1)
> 范围：评估与 ML 主干重构、统计过拟合闸门、缺失因子补强、两腿策略架构
> 配套阅读：`docs/alpha_source_analysis.md`、`docs/analysis_review_20260630.md`、`docs/alpha_autopsy_complete.md`

---

## 0. 一句话总结

**先把"判定策略真假"的统计闸门（PBO/DSR/Shrinkage/VIF）建好，再收敛混乱的 evaluation/ 与 ml/ 主干，最后才有资格上另类数据挖真 alpha。** 顺序不能反：反了就是在过拟合的地基上盖楼。

---

## 1. 背景与动机

### 1.1 当前结构性问题（已确认）

| 类别 | 现状 | 影响 |
|------|------|------|
| evaluation/ 入口 | 4 个并行入口（`core.py` 333 行 / `unified.py` 542 / `full_evaluator.py` 347 / `fast_batch_evaluator.py` 580），类型定义双份（`types.py` 399 + `unified_types.py` 244） | 任何下游改动都要 4 处同步，新人不知道用哪个 |
| IC 计算 | 已有 `analysis_v2/core/ic_core.py`，但 `evaluation/` 内部多处重写（`ic_stability.py`、`neutralized_ic.py`、`scoring.py` 等至少 3 处） | 同一指标数值在不同入口可能不一致 |
| 统计过拟合 | `overfitting.py` 566 行、`anti_overfit.py` 376 行，**没有** PBO / Deflated Sharpe / 多重检验 Shrinkage / VIF | 判断"是不是过拟合"无定量化闸门 |
| 域混合 | `evaluation/etf/`、`evaluation/fund/`、`evaluation/portfolio/`、`evaluation/crowding/` 与传统因子评估塞同一目录 | 资产打分是另一套业务，混在一起压认知 |
| ML 代际 | `ml/v2/` 1.7M、`ml/v3/` 792K、`ml/v4/` 172K、`ml/alpha_lab/` 252K 四代并存；`v3/` 下散落 `IMPLEMENTATION_COMPLETE.md` / `QUICK_FIX_GUIDE.md` / `V2_V3_BOUNDARY.md` | 不知道哪一代是 canonical，下游调用凭记忆 |
| 测试 | 两套：`tests/evaluation/` 与 `tests/test_evaluation/` | 同样的判定问题，CI 不知道跑哪边 |
| Commit 规范 | 近 20 条形如 `dr/...` / `er/...` / `eee/...` | 无法 bisect，定位回归靠猜 |
| 因子覆盖 | `MAX`、残差动量、分析师分歧度、下行 Beta、协/特偏度、EV/EBITDA **全部缺失** | 12 维独立信息中 2 维完全空缺 |

### 1.2 战略目标

1. **可信的"真假 alpha"判定**：用 PBO/DSR/Shrinkage/VIF 把"看起来好"和"真的好"区分开。
2. **单一主干**：evaluation 一个入口、ML 一代 canonical、IC 计算只算一次。
3. **两腿策略架构**：因子基座（风险溢价收割）+ 另类数据 overlay（真 alpha），各自独立评估、独立上线。
4. **缺失因子补强**：把 12 维信息里 2 维空缺补上，不追求因子数量从 1,293 涨到 2,000。

---

## 2. 目标架构

### 2.1 全景图

```mermaid
graph TB
    subgraph 因子与数据层
        F[FactorRegistry<br/>1,293 因子]
        D[Data Adapters<br/>akshare/tushare/...]
    end

    subgraph 验证闸门层 P0
        G1[QualityGate<br/>既有]
        G2[AntiOverfit<br/>既有: placebo/half_life]
        G3[NEW: PBO/DSR<br/>过拟合闸门]
        G4[NEW: Shrinkage/VIF<br/>多重检验]
    end

    subgraph 评估主干 P0-P1
        EV[UnifiedEvaluator<br/>单入口]
        IC[ic_core<br/>唯一 IC 源]
        RE[ReportBuilder]
    end

    subgraph 领域模块 P1 拆分
        DOM_E[etf/]
        DOM_F[fund/]
        DOM_P[portfolio/]
        DOM_C[crowding/]
    end

    subgraph ML 主干 P1 收敛
        CANON[alpha_lab + v4<br/>canonical]
        LEG[v2/v3 frozen]
    end

    subgraph 策略层 P3
        LEG1[Factor Base<br/>风险溢价基座]
        ALPHA[Alt-Data Overlay<br/>另类数据 alpha]
    end

    subgraph 监控
        M[monitoring.py]
        AUD[audit.py]
    end

    F --> EV
    D --> EV
    EV --> IC
    EV --> G1 & G2 & G3 & G4
    G1 & G2 & G3 & G4 --> RE
    DOM_E & DOM_F & DOM_P & DOM_C --> EV
    CANON --> EV
    LEG -.只读.-> CANON
    RE --> LEG1
    CANON --> ALPHA
    M --> AUD
```

### 2.2 关键设计决策

| 决策 | 选择 | 理由 |
|------|------|------|
| IC 计算唯一性 | `core/ic_core.py` 作为唯一实现，其他模块改为包装 | 已存在、覆盖 90% 用法 |
| 评估入口唯一性 | `unified.py` 作为唯一公开入口，`core.py`/`full_evaluator.py`/`fast_batch_evaluator.py` 标记 deprecated | `unified.py` 已是 FactorCertificate 主线 |
| ML canonical | `alpha_lab/`（GA 挖掘 + A+ 分级 + registry）+ `v4/`（OOS/敏感性/robust_backtest） | 两者互补，不重叠 |
| ML 旧代处理 | `v2/`、`v3/` 标记 frozen，禁止新功能进入；只允许 bugfix | 治本不治标，删了会丢历史；frozen 是妥协 |
| PBO/DSR 位置 | `evaluation/overfitting.py` 内新增 `DeflatedSharpeResult` / `PBOResult`，不是新文件 | 与既有 overfitting 共生，调用路径短 |
| 领域拆分策略 | 物理拆出（独立子包），但暂时保留 re-export 兼容 | 不破坏 CLI 现有命令 |
| 两腿架构 | 因子基座 = 既有 composite pipeline；overlay = 新建 `alpha/overlay/` 子包 | 边界清晰、独立评估 |

---

## 3. 优先级与具体落地

### 3.1 P0 — 过拟合验证闸门（最高优先级，先做）

**理由**：这是判定"挖到的到底是真 alpha 还是过拟合"的唯一闸门。所有后续动作（收敛、补因子、挖另类数据）都依赖这个判定。

#### 3.1.1 新增模块

文件：`analysis_v2/evaluation/overfitting.py`（追加，不新文件）

```python
# 概念示意，最终实现遵循既有 OverfittingDetector 风格
@dataclass
class DeflatedSharpeResult:
    raw_sharpe: float
    deflated_sharpe: float          # Bailey & López de Prado 2014
    n_trials: int
    expected_max_sharpe_under_null: float  # E[max SR | H0]
    p_value: float
    is_significant: bool            # 95% 置信下仍显著

@dataclass
class PBOResult:
    pbo: float                      # 0~1, 越低越好
    n_candidates: int
    n_trials: int
    oos_sharpe_distribution: np.ndarray
    is_acceptable: bool             # PBO < 0.5

@dataclass
class ShrinkageResult:
    raw_betas: pd.Series            # 回归/因子载荷
    shrunk_betas: pd.Series         # Ledoit-Wolf 收缩
    shrinkage_intensity: float
    vif: pd.Series                  # 多重共线性
    high_vif_features: list[str]    # VIF > 10
```

**算法参考**：
- DSR：Bailey & López de Prado (2014) "The Deflated Sharpe Ratio"
- PBO：Bailey, Borwein, López de Prado, Zhu (2014) "Pseudo-Mathematics and Financial Charlatanism"
- Shrinkage：Ledoit-Wolf (2004) "Honey, I Shrunk the Sample Covariance Matrix"
- VIF：标准 OLS `1/(1-R²)`

**PIT 要求**：所有回测必须用 purged+embargoed CV（既有 `purged_kfold_cv` 在 `overfitting.py:461`）。

#### 3.1.2 接入 QualityGate

文件：`analysis_v2/evaluation/quality_gate.py`

Gate 顺序追加（不可跳）：
1. 既有 QualityGate 检验
2. AntiOverfit（placebo / half_life / subsample）
3. **NEW: Deflated Sharpe Gate** — 候选策略数 N（含历史所有尝试）传入，DSR > 0 才放行
4. **NEW: PBO Gate** — 候选组合 PBO < 0.5 才放行
5. **NEW: Shrinkage / VIF Gate** — 因子载荷做 LW 收缩；任何 VIF > 10 的因子进入黑名单

不通过的因子：进 `data_cache/calibration/failed_gate/` 但不进 `factors/` 主目录。

#### 3.1.3 验收标准

- [ ] 新增 3 个 dataclass + 对应计算函数，单元测试覆盖
- [ ] 既有 `unified.py` 在 `FactorCertificate` 输出里加 `deflated_sharpe` / `pbo` / `max_vif` 三字段
- [ ] 给定历史所有 `champion` 因子（~10 个）回算 DSR/PBO，输出对比表
- [ ] 文档：`docs/overfitting_gate_spec.md`（决策依据、阈值、参考论文）

---

### 3.2 P0 — IC 去重 + 评估入口收敛

#### 3.2.1 IC 去重

**目标**：`analysis_v2/core/ic_core.py` 成为 IC 计算唯一实现。

| 现状文件 | 处理 |
|---------|------|
| `evaluation/ic_stability.py` | 改为 `ic_core.rolling_ic(...)` 的薄包装 |
| `evaluation/neutralized_ic.py` | 改为 `ic_core.neutralized_ic(...)` |
| `evaluation/scoring.py` | 内部 IC 计算改为调 `ic_core` |
| `evaluation/fast_batch_evaluator.py` | 替换自带的 IC 计算 |
| `ml/v2/evaluation/metrics.py` | 替换（但 v2 已 frozen，仅作记录） |
| `ml/v3/evaluation/metrics_daily.py` | 替换（同上） |

**硬约束**（用架构测试强制）：
- 新增 `tests/architecture/test_single_ic_source.py`
- 扫描所有非 `ic_core.py` 文件，禁止出现 `np.corrcoef(factor, ret)` / `pearsonr(...)` / 自定义 IC 函数
- CI 必跑，违规即失败

#### 3.2.2 入口收敛

**目标**：`UnifiedEvaluator`（`evaluation/unified.py`）是唯一公开 API。

| 旧入口 | 处理 |
|--------|------|
| `evaluation/core.py` | 类 `Evaluator` 标记 deprecated，转发到 `UnifiedEvaluator` |
| `evaluation/full_evaluator.py` | 同上 |
| `evaluation/fast_batch_evaluator.py` | 同上 |

**步骤**：
1. 把 `core.py` / `full_evaluator.py` / `fast_batch_evaluator.py` 的公开方法映射到 `UnifiedEvaluator` 现有方法（已大部分存在）
2. 添加 `DeprecationWarning`，3 个月后删除
3. grep 全仓调用方，迁移到 `UnifiedEvaluator`
4. CLI 子命令（`cli_commands/`）全部改用 `UnifiedEvaluator`

#### 3.2.3 验收标准

- [ ] `ic_core.py` 之外的 IC 计算函数实现数 = 0（架构测试）
- [ ] 4 个入口只剩 `UnifiedEvaluator` 活跃；其余 3 个文件只剩转发
- [ ] CLI 命令行 `--help` 输出无变化
- [ ] `tests/architecture/test_single_entry_point.py` 扫描 `from evaluation import Evaluator` 等旧导入

---

### 3.3 P1 — 领域拆分（etf/fund/portfolio/crowding）

**目标**：把非"因子评估"业务的子包物理拆出，evaluation/ 只剩因子评估。

```
evaluation/                  ← 只剩因子评估
├── core.py                  ← 删（已合并到 unified.py）
├── unified.py
├── anti_overfit.py
├── overfitting.py
├── quality_gate.py
├── gates/
├── fdr.py
├── orthogonality.py
├── cap_stratification.py
└── ...  (因子评估相关)

domain/                       ← 新建，物理拆出
├── etf/                     ← 从 evaluation/etf/ 迁
├── fund/                    ← 从 evaluation/fund/ 迁
├── portfolio/               ← 从 evaluation/portfolio/ 迁
└── crowding/                ← 从 evaluation/crowding/ 迁
```

**兼容期**：
- `evaluation/etf.py` → `from analysis_v2.domain.etf import *`（re-export）
- 3 个月后删除 re-export
- 同步更新所有 CLI 引用

**拆分原则**：
- 资产打分（etf/fund）：独立评估指标体系，与因子 IC 无关
- 组合优化（portfolio）：用 v2/optimizer + v2/qp_optimizer，与 evaluation 解耦
- 拥挤度（crowding）：和因子共用数据，但业务独立

#### 3.3.1 验收标准

- [ ] `evaluation/etf/`、`evaluation/fund/`、`evaluation/portfolio/`、`evaluation/crowding/` 物理删除
- [ ] `domain/etf/`、`domain/fund/`、`domain/portfolio/`、`domain/crowding/` 创建并通过原测试
- [ ] re-export 兼容 3 个月
- [ ] CLI 命令（`research etf/fund/portfolio`）调用路径全更新

---

### 3.4 P1 — ML 代际收敛

**目标**：明确 `alpha_lab/` + `v4/` 是 canonical，`v2/` 和 `v3/` 是 frozen。

| 代际 | 角色 | 允许的操作 |
|------|------|-----------|
| `alpha_lab/` | canonical - 因子工厂（GA 挖掘 + A+ 分级 + registry） | 全部 |
| `v4/` | canonical - 策略实现（OOS、CombinedStrategy、robust_backtest） | 全部 |
| `v3/` | frozen - 历史实现 | 仅 bugfix |
| `v2/` | frozen - 早期实现 | 仅 bugfix |

**步骤**：
1. 在 `ml/__init__.py` 顶部添加：
   ```python
   CANONICAL = ("alpha_lab", "v4")
   FROZEN = ("v2", "v3")
   ```
2. 在 `v2/__init__.py` / `v3/__init__.py` 顶部加：
   ```python
   import warnings
   warnings.warn("ml.v2/v3 is FROZEN, use ml.alpha_lab or ml.v4 instead", DeprecationWarning)
   ```
3. 在 `ml/v3/` 下清理 `IMPLEMENTATION_COMPLETE.md` / `QUICK_FIX_GUIDE.md` / `V2_V3_BOUNDARY.md`（合并为 `LEGACY.md` 一份）
4. 在 `docs/ml_generations.md` 写清楚每代的定位与迁移路径

**配套**：
- 把 v2/v3 中确实有用的部分（QP 优化器、v2/optimizer）物理抽到 `ml/portfolio/` 作为共享
- 评估时统一用 v4 的 OOS 框架

#### 3.4.1 验收标准

- [ ] `ml/__init__.py` 有 CANONICAL/FROZEN 常量
- [ ] 导入 v2/v3 触发 DeprecationWarning
- [ ] v3 下散落的 .md 文件合并为 1 份 `LEGACY.md`
- [ ] `docs/ml_generations.md` 文档化
- [ ] `tests/architecture/test_ml_canonical.py` 检查 CLI 不直接调 v2/v3

---

### 3.5 P2 — 缺失因子补强

**原则**：只补 12 维信息里的空缺，不追求因子数量膨胀。PIT 正确、与现有 evaluation 流程兼容。

| 因子 | 类别 | 实现文件 | 数据需求 | 备注 |
|------|------|---------|---------|------|
| `max_daily_return_21d` | 彩票/特质偏度 | `analysis_v2/factors/lottery.py`（新） | 已有日线 | 21 日窗口取最大日收益，反向 |
| `residual_momentum_60_12` | 动量（正交化） | `analysis_v2/factors/residual_momentum.py`（新） | 已有日线 + 因子载荷 | CAPM 回归后取残差 12-1 月动量 |
| `downside_beta_60d` | 低波/低 Beta | `analysis_v2/factors/beta.py`（追加） | 已有日线 | 仅市场下跌日估计 |
| `idio_skew_60d` | 彩票/特质偏度 | `analysis_v2/factors/skewness.py`（新） | 已有日线 | 对市场回归后取残差偏度 |
| `co_skew_60d` | 彩票/特质偏度 | `analysis_v2/factors/skewness.py`（同文件） | 已有日线 | 个股对市场偏度的协偏度 |
| `ev_ebitda_ttm` / `ev_sales_ttm` | 价值（机构口径） | `analysis_v2/factors/financials.py`（追加） | 财务数据已有 | TTM 滚动 |
| `analyst_dispersion` | 价值/情绪 | `analysis_v2/factors/analyst.py`（新） | **需新增**分析师一致预期明细数据 | 数据获取单独走 data sync |

**不做**：
- ❌ R&D / 无形资产 / 组织资本（A 股披露质量差，预期效力低）
- ❌ 简单复制美股版本（必须 A 股适配：涨跌停处理、停牌处理、新股过滤）

**A 股适配要求**（所有新因子强制）：
- 涨跌停日不可买入（流动性窗口）
- 停牌日跳过，不影响截面 rank
- 新股（上市 < 60 日）从截面剔除
- 因子值在 ±3σ 截尾，再 rank 化

#### 3.5.1 验收标准

- [ ] 6 个新因子注册到 `FactorRegistry`
- [ ] 每个因子有单元测试 + 一段历史数据回放的 IC 报告
- [ ] 文档：`docs/factor_lottery_residual_momentum_spec.md` 等
- [ ] PBO/DSR Gate 跑过，确认非过拟合

---

### 3.6 P2 — Commit 规范

**目标**：让 `git bisect` 和 `git blame` 可用。

**规则**（写入 `AGENTS.md` / `CONTRIBUTING.md`）：
- 格式：`<type>(<scope>): <subject>`
- type：`feat` / `fix` / `refactor` / `docs` / `test` / `chore` / `perf` / `revert`
- scope：模块名（`evaluation`、`ml`、`factors`、`cli` 等）
- subject：中文，祈使句，50 字内

**示例**：
```
feat(evaluation): add Deflated Sharpe Ratio gate
fix(factors): correct ts_corr rolling window edge case
refactor(ml): consolidate v2/v3 entry points
```

**实施**：
- pre-commit hook 用 `commitlint` 校验
- 历史 commit 不动（无法挽回）

#### 3.6.1 验收标准

- [ ] `.pre-commit-config.yaml` 加 `commitlint` 配置
- [ ] 仓库根有 `commitlint.config.js` / `.commitlintrc.json`
- [ ] 新 commit 全部符合规范

---

### 3.7 P3 — 两腿策略架构

**目标**：把"风险溢价基座"和"另类数据 alpha overlay"在架构上分开，独立评估、独立上线。

```
策略层
├── 因子基座 (Factor Base)
│   ├── 输入：1,293 因子（已通过 P0 闸门）
│   ├── 评估：UnifiedEvaluator → FactorCertificate
│   ├── 组合：v2/portfolio/optimizer 或 alpha_lab
│   └── 角色：风险溢价收割、风控底座、稳定但人人都有
│
└── Alt-Data Overlay
    ├── 输入：龙虎榜、大宗交易、融资融券、舆情、电话会、供应链等
    ├── 评估：AlphaLifecycle（独立流水线）
    │   ├── PIT 严格（用 audit.py 校验）
    │   ├── OOS 强制（v4/robust_backtest）
    │   └── DSR/PBO 必过（复用 P0 闸门）
    ├── 角色：稀缺、衰减快、容量小
    └── 上线：与因子基座叠加，不替换
```

**实施**：
1. 新建 `analysis_v2/alpha/overlay/` 子包（暂未启用）
2. 把 `ml/alpha_lab/mining/` 里的另类数据 hook 点对齐
3. `evaluation/strategy_lifecycle/`（既有）扩为 `AlphaLifecycle`，加 PIT 校验步骤
4. 新建 `analysis_v2/alpha/altdata/`（未来）：龙虎榜/大宗/舆情等数据源适配

**关键不变量**：
- 因子基座和 overlay 各自有独立的 FactorCertificate，不能合并
- Overlay 失败不影响 Factor Base 上线
- 任何 overlay 在加仓前必须通过 PBO/DSR

#### 3.7.1 验收标准（v1 阶段先打桩）

- [ ] `alpha/overlay/` 目录创建，有 README
- [ ] AlphaLifecycle 概念文档（`docs/alpha_lifecycle.md`）
- [ ] 一份样例：用龙虎榜数据走通 PIT→OOS→DSR→PBO 完整链路
- [ ] 不实际接入生产，只跑通 demo

---

## 4. 实施路线

### 4.1 时间线（建议）

| 阶段 | 内容 | 估时 | 依赖 |
|------|------|:----:|------|
| **Week 1-2** | P0 验证闸门（PBO/DSR/Shrinkage/VIF） | 5 d | 无 |
| **Week 2-3** | P0 IC 去重 + 入口收敛 | 3 d | 验证闸门（共用测试） |
| **Week 3-4** | P1 领域拆分 | 2 d | 入口收敛（同步改） |
| **Week 4-5** | P1 ML 代际收敛 | 2 d | 无 |
| **Week 5-7** | P2 缺失因子补强（6 个） | 7 d | 验证闸门（必须先通过） |
| **Week 7** | P2 Commit 规范 | 0.5 d | 无 |
| **Week 8+** | P3 两腿架构 v1（打桩） | 3 d | P0/P1 全部 |

**关键路径**：P0 验证闸门 → P0 入口收敛 → P2 因子补强（因为新因子必须过闸门）

### 4.2 验收顺序（自下而上）

```
P0 验证闸门
  ↓ (闸门跑通才能给其他东西打分)
P0 IC 去重 + 入口收敛
  ↓ (下游稳定才能拆)
P1 领域拆分 + ML 代际收敛
  ↓ (主干收敛才能补)
P2 因子补强
  ↓ (有可信闸门 + 健康主干才能挖)
P3 两腿架构
```

---

## 5. 风险与不做的事

### 5.1 风险

| 风险 | 概率 | 影响 | 缓解 |
|------|:----:|:----:|------|
| 旧代码迁移破坏现有 CLI | 中 | 高 | 分阶段 deprecation；re-export 兜底；CI 全跑 |
| PBO/DSR 阈值过严把好因子挡掉 | 中 | 中 | 阈值先宽（DSR > 0、PBO < 0.6）试跑一个月再调 |
| v2/v3 frozen 误伤生产调用 | 中 | 高 | 先全仓 grep 调用方，逐个迁移；监控 deprecation warning 频次 |
| 新因子（MAX/残差动量）在 A 股失效 | 低 | 中 | PIT + OOS + DSR 三关都过才保留；半年观察期 |
| 6 个新因子互相高相关 | 中 | 低 | 用 orthogonality.py 既有工具做共线性筛选 |

### 5.2 明确不做

- ❌ 删 v2/v3 源码（frozen 是妥协，删除会丢历史）
- ❌ 因子数从 1,293 涨到 2,000+（已经过度填充 12 维中的多数）
- ❌ 立刻上另类数据全量接入（必须先有 PBO/DSR 闸门）
- ❌ 重写既有 anti_overfit.py 的 placebo / half_life（已工作）
- ❌ 给 evaluation/ 加新业务（etf/fund 物理拆出，不再塞）
- ❌ 改 commit 历史（`git rebase -i` 风险大）

### 5.3 决策闸门（与上文呼应）

| 决策 | 触发条件 | 应对 |
|------|---------|------|
| DSR 阈值是否放宽 | 30 天内 0 个新因子通过 | 先放宽到 DSR > -0.5，看分布再调 |
| v2/v3 是否删除 | frozen 后 6 个月无调用 | 可物理删除 |
| 领域拆分是否提前 | evaluation/ 体积翻倍 | 提前拆 |
| 因子补强优先级调整 | 12 维里其他维出现明显空缺 | 重新评估，不机械执行本表 |

---

## 6. 文件清单（速查）

### 6.1 要新增

| 文件 | 内容 | 阶段 |
|------|------|------|
| `analysis_v2/evaluation/overfitting.py`（追加） | DSR / PBO / Shrinkage / VIF | P0 |
| `analysis_v2/evaluation/quality_gate.py`（追加） | DSR / PBO / VIF 三道 Gate | P0 |
| `tests/architecture/test_single_ic_source.py` | IC 唯一性架构测试 | P0 |
| `tests/architecture/test_single_entry_point.py` | 入口唯一性架构测试 | P0 |
| `tests/architecture/test_ml_canonical.py` | ML canonical 检查 | P1 |
| `analysis_v2/factors/lottery.py` | MAX 因子 | P2 |
| `analysis_v2/factors/residual_momentum.py` | 残差动量 | P2 |
| `analysis_v2/factors/skewness.py` | 协/特偏度 | P2 |
| `analysis_v2/factors/analyst.py` | 分析师分歧度 | P2 |
| `analysis_v2/alpha/overlay/README.md` | 两腿架构打桩 | P3 |
| `analysis_v2/alpha/altdata/`（目录） | 另类数据接入点 | P3 |
| `docs/overfitting_gate_spec.md` | 验证闸门规格 | P0 |
| `docs/ml_generations.md` | ML 代际文档 | P1 |
| `docs/factor_lottery_residual_momentum_spec.md` | 新因子规格 | P2 |
| `docs/alpha_lifecycle.md` | 两腿架构概念 | P3 |
| `commitlint.config.js` | commit 规范配置 | P2 |

### 6.2 要修改

| 文件 | 修改内容 | 阶段 |
|------|---------|------|
| `analysis_v2/evaluation/ic_stability.py` | 改用 `ic_core` | P0 |
| `analysis_v2/evaluation/neutralized_ic.py` | 改用 `ic_core` | P0 |
| `analysis_v2/evaluation/scoring.py` | 改用 `ic_core` | P0 |
| `analysis_v2/evaluation/fast_batch_evaluator.py` | 改用 `ic_core` + 标记 deprecated | P0 |
| `analysis_v2/evaluation/core.py` | 转发到 `UnifiedEvaluator` | P0 |
| `analysis_v2/evaluation/full_evaluator.py` | 转发到 `UnifiedEvaluator` | P0 |
| `analysis_v2/evaluation/unified.py` | `FactorCertificate` 加 DSR/PBO/VIF 字段 | P0 |
| `analysis_v2/factors/beta.py` | 加 `downside_beta_60d` | P2 |
| `analysis_v2/factors/financials.py` | 加 `ev_ebitda_ttm` / `ev_sales_ttm` | P2 |
| `analysis_v2/ml/__init__.py` | 加 CANONICAL/FROZEN | P1 |
| `analysis_v2/ml/v2/__init__.py` | 加 DeprecationWarning | P1 |
| `analysis_v2/ml/v3/__init__.py` | 加 DeprecationWarning；散落 .md 合并 | P1 |
| `cli_commands/`（多处） | 改用 `UnifiedEvaluator` | P0 |
| `.pre-commit-config.yaml` | 加 commitlint | P2 |
| `AGENTS.md` | commit 规范段落 | P2 |

### 6.3 要物理迁移

| 从 | 到 | 阶段 |
|----|----|------|
| `evaluation/etf/` | `domain/etf/` | P1 |
| `evaluation/fund/` | `domain/fund/` | P1 |
| `evaluation/portfolio/` | `domain/portfolio/` | P1 |
| `evaluation/crowding/` | `domain/crowding/` | P1 |
| `evaluation/core.py` | 删除（已合并到 unified.py） | P0 |
| `ml/v2/optimizer.py` 等 | `ml/portfolio/optimizer.py` | P1 |
| `ml/v3/{IMPLEMENTATION_COMPLETE,QUICK_FIX_GUIDE,V2_V3_BOUNDARY}.md` | `ml/v3/LEGACY.md` | P1 |

---

## 7. 收尾

本设计文档回答三个问题：
1. **先做什么**——P0 验证闸门（PBO/DSR/Shrinkage/VIF）
2. **为什么是这个顺序**——没有判定真假的能力就动手挖 = 在过拟合地基上盖楼
3. **做完是什么样**——单一收敛的主干 + 可信闸门 + 两腿策略架构

如果读者只记住一句话：

> **验证闸门是 P0，主干收敛是 P1，挖新东西是 P2+。顺序反了就是给系统埋雷。**

