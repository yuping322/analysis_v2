# 研究缺口分析 & 技术纵深方向
> **状态**: 活跃 | **类别**: 分析报告 | **更新**: 2026-07-02

> 日期：2026-07-02
> 用途：基于项目现有代码 + arXiv/HTML 论文调研（2024-2026），列出有真实技术深度的开发方向。
> 每个方向包括：论文基准、IC 数据、在 analysis_v2 中的落地点、估计工时。
> 供下次开工时直接选方向。

## A. 因子发现 RL 替代 GA

### 论文基准

**QuantFactor REINFORCE (IEEE TSP 2025)** [arXiv:2409.05144]

用 variance-bounded REINFORCE 替代遗传编程（GP）进行因子搜索。核心改动只有三处：

1. **策略网络**：`π(a_t|a_{1:t-1})` 选择下一个 token（算子/输入/常数）
2. **奖励**：因子在训练期 IC / ICIR
3. **方差控制**：`Var[g~] < Var[ĝ]` 约束，防止 REINFORCE 梯度爆炸

### 论文报告 IC

| Method | CSI300 IC | CSI300 RankIC | CSI500 IC | CSI500 RankIC |
|--------|-----------|---------------|-----------|---------------|
| GP | 4.45% | 6.73% | 5.57% | 6.65% |
| AlphaGen | 5.00% | 5.40% | 5.44% | 7.22% |
| **QFR (REINFORCE)** | **5.88%** | **6.02%** | **7.08%** | **6.74%** |

### 项目现有

- `mining/genetic.py` — GP 搜索（基线，论文报 4.45% IC）
- `mining/explore/runner.py` — 探索运行器
- `factors/expression/` — 表达式 DSL（算子集）

### 需要做的事

1. `mining/rl_explorer.py` — REINFORCE agent（~150 行）
   - 策略网络：2 层 MLP
   - 动作空间：算子选择（project 的 expression functions）
   - 奖励：IC（已有 `core/ic_core.py`）
2. `mining/variance_control.py` — 方差边界控制器（~50 行，论文 §III-B 公式 27-28）
3. 集成到 `CLI_Commands/research.py` — `ga-explore run` 旁加 `rl-explore run`

### 估计工时：5-7 天

### 关键风险

- 论文用 CSI300/CSI500 全市场，项目因子 parquet 已空（0 行）。RL agent 需要 **预计算好的因素矩阵** 才能算 IC 奖励。需要先跑通 factor-batch compute 或补全数据。

---

## B. 动态权重组合（AlphaForge 核心增量）

### 论文基准

**AlphaForge (AAAI2025)** [arXiv:2406.18394]

两阶段框架：(1) generative-predictive NN 生成因子；(2) **时序权重模型**根据近期的 IC/ICIR 动态调整各因子权重。

核心消融实验——**"动态权重 vs 静态权重"**：

| 在 CSI300 上 | Static（固定权重） | Dynamic（时序权重） |
|---|---|---|
| IC | 2.43% | **4.40%** |
| ICIR | 0.144 | **0.368** |

论文结论：动态权重使 IC 几乎翻倍。这是组合优化的贡献，不是因子本身的贡献。

| Method | CSI300 IC | CSI300 RankIC | CSI500 IC | CSI500 RankIC |
|--------|-----------|---------------|-----------|---------------|
| GP | 1.29% | 2.72% | 0.37% | 2.34% |
| RL（静态权重） | 2.09% | 2.72% | 1.91% | 4.03% |
| **AlphaForge（动态）** | **4.40%** | **5.89%** | **2.84%** | **5.57%** |

### 项目现有

- `backtesting/optimization.py` — 组合优化器（截面，非时序）
- `backtesting/weights.py` — 权重计算
- `ml/v2/portfolio/optimizer.py` + `qp_optimizer.py` — ML 层组合优化器
- `evaluation/gates/` — 8 个验证闸门

### 需要做的事

1. `backtesting/factor_timing.py` — 因子时序权重模型（~200 行）
   - 输入：因子矩阵 T×K（日期×因子）
   - 输出：每个因子的时序权重序列
   - 方法：rolling IC-weighted、momentum-aware、或 AlphaForge 的简单线性拟合
2. 集成到 `backtesting/multi_factor.py` — 替换 `weights.py` 的固定权重
3. 在 CSI300 + CSI500 上验证：看 IC 能否从 2.x% 翻到 4.x%

### 估计工时：4-6 天

### 关键风险

- AlphaForge 论文说"用最新数据拟合最佳线性模型"，没有披露模型细节。需要自己试 rolling IC-weighted 和简单 AR(1) 模型。

---

## C. 过拟合防御实装（DSR + PBO Gate）

### 论文基准

**Bailey & Lopez de Prado (2014) "The Deflated Sharpe Ratio"**

DSR = SR_observed × haircut(N_trials, T, skew, kurt)

核心逻辑：如果一个人尝试了 N 个因子，报告最佳因子的 Sharpe=2.0，得到 DSR=0.5（Sharpe 被缩减 75%），说明这个因子可能是过拟合的。

后续进展：Harvey, Liu & Zhu (2015) "t-stat > 3" 门槛；Lopez de Prado PBO 排列检验。

### 项目现有

- `docs/alpha_engineering_roadmap_20260630.md` — 完整设计文档（DSR schema、PBO 排列检验设计）
- `docs/eval-enhancement-design.md` — DSR 接口定义
- **从未编码实现**（全部在文档层面）

### 需要做的事

1. `evaluation/gates/deflated_sharpe_gate.py`（~100 行）
   - 输入：observed SR, N_trials, T, skewness, kurtosis
   - 输出：deflated SR + pass/fail
   - 公式：Bailey & Lopez de Prado (2014) Eq.12-15
2. `evaluation/gates/pbo_gate.py`（~150 行）
   - 输入：策略收益序列
   - 输出：PBO 概率 + pass/fail
   - 方法：排列检验 O(1000)
3. 集成到 `evaluation/gates/__init__.py` — 注册为 Gate 9 & Gate 10
4. 集成到 `evaluation/unified.py` — `FactorCertificate` 输出增加 `deflated_sharpe` / `pbo` 字段

### 估计工时：3-5 天

### 关键风险

- 无。公式确定，设计文档完整，只需编码。

---

## D. 表达式引擎算子扩展（填补 AlphaForge/QFR 算子差距）

### 论文算子对比

| 论文使用 | 项目 expression engine 对应 | 差距 |
|----------|---------------------------|------|
| `S_log1p(x)` | 无 | ❌ 需要新增 |
| `ts_cov(x,y,t)` | 无（`indicators.indicators` 有 `corr` 但无 `cov` 独立算子） | ❌ 需要新增 |
| `ts_corr(x,y,t)` | 有间接实现（`indicators/indicators.py` 的 corr） | ⚠️ 需要注册为 expression 原语 |
| `Inv(x)` (1/x) | 无 | ❌ 需要新增 |
| `ts_mad(x,t)` | 无 | ❌ 需要新增 |
| `WMA(x,t)` | 无（`EMA` 已有） | ❌ 需要新增 |
| `Skew(x,t)` | 无 | ❌ 需要新增 |

### 估计工时：1-2 天

---

## E. Regime-Switching 权重调度器

### 项目现有

- `evaluation/regime/classifier.py`（76 行）— 阈值型 regime 检测
- `evaluation/regime/heatmap.py`（200 行）— 策略×regime 热力图
- `backtesting/optimization.py` — 组合优化器
- `timing_engine/orchestrator.py` — 时序引擎调度器
- `signals/regime.py` — regime 信号

**有散件但没串成一体**。缺少的是：
1. 不同 regime 下因子权重可不同（regime-aware 优化）
2. regime transition 概率矩阵的滚动估计
3. regime 切换时平滑过渡（不是跳变）

### 估计工时：5-7 天

### 风险

- 低。学术界路线清晰（Hamilton HMM → Ang-Bekaert regime-switching → regime-aware factor rotation）
- 需要决定：用 HMM（`hmmlearn` 包）还是当前阈值法升级版

---

## F. 结构断点检测（因子失效定位）

### 背景

项目有 150+ 因子注册、5+ 年的日频 IC 序列。这些序列可以用于：**判断一个因子在哪天开始失效**。

### 需实现的方法

1. **CUSUM 检测**：累计偏差超过阈值即为断点
2. **Bai-Perron 多重断点**：自动识别多个结构断点
3. **Chow test**：已知断点的前后期系数的比较

### 项目现有

- `evaluation/monitoring.py` — 因子监控（基础版）
- `evaluation/gates/calibration_gate.py` — 漂移检测

### 需要做的事

1. `evaluation/structural_break.py`（~200 行）
   - CUSUM + Bai-Perron + Chow test
   - 输入：因子日频 IC 序列
   - 输出：断点日期 + 断点类型
2. `evaluation/factor_decay.py`（~100 行）
   - IC 半衰期估计、IC 衰减率
3. CLI 集成：`analysis-v2 evaluation decay --factor <name>`

### 估计工时：3-5 天

### 风险

- 中。Bai-Perron 需要全局最优化（计算量 O(T²)），需在项目并行框架下做。

---

## G. 插件输出注册为表达式原语

### 背景

`plugins/_overview.md` 自己分析了"表达式引擎做不了 5 类事"：

1. 滚动拟合统计模型（ARIMA/GARCH）
2. 图遍历与传播（DeepWalk）
3. 强化学习值函数（Q-learning）
4. 自监督表征（AE 重构残差）
5. 组合优化 / 因果推断

这些插件输出**从未被注册为表达式引擎的原语**——所以 GA 搜索不到它们。

### 需要做的事

1. `factors/expression/plugin_bridge.py`（~100 行）
   - `register_plugin_output(name, func)` — 把插件输出注册为 `functions.py` 的新原语
   - `TS.ARIMA_RESID(close, order)` / `GNN.DEEPWALK(symbol)` / `RL.Q_VALUE(mom_bin, vol_bin)`
2. `factors/expression/functions.py` — 追加注册
3. GA 搜索空间扩展：`mining/controllib.py` 识别 `TS.` / `GNN.` / `RL.` 前缀的表达式

### 估计工时：5-7 天

### 风险

- 中。插件输出的缓存是关键问题（GA 每次评估都重算 RL 或 GNN 会 OOM）。

---

## 优先级排序

| 方向 | 代码量 | IC 提升估计 | 工时 | 风险 | 推荐顺序 |
|------|--------|-------------|------|------|---------|
| C. DSR/PBO Gate | 250 行 | 不提升 IC（控制假阳性） | 3-5 天 | 0 | **P0** |
| D. 算子扩展 + B. 动态权重 | 300 行 | +1.5% ~ +2.0% IC | 5-8 天 | 中 | **P1** |
| A. RL 替代 GA | 200 行 | +0.5% ~ +1.0% IC | 5-7 天 | 中 | **P1** |
| E. Regime 调度器 | 300 行 | 不直接提升 IC | 5-7 天 | 低 | **P2** |
| F. 断点检测 | 300 行 | 不提升 IC | 3-5 天 | 中 | **P2** |
| G. 插件原语 | 200 行 | 0%（需等插件成熟） | 5-7 天 | 中 | **P3** |

---

## 下次开工指南

1. 选方向：从上表选 1 个
2. 读对应论文：arXiv ID 已列
3. 看项目现有代码：项目位置已列（`backtesting/weights.py` 等）
4. 开工：从 `需要做的事` 列表第一行开始写

---

## 引用论文

1. Zhao et al. (2025) "QuantFactor REINFORCE: Mining Steady Formulaic Alpha Factors with Variance-bounded REINFORCE." IEEE TSP. arXiv:2409.05144
2. Shi et al. (2025) "AlphaForge: A Framework to Mine and Dynamically Combine Formulaic Alpha Factors." AAAI 2025. arXiv:2406.18394
3. Bailey & Lopez de Prado (2014) "The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting, and Non-Normality."
4. Harvey, Liu & Zhu (2015) "...and the Cross-Section of Expected Returns." Review of Financial Studies.

---

## 变更历史

- 2026-07-02 创建。基于 arxiv 论文数据 + 项目代码审计 + 领域知识。
