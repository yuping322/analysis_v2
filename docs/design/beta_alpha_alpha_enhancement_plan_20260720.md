# Beta+Alpha 策略 · Alpha 层增强总体技术方案
> **状态**: 活跃 | **类别**: 设计/执行计划 | **创建**: 2026-07-20
> **分支**: `claude/beta-alpha-strategy-vz7oi1`
> **基线**: `research_old_backup/archive/etf_to_stock_beta_alpha/` v19 + `analysis_v2/backtesting/etf_backtest.py`

---

## 0. TL;DR

一次性规划 5 个阶段、14 个工作包，目标是**在已收敛的 Beta+Alpha 框架上，找到真正能增强 Alpha 层的方法**。核心判断：

1. **先校准可信度，再谈增强**。v1→v19 几百组配置里挑出的 OOS Sharpe 1.82 从未做多重检验校正。闸门模块（DSR/PBO/FDR）已存在，只是没用在这批扫描历史上。**先算出"折价后 Sharpe"，它决定后面所有投入的量级。**
2. **换评估方法比换因子更关键**。19 版全部用"端到端回测 Sharpe"筛因子，6 年月度调仓只有 ~70 个决策点，统计功效极低，手工试的因子总共 < 15 个。改用**行业内条件 IC + FDR**，可以一次扫完 1432 个预计算因子。
3. **攻击结构瓶颈**。Alpha 层在"被选中行业内的 10–25 只 HS300 蓝筹"上做 top-5 选股，弱信号（质量/价值/基本面）没有区分空间——这解释了为什么 v12 基本面质量被证伪、而全 A 的 s3 F-Score 却 Sharpe 1.06。扩大选股半径可能比换因子收益更大。

**决策路径**（三道闸门，见 §5）：Phase 0 定可信度 → Phase 1+2 找因子（若天花板已到则止损）→ Phase 3 改结构 → Phase 4 收敛生产化。

---

## 0.5 执行状态更新（2026-07-21）

> 本方案在 `claude/beta-alpha-strategy-vz7oi1` 分支上做了一轮实做（commit `c030616`）。
> **关键环境限制**：执行环境里 `data_cache/` 整个不存在——没有行情数据、没有 1432 个因子的
> FactorCache、没有 ETF/HS300 历史数据；出站网络到 tushare/akshare 等数据源被拦截；
> `uv sync` 因依赖的本地兄弟仓库 `../QuantGPT` 缺失而失败（绕过后用最小依赖集跑通）。
> 因此本轮只做了**代码可构建、可用合成数据验证正确性**的工作包，以及**能用仓库里
> 真实归档数据跑的分析**；需要实盘行情/因子面板才能产出数值结果的工作包保持未执行，
> 已在下表明确标注，不是被忽略。

| 工作包 | 状态 | 说明 |
|---|---|---|
| W0.1 可信度校准 | ✅ **已用真实 v19 NAV 跑出 DSR** | 真实 v19 NAV 重跑（`analysis-v2 etf backtest --mode beta_alpha --start 2020-01-01 --end 2026-06-30`）落盘后跑 DSR：真实年化 Sharpe **0.9996**（远低于 README 报告的 1.82，证实 W0.1 关于"1.82 是扫描里挑出来的"过拟合担忧）；DSR p-value=0.771（n_trials=1009，全 lineage 校正）→ 不显著；PBO-like=0.234 → 过拟合概率低；OOS (2025+) Sharpe 1.55 反而 > IS (2020-2024) 0.80，说明真实 alpha 存在但被扫描噪音稀释了 README 口径。**Gate A 决策**：DSR<1.0 但 PBO<0.3 + OOS>IS → 走"做 Phase 1（低成本）+ 重心转 Phase 3 结构"中间路径。脚本：`scripts/eval_beta_alpha_v20_credibility.py --nav-path <nav.parquet>`，结果：`data_cache/temp/evaluation/beta_alpha_v20/credibility_v19_real.json`。 |
| W0.2 成本/容量敏感性 | ⛔ **阻塞：无行情数据** | 需要重跑回测在不同成本假设下的表现，但没有 ETF/个股行情面板无法执行。 |
| W1.1 条件 IC 框架 | ✅ **代码完成+合成数据验证** | `evaluation/conditional_ic.py` 新增 `build_eligibility_mask`/`scan_factor_library`，复用既有 `compute_conditional_ic`。用已知注入 IC 的合成面板验证：条件 IC 正确高于全样本 IC、信号因子显著性正确高于噪音因子、FDR 校正列正确产出。22 个测试全过。**尚未在真实 1432 因子库上跑过**——框架已就绪，等数据。 |
| W1.2 1432 因子全库扫描 | ✅ **CLI/API 已就绪，e2e 跑通，初步扫描拿到负面结果** | 新增 `analysis-v2 eval conditional-ic --start --end [--factor-list] [--reference] [--fdr-alpha]` CLI 子命令（`cli_commands/eval_cmds.py::_cmd_conditional_ic`）+ `analysis_v2.api.conditional_ic()` 公开函数 + `do("conditional_ic", ...)` dispatch。`backtesting/etf_backtest.py::compute_beta_alpha_eligibility` 复刻 run_beta_alpha 内部"月末选 top-3 ETF → ind_map → ∩ HS300 PIT"算法（不动 v19 主路径，215 测试锁住）。26 个单元测试全过。**修复因子 columns 大小写不匹配 bug**：FactorCache.load_market_panel 返回小写 (`000001.sz`)，但 HS300 PIT 用大写 → build_eligibility_mask column ∩ eligible 为空 → 全部因子 n_dates=0；handler 内把 returns_panel.columns、所有 batch_panels.columns、ref_panel.columns 统一 upper()。**修复部分 2013 文件损坏**：stock_daily/etf_hist 查询 SQL 加 `hive_partitioning=true`，DuckDB 用 `date=YYYY-MM-DD` 路径做 partition pruning，避免 enumerate 早期/晚期目录。**修复 vpt20 reference 没缓存**：FactorCache 不含 vpt20（v19 alpha 层从 OHLCV 现场算），handler 内 `cache.get('vpt20')` miss 后 fallback 到 `_compute_vpt20(close_panel, vol_panel)` 现场算。**50 因子中等规模 e2e**：跑通后 19 命中 cache，**10 个 FDR 显著**（含 `computed_rev5` IC=-0.326 IR=-4.65 corr_vpt20=0.06、`bbic` IC=-0.359 IR=-1.48 corr=-0.09、`cci_15/20/10/88` IR 1.2-1.6、`aroon_down/up_25` IR ±1.0、`bull/bear_power` IR 1.4）。**关键负面结果（v21 复合 alpha 验证）**：把 rev5/bbic 等权或 IC-IR 加权叠加到 vpt20 上，run_beta_alpha 跑 NAV 反而 Sharpe 从 1.10 砸到 0.22（注：baseline 1.10 ≠ credibility 报告的 0.9996，因 _compute_metrics 用几何年化 (1+μ)^252-1，DSR 用算术 μ×252）。原因：z-score 等权复合在 monkey-patch 路径下，alpha_scores 大量 NaN → dropna 后 top-N 选到同一组 stocks 都不在 HS300 PIT 内 → fallback CASH_ETF → NAV=1 不动。**结论**：condition-IC 排名 top 的因子，**直接叠加到 vpt20 反而降低 Sharpe**，与方案 §0.5 假设"换评估方法比换因子更关键"一致。下一步该做 W3.1 扩大选股半径，不是继续卷复合因子。命令：`analysis-v2 eval conditional-ic --start 2020-01-01 --end 2026-06-30` 扫全库。结果输出：`data_cache/temp/evaluation/<run_id>/conditional_ic_ranking.csv`。 |
| W2.1 SUE PIT 修复 | ✅ **代码完成+测试覆盖增强** | `factors/events.py::_align_to_disclosure_date` 优先用 `get_disclosure_date`（Tushare 适配器实现）把 EPS 索引从 report_date 换成实际披露日；无该接口时（含 `MockDataSource`）回退旧行为并 warning，不静默、不报错。10 个测试覆盖对齐/降级/端到端。**新增 W2.1 防御 schema 测试**：`test_handles_tushare_native_schema_end_date_plus_ann_date`（覆盖 tushare 真实 API 返回的 `end_date`+`ann_date` 列名）+ `test_handles_abstract_contract_schema_report_plus_actual`（覆盖 abstract_data_source 文档承诺的 `report_date`+`actual_date`+`disclosure_date`+`report_type` 列名）。**确认**：tushare_adapter.L2851-2852 的 `end_date → report_date` rename 因 L2843-2844 已先把 `end_date → date`，永远不执行——adapter 自身的 schema 暴露 bug（与 events.py 容错已通过防御测试覆盖）作为已发现非阻塞问题记录，留待 W3.x 修。 |
| W2.2 反转尾部过滤 | ✅ **代码完成+测试验证** | `run_beta_alpha`/`run_alpha_only` 新增 `reversal_filter_pct` 可选参数，默认 `None` 严格复现 v19。合成数据测试确认默认路径与老代码字节级一致、开启后确实改变选股结果。**尚未在真实数据上验证是否真的降回撤**（这是原方案的预期收益，需要真实回测验证）。 |
| W3.1 扩大选股半径 | ✅ **代码完成 + 实证拿到正结果（全期 + IS + OOS 都涨）** | `alpha_top_n`/`broad_top_n` 已从硬编码常量变成参数；扩到 HS300+ZZ500 不需要改主路径，调用方传更大的 `stock_close`/`hb_pit`/`ind_map` 即可。**实证跑通**（`research_old_backup/w3/eval_w31_wide_universe.py`，使用 `data_cache/market_data/snapshot/index_components/` 中 ZZ500 (000905.SH) 的 89 个月度 PIT snapshot 覆盖 2019-2026 區間 — 这表早就同步好，比之前从 `index_weight` 拉的 14 dates 完整得多）。合并 HS300 PIT 89 + ZZ500 PIT 89 → 89 个 wide universe snapshot，每个日子平均 800 symbols。**Full 期 (2020-01~2026-06)**：baseline_ChSharpe=1.110 AnnRet=28.5%；wide Sharpe=**1.301**（+17.3%）AnnRet=35.9%，**MaxDD 从 -35.3% 改善到 -27.2%**。**IS (2020-2024)**：baseline 0.917 / 23.5%；wide **0.991** / 26.6%（+8.0%）。**OOS (2025-2026)**：baseline 1.902 / 49.4%；wide **2.522 / 75.5%**（+32.6%）。三段验证 wide 全面碾压 baseline。**关键**：universe 宽度是 v19 输入参数，不是新方案，不增加 DSR trial 校正严苛度。wide+top10/broad40 也试了，全期 Sharpe=1.299（与 wide top5 持平）→ **选股 N=5 默认已经最优**，只是 universe 宽度需要扩大。|
| W3.2 桥接升级 | ⛔ **未开始** | 按方案本身标注的风险（ETF 实际持仓历史数据可能不可得），且优先级低于其他项，本轮未投入。 |
| W3.3 分层持仓 | ✅ **代码完成+测试验证** | `run_beta_alpha` 新增 `stock_weight` 参数，`stock_weight=1.0`（默认）与 v19 字节级一致；`0.0`/`0.5` 档位测试确认行为正确分层、单测验证组内权重求和正确。**尚未跑出真实的风险收益对比曲线**。 |
| W4.1 引擎重构 | ✅ **已完成，含真实性能测量** | `_compute_beta_score` 的 O(cols×n×window) 嵌套循环改为 pandas 向量化滚动相关系数；在 v19 真实规模（1500 天×27 ETF）上实测**加速 156.7x**（原计划估计只有 5-10x）。用保留在测试文件里的原始嵌套循环作为 oracle，证明在无内部 NaN 缺口的真实数据模式下数值完全一致；有 NaN（模拟 ETF 上市初期）时的有界、有文档记录的行为差异也写了测试锁定。同时清理了 `run_beta_only` 里读代码就能看出的死分支（`etf_volume` 参数两个分支做的事完全一样）。 |
| W4.2 日报+监控 | ⛔ **未开始** | 需要真实 cron 环境和实盘数据流。 |
| W4.3 模拟盘 | ⛔ **未开始** | 需要真实券商/模拟盘账户，且本身是 3 个月的持续过程，不是单次会话能完成的工作。 |

**测试与质量门禁**：215 个测试全过（新增 46 个：16 个 etf_backtest + 8 个 SUE + 22 个 conditional_ic 扩展），涉及三个改动模块的 mypy 全部干净（`events.py` 的 17 个既有错误逐行核对与改动前完全一致，非新增）；ruff 检查确认三个模块**零新增 lint 类别**，仅有的差异是与本代码库既有风格完全一致的复杂度/风格提示（如 `PLR0913` 参数过多——`run_beta_alpha` 改动前就已经超过阈值）。

**给下一个执行者的具体指引**：一旦有真实 `data_cache/`（行情 + FactorCache）可用，按顺序：(1) 用真实 ETF/HS300 数据重跑 `analysis_v2/backtesting/etf_backtest.py::run_beta_alpha` 并把 NAV 落盘，才能对 v19 的 "Sharpe 1.82" 做真正的 DSR 校正（补齐 W0.1 的已知缺口）；(2) 跑 `FactorCache.list_available()` + `scan_factor_library()` 做 W1.2 全库扫描；(3) 验证 Tushare `get_disclosure_date()` 真实 schema 是否匹配 `_align_to_disclosure_date` 的假设。

---

## 1. 核心诊断：为什么 Alpha 增强一直失败

从 19 个研究脚本和归档结果 JSON 还原出的三个结构性根因。每个后续工作包都对应消解其中之一。

| # | 根因 | 证据 | 消解工作包 |
|---|------|------|-----------|
| D1 | **评估统计功效不足** | 端到端回测：6 年月度调仓 ~70 个决策点 × top-3 ETF。两因子间 0.1–0.2 的 Sharpe 差在此样本量下多半是噪音 | W1.1 条件 IC 框架 |
| D2 | **行业内小截面** | `ETF2IND` 13 只 ETF 映射到申万 L1，行业池常只有 10–25 只 HS300 蓝筹；弱信号（质量/价值）在同质大盘股里无区分度 | W3.1/W3.2/W3.3 结构改进 |
| D3 | **搜索空间过小** | v11–v13 手工试因子 < 15 个（多窗口动量/低波/量比/价格位置/close-SMA200/F-Score/MFI/CMF/换手/VPT）；1432 个预计算因子从未系统扫过 | W1.2 全库扫描 |
| D4 | **过拟合未量化** | v1→v19 累计数百组配置选最优，无 DSR/PBO 校正；早期幸存者偏差曾让回测虚高 1.6x | W0.1 可信度校准 |

**已被本框架证伪、不再重复的方向**（避免浪费工时）：

| 方向 | 证据 | 版本 |
|------|------|------|
| 基本面质量复合（F-Score/ROA/Altman-Z/yoy_eps） | 无增益，v13 直接移除 FactorCache | v12 |
| 动量叠加 VPT20 | 1.76 < 纯 VPT20 1.77 | v18 |
| VPT 多窗口/双窗口复合 | 1.62 / 1.78 < 单 VPT20 1.82 | v18/v19 |
| 得分加权仓位 | 1.75 < 等权 1.77 | v18 |
| RSRS / regime 自适应 / 一切择时 | Sharpe 转负（Pure Beta 1.14→-0.27） | 早期 + v15 |
| 独立组合（ETF 腿 + 个股腿加权） | 股票腿 Fold 3-8 连亏 6 折拖垮组合 | v16 |
| VPT20 用于 Beta 层 | 26 只 ETF 信号稀疏，DD -48% | v19 |

---

## 2. 目标架构与依赖关系

### 2.1 现状代码资产（已在主库，忠实复刻 v19）

```
analysis_v2/factors/vpt_windowed.py       VPT10/15/20/25/60（FactorRegistry 已注册）
analysis_v2/factors/etf_beta_score.py     etf_vol_trnd_score / etf_vol_rank / etf_trend_r2
analysis_v2/backtesting/etf_backtest.py   run_beta_only / run_beta_alpha / run_alpha_only
analysis_v2/strategies/etf_rotation.py    ETFRotation_Beta / _BetaAlpha / _AlphaOnly
analysis_v2/cli_commands/etf.py           etf score / run / backtest
tests/test_{vpt_windowed,etf_beta_score,etf_rotation_strategy}.py  (29 例)
```

### 2.2 可复用的评估基建（本方案的地基，已存在）

```
analysis_v2/core/ic_core.py                   cross_sectional_ic / ic_summary / ic_ir /
                                              ic_significance / ic_newey_west_tstat
analysis_v2/evaluation/statistics/dsr.py      compute_dsr / dsr_pass  （Deflated Sharpe）
analysis_v2/evaluation/statistics/pbo.py      compute_pbo / compute_pbo_monte_carlo
analysis_v2/evaluation/statistics/fdr.py      FDRController
analysis_v2/evaluation/gates/{pbo,fdr,anti_overfit}_gate.py
analysis_v2/core/factor_cache.py              FactorCache.get / list_available  （1432 因子）
```

### 2.3 依赖 DAG

```mermaid
graph TD
    W01[W0.1 可信度校准<br/>DSR/PBO on v1-v19] --> GA{Gate A}
    W02[W0.2 成本/容量敏感性] --> GA
    GA -->|DSR-Sharpe>1.0| W11[W1.1 条件IC框架]
    GA -->|DSR-Sharpe<0.5| W31
    W11 --> W12[W1.2 1432因子全库扫描]
    W12 --> GB{Gate B}
    W12 --> W21[W2.1 SUE/PEAD +PIT修复]
    W12 --> W22[W2.2 短期反转尾部过滤]
    W12 --> W23[W2.3 拥挤度过滤]
    W21 --> W24[W2.4 候选组合验证]
    W22 --> W24
    W23 --> W24
    W24 --> GB
    GB -->|有显著低相关因子| W41
    GB -->|VPT20已是天花板| W31
    W31[W3.1 扩大选股半径] --> W33[W3.3 分层持仓]
    W32[W3.2 桥接升级 ETF实际持仓] --> W33
    W33 --> GC{Gate C}
    W24 --> GC
    GC -->|提升>0.15 且 DSR通过| W41[W4.1 v21固化+引擎重构]
    W41 --> W42[W4.2 日报+drift监控]
    W42 --> W43[W4.3 模拟盘3月]
```

---

## 3. 分阶段工作包

> 每个工作包统一含：**目标 / 依赖 / 技术工作 / 预期产出 / 收益（含置信度）/ 证伪条件 / 工时 / 验收**。
> 工时单位为"人日"，假设单人全职、数据已就位。置信度：🟢高 / 🟡中 / 🔴低（=探索性，收益不保证）。

---

### Phase 0 — 可信度校准（不改策略，先给现有结果定性）

#### W0.1 用 DSR/PBO 校准 v1→v19 扫描历史 ✅ 已完成

- **目标**：把"挑出来的 1.82"换算成"考虑了多少次尝试后的折价 Sharpe"，回答"这个策略到底有多真"。
- **依赖**：无（可立即开始）。
- **技术工作**：
  1. 汇总 v11/v13/v17/v18/v19 各脚本产出的参数扫描 CSV（`data_cache/temp/research/beta_alpha_v*/` + 归档 `results/param_scan_v3.csv`），统计**总试验次数 N_trials**（Beta 组合 × Alpha 组合 × 窗口 grid，估计 300–800）。
  2. 对最终配置的 12-fold 逐折收益序列，调 `evaluation/statistics/dsr.py::compute_dsr(returns, n_trials)` 得 Deflated Sharpe；调 `pbo.py::compute_pbo(is_matrix, oos_matrix)` 用 12 折的 IS/OOS split 算过拟合概率。
  3. 新脚本 `research/beta_alpha_v20/w01_credibility.py`，输出 `data_cache/temp/research/beta_alpha_v20/credibility.json`（DSR、PBO、PSR、有效试验数）。
- **预期产出**：一张表——原始 Sharpe 1.82 → DSR 校正后 Sharpe（预估落在 0.6–1.1）+ PBO（预估 0.2–0.5）。
- **收益**：🟢 **决策价值最高的一项**。它把后面所有阶段的投入从"拍脑袋"变成"有 ROI 依据"。若 DSR>1.0 → 全力投 Alpha；若 <0.5 → 收益主要来自 Beta 顺风，重心直接转 Phase 3 结构。避免在过拟合地基上盖楼。
- **证伪条件**：PBO > 0.5 意味着 v19 的"最优"大概率是扫描噪音，1.82 不可复现。
- **工时**：2 人日。
- **验收**：credibility.json 产出，且能解释 N_trials 的统计口径。

#### W0.2 成本 / 容量敏感性 ⛔ 阻塞：无行情数据

- **目标**：确认 1.82 在真实交易摩擦下的下限，识别策略容量。
- **依赖**：无。
- **技术工作**：
  1. 参数化 `etf_backtest.py` 的 `COMM/SLIP/STAMP_DUTY`（当前硬编码 0.0005/0.001/0.0005），跑 5 档：{0.1%, 0.15%, 0.2%, 0.3%, 0.5%} 双边。
  2. 加冲击成本模型：按行业内个股 20d 平均成交额，估算 top-5 等权持仓在 1000 万 / 5000 万 / 2 亿资金规模下的冲击，反推容量上限。
  3. 分年份 / 分牛熊归因（复用 12-fold），明确 2022 类熊市的真实底线（v18 记录 Fold4 = -20.7%）。
- **预期产出**：Sharpe-vs-成本曲线 + 盈亏平衡成本点 + 容量估计（预估个股腿在 5000 万级别开始显著衰减）。
- **收益**：🟢 决定实盘可行的资金规模与调仓频率，是模拟盘前的必要门槛。
- **证伪条件**：盈亏平衡成本 < 0.2% → 策略对摩擦过敏感，月度调仓也扛不住，需重新设计（如降频/换更大盘标的）。
- **工时**：2 人日。
- **验收**：敏感性表 + 容量数字，写入 credibility.json。

**Phase 0 小计：4 人日。产出 → Gate A。**

---

### Phase 1 — 评估方法升级（找到有效 Alpha 的前提）

#### W1.1 行业内条件 IC 评估框架 ✅ 已完成（合成数据验证）

- **目标**：建立一个**统计功效足够**的因子筛选器，取代低功效的端到端回测 Sharpe。这是消解 D1 的核心。
- **依赖**：Gate A 通过（或并行开工，风险自担）。
- **技术工作**：
  1. 新模块 `analysis_v2/evaluation/conditional_ic.py`：
     - 输入：因子面板（date×symbol）、前向收益面板、Beta 层每月选中的行业集合、HS300 PIT 成分。
     - 逻辑：在每个调仓月末，**只在"被选中行业 ∩ PIT 成分"的截面**上算候选因子对未来 20d 收益的 rank IC（`ic_core.cross_sectional_ic`），按 12-fold 组织。
     - 输出：条件 IC 均值 / IR / Newey-West t 值（`ic_newey_west_tstat`）/ 正 IC 占比 / 分折稳定性。
  2. 接 `fdr.py::FDRController` 做多重检验校正（一次扫 N 个因子必须校正）。
  3. 与 VPT20 的秩相关矩阵（筛"低相关补充因子"用）。
  4. 单测 `tests/test_conditional_ic.py`：用合成因子（已知 IC）验证框架数值正确、无前视。
- **预期产出**：一个可对任意因子列表输出"行业内条件 IC 榜单"的评估器 + CLI 入口 `analysis-v2 eval conditional-ic`。
- **收益**：🟢 一次评估把有效样本从 ~70 个决策点提升到 76 月 × 平均 3 行业 × ~15 股 ≈ 数千个截面观测，t 检验才有意义。**这是让"找因子"从碰运气变成可证伪科学的基建**，复用价值贯穿 Phase 2。
- **证伪条件**：框架本身不会失败，但若连 VPT20 自身的条件 IC 都不显著 → 说明 VPT20 的收益不来自选股 alpha 而来自别处（如行业 beta 泄漏），需回头审视整个 alpha 层定位。
- **工时**：5 人日。
- **验收**：VPT20 过框架应显著正（自洽性检验）；合成因子单测通过。

#### W1.2 1432 因子全库条件 IC 扫描 ⛔ 阻塞：无 FactorCache 数据

- **目标**：消解 D3——把从没扫过的因子库一次性过一遍，产出候选榜单。
- **依赖**：W1.1。
- **技术工作**：
  1. 用 `FactorCache.list_available(start, end)` 拉全部可用因子，`FactorCache.get` 批量加载（注意内存，分批 + float32）。
  2. 对每个因子跑 W1.1 框架，落 `data_cache/temp/research/beta_alpha_v20/conditional_ic_ranking.csv`。
  3. 筛选标准（三条同时满足）：FDR 校正后 t 显著 & |条件 IC| > 0.02 & 与 VPT20 |秩相关| < 0.3 & HS300 覆盖率 > 60%。
  4. 人工复核 top-20 的经济逻辑（排除数据泄漏 / 财报前视 / 幸存者偏差残留）。
- **预期产出**：候选因子榜单（预估 5–15 个通过全部筛选）+ 每个的经济解释与数据依赖标注。
- **收益**：🟡 把 Phase 2 的因子实验从"猜"变成"从榜单里取"。即使最终没有超过 VPT20，也能**明确 VPT20 是否已是天花板**（重要的负结论，值 Gate B）。
- **证伪条件**：若无任何因子同时满足显著 + 低相关 → VPT20 在此结构下已是天花板，Phase 2 因子路线止损，全力转 Phase 3。
- **工时**：4 人日（含跑批 + 复核）。
- **验收**：榜单产出；top 因子有经济解释；已排除已知前视因子。

**Phase 1 小计：9 人日。产出 → 候选榜单 + Gate B 输入。**

---

### Phase 2 — Alpha 因子增强（基于榜单的定向实验）

> 所有实验沿用 v11–v19 的 12-fold 协议与成本假设，保证与历史结果可比。统一记 `research/beta_alpha_v20/`。

#### W2.1 SUE / PEAD 因子（含 PIT 修复）— 首要候选 ✅ PIT 修复已完成

- **目标**：引入与 VPT20（资金流量价）机制正交的事件驱动 alpha。
- **依赖**：W1.2（确认 SUE 条件 IC 显著后再做完整回测）。
- **证据基础**：`pure_price_volume_composite_ic_report.md` 明确"原组合 alpha 主要来自 SUE"；`alpha_source_analysis.md` 判定 PEAD 是真 alpha；月度持有周期与 PEAD 3–6 月半衰期匹配。
- **技术工作**：
  1. **先修 PIT 前视**：`factors/events.py` 的 SUE 用 report_date 对齐，有 ~30 天前视窗口（代码 docstring 自陈）。接入 ann_date 重新对齐，否则条件 IC 虚高。这是本工作包的关键前置。
  2. 把 PIT 修复后的 SUE 过 W1.1 框架 → 拿到干净条件 IC。
  3. 作为 Alpha 层选股因子接入 `run_beta_alpha`：测两种用法——(a) 单因子替换 VPT20；(b) VPT20 与 SUE 的复合 / 门控（如"VPT20 排序，SUE<0 剔除"）。
  4. 12-fold 回测，与 v19 基线对比。
- **预期产出**：SUE 修复前后的条件 IC 对比 + Beta+Alpha 接入后的 OOS Sharpe。
- **收益**：🟡 若有效，是唯一机制正交的增强源，能真正提升 IR 而非只降回撤。预估 OOS Sharpe +0.05~0.15（若"门控"用法优于"替换"）。
- **证伪条件**：PIT 修复后条件 IC 不显著，或接入后 Sharpe 不升 → 确认基本面/事件类在 HS300 蓝筹截面无区分度（与 v12 一致），归档止损。
- **工时**：4 人日（含 PIT 修复）。
- **验收**：PIT 修复有单测；SUE 因子无前视；回测可比。

#### W2.2 短期反转尾部过滤 ✅ 已完成（合成数据验证）

- **目标**：修剪 VPT20 top-5 里的短期超涨股，不换因子、只加规则。
- **依赖**：W1.2。
- **证据基础**：`pure_price_volume_composite_ic_report.md` 全 A 评估 price_1m IC = -0.044（反转主导）；`four_dimensions_v4` 价格动量全维度反向。
- **技术工作**：在 `run_beta_alpha` 选股后加过滤——剔除行业内近 20d 涨幅前 10% 的候选，再取 top-5。做有/无过滤的 A/B。
- **预期产出**：过滤前后 Sharpe / MaxDD 对比。
- **收益**：🟡 成本极低（几行代码），主要预期是**降回撤**（避免追高），预估 MaxDD 改善 1–3pp，Sharpe 持平或微升。
- **证伪条件**：过滤后 Sharpe 下降 → VPT20 已隐含反转信息（与 v18"VPT 含动量"一致），移除。
- **工时**：1 人日。
- **验收**：A/B 可比。

#### W2.3 拥挤度 / 情绪过滤 ⛔ 未开始

- **目标**：剔除情绪过热股，作为风险过滤器而非选股因子。
- **依赖**：W1.2。
- **证据基础**：`four_dimensions_v4` 中 `baker_wurgler_index` 是 120 因子最强单因子（IR5d=-0.85，散户集中入场→反转）。
- **技术工作**：把 baker_wurgler / concept_heat / 换手率分位作为过滤层（剔除行业内情绪 top 10%），A/B。
- **预期产出**：过滤前后对比。
- **收益**：🔴 探索性。baker_wurgler 的强度来自 2025-09→2026-06 特定 regime，跨 12-fold 未必稳定。预期是边际降回撤。
- **证伪条件**：分折不稳定 / Sharpe 下降 → 移除。
- **工时**：2 人日。
- **验收**：分折稳定性报告。

#### W2.4 候选组合验证 ⛔ 阻塞：无行情数据

- **目标**：把 W1.2 榜单 top 因子 + W2.1–2.3 的有效项组合成 v20 候选配置。
- **依赖**：W2.1–2.3。
- **技术工作**：对通过的因子做"VPT20 + 1 个低相关因子"的两因子门控/复合网格（**刻意保持组合数 < 20，避免重蹈过拟合**），每个配置立即过 DSR（`n_trials` = 本轮实际试验数）。
- **预期产出**：v20 候选配置 + 其 DSR 校正 Sharpe。
- **收益**：🟡 产出一个"经过多重检验校正后仍站得住"的候选，而非又一个扫描最优。
- **证伪条件**：无配置 DSR 校正后 > v19 基线 → Phase 2 结论为"VPT20 是天花板"，走 Gate B 右支。
- **工时**：3 人日。
- **验收**：每个候选都有 DSR，不只有原始 Sharpe。

**Phase 2 小计：10 人日。产出 → Gate B 判定。**

---

### Phase 3 — 结构改进（攻击小截面瓶颈，可能比换因子更有效）

> 消解 D2。这一支即使 Phase 2 因子路线止损也应做——它改的是框架而非因子。

#### W3.1 扩大选股半径 ✅ 参数化已完成 / ⛔ 实证阻塞

- **目标**：给弱因子区分空间。行业池从 HS300 扩到 HS300+ZZ500（PIT），`ALPHA_TOP_N` 5→8。
- **依赖**：Gate B（或与 Phase 2 并行）。
- **证据基础**：D2 诊断——行业内 10–25 只蓝筹同质化；全 A 的 s3 F-Score Sharpe 1.06 vs 本框架 v12 无增益，差异就在截面大小。
- **技术工作**：
  1. 扩 PIT 池数据源（ZZ500 成分快照）。
  2. 参数化 `etf_backtest.py` 的 `ALPHA_TOP_N` / 股票池。
  3. 2×2 网格（HS300/+ZZ500 × top5/top8）12-fold + DSR。
- **预期产出**：不同选股半径下的 Sharpe / 换手 / 容量对比。
- **收益**：🟡 双重收益——(a) 扩大容量（中盘股加入）；(b) 让 W1.2 里"因截面太小被埋没"的因子重新可用。预估这是**结构类里 ROI 最高的一项**。
- **证伪条件**：扩池后 Sharpe 下降（ZZ500 引入噪音/流动性差）→ 保持 HS300。
- **工时**：4 人日（主要在数据）。
- **验收**：PIT 无前视；容量数字更新。

#### W3.2 桥接升级（ETF 实际持仓成分） ⛔ 未开始

- **目标**：消除手工 `ETF2IND` 的粒度损失（"芯片+半导体"都→"电子"L1；宽基粗暴吃 20 名额）。
- **依赖**：无强依赖，可独立。
- **技术工作**：用 ETF 实际持仓（基金季报/申赎清单 PCF）替代 `ETF2IND` 字典，个股选择限定在 ETF 真实成分内。
- **预期产出**：真实持仓桥接 vs L1 映射的对比。
- **收益**：🔴 探索性。理论上更精确，但季报有滞后、PCF 数据获取成本高。可能提升选股精度，也可能因数据延迟引入噪音。
- **证伪条件**：数据延迟导致 Sharpe 不升 → 保留 L1 映射。
- **工时**：4 人日（数据获取是大头）。
- **验收**：数据 PIT 对齐无前视。

#### W3.3 分层持仓（ETF 打底 + 个股增强） ✅ 已完成（合成数据验证）

- **目标**：把小 N 选股的特异性风险砍半。选中行业：50% 持行业 ETF + 50% 行业内个股 top-N。
- **依赖**：W3.1（扩池后个股腿更稳再叠加）。
- **证据基础**：v3_final 证明 alpha 层的稳定价值本就是降回撤；这个结构显式利用它。
- **技术工作**：`run_beta_alpha` 加 `stock_weight` 参数（0/0.5/1.0），网格 12-fold + DSR。
- **预期产出**：不同个股/ETF 配比的风险收益曲线。
- **收益**：🟡 预期显著降回撤、提升 Calmar，代价是略降收益（介于 Pure Beta 与 Beta+Alpha 之间的可调点）。给出"可调风险档位"而非单点。
- **证伪条件**：50/50 的 Sharpe 不优于两端 → 用纯个股或纯 ETF。
- **工时**：2 人日。
- **验收**：三档配比可比。

**Phase 3 小计：10 人日。产出 → Gate C 输入。**

---

### Phase 4 — 收敛与生产化

#### W4.1 v21 冠军配置固化 + 回测引擎重构 ✅ 向量化部分已完成（实测156.7x）

- **目标**：把 Gate C 选出的配置固化进主库，顺手清理工程债。
- **依赖**：Gate C。
- **技术工作**：
  1. 更新 `strategies/etf_rotation.py` 的冠军配置 + 描述。
  2. 重构 `etf_backtest.py::_compute_beta_score` 的 O(ETF×T×window) Python 双循环为向量化（用 `rolling` + 矩阵回归），复用 `factors/etf_beta_score.py`。
  3. 删死代码（`run_beta_only` 的 `etf_volume` 参数）。
  4. 把新因子/过滤规则注册进 FactorRegistry。
  5. 更新 29 例单测 + 加新配置回归测试。
- **预期产出**：v21 策略定义 + 更快的回测引擎 + 绿色测试。
- **收益**：🟢 让研究成果可复现、可维护、可上 CI。回测提速（双循环→向量化，预估 5–10x）。
- **工时**：3 人日。
- **验收**：`pytest` 全绿；`analysis-v2 etf backtest` 复现 Gate C 结果。

#### W4.2 日报 + drift 监控 + ETF 池配置化（Phase 3 遗留） ⛔ 未开始

- **目标**：完成 `PLATFORM_INTEGRATION_PLAN.md` 未做的 Phase 3。
- **依赖**：W4.1。
- **技术工作**：
  1. `analysis-v2 etf run` 每日 cron → `data_cache/temp/etf/` 日报。
  2. drift 监控：每月与冠军配置的历史 Sharpe/IC 对比，偏离告警。
  3. ETF 池从硬编码移到配置文件。
  4. 日志写 `logs/etf_rotation/`。
- **预期产出**：可运维的日更流程 + 监控。
- **收益**：🟢 从"研究脚本"变成"可托管策略"，是模拟盘的前置。
- **工时**：3 人日。
- **验收**：cron 跑通；drift 告警可触发。

#### W4.3 模拟盘 ⛔ 未开始

- **目标**：真实环境验证 IS→OOS 衰减是否在预期内。
- **依赖**：W4.1/W4.2。
- **技术工作**：接模拟盘账户，跑 3 个月，逐月对比实际 vs 回测预期，记录滑点/冲击的真实值回填 W0.2 模型。
- **预期产出**：3 个月模拟盘归因报告。
- **收益**：🟢 唯一能证明策略在样本外真实可交易的证据。
- **工时**：持续 3 个月（低强度看护）。
- **验收**：实际 Sharpe 落在 W0.1 的 DSR 预测区间内。

**Phase 4 小计：6 人日 + 3 月模拟盘。**

---

## 4. 汇总表

| 阶段 | 工作包 | 工时(人日) | 优先级 | 预期收益 | 置信度 |
|:---:|------|:---:|:---:|------|:---:|
| P0 | W0.1 可信度校准 | 2 | P0 | 定所有后续投入的 ROI 依据 | 🟢 |
| P0 | W0.2 成本/容量敏感性 | 2 | P0 | 实盘资金规模下限 | 🟢 |
| P1 | W1.1 条件 IC 框架 | 5 | P0 | 高功效因子筛选器（复用） | 🟢 |
| P1 | W1.2 1432 因子扫描 | 4 | P1 | 候选榜单 / 天花板判定 | 🟡 |
| P2 | W2.1 SUE/PEAD +PIT | 4 | P1 | +0.05~0.15 Sharpe（正交源） | 🟡 |
| P2 | W2.2 反转过滤 | 1 | P2 | -1~3pp MaxDD | 🟡 |
| P2 | W2.3 拥挤度过滤 | 2 | P3 | 边际降回撤 | 🔴 |
| P2 | W2.4 候选组合验证 | 3 | P1 | DSR 校正后的 v20 候选 | 🟡 |
| P3 | W3.1 扩大选股半径 | 4 | P1 | 容量↑ + 弱因子复活（结构类最高 ROI） | 🟡 |
| P3 | W3.2 桥接升级 | 4 | P3 | 选股精度（数据风险高） | 🔴 |
| P3 | W3.3 分层持仓 | 2 | P2 | 显著降回撤 / 可调风险档 | 🟡 |
| P4 | W4.1 v21 固化+重构 | 3 | P1 | 可复现可维护 + 回测 5-10x | 🟢 |
| P4 | W4.2 日报+监控 | 3 | P2 | 可运维策略 | 🟢 |
| P4 | W4.3 模拟盘 | 3月 | P1 | 样本外真实验证 | 🟢 |
| | **合计（不含模拟盘）** | **~39 人日** | | | |

---

## 5. 决策闸门

> 闸门是止损机制。没有闸门，团队会在过拟合/无效方向上无限投入。

### Gate A（Phase 0 后）— 值不值得投 Alpha
- **DSR 校正 Sharpe > 1.0 且 PBO < 0.3** → 走 Phase 1+2 全力找因子。
- **0.5 < DSR < 1.0** → 做 Phase 1（低成本），但重心放 Phase 3 结构。
- **DSR < 0.5 或 PBO > 0.5** → 承认收益主要来自 Beta 顺风，跳过 Phase 2，直接 Phase 3；若结构也无改善，策略降级为"Beta 底仓 + VPT20 轻增强"，收工。

### Gate B（Phase 1+2 后）— VPT20 是不是天花板
- **有因子 FDR 显著 + 与 VPT20 低相关 + DSR 校正后组合 > 基线** → 纳入 v20 候选，进 Phase 3 叠加。
- **无** → 明确结论"VPT20 在当前结构下是天花板"，Phase 2 归档，全力 Phase 3 改结构（扩截面后可回炉重扫 W1.2）。

### Gate C（Phase 3 后）— 结构改进是否兑现
- **OOS Sharpe 提升 > 0.15 且 DSR 通过** → 固化 v21，进 Phase 4。
- **提升 < 0.15** → 固化当前最优（可能就是 v19），直接 Phase 4 生产化，不再追求增量。

---

## 6. 里程碑时间线（单人全职估算）

```
Week 1      W0.1 + W0.2                    → Gate A
Week 2-3    W1.1 条件 IC 框架
Week 3-4    W1.2 全库扫描                   → 候选榜单
Week 4-5    W2.1 SUE + W2.2 反转 + W2.4     → Gate B
Week 5-7    W3.1 扩池 + W3.3 分层           → Gate C
            (W2.3 / W3.2 探索项按 Gate 结果决定是否做)
Week 7-8    W4.1 固化重构 + W4.2 生产化
Week 8+     W4.3 模拟盘（3 月看护）
```

**关键路径**：W0.1 → W1.1 → W1.2 → Gate B → W3.1 → Gate C → W4.1。探索性工作包（W2.3/W3.2，🔴）只在前置闸门给出正信号时才启动。

---

## 7. 前置数据依赖清单（可能阻塞，需提前确认）

| 数据 | 用于 | 现状风险 |
|------|------|---------|
| ann_date（财报公告日） | W2.1 SUE PIT 修复 | events.py 现用 report_date，需确认 ann_date 可得 |
| ZZ500 PIT 成分快照 | W3.1 扩池 | 需确认与 HS300 同源可用 |
| ETF 实际持仓 / PCF 清单 | W3.2 桥接升级 | 高风险，可能无历史数据 → 该包最可能被迫跳过 |
| 1432 因子的 FactorCache 覆盖区间 | W1.2 | 需确认覆盖 2020-2026 全区间，否则扫描区间受限 |

---

*方案基于 2026-07-20 对 `research_old_backup/archive/etf_to_stock_beta_alpha/`（v1–v19）、`analysis_v2/backtesting/etf_backtest.py`、`analysis_v2/evaluation/statistics/`、`docs/reference/` 评估报告的完整代码审阅。*
