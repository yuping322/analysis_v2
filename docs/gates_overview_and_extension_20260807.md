# 因子评估 Gate 系统概览与扩展方向

> 日期：2026-08-07
> 范围：`analysis_v2/evaluation/gates/` 的 15 个可插拔评估门 + 未来可扩展维度
> 读者：了解因子评估管道的人 / 需要为因子新增检验项的人

---

## 1. 什么是 Gate

`Gate` 是一道**"检验这个因子能不能靠它赚钱"的关卡**。因子像某种"选股配方"，这 15 道门从不同角度检验这个配方靠不靠谱。

它们在 `Gate` ABC 基础上实现，加载时通过 `register_gate()` 自动注册到 `GateRegistry`。配置来自 `protocol/v1.yaml`，可用 `GateRegistry.instantiate_all(config)` 批量实例化（单个构造失败只记录 ERROR 不阻断管道）。

### 关键约定（见 `base.py`）

| 属性 | 取值 | 含义 |
|------|------|------|
| `scope` | `factor` / `batch` | `factor` 在单因子管道内跑；`batch` 只能在多因子上下文跑（如 FDR） |
| `severity` | `blocking` / `advisory` | `blocking` 失败→证书直接 FAIL；`advisory` 失败→只降到 WEAK，不单独判死 |

---

## 2. 15 个 Gate 说明

### 2.1 按 scope 分组

**scope=factor（单因子管道内运行）**

| # | Gate | severity | 通俗解释 | 技术要点 |
|---|------|----------|----------|----------|
| 1 | `quality_gate` | blocking | 食材新不新鲜 | 封装 `QualityGate`+`FactorScorer`，查覆盖度/NaN/异常值 → IC/IR/分组价差 → 打综合分（PASSED/WARNING/FAILED，WARNING 仅降 WEAK） |
| 2 | `oos` | blocking | 用没见过的时间段考一次 | Purged walk-forward（train/test/embargo，带 purge 防泄露）；输出 OOS Sharpe、IS→OOS 衰减率、rank IC、方向一致性 |
| 3 | `dsr` | blocking | 试了很多次，是否矮子里拔将军 | Deflated Sharpe Ratio，用账本 `Ledger` 真实提交/扫描次数 N 做多重检验校正；N 越大要求越高 |
| 4 | `pbo` | blocking | 换随机时间段还能成立吗 | López de Prado bootstrap：反复随机切 IS/OOS，统计 OOS 排名落入 IS 最优区间的概率，PBO<0.5 通过 |
| 5 | `neutralized_ic` | blocking | 是否蹭了大盘/行业 | 剥离 `log_market_cap`+`sw_industry_l1` 后 IC≥0.015；行业/市值面板从 ctx.cache 读，缺失时如实降级为原始 IC 并标注 `neutralized=False` |
| 6 | `regime` | advisory | 牛熊震荡都表现吗 | 按 252 日滚动收益（>15% 牛 / <-10% 熊 / 震荡）和滚动波动率拆场景，≥2 种 regime IC 为正才 PASS |
| 7 | `calendar` | advisory | 是否特定日子才灵 | 检测月末/月初/发薪日/财报季(4/8/10月)/期权到期日 5+ 日历事件的 IC 与平时差异（t 检验，\|t\|>1.96） |
| 8 | `cross_pool` | advisory | 换股票池还灵吗 | csi500/1000/2000/hs300 分别求 IC，要求 ≥2 池有效、符号一致 ≥75%、池间 rank 相关 >0.5 |
| 9 | `cross_asset` | advisory | 其他资产有数据吗 | 仅检查 stock/etf 的本地缓存是否存在/规模（转债、股指期货暂无管道）；**不算因子**，只查数据可得性 |
| 10 | `wq` | advisory | 外部专业平台认吗 | WQ Brain 桥接：`off`(默认跳过)/`mock`(废弃，随机掺)/`live`(HTTP 调真实 API) |
| 11 | `calibration` | advisory | 换到 Cloud 还一样吗 | 本地 IC 经线性映射(slope/intercept)预测 Cloud IC≥0.015，并查快照是否过期/漂移(>30 天 stale)。无快照时诚实回退默认並标 `calibrator_found=False` |
| 12 | `cost` | advisory | 扣手续费滑点后还能赚吗 | 多空价差收益当信号，按协议成本(佣金 2.5bp+印花税 5bp+首档滑点)扣费，要求净 Sharpe>0 且 alpha 存活 |
| 13 | `adversarial` | advisory | 故意搞坏还能扛吗 | 封装 `AdversarialValidator`（扰动/时间平移/子样本破坏等），得分 ≥60 通过 |
| 14 | `anti_overfit` | advisory | 多方面怀疑过拟合 | 封装 `AntiOverfitDetector`（DSR 之外的多维度过拟合统计电池），得分 ≥60 通过 |

**scope=batch（不在单因子管道运行）**

| # | Gate | severity | 通俗解释 | 技术要点 |
|---|------|----------|----------|----------|
| 15 | `fdr` | blocking | 一批测太多，显著性要打折 | 单因子管道恒 SKIPPED；由 `UnifiedEvaluator.evaluate_batch()` 对一批因子的 IC 显著性 p 值做 Benjamini-Hochberg/Yekutieli 校正并回填。历史曾误把单因子面板的"股票列"当"因子"喂校正，故强制批级 |

### 2.2 一句话记忆

- 先看质量（1）
- 是不是过拟合（3 / 4 / 14）
- 剥掉噪声因素（5）
- 换时间/regime/池/日历都稳不稳（2 / 6 / 7 / 8）
- 扣掉成本（12）
- 扛得住捣乱（13）
- 批量测时矫正（15）
- 外部确认数据有没有（9 / 10 / 11）

---

## 3. 可扩展方向

分为"该补 / 可补 / 性价比低"三档，并标注参考现成设施（`Ledger`、`cost_adjustment`、`FactorCache`、`FactorRegistry`、`protocol/v1.yaml` 等）。

### 3.1 因子本身质量与稳定性（低成本，建议优先）

| 方向 | 建议 Gate 名 | 说明 | 复用设施 |
|------|-------------|------|----------|
| 换手率/持仓稳定性 | `turnover` | 现有 cost 只扣"单次"成本，未算阈值面剧烈翻仓的换手摩擦；测组合在调仓期平均换手率，过高则标弱 | `cost_adjustment` |
| ID 衰减曲线 | `decay` | 5/10/20/40 天 horizon 的 IC 变化，判别因子的短波高频 vs 估值长周期属性 | IC 计算现有可用 |
| 分组收益单调性 | `monotonicity` | 现有只有 top−bottom 价差，未查 Q1..Q5 是否单调；单调性差说明信号只在极端组有效 | 现有 group_analysis |
| 因子分布/平稳性 | `stationarity` | 检查因子 z-score/rank 分布随时间的均值漂移/尖峰，防数值尺度变化导致方向误读 | 现有因子面板 |

### 3.2 相关性 / 冗余（复用 FactorRegistry，低成本高价值）

| 方向 | Gate 名 | 说明 |
|------|---------|------|
| 与已有因子相关性 | `redundancy` | 对比种子与库里主力因子的 rank 相关性，过高标 REDUNDANT，避免 "新因子=旧因子换个壳" |
| 风格暴露分解 | `style_exposure` | 在 neutralized_ic 基础上扩展为完整 Barra 风格暴露（动量/价值/规模/波动率四库），不止剥离市值+行业 |

### 3.3 交易可行性 / 现实性（低成本高价值）

| 方向 | Gate 名 | 说明 |
|------|---------|------|
| 融券/可空性 | `short_feasibility` | 多空评分假设能卖空，但 A 股很多票不可融；补"只做多头净收益是否仍为正" |
| 流动性/容量 | `liquidity` | 高收益因子集中在低流动小微股则实盘吃进不去；按成交额分位加成本计提 |
| 调仓频率×成本 | （并入 cost） | 把 horizon/调仓频率与成本模型联动，越高频 cost 越重 |

### 3.4 数据与偏差防护（低成本强收益）

| 方向 | Gate 名 | 说明 |
|------|---------|------|
| 前视/点时序（PIT）污染 | `lookahead` | 检查因子计算是否用了未来数据（如在 fund 用次日 close）、因子值是否随历史重算漂移；PIT 污染是"曲线完美"的最大来源 |
| 时间索引对齐一致性 | `index_alignment` | 核对因子时间索引与行情索引对齐是否完整 |

### 3.5 统计严谨性深化（中成本）

| 方向 | Gate 名 | 说明 |
|------|---------|------|
| 条件 / 择时 IC | `conditional_ic` | 在 regime 之外判断因子收益是否依赖市场状态/量价条件，识别"只在放量日有效"的择时价值 |
| 滚动 ICIR 置信带 | `icir_confidence` | 在 IC 均值外给置信区间，判断 5% IC 是稳定值还是均值噪声 |

### 3.6 系统性集成（跨因子，成本较高）

| 方向 | Gate 名 | 说明 |
|------|---------|------|
| 组合边际贡献归因 | `marginal_contribution` | 在组合背景下看因子与其它因子叠加后的边际贡献正负（v21 复合曾翻车，值得留一道） |

### 3.7 建议取舍

- **低成本+高价值、值得先做**：`turnover`（换手率）、`redundancy`（相关性去重）、`lookahead`（前视偏差）、`short_feasibility`（融券可行性）。
- **中成本、看研究需要**：`monotonicity`（分组单调）、`liquidity`（流动性/容量）。
- **性价比相对低**：`marginal_contribution` 需组合回测基建，加入成本高。

---

## 4. 新增一个 Gate 的标准流程

照 `base.py` + `protocol/v1.yaml` 的模式：

1. 新建 `analysis_v2/evaluation/gates/<name>_gate.py`
2. 子类化 `Gate`，设 `scope`/`severity`，实现 `name` 与 `evaluate(ctx) -> GateResult`
3. 在 `gates/__init__.py` 用 `register_gate()` 注册 + 加进 `__all__`
4. 阈值从 `protocol/v1.yaml` 读取（参考 `dsr_gate.py::_protocol_dsr_threshold()` 的模式）
5. 数据不足/异常时：`blocking` 门勿伪造 PASS，应返回 `SKIPPED`/`ERROR` 并如实标注（参考 `calibration_gate` 的 `calibrator_found=False`、`neutralized_ic_gate` 的 `neutralized=False`）
6. 加一条单元测试 + `pytest -v` 回归