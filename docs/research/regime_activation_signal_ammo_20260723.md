# 调研方案：宏观/Regime 信号 → Gate/Activation 弹药化

> **状态**: 待启动 | **类别**: 调研方案 | **创建**: 2026-07-23
> **上游证据**: `docs/research/factor_dedup_25_champions_20260722.md`（981 因子 → ENB 25.2）
> **消费方（未来）**: `short-alpha-admission` 的 `regime_check` research 通道 / activation policy
> **边界**: 本方案全部工作在 analysis_v2 内完成，**不修改 short-alpha-admission 仓库**；
> 产物是冻结的信号定义 + 评估证据 + 系数 artifact，何时/是否交付由准入侧另行决定。

---

## 0. 一句话目标

把 analysis_v2 已有的市场级/宏观时序信号（gold_ts_momentum、shibor_ts_momentum、
市场宽度、行业拥挤等）按 **gate 评审口径**（而非选股 IC 口径）重新评估、冻结版本，
形成一批"不占策略名额、不烧选股 lockbox"的 activation 弹药；同时补齐 Cascade
LR 的真实冻结系数 artifact。

## 1. 为什么值得做

1. 因子去重报告显示，25 个独立 alpha 代表里有多个**根本不是个股截面信号**，
   而是宏观时序信号（`gold_ts_momentum` IC -0.121/IR -3.20，`shibor_ts_momentum`
   同族），它们 coverage 低（~17%）被 P2 闸拦下——用选股口径评估它们本来就是
   用错了尺子。正确的用途是市场级 gate/择时。
2. 准入侧的 activation policy 目前仍是 holdout candidate（`forward_holdout_v1`），
   Cascade 因缺真实系数处于 fail-closed ARCHIVED——gate 弹药是当前准入系统
   最稀缺的输入，而策略弹药已经过剩（104 个注册项）。
3. Gate 信号作用于**已有策略的启停**，不新增试验家族，不消耗选股 lockbox；
   但 gate 自身有独立的过拟合风险（准入侧风险清单第 3 位），所以必须按
   gate 专用口径评审。

## 2. 候选信号清单

| 信号 | 现有位置 | 数据依赖 | 备注 |
|---|---|---|---|
| `gold_ts_momentum` | `factors/cross_asset_momentum.py` | 黄金价格序列 | 避险传导，champion #1 |
| `shibor_ts_momentum` | `factors/cross_asset_momentum.py` | SHIBOR | 利率传导，champion #6 |
| `cross_asset_composite` | 同上（gold/oil/bond/fx/shibor 五合一） | 多资产 | 等权 z-score 合成 |
| 市场宽度（新高-新低 / 上涨占比） | `signals/` 部分已有；需整理 | 全 A 日线 | 准入侧 `market_regime_signals.py` 已有姊妹实现，本侧独立整理，不跨仓 import |
| 行业拥挤度 | `scoring/`（拥挤度评分） | 行业成交/换手 | 已有模块，需转成日频时序信号 |
| 涨跌停家数 / 连板高度 | 日线+涨跌停标签 | 已有 | 情绪温度计，服务打板类 gate |

**明确排除**：任何需要拟合个股截面的信号——那是策略，不是 gate。

## 3. 评估口径（关键：不是 IC，是 gate 评审表）

对每个信号，先验冻结 on/off 规则（阈值必须有经济逻辑，禁止网格搜索阈值），
然后对一组**代理进攻组合**（见 §4）输出 gate 评审表：

| 指标 | 说明 |
|---|---|
| `gate_on_days` / `gate_off_days` | 打开/关闭天数（打开日过少的直接淘汰） |
| `on_return` / `off_return` / `on_minus_off` | gate 区分度 |
| `hit_rate` / `false_positive_rate` / `false_negative_rate` | 错误率 |
| `yearly_on_minus_off` | 分年稳定性（单一年份有效 = 淘汰） |

这套字段与准入侧 §10 gate 评审表同构，未来交付时证据可直接对表。

## 4. 代理组合（避免跨仓依赖）

不读取 short-alpha 的 PnL。在 analysis_v2 内构造 3 个代理进攻组合作为 gate 的
作用对象：

1. csi1000 等权（微盘 beta 代理）；
2. 高波动 decile 组合（进攻风格代理）；
3. 短反转 Top 组合（用 `clo_5d_60d` 族代表，短周期策略代理）。

gate 若在三个代理上方向一致、分年稳定，才算通过。

## 5. Cascade 真实系数（独立子任务）

准入侧 `config/regime/cascade_lr_v1.json` 是全零 PLACEHOLDER，加载器要求
`feature_order` + 系数哈希双重校验、`status: FROZEN` 才放行。本侧任务：

1. 用 analysis_v2 的训练数据复现 12 特征 LogisticRegression（注意准入侧已声明
   两处特征替换：CSI1000 代替 CSI300、`atr_ratio` 用短/长波动率比值代理——
   训练必须按**替换后**的特征口径做，否则系数与线上特征不匹配）；
2. 产出冻结 JSON artifact：系数、feature_order、训练窗口、数据指纹（sha256）、
   AUC（来源自报 0.82，偏差需可解释）；
3. artifact 落盘 `data_cache/calibration/`，**不写入 short-alpha 仓库**。

## 6. 阶段与 Kill 条件

```text
P0 数据健康盘点（1 天）
    每个信号的序列长度、缺口、known_at；<300 个有效观测 → 直接淘汰
P1 信号定义冻结（1 天）
    on/off 规则 + 经济逻辑一句话；写不出经济逻辑的 → 淘汰
P2 gate 评审表（2-3 天）
    §3 口径 × §4 三个代理组合；单一年份有效 / 三代理方向打架 → 淘汰
P3 Cascade 系数训练与冻结（2-3 天，可并行）
    复算 AUC 与 0.82 偏差不可解释 → 标记 BLOCKED，不出 artifact
```

**Kill 总则**：本方案预期从 6 个候选里活下来 2-4 个；全灭也是合格产出
（结论"现有宏观信号不构成可用 gate"同样有价值）。

## 7. 产出

1. `data_cache/temp/evaluation/regime_gate_ammo/` 下逐信号 gate 评审表；
2. 冻结信号定义文档（版本号 + 阈值 + 经济逻辑）；
3. Cascade 冻结系数 artifact（若 P3 通过）；
4. 一份结论：哪些信号够格进入准入侧 research 通道观察、哪些淘汰、为什么。

## 8. 诚实声明

1. gate 阈值一旦看过评估结果再改，就必须换版本号重评——gate 过拟合正是
   准入侧列的第 3 大风险，本方案自己不能犯；
2. 代理组合 ≠ 真实策略 PnL；通过本评估只等于"够格进 research 通道观察"，
   不等于 approved policy；
3. 黄金/SHIBOR 等序列的 known_at（当日可知还是次日可知）在 P0 必须逐一核实，
   宏观数据的发布延迟是这类信号最常见的 PIT 陷阱。
