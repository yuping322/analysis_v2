# QuantGPT 调研线条全面对比文档

> 生成时间: 2026-07-19
> 范围: 当前仓库(QuantGPT 工作树 + jqtest 生产对照)所有调研线
> 数据来源: CLAUDE.md / FACTOR_OVERVIEW.md / FACTOR_LANDSCAPE_SUMMARY.md /
>   docs/ALPHA_FACTORY_V3/V4/UNIFIED_ALPHA_FACTORY/SMART_PIPELINE_DESIGN/
>   RESEARCH_LOOP_ALPHAGRAPH/WQ_POOL_GUIDE/FACTOR_REVIEW_v8_STRATEGY/
>   STRATEGY_COMPARISON_AND_ESTIMATE/EVALUATION_vs_JQ/FACTOR_CLEANUP_20260702/
>   PRODUCTION_AUDIT_REPORT；DB 状态: alpha_zoo_real_alt_v2 /
>   alpha_zoo_real_mcts_v2 / alpha_zoo_real_smart_v4 / north_flow_smart /
>   north_flow_v2；回测: output/backtest_v8_final* 与 v60_comprehensive
>
> 本文档把仓库内"调研线条"分成三层组织：**因子挖掘路线**(产出因子) ->
> **搜索范式 / 流水线能力线**(产出挖掘能力) -> **策略 / 组合 / 生产层**
> (把因子变成产品)。每条线在末尾的总表中按"进展 / 逻辑 / 收益 /
> 值得实盘"四列并排比较。

---

## 0. 一页结论(TL;DR)

- 真正能上实盘的只有 **2 个 S 级单因子**(`money_flow_20`、`atr_6_inv`)，
  外加 1 个真实数据正 IC 的 `pb_pure`(A+，缺 OOS) 作为正交增强。
  其余 A/B/C/D 级全部需要继续验证或仅供组合稀释。
- 几条挖掘路线成果悬殊：**因子簇分析 + 文档化(A 级 10 个)** 是唯一
  跑出 OOS 三年正 SR 的成体系产出；**MCTS** 16 个 IS 强但卡在"csi500
  只匹配 5 只" 池问题；**另类因子 Alt** 在真数据下只有 `pb_pure`
  1 条经得起宽覆盖验证；**北向 proxy / 可微搜索 / 学术** 总产出诚实但
  基本不可直接投产。
- 流水线层面：**Smart Pipeline (P0-P6)** 是事实主线，三路 run 已落 85 条
  真实因子录入；**Research Loop + AlphaGraph / Stable Pipeline v10/v11 /
  sector_rotation** 等是设计稿或在跑但未稳定收益落地。
- 生产层现实反向紧张：`PRODUCTION_AUDIT_REPORT.md` 自列为 **4 个 P0 级
  缺陷未消化** —— OOS 报告 14/18 个基本面因子 FAIL、生产与 AlphaZoo 完全
  脱钩、RC 风控回撤按截面算而非时序、PIT_PENDING 标签全处不可用态。
- 真实回测：`backtest_v8_final_20260611_061621`(4 池)实跑 Sharpe
  0.10-0.45、总回报 1.5%-17.7%；与 jqtest 3 年最佳 `b_group_fundamental`
  (11.31%/Sharpe0.39) sits 同一量级，**无显著优势**。所有 v13 Prime
  "16-22% 年化" 都是基于 OOS SR * 0.4 的折算预测，**未在真实回测兑现**。

---

## 1. 第一层 - 因子挖掘路线(6 条主线)

### 1.1 路线① 学术因子验证

- 来源: `output/comprehensive_final_report.md`、43 策略 CSI500 / 2005-2026。
- 逻辑: 复现海外 101 / 异象文献，到 A 股做风格修正后跑 OOS。
- 产出: 18 通过 / 14 失败 / 11 待外部。通过 18 条 Sharpe 0.19-0.76。
- 真实 A 股差异: 短期反转 IC=+0.020 偏弱、动量反而为正、小市值 / 价值
  2017 年后失效；残差动量 / 对抗 Beta 在 A 股优于原文。
- 信任级: **D**。仅 IS / 学术参考，所有"通过"未进组合投产。
- 缺陷: 失败簇 509 条中 18 个负 SR 簇直接污染 AlphaZoo 历史记录。
- 值得实盘: 否(仅做参考方向)。
- 下一步: 18 条通过里挑出残差动量 / 对抗 Beta / 配对交易 / 卖空兴趣
  反向 4 项做 csi500 OOS walk-forward。

### 1.2 路线② 因子簇分析 (2135 -> 10)

- 来源: `output/USABLE_FACTORS_REPORT.md`、CSI500 面板 2135 因子 -> 筛前
  10。全部真实量价，IS 2024 -> OOS 2025 / 2026 三年 walk-forward。
- 产出: **10 个 A 级**(唯一成体系 OOS 三年正 SR)，是当前唯一可投产池。
- 数值(见下表):

| 因子 | OOS均SR | 2026 H1 | 衰减 | 风格 |
|---|:-:|:-:|:-:|---|
| money_flow_20 | +2.23 | +1.48 | 0% | 主力净流入(最强) |
| atr_6_inv | +1.41 | +1.23 | 2% | 低波稳健(最稳) |
| davol_10 | +1.10 | +0.05 | 11% | 量价波动(2026 平) |
| vosc / davol_20 / residual_vol / ar / ret_3m / skewness_20d / rank_1m | 0.36-0.92 | 全部弱负 | 0-35% | 2026 H1 集体转弱 |

- 信任级: A 级 10 全部**已通过**；2 个 S 级(高配)；8 个 A 级(低配 /
  仅稀释)。
- 缺陷: 8 个 A 级 2026 H1 集体走负 —— 单纯"S + A 堆权重"的 v4 / v8
  策略在风格切换下表现会快速降级。
- 值得实盘: **是**，但**只能让 2 个 S 级扛主力，A 级最多 10-15% 权重做
  稀释**；高弹性先证再上权重。

### 1.3 路线③ 另类因子 Alt(A/B/C/D 700+)

- 来源: `output/alt_factor_final_report.md`、`alt_factors_smart_eval.json`；
  39 表达式定义见 `quantgpt/core/config/pipeline.py:317`；19 fix 变体。
- 逻辑: 用 lhb / esg / rzye / 龙虎榜 / 北向 / 分析师 / 回购 / 业绩快报
  等另类字段去做非量价正交。
- 真实评估(20:35 smart eval，csi1000 池): `pb_pure` 唯一宽覆盖且 IC=
  +0.0405 / IR=+0.268 / n=705。其余 lhb_stat_* / esg / forecast / rzye
  在 146-572 stocks 覆盖下 IC ~= 0，文档里的 SR 0.6-1.1 几乎全部是合成数据
  噪声。
- 信任级: **A+(pb_pure) / C(其余宽覆盖但 IC~=0) / 不可信(n=5 池)**。
- 阻塞已修: `_NO_REAL_DATA_FIELDS` 清理(trade_count / net_mf_amount /
  esg 代理 / P1.7 死开关均已落地，2026-07-01)。
- 值得实盘: `pb_pure` 作为正交低相关稀释因子可以小仓位(10-15%)辅助；
  其余全部待扩样本后再判。

### 1.4 路线④ 北向资金流 proxy(24 因子，7 组)

- 来源: `output/north_flow_mining_report.md`、`north_flow_proxy_seeds.json`
  / `north_flow_v2_factors.json`；DB: `north_flow_smart.db`(78 条，
  10 production)、`north_flow_v2.db`(56 条，7 emerging)。
- 逻辑: 483 只 x 23 日短窗，用 `net_mf_amount / 大单 / 融资 / 量价背离`
  等组做"聪明钱"代理。
- 数值: 组均 |IC| 0.025-0.061；Top5 是 A2 / D13 / D12 / A1 / G24，4 个在
  资金流+大单。
- 缺陷: **窗口仅 23 天**，统计上不够；`rzye_trend_20_gdhs` 等 6 条 IC<
  0.025 被永久排除。
- 值得实盘: 否(统计窗口太短，需 >=120 日再确认)。

### 1.5 路线⑤ 可微因子搜索 PoC(3 个新发现)

- 来源: `docs/DIFF_ALPHA_SEARCH.md` / `diff_alpha_poc/`；hs300 2024 IS only
- 逻辑: softmax 松弛算子 + sigmoid 连续窗口 + Rank IC Loss + Adam +
  argmax snap；让"窗口 N"与"算子选择"都可微。
- PoC 产出: 1 个新结构 `(volume/amount) - sign_power(open, volume)` IC=
  +0.082(纯截面量价非线性，**不在 101 Alphas**)，2 个基准。
- 信任级: D。仅 IS，没 OOS。
- 值得实盘: 否；唯一价值是**作为 DiffSearch 范式落地的证据**，单独 PoC
  因子不要拿去上线。

### 1.6 路线⑥ Pipeline MCTS + GA(47 种子 + 19 MCTS + 11 GA)

- 来源: `smart_pipeline.py:_phase2_5_research_seeds`；DB:
  `alpha_zoo_real_mcts_v2.db`(36 条，1 production) / `alpha_zoo_real_smart_v4.db`
  (28 条，1 production)。
- MCTS 16 条(close x volume 量价交互反向，`negate / decay_linear /
  zscore`)，真数据 IC=+0.013-+0.067，IS SR 0.07-1.97。Top3 SR >= 1.86。
- GA 7 条宽覆盖(n=971-1914)但 IC 集体为负(-0.07 to -0.05)，可反向
  使用；11 条 ga_search 整体 rank_ic=-0.012、win_rate=0.48，**含义很弱**
  全废。
- 缺陷: MCTS 在 csi500 池只匹配 5 只股票(池配置问题未解)，真实 IC
  不可信；GA 宽覆盖 IC 负向、"反向用"在市场风格切换时风险高。
- 值得实盘: 否(直接)；MCTS 16 条要先解决池匹配 -> 全量 OOS 才能判，
  GA 7 条只能作反向因子做对冲稀释。

---

## 2. 第二层 - 搜索范式 / 流水线能力线

归档于 `docs/ALPHA_FACTORY_V3.md` / `ALPHA_FACTORY_V4.md` /
`UNIFIED_ALPHA_FACTORY.md` / `SMART_PIPELINE_DESIGN.md` /
`RESEARCH_LOOP_ALPHAGRAPH.md` / `WQ_POOL_GUIDE.md`。

### 2.1 LLM Agent 语义搜索(quantgpt/iteration.py 系列)

- 状态: 已有(C1)。8 类定向变异 + 交叉 + meta_evolution，6 维 0-100
  评分(IC/IR/稳定/防过拟合/分组回测/云对齐)。
- 角色: 给方向、生成 Alpha Portrait、做诊断反思 —— Smart Pipeline 的
  P3.5 LLM Agent 阶段。
- 缺陷: 成本高($5-75/day)，搜索离散，缺全局视角；MCTS 循环内调 LLM 早期
  耗时严重。Smart Pipeline 后已把 LLM 调用压到 P1 / P3.5 / P6 三处，全量
  ~= $1。
- 值得继续维护: 是。

### 2.2 MCTS 结构搜索(alpha_engine)

- 状态: 已有(C2)。UCT + softmax 维度采样，5 维百分位排名，FSA 子树
  指纹去重。
- 角色: Smart Pipeline 的 P3。已经在路线⑥落地 19 个 MCTS 因子。
- 缺陷: 搜出来的因子结构受限 LLM Portrait 内的算子集合；csi500 池配置
  问题导致评估样本只有 5 只。

### 2.3 DiffSearch 可微参数精调

- 状态: 警告 迁移中(C3 已验证可微，未进 quantgpt/engine/diff_search/)。
- 能力: 连续松弛窗口 + 算子 -> 两阶段退火(Search 600-3000 + Harden 400)
  -> argmax snap。H2 假设 1000 iters ~= 2min。
- 缺陷: 仅 PoC；只对 PoC 1 个因子有真实产出；算子必须可微，易陷入局部
  最优。
- 值得继续维护: 是，路径是把 diff_alpha_poc 接到 Smart Pipeline 的 P5
  DiffSearch 子阶段(v4 设计已规划)。

### 2.4 GA 群体搜索(ga_adapter.py / ga_signflip.py)

- 状态: 已有(C4)。DEAP 遗传编程，复合 fitness(IC_IR / IC / 正比率 /
  复杂度)，IC>0.7 去重；Walk-forward + RobustGenetic + FDR 防过拟合。
- 角色: Smart Pipeline 的 P4。已产出 7 个宽覆盖反向因子。
- 缺陷: 字符串级 crossover 知语义不足(最早路线⑥的 GA 表现弱)；需要
  LLM 提示 + 高 yield 模板 12 条做引导。

### 2.5 Smart Pipeline(统一管线，quantgpt/pipeline/smart_pipeline.py)

- 状态: **主线**，7 阶段 P0-P6(P0 KB 加载 -> P1 主题 -> P2 表达式生成
  -> P2.5 research seeds -> P3 MCTS -> P3.5 LLM Agent -> P4 GA -> P5 DiffSearch
  -> P6 验证 + KB 回写)。
- 进展: 2026-07-01 三路 run 已全部跑通，85 条因子写入真实 DB：
  `--mode alt` 21 条 / `--mode alt + MCTS` 36 条 / `--mode smart` 28 条。
- 关键产物: `alpha_zoo_real_*.db` 三库总计 85 条；`pb_pure` 在 705x1546
  宽覆盖下确认。
- 缺陷: P0 bootstrap GA 在 csi1000/csi500 都 0 passable；L0_IR_MIN=
  0.10 + alt 字段 fallback 噪声仍偏高；smart mode 与 P1.7 alt batch 早期
  有死开关问题(已修)；`smart_strict_phase_health` 2026-06-06 默认翻
  为 True 会硬 exit，老脚本要用 `--no-smart-strict-phase-health`。

### 2.6 Research Loop + AlphaGraph("越下越聪明"研究闭环)

- 状态: 设计稿 v3.0(C4-C9 一堆提议 + MVP 4 step 约 7h)；`docs/knowledge/
  rules / findings / failures` 50+ 条已落地。
- 逻辑: 双回路 - 热回路(记录->注入) + 冷回路(反思->精炼)；三大精炼
  机制：对比对预计算 / Self-Critique Shield / LLM 经验反思引擎；
  ExperienceReplayBuffer 跨种子成功案例注入。
- 收益(验证假设): 文献 CL+SI 比 SI-only +3.8pp；PORTRAIT_SYSTEM_PROMPT
  通用知识层追加 `{replay_exemplars}`。
- 缺陷: 单独 DB `ger.db` 与 Zoo 隔离设计稿未落地；verification_status 硬
  验证锚定未做实测。
- 值得实盘: 否(设计阶段)，但 MVP step M4 可先验证 replay buffer
  真实增益。

### 2.7 WQ 跨池验证(v1 -> v3)

- 来源: `docs/WQ_POOL_GUIDE.md`。WQ BRAIN 多空模拟体系。
- 核心数字: A 级因子 RankIC 均值 0.1411、Sharpe 均值 3.41，但 WQ v1
  0/59 通过；v2 加 sign-flip + 21d 后 4/46；v3 跨池后 **24/46 (52%)**
  通过。
- 启示: **跨池效果巨大**，但当前 A 级 10 因子的 WQ 通过率不可假设为高，
  必须每条都验。
- 缺陷: v3 通过率 52% 说明"哪怕 OOS 三年都过 A，在 WQ 多空口径里仍有近
  一半会失效" —— 这是投产最大的语义鸿沟。值得实盘因子不能只靠 RankIC。

### 2.8 Stable Pipeline v10 / v11 / 跨池 / 多周期

- 来源: `strategies/run_stable_pipeline.py` / `run_smart_pipeline.py`，
  stable_pipeline_config / stable_s1-s3 / cross_pool / multi_horizon。
- 状态: 命名已存在，YAML 实际不在工作树(git 历史中存在)；`CLAUDE.md`
  没有 stable pipeline 专章。
- 含义: 把 Smart Pipeline 候选做跨池 / 多 horizon 收敛，命名"稳定"，
  对应预期是把 28 -> 24 一直筛下去。
- 值得实盘: 不可判(工作树没东西)，需确认资产是否被误删或从未落地。

### 2.9 sector_rotation / regime_adaptive / tech_breakout / oos_v4-v7

- 来源: `strategies/sector_rotation/`(rotation_engine / sector_backtest /
  sector_config)、`production/portfolio_backtest.py` / `regime_switcher.py`
  / `qgrid/.../regime_atlas.py`。
- 逻辑: SW6 六板块 VP 选股 + CSRC8 旋转，把 Alpha/Beta 双层与板块轮动结合。
- 收益(来自 `STRATEGY_COMPARISON_AND_ESTIMATE.md` 的 jqtest 历史):
  `fusion_event_v8_sw6` 13.20% 年化 / Sharpe 0.34 / MDD -49.82%；单论
  收益还行但回撤 50% 量级，做实盘风险极高。
- 缺陷: 板块轮动引擎与 WQ 跨池校验没打通；regime_atlas 在 qgrid 重复实
  现(`qgrid/core/regime.py` + `quantgpt/core/regime.py` 两份)。
- 值得实盘: 谨慎；要在 SW6 板块内部做高 Sharpe 的低波 v8/v13，而不是直接
  发 `fusion_event_v8`。

### 2.10 商业因子数据接入 (Commercial Factors Integration)

- 来源: `docs/COMMERCIAL_FACTORS_INTEGRATION.md` (设计稿 v1.0, 2026-05-27)
- 逻辑: 用 analysis_v2 的 `data_cache/ml_data/factors_all/` 下 271 个预计算
  因子列(基本面 / 技术指标 / Barra 风格 / 波动率等)，按天拆分 CSV (2024
  242 / 2025 243 / 2026 90 个文件)，把 LLM prompt 仅生 6 字段
  (close/volume/open/vwap/high/low) 排列组合的局面扩到 271 维。
- 状态: 设计稿，未落地。当前 LLM prompt 内仍只生 6 字段组合。
- 缺陷: 271 列大部分是合成 / 历史回填的 Barra 风格因子，与本项目路线②
  的"真实量价筛 2135 -> 10" 是两套数据维度；接入成本是字段白名单 +
  FieldGuard + PIT 校验三件事，目前都没动。
- 值得实盘: 否(设计稿)；271 列里挑基本面 30-50 列与路线③ pb_pure 同源
 的人才值得进 FieldGuard。

### 2.11 Factor Governor v1.0 (因子治理与自适应集成)

- 来源: `docs/FACTOR_GOVERNOR_DESIGN.md` (设计稿 v1.0, 2026-05-29)
- 逻辑: 在 Unified Alpha Factory 之上的治理层，回答"什么因子在什么环境下
  长期有效 / 现在该用哪个 / 如何自动组合"，分 4 phase：
  Phase 1 Factor Regime Atlas(因子地貌图) -> Phase 2 Factor Momentum
  Selector -> Phase 3 Data Frontier Mining -> Phase 4 Adaptive Factor
  Ensemble。八层因子体系。
- 状态: 设计稿，未落地。`qgrid/.../regime_atlas.py` + `quantgpt/core/regime.py`
  + `quantgpt/services/regime.py` 三处零散实现，与设计稿的八层架构不对应。
- 缺陷: 设计稿里 Phase 1 Atlas 的"因子风格周期 / 衰减监控"与路线②已经发现
  的"8 个 A 级 2026 H1 集体走负" 是同一现象，但因为 Governor 没落地，目前
  这个发现只能进 `output/alt_factor_decay_monitor.md` 离线 monitor，没有自动
  切权机制。
- 值得实盘: 否(设计稿)；但 Phase 1 Atlas 的"因子风格周期"是对路线② A 级
  集体走弱最直接的 mitigation，应该优先落地而不是继续堆新挖掘线。

---

## 3. 第三层 - 策略 / 组合 / 生产层

### 3.1 QuantGPT v3 真实回测(JQ 实施)

- 来源: `STRATEGY_COMPARISON_AND_ESTIMATE.md` 1 年数据。
- 数据: `quantgpt_v3_real_csi1000` 年化 +24.38%(基准 +26.51%)，信任系数
  1 年；`quantgpt_v3_real_hs300` 3 年年化 +8.74% / Sharpe 0.34 / MDD
  -21.20%。
- 关键修复历史: v2 因为 `EMAC12` 方向 invert 错误，收益 -0.67%；修方向
  后 v3 = +24.38%。技术因子在 2025-07->2026-06 友好。
- 信任级: 中(1 年窗口；3 年窗口只 HS300 一段)。

### 3.2 jqtest 历史基准(外部对照)

- `b_group_fundamental` 3 年年化 **11.31%** / Sharpe **0.39** / MDD
  **-19.57%**(HS300，Sharpe 第一)。
- `fusion_event_v8_sw6` 3 年 13.20% / 0.34 / -49.82%(SW6，回撤极大)。
- `csi1000_lowvol_stable` 3 年 9.39% / 0.31 / -23.58%。
- 结论: **不是被超越的"老 baseline"**，是当前 v8 想达到的天花板。

### 3.3 final_alpha_portfolio_v7(生产 YAML)

- 来源: `strategies/final_alpha_portfolio_v7*.yaml`，3 个池子各一套。
- 配置: top-12 / top-6 品质因子从 `all_best_factors.json` 自动注入，权重按
  `Sharpe * rank_IC * (1 - 换手率惩罚)` 综合得分。
- 因子目前看到的构成: `zoo_26b51229`(S=10.00 / IC=0.1397 / TO 5.71%)，
  `zoo_a9eb78fb`(S=8.85) 等 —— 高度依赖 `current_ratio / bps / roe`
  基本面字段。
- 缺陷: 基本面字段在本地 parquet 中实际不存在(`provider.load_fundamental_data`
  返回全 NaN)，OOS 报告 `strict_oos_l2_fundamental` 14 个全部 FAIL ——
  v7 YAML 的核心因子可能就是在"不存在的信号"上跑的。

### 3.4 v8 / v13 Prime(设计稿，未真实回测)

- 来源: `docs/FACTOR_REVIEW_v8_STRATEGY.md` / `EVALUATION_vs_JQ.md`，v8 权重
  flow 40 / atr 30 / mcts 15 / pb 15；v13 Prime 加 EMAC12 + mcts_ensemble
  + residual_vol_inv 等 5 类因子，25 只等权、行业上限 4 只、月调仓。
- 收益: 全部是**预测**。v8 正常市场 15-22% / 弱市 8-15%；v13 Prime 基准
  **+16-22%** / Sharpe 0.65-0.85 / MDD -10-15%。折算基础是
  "因子 SR x 0.4 折成多头组合"，**未在 backtest_v8_final 真实兑现**。
- 实测参照: `backtest_v8_final_20260611_061621`(4 池，v8 真实回测)
  csi500 +8.21% / Sharpe 0.237 / MDD -28.03%；hs300 +17.72% / 0.448 /
  -15.67%；sz50 +1.52%；csi1000 +9.58% / -42.42%。
  -> 真实 csi1000 MDD -42%，与 v13 Prime 预测 -10~15% 差着 3 倍。
- 值得实盘: 否(设计稿)；先跑完 walk-forward 才有判读资格。

### 3.5 生产部署层(production/)

- 来源: `production/PRODUCTION_AUDIT_REPORT.md` 自列 4 个 P0 致命缺陷
  (2026-06-23)：
  1. **OOS 报告全部 FAIL**(14 基本面 / 8 全面)；
  2. **production 与 AlphaZoo 完全脱钩**，生产选取不读 Zoo 的预验证指标；
  3. `weekly_picker.py:469-487` 的 RC 风控用**截面 max/min 算回撤**而非时
     序 NAV，逻辑无意义；
  4. 4 个配置文件全部标 `PIT_PENDING` 但 PIT 实际不可用。
- 现状持仓(`production/current_holdings.json`, 2026-06-22): 24 因子等权
  0.04，"pure_factor" 模式，候选 954 只 —— 因子里很多 `Std / 价量负相关
  + IndNeut` 等，与 A 级 10 因子的命名**没有重合**。
- 值得实盘: 否，必须先把 4 个 P0 修完。最大风险是组合实际跑在一个
  静默 FAIL 的因子库上。

### 3.6 Kilo / playwright 监控 / mcp / analyzer / qgrid

- `.kilo/`、`.mcp.json`(codebase-memory-mcp)、`.playwright-mcp/`、
  `analyzer/`、`qgrid/`、`production/paper_trading_status.py` 等。
- 状态: 工具链与可视化层，与本表"调研线"逻辑关系较远，但 `qgrid` 里有
  重复的 regime / governor 实现，是治理欠债。

---

## 4. 挖掘路线 vs DB 真实成果(DB 证据锚定，2026-07-19 重跑)

| DB | 总条数 | production | emerging | rejected | 对应路线 |
|---|:-:|:-:|:-:|:-:|---|
| alpha_zoo.db(eval_cache) | - | - | - | - | Smart Pipeline 缓存层 |
| alpha_zoo_real_alt_v2.db | 21 | 0 | 0 | 21 | ③ alt 39 表达式真实评估 |
| alpha_zoo_real_mcts_v2.db | 36 | **1** | 0 | 35 | ③ + ⑥ 19 MCTS |
| alpha_zoo_real_smart_v4.db | 28 | **1** | 0 | 27 | ⑤ smart pipeline 完整跑 |
| north_flow_smart.db | 78 | **10** | 0 | 68 | ④ 北向 proxy 跑成 |
| north_flow_v2.db | 56 | 0 | 7 | 49 | ④ 重算版本 |

- 结论: 实际 `lifecycle_state='production'` 全仓合计只有 **12 条**(mcts 1
  + smart 1 + north_flow_smart 10)，且 north_flow_smart 的 10 条 production
  对应的是短窗 23 日 proxy，统计不可全信。与文档里说的"~27 条可用"
  差距明显，投产前必须重做 OOS。

---

## 5. 单因子 OOS 与已有回测收益锚定

### 5.1 单因子 OOS Sharpe(CSI1000，从 USABLE_FACTORS_REPORT)

- `money_flow_20` OOS=+2.23 -> 单因子年化估计 25-35%，
  假设因子 SR x 0.4 -> 多头组合约 10-14%。
- `atr_6_inv` OOS=+1.41 -> 单因子 15-22%，多头约 6-10%。
- `pb_pure` IC=+0.042 -> 估值类，4-6%。

### 5.2 v8 真实回测(output/backtest_v8_final_20260611_061621)

| 池 | 总回报 | Sharpe | MDD | 因子数 | K |
|---|:-:|:-:|:-:|:-:|:-:|
| csi500 | +8.21% | 0.237 | -28.03% | 3 | 8 |
| hs300 | +17.72% | 0.448 | -15.67% | 3 | 8 |
| sz50 | +1.52% | 0.101 | -15.37% | 1 | 8 |
| csi1000 | +9.58% | 0.253 | **-42.42%** | 3 | 8 |

### 5.3 jqtest 真实 3 年(2023-2025，STRATEGY_COMPARISON_AND_ESTIMATE)

- `b_group_fundamental` +11.31% / Sharpe 0.39 / MDD -19.57%(基准线)。
- `fusion_event_v8_sw6` +13.20% / 0.34 / -49.82%(高收益高回撤)。

-> v8 真实回测在 hs300 上 Sharpe 0.448 已经**略超** jqtest 基准 0.39、
回撤 -15.67% 也更好；但 csi1000 上 -42% 回撤是把 v13 Prime 预测的
"-10~15%" 打回原型。**hs300 上的 v8 是当前唯一可信的"实盘级"实证**。

---

## 6. 大而全的总对比表

> 信任级: S/A/A+/B/C/D；值得实盘: 是/可小仓位/否/否-待修。
> "进展" = 当前真实状态；"逻辑" = 方法核心；"收益" = 已落地或预测，
>  凡预测必标(预测)。

| # | 调研线条 | 类别 | 进展 | 核心逻辑 | 代表产出 / 数量 | 收益(真实 / 预测) | 信任级 | 缺陷 / 风险 | 值得实盘 |
|--:|---|---|---|---|---|---|:-:|---|:-:|
| 1 | 学术因子验证 | 挖掘 | 18 通过 / 14 失败 / 11 待，仅 IS | 复现海外文献 + A 股风格修正 | 43 策略 | Sharpe 0.19-0.76(IS) | D | 失败簇 509 污染 AlphaZoo | 否(仅参考) |
| 2 | 因子簇分析 (2135->10) | 挖掘 | **唯一成体系 OOS 三年正** | 真实量价面板筛 -> walk-forward | **10 A 级** | money_flow_20 OOS SR 2.23 / atr_6_inv 1.41 / A 级 0.36-1.10 | A / S | 8 A 级 2026 H1 集体转弱 | 2 S 可大仓 + A 级小仓位 |
| 3 | Alt 另类因子 (A/B/C/D) | 挖掘 | 39 准入 + 19 fix，真数据校准完 | 非量价正交(lhb/esg/rzye/forecast) | 1 A+ | pb_pure IC=+0.042 / IR=0.27 / n=705；其余宽覆盖 IC~=0 | A+ / C | n=5 池问题，文档 SR 多为合成噪声 | pb_pure 可小仓位 |
| 4 | 北向资金 proxy | 挖掘 | 24 因子短窗 23d | "聪明钱"代理(大单/融资/量价背离) | north_flow_smart 78 条(10 prod) | 组 |IC| 0.025-0.061；Top5 A2/D13/D12/A1/G24 | C | 窗口仅 23d 不可信 | 否(需 >=120d) |
| 5 | 可微因子搜索 PoC | 挖掘 | 3 条新发现，仅 IS | softmax 算子 + sigmoid 窗口 + Rank IC Loss | 1 新结构(IC=+0.082) | - | D | 算子必须可微 + 易陷局部最优 | 否(验证范式价值) |
| 6 | Pipeline MCTS + GA | 挖掘 | 三路 run 落 85 条，1 prod | MCTS+LLM Portrait / GA crossover | 16 MCTS + 7 GA | MCTS IS SR 0.07-1.97 / 真实 IC +0.013-0.067；GA 反向 | A | 池 n=5；GA IC 负 | 否(先修池 + OOS) |
| 7 | LLM Agent 语义搜索 | 范式 | 已用，P3.5 LLM Agent | 8 变异 + 交叉 + meta_evolution | smart pipeline 中 | 全量 LLM 成本 ~= $1(设计) | - | 搜索离散，成本早高 | 范式可用 |
| 8 | MCTS 结构搜索 | 范式 | 已用 P3 | UCT + softmax 维度 + FSA 去重 | 19 因子 | - | - | 局限 LLM Portrait | 范式可用 |
| 9 | DiffSearch 可微精调 | 范式 | 警告 仅 PoC，未进 quantgpt | 两段退火 + snap | 1 算子迁移库完整 | 600 iters ~= 100s | - | PoC，单因子 | 范式可用 |
| 10 | GA 群体搜索 | 范式 | P4 跑通 | DEAP + 复合 fitness + IC 去重 | 7 宽覆盖反向 | IC=-0.07~-0.05(反向) | - | 字符串级 crossover 无语义 | 反向稀释 |
| 11 | Smart Pipeline P0-P6 | 流水线 | **主线**，三路 run 落 85 条 | 7 阶段 KB->主题->MCTS->LLM->GA->Diff->验证 | 28/36/21 三库 | 全量真实数据基础已通 | - | P0 0 passable，fallback 噪声 | 主线，继续 |
| 12 | Research Loop + AlphaGraph | 研究闭环 | 设计稿 v3.0，KB 已落地 | 双回路(记录->注入 / 反思->精炼) + ReplayBuffer | KB 50+ 条 | CL+SI vs SI +3.8pp(文献) | 文献 | ger.db 未建 | 否(MVP 验证中) |
| 13 | WQ 跨池验证 | 验证 | v1 0/59 -> v2 4/46 -> **v3 24/46 (52%)** | 月度调仓 + auto sign-flip + 5 池 | A 级 52% 通过 | - | 验证层 | A 级在 WQ 仍有 48% 失效 | 否(验证必做) |
| 14 | Stable Pipeline v10/v11 | 流水线 | 命名有，YAML 不在工作树 | 跨池 / 多 horizon 收敛 | 不明 | - | 不可判 | 工作树缺失 | 不可判 |
| 15 | sector_rotation / regime / tech_breakout | 策略 | rotation_engine / regime_atlas 落地 | SW6 六板块 + CSRC8 旋转 | - | fusion_event_v8_sw6 13.2% / -49.8% | - | 高回撤；regime 两份代码 | 谨慎 |
| 16 | v3 真实回测(JQ) | 策略 | 1 年 csi1000 / 3 年 hs300 | TVSTD6+DAVOL5+EMAC12+residual_vol+money_flow proxy | csi1000 1y +24.38% / hs300 3y +8.74% | 0.34 Sharpe / -21.2% MDD | 中 | EMAC12 方向 bug 历史上是 v2 败因 | 可参照 |
| 17 | jqtest 基准 | 对照 | 3 年真实收益 | b_group_fundamental 等 | 多策略 | **+11.31% / Sharpe0.39 / MDD-19.57%** | 高 | 是被对标的 ceiling | 对照 |
| 18 | final_alpha_portfolio_v7 | 生产 YAML | 三套 v7 落地 | top12/top6 自动注入 | 3 个 universe YAML | 依赖 `current_ratio/bps/roe` | 高风险 | 基本面字段本地不存在，OOS 14/14 FAIL | 否(待修) |
| 19 | v8 / v13 Prime | 策略 | **设计稿，未实证** | S 70% 权重 + 大量稀释因子 | - | (预测) 16-22% / Sharpe 0.65-0.85 / MDD -10-15% | 设计 | 真实 csi1000 MDD 已 -42% | 否(先回测) |
| 20 | production/ 部署 | 生产 | 持仓 24 因子等权 0.04 | 风控 + 集中 + paper trading | current_holdings | 4 个 P0 缺陷未修 | 否(修前不可用) | OOS FAIL / RC 算错 / PIT_PENDING 全在不可用态 | 否(必修) |
| 21 | 商业因子接入 (Commercial) | 范式 | 设计稿 v1.0，未落地 | analysis_v2 的 271 预计算列注入 FieldGuard | 设计 271 列 | - | 设计 | LLM 仅生 6 字段；PIT/白名单未做 | 否(设计) |
| 22 | Factor Governor v1.0 | 治理 | 设计稿，代码三处零散落地 | 4 phase 八层因子治理 + 风格周期 | regime_atlas.py / regime.py x2 | - | 设计 | 与路线② A 级 2026 走弱没打通 | 否(设计) |

---

## 7. 投产优先级建议(基于本表)

按"近期能否拿去真金白银下注"排序：

1. **A1**(直接上): 路线②的两个 S 级 `money_flow_20` + `atr_6_inv` 做
   csi1000 或 hs300 上的单因子 / 双因子低成本组合，权重 6/4，月调仓，止损
   -12% + 尾随 -10%。这等同于 v8 设计但只压 2 个 S 级因子。
2. **A2**(增强): `pb_pure` 10-15% 权重做估值正交，**只覆盖 A 股有 PB
   数据的子集**，避免 n=5 池问题。
3. **B1**(回测后上): v13 Prime 必须先在 csi500/hs300 上跑 walk-forward，
   **禁止直接按预测 16-22% 上仓位**。先看 csi1000 的 MDD 是否能从 -42%
   压到 -25% 内，否则 v8/v13 整套设计要重调。
4. **B2**(修后用): MCTS 16 条解决 csi500 池配置 -> 全量 OOS，挑出 1-3
   条做量价背离反向辅助。
5. **C1**(必做但不上仓): WQ 跨池 v3 把 A 级 10 全部跑一遍，看哪些在 WQ
   失效 —— **这是投产前的最后一道筛**。
6. **C2**(先修再做): production/ 的 4 个 P0 缺陷(OOS FAIL / 脱钩 /
   RC 算错 / PIT_PENDING) 修完之前不要给 production/ 任何仓位。
7. **D**(暂不做): Stable Pipeline v10/v11 YAML，先确认资产是否丢；
   regime_adaptive 与 qgrid regime 两份代码去重后再说；
   Commercial 271 列先做字段白名单与 PIT 校验再接；Factor Governor Phase 1
   Atlas 要**先于路线②的"找下一个 S 级"** 落地，否则风格切换时只能靠人盯。

---

## 8. 文档外引用 / 可信源锚点

| 主题 | 文件 |
|---|---|
| 挖掘全貌 | `FACTOR_OVERVIEW.md` / `docs/FACTOR_LANDSCAPE_SUMMARY.md` / `docs/FACTOR_REVIEW_v8_STRATEGY.md` |
| 框架设计 | `docs/ALPHA_FACTORY_V3.md` / `ALPHA_FACTORY_V4.md` / `UNIFIED_ALPHA_FACTORY.md` |
| 流水线 | `docs/SMART_PIPELINE_DESIGN.md` / `docs/SMART_PIPELINE_FLOW.md` |
| 闭环 | `docs/RESEARCH_LOOP_ALPHAGRAPH.md` |
| 可微搜索 | `docs/DIFF_ALPHA_SEARCH.md` / `docs/DIFF_SEARCH_INTEGRATION.md` |
| WQ 跨池 | `docs/WQ_POOL_GUIDE.md` |
| 策略对比 | `docs/STRATEGY_COMPARISON_AND_ESTIMATE.md` / `EVALUATION_vs_JQ.md` |
| 清理 | `FACTOR_CLEANUP.md` / `FACTOR_CLEANUP_20260702.md` / `docs/FACTOR_CLEANUP_COMPLETE.md` |
| 生产审计 | `production/PRODUCTION_AUDIT_REPORT.md` |
| DB 真态 | `alpha_zoo_real_alt_v2.db` / `alpha_zoo_real_mcts_v2.db` / `alpha_zoo_real_smart_v4.db` / `north_flow_smart.db` / `north_flow_v2.db` |
| 回测实测 | `output/backtest_v8_final_20260611_061621.json` / `output/backtest_v60_comprehensive.json` |
| 策略 YAML | `strategies/final_alpha_portfolio_v7*.yaml` |
| 板块轮动 | `strategies/sector_rotation/` / `production/regime_switcher.py` |

---

## 9. 已知与本表不一致 / 待校准的事项

1. `FACTOR_OVERVIEW.md` 写 `alpha_zoo.db` 有 78 条，实测当前
   `alpha_zoo.db` 只有 `eval_cache` 表 —— 主因子库已迁移到 `*_real_*`
   分库，旧文档计数待更正。
2. `STRATEGY_COMPARISON_AND_ESTIMATE.md` 给的"`quantgpt_v3_real_csi1000`
   1 年 +24.38%" 与"3 年 jqtest +11.31%" 是两个不同口径，本表区分口径
   但保留两数。
3. Stable Pipeline v10/v11 因 YAML 不在工作树，本表第 14 行标"不可判"
   —— 不构造收益数字。
4. v8 真实回测 csi1000 MDD -42.42% 与 v13 Prime 预测 MDD -10-15% 之间的
   差距，**是当前最大的实盘风险信号**，要先 walk-forward。
5. production 库 24 个因子命名与 A 级 10 因子没有交集，做实盘点之前要
   回答"production 到底在跑谁"。
