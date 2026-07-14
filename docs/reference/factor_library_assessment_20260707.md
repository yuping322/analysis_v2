# 因子库全量评价与评测体系评估
> **状态**: 活跃 | **类别**: 分析报告 | **更新**: 2026-07-07

> 视角：纯因子 + 因子评测。基于 2026-07-07 实际加载 `FactorRegistry` 的清点结果，
> 结合既有分析（`alpha_autopsy_complete.md`、`four_dimensions_v4_eval_summary.md`、
> `系统问题清单.md`、`plan_20260702_freeze_baseline.md`）交叉验证。

---

## 一、库存事实（实测）

实际 import 全部因子模块后，`FactorRegistry` 注册 **1265 个因子**，58 个类别，
`factors/` 下 158 个 Python 文件、约 1321 处注册调用。类别分布：

| 类别 | 数量 | 占比 | 性质 |
|------|-----:|-----:|------|
| alpha191 + alpha101 + qlib | 386 | 30.5% | 数据挖掘型量价组合 |
| financial + quality + growth + valuation | 218 | 17.2% | 财务/基本面 |
| technical + momentum + volume + volatility | 148 | 11.7% | 技术指标 |
| defense_* 系列（12 个子类） | 132 | 10.4% | 防御维度面板因子 |
| guosheng + barra + gs_quant + risk | 96 | 7.6% | 风险模型/风格 |
| news + sentiment + events + ai_gen | 74 | 5.8% | 另类/情绪/事件 |
| macro | 52 | 4.1% | 宏观 |
| 其余（portfolio_*, signal, industry, 微结构等） | ~159 | 12.6% | 混合 |

加载过程有告警：`cgo_real`/`str` 等 5 处别名冲突、`ai_gen` 插件数据目录未配置。
`champions/champions_registry.json` 为**空**（`"champions": []`），
但 `docs/reference/champion_factors_catalog.md` 声称有 10 个冠军因子——文档与注册表脱节。

## 二、从"因子"角度的评价

### 2.1 优点

1. **覆盖面完整**：量价、财务、质量、风格、宏观、新闻 NLP、事件、微结构（VPIN/OFI）、
   另类情绪（Baker-Wurgler）全都有，A 股本土因子（北向、涨跌停、题材热度）也有。
2. **存在真正稀缺的因子**：尸检报告确认的低冗余高增量因子约 15 个
   （`vpin_20`、`baker_wurgler_sentiment`、`efficiency_ratio_20`、AI 鉴证系列、
   `performance_surprise`、`policy_exposure` 等），这些是库里真正的资产。
3. **因子基建成熟**：统一注册协议、表达式引擎、批量计算引擎（factor_batch）、
   面板上下文缓存，工程侧不构成瓶颈。

### 2.2 问题（按严重度）

1. **有效维数 ≈ 100，名义数量 1265**。尸检的结论是"5% 的因子覆盖 95% 的信息"：
   T3×9 个周期变体相关性 >0.9、ROCP/ROCR/ROCR100×9 周期 = 36 个因子一个信号、
   MA 在 technical.py 与 technical_talib.py 双重实现、KDJ 四件套同一信号。
   **库的规模是虚的，且冗余在评测时直接推高多重检验负担（FDR 的 N 被灌水）。**
2. **数据挖掘型因子占比最高、质量评分最低**。alpha101/191/qlib 共 386 个（30.5%），
   在尸检评分卡上全维度垫底（价值/潜力/稳健性均 1-2 格），却是库里最大的类别。
3. **已确认衰减的因子仍平权在库**：日历效应（发表后衰减 ~90%）、纯股息率（~70%）、
   市值（非微盘 ~80%）、简单 MA 交叉。库中没有任何"退役/降权"元数据机制，
   下游（挖掘、ML、组合）无从区分死活。
4. **经典缺口未补**：长期反转（3-5 年）、SUE（季节性随机游走业绩惊喜）、
   日频 Amihud 非流动性、F-Score/M-Score 复合因子——尸检列为 P0 加法项，至今未实现。
5. **注册表卫生**：别名冲突、中文别名覆盖、champion 动态注册与静态目录不一致。

## 三、从"因子评测"角度的评价

### 3.1 框架层面：完备，甚至超配

`evaluation/` 是全库质量最高的模块之一：

- **统计工具全**：rank IC + Newey-West t、中性化 IC、条件 IC、IC 衰减、
  FDR（BHY）、DSR、PBO、正交性、容量分析、体制条件评估、PIT 审计——40+ 个统计模块。
- **14 个质量 Gate**（OOS/FDR/DSR/PBO/regime/adversarial/calendar/cross_pool...）。
- **评估协议已冻结**：`evaluation/protocol/v1.yaml` 定义了 ZZ800 PIT 股票池、
  2015 至今 walk-forward（embargo 1 个月）、保守成本模型、H00906 全收益基准、
  |t|≥3 + FDR q<0.05 + DSR 门槛，并由 `tests/test_protocol_freeze.py` 锁定。
  这套标准达到 Harvey et al. 学术级要求。
- **测试覆盖扎实**：tests/evaluation 26 个文件，含前视偏差、IC 单一事实源、
  15 种失败模式等针对性测试。

**结论：评测框架不需要再建设，短板完全不在这里。**

### 3.2 执行层面：严重落后于框架

1. **评测覆盖率 ≈ 9.5%**。截至目前只有 120/1265 个因子做过系统性评估
   （4 维度 v4，2025-09-01 → 2026-06-30），其余 ~1145 个因子**从未在统一协议下出过数**。
2. **评估窗口只有 196 天、单一 regime**。v4 结果里全部因子 IC5d 方向为反
   （与"科技牛+小票普跌"体制一致），这恰恰证明单窗口结论不可外推——
   但目前库里没有任何一个因子有 2015-2026 全周期、分年度的 IC 记录。
3. **数据面板缺失是硬阻塞**：全 A 2017-2023 因子数据不存在（系统问题清单 #2，P1 未解），
   因子 parquet 为空。冻结协议 v1 定义了 walk-forward，但**实际上一次都没有跑过全量**。
4. **评估结果没有闭环**：champions_registry 为空、评估产物散落在 docs 与
   temp/evaluation，没有"评估 → 分级 → 入池/退役"的自动通路。DSR 依赖 trials ledger
   计数，但账本未见持续记账。
5. **冗余未先压缩就评测 = 自我伤害**：1265 个高度相关因子一起过 FDR，
   有效发现会被冗余因子灌水的多重检验校正误杀。

### 3.3 一句话诊断

> **这是一个"评测能力过剩、评测事实赤字"的库：协议是学术级的，
> 但 90% 的因子没有体检报告，且缺少让协议跑起来的历史数据面板。**

## 四、后续应该怎么做（路线图）

原则：**不再新增评测功能、不急于新增因子；先跑数、再做减法、最后闭环。**

### P0 — 让冻结协议真正跑一次（前置：数据）

| # | 事项 | 落地点 | 验收 |
|---|------|--------|------|
| P0-1 | 回填 2015(至少 2017)–2023 ZZ800/全A 因子面板，分年批跑；顺带统一 parquet schema（问题 #9） | `analysis-v2 factor-batch --pool AA --start-date ... ` | data_cache/factors/ 每年有完整 parquet，DuckDB 可直读 |
| P0-2 | **全量因子普查**：1265 因子 × 协议 v1（rank IC + NW-t、中性化 IC、FDR、分年 IC、walk-forward） | `UnifiedEvaluator` + `fast_batch_evaluator` | 每个因子一行"体检记录"（IC/ICIR/t/q/分年贡献/裁决），落盘为因子账本 |
| P0-3 | **冗余压缩在 FDR 之前**：按相关性聚类 + 正交性分析，每簇留 1 个代表因子，family 标签写入注册表 | `statistics/factor_correlation.py`、`orthogonality.py`、`family_map.py` | 有效因子集 1265 → 约 100–200；FDR 的 N 以簇计 |

### P1 — 减法与闭环

| # | 事项 | 说明 |
|---|------|------|
| P1-1 | 因子生命周期元数据：`active / deprecated / retired` 写入 FactorRegistry；尸检清理建议落地（日历效应、纯股息率、简单 MA 交叉、1d 裸反转退役；市值/6-12m 动量降权） | 下游挖掘/ML 默认只用 active |
| P1-2 | 补 4 个经典缺口：SUE、长期反转（3-5y）、日频 Amihud、F-Score/M-Score 复合 | 尸检估计各 +1~4% 年化，全部有现成数据字段 |
| P1-3 | 冠军池闭环：普查通过（PASS 证书）→ 自动写入 `champions_registry.json`；`champion_factors_catalog.md` 改为从 registry 生成，消除双事实源 | 评估 → 入池全自动 |
| P1-4 | 注册表卫生：清理 5 处别名冲突（问题 #10），ai_gen 目录配置显式化 | 半天工作量 |

### P2 — 常态化

- **月度衰减监控**：`decay_detection.py` / `monitoring.py` 已有实现，接 cron 对
  active 池月度重跑 IC，触发降权/退役。
- **分 regime 报告**：v4 已证明结论强烈依赖体制，`regime_conditional.py` 已有，
  普查报告强制输出牛/熊/震荡分段 IC。
- **成本与容量分层**：对 PASS 因子按协议成本模型出费后 IC，标注容量下限。

### 明确不建议做的

- ❌ 再引入新的批量因子集（如更多 alpha 系列）——冗余只会更糟。
- ❌ 再增强评估框架（新 gate、新统计量）——现有 14 个 gate 尚未在全量数据上用过一次。
- ❌ 在补齐历史面板之前启动 RL/GA 新一轮挖掘——奖励函数（IC）没有可信的数据基础
  （研究缺口分析 A 节自己也指出了这一风险）。

---

## 附：证据索引

- 因子清点：本次实测 `FactorRegistry.list_factors()` = 1265（2026-07-07）
- 冗余与衰减：`docs/reference/alpha_autopsy_complete.md`（2026-07-02）
- 已有评估：`docs/reference/four_dimensions_v4_eval_summary.md`（120 因子 / 196 天）
- 协议冻结：`analysis_v2/evaluation/protocol/v1.yaml` + `tests/test_protocol_freeze.py`
- 数据缺口：`docs/reference/系统问题清单.md` 问题 #2、#8、#9
- 里程碑框架：`docs/plans/plan_20260702_freeze_baseline.md`
