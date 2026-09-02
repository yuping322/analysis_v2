# Alpha 平台建设：复用落地方案

> ⚠️ **2026-09-01 更新**：本文描述的是**组合构建/产品化**方向的目标。
> 按 [ADR-0014](../adr/0014-single-strategy-scope.md)，`analysis_v2` 的定位已
> 收敛为**单策略研究平台**（因子 → 分数 → 权重 → 收益）。本文的目标现在属于
> `portfolio_lab/`（待迁出的独立项目），不再是 `analysis_v2` 的目标。

> **状态**: 设计 | **类别**: 架构 | **日期**: 2026-08-20
> **前置**: `quant_manager_capability_gap_20260820.md`（9 家差距分析，"差什么"）
> **后续**: `capability_positioning_and_strategy_20260820.md`（能力定位与建设战略）
> **重点章节**: §9 核心组件与不变性契约 · §10 五处新增的详细技术设计
> **本文回答**: 在**现有骨架上**怎么补——每项能力挂在哪个已有模块的哪个扩展点，复用什么，只新增什么
> **原则**: 不造新轮子。已有的接口/协议/注册表一律复用；新增仅限于现有骨架确实没有的那一层
> **范围**: 设计文档，不含实现

---

## 1. 设计原则

四条硬规则，贯穿全文：

1. **一切最终走 `execute_weights`**（ADR-0005）。无论优化器多复杂、产品线多少条、是否叠加对冲腿，收益/成本/换手/指标的计算只有这一条路径。新增的组合构建层输出的仍是 `date × symbol` 权重矩阵。
2. **一切产品线是一条策略注册项**（ADR-0004）。300 指增、A500 指增、中证全指指增不是三个策略类，是同一个模板 + 三份约束配置，注册进 `strategies/registry.py::ALL_STRATEGIES`。
3. **主链不 import `ml/`**（ADR-0009）。组合优化器必须落在 `backtesting/`，不能留在 `ml/platform`。
4. **接口先看有没有**。写新协议之前先查 `strategies/context.py`、`core/component.py`、`core/registry.py`、`strategies/_runtime/`——**这次复查发现的可复用挂点比预期多得多**。

---

## 2. 目标态端到端流程

标注三种状态：`[复用]` 现有代码直接用 · `[扩展]` 在现有文件里加东西 · `[新增]` 确实没有的一层。

```
┌─ 数据层 ────────────────────────────────────────────────────────┐
│  data/ + data_download/                              [复用]      │
│  ├─ 行情/财务/宏观/期货日频                          [复用]      │
│  ├─ 指数成分与权重 get_index_weight                  [复用]      │
│  └─ PIT 落库：可交易域 / 中信一级 / 成分权重历史     [扩展]      │
└──────────────────────────┬──────────────────────────────────────┘
                           ↓
┌─ Provider 层 ───────────────────────────────────────────────────┐
│  UniverseProvider / SecurityStatusProvider /                     │
│  IndustryProvider          协议已声明 @context.py:42-64 [复用]   │
│  BenchmarkProvider         第 4 个，同构                [新增]   │
│  → 实现类落在 data/providers/                           [新增]   │
└──────────────────────────┬──────────────────────────────────────┘
                           ↓
┌─ 因子层 ────────────────────────────────────────────────────────┐
│  factor_batch / FactorCache / 表达式引擎               [复用]    │
│  factors/barra.py 风格载荷                             [复用]    │
│  自建风险因子（按 FactorBase 写，走同一注册表）        [扩展]    │
│  分钟维度（phase/store 结构扩 datetime 维）            [扩展]    │
└──────────────────────────┬──────────────────────────────────────┘
                           ↓
┌─ 风险模型层 ─────────────────────────────────────────────────────┐
│  横截面回归 → 因子收益 → Σf → Δ                        [新增]    │
│  设计矩阵复用 evaluation/neutralization.py:145         [复用]    │
│  RiskModelRegistry（core/registry.py::Registry 子类）  [扩展]    │
│  产出形状 = risk_decomp.factor_risk_decomposition 入参 [复用]    │
└──────────────────────────┬──────────────────────────────────────┘
                           ↓
┌─ 模型/信号层 ────────────────────────────────────────────────────┐
│  ml/ 打分（ScorePanel 契约）                           [复用]    │
│  ml/models/factory.py + torch 后端                     [扩展]    │
│  信号融合：_runtime/weight/compose.py 的 ComposeOp     [复用]    │
│  └─ 补算子：相关性惩罚 / 收益回撤比 / 单信号上限 / 降级 [扩展]   │
│  信号失效降级：复用 risk/decay_monitor.py 判定逻辑     [复用]    │
└──────────────────────────┬──────────────────────────────────────┘
                           ↓
┌─ 组合构建层 ─────  这是唯一"整层缺失"的地方  ────────────────────┐
│  ConstraintSet（主动偏离/风格/行业/成分/分层/分桶/TE） [新增]    │
│  PortfolioBuilder（cvxpy QP，代码搬自 ml/platform）    [新增]    │
│  落位：backtesting/portfolio/                                    │
│  配置：挂在 strategies/config.py::StrategyMeta         [扩展]    │
└──────────────────────────┬──────────────────────────────────────┘
                           ↓
┌─ 策略契约 ───────────────────────────────────────────────────────┐
│  Strategy.generate() → date×symbol 权重矩阵            [复用]    │
│  一条产品线 = 一个 StrategyMeta + 一份 ConstraintSet             │
└──────────────────────────┬──────────────────────────────────────┘
                           ↓
┌─ 风控管线 ───────────────────────────────────────────────────────┐
│  RiskPipeline @risk/pipeline.py:28                     [复用]    │
│  ├─ min_holdings（衍复 4000 只下限，现成）             [复用]    │
│  ├─ cash_allocator（诚奇"收敞口"、龙旗仓位指令）       [复用]    │
│  ├─ decay_monitor（策略级 → 信号级）                   [扩展]    │
│  └─ oos_deploy_gate                                    [复用]    │
│  可交易掩码修正（涨跌停/停牌，用 execution.py 判定）    [扩展]   │
└──────────────────────────┬──────────────────────────────────────┘
                           ↓
┌─ 执行核心 ───────────────────────────────────────────────────────┐
│  execute_weights  签名不变                             [复用]    │
│  cost_model.apply_costs ← 接入 market_impact           [扩展]    │
│  对冲腿 / 期货账务（保证金、展期、名义本金）           [新增]    │
└──────────────────────────┬──────────────────────────────────────┘
                           ↓
┌─ 评价层 ─────────────────────────────────────────────────────────┐
│  metrics / risk_benchmark（IR/TE/相对回撤）            [复用]    │
│  attribution（Brinson + 因子）                         [复用]    │
│  ├─ 多期归因链 + Pure Alpha 口径                       [扩展]    │
│  └─ 持仓结构诊断（市值分层/成分内外/宽基拟合度）       [扩展]    │
└──────────────────────────────────────────────────────────────────┘
```

**关键判断**：整条链上真正"整层缺失"的只有**组合构建层**和**风险模型层**两块。其余全是在已有文件里加算子、加字段、加实现类、接线。

---

## 3. 复用挂点清单

每一行回答三个问题：挂在哪 / 复用什么 / 只新增什么。

### 3.1 数据与 PIT

| 需求能力 | 挂点 | 复用 | 新增 | 为什么不新建 |
|---|---|---|---|---|
| 选股域（前 3800、剔 ST、剔新股、剔微盘） | `strategies/context.py:42` `UniverseProvider` | 协议已声明，注释写着"real impl deferred" | 实现类 + 数据落库 | 接口已设计完，新建等于推翻自己的设计 |
| ST/停牌/退市状态 | `context.py:49` `SecurityStatusProvider` | 同上 | 实现类 | 同上 |
| 行业分类（中信一级 + PIT） | `context.py:57` `IndustryProvider` | 协议带 `level` 参数，天然支持多套分类 | 实现类 + 中信数据 | 同上 |
| 基准成分权重 | 同一组 Provider | Provider 注入模式 + `StrategyContext` 字段 | 第 4 个 `BenchmarkProvider.weights(date, index)` | 与三个 Provider 同构，同一 ctx 注入，零新概念 |
| 市值黑名单（25/20 亿、50/30 亿、100 亿上限） | `UniverseProvider` 的实现内 | 选股域就是它的职责 | 一个配置项 | 不需要独立模块 |
| 分钟面板 | `factor_batch/`（`_phase_compute` / `_phase_write` / `store.py` / `duckdb_parquet.py`） | 完整的分阶段计算-写入-审计结构 | date → datetime 维度扩展 | 存储层已分层，换维度不换框架 |
| 商品期货日频 | `data/sources/_tushare_macro.py:439` | `commodity_futures_daily` 已在 | 主力合约拼接规则 | 数据源已通 |

### 3.2 风险模型

| 需求能力 | 挂点 | 复用 | 新增 | 为什么不新建 |
|---|---|---|---|---|
| 风格因子载荷 B | `factors/barra.py` | 十因子 `compute_batch` | — | 已有 |
| 自建风险因子（鲁民投 20+、衍复自研） | `factors/` + `FactorRegistry` | **风险因子就是因子**，走同一注册表与批量计算 | 若干因子类 + 一个 `risk_factor` 标签 | 单独搞一套风险因子体系会与因子库分叉 |
| 因子收益横截面回归 | `evaluation/neutralization.py:145` `_build_design_matrix` | 行业+风格设计矩阵构建逻辑 | 回归求解 + 因子收益序列落盘 | 中性化和风险模型用的是同一个设计矩阵，两套必然漂移 |
| Σf / Δ 估计 | 新增 | — | EWMA/Newey-West/特征值调整；残差波动+收缩 | 这层确实没有 |
| 产出物形状 | `backtesting/risk_decomp.py:71` 的入参 | `(B, Σf, Δ)` 的签名**就是接口契约** | 照着产出即可 | 消费端已定义好，不需要再设计一次接口 |
| 多风险模型（衍复自研 / 鸣石双模型 / 诚奇双跑） | `core/registry.py::Registry` | 元类注册模式（`FactorRegistry` 同款，`_items` 按子类隔离） | `RiskModelRegistry` 子类 | 注册机制已泛化，第 N 个注册表零成本 |
| 口径折算（自研 → Barra 口径报告） | `RiskModelRegistry` + 归因层 | 两个模型都注册，对同一组合各算一次 | 一个对照报表 | 折算 = 两次计算 + 一张表，不是新机制 |

### 3.3 组合构建（唯一整层新增）

| 需求能力 | 挂点 | 复用 | 新增 | 为什么不新建 |
|---|---|---|---|---|
| QP 求解 | `backtesting/portfolio/`（新目录） | **代码搬自** `ml/platform/.../qp_optimizer.py:120`——目标函数、cvxpy 结构、停牌冻结、换手惩罚都可直接用 | 下沉 + 补约束 | ADR-0009 禁止主链 import ml，只能搬；但不需要重写 |
| 约束集合 | `strategies/config.py::StrategyMeta` | 107 个策略已用的 meta 结构 + registry | `ConstraintSet` 字段 | **一条产品线 = 一个 StrategyMeta + 一份 ConstraintSet**，与 ADR-0004 天然对齐 |
| 主动权重个股偏离 | ConstraintSet | `BenchmarkProvider` 出的 `w_bench` | `|w − w_b| ≤ δ` | |
| 风格暴露（硬/软） | ConstraintSet | 风险模型的 B | 硬约束 + 惩罚项两种形态 | 龙旗用软、其余用硬，同一字段两种模式 |
| 行业主动偏离 | ConstraintSet | `IndustryProvider` | `|Σ_ind(w − w_b)| ≤ δ` | 注意：现有 qp_optimizer **声明了但没实现**，这是补实现不是新建 |
| 成分股占比下限 | ConstraintSet | `BenchmarkProvider` 的成分掩码 | `Σ_成分 w ≥ θ` | |
| 市值分层个股上限 | ConstraintSet | 市值因子面板 | 分层 bound 向量 | 龙旗 5/3/1% 就是一个按行分组的 upper bound |
| 分桶权重结构拟合（衍复全指） | ConstraintSet | `BenchmarkProvider` 的子指数归属 | 按桶的权重比例偏离约束 | 与行业约束同构，只是分组维度换成子指数 |
| 最少持仓数（衍复 4000） | `strategies/risk/min_holdings.py:48` | `enforce_min_holdings` **现成** | — | 已有轮子，方向正好一致 |
| 目标函数切换（效用/夏普） | PortfolioBuilder | cvxpy 目标表达式 | 一个 `objective` 枚举 | |
| 停牌冻结 | 已在 qp_optimizer | 现成 | — | |
| 换手成本进目标 | 已在 qp_optimizer（L1/L2 惩罚） | 现成 | 与真实成本模型标定 | |
| 产品线配置化 | `strategies/registry.py` | `ALL_STRATEGIES` + `StrategyMeta` | YAML → ConstraintSet 装配 | 九家共用一套模型跑多条线，正是这个结构 |

### 3.4 模型与信号融合

| 需求能力 | 挂点 | 复用 | 新增 | 为什么不新建 |
|---|---|---|---|---|
| 树模型 | `ml/models/` | 现成 | — | |
| 深度学习 | `ml/models/factory.py` + `base.py` | 模型注册与协议已抽象 | torch 后端模型类 | 模型工厂已在，加后端不是加框架 |
| 线性/非线性权重占比控制（衍复、龙旗刚需） | 融合层 | ComposeOp | 一个权重上限参数 + 占比报表 | |
| 子模型融合（量派 100 个、聚宽 20 套） | `_runtime/weight/compose.py:508` `resolve_compose_op` | **算子注册表已在**，含等权/IC/IR/滚动 IC/风险平价/逆波动 6 个算子 | 相关性惩罚算子、收益回撤比加权算子 | 融合框架已存在，只差算子实现 |
| 单信号权重 ≤30%（鸣石） | 同上 | ComposeOp 参数化机制（`_ParamWrapper`） | 一个 cap 参数 | |
| 信号失效三档降级（鸣石） | `strategies/risk/decay_monitor.py:72` | `DecayConfig` / `DecayVerdict` / `DecayMonitor` 判定逻辑 | 信号级适配器 | 衰减判定的数学与策略级完全一样 |
| 公募抱团等市场行为（诚奇） | `scoring/crowding/` | 拥挤度打分与告警已在 | 接进融合权重 | 拥挤度模块已存在，只差接线 |
| 分频段信号融合 | ComposeOp | 同上 | 按频段分组的算子 | |
| 风险惩罚标签（鲁民投） | `ml/labels.py` | `build_forward_labels` | 风险调整标签变体 | |
| purged/embargoed CV | `ml/pipelines/walk_forward.py:20` | `WalkForwardConfig` / `_make_splits` | purge/embargo 参数 | 切分器已在，加两个参数 |

### 3.5 执行与成本

| 需求能力 | 挂点 | 复用 | 新增 | 为什么不新建 |
|---|---|---|---|---|
| 成本模型升级 | `backtesting/cost_model.py::apply_costs` | 纯函数签名 `(gross, turnover, costs)` | `TradingCosts` 扩为可携流动性面板的成本计算器 | **`execute_weights` 签名不变**，成本是注入项 |
| 冲击成本 | `backtesting/market_impact.py:66` | Almgren-Chriss + 容量估计**已实现** | 接进 `apply_costs` | 模型已在，纯粹是接线 |
| 涨跌停/停牌 | `backtesting/execution.py:11-18` | `check_price_limit` / `check_volume_feasibility` **已实现** | 在权重进执行核心前做可交易掩码修正 | 保持执行核心纯粹；掩码属于上游的 RiskPipeline 环节 |
| 打新收益 | 评价层 | — | 独立收益叠加项 | 与权重无关，不该进优化器 |
| 拆单/执行超额 | 成本层 | — | 参与率模型 | |
| 股指期货对冲腿 | `backtesting/`（新增 futures 账务） | `multi_asset.py:283` 的多资产框架 + `AssetConfig` | 保证金/展期/基差/名义本金 | 多资产框架已在，期货是新资产类而非新引擎 |
| 商品 CTA 回测 | 同上 | `AssetConfig` + `RebalanceCalendar`（持仓 1–10 天、阈值触发调仓都支持） | 单品种名义本金上限、多空对称建仓 | 同上 |
| 多策略资金配比（量派 70/30） | `strategies/composite/` + `risk/cash_allocator.py` | 组合策略框架 + 现金分配 | 保证金占用 | |
| 融券多空（鲁民投） | 执行层 | `strategy_compose._simulate_long_short:595` 的多空逻辑 | 券源可得性、融券成本、零敞口维持 | 多空数学已有，缺的是账务 |

### 3.6 因子与 CTA

| 需求能力 | 挂点 | 复用 | 新增 | 为什么不新建 |
|---|---|---|---|---|
| CTA 因子扩充 | `factors/cta_factors.py:101` `_CTAPanelFactor` | 期货面板 loader + 基类 + 3 个已有因子（展期收益/OI/基差 z） | 期限结构、跨品种、仓单/现货/供需因子 | 基类与面板加载已在 |
| 商品信号 | `signals/commodity_futures.py` | 趋势/反转/资金流/突破/MACD/背离 6 类 `SignalBase` | 截面多空组合逻辑 | 信号层已在 |
| 因子准入门槛 | `backtesting/factor_gauntlet.py:77` | IC 初筛 → 逐年稳定 → 冗余度 → 组合增益四关，`corr_max` 已参数化 | 阈值配置化（鸣石夏普>3、相关性<0.4） | 闯关流程已在，改参数即可 |
| 万级因子相关性去重 | `core/factor_correlation.py` | 现有实现 | 性能优化（分块/近似） | |
| 因子生命周期 | `strategies/risk/decay_monitor.py` + `oos_deploy_gate.py` | 衰减监控 + 上线闸门**已在** | 因子级适配 | 策略级的治理逻辑可直接下沉到因子级 |

### 3.7 归因与诊断

| 需求能力 | 挂点 | 复用 | 新增 | 为什么不新建 |
|---|---|---|---|---|
| 超额指标 | `backtesting/risk_benchmark.py` | IR/TE/alpha-beta/捕获率/相对回撤**全在** | — | 已有 |
| 风险分解 | `backtesting/risk_decomp.py:71` | 因子风险/特异风险/边际贡献**已实现** | 喂入真实 B/Σf/Δ | 消费端已完成 |
| Brinson + 因子归因 | `backtesting/attribution.py` | 现成 | 多期几何链接 + Carino 调整 | |
| Pure Alpha 口径 | 归因层 | 风险模型 + 归因 | 一个定义 + 一张表 | 有了 Σf 就是减法 |
| 持仓结构诊断 | `backtesting/metrics.py` + Provider | `calculate_active_share` / `calculate_concentration` 等 + `Universe/Benchmark/IndustryProvider` 的分类 | 分层分布统计（市值层/成分内外/宽基桶） | 分类来自 Provider，统计是 groupby |

---

## 4. 反面清单：明确不要造的轮子

| # | 不要做 | 原因 | 正确做法 |
|---|---|---|---|
| 1 | 不要新建第二个执行原语 | ADR-0005；两套收益数学必然对不上 | 一切走 `execute_weights` |
| 2 | 不要为每条产品线写一个策略类 | 九家都是"一套模型 + 不同约束"，写 N 个类必然发散 | 一份 `ConstraintSet` = 一条产品线 |
| 3 | 不要新建平行的策略注册表 | ADR-0004 | `strategies/registry.py::ALL_STRATEGIES` |
| 4 | 不要在 `ml/` 下继续建优化器/回测 | ADR-0009 + ADR-0005 规则 4；且主链 import 不到 | 下沉到 `backtesting/portfolio/` |
| 5 | 不要新建 PIT 数据模块 | `StrategyContext` 已声明三个 Provider 协议 | 实现协议，不改协议 |
| 6 | 不要新建信号融合框架 | `resolve_compose_op` 注册表已在 | 加算子 |
| 7 | 不要新建因子存储层 | `factor_batch` 的 phase/store 已分层 | 扩 datetime 维 |
| 8 | 不要新建风险指标计算 | `risk_benchmark.py` / `metrics.py` 已有 IR/TE/相对回撤/active share | 直接调 |
| 9 | 不要新建风险因子体系 | 风险因子就是因子 | 走 `FactorRegistry` + 一个标签 |
| 10 | 不要重复实现设计矩阵/中性化 | `evaluation/neutralization.py:145` 已有 | 风险模型回归复用它 |
| 11 | 不要新建衰减/上线治理机制 | `decay_monitor.py` / `oos_deploy_gate.py` 已在 | 从策略级适配到信号级/因子级 |
| 12 | 不要把交易所合规监控搬进来 | 撤单率/申报速率/拉抬打压/自成交监控属交易系统；"急速柜台"属硬件 | 明确划在 analysis_v2 边界之外 |
| 13 | 不要为对冲/CTA 新建回测引擎 | `multi_asset.py` 已有多资产框架 | 期货作为新资产类接入 |
| 14 | 不要把打新收益塞进优化器 | 与权重无关 | 评价层的独立收益叠加项 |

---

## 5. 真正的新增：只有五处

| 新增项 | 落位 | 规模判断 | 依赖 |
|---|---|---|---|
| N1 Provider 实现（4 个） | `data/providers/` | 中——难在数据落库与 PIT 正确性，不在代码 | 数据源 |
| N2 风险模型生产端 | `factors/risk_model/` 或 `evaluation/risk_model/` | 大——Σf/Δ 的估计工程是硬骨头 | N1、`barra.py`、`neutralization.py` |
| N3 组合构建层 | `backtesting/portfolio/` | 中——QP 代码可搬，工作量在约束表达与 n≈5000 调优 | N1、N2、cvxpy |
| N4 分钟维度扩展 | `factor_batch/` 内 | 中——框架复用，难在数据量级与存储成本 | 数据采购决策 |
| N5 期货账务 | `backtesting/futures/` | 中——保证金/展期/名义本金 | `multi_asset.py` |

除这五处外，**其余全部是在现有文件里加算子、加字段、加实现、接线**。

---

## 6. 施工顺序

按依赖排，每步给可验证的验收标准。

```
S1  Provider 实现（N1）+ PIT 数据落库
    验收：任取历史某日，能拿到当日 A500 成分权重、可交易域、
          中信一级行业；用它跑一遍现有策略，结果不变（回归保护）

S2  风险模型生产端（N2）
    验收：产出的 (B, Σf, Δ) 能直接喂进 risk_decomp.factor_risk_decomposition
          且不报错；对任一组合能给出预测 TE，与实际 TE 的偏差可评估

S3  组合构建层（N3）+ ConstraintSet 挂上 StrategyMeta
    验收：同一份打分面板 + 两份约束配置 → 跑出 300 指增与中证全指指增两条线；
          风格暴露、行业偏离、成分占比、持仓数全部落在约束内；
          n=4000 求解可在可接受时间内收敛

S4  成本升级 + 可交易掩码接线
    验收：同一策略在 30 倍与 150 倍换手下，成本拆解可分项复核；
          涨跌停日无法建仓的股票不再被计入收益

S5  归因链 + 持仓结构诊断
    验收：能算出九家尽调里被问到的每个数字——Pure Alpha 占比、
          市值分层分布、成分内外分布、宽基权重拟合标准差

S6  融合算子补齐（可与 S1–S5 并行，独立且便宜）
    验收：相关性惩罚 / 收益回撤比 / 单信号上限 / 失效降级四个算子
          注册进 resolve_compose_op，可被 StrategyMeta 引用

S7  分钟维度扩展（N4）→ 日内因子降频进日频模型
    验收：30min/T1/T2 信号可评估、可降频

S8  DL 后端（torch 接进 ml/models/factory.py）
    验收：树模型与 NN 在同一 walk-forward 口径下可比

S9  期货账务（N5）→ 中性对冲腿 + CTA 产品线
    验收：500 指增 + IC 对冲的中性产品可回测，基差成本可分离；
          CTA 截面多空可跑，单品种名义本金约束生效

S10 实盘闭环
```

**S1–S3 是一个不可分割的包**——三者任缺其一，指增产品线就跑不通。S6 与它们无依赖关系，可以任何时候插入。

---

## 7. 需要决策的架构问题

| # | 问题 | 影响 | 建议 |
|---|---|---|---|
| 1 | `ml/platform` 那份 QP 优化器下沉后怎么办？ | 留着就是两份实现，必然漂移 | 下沉到 `backtesting/portfolio/` 后，ml 侧改为引用主链（方向合法：`ml` → `backtesting`），删掉 `ml` 内副本 |
| 2 | cvxpy / osqp 是否转正式依赖？ | 不转就一直静默降级为等权 TopN | 转。并去掉静默 fallback，改为显式报错——静默降级比崩溃更危险 |
| 3 | torch 是否引入？ | 显著增加安装与 CI 成本 | 放进 optional-dependencies 的 `ml` extra，主链不硬依赖 |
| 4 | ADR-0005 是否扩到日内？ | 决定 T0/日内调仓能否做 | **暂不扩**。先走"日内因子降频"路线（鲁民投、量派的实际做法），日内执行推到 S9 之后再议 |
| 5 | 风险模型放 `factors/` 还是 `evaluation/`？ | 分层合规性（ADR-0003） | 放 `factors/risk_model/`——它是 Layer 1 计算层，被 `backtesting`（Layer 2）消费，方向合法 |
| 6 | 需不需要新 ADR？ | | 建议新增一条：《组合构建层归属与约束契约》，明确 ConstraintSet 挂 StrategyMeta、优化器落 backtesting、产品线 = 注册项 |

---

## 8. 一条产品线的完整走法（举例：中证 A500 指增）

把上面所有部件串起来，验证流程通顺：

```
1. 注册：ALL_STRATEGIES["A500_Enhanced"] = StrategyMeta(
       factors=[...],                    # 复用现有因子引用
       weight_compose="ic_weighted",     # 复用 resolve_compose_op
       constraints=ConstraintSet(        # 新增字段
           benchmark="000510.SH",
           active_stock_dev=0.01,        # 蒙玺口径
           style_bounds=0.3,             # σ
           industry_dev=0.02,
           constituent_min=0.80,
           min_holdings=300, max_holdings=600,
       ),
   )

2. 运行：
   ctx = StrategyContext(                          # 复用
       factor_panels=FactorCache.load(...),        # 复用
       close_panel=...,
       universe_provider=AShareUniverse(),         # N1
       industry_provider=CiticIndustry(),          # N1
       security_status_provider=AShareStatus(),    # N1
       benchmark_provider=IndexWeights(),          # N1
   )

3. 打分 → 融合：ml ScorePanel（复用）→ ComposeOp（复用）→ alpha 向量

4. 风险模型：RiskModelRegistry.get("barra_cn")（N2）→ B, Σf, Δ

5. 组合构建：PortfolioBuilder(constraints).build(alpha, B, Σf, Δ, w_bench)（N3）
   → date × symbol 权重矩阵                      ← 回到现有契约

6. 风控管线：RiskPipeline.wrap(...) + 可交易掩码（复用 + 接线）

7. 执行：execute_weights(weights, returns, costs=LiquidityAwareCosts(...))（复用 + S4）

8. 评价：risk_benchmark（复用）+ attribution 多期链（S5）
   + 持仓结构诊断（S5）→ 出一张能直接回答尽调问题的表
```

每一步要么是现有模块，要么是五处新增之一。没有旁路，没有第二条执行路径，没有平行注册表。

---

## 9. 核心组件与不变性契约

> 本节回答："能提炼出哪些核心组件？先不谈端到端——组件级怎么做到契约长期不变？"

### 9.1 判据：什么样的东西才配做成"不变的组件"

一个组件的契约能长期不变，**当且仅当它的输入输出是数学对象，而不是实现选择**。

| 是数学对象（不变） | 是实现选择（会变） |
|---|---|
| alpha 是 n 维向量 | 用 LightGBM 还是 Transformer 生成它 |
| 风险是 `(B, Σf, Δ)` 三元组 | 用 Barra 还是自研模型估计它 |
| 约束是可行域的描述 | 用 scipy 还是 cvxpy 还是 MOSEK 求解它 |
| 执行是 `权重 × 收益 − 成本` | 日频还是 5 分钟，T+1 还是 T0 |
| 截面数据是 `时间 × 标的` 宽表 | parquet 还是 duckdb，按年还是按日分区 |

**判断方法**：如果换一个实现，这个接口的形状要跟着改，那它就不是契约，是实现泄漏。

### 9.2 七个核心组件

按依赖顺序。**关键发现：七个里有五个的契约已经在代码里了。**

| # | 组件 | 契约（不变的部分） | 为什么不会变 | 参数化的部分 | 现有基础 |
|---|---|---|---|---|---|
| **C1** | **Panel** | `DataFrame[index=DatetimeIndex, columns=symbol]` | 截面时序数据的唯一自然形状 | index 频率（date/datetime）、symbol 语义（股票/品种） | ✅ `core/contracts.py` 五个 validator |
| **C2** | **Provider** | `f(as_of: Timestamp, ...) -> 值` | PIT 查询的本质就是"时间的函数" | 数据源、缓存、市场 | ✅ `strategies/context.py:42-64` 三个协议 |
| **C3** | **ScorePanel** | date×symbol 打分，`validate_score_panel` | 预测的输出就是每个标的一个数 | 模型（树/NN/RL）、频段、标签 | ✅ `core/contracts.py:79` |
| **C4** | **RiskModel** | `(B: n×k, Σf: k×k, Δ: n)` | 组合方差分解 `w'BΣfB'w + w'Δw` 是数学恒等式 | 因子集合、估计方法、模型来源 | 🟡 形状被 `risk_decomp.py:71` 入参**定死了**，但无生产端 |
| **C5** | **ConstraintSet** | 可行域的**声明式**描述 | 约束是集合，与求解方法无关 | 具体约束项、松紧、软硬 | ❌ 全新 |
| **C6** | **Weights** | date×symbol 权重，`validate_weights` | 组合就是一个权重向量 | 构建方法、可否为负 | ✅ `core/contracts.py:92` |
| **C7** | **ExecutionResult** | `(gross, net, cost, turnover, executed_weights)` | 执行的会计恒等式 | 成本模型、撮合假设、频率 | ✅ `strategy_runner.py:54` |

**这意味着"组件级不变性"不是一个要从零设计的新课题，而是"把已有契约补齐两个（C4 生产端、C5）并加上强制"。**

### 9.3 保证不变的四个机制（全部已有先例）

| 机制 | 怎么做 | 已有先例 |
|---|---|---|
| **① 契约校验函数** | 每个契约配一个 `validate_*`，跨模块边界时调用 | `core/contracts.py` 已有 5 个 |
| **② 架构测试强制** | 用测试禁止绕过契约 | `tests/test_architecture.py` 已有 20+ 条，例如 `test_ml_backtest_components_delegate_execution_core` 强制 ml 必须委托执行核心、`test_backtesting_does_not_import_strategies_or_ml` 强制分层 |
| **③ 依赖倒置** | 组件依赖 Protocol + Registry，不依赖实现 | `core/registry.py` 元类注册模式已泛化（`_items` 按子类隔离），`core/component.py` 有 `Component` Protocol + `ComponentMeta` |
| **④ 变更走 ADR** | 契约变更是架构决策，不是重构 | ADR-0004/0005/0009 已经在管这类事 |

新增 C4/C5 时照抄这四条即可，不需要发明新机制。

### 9.4 组件边界怎么画才不会错

**原则：边界画在数据形状发生变化的地方，不是画在功能分组的地方。**

```
✅ 对（形状边界）：
   FactorPanel  →[预测]→  ScorePanel  →[融合]→  alpha  →[构建]→  Weights  →[执行]→  ExecutionResult
                            形状变了              形状变了            形状变了           形状变了

❌ 错（功能分组）：
   [因子模块] [模型模块] [回测模块] [风控模块]
   → 融合与构建被揉进"模型"或"回测"里，九家在这两段上的差异就无法参数化表达
```

第二种画法是大多数量化框架的默认做法，也是它们后来改不动的原因。差距分析文档里九家的差异**有六成落在"融合"和"构建"这两段**——如果这两段不是独立组件，每支持一家就要改一次代码。

### 9.5 不变性验证：把三个极端案例塞进这套契约

契约设计好不好，看它能不能接住最不像的需求。

**案例一：衍复的 4000 只持仓 + 分桶权重拟合**

| 组件 | 是否需要改契约 |
|---|---|
| C1 Panel | 否，n 从 500 变 4000 只是列数 |
| C4 RiskModel | 否，B 变成 4000×k |
| C5 ConstraintSet | 否，"分桶权重比例偏离"是新增一个约束项，不改契约形状 |
| C6 Weights | 否 |
| C7 ExecutionResult | 否 |

**唯一的挑战是求解规模，不是契约**——解法见 §10.3。

**案例二：量派的 CTA（商品期货截面多空）**

| 组件 | 是否需要改契约 |
|---|---|
| C1 Panel | 否，symbol 从股票代码换成品种代码 |
| C2 Provider | 否，"品种上市满一年"就是一个 as-of 查询 |
| C3 ScorePanel | 否，截面多空打分仍是每个品种一个数 |
| C4 RiskModel | 否，k 从风格因子变成品种因子 |
| C5 ConstraintSet | 否，"单品种 ≤6% 名义本金"就是一条 bound |
| C6 Weights | **是——需要放宽 long-only 假设，允许负权重** |
| C7 ExecutionResult | **扩展——增加保证金占用字段** |

结论：**七个契约里只有两个需要动，且都是"放宽/扩展"而非"改变形状"**。这说明契约设计是可用的。反过来，如果当初把 `Weights ≥ 0` 硬编进契约，现在就要推倒重来——所以 C6 的契约里应当**显式声明多空是参数而非假设**。

**案例三：鲁民投的"风险惩罚训练目标"**

完全落在 C3 生产端内部（换标签、换损失函数），**七个契约一个都不用动**。这是好现象：模型层的创新不应该冲击到组件边界。

### 9.6 与"后续如果我们做会有多少差别"的关系

按这套契约建设，后续无论走哪条路，改动范围是可预测的：

| 后续可能的变化 | 需要改什么 | 契约是否变 |
|---|---|---|
| 换模型（树 → NN → RL） | C3 内部实现 | 否 |
| 换求解器（cvxpy → MOSEK） | C5 的 backend 参数 | 否 |
| 换频率（日频 → 分钟） | C1 的 index 类型、C7 的成本模型 | 否 |
| 换市场（A 股 → 港股/美股） | C2 的实现类 | 否 |
| 加产品线（300 指增 → CTA） | C5 的配置 + C6 放宽多空 | 一处放宽 |
| 加对冲腿 | C7 扩展字段 | 一处扩展 |
| 上实盘 | C6 之后新增下单适配 | 否 |

**唯二会动契约的是"多空"和"保证金"**——所以这两点应该在 C5/C6/C7 落地时就一次性设计进去，而不是等做 CTA 时再改。这是本节最有操作价值的一条结论。

---

## 10. 五处新增的详细技术设计

> 本节回答："后端能力如何加强和补充，给一个完整的技术方案"。
> 只给设计，不写实现。

### 10.1 N1 — Provider 层

**落位**：`data/providers/`（Layer 0，被 Layer 2.5 的 `StrategyContext` 注入）

**四个实现类**，前三个实现已声明的协议，第四个新增同构协议：

```
AShareUniverse       实现 UniverseProvider.members(date, universe_name) -> set[str]
                     universe_name: "all" | "top3800" | "csi300" | "csi500" |
                                    "csi1000" | "csi2000" | "csiA500" | "citic_all" |
                                    "wind_smallcap" | "star_chinext"
                     内建过滤：ST/*ST、上市未满 N 日、退市、市值黑名单（上下限均可配）

AShareStatus         实现 SecurityStatusProvider.at(date) -> Series[symbol -> status]
                     status: normal | st | suspended | limit_up | limit_down | delisted
                     涨跌停判定复用 backtesting/execution.py 的四板块阈值常量

MultiIndustry        实现 IndustryProvider.at(date, level) -> Series[symbol -> code]
                     支持 sw_l1 / sw_l2 / citic_l1，PIT 版本化

IndexWeights         新增 BenchmarkProvider.weights(date, index_code) -> Series[symbol -> w]
                     另需 buckets(date, index_code) -> Series[symbol -> bucket]
                     bucket 用于衍复式分桶约束（子指数归属：300/500/1000/其他）
```

**关键设计点**
- 四者共用一个 as-of 查询语义：给定日期返回当日快照，**绝不返回"最新"**。这是防幸存者偏差的唯一手段。
- 缓存层复用 `core/cache/`，不新建。
- 数据落库是这一层的**真正工作量**，代码量很小。

**验收**：任取一个历史日期，四个 Provider 都能返回当日快照；用它们跑一遍现有策略，结果与之前一致（回归保护）。

### 10.2 N2 — 风险模型层

**落位**：`factors/risk_model/`（Layer 1 计算层，被 Layer 2 的 backtesting 消费，方向符合 ADR-0003）

**产出物形状由消费端定死**：`risk_decomp.factor_risk_decomposition(weights, factor_loadings, factor_cov, specific_risk)`。照着产出即可，不需要重新设计接口。

**三步流水线**

```
Step 1  暴露矩阵 B (n×k)
        复用 factors/barra.py 的十因子 + 行业哑变量 + 自建风险因子
        自建风险因子按 FactorBase 写，走同一个 FactorRegistry（不另起体系）
        标准化：市值加权去均值 + 截面标准化，与 evaluation/neutralization.py 口径一致

Step 2  因子收益 f_t (k×1，逐日)
        横截面加权最小二乘：r_t = B_{t-1} f_t + u_t，权重用 sqrt(市值)
        设计矩阵构建复用 evaluation/neutralization.py:145 _build_design_matrix
        （中性化与风险模型共用同一个设计矩阵，两套必然漂移）
        输出：因子收益序列 + 残差 u_t

Step 3  Σf (k×k) 与 Δ (n)
        Σf：EWMA 协方差（半衰期分别设波动/相关）
            + Newey-West 自相关调整
            + 特征值调整（修正 QP 优化器对最小特征值方向的系统性低估）
        Δ ：残差波动 EWMA + 结构化模型（用市值/流动性等回归填补样本不足的股票）
            + 贝叶斯收缩
```

**多模型注册**（衍复自研 / 鸣石双模型 / 诚奇双跑）

```
RiskModelRegistry(Registry)   # core/registry.py::Registry 的子类，与 FactorRegistry 同款
    "barra_cn"        标准 Barra 风格 + 中信一级行业
    "inhouse_v1"      自研因子集（可完全不同的因子定义）
    ...
```

同一组合对两个模型各算一次暴露 → 得到**口径折算表**（衍复的做法：自研模型控制，Barra 口径对外报告）。这不是新机制，就是"跑两次 + 一张对照表"。

**验收**：
1. 产出的三元组能直接喂进 `risk_decomp.factor_risk_decomposition` 不报错；
2. 对任一历史组合给出预测 TE，与其后 60 日实际 TE 的偏差落在合理区间（偏误检验：预测 TE 标准化后的残差应接近单位方差）。

### 10.3 N3 — 组合构建层（含 n≈5000 的关键解法）

**落位**：`backtesting/portfolio/`（主链可用，符合 ADR-0009）

**ConstraintSet — 声明式约束描述**

| 字段 | 含义 | 来自哪家 |
|---|---|---|
| `benchmark` | 基准指数代码；None = 绝对收益 | 全部 |
| `active_stock_dev` | 个股主动偏离上限 `\|w−w_b\| ≤ δ` | 蒙玺 1%、衍复 2–5% |
| `abs_stock_cap` | 个股绝对上限（标量或按分层的向量） | 诚奇 0.1%、聚宽 0.5%、龙旗分层 5/3/1% |
| `style_bounds` | 风格暴露上限（σ），可标量可按因子 | 量派 0.1σ ~ 鸣石 0.7σ |
| `style_penalty` | 风格软惩罚系数（与 bounds 二选一或并用） | 龙旗软约束 |
| `industry_dev` | 行业主动偏离上限 | ±1.5% ~ ±8% |
| `industry_overrides` | 单行业定向规则 | 明汯"银行金融低配 ≤5%" |
| `constituent_min` | 成分股权重占比下限 | 明汯 90%、聚宽 60% |
| `bucket_fit` | 分桶权重比例拟合上限（标准差口径） | 衍复全指 0.2–0.3 |
| `min_holdings` / `max_holdings` | 持仓数上下限 | 衍复 4000、龙旗 200 |
| `mcap_bounds` | 市值上下限/黑名单 | 聚宽 25/20 亿、诚奇 100 亿上限 |
| `turnover_limit` / `tc_penalty` | 换手硬约束 / 成本惩罚 | 全部 |
| `te_target` | 跟踪误差目标 | 龙旗 1.5% |
| `allow_short` | 是否允许负权重（默认 False） | 量派 CTA、鲁民投多空 |
| `objective` | `utility` \| `sharpe` \| `alpha_max` | 量派夏普最大 |

**PortfolioBuilder — 求解**

代码搬自 `ml/platform/.../qp_optimizer.py:120`（目标函数、cvxpy 结构、停牌冻结、L1/L2 换手惩罚都可直接用），补上未实现的约束。

**n≈5000 的关键技术点（这是能不能支撑衍复式产品线的分水岭）**

朴素写法 `cp.quad_form(w, Sigma)` 需要 5000×5000 的稠密协方差——内存约 200MB，且 OSQP 分解会退化。

**解法：用因子结构代替稠密矩阵。** 既然 `Σ = BΣfB' + Δ`，风险项可以改写为：

```
风险 = quad_form(B.T @ w, Σf)  +  sum_squares(sqrt(Δ) ⊙ w)
       └─ k×k，k≈40 ─┘          └─ 对角，O(n) ─┘
```

规模从 O(n²)=25,000,000 降到 O(nk)=200,000，**降两个数量级**。这也正是 N2 必须先于 N3 落地的原因——没有因子结构的风险模型，就没有可解的大规模优化。

其余工程要点：
- 引入辅助变量表达 L1 换手项，避免非光滑；
- 主动权重约束统一写成 `w = w_b + a`，对 `a` 施加所有相对约束；
- 持仓数下限不用基数约束（整数规划），用"最小权重阈值 + 事后 `enforce_min_holdings`"（复用 `strategies/risk/min_holdings.py:48`）；
- 求解失败时**显式报错**，不要静默回退等权——现有的静默 fallback（`qp_optimizer.py:96`）比崩溃更危险。

**配置化**：ConstraintSet 挂在 `strategies/config.py::StrategyMeta` 上，一份 YAML = 一条产品线，注册进 `ALL_STRATEGIES`。

**验收**：同一打分面板 + 两份约束 → 300 指增与中证全指指增两条线；n=4000 收敛时间可接受；所有约束项在输出权重上可验证成立。

### 10.4 N4 — 分钟维度扩展

**落位**：`factor_batch/` 内部，不新建包。

**核心思路**：C1 契约里 index 是 `DatetimeIndex`，日频只是它的一个特例。因此扩展的是**分区策略与算子**，不是数据模型。

- 分区：`year/month/day` 三级 + symbol 分桶，用 duckdb 做谓词下推（复用 `factor_batch/duckdb_parquet.py`）；
- 降频算子：分钟因子 → 日频统计量（首/末/极值/分位/加权均值/日内波动），这是鲁民投和量派的实际做法，**优先级高于日内执行**；
- 标签：`ml/labels.py` 的 `build_forward_labels` 加多 horizon 支持，输出多列标签。

**明确不做**：日内多次调仓的执行语义（受 ADR-0005 约束，推到 S9 之后）。

### 10.5 N5 — 期货账务

**落位**：`backtesting/futures/`，作为 `multi_asset.py` 的资产类扩展而非新引擎。

- 主力/连续合约拼接：换月规则（持仓量或成交量触发）+ 价格调整方式（前复权/比例）；
- 保证金账务：名义本金、保证金占用、可用资金、追保线；
- 展期成本与基差：中性策略的收益要能拆成"选股超额 − 基差成本"两项（衍复明确按这个口径管理）；
- 单品种名义本金上限：落在 ConstraintSet（量派 6%）；
- ExecutionResult 增加保证金占用字段（§9.5 已预留）。

---

## 11. 完整技术方案一览

把 §9 的组件与 §10 的设计合起来，后端加强方案的全貌：

| 层 | 组件 | 状态 | 本方案的动作 |
|---|---|---|---|
| 数据 | C1 Panel / C2 Provider | ✅协议 / ❌实现 | N1：四个 Provider 实现 + PIT 落库 |
| 因子 | FactorRegistry | ✅ | 自建风险因子按 FactorBase 接入 |
| 风险 | C4 RiskModel | 🟡形状已定 | N2：三步流水线 + RiskModelRegistry |
| 预测 | C3 ScorePanel | ✅ | 扩 torch 后端、多 horizon 标签 |
| 融合 | ComposeOp 注册表 | ✅框架 | 补四个算子（相关性惩罚/收益回撤比/上限/降级） |
| 构建 | C5 ConstraintSet + PortfolioBuilder | ❌ | N3：声明式约束 + 因子结构 QP |
| 风控 | RiskPipeline | ✅ | 接可交易掩码 |
| 执行 | C7 ExecutionResult | ✅ | 成本模型接冲击成本；N5 期货账务 |
| 评价 | 归因 + 诊断 | 🟡 | 多期链接 + Pure Alpha 口径 + 持仓结构诊断 |

**一句话概括技术方案**：补两层（Provider、RiskModel），新增一层（组合构建），扩一批算子，接三处线（成本、可交易、归因），其余全是现成的。
