# Alpha 平台建设：复用落地方案

> **状态**: 设计 | **类别**: 架构 | **日期**: 2026-08-20
> **前置**: `quant_manager_capability_gap_20260820.md`（9 家管理人差距分析，说明"差什么"）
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
