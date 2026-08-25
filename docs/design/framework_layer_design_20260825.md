# 框架层总纲：契约、落位与演进路径

> **状态**: 提议（§5 根对象待拍板）| **类别**: 架构总纲 | **日期**: 2026-08-25
> **修订**: 2026-08-25 第二版 —— 逐条对着代码复核，把"新建"改成"扩展"，
> 修正 4 处事实错误、新增 2 处发现。**复核记录见 §13**，F0 净新增代码由
> ~350 行降到 ~120 行。
> **前置**: `capability_positioning_and_strategy_20260820.md`（战略：对标衍复）·
> `quant_alpha_platform_reuse_plan_20260820.md` §9（C1–C7 契约）·
> `alpha_backend_detailed_design_20260820.md`（后端三层）·
> `risk_model_layer_design_20260820.md`（风险模型）· ADR-0003/0004/0005/0007/0009
> **本文回答**：把各个部分放到合适的位置，让**框架层**在后续迭代中不再变形。
>
> **设计输入（2026-08-25 拍板）**
> ① 终局是**自营实盘**，最终要下单——回测是通往实盘的中间态，不是终点；
> ② 资产范围**全资产**，含 CTA 商品期货截面多空与未来港美股；
> ③ 时间**四轴分离**（数据频率 / 信息可得时点 / 预测 horizon / 调仓频率），现在就做；
> ④ 配置根对象：本文 §5 给三方案对比，待拍板。

---

## 0. 一句话结论

框架层不缺设计，缺的是**唯一性**。

同一套框架在这个仓库里已经被**独立发明了三遍**，其中设计最完整、且最贴近本次三个
拍板的那一份（`analysis_v2/domain/etf/`），**没有任何生产代码消费它，也不在
`tach.toml` 的管辖范围内**。与此同时，风险模型该放哪里，两份同为 2026-08-20 的
设计文档给出了相反结论，且都在各自分支上"生效"了。

所以本文的工作**不是再发明第四遍**，而是：裁决出一份、把另外两份已经造好的零件
并进来、用已有的强制机制钉死、并补上一条专治"两个真源"的新机制（§9 第 5 条）。

---

## 1. 证据：框架层已经被发明了三遍

| | ① 主链契约 | ② `domain/etf/` | ③ `ml/platform/` |
|---|---|---|---|
| **契约载体** | `core/contracts.py` 5 个 validator + `strategies/context.py` 3 个 Protocol + `strategy_runner.py::ExecutionResult` | `domain/etf/types.py` 7 个 frozen dataclass + `base.py` **15 个 ABC** | `core/component.py::Component` + `PipelineBuilder` + YAML 场景 |
| **时间模型** | 隐含：`execution_lag` + 硬编码 `shift(1)` | **显式**：`DecisionContext(as_of, decision_time, execution_time, frequency, calendar, timezone)` | 无 |
| **血统 / 可复现** | 无（各模块自建 manifest） | **有**：`run_id` / `data_version` / `seed` / `mode: research\|backtest\|paper\|live` | 无 |
| **Instrument** | 无 | **有**：`ETFInstrument(asset_class, currency, exchange, lot_size, listing_date, ...)` | 无 |
| **消费方** | 全仓库 | **只有 `tests/domain/etf/` 两个测试文件** | `ml/` 内部 |
| **受 tach 分层约束** | ✅ | ❌ **`tach.toml` 里根本没有 `analysis_v2.domain` 这个模块** | ✅ |
| **受架构测试约束** | ✅ 20+ 条 | ❌ | ✅ |

**可复核的事实**：

```bash
grep -rn 'analysis_v2.domain' analysis_v2/ --include='*.py' | grep -v '^analysis_v2/domain/'
# → 0 命中
grep -n 'path = "analysis_v2' tach.toml | grep domain
# → 0 命中（新增包不进 tach 也不会有任何东西报警）
```

同时 `strategies/` 里另有 `etf_rotation.py` / `etf_timing_gated.py` 等 ETF 策略——
按 ADR-0003，策略只应有一个家。

**而且分叉正在发生**：

| 文档 | 分支 | 风险模型落位 | 状态 |
|---|---|---|---|
| `quant_alpha_platform_reuse_plan_20260820.md` §7 决策 5 | `mengxi-investment-profile` | `factors/risk_model/` | **已按此实现**（8 个文件 + 5 个测试文件） |
| `risk_model_layer_design_20260820.md` §5.1 | `risk-model-framework-design`（当前） | 顶层新包 `analysis_v2/risk_model/`，并专门论证"为什么不塞进 factors/" | 未实施 |

两份文档同日、互不知情、结论相反。

> **根因判断**：框架层不稳定**不是设计能力问题，是治理问题**。设计文档可以自由提议，
> 但没有任何机制强制"同一个决策只有一个真源"，也没有任何机制阻止新增一个游离于
> 分层之外的平行包。§9 的第 5、6 条机制专治这两件事。

---

## 2. 终局倒推：三条硬性推论

三个拍板不是偏好，是对框架形状的硬约束。倒推如下：

### 推论 1（自营实盘）→ 执行核心必须能表达账户状态

现状 `execute_weights(weights, returns, costs, execution_lag) -> ExecutionResult` 是一个
**无状态的权重函数**：输入 date×symbol 权重与同日收益，输出收益/成本/换手。它表达不了
现金、保证金占用、真实持仓与目标持仓的差、部分成交、被涨跌停拒绝的委托。

而 B 阶段的差异化目标（持仓结构诊断、Pure Alpha 占比）**已经在要求持仓明细而不是权重**。

ADR-0005 不能推翻（180 个策略 + ml 委托约束 + 架构测试全挂在它上面），必须**演进**。
路径见 §7。

### 推论 2（全资产含 CTA / 港美股）→ Instrument 与 Calendar 是 Layer 0 一等对象

`reuse_plan` §9.5 已经预判："七个契约里只有 C6（多空）和 C7（保证金）需要动，
**所以这两点应该在落地时就一次性设计进去**"。本次拍板把"将来"变成了"现在"。

但真正的根因比那两个补丁更深：缺的是 `Instrument` 这一层。合约乘数、保证金率、
T+0/T+1、涨跌停规则、可否做空、交易时段、币种——现在散在 `execution.py`、
`cost_model.py`、`backtesting/multi_asset.py`（`ValidAssetTypes = ("stock","etf","bond","commodity")`
硬编码）、`domain/etf/types.py` 里各写一遍。

### 推论 3（四轴时间）→ 所有防前视补丁统一到一条不等式

现在防前视是靠散落的局部约定和一堆专项测试：`execution_lag`、内部再 `shift(1)`、
`validate_returns_panel(forward=...)`、`test_return_alignment`、各因子的
`min_history` / `WARMUP_MARGIN`。每一条都对，但它们**是同一条不等式的六个投影**，
靠人记住彼此关系。四轴落地后，这些从魔法数变成派生量。见 §4.2。

---

## 3. 判据：什么进框架层，什么不进

沿用 `reuse_plan` §9.1 的判据，补两条：

**进框架层**，当且仅当三条同时成立：
1. 输入输出是**数学对象或事实对象**，不是实现选择（原判据）；
2. **跨越两个以上 Layer** 被引用；
3. 换实现时**形状不变**。

**明确不进框架层**（同样重要，防止框架膨胀成第二个平台）：

| 不进 | 为什么 | 归属 |
|---|---|---|
| 编排方式（Pipeline / DAG / YAML 场景） | 是"怎么调用"，不是"是什么"。换编排不改任何契约形状 | 留在 `ml/platform/`，原地不动 |
| 报告与看板格式 | 是消费端表达 | `visualization/` |
| 具体算法（Barra 口径、LightGBM、OSQP） | 是实现选择，§9.1 判据直接排除 | 各计算层 |
| 具体数据源（tushare / akshare） | 已由 C2 Provider 隔离 | `data/` |
| 研究结论与台账 | 是产出不是契约 | `docs/research/` |

---

## 4. 契约总表 C0–C11

编号沿用 `reuse_plan` §9.2 的 C1–C7，前后各补。**七个里五个已在代码里，新增的四个中
有三个的原型已经写好了，只是被关在 `domain/etf/` 里。**

| # | 契约 | 不变的部分 | 参数化的部分 | 现有基础 | 目标落位 |
|---|---|---|---|---|---|
| **C0** | **DecisionContext** | 四个时点 + 运行模式 | 频率、市场、模式 | 🟡 `domain/etf/types.py::DecisionContext` **已实现，原名上提** | `core/decision_context.py` |
| **C0'** | **产物血统** | 产物身份与上游链 | 产物类型 | 🟡 `core/run_context.py::RunContext.write_manifest` **已在写 manifest** | 同左，**加 4 个字段** |
| **C1** | Panel | `DataFrame[index=DatetimeIndex, columns=symbol]` | index 频率、symbol 语义 | ✅ `core/contracts.py` 5 个 validator | 不动 |
| **C2** | Provider | `f(as_of, ...) -> 值` | 数据源、市场 | ✅ 协议 `strategies/context.py:42-64`；🟡 实现在 mengxi 分支 `data/providers/` | `data/providers/` |
| **C3** | ScorePanel | date×symbol 打分 | 模型、频段、标签 | ✅ `validate_score_panel` | 不动 |
| **C4** | RiskModel | `(B: n×k, Σf: k×k, Δ: n)` | 因子集、估计法 | 🟡 形状被 `risk_decomp.py` 入参定死；实现在 mengxi 分支 | `factors/risk_model/`（§11 裁决） |
| **C5** | ConstraintSet | 可行域的**声明式**描述 | 约束项、松紧、软硬 | 🟡 主链 `optimization.py::OptimizationConstraints` 已有 5 项；mengxi 分支有 `portfolio/constraints.py` | `backtesting/portfolio/` |
| **C6** | **Weights / Positions** | 权重（相对）与持仓（绝对）**成对** | 多空、杠杆 | ✅ `validate_weights`；✅ `backtesting/types.py::HoldingEntry(code, weight, shares)` **已同时带权重与股数** | 补 validator |
| **C7** | ExecutionResult | 执行的**会计恒等式** | 成本模型、撮合、频率 | ✅ 5 字段 `strategy_runner.py:44` | 扩展，见 §7 |
| **C8** | **ProductLineSpec** | 一条产品线的**可哈希根配置** | 全部 | ❌ 散在五处 | **§5 待拍板** |
| **C9** | **Instrument** | 标的的**交易事实** | 资产类别、市场 | 🟡 `ETFInstrument` 已实现；`schemas` 的 `stock_info` 表已有上市/退市/名称 | `core/instrument.py` |
| **C10** | **Calendar / Horizon** | 交易日历 + 四轴跨度 | 市场、频率 | 🟡 `trading_calendar` 已是注册表；四轴的 3 条**已散落在 `StrategyMeta` 上** | `core/calendar.py`（归拢） |
| **C11** | **Account** | 现金 + 持仓 + 保证金的**状态** | 杠杆、多账户 | 🟡 `multi_asset.py` 有现金/持仓循环；`risk/cash_allocator.py` 有现金分配；`position.py` 有 gross/net 敞口 | `backtesting/account.py` |

### 4.1 C0 DecisionContext —— 原名上提，不要改名

> **⚠️ 名字冲突（代码验证发现）**：`analysis_v2/core/run_context.py::RunContext`
> **已经存在**——它是 CLI 每次调用的运行生命周期对象（`run_id` / `log_dir` /
> `output_dir()` / `write_result` / `write_report` / `write_manifest` / `run_scope`）。
> 初稿把上提后的类叫 `RunContext` 会直接撞名。
>
> **结论：保留 `DecisionContext` 这个原名上提**，落 `core/decision_context.py`。
> 零改名、零冲突，而且两个对象的职责本来就不同：
> `RunContext` 管**这次运行**（进程级、写盘、日志），
> `DecisionContext` 管**这个决策时点**（业务级、PIT、口径）。二者正交，都保留。

`domain/etf/types.py::DecisionContext` 已经是正确答案，一个字段都不用改，只需要
**从 ETF 域上提到 `core/`**，并补一个跨度字段（见 4.2）：

```python
@dataclass(frozen=True)
class DecisionContext:                   # ← 原名，不改
    run_id: str                          # 与 core/run_context.py 的 run_id 对齐
    as_of: pd.Timestamp                  # t_info：信息可得时点上界
    decision_time: pd.Timestamp          # t_decide
    execution_time: pd.Timestamp         # t_exec
    horizon: Horizon                     # 【唯一新增字段】见 4.2
    frequency: str = "1d"                # 数据频率 f_data
    calendar: str = "XSHG"               # C10
    mode: Literal["research", "backtest", "paper", "live"] = "research"
    data_version: str | None = None      # → C0' 血统
    timezone: str = "Asia/Shanghai"
    seed: int = 42
```

`mode` 这个字段值得单独指出：它已经预留了 `paper` 与 `live`——写这份 ETF 域类型的
时候，实盘就已经在设计里了。这正是本次"终局是自营实盘"这个拍板需要的挂点。

### 4.2 ⭐ 时间四轴与唯一的防前视不等式

**四个时点 + 两个跨度**：

| 符号 | 名字 | 含义 |
|---|---|---|
| `t_data` | 数据时点 | bar 的收盘时刻，由数据频率 `f_data` 决定 |
| `t_info` | 信息可得时点 | 该数据**可被使用**的时刻。财报公告、指数调样、行业调整、分析师预期修正都活在这条轴上，与 `t_data` 可以差好几个月 |
| `t_decide` | 决策时点 | 打分、优化、生成目标持仓 |
| `t_exec` | 执行时点 | 成交发生 |
| `h` | 预测期 | 标签向前看多远（衍复路线：5–7 天） |
| `Δ_rebal` | 调仓间隔 | 两次 `t_decide` 之间的距离 |

**唯一的防前视不等式**：

```
(1)  ∀ 输入 x:   t_info(x)  ≤  t_decide
(2)               t_decide  ≤  t_exec
(3)  标签覆盖区间 =  ( t_exec ,  t_exec + h ]
```

第 (3) 条是最容易错的：**标签的起点是成交时刻，不是决策时刻**。

现有实现全部是这三条的局部投影：

| 现有实现 | 是哪个投影 | 隐含假设 |
|---|---|---|
| `execute_weights(execution_lag=1)` | `t_exec = t_decide + 1 bar` | 日频、T+1 |
| `execute_weights` 内部再 `shift(1)` | `h = 1 bar`，且标签起点 = `t_exec` | 日频 |
| `validate_returns_panel(forward=False)` | 传入的是 `r_{t-1→t}`，与上面配套 | 日频 |
| `risk_model` 的 `build_returns_panel(periods=[1])` | `B_t` 配 `r_{t→t+1}`，即 `t_decide=t, h=1` | 回归口径 |
| 因子的 `min_history` / `WARMUP_MARGIN` | `t_info` 早于数据起点的补偿 | 各因子自定 |
| ml 的 label horizon | 就是 `h` | 各实验自定 |

**问题不在任何一条，在于它们彼此的关系只存在于人的脑子里**。`risk_model` 设计文档
专门写了一个 `test_return_alignment` 来盯 `r_{t→t+1}` vs `pct_change()`——那是这个
盲区的症状，不是个案；每接一个新模块就要再写一个同类测试。

**落地后**：`Horizon` 成为一等对象，上表所有 shift 与 lag 都是它的**派生量**，
并由**一条**架构测试守护而不是六条专项测试。

> **代码验证：`Horizon` 不是发明一个新对象，是把已有字段归拢。** 四条轴里有
> **三条已经在代码里了**，只是各自为政、谁也不知道谁：
>
> | 轴 | 已有实现 | 位置 |
> |---|---|---|
> | `rebalance` 调仓间隔 | `rebalance_days: int = 5` | `strategies/config.py::StrategyMeta` |
> | `predict` 预测期 | `holding_periods: list[str] \| None` | 同上 |
> | `decide_to_exec` | `execution_lag: int = 1` | `V4Config`、`execute_weights` 参数 |
> | `data_freq` 数据频率 | 隐含为日频，无字段 | —— |
>
> 另有两套**已实现的调仓日程器**可直接复用，不要重写：
> `backtesting/rebalancing.py`（`RebalancingConfig` / `calculate_rebalancing_trades`
> / `apply_rebalancing_schedule` / `threshold_rebalance`）与
> `backtesting/multi_asset.py::RebalanceCalendar`（fixed / threshold / conditional
> 三种模式 + `get_rebalance_dates`）。
>
> 所以 `Horizon` 的落地方式是：**新建一个 dataclass 把这三个字段收进来，
> `StrategyMeta` 保留原字段并从 `Horizon` 派生**（向后兼容），
> 日程计算一律委托上面两个已有模块。净新增代码约 40 行。

```python
@dataclass(frozen=True)
class Horizon:
    data_freq: str = "1d"          # f_data
    predict: str = "5d"            # h   —— 衍复路线的周频预测
    rebalance: str = "5d"          # Δ_rebal
    decide_to_exec: str = "1d"     # t_exec - t_decide（T+1 即 1d，T+0 即 0d）

    def label_window(self, t_decide) -> tuple[Timestamp, Timestamp]: ...
    def execution_lag_bars(self) -> int: ...   # 兼容 execute_weights 的现有参数
```

> **注意 `predict` 与 `rebalance` 可以不等**：衍复是周频预测 + 低换手，
> 而现在系统里这两个是同一个数。四轴分离的第一个直接收益就是这里。

### 4.3 C9 Instrument —— 泛化 `ETFInstrument`

`ETFInstrument` 已有 `asset_class` / `currency` / `exchange` / `lot_size` /
`listing_date` / `delisting_date` / `cross_border`。泛化到全资产需要补的是**期货与
做空相关的事实**：

```python
@dataclass(frozen=True)
class Instrument:
    symbol: str
    exchange: str                    # XSHG / XSHE / CFFEX / SHFE / XHKG / XNYS
    asset_class: Literal["equity", "etf", "bond", "convertible", "future", "fund", "cash"]
    currency: str = "CNY"
    lot_size: int = 100
    multiplier: float = 1.0          # 【期货】合约乘数
    margin_rate: float | None = None # 【期货】保证金率；None = 全额资金
    shortable: bool = False          # 【CTA/对冲】可否做空
    settlement: Literal["T+0", "T+1"] = "T+1"
    price_limit: float | None = 0.10 # 涨跌停幅度；None = 无限制（港美股）
    listing_date: date | None = None
    delisting_date: date | None = None
    # ETF/可转债等域特有字段留在各自域的子类里，不进 core
```

**这些字段不是"配置"，是市场事实**——它们不随策略、模型、求解器改变，符合 §3 判据。
`backtesting/multi_asset.py` 里硬编码的
`ValidAssetTypes = ("stock","etf","bond","commodity")` 与按资产类别分档的成本，
落地后改为查 `Instrument`。

> **代码验证：一半的字段已经有数据源，不用新建表。**
> `schemas/contracts/auxiliary.py` 里的 **`stock_info`** 表已注册
> （`symbol / name / industry / list_date / delist_date / special_name`，
> 主键 `[symbol, fetch_date]`，按 `fetch_date` 分区——**天然是 as-of 的**）。
> `Instrument` 的正确落地方式是"**已有 `stock_info` + 交易事实字段**"：
> 前者从表里读，后者（`multiplier` / `margin_rate` / `shortable` /
> `settlement` / `price_limit` / `lot_size`）是**按资产类别的常量表**，
> 不需要新增任何数据同步。涨跌停的逐日事实另有 `limit_up_pool` 表
> （`factors/defense_event.py` 已在读它），执行层要用直接接。

### 4.4 C0' 产物血统 —— 给已有的 manifest 加四个字段

C1–C11 全是**形状**契约，没有一个回答"这个产物是谁"。

> **代码验证：不要新建 `core/artifact.py`。** `core/run_context.py::RunContext`
> **已经在写 manifest 了**——`write_manifest(category_dir, exit_code, elapsed, extras)`
> 产出 `manifest.json`，字段为 `run_id / domain / command / started_at /
> finished_at / exit_code / elapsed_seconds / outputs`，`extras` 可合并任意字段
> （且已修过"多次调用覆盖"的 Bug C3）；`run_scope` 上下文管理器保证
> `result.json + report.md + report.html + manifest.json` 四件套落盘；
> `output_dir()` 已经按 `<category>/<run_id>/` 分目录。
>
> **真正的缺口只有两个**，都很小：
> 1. manifest 里**没有** `code_commit` / `data_vintage` / `spec_hash` / `upstream`
>    这四个字段——加进 `write_manifest` 即可，约 15 行；
> 2. **非 CLI 的生产者绕过了它**。`ml/contract.py::save_score_panel` 与
>    `export_weights` 直接 `panel.to_parquet(path)`，**一个字节的元数据都没写**
>    ——而按 ADR-0009，这个文件正是 ml 交付给主链的唯一凭据。让它们走
>    `run_scope` 即可。

现状是每个模块各自发明落盘：`factor_batch/store`、
`ml.export_weights → ml_data/`（无元数据）、`risk_model` 的
`manifest.json + spec_hash`（私有一套）、`temp/backtest/`。

结果：半年后拿到一个回测结果，答不出"哪个数据快照 + 哪版因子 + 哪版风险模型 + 哪个
commit"。而**差异化目标（归因诊断、每日自动出表、能回答尽调数字）恰恰要求产物可追溯**。

```python
@dataclass(frozen=True)
# core/run_context.py::RunContext.write_manifest 现有输出
manifest = {
    "run_id": ..., "domain": ..., "command": ...,
    "started_at": ..., "finished_at": ...,
    "exit_code": ..., "elapsed_seconds": ..., "outputs": [...],
}
# ↓ 本设计要加的全部内容，就是下面四行
manifest |= {
    "code_commit":  ...,   # git rev-parse HEAD
    "data_vintage": ...,   # 数据快照日（不是业务日期）
    "spec_hash":    ...,   # 产生它的配置哈希（C8 的 line_hash 或各 spec 的 hash）
    "upstream":     [...], # 上游产物的 run_id / spec_hash 列表 → 血统链
}
```

**统一规则**：所有落盘产物的 `manifest.json` 都由 `RunContext.write_manifest` 产出，
不再各写各的。`risk_model` 设计文档里那份 manifest 已经有
`spec_hash / commit / 数据快照`——它是对的，只是**私有**；改为调用上面这一处即可。

**改动量**：`write_manifest` 加 4 个字段约 15 行 + `ml/contract.py` 两个函数改走
`run_scope` 约 10 行。**不新建任何模块。**

### 4.5 C11 Account —— 只在实盘/持仓态出现

```python
@dataclass(frozen=True)
class AccountState:
    as_of: pd.Timestamp
    cash: float
    positions: pd.Series             # symbol -> 数量（股/手，可负）
    margin_used: float = 0.0
    currency: str = "CNY"
```

**关键约束**：C11 是**运行时状态**，不是配置。回测时它由 `execute_orders` 内部演进
（初值来自 `AccountSpec`）；实盘时它由券商回报同步。研究态可以完全不出现——这保证
了推论 1 不会污染现在跑得好好的 180 个策略。

> **代码验证：账户态的零件比初稿估计的多。** 下面每一项都已实现，`execute_orders`
> 应当**组装**它们而不是重写：
>
> | 要什么 | 已有实现 |
> |---|---|
> | 现金 + 持仓的逐日演进循环 | `backtesting/multi_asset.py`：`cash` / `holdings: dict[(asset_class, symbol), shares]` / 每日盯市 / `nav_history` / `trade_log` |
> | 持仓与成交的**类型** | `backtesting/types.py`：`HoldingEntry(code, weight, shares)` / `HoldingSnapshot(date, holdings)` / `TradeRecord(date, code, action, size, price, value)` |
> | 多空敞口 | `backtesting/position.py`：`gross_exposure_series` / `net_exposure_series` 已算 |
> | 现金分配（收敞口/仓位指令） | `strategies/risk/cash_allocator.py` |
> | 最低持仓数（衍复 4000 只下限） | `strategies/risk/min_holdings.py` |
> | 成交量可行性 | `backtesting/execution.py::check_volume_feasibility` |
> | 涨跌停逐日事实 | `limit_up_pool` 表（已注册、已有 fetcher） |
>
> `HoldingEntry` **同时带 `weight` 和 `shares`** 这一点尤其关键：C6 所谓的
> "权重与持仓成对"在类型层**已经成立**，缺的只是一个 `validate_positions`
> 和把它接进执行核心。

---

## 5. ⭐ 配置根对象：三方案对比（待拍板）

这是"把各部分放到合适位置"的核心，也是风险模型选址分叉的**根治**办法：分叉之所以
发生，是因为没有任何一个对象**必须**同时提到"用哪个风险模型"和"用哪套约束"。

**现状：一条产品线的定义散在五个地方，其中只有一部分可哈希。**

| 定义了什么 | 现在住在哪 | 可哈希 |
|---|---|---|
| 因子 + compose + （拟议）constraints | `strategies/config.py::StrategyMeta` | 部分 |
| 用哪个风险模型 | `RiskModelRegistry.get("barra_cn")` 字符串 | ❌ |
| 成本假设 | `cost_model.py::DEFAULT_COSTS` 全局常量 | ❌ |
| 股票池 | `core/symbols.py::STOCK_POOL_CONFIG` | ❌ |
| benchmark | Provider 调用参数 | ❌ |

`alpha_backend_detailed_design` §0 的成功判据是"**同一份 ScorePanel + 两份约束 → 两条
产品线**"。这个判据在**配置层是不可复现的**——因为没有一个对象能把这两条产品线的
差异完整表达出来并哈希。

### 方案 A：`ProductLineSpec` 为根（**推荐**）

```python
@dataclass(frozen=True)
class ProductLineSpec:
    line_id: str                              # "A500_Enhanced"
    universe: UniverseSpec                    # C2 配置侧
    calendar: str                             # C10
    horizon: Horizon                          # C10：四轴
    score_sources: tuple[ScoreSourceRef, ...] # C3：策略 / ml 分数面板，可多个
    compose: str                              # 复用 resolve_compose_op
    risk_model: RiskModelRef                  # C4：spec_id + universe + 构建日
    constraints: ConstraintSet                # C5
    instrument_policy: InstrumentPolicy       # C9：允许的 asset_class / 多空 / 保证金
    costs: CostSpec                           # C7
    benchmark: str | None
    budget: Budget                            # §9 第 6 条
    def line_hash(self) -> str: ...           # 整体可哈希 → 直接进 C0' ArtifactRef
```

- **策略退化为 `score_sources` 的一种引用**，`StrategyMeta` 原样保留，180 个策略零改动；
- 账户是**运行时绑定**而非配置：`run(spec, account=None)`，`account=None` 即回测态；
- 新增一条产品线 = 新增一个注册项，零代码（兑现 ADR-0004 的"产品线 = 注册项"）。

### 方案 B：`StrategyMeta` 为根（延续现状）

继续往 `StrategyMeta` 上挂 `constraints` / `risk_model_ref` / `costs` 字段。

### 方案 C：`Account` 为根

以账户和持仓为根，产品线是账户下的子账户，策略是子账户的权重来源。

### 对比

| 维度 | A: ProductLineSpec | B: StrategyMeta | C: Account |
|---|---|---|---|
| 迁移成本 | 中（新增一层，旧策略不动） | 最低 | 最高 |
| 多产品线（同模型不同约束） | ✅ 天然 | ⚠️ 每条线一个 StrategyMeta，"策略"与"产品线"两个粒度永久混住 | ✅ |
| 整体可哈希 / 可 diff / 可复现 | ✅ | ❌ 引用是字符串，散字段不成整体 | ⚠️ 状态可变，不适合做哈希根 |
| 回测态是否自然 | ✅ 无账户也能跑 | ✅ | ❌ 回测本无账户，要造假账户 |
| 实盘契合 | ✅ 绑定 Account 即可 | ❌ | ✅ |
| 对 ADR-0004 的影响 | 兑现它 | 现状 | 需改写 |
| CTA / 多资产 | ✅ `instrument_policy` 一个字段 | ⚠️ 继续挂字段 | ✅ |

### 推荐：A，且 A 与 C 不是二选一

> **配置根是 `ProductLineSpec`，运行时根是 `Account`。** 两者是配置态与运行态的对偶，
> 不是竞争关系。C 之所以看起来诱人，是因为终局是实盘；但**回测态没有账户**，
> 把账户当配置根会逼出一个假账户，污染现在所有研究流程。

三条理由：
1. 唯一能让"同一份 ScorePanel + 两份约束 → 两条产品线"这个判据在**配置层**可复现的方案；
2. `line_hash` 直接成为 C0' 的 `spec_hash`，血统链一次打通；
3. 迁移是**加法**：`StrategyMeta` 不动，`ProductLineSpec` 引用它。旧策略继续跑旧路径，
   新产品线走新根对象，两条路并存直到旧路径自然枯竭——与 ADR-0009 处理 ml 的方式同构。

---

## 6. 目标态模块树

```
analysis_v2/
├── core/                        【Layer 0 契约层】
│   ├── contracts.py             C1/C3/C6  ← 5 个 validator 扩到 12 个（扩展）
│   ├── run_context.py           **已存在** · write_manifest 加 4 个字段（扩展）
│   ├── decision_context.py 🆕   C0   ← 上提 domain/etf::DecisionContext（原名，纯搬）
│   ├── instrument.py     🆕     C9   ← ETFInstrument 泛化 + stock_info 表 + 资产类别常量
│   ├── calendar.py       🆕     C10  ← Horizon 归拢已有字段；日历复用 trading_calendar 表
│   └── product_line.py   🆕     C8   ← §5 拍板后落地
│
├── data/providers/              【Layer 0】C2  ← mengxi 分支已实现，直接并入
│
├── factors/
│   └── risk_model/              【Layer 1】C4  ← §11 裁决落此，mengxi 分支已实现
│
├── backtesting/
│   ├── portfolio/               【Layer 2】C5  ← 主链 OptimizationConstraints 上移并扩展
│   ├── types.py                 **已存在** · HoldingEntry/Snapshot/TradeRecord 即 C6 持仓侧
│   ├── rebalancing.py           **已存在** · Horizon 的日程计算全部委托它
│   ├── account.py        🆕     C11  ← 组装 multi_asset 的现金/持仓循环，不重写
│   ├── execution_core.py 🆕     execute_orders（见 §7）
│   └── strategy_runner.py       execute_weights 保留为特例薄壳（签名不动）
│
├── strategies/                  策略唯一家（ADR-0003/0007）+ ETF 策略并入
├── ml/platform/                 编排层，不进框架层，原地不动
└── domain/                      收敛后仅剩 ETF 域特有逻辑（溢价/跟踪误差等）
```

**改动性质（按代码逐条核过）**：`core/` 真正新增的文件只有 **3 个**
（`decision_context.py` 纯搬、`instrument.py` 半搬、`calendar.py` 归拢），
第 4 个 `product_line.py` 等 §5 拍板。初稿写的 `run_context.py` 与 `artifact.py`
**都不新建**——前者已存在，后者是给前者加字段。

`backtesting/` 侧真正要写的新代码只有 `execute_orders` 的组装逻辑，
持仓类型、调仓日程、现金分配、成交量校验、涨跌停数据**全部已有**（见 §4.5 表）。

**真正的新算法仍然是零。**

---

## 7. 执行核心演进：weights → positions，不破坏 ADR-0005

**不改 `execute_weights` 的签名。** 180 个策略、ml 的委托约束、
`test_ml_backtest_components_delegate_execution_core` 全挂在它上面，改签名是一次性大爆炸。

三步走，每一步都有等价性测试守护（仓库已有 `compute()` / `compute_batch()` 等价性
测试的成熟文化，直接复用同一套路）：

```
Step 1  定义 C6 的 Positions 侧 + C11 AccountState + execute_orders
Step 2  execute_weights 重实现为 execute_orders 的特例
        （long-only、全额投资、无保证金、单账户、lot_size=1）
        → verify: test_execute_weights_equivalence 对现有 180 个策略逐值一致，容差 0
Step 3  ADR-0005 的"唯一执行原语"迁移到 execute_orders
        execute_weights 降为薄壳（与 run_strategy_backtest 现在的地位相同）
```

```python
def execute_orders(
    target: Positions,             # C6：date × symbol 目标持仓（股/手，可负）
    market: MarketPanel,           # C1：价格 + 可交易性（涨跌停/停牌）
    instruments: InstrumentSet,    # C9：乘数、保证金率、可否做空、结算
    calendar: TradingCalendar,     # C10
    horizon: Horizon,              # C10：decide_to_exec 取代 execution_lag
    account: AccountSpec,          # C11 初值：现金、杠杆
    costs: CostSpec,               # C7
) -> ExecutionResult:
```

`ExecutionResult` 的扩展是**加字段，不动旧字段**：

| 字段 | 状态 |
|---|---|
| `gross_returns` / `net_returns` / `cost` / `turnover` / `executed_weights` | 保留不动 |
| `positions` / `cash` / `margin_used` | 🆕 C11 |
| `fills` / `rejected` | 🆕 被涨跌停或停牌拒绝的委托（T7 需要） |

> **为什么这条路径可信**：Step 2 的等价性测试把"演进"变成了可验证的命题——
> 180 个策略逐值一致就是它没破坏任何东西的证据。这与仓库处理
> `compute()`/`compute_batch()` 的方式完全一致。

---

## 8. 三份框架的收敛

### 8.1 `domain/etf/` —— 上提类型，映射协议，策略归位

`base.py` 的 15 个 ABC **每一个在主链都有归宿**，没有一个需要平行框架：

| `domain/etf/base.py` | 主链归宿 |
|---|---|
| `BaseInstrumentRepository` | **C9** `core/instrument.py::InstrumentSet` |
| `BaseMarketDataProvider` | **C2** + **C1** |
| `BaseUniverseProvider` | **C2** `UniverseProvider`（协议已在 `context.py`） |
| `BaseEligibilityProvider` | **C2** `SecurityStatusProvider` |
| `BaseInstrumentQualityProvider` | `data_quality/` |
| `BaseFeature` / `BaseFeatureProvider` | **C1** FactorPanel（`factors/`） |
| `BaseGate` | `signals/`，或 **C5** 的硬约束项 |
| `BaseRanker` | **C3** ScorePanel |
| `BaseSelector` | **C5**（持仓数约束） |
| `BaseAllocator` | `backtesting/portfolio/::PortfolioBuilder`（C5→C6） |
| `BaseRiskOverlay` | `backtesting/risk/pipeline.py::RiskPipeline` |
| `BaseRebalancePolicy` | **C10** `Horizon.rebalance` |
| `BaseExecutionPlanner` | §7 `execute_orders` |
| `BaseETFStrategy` | `strategies/protocol.py::Strategy`（ADR-0007） |

收敛动作（按成本从低到高，可分期）：
1. **上提三个类型**（`DecisionContext`→C0、`ETFInstrument`→C9、`UniverseSpec/Snapshot`→C2 配置侧）——低成本、高收益，本文 §12 的 F0 就做；
2. **ETF 策略并入 `strategies/`**（ADR-0003 本来就要求）；
3. `domain/` 最终只保留 ETF 真正特有的东西（折溢价、跟踪误差、母子基金），或整个消失。

### 8.2 `ml/platform/` —— 声明为编排层，原地不动

按 §3 判据，Component/PipelineBuilder/YAML 场景是"怎么调用"，与契约层正交。
ADR-0009 已经处理过 ml 的定位，本文不重开。**唯一要做的是在 ADR 里写明：
`ml/platform` 不是框架层，其 Component 协议不得被主链依赖。**

### 8.3 主链 —— `core/contracts.py` 从 5 个 validator 扩到 12 个

现有 5 个（market/factor/score/weights/returns）是对的，只是覆盖不全，而且注释里写着
"Not wired into execute_weights/UnifiedEvaluator/etc. yet — these are opt-in for now"。
**opt-in 的契约不是契约。** F2 阶段把它们接进边界调用点。

---

## 9. 保证不变的六条机制

前四条**已有先例**（`reuse_plan` §9.3），后两条是本文新增，专治 §1 暴露的两个病。

| # | 机制 | 怎么做 | 现状 |
|---|---|---|---|
| ① | 契约校验函数 | 每个契约配 `validate_*`，跨模块边界调用 | ✅ 5 个 → 扩到 12 个 |
| ② | 架构测试强制 | 用测试禁止绕过契约 | ✅ 20+ 条 |
| ③ | 依赖倒置 | 依赖 Protocol + Registry，不依赖实现 | ✅ `core/registry.py` |
| ④ | 变更走 ADR | 契约变更是架构决策，不是重构 | ✅ ADR-0004/0005/0009 |
| **⑤** | **真源唯一性** 🆕 | 见下 | ❌ |
| **⑥** | **预算声明** 🆕 | 见下 | ❌ |

### ⑤ 真源唯一性（专治 §1 的分叉与孤岛）

三条规则 + 两条可执行测试：

1. **设计文档是提议，ADR 是决策。** 冲突时 ADR 赢。设计文档一旦被 ADR 裁决，
   必须在文首加一行指向该 ADR——否则下一个人（或下一个 agent）会照着作废的方案施工。
   这正是风险模型分叉的发生机制。
2. **每个契约在 ADR 里登记唯一落位。**
   → `tests/test_architecture.py::test_contract_single_home`：C0–C11 的每个契约类名
   在 `analysis_v2/` 中只允许有一个定义点。
3. **每个包必须进 `tach.toml`。**
   → `tests/test_architecture.py::test_all_packages_in_tach`：`analysis_v2/*/`
   每个带 `__init__.py` 的包都必须在 `tach.toml` 有对应 `[[modules]]`。

> **⚠️ 代码验证：漏网的不止 `domain/`，是 6 个包，其中包括 `strategies`。**
>
> `tach.toml` 现有 17 条 `[[modules]]`，实际有 22 个包。缺席的是：
> **`strategies` · `api` · `data_quality` · `domain` · `notify` · `integrations`**。
> （初稿把 `attribution` 也列进了缺席名单，**那是错的**——它在 tach.toml 第 22 行。）
>
> `strategies` 缺席比 `domain` 严重得多：ADR-0003 宣布"策略唯一家"、ADR-0007 宣布
> "策略的唯一形态"，但这个包的依赖方向**从来没有被 tach 强制过**。守住它的只有
> `tests/test_architecture.py` 里两条点名测试
> （`test_backtesting_does_not_import_strategies_or_ml` /
> `test_strategies_does_not_import_ml`），它们只挡 `ml` 这一个方向。
>
> **而且补上去会立刻爆一条真实的循环依赖：**
>
> ```
> analysis_v2/strategies/hybrid_rotation.py:30       from analysis_v2.api.human_picks import ...
> analysis_v2/strategies/etf_momentum_gated.py:165   from analysis_v2.api import north_money_gate
> analysis_v2/strategies/etf_momentum_gated.py:175   from analysis_v2.api import _rsrs_gate_signal   ← 还是私有名
> ```
> 反过来 `api/` 有 5 处 import `analysis_v2.strategies`。
> **`strategies ⇄ api` 双向依赖**，而 `tach.toml` 第 2 行赫然写着
> `forbid_circular_dependencies = true` —— 只是这两个包都没注册，tach 从来没看见过。
> （`api → cli_commands` 也是一处层级倒置：按 ADR-0006，`api` 是门面，
> 应该被 `cli_commands` 消费，不是反过来。）
>
> **这不是新问题，是老问题第一次被看见。** `tach.toml` 自己的注释里记着一模一样的
> 先例：2026-07-29 给 `core` 补上 `depends_on` 之后，"立刻暴露出 8 条早就存在、
> 但从未被报告过的反向依赖"。这次会重演，而且这是好事——**它证明这条机制有用。**
>
> **落地方式（保持"少改动"）**：先把 6 个包按现状（照实声明现有出边）加进
> `tach.toml` 让 `tach check` 变绿，再把 `strategies ⇄ api` 这条循环单独列为一个
> 待修项。**先让规则可见，再修违规**——不要在同一次改动里既加规则又改代码。

### ⑥ 预算声明

n=4000 的 QP、52 格风险模型扫描、1099 个因子全市场——没有任何地方声明"一次 build
允许跑多久、占多少内存"。单人无 GPU 条件下，这直接决定迭代速度，而**迭代速度决定
框架会不会被真正用起来**。

```python
@dataclass(frozen=True)
class Budget:
    max_runtime_s: int
    max_memory_gb: float
    parallelism: int = 1
```

规则：**每个组件的验收判据必须含一条预算判据**，与正确性判据同级。超预算等同于
不通过——因为一个跑 8 小时的风险模型，在实践中等于没有。

---

## 10. 与 `backend_tasks/` T0–T10 的对齐

本文不替代任务集，是给它补一个前置并修正四处范围。

| 任务 | 调整 |
|---|---|
| **T-1** 🆕 框架层契约落地 | C0/C0'/C9/C10 上提 + 机制⑤⑥。是 T4/T6/T7/T10 的前置，但**不阻塞** T1/T3/T5/T9 |
| T3 ConstraintSet | **必须一次性含多空与保证金**（推论 2）。§9.5 已预判，本次拍板把"将来"变成"现在" |
| T4 PortfolioBuilder | 输出改为 **C6 的 Positions 侧**，不是只有 Weights |
| T6 风险模型 | 落位按 §11 裁决为 `factors/risk_model/`；`risk_model_layer_design` 的**内容**全部有效，仅落位作废 |
| T7 执行成本 | 与 §7 的 `execute_orders` 合并推进，**不要在 `execute_weights` 上再打补丁**——否则等价性测试的基线会漂 |
| T10 归因 | Pure Alpha 需要**持仓明细**，依赖 C11。排在 T-1/T7 之后 |

关键路径由 `T5 → T6 → T4` 变为 **`T-1 → T5 → T6 → T4`**，其中 T-1 是纯搬运 + 两条
架构测试，规模 S。

---

## 11. 裁决与待决策

### 已裁决（本文）

| 项 | 裁决 | 依据 |
|---|---|---|
| 风险模型落位 | **`factors/risk_model/`** | `reuse_plan` §7 决策 5 在先，且 mengxi 分支已实现（8 个模块 + 5 个测试文件）；与 tach 分层一致；避免顶层包膨胀。`risk_model_layer_design_20260820.md` §5.1 的顶层包方案**作废**，该文档其余内容（spec 驱动、四层协方差调整、bias 自证、spec×universe 对比）**全部保留**为该目录的施工图 |
| `ml/platform` 定位 | 编排层，不进框架层，原地不动 | §3 判据 + ADR-0009 |
| `execute_weights` | 签名不动，演进为 `execute_orders` 的特例 | §7 |

### 待决策

| # | 决策项 | 影响 | 我的建议 |
|---|---|---|---|
| 1 | **配置根对象（§5）** | 决定 C8 是否存在，以及产品线怎么表达 | **方案 A** |
| 2 | `domain/etf/` 迁移深度 | F0 只上提三个类型（低成本），还是整包迁移（高成本） | 先只上提类型；策略归位与整包迁移排到 F3 |
| 3 | 港美股 Calendar | 现在做多市场抽象，还是只留接口 | **只留接口**：`calendar: str` 字段现在就有，多市场日历数据等真要做港美股时再落库 |
| 4 | 实盘通道（券商/柜台） | `execute_orders` 的下游接口形状 | **现在不做**。只保证 `Positions` / `fills` / `rejected` 的形状够用；下单适配是 C6 之后新增的一层，不动任何契约 |
| 5 | 是否为本文出 ADR | | **决策 1 拍板后立即出**，一条 ADR 同时收编 §5 根对象、§7 执行核心演进、§9 机制⑤⑥、§11 三条裁决 |

---

## 12. 分期

| 阶段 | 内容 | 验收（可执行） |
|---|---|---|
| **F0** 契约上提 | ① `DecisionContext` **原名**上提到 `core/decision_context.py`（纯搬）；② `Instrument` = `ETFInstrument` 泛化 + `stock_info` 表 + 资产类别常量表；③ `Horizon` 归拢 `rebalance_days`/`holding_periods`/`execution_lag` 三个已有字段，日程委托 `backtesting/rebalancing.py`；④ `RunContext.write_manifest` 加 4 个字段 + `ml/contract.py` 改走 `run_scope` | `domain/etf/` 改 import `core/` 的类型后 `tests/domain/etf/` 保持全绿；`StrategyMeta` 旧字段行为不变（从 `Horizon` 派生）；任跑一条 CLI，`manifest.json` 里出现 `code_commit`/`data_vintage` |
| **F1** 治理机制 | 机制⑤⑥：`test_contract_single_home` / `test_all_packages_in_tach` / Budget 声明；**6 个游离包**（`strategies`/`api`/`data_quality`/`domain`/`notify`/`integrations`）按现状补进 `tach.toml` | 两条新架构测试通过；`tach check` 绿；`risk_model_layer_design` 文首加裁决指向。**预期副产物**：`strategies ⇄ api` 循环依赖被 tach 首次报出，单独立项修，不在本阶段改代码 |
| **F2** 根对象 | §5 拍板后落地 C8；`core/contracts.py` 从 opt-in 改为在边界强制 | 同一份 ScorePanel + 两份 ConstraintSet → 两条产品线，`line_hash` 不同、产物血统可追溯到同一 ScorePanel 的 `ArtifactRef` |
| **F3** 执行核心 | §7 三步：`execute_orders` + Positions + AccountState | `test_execute_weights_equivalence` 对现有 180 个策略逐值一致（容差 0）；CTA 多空与保证金用例可跑 |

F0+F1 是纯搬运与治理，**不改任何算法，不动任何策略结果**，可以立刻开工且风险接近零。
按 §13 逐条核对后，F0 的净新增代码约 **120 行**（初稿估计的三分之一），
其中一半是 `Instrument` 的资产类别常量表——那是数据不是逻辑。
F2 依赖 §5 拍板。F3 是通往实盘的那一步，也是唯一需要真正新写执行数学的一步。

---

## 13. 逐条代码验证（2026-08-25 复核）

初稿是对着设计文档写的，本节是对着**代码**逐条核过之后的修订记录。
原则：**凡是代码里已经有的，一律改为扩展，不新建。**

### 13.1 修正表

| # | 初稿的说法 | 代码实况 | 修正 |
|---|---|---|---|
| 1 | C0 落 `core/run_context.py::RunContext` | **该文件与该类名已存在**——CLI 运行生命周期对象 | **名字冲突**。上提的类保留原名 `DecisionContext`，落 `core/decision_context.py`。两者职责正交，都保留 |
| 2 | C0′ 新建 `core/artifact.py`，"各模块自建 manifest" | `RunContext.write_manifest` 已产出 `manifest.json`（8 个字段 + `extras` 合并，已修过覆盖 Bug C3），`run_scope` 已保证四件套落盘 | **不新建**。加 4 个字段（约 15 行）+ 让 `ml/contract.py` 走 `run_scope`（约 10 行） |
| 3 | C5 ConstraintSet "❌ 全新" | `backtesting/optimization.py::OptimizationConstraints` 已有 5 项：`weight_bounds` / `max_position_count` / `industry_bounds` / `turnover_limit` / `target_volatility` | **是扩展不是新建**。与 `risk_model` 设计 §8.2 的"加 `factor_exposure_bounds` 约 5 行"一致 |
| 4 | C6 "Positions ❌ 无" | `backtesting/types.py::HoldingEntry(code, weight, shares)` **已同时带权重与股数**；另有 `HoldingSnapshot` / `TradeRecord(date, code, action, size, price, value)` | **类型已在**。"权重与持仓成对"在类型层已成立，缺的只是 `validate_positions` + 接线 |
| 5 | C10 Horizon "需新建" | 四条轴有三条已在代码里：`StrategyMeta.rebalance_days` / `StrategyMeta.holding_periods` / `V4Config.execution_lag`；另有两套调仓日程器 `backtesting/rebalancing.py` 与 `multi_asset.py::RebalanceCalendar` | **是归拢不是发明**。新 dataclass 收字段，`StrategyMeta` 旧字段从它派生（向后兼容），日程全部委托已有模块。净新增约 40 行 |
| 6 | C10 "日历已有" | 更准确：`trading_calendar` 是 `schemas/contracts/auxiliary.py` 里的**注册表契约**，`core/date_utils.py::dates_between` 是现成读取口（带 `bdate_range` 兜底） | 复用点写具体，别再"另起一个日历" |
| 7 | C9 泛化 `ETFInstrument` | 补充：`stock_info` 表已注册（`symbol/name/industry/list_date/delist_date`，主键含 `fetch_date`，**天然 as-of**）；`limit_up_pool` 表也已有 fetcher | `Instrument` = `stock_info` 读出来 + 按资产类别的**常量表**，**不需要新增任何数据同步** |
| 8 | C11 Account "❌ 全新，multi_asset 有雏形" | 现金/持仓循环、持仓与成交类型、gross/net 敞口、现金分配、最低持仓、成交量校验、涨跌停数据**七项全部已实现**（§4.5 表） | `execute_orders` 是**组装**，不是重写 |
| 9 | F1"把 `domain` 与 **`attribution`** 等游离包补进 tach" | **`attribution` 在 tach.toml 第 22 行**，初稿写错了 | 真正缺席的是 6 个：`strategies` / `api` / `data_quality` / `domain` / `notify` / `integrations` |

### 13.2 复核时新发现的两件事

**① `analysis_v2.strategies` 不在 `tach.toml` 里。**

比 `domain/` 那条严重得多。ADR-0003 宣布"策略唯一家"、ADR-0007 宣布"策略的唯一
形态"，而这个包的依赖方向从来没有被 tach 强制过——守住它的只有两条点名的 pytest，
且只挡 `ml` 一个方向。

**② `strategies ⇄ api` 是一条真实的循环依赖。**

```
strategies/hybrid_rotation.py:30      from analysis_v2.api.human_picks import ...
strategies/etf_momentum_gated.py:165  from analysis_v2.api import north_money_gate
strategies/etf_momentum_gated.py:175  from analysis_v2.api import _rsrs_gate_signal   ← 私有名
api/ 侧反向 import analysis_v2.strategies 共 5 处
```

`tach.toml` 第 2 行写着 `forbid_circular_dependencies = true`，但这两个包都没注册，
所以这条循环从未被报出。另有 `api → cli_commands`，按 ADR-0006 是层级倒置
（`api` 是门面，应被 `cli_commands` 消费）。

这两件事都不是本设计引入的新问题，而是**老问题第一次被看见**。处理原则：
**先让规则可见（补 tach 声明按现状写），再单独立项修违规**——不要在同一次改动里
既加规则又改代码。

### 13.3 复核后的改动量

| 位置 | 初稿估计 | 复核后 | 性质 |
|---|---|---|---|
| `core/` 新增文件 | 5 个 | **3 个**（+1 个待 §5 拍板） | `decision_context.py` 纯搬 · `instrument.py` 半搬 · `calendar.py` 归拢 |
| `core/run_context.py` | 新建 | **扩展 15 行** | 加 4 个 manifest 字段 |
| `ml/contract.py` | 未提及 | **改 10 行** | 两个落盘函数走 `run_scope` |
| `backtesting/` 新算法 | `execute_orders` + Positions + Account | **只有 `execute_orders` 的组装逻辑** | 七类零件全部已有 |
| `optimization.py` | C5 全新 | **加字段** | 与 `risk_model` §8.2 一致 |
| F0 净新增代码 | ~350 行 | **~120 行**，其中一半是常量表 | —— |

**真正的新算法仍然是零。**

---

## 附：这份框架和"目标"的关系

战略文档已经把目标定为**衍复路线**（周频、低换手、极致分散、强约束、强归因）。
本文的四个新契约恰好一一对应它对基础设施的要求：

| 衍复路线的特征 | 对应契约 |
|---|---|
| 周频预测 + 低换手调仓（两者不等） | **C10 Horizon**（`predict` 与 `rebalance` 分离） |
| 极致分散 4000+ 持仓 | **C5/C6**（n≈5000 的求解，形状不变） |
| 自研风险模型 | **C4**（已裁决落位） |
| 靠组合构建与风控纪律取胜 | **C8 ProductLineSpec**（一套模型 + 不同约束 = 不同产品线） |
| 归因与诊断做成差异化 | **C0' ArtifactRef** + **C11 Account**（没有血统与持仓明细，Pure Alpha 算不出也信不过） |

而"终局是自营实盘"这个拍板，把 C9/C11 从"将来要"变成"现在就要留位置"——
这正是 §7 存在的理由。
