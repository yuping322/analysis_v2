# 单策略收敛 · 详细技术修改方案（施工图）

> **状态**: 已执行（2026-09-01）· **日期**: 2026-09-01
> **执行结果见文末 §9「实际执行记录」** —— 有三处与本计划不同，都在那里说明
> **依据**: ADR-0014 · `docs/design/single_strategy_consolidation_design_20260901.md`
> **性质**: 逐文件、逐步骤的施工图。设计理由不在本文重复，只给"改哪个文件、改成什么、
> 怎么验、怎么回滚"。
> **已决策**: vectorbt **保持可选依赖**（C3）

---

## 0. 任务总览与依赖

```
W0  vectorbt 可选化落定          独立，最小，先做（约 30 行改动）
S0  搬迁到 portfolio_lab/        独立，可与 S1 并行
S1  因子合成 6 份 → 1 份         独立，可与 S0 并行
S2  StrategySpec 接口            依赖 S1
S2.5 修 strategy_compose 换手率  依赖 S2
S3  参数 → 一行结果的出口        依赖 S2
```

**一处更正**：上一版说合成有 5 份，复查后是 **6 份**——
漏了 `evaluation/statistics/composite/builder.py:45 build_composite`
（z-score 加权合成，389 行文件里的一个函数）。清单见 §3.1。

**每个任务一个独立提交**，提交信息里必须写清"哪些快照数值变了 / 全部未变"。

---

## W0 · vectorbt 保持可选，但失败要说人话

**问题**：`backtesting/engine.py:246` 的报错是
`"vectorbt not installed. Run: pip install analysis_v2[backtesting]"`，
而本仓库用 uv，正确命令是 `uv sync --extra backtesting`。
且这条报错只在 `single_factor_backtest` 入口抛，
经由 `cli_commands/backtest.py`（6 处）、`runner.py`（6 处）、`comparison.py`（4 处）、
`walk_forward.py`、`sparse_signal.py`、`multi_factor.py` 间接调用时，
用户看到的是一个没有上下文的 ImportError。

### 改动清单

| 文件 | 改什么 |
|---|---|
| `analysis_v2/backtesting/engine.py:247` | 报错文案改为：`"single_factor_backtest 需要可选依赖 vectorbt（事件驱动回测引擎）。安装：uv sync --extra backtesting。若只需权重矩阵回测，改用 backtesting.run_strategy_backtest（无需 vectorbt）。"` |
| `analysis_v2/backtesting/engine.py` 模块 docstring | 加一段：本模块是**可选**的事件驱动引擎；主执行路径是 `strategy_runner.execute_weights`（ADR-0005） |
| `analysis_v2/cli_commands/backtest.py` | 依赖 `single_factor_backtest` 的子命令，在 `--help` 文案末尾加 `（需 uv sync --extra backtesting）` |
| `docs/reference/cli_command_map.md` | 同步标注这些命令需要可选依赖 |
| `README.md` 安装章节 | 增一行：事件驱动回测需 `uv sync --extra backtesting` |

### 验收

```bash
# 未装 vectorbt 时，报错必须包含正确的安装命令
python -c "
from analysis_v2.backtesting.engine import single_factor_backtest
import pandas as pd
try:
    single_factor_backtest(pd.DataFrame({'close':[1.0]}), pd.Series([1.0]))
except ImportError as e:
    assert 'uv sync --extra backtesting' in str(e), e
    print('OK:', e)
"
```

**回滚**：单文件文案改动，`git revert` 即可。

---

## S0 · 搬迁到 `portfolio_lab/`

### S0.1 建包

新建仓库根目录 `portfolio_lab/`：

```
portfolio_lab/
├── __init__.py
├── README.md          写明：本包即将迁出到独立项目；
│                      analysis_v2 不得 import 本包；本包可以 import analysis_v2
├── portfolio/         ← analysis_v2/backtesting/portfolio/
├── risk_model/        ← analysis_v2/factors/risk_model/
├── optimization.py    ← analysis_v2/backtesting/optimization.py
├── attribution.py     ← analysis_v2/backtesting/attribution.py
├── attribution_report.py ← analysis_v2/backtesting/attribution_report.py
├── diagnostics.py     ← analysis_v2/backtesting/holdings_diagnostics.py
├── ml_portfolio/      ← analysis_v2/ml/platform/components/portfolio/
└── tests/             ← 见 S0.4
```

**根目录建文件需先征得同意**（CLAUDE.md 脚本开发规范第 5 条）——本方案已包含该请求。

### S0.2 逐模块 `git mv`（一模块一提交）

必须用 `git mv` 而不是删除后新建，否则 blame 断链。

| 顺序 | 源 | 目标 | 行数 |
|---|---|---|---|
| 1 | `analysis_v2/factors/risk_model/`（8 文件） | `portfolio_lab/risk_model/` | 1204 |
| 2 | `analysis_v2/backtesting/portfolio/`（6 文件） | `portfolio_lab/portfolio/` | 1330 |
| 3 | `analysis_v2/backtesting/attribution.py` + `attribution_report.py` | `portfolio_lab/` | 793 |
| 4 | `analysis_v2/backtesting/holdings_diagnostics.py` | `portfolio_lab/diagnostics.py` | — |
| 5 | `analysis_v2/backtesting/optimization.py` | `portfolio_lab/optimization.py` | 506 |
| 6 | `analysis_v2/ml/platform/components/portfolio/` | `portfolio_lab/ml_portfolio/` | — |

顺序理由：1 是叶子（只 import `core.utils` / `core.registry`），2 依赖 1，3/4 依赖 1，
5 独立但调用点最多（放后面单独处理），6 依赖 2。

### S0.3 断链（逐处，已全部扫描确认）

| 位置 | 现状 | 改成 |
|---|---|---|
| `strategies/config.py:54-55` | `if TYPE_CHECKING: from ...portfolio.constraints import ConstraintSet` | **删除** |
| `strategies/config.py:176` | `constraints: ConstraintSet \| None = None` | **删除字段** |
| `strategies/_runtime/fields.py:30` | `from ...portfolio.constraints import ConstraintSet` | **删除** |
| `strategies/_runtime/fields.py:188-201` | T3 `register_field(FieldSpec(name="constraints", ...))` | **删除整段注册** |
| `backtesting/attribution.py:24` | `if TYPE_CHECKING: from ...risk_model.model import RiskModel` | 随文件一起搬，改前缀 |
| `backtesting/holdings_diagnostics.py:36` | 同上 | 同上 |
| `core/exceptions.py:56` | docstring 提到 `backtesting/portfolio/diagnostics.py` | 改文字为 `portfolio_lab/portfolio/diagnostics.py` |
| `core/utils.py:657` | docstring 提到 `factors/risk_model/factor_returns.py` | 改文字为 `portfolio_lab/risk_model/factor_returns.py` |
| `backtesting/__init__.py` | 13 处 optimization 相关导出 | **删除这些导出** |
| `analysis_v2/__init__.py` | 5 处 optimization 相关导出 | **删除这些导出** |
| `cli_commands/backtest.py:1440-1478` | `_cmd_optimize` 实现 | **删除函数体**，见 S0.5 |
| `cli_commands/backtest.py:2057-2066` | `optimize` 子命令注册 | **删除**，见 S0.5 |
| `factors/risk_model/registry.py:21-32` | `BARRA_TEN_STYLE_FACTORS` 引用 FactorRegistry 名字 | 保持不变。搬过去后由 `portfolio_lab` 通过 `analysis_v2.api` 解析这些名字——**这是允许的正向依赖** |

**注意 `factors/risk.py:122` 不是调用点**：它有一份自己的 `_ledoit_wolf_shrinkage`
（与 `optimization.py:16` 重复的第 2 份）。搬迁**不影响**它；这份重复留作
S1 之后的独立清理项，本期不动。

### S0.4 搬测试

| 源 | 目标 |
|---|---|
| `tests/backtesting/test_portfolio_builder.py` `test_portfolio_diagnostics.py` `test_portfolio_scale.py` `test_portfolio_product_lines.py` `test_constraint_translation.py` `portfolio_fixtures.py` | `portfolio_lab/tests/` |
| `tests/backtesting/test_attribution_report.py` `test_multi_period_attribution.py` `test_holdings_diagnostics.py` | `portfolio_lab/tests/` |
| `tests/contract/test_constraint_set.py` | `portfolio_lab/tests/` |
| `tests/risk/test_risk_model_*.py`（5 个） | `portfolio_lab/tests/` |
| `tests/ml_platform/test_portfolio.py` | `portfolio_lab/tests/` |

`tests/risk/` 下的 `test_risk_position_contract.py` / `test_risk_volatility_contract.py` /
`test_stress_scenarios.py` **不搬**——它们测的是 `backtesting/risk_*.py`（回测诊断），
不是风险模型。

### S0.5 CLI 处置

`analysis-v2 backtest optimize`（`docs/reference/cli_command_map.md:307` 已登记）
是组合优化命令，按 ADR-0014 属范围外。

- 删除子命令与 `_cmd_optimize`
- `docs/reference/cli_command_map.md:307` 删除该行，并在文首"已退役命令"处补记一行
- `tests/test_cli_registration.py:41` 断言的是**顶层 domain 数 = 31**，
  删子命令**不影响**该断言（`backtest` domain 仍在）——不要去改这个数字

### S0.6 配置与护栏

| 文件 | 改动 |
|---|---|
| `tach.toml:1` | `exclude` 列表加 `"portfolio_lab"` |
| `pyproject.toml:140` | `include = ["analysis_v2*"]` 已排除 `portfolio_lab`，**无需改动**（确认即可） |
| `pyproject.toml` pytest 配置 | `testpaths` 显式限定为 `tests`，确保主 CI 不收集 `portfolio_lab/tests` |
| `tests/test_architecture.py` | **新增** `test_no_portfolio_lab_import`（见下） |

```python
def test_no_portfolio_lab_import():
    """ADR-0014 硬规则 1：analysis_v2 不得依赖 portfolio_lab（单向，且方向是没有依赖）。"""
    root = Path(__file__).resolve().parents[1] / "analysis_v2"
    offenders = [
        f"{p.relative_to(root.parent)}:{i}"
        for p in root.rglob("*.py")
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
        if re.match(r"\s*(from portfolio_lab|import portfolio_lab)", line)
    ]
    assert not offenders, f"analysis_v2 不得 import portfolio_lab: {offenders}"
```

### S0 验收

```bash
# 1. 主链不依赖暂存包
pytest tests/test_architecture.py::test_no_portfolio_lab_import -q

# 2. 死字段消失
! grep -rn "constraints" analysis_v2/strategies/config.py analysis_v2/strategies/_runtime/fields.py

# 3. 主 CI 不再收集搬走的测试
pytest tests -q --collect-only | grep -c "test_portfolio_builder"   # 期望 0

# 4. 全量回归：新增失败数必须为 0
pytest tests -q -m "not slow"
```

**回滚**：每个 `git mv` 一个提交，逐个 `git revert`。断链改动（S0.3）与搬迁分开提交，
这样"搬错了"和"链断错了"可以分别回退。

---

## S1 · 因子合成 6 份 → 1 份

### 3.1 六份实现的完整清单（复查后更正）

| # | 位置 | 算法 | 处置 |
|---|---|---|---|
| 1 | `strategies/_runtime/weight/compose.py`（1196 行） | equal(141) / ic_weighted(230) / ir_weighted(289) / rolling_ic(346) / risk_parity(410) / inverse_vol(471) / corr_penalized(601) / return_drawdown_ratio(738) / cap_weights(943) / decay_gated(1118) | 算法体**下沉**，原文件留适配器薄壳 |
| 2 | `backtesting/strategy_compose.py:161 compose_factors`（782 行文件） | equal / ic_weighted / rank_composite / **pc1_anchor** / **pca_ridge** / regime_conditional | 前 3 映射到新 op；pc1/pca_ridge **迁入新包**；regime_conditional 是分支调度不是合成，留原地改调 `combine()` |
| 3 | `backtesting/multi_factor.py:61-70` | `weight_scheme` ∈ {equal, ic_ir, ic_ir_v2} | 映射成 `CombineSpec(op=...)` |
| 4 | `ml/platform/components/fusion/weighted_combiners.py:143/180/216` | ICWeighted / IRWeighted / RollingICWeighted | 内部改调 `combine()`；删 fork 算法体 |
| 5 | `factors/cross_section_ops.py:88 build_composite` | rank 加权 | 薄壳转发 |
| 6 | **`evaluation/statistics/composite/builder.py:45 build_composite`** | z-score 加权（`Σ z_i·w_i / Σw`） | 薄壳转发到 `CombineSpec("equal")` + `standardize="zscore"` |

**注意同名不同物**，迁移时别搞混：
`factors/jq.py:68 build_composite` 是 #5 的转发壳；
`factors/composite/gated_builder.py:360 build_composite_from_config` 是配置装配，不是合成算法。

### 3.2 新包骨架

```
analysis_v2/factors/combine/
├── __init__.py        combine / list_ops / CombineSpec / CombineOp / register_op
├── spec.py            CombineSpec
├── registry.py        CombineOp 协议 + 注册表
├── standardize.py     ← 平移 strategies/_runtime/weight/standardize.py（4 个函数）
└── ops/
    ├── linear.py      equal
    ├── ic.py          ic_weighted / ir_weighted / rolling_ic
    ├── vol.py         risk_parity / inverse_vol
    ├── corr.py        corr_penalized
    ├── perf.py        return_drawdown_ratio
    ├── decompose.py   pc1_anchor / pca_ridge          ← 来自 #2
    └── decorators.py  cap_weights / decay_gated
```

### 3.3 签名改造（这是整个 S1 的技术核心）

**改前**（`strategies/_runtime/registry.py`）：

```python
def __call__(self, factor_panels, returns_panel, close_panel, meta: Any, **kwargs) -> DataFrame
```

**改后**（`factors/combine/registry.py`）：

```python
def __call__(
    self,
    panels: Mapping[str, pd.DataFrame],
    *,
    factor_weights: Mapping[str, float] | None,
    spec: CombineSpec,
    returns: pd.DataFrame | None,
    close: pd.DataFrame | None,
) -> pd.DataFrame: ...
```

**机械替换规则**（实测 `meta` 在 1196 行里只被读了 3 个字段，共 10 处）：

| 原表达式 | 新表达式 |
|---|---|
| `meta.directional_weights or meta.weights` | `factor_weights` |
| `meta.weight_compose.op` | `spec.op` |
| `meta.weight_compose.window` / `.min_periods` / `.clip_ic` | `spec.window` / `spec.min_periods` / `spec.clip_ic` |
| `kwargs["gamma"]` 等 T9 专属参数 | `spec.extra["gamma"]` |
| `close_panel`（仅 vol 族 `_close_panel_vol` 用，compose.py:404） | `close`（保留为显式可选入参，**不改算法**） |

**一处必须切断的反向依赖**：`compose.py:1008` 的
`compute_decay_multipliers(monitor: DecayMonitor)` import 了
`strategies.risk.decay_monitor`（Layer 1 → Layer 2.5，方向违规）。
改为结构化协议，运行时行为不变：

```python
# factors/combine/ops/decorators.py
class DecayVerdictSource(Protocol):
    def evaluate_against_value(self, *args: Any, **kwargs: Any) -> Any: ...
```

调用方（策略层）继续传 `DecayMonitor` 实例。

### 3.4 六个旧家的薄壳写法

| 旧家 | 薄壳做法 | 调用点数（实测） |
|---|---|---|
| 1 `compose.py` | 保留 `@register_compose` 注册名与 `resolve_compose_op`；每个 op 类的 `__call__` 变成"拆 meta → 调 `combine()`" | 依赖它的模块 8 个（`protocol.py` / `config.py` / `compiler.py` / `conditional/dispatch.py` / `production/__init__.py` / `regime/__init__.py` / `_runtime/registry.py` / `_runtime/fields.py`）+ 9 个测试文件 |
| 2 `compose_factors` | 函数体改为按 `scheme` 构造 `CombineSpec` 后调 `combine()` | `factor_gauntlet.py`（5）、`factors/composite/dedup_research.py`（1）、`tests/test_strategy_compose.py`（13） |
| 3 `multi_factor.py` | 三个 `elif` 分支改为查表映射 | `backtesting/__init__.py` 等 |
| 4 fusion combiners | `ComponentBase` 外壳保留（`ml/platform` 的组件协议），内部算法改调 `combine()` | ml 内部 |
| 5 `cross_section_ops.build_composite` | 保留签名，函数体一行转发 | `strategies/production/c7.py:61`、`strategies/composite/combined.py:24`、`ml/platform/components/backtest/long_only.py:34`、`factors/jq.py:69` |
| 6 `evaluation/.../builder.py:45` | 保留签名，函数体转发（注意它的入参是**已 z-score 的面板** + 嵌套 weights dict，需在壳内摊平） | `evaluation/statistics/composite/` 包内 4 处 |

### 3.5 删除项

- `strategies/_runtime/weight/_fusion_adapter.py`（整文件）——它是 #1 与 #4 分叉的
  漂移检测器，分叉消失后无存在意义
- `tests/strategies/test_fusion_ops.py` 中针对漂移检测器的用例（**只删这部分**，
  算子本身的用例保留并改指向新包）

### 3.6 验收：黄金快照（S1 的全部价值在此）

参照 `tests/backtesting/test_engine_parity.py` 的做法，新建
`tests/factors/test_combine_parity.py`：

```python
# 固定种子合成面板：5 个因子 × 300 日 × 60 只
# 对 6 个旧入口 × 各自支持的算法，冻结迁移前的输出数值
RTOL, ATOL = 1e-9, 1e-12
```

**执行纪律**：

1. 迁移**前**先跑一次，把快照写进文件并**单独提交**（这一提交不含任何逻辑改动）
2. 迁移后同一批快照必须全绿
3. **任何一个对不上就停下来查，不要顺手接受新值**——若确认是"本来就在漂"
   （#1 与 #4 的已知分叉），必须在提交信息里逐值记录 before/after 与原因

架构护栏，加进 `tests/test_architecture.py`：

```python
def test_combine_is_layer1_pure():
    """factors/combine/ 不得依赖任何上层。"""
    # 禁止 import: analysis_v2.strategies / backtesting / ml / evaluation

def test_no_new_factor_combine_implementation():
    """除 factors/combine/ 外，不得再出现新的因子加权合成实现。"""
    # 机械判据：strategies/ backtesting/ ml/ 下不得出现
    # "对 factor panel 逐个乘权重再相加" 的模式（以 spearmanr + 权重归一 为特征）
```

### S1 验收命令

```bash
pytest tests/factors/test_combine_parity.py -q          # 全绿且数值未变
pytest tests/strategies tests/test_strategy_compose.py -q
pytest tests/test_architecture.py -q
! test -f analysis_v2/strategies/_runtime/weight/_fusion_adapter.py
```

**回滚**：快照提交先行，算法下沉一个 op 一个提交，逐个可回退。

---

## S2 · `StrategySpec` 接口

### 4.1 新增文件

```
analysis_v2/strategies/spec.py        AlphaSpec / ModelSpec / SelectionSpec / RunSpec / StrategySpec
analysis_v2/strategies/build.py       build_alpha / build_weights / execute / run
```

字段定义见设计文档 §2.2 与 §2.3a，此处不重复。

### 4.2 三段实现落点

| 段 | 函数 | 内部委托 |
|---|---|---|
| 打分 | `build_alpha(spec.alpha, ctx) -> DataFrame` | `CombineSpec` → `factors.combine.combine()`；`ModelSpec` → `ml.models` + `ml.rolling_walk_forward`，产出 ScorePanel |
| 选股配权 | `build_weights(alpha, spec.selection, ctx) -> DataFrame` | 股票池/剔除走 `data/providers`（T5）；`weighting="equal"` 走**唯一一份** top-k 等权实现 |
| 执行 | `execute(weights, spec.run, ctx) -> ExecutionResult` | `backtesting.strategy_runner.execute_weights`（ADR-0005，不改） |

### 4.3 顺带消灭"等权买前 k 只"的重复

实测重复点（设计文档 §五-5 已列）：

| 位置 | 处置 |
|---|---|
| `strategies/protocol.py:92-93` | 删除本地实现，改调 `_runtime/selection.py` |
| `strategies/_runtime/selection.py:34-35` | **保留为唯一实现**，`build_weights` 也调它 |
| `templates.py:28,61`、`curated_combo.py:78`、`etf_momentum_gated.py:262`、`etf_timing_gated.py:275,495`、`industry_rotation.py:260`、`rfscore7_pb10_strategy.py:421` 等 ~8 处内联 | 逐个改调同一函数；**每改一处跑一次该策略的回测快照** |

`protocol.py:92-93` 与 `_runtime/selection.py:34-35` 是**逐字相同的两行**，先合这一对。

### 4.4 与 `StrategyMeta` 的并存

1. 新增 `StrategySpec`，`StrategyMeta` **不动**
2. 写 `strategies/spec.py::from_meta(meta) -> StrategySpec`（字段是子集关系，机械映射）
3. `WeightedCompositeStrategy.generate()` 内部改走 `build_alpha → build_weights`，
   **外部构造签名不变**（107 个存量调用点一行不改）
4. 存量策略逐个迁移，每迁一个跑一次逐值快照
5. 全部迁完再删 `StrategyMeta`——**不在 S2 内做**，不设时限

### 4.5 需要新写的 ADR

ADR-0007 说"策略的唯一形态是 `Strategy` 协议、策略作者实现 `generate()`"。
S2 之后策略作者改为声明 `StrategySpec`，`generate()` 变成固定装配。
**与 S2 实现一起提交一条新 ADR 修订这一条**（`generate() -> weights` 的对外形态不变）。

### S2 验收

```bash
pytest tests/strategies -q                 # 等权路径逐值不变
pytest tests/test_strategy_migration -q
# 三段可分别单测
pytest tests/strategies/test_spec_three_stage.py -q   # 新增
```

---

## S2.5 · 修 `strategy_compose` 的换手率

**问题**（设计文档 §4.2）：`backtesting/strategy_compose.py:497 _backtest_default`
把多因子合成分数当"一个因子"喂给事件驱动的 `single_factor_backtest`，
返回字典里 `"turnover": 0.0` 是**写死的常量**——这条路的成本被系统性低估。

**改法**：多因子策略回测不再借道事件驱动引擎。
`_backtest_default` 内部改为：合成分数 → `build_weights`（S2 产物）→
`run_strategy_backtest`，换手率与成本口径与主链一致。

**数值会变，且是有意变化**：换手率从恒为 0 变成真实值，成本随之上升，
夏普会下降。按 ADR-0005 的纪律，在提交信息里写清 before/after 具体数值，
并更新 `tests/test_strategy_compose.py` 的相关断言。

**保留**：`_simulate_long_short`（多空路径）本期不动；
`single_factor_backtest` 本身不动（W0 已说明它是可选的事件驱动引擎）。

---

## S3 · 一组参数 → 一行结果

### 6.1 API 层

```python
# analysis_v2/api/strategy_eval.py
def eval_strategy(spec: StrategySpec, ctx: DataContext) -> StrategyReport: ...
def sweep(spec: StrategySpec, grid: Mapping[str, Sequence[Any]]) -> pd.DataFrame: ...
```

`sweep` 返回一行一个参数组合，列固定为：

```
alpha | 参数 | 年化 | 夏普 | 最大回撤 | 换手 | 成本 | 样本内/外标记
```

**"样本内/外标记"列是必须的**：`ic_weighted` / `ir_weighted` 的 docstring
（`compose.py:6-12`）自己写明是 **IN-SAMPLE**；`ModelSpec` 若未走滚动训练同理。
不标出来就会拿样本内的数去和样本外的比。

### 6.2 CLI

```bash
analysis-v2 strategy eval \
    --alpha momentum_v1 \
    --params ic_window=60,halflife=20 \
    --universe csi500
```

- 落点 `analysis_v2/cli_commands/strategy_commands.py`（已存在的 domain，不新增 domain）
- `tests/test_cli_registration.py:41` 的 domain 数 31 **不变**
- `docs/reference/cli_command_map.md` 新增登记行

### 6.3 结果落盘

按 CLAUDE.md 的路径常量：`TEMP_EVALUATION_DIR`（`data_cache/temp/evaluation/`），
禁止硬编码路径。每次 sweep 落一个 parquet + 一份 `spec` 的 JSON 快照（可溯源）。

---

## 7. 全局验收（三个任务都完成后）

```bash
# 1. 分层与边界
pytest tests/test_architecture.py -q

# 2. 数值不变（除 S2.5 有意变化外）
pytest tests/factors/test_combine_parity.py tests/backtesting/test_engine_parity.py -q

# 3. 全量
pytest tests -q -m "not slow"

# 4. 静态
ruff check . && mypy analysis_v2/
```

**棘轮**：仓库对 ruff / mypy 有债务棘轮基线（`ci` 相关提交多次调整），
每个任务完成后若基线下降，同步下调基线并在提交信息注明实测值。

---

## 8. 开工前需要你确认的两件事

| # | 事项 | 说明 |
|---|---|---|
| **P1** | **同意在仓库根目录新建 `portfolio_lab/`** | CLAUDE.md 规定"任何在项目根目录创建文件的操作需先征求同意"。这是 S0 的第一步，不同意则需改为 `analysis_v2/_staging/` 方案（代价：tach/mypy/pytest 都要写例外） |
| **P2** | **S2.5 的数值变化可接受** | 修完换手率后，走 `strategy_compose` 的历史回测数字会变差（因为之前少算了成本）。这是修正不是回归，但历史报告里的数字会对不上 |

---

## 9. 实际执行记录（2026-09-01）

按 W0 → S0 → S1 → S2 → S2.5 → S3 的顺序全部执行完毕，8 个提交。
下面只记与本计划**不一致**的地方与实测数字，一致的部分不重复。

### 9.1 已完成

| 任务 | 提交 | 结果 |
|---|---|---|
| W0 | `fix(backtesting): vectorbt 保持可选依赖…` | 报错文案 + 六个调用点标注 + README 安装章节 |
| S0 | `refactor(portfolio_lab): 组合构建层整体移出主链` | 约 4900 行移入 `portfolio_lab/`，13 处断链，17 个测试文件搬迁，护栏就位 |
| S1-a | `test(factors): 冻结因子合成的黄金快照` | 6 个入口 20 条路径的标尺，**无逻辑改动**的独立提交 |
| S1-b | `refactor(factors): 因子合成算子下沉到 factors/combine` | 1196 行 10 个算子下沉，数值逐值不变 |
| S1-c | `refactor(factors): 收编第 5、6 份合成实现` | rank_weighted / zscore_weighted 收编 |
| S2 + S3 | `feat(strategies): StrategySpec 三段接口 + 参数扫描出口` | 四个 dataclass + 三段装配 + sweep |
| S2.5 | `fix(backtesting): strategy_compose 不再借道事件驱动引擎` | 换手率 0.0 → 8.2（实测） |
| S3-cli | `feat(cli): analysis-v2 strategy eval` | 参数网格 + 结果落盘 + spec 快照 |

### 9.2 与计划不一致的三处

**① `ml/platform/components/portfolio/optimizer.py` 没搬走。**
计划 §3.2 写的是整个 `ml/platform/components/portfolio/` 一并搬。实际只搬了
`qp_optimizer.py`——`optimizer.py`（255 行）是 `TopNEqualWeightOptimizer` /
`EqualWeightPortfolioComponent`，属于 top-k 等权**建仓层**而非组合优化，
且 `ml/build_weights.py` 依赖它。`tests/ml_platform/test_portfolio.py` 按同一条线
拆成两份。

**② `decay_gated` 留在策略层，没进 `factors/combine/`。**
计划 §3.3 说把它的 `DecayMonitor` 依赖改成结构化协议注入就能下沉。实际做不到：
它要**构造** `StrategyMeta(name=fname)` 喂给 `monitor.evaluate_against_value`，
依赖两个 Layer 2.5 类型，不是一个可注入的接口。改为新建
`strategies/_runtime/weight/decay_gate.py`，从策略层把自己注册进 Layer 1 的
共享注册表，架构守卫里给它一条**具名豁免**。"一种算法一份实现"没有破——
被它包装的算子仍然全部来自 `factors/combine`。

**③ 合成只收敛了 3 份，不是 6 份；`_fusion_adapter.py` 没删。**
`strategy_compose` 的 `_compose_ic_weighted`、`multi_factor` 的 `ic_ir`、
ml fusion 的三个 causal combiner 都依赖
`evaluation.statistics.FactorEval.ic`，而 `tach.toml:80` 声明的方向是
`evaluation → factors`——反向依赖会成环。收编它们必须先决定**IC 口径的唯一
来源**（现存三份：`factors/combine/ops.py::_cross_section_ic`、
`core/ic_core.py`、`FactorEval.ic`），而统一口径**可能改变数值**，
这是一个需要拍板的决策，不适合在搬迁提交里顺手做。

因此 `_fusion_adapter.py` 漂移检测器**继续保留**：ml fusion 那份 fork 还在，
现在删掉等于在分叉仍存在时撤掉安全网。

### 9.3 黄金快照抓到的真 bug

S1 下沉时把参数 `meta` 机械改名为 `spec`，与算子内**已有的同名局部变量**
`spec`（指 `weight_compose`）撞了名，导致 `risk_parity` / `rolling_ic` /
`return_drawdown_ratio` 三处读错对象——`risk_parity.first_row` 从
`0.7408368605252431` 变成 `0.0`。快照当场拦下，改局部变量为 `wc` 修复。

**这是"先立标尺再动刀"唯一一次真正兑现价值的时刻**，也是为什么 §3.6 那句
"任何一个对不上就停下来查，不要顺手接受新值"必须写死在纪律里。

### 9.4 全量回归的失败甄别

全量跑（`pytest tests -m "not slow"`，43 分钟）：**9094 passed / 43 failed**。
43 条逐条甄别（方法：把失败清单在 `git worktree` 里对着改动前的基线再跑一遍）：

| 类别 | 条数 | 说明 |
|---|---|---|
| 基线也失败（既有问题） | 30 | 数据/环境依赖为主：`test_concept_industry_mapping`(7)、`test_oscillator_deprecation`(4)、`test_stock_pool_pit`(3)、`test_field_cmds`(3)、`test_etf_timing_*`(7) 等 |
| 全量顺序污染 | 10 | 单独跑全绿（`test_synergy_factor`(4)、`test_cond_ic_fixes`(2)、`test_registration`、`test_recent_modifications_v2`、`test_equivalence_style_quality`、`test_group_rolling_fixes`） |
| **本次真引入** | **3** | 已修，见下 |

三条真引入的，都不是"加白名单绕过"能了事的，都补了正确的公开面：

1. `test_cli_deep_imports_frozen` —— `_cmd_eval` 深入 import 包内部路径。
   补公开面而不是加白名单：`analysis_v2/strategies/__init__.py` 导出
   `StrategySpec` 一族与三段函数，`analysis_v2/api/__init__.py` 导出
   `sweep` / `eval_strategy`（`api/` 本就是 ADR-0006 的稳定门面，S3 出口
   本来就该挂这里）。
2. `test_no_new_write_parquet_bypass` —— 扫描结果 `to_parquet` 绕开了
   `StoreManager` 的 schema 校验。扫描结果是实验性输出、没有登记表 schema，
   改写 CSV（一行一个参数组合，量小且要人读，CSV 更合适）。
3. `test_docs_task_commands` —— `docs/tasks/research_loop.md:180` 引用了已
   随 ADR-0014 退役的 `analysis-v2 backtest optimize`。替换为
   `analysis-v2 strategy eval`，正好是它在新定位下的对应命令。

**这三条都是仓库既有的架构守卫抓到的**——不是靠人眼复查。这也说明那批守卫
（CLI 深 import 冻结、parquet 写入路由、手册命令存在性）是有效的。

### 9.5 棘轮与验证

| | 起点 | 终点 |
|---|---|---|
| ruff | 9316 | 9315 |
| mypy | 2233 | 2215 |

`portfolio_lab/tests` 110 passed；主链全量 9094 passed（失败甄别见 §9.4）。

### 9.6 下一步（需要拍板后才能继续）

1. **IC 口径的唯一来源** —— 决定了 §9.2③ 那三份合成能不能收编，
   以及 `_fusion_adapter.py` 能不能删。可能改变数值，需要先跑一次
   "统一前 vs 统一后"的对照表再决定。
2. **模型口径 alpha 接线** —— `build_alpha` 对 `ModelSpec` 目前抛
   `NotImplementedError` 并指明 ScorePanel 契约。接线需要把
   `ml/rolling_walk_forward.py` 的滚动训练接到 `AlphaSpec.combine`。
3. **`StrategyMeta` 退场** —— `from_meta` 已能机械映射全部存量策略
   （有测试保证），但 107 个调用点的逐个迁移尚未开始，不设时限。
