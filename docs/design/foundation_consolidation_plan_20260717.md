# analysis_v2 基础库化：评估归一 + 表达式统一 + mining 退役 + api 门面
> **状态**: 设计定稿待执行 | **类别**: 架构收敛 | **创建**: 2026-07-17 | **修订**: v2（代码级细化）

v2 修订说明：基于逐文件代码审读，修正了 v1 的四处误判（见 §2.6），并把每个
Phase 细化到文件级处置表与函数级 API 设计。

## 1. 背景与定位

两仓分工（另见 qsearch 侧约定）：

```
qsearch      = 因子发现实验室（搜索 + 初筛 + 治理台账），海量临时代码，用完即弃
analysis_v2  = 稳定基础库 + 策略宿主
               下半部（core/data/factors/evaluation/backtesting）经 api 门面服务 qsearch
               上半部（strategies/ml/cli_commands）为自有应用，不对 qsearch 暴露
```

四条边界硬规则：

1. qsearch → analysis_v2 只准 `from analysis_v2.api import ...`，门面之外不承诺稳定
2. analysis_v2 永远不 import qsearch（test_architecture 加守护）
3. qsearch 不产生持仓/订单/回测真值；回测数字统一走 api 的 `backtest_weights`
4. 因子数据走文件契约（schema + manifest + as-of 纪律）

mining 退役原则（已拍板）：**直接删除，不做长期兼容层**，历史代码从 git 历史找回
（Phase 0 打 tag `pre-mining-retirement` 作锚点）。

## 2. 代码级调研结论（2026-07-17，逐文件审读）

### 2.1 Walk-Forward 全景：8 份实现，分属三个合法层次

审读后发现 WF 不是"7 份重复"，而是**三个层次、每层只应有一份**：

| 层次 | 用途 | 实现 | 判定 |
|---|---|---|---|
| **回测级**（weights→Sharpe） | 发证的收益侧 | `backtesting/walk_forward.py`：`walk_forward_backtest` + `purged_walk_forward_backtest`（purge+embargo），`generate_oos_certificate` 的主干 | **已是 canonical，本期不动** |
| **IC 级**（因子面板→分窗 IC/IR） | 因子筛选/验证 | ①`ml/platform/evaluators/walk_forward.py::walk_forward_eval`（滑窗、train/val IR、drop、consistency、passed——语义最完整）②`api.walkforward`（固定两段 IS/OOS）③④`mining/walk_forward{,_eval}.py` | **收敛点**：新建 canonical（§4.2），③④随 mining 删除 |
| **模型级**（嵌套 OOF 训练验证） | ML 训练 | ①`ml/platform/evaluators/walk_forward_oof.py`：`WalkForwardSplitter`（expanding+embargo+step，验证完善）+ InnerLoopTuner + OOFPredictor + FinalHoldoutPartition——**全仓零消费者**②`ml/pipelines/walk_forward.py`（训练器，有消费）③`ml/rolling_walk_forward.py` | ①的 Splitter 是唯一值得收割的原语，迁入 canonical；其余训练器保留在 ml |
| （诊断） | 过拟合检测内部 | `statistics/robustness/overfitting.py::OverfittingDetector._walk_forward_test`（私有 OOS-ratio 诊断） | 保留为 Detector 内部件，不对外 |

v1 误判修正：`robustness/overfitting._walk_forward_test` 不适合当 canonical
（它只算 OOS/IS ratio，无分窗明细/门禁语义）；真正的语义母本是 ml 侧
`walk_forward_eval` + `walk_forward_oof.WalkForwardSplitter` 的组合。

### 2.2 评估内核：statistics/ 已有目标分类学，收敛有既定模式

`evaluation/statistics/` 已重组出子包分类学：`ic/`、`significance/`（fdr/dsr/
thresholds）、`robustness/`（overfitting/anti_overfit/pbo/adversarial/decay）、
`composite/`、`scoring/`、`factor_quality/`、`regime/`、`discipline/`…
顶层 `fdr.py`/`overfitting.py` 均已是 DeprecationWarning shim（收敛模式有先例，
新增 shim 照抄该模式）。

关键入口（api 门面的委托对象）：

| 内核 | 签名（实测） | 状态 |
|---|---|---|
| `statistics/facade.py::FactorEval` | 全静态方法：`ic(factor, returns, method, min_stocks)→Series`、`ir`、`ic_summary`、`ic_decay`、`quality`、`long_short`、`significance` | 无状态面板进出，直接可用 |
| `core/fast_ic.py::fast_ic_eval` | `(panels: dict[str,DataFrame], rets, min_dates=20, min_stocks=50) → DataFrame`（每因子一行：IC/IR/p 值/decay/spread/turnover/score） | **快档初筛的无状态内核**。注意：`fast_batch_evaluator.run_factor_pool` 是它的**有状态外壳**（自己读 cache、写 CSV），api 委托内核而非外壳 |
| `significance/fdr.py::FDRController` | 多重检验控制 | 可用 |
| `reporting/oos_certificate.py::generate_oos_certificate` | `(factor_panel, close_panel, *, config: OOSValidationConfig, backtest_fn) → OOSCertificate`；`OOSGateConfig(min_windows=3, min_oos_sharpe=0.3, max_decay=0.7, min_direction_consistency=0.6)`；内部走 `purged_walk_forward_backtest` | **全档发证已实现**，注意输入是 close 面板（非 returns） |
| `backtesting/strategy_runner.py::execute_weights` | `(weights, returns, *, costs: TradingCosts, execution_lag=1) → ExecutionResult{gross_returns, net_returns, cost, turnover, executed_weights}` | 回测真值唯一原语（ADR-0005） |
| `factors/expression/evaluator.py` | `is_safe(expr)→bool`（白名单 AST）；`evaluate_panel_expression(expr, panel, raw_columns=None)→Series`。注意：不安全表达式**静默返回全 NaN**（门面层要改为显式报错，§4.3） | 唯一表达式引擎 |
| `core/factor_cache.py::FactorCache.list_available_with_dates(start,end)` | 轻量 schema 扫描 → `{factor: {first_date, last_date, n_dates}}` | manifest 的现成内核 |

### 2.3 ml/platform/evaluators 消费者审计（逐文件实测）

| 文件 | alpha_lab 之外的消费者 | 处置 |
|---|---|---|
| `metrics_daily.py` | `components/backtest/rolling_backtest.py`、`components/factor_eval.py` | **保留** |
| `stability.py` | `components/factor_eval.py` | **保留** |
| `walk_forward_oof.py` | **零消费**（含内嵌 `test_walk_forward_oof.py`） | Splitter 收割进 canonical 后删除 |
| `multi_period.py`、`anti_overfit_wrap.py`、`grade_thresholds.py` | **零消费** | 直接删除 |
| `v2_metrics.py` | 仅 tests + test_architecture spearmanr 白名单 | 删除 + 白名单同步清理 |
| `walk_forward.py`、`dedup.py`、`full_evaluator.py`、`a_plus_grader.py`、`backtest_runner.py`、`config.py`、`freshness.py`、`pool_grader.py`、`redundancy.py`、`capacity.py`、`bootstrap.py`、`attribution.py` | 全部只被 alpha_lab 管道/CLI/其测试消费 | 随 alpha_lab 删除 |

### 2.4 表达式引擎：退役即统一

| 引擎 | 消费者 | 处置 |
|---|---|---|
| `factors/expression/`（3,248 行，Python+MyLanguage 双前端、TDX/ts_*/cs_*/WQ phase2 算子、panel 白名单） | 18 处 | **唯一引擎** |
| `ml/platform/primitives/expression.py::safe_eval_factor`（263 行小写方言） | 全部在 alpha_lab 轨道（evaluator/backtest/a_plus_grader/rolling_backtest*/cli alpha_lab） | 随 alpha_lab 删除（*rolling_backtest 若保留需先摘除该 import，见 §4.1 audit 步骤） |
| mining 内 4 处裸 eval（`genetic.py:297-309`、`discovery.py:84`、`ensemble.py:56`、`walk_forward_eval.py:50` 的 pandas.eval） | mining 内部 | 随 mining 删除 |

### 2.5 注册表与面板构建

- 注册表：`mining/champion_registry.py` 与 `ml/platform/registry/champion_registry.py`
  （vendored，已漂移：前者多 `a_plus_score` 字段）+ `a_plus_registry.py`；
  **strategies/backtesting 零消费**（仅一处 display 字符串）→ 全部随退役删除，
  台账职能归 qsearch governor
- 面板构建：`core/FactorCache` 为 canonical；`mining/factor_panel.py`、
  `mining/explore/panel.py`（664 行 duckdb 版）随 mining 删；
  `ml/data_loader.py`（ML 训练用）保留

### 2.6 v1 误判修正（执行时的四个坑）

1. **`ml/platform/registry/` 不能整目录删**：其 `__init__.py` 内含
   **`ComponentRegistry`**（整个 platform 组件框架的 L0 单例）。只删
   `champion_registry.py`、`a_plus_registry.py` 两个文件，并摘除 `__init__.py`
   尾部（约 :125 起）对它们的 re-export
2. **`mining/weekly_pipeline.py` 不是挖掘代码**：它编排的是
   `evaluation.statistics.composite.run_composite_research` +
   `fast_batch_evaluator.run_factor_pool`，属评估周报管道，错放在 mining
   → **迁移**至 `evaluation/reporting/weekly_pipeline.py`（顺手把 `OUT_BASE`
   的手工路径拼接改为 `core.config` 常量），CLI `mine weekly` 改挂 eval 组
3. **`cli_commands/_discover_groups.py` 不依赖 mining**：它复用
   evaluation.pipeline + FactorEval（docstring 明示），只是命令名挂在 `mine`
   组下 → **保留**，命令迁挂 `factor`/`eval` 组
4. **canonical WF 的母本选择**（见 §2.1）：语义取 ml `walk_forward_eval`，
   切分原语取 `walk_forward_oof.WalkForwardSplitter`，而非 v1 说的
   `overfitting._walk_forward_test`

## 3. 目标架构

```
                    qsearch（因子发现实验室）
                        │  只准 from analysis_v2.api import ...
                        ▼
┌──────────────────── analysis_v2.api（唯一稳定面，semver）─────────────────┐
│ 数据:   load_factors / load_market_data / factor_manifest                 │
│ 表达式: eval_expression                                                   │
│ 快档:   screen_factors（批量初筛，秒级，为吞吐设计）                       │
│ 全档:   walk_forward_ic / fdr_select / certify_factor（发证，为严谨设计）  │
│ 回测:   backtest_weights（真值唯一入口）                                  │
│ 既有:   eval_ic / evaluate_factors / walkforward / neutralize / ... 不变  │
└──────┬──────────────┬──────────────────┬────────────────┬────────────────┘
       ▼              ▼                  ▼                ▼
 core/FactorCache  factors/expression  evaluation/statistics  backtesting/
 core/fast_ic      （唯一表达式引擎）  （唯一评估内核，       walk_forward +
 （面板/快评内核）                      含新 IC 级 WF）       execute_weights
```

## 4. 分阶段方案（文件级）

### Phase 0 — 挖掘轨道退役（1~2 天）

**步骤 0：执行前审计**（防消费者漂移，逐条跑）：

```bash
grep -rn "analysis_v2.mining" --include="*.py" analysis_v2/ tests/ scripts/
grep -rn "platform.evaluators" --include="*.py" analysis_v2/ tests/ | grep -v "ml/platform/evaluators"
grep -rn "safe_eval_factor\|expression_utils" --include="*.py" analysis_v2/ | grep -v primitives
git tag pre-mining-retirement && git push origin pre-mining-retirement
```

**步骤 1：先迁后删**

| 动作 | 源 | 目标 |
|---|---|---|
| 迁移 | `mining/weekly_pipeline.py` | `evaluation/reporting/weekly_pipeline.py`；`OUT_BASE` 改用 `TEMP_EVALUATION_DIR / "factor_pool_scan"` |
| 收割 | `ml/platform/evaluators/walk_forward_oof.py` 的 `WalkForwardSplitter` + `WalkForwardSplit` | `evaluation/statistics/robustness/walk_forward_ic.py`（Phase 1 的骨架，先把类和其测试搬过去保平） |

**步骤 2：删除清单**

| 范围 | 文件 | 备注 |
|---|---|---|
| mining 全目录 | `analysis_v2/mining/`（weekly_pipeline 已迁出） | 含 explore/、controllib、plugin |
| ml 挖掘轨道 | `ml/platform/mining/`、`ml/platform/pipeline/alpha_lab/` | 整目录 |
| ml 注册表 | `ml/platform/registry/champion_registry.py`、`a_plus_registry.py` | **保留 `__init__.py` 的 ComponentRegistry**，摘除尾部 re-export（§2.6-1） |
| ml 表达式 | `ml/platform/primitives/expression.py`、`expression_utils.py` | 同步清 `primitives/__init__.py` 与 `platform/__init__.py` 导出 |
| ml evaluators | §2.3 表中除 `metrics_daily.py`、`stability.py` 外全部（15 个文件） | `components/backtest/rolling_backtest.py` 若有 safe_eval import 先摘 |
| CLI | `cli_commands/alpha_lab.py` 整文件；`research.py` 摘除 `_cmd_champion_mine/_cmd_mine_eval/_cmd_champions*/_cmd_explore/_cmd_validate_oos/_cmd_ensemble/_cmd_full_run/_cmd_ga_explore_*`；`mine.py` 重构注册（`weekly`→eval 组、`discover-groups` 保留迁组、其余删） | `research ml`（ML 训练）保留 |
| tests | `tests/mining/`、`tests/generation/test_generator.py`、`test_plugin_pipeline.py`、`test_panel_forwarding.py`、`tests/ml_platform/{test_alpha_lab_pipeline,test_grader,test_dedup}.py`、`tests/regression/test_v2_v3_equivalence.py`；`tests/ml_platform/conftest.py` 摘 pool_grader fixture；`test_comprehensive_verification.py`/`test_merge_verification.py` 逐用例审计（混测多个模块，只删 alpha_lab 相关用例） | |
| scripts | `run_real_plugins.py`、`eval_all_seeds.py` | |
| 架构测试 | `test_architecture.py`：spearmanr 白名单删 `ml/platform/evaluators/v2_metrics.py`、`ml/platform/ml/v3_ml/...` 中已亡条目；新增 `test_no_mining_module`（`analysis_v2/mining` 不存在）、`test_no_qsearch_import` | |

**步骤 3：数据产物归档**：`data_cache/champions`、`temp/mining/`、
`temp/alpha_lab/` 打 tar 交 qsearch（governor 接管台账）；
`core/config.py` 删 `TEMP_CHAMPIONS_DIR`、`TEMP_GA_BATCH_DIR`、
`TEMP_ALPHA_LAB_*` 常量及 CLAUDE.md 对应行。

**验收**：`pytest -m "not slow"` 全绿；`analysis-v2 --help` 前后 diff 仅少挖掘
命令；三条 audit grep 零结果；mypy/ruff 干净。

### Phase 1 — IC 级 Walk-Forward canonical（3~4 天）

新建 `evaluation/statistics/robustness/walk_forward_ic.py`，
`statistics/__init__.py` re-export。**切分与打分分离**：

```python
@dataclass(frozen=True)
class WalkForwardSplit:            # 自 walk_forward_oof 迁入，字段不变
    train_dates: list; test_dates: list; embargo_dates: list

class WalkForwardSplitter:         # 自 walk_forward_oof 迁入 + 增强
    def __init__(self, *, scheme: Literal["expanding", "sliding"] = "sliding",
                 min_train_periods: int = 252, test_block: int = 126,
                 step: int | None = None,          # None → test_block（不重叠）
                 embargo: int = 0) -> None: ...
    def split(self, dates: Sequence) -> list[WalkForwardSplit]: ...
    # 原实现只有 expanding；sliding = train 窗口定长（训练起点随 step 平移）

@dataclass
class ICSplitResult:
    split_id: int
    n_train_dates: int; n_test_dates: int
    train_ic_mean: float; train_ic_ir: float
    test_ic_mean: float;  test_ic_ir: float
    ic_drop: float                  # (train_ir - test_ir) / max(|train_ir|, 0.01)

@dataclass
class WalkForwardICReport:
    n_splits: int
    avg_train_ic_ir: float; avg_test_ic_ir: float
    overall_score: float            # 0.3*train + 0.7*test（沿袭 walk_forward_eval）
    consistency: float              # 达标分窗占比
    passed: bool                    # consistency >= consistency_threshold
    windows_adjusted: bool          # 数据不足自动缩窗时置 True（原实现是静默缩窗）
    splits: list[ICSplitResult]
    error: str | None = None
    def to_dict(self) -> dict[str, Any]: ...

def run_walk_forward_ic(
    factor: pd.DataFrame,           # date×symbol 宽面板
    returns: pd.DataFrame,          # 同形 forward returns
    *, splitter: WalkForwardSplitter | None = None,   # None → 按下列参数构造
    n_splits: int = 3, train_days: int = 252, test_days: int = 126,
    embargo_days: int = 0,
    min_ic_ir: float = 0.3, max_ic_drop: float = 0.5,
    consistency_threshold: float = 0.5,
    min_train_dates: int = 30, min_test_dates: int = 10,
) -> WalkForwardICReport: ...
```

语义规格（保真自 `walk_forward_eval`，三处显式改进）：

1. IC 序列在全面板上算一次（`core.ic_core.cross_sectional_ic`），再按分窗切片
   ——与母本一致，O(1) 遍历
2. 数据不足时自动缩窗**保留**但从静默改为 `windows_adjusted=True` 上报
3. 输入校验前置：面板为空/无共同 date/symbol → `ValueError`（母本返回
   error 字符串的行为保留给"分窗内数据不足"这类运行期情形）
4. embargo 语义从 Splitter 免费获得（母本无此能力）

迁移与守护：

- `api.walkforward`（固定两段 IS/OOS）**签名与输出不动**（有测试覆盖 + 策略层
  在用），内部继续走 `FactorEval.ic_summary`；新能力以新任务 `walk_forward_ic`
  暴露（§Phase 2）——不做"改名统一"，避免破坏承重接口
- `ml/pipelines/walk_forward.py`、`ml/rolling_walk_forward.py`（训练器，有真实
  消费）保留；文件头加注释指向 canonical 用于 IC 评估场景
- 黄金测试：固定 seed 合成面板（200 股×3 年，植入已知 IC 衰减），断言
  canonical 的 split 数/train_ir/test_ir/consistency 与手工计算一致（容差 1e-8）；
  `WalkForwardSplitter` 的原测试随迁移保留
- 架构守护：`test_walk_forward_single_implementation` —— 全仓 grep
  `train_end|test_start` 滑窗模式 + `cross_sectional_ic` 共现的文件，白名单仅
  `robustness/walk_forward_ic.py`、`backtesting/walk_forward.py`、
  `ml/pipelines/walk_forward.py`、`ml/rolling_walk_forward.py`

### Phase 2 — api 门面补齐 + 稳定性契约（3~5 天）

新任务全部是**薄包装**（无新数学），签名与委托对象：

```python
__api_version__ = "1.0.0"          # api/__init__.py 顶部，semver

def screen_factors(                 # 快档初筛（qsearch 第一级漏斗）
    factors: dict[str, pd.DataFrame],       # {name: date×symbol}
    returns: pd.DataFrame,                   # forward returns
    *, min_dates: int = 20, min_stocks: int = 50,
    top_k: int | None = None, min_abs_ic_ir: float | None = None,
) -> pd.DataFrame:
    """委托 core.fast_ic.fast_ic_eval，纯内存，不读写磁盘。
    每因子一行（ic_mean/ic_ir/p_value/decay/spread/turnover/score），按 score 降序。
    top_k / min_abs_ic_ir 为出参过滤。空输入 → ValueError。"""

def walk_forward_ic(                # 全档之一：IC 级 WF
    factor: pd.DataFrame, returns: pd.DataFrame, *,
    n_splits: int = 3, train_days: int = 252, test_days: int = 126,
    embargo_days: int = 0, gates: dict[str, float] | None = None,
) -> dict[str, Any]:
    """委托 Phase 1 canonical，返回 WalkForwardICReport.to_dict()。
    gates 覆盖 min_ic_ir/max_ic_drop/consistency_threshold。"""

def fdr_select(                     # 全档之二：多重检验
    results: pd.DataFrame, *, alpha: float = 0.1, pvalue_col: str = "p_value",
) -> pd.DataFrame:
    """委托 statistics.significance.fdr.FDRController。
    输入即 screen_factors 的输出（含 p_value 列）；返回追加 fdr_passed 列。"""

def certify_factor(                 # 全档之三：OOS 发证
    factor: pd.DataFrame, close: pd.DataFrame, *,
    horizon: int = 1, gates: dict[str, float] | None = None,
) -> dict[str, Any]:
    """委托 generate_oos_certificate（内部 purged_walk_forward_backtest）。
    注意第二参数是 close 面板（发证需要回测收益侧）。
    gates 覆盖 OOSGateConfig 四阈值。返回 OOSCertificate.to_dict()
    （pass_gate/oos_sharpe/衰减率/failure_reasons/window_results）。"""

def backtest_weights(               # 回测真值唯一入口
    weights: pd.DataFrame, returns: pd.DataFrame, *,
    costs: dict[str, float] | None = None, execution_lag: int = 1,
) -> dict[str, Any]:
    """委托 backtesting.strategy_runner.execute_weights（ADR-0005 原语）。
    costs dict → TradingCosts(**costs)，None → DEFAULT_COSTS。
    返回 {net_returns: Series, gross_returns: Series, cost: Series,
          turnover: Series, executed_weights: DataFrame,
          metrics: {ann_return, sharpe, max_dd, turnover_ann}}。"""

def eval_expression(                # 表达式求值
    expression: str, panel: pd.DataFrame, *,
    raw_columns: dict[str, pd.DataFrame] | None = None,
) -> pd.Series:
    """委托 factors.expression.evaluate_panel_expression。
    质量改进：is_safe 不通过 → raise ValueError(表达式+原因)，
    不沿用内部实现的静默全 NaN（门面层显式失败）。"""

def factor_manifest(start: str, end: str) -> dict[str, Any]:
    """委托 FactorCache.list_available_with_dates。
    返回 {schema_version, generated_at, factors: {name: {first_date,
    last_date, n_dates}}, n_factors}——与 Phase 3 落盘 manifest 同构。"""
```

配套改动：

1. `do()` 注册表 + `cli_commands/api.py::TASK_DESCRIPTIONS` 同步加 7 个条目
   （两处必须同 PR 改，加一致性测试：`do` 注册键 ⊆ TASK_DESCRIPTIONS 键）
2. **契约测试** `tests/api/test_api_contract.py`：
   ```python
   EXPECTED = {
       "screen_factors": {"factors", "returns", "min_dates", "min_stocks", "top_k", "min_abs_ic_ir"},
       ...  # 全部公开任务
   }
   @pytest.mark.parametrize("name,params", EXPECTED.items())
   def test_signature_stable(name, params):
       fn = getattr(api, name)
       assert set(inspect.signature(fn).parameters) == params
   def test_api_version_bumped_on_change(): ...  # EXPECTED 变更必须同步 bump __api_version__
   ```
3. ADR-0006《api 门面与 qsearch 消费契约》：稳定性承诺、semver 策略、
   破坏性变更流程、禁止反向依赖
4. 错误语义统一：所有新任务对无效输入 `raise ValueError`（信息含参数名），
   不返回哨兵值；有磁盘副作用的既有任务（compute_factors 等）docstring 标注
5. **快档吞吐基准**（历史上击穿边界的唯一压力点）：
   `tests/api/test_screen_throughput.py`（`@pytest.mark.slow`）——
   500 因子 × 500 股 × 2 年合成面板，`screen_factors` 全程 < 300s；
   不达标视为门面未交付（fast_ic_eval 逐因子 python 循环，必要时先并列
   `min_periods` 向量化优化再交付）

### Phase 3 — 因子文件契约（2~3 天）

1. `docs/reference/factor_file_contract.md`：
   - 布局：`data_cache/factors/<YYYY-MM-DD>/factors_*.parquet`，列 =
     `date, symbol, <factor...>`（与 `FactorCache._scan_date_dirs`/
     `_load_date_parquet` 实测一致）
   - dtype/索引约定、命名空间规则（基础因子无前缀；预留 `ext_` 给未来回流因子）
   - **as-of 纪律**：因子值只用当日可得数据；restatement 必须换列名
2. `analysis-v2 data manifest [--start --end --out]` 子命令：
   ```json
   {
     "schema_version": "1.0",
     "generated_at": "2026-07-17T00:00:00Z",
     "root": "data_cache/factors",
     "layout": "date-partitioned-parquet",
     "factors": {"pe_ratio": {"first_date": "...", "last_date": "...", "n_dates": 488}},
     "n_factors": 214
   }
   ```
   实现 = `factor_manifest()` 任务落盘（同一函数，CLI 只加 `--out`），幂等
3. PIT 抽验：manifest 生成时抽样 N 因子调 `statistics/pit_audit.py` 核查
   无前视填充，结果写入 manifest `pit_check` 字段
4. 契约 fixture：`tests/fixtures/factor_cache_sample/`（5 因子 × 20 日，
   构造脚本入 tests）+ roundtrip 测试（FactorCache 读 → manifest 生成 →
   断言内容）；同一 fixture 后续交 qsearch 验 `AnalysisCacheReader`

### Phase 4 — 清理与文档（1~2 天）

CLAUDE.md（目录树、数据存储规范、常用命令）、`docs/reference/` 系统全景、
`cheatsheet.py` 同步；deprecation shim 清单入 `docs/plans/`。

## 5. 测试矩阵

| 类别 | 内容 | Phase |
|---|---|---|
| 回归保平 | `pytest -m "not slow"` 全绿（每 Phase） | 全部 |
| 黄金数值 | api.walkforward 输出快照；canonical WF 手算对照（1e-8）；certify_factor 对固定面板的 pass/fail 稳定 | 1,2 |
| 契约 | api 签名锁定；do/TASK_DESCRIPTIONS 一致性；manifest schema roundtrip | 2,3 |
| 架构守护 | no_mining_module、no_qsearch_import、WF 单实现白名单、spearmanr 白名单更新 | 0,1 |
| 吞吐 | screen_factors 500 因子基准（slow） | 2 |

## 6. 风险与对策

| 风险 | 对策 |
|---|---|
| 误删 ComponentRegistry（藏在 registry/__init__.py） | §2.6-1 已标注；删除步骤逐文件而非目录 |
| test_comprehensive_verification 等混测文件误删有效用例 | 逐用例审计而非整文件删；先跑收集 `pytest --collect-only` 比对 |
| rolling_backtest 保留但依赖被删的 safe_eval | Phase 0 步骤 0 audit grep 兜底 |
| 快档吞吐不达标 → qsearch 再自建评估 | 基准入 CI（slow），未达标不交付门面 |
| api 签名锁死过早 | 契约测试锁参数名集合不锁默认值；semver major 通道 |
| WF 语义合并数值回归 | 只对 api.walkforward（承重）做快照保平；alpha_lab 侧无存续消费者，无需数值兼容 |

## 7. 工作量

| Phase | 内容 | 估时 |
|---|---|---|
| 0 | 挖掘轨道退役（含审计/迁移/归档） | 1~2 天 |
| 1 | IC 级 WF canonical | 3~4 天 |
| 2 | api 门面 + 契约 + 吞吐基准 | 3~5 天 |
| 3 | 因子文件契约 | 2~3 天 |
| 4 | 清理文档 | 1~2 天 |
| 合计 | | **约 2~3 周**（单人，含测试） |

每 Phase 独立可交付，过 `pytest -m "not slow"` + 架构测试 + ruff/mypy。
