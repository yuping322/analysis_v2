# 28-Bug 完整修复方案

> 审计时间：2026-07-08
> 审计范围：`analysis_v2/` 全栈 + `data_cache/temp/` 输出层
> 审计方法：3 个并行子 agent 深度核查 + 实地验证（grep / 读源码 / 检查现存文件）
> Bug 总数：28（P0: 5 / P1: 8 / P2: 5 / P3: 2 / P4-5: 8）
> 状态：修复方案已就绪，**0 行代码已改**。等待用户确认 6 个决策点后开工。

---

## 目录

- [修复优先级总览](#修复优先级总览)
- [Phase 1 — P0 数据正确性（Bug 1-5）](#phase-1--p0-数据正确性bug-1-5)
  - [Bug 1: 38 uncorrelated factors — factor_batch formula drift](#bug-1-38-uncorrelated-factors--factor_batch-formula-drift)
  - [Bug 2: compare_None_vs_None directories](#bug-2-compare_none_vs_none-directories)
  - [Bug 3: All-NaN eval outputs written with exit code 0](#bug-3-all-nan-eval-outputs-written-with-exit-code-0)
  - [Bug 4: IC pos_ratio always 1.0](#bug-4-ic-pos_ratio-always-10)
  - [Bug 5: Degenerate walkforward fold 10](#bug-5-degenerate-walkforward-fold-10)
- [Phase 2 — P1 输出约定（Bug 6-13）](#phase-2--p1-输出约定bug-6-13)
  - [Bug 6-10: RunContext 强制执行](#bug-6-10-runcontext-强制执行)
  - [Bug 11: Numeric-only domain dir `data_cache/temp/2026/`](#bug-11-numeric-only-domain-dir-data_cachetemp2026)
  - [Bug 12: `results.json` vs `result.json`](#bug-12-resultsjson-vs-resultjson)
  - [Bug 13: Case-inconsistent factor reports](#bug-13-case-inconsistent-factor-reports)
- [Phase 3 — P2 资源清理（Bug 14-18）](#phase-3--p2-资源清理bug-14-18)
- [Phase 4 — P3 框架硬编码 + 空目录（Bug 19-20）](#phase-4--p3-框架硬编码--空目录bug-19-20)
- [Phase 5 — P4-5 杂项（Bug 21-28）](#phase-5--p4-5-杂项bug-21-28)
- [执行顺序与依赖](#执行顺序与依赖)
- [验收标准](#验收标准)
- [用户决策点](#用户决策点实施前需确认)

---

## 修复优先级总览

| 阶段 | 内容 | 预计工时 | 风险 |
|---|---|---|---|
| **Phase 1 (P0)** | Bug 1-5 数据正确性 | 5-7 天 | 高（涉及因子公式、回测核） |
| **Phase 2 (P1)** | Bug 6-13 输出约定 | 3-4 天 | 中（涉及全部 CLI） |
| **Phase 3 (P2)** | Bug 14-18 资源清理 | 0.5 天 | 低（删数据，需用户确认） |
| **Phase 4 (P3)** | Bug 19-20 框架硬编码 + 空目录 | 1-2 天 | 低 |
| **Phase 5 (P4-5)** | Bug 21-28 杂项 | 1 天 | 低 |

---

## Phase 1 — P0 数据正确性（Bug 1-5）

### Bug 1: 38 uncorrelated factors — factor_batch formula drift

#### 核查结果（重要修正）

原问题描述里"old pipeline vs factor_batch pipeline"的描述**不准确**。真正的根因有 3 类，通过 `docs/reference/factor_mapping.md` §10.2-10.7 和 `tests/test_style_factors_equivalence.py:370-380` 的开发者注释确认：

1. **类 A — 失落的正交化步骤**（3 个因子：`cube_of_size`, `non_linear_size`, `non_linear_size_cs`）
   - `cube_of_size`（`factors/style_value.py:876-945`）：旧管道在 `FactorComputer._compute_size_derived_factors()`（`computer.py:2314`，**已从代码中删除**，只在 `style_value.py:907` 留下注释）做 OLS 正交化；新管道 `compute_batch` 只算 `ln(mcap)³` 不正交化；正交化版本被拆为 `cube_of_size_barra`（`factors/size_derived.py:74`）单独注册
   - `non_linear_size`（`factors/barra.py:1132-1209`）：`compute_batch` 算的是 `size³ - 0.5×size`（`size = ln(market_cap)`，**未 zscore，未 OLS**），但 **docstring 声称做了正交化** — docstring 错
   - 真正的 Barra 公式在 `non_linear_size_cs`（`factors/size_derived.py:104`，`z = zscore(ln(mcap))`, `z³ - 0.5z`）

2. **类 B — 缺失 `sqrt(252)` 年化**（4 个因子：`beta`, `residual_volatility`, `historical_sigma`, `cumulative_range`）
   - `factors/barra.py:58-162` (`beta`)、`barra.py:388-554` (`residual_volatility`)、`barra.py:662-748` (`historical_sigma`)
   - 公式结构对，但所有 sub-component 缺 `× sqrt(252)` 年化，与商业数据源比对 corr=0.39-0.49（`factor_mapping.md:577-579`）

3. **类 C — 财务因子日期对齐差异**（Beneish M-Score全套 + `equity_turnover_rate` + `net_asset_per_share`，约 8 个因子）
   - `factors/style_quality.py:520-687` (DSRI/GMI)、`style_quality.py:2360-2437` (equity_turnover_rate)、`financials/valuation.py:148-240` (net_asset_per_share)
   - 旧 `compute()` 按**报告日**对齐，新 `compute_batch` 通过 `PanelContext` 按**交易日**对齐 — `test_style_factors_equivalence.py:373-380` 明确承认这是"fundamental difference, not a bug"
   - 其中 2 个已修：`net_asset_per_share`（2026-05-12 去掉 `other_equity_instruments` 重复扣减，corr -0.67→0.05）、`equity_turnover_rate`（2026-05-12 公式反转 Revenue/Equity → Equity/Revenue，corr -0.99→-0.24）

#### 修复方案

##### 1.1 类 A 修复（最关键，~3 天）

**决策点**：保留 dual registration 还是合并？建议**合并**，因为下游消费者（`ml/`、`backtesting/`）默认 import `cube_of_size`，没人会主动选 `_barra` 后缀。

```python
# analysis_v2/factors/style_value.py:876-945
# CubeOfSizeFactor.compute_batch() 改为调用 OLS 正交化
def compute_batch(self, ctx, symbols, end_date, start_date=None, **_):
    # ... 现有 ln_mc = ln(market_cap) 计算 ...
    # 新增：截面 OLS 正交化（参考 size_derived.py:_ols_residual）
    z = zscore(ln_mc, axis=1)              # 截面 zscore
    cube = z ** 3
    ols_resid = _ols_residual(cube, z)     # 残差化
    return pd.DataFrame(ols_resid, index=dates, columns=symbols)

# analysis_v2/factors/barra.py:1132-1209
# NonLinearSizeFactor.compute_batch() 改为真正 Barra 公式
def compute_batch(self, ctx, symbols, end_date, start_date=None, **_):
    market_cap = ctx.fin("market_cap")
    z = zscore(np.log(market_cap), axis=1)
    result = z ** 3 - 0.5 * z
    # 同步修正 docstring：computed 残差化 z³
    # 删除 "size³ - 0.5×size" 的简化分支
```

**或者**保留 dual registration 但把 `_barra` 后缀的注册名改成主名（即让 `cube_of_size` 默认走 OLS，把原始版改名为 `cube_of_size_raw`）。下游消费者无需改代码。

**验证步骤**：
1. `pytest tests/test_factor_batch.py::TestSizeDerivedMath -v`
2. `pytest tests/test_style_factors_equivalence.py -v`（先放开 style_quality 跳过的部分）
3. 重跑 `analysis-v2 factor pool --factors cube_of_size,non_linear_size --start 2024-01-01 --end 2024-12-31`
4. 与 `docs/reference/factor_mapping.md` 中的商业数据源做 corr 复测

##### 1.2 类 B 修复（约 1-2 天）

**决策点**：是否破坏向后兼容？建议**新增因子**而非原地改：

```python
# analysis_v2/factors/barra.py
# 保留 beta/residual_volatility/historical_sigma 原版（前向兼容）
# 新增 beta_annualized, residual_volatility_annualized, historical_sigma_annualized
# 三者在原有公式上对 daily_std / range / sigma 全部 × sqrt(252)
```

或在 factor_registry 里加 `parameter_set="annualized"` 变体。

##### 1.3 类 C 修复（约 1 天）

**决策点**：日期对齐方式不应是 bug — 但要对消费者明确文档化。

1. 在 `analysis_v2/factors/style_quality.py` 和 `financials/valuation.py` 顶部加模块级 docstring："本模块 compute_batch 按交易日对齐，compute() 按报告日对齐，二者数值不可比对"
2. 修改 `tests/test_style_factors_equivalence.py:373-380` 的 skip 注释为正式 skip marker：`@pytest.mark.skip(reason="fundamental date alignment difference, see factor_mapping.md §10.4")`
3. 在 `docs/reference/factor_mapping.md` §10 新增表格，列出所有"日期对齐差异"因子，供下游数据消费者查阅

#### 全部验证

- 重跑 `analysis-v2 factor pool --all --start 2024-01-01 --end 2024-12-31`
- 与 `data_cache/temp/factor_verification/comparison_2024-07-01.csv` 重算 corr，目标：UNCORRELATED 数从 38 降到 ≤ 10

---

### Bug 2: compare_None_vs_None directories

#### 核查结果

`cli_commands/backtest.py:798-802` 和 `:994-996` **currently 已有守卫** — `if not factor1 or not factor2: return 1`。3 个 `compare_None_vs_None_*` 目录是 **Jul 4 17:06-17:08 创建**，守卫是后来加的。所以这是历史遗留垃圾，不是 active bug。

实地核查：

```
data_cache/temp/backtest/backtest_run_20260704_170612_cd8368/compare_None_vs_None_20260704_170612_b183d1
data_cache/temp/backtest/backtest_run_20260704_170714_e65e38/compare_None_vs_None_20260704_170714_962807
data_cache/temp/backtest/backtest_run_20260704_170802_560c14/compare_None_vs_None_20260704_170802_7f286e
```

3 个目录都是空目录（创建后立即崩溃）。

#### 修复方案

##### 2.1 删历史垃圾（即时）

```bash
find data_cache/temp/backtest -maxdepth 2 -type d -name "compare_None_vs_None_*" -empty -delete
# 实测这 3 个目录都是空的（创建后立即崩溃），可直接 -empty -delete
```

##### 2.2 加 path-component 守卫（防御性，1 小时）

```python
# analysis_v2/cli_commands/backtest.py:805 附近 + :1000 附近
# 把 run_id 生成包一层校验
def _safe_run_id(*parts: str) -> str:
    """Reject None/empty in any path component."""
    bad = [p for p in parts if not p or p == "None"]
    if bad:
        raise ValueError(f"Invalid factor name for run_id: {parts}")
    return f"compare_{parts[0]}_vs_{parts[1]}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"

# 在通用工具模块（如 analysis_v2/core/run_context.py）加：
def safe_path_join(*parts: str) -> str:
    """任何 part 是 None / 'None' / '' 都抛 ValueError"""
```

##### 2.3 CI 检查

在 `pre-commit` 加：禁止 `compare_None` 字面量在仓库出现。

---

### Bug 3: All-NaN eval outputs written with exit code 0

#### 核查结果

`scripts/eval_tier_a_factors.py:242-253` 无条件写文件。`compute_gpa()`（L70-71）、`compute_sector_reversal()`（L122-123, L152-153）失败时 `return {}` → `evaluate_group()` 收到空 dict → `all_results = {}` → 仍写 JSON。

现存受影响文件：
- `data_cache/temp/mining/tier_a_eval/20260704_004647.json`
- `data_cache/temp/mining/tier_a_eval/20260704_004805.json`

两个文件全 NaN，`n_days=0`，但被写到磁盘作为成功输出。

#### 修复方案

##### 3.1 输出前守卫（10 分钟）

```python
# scripts/eval_tier_a_factors.py 在 L218 之前（report 生成之前）加：
if not all_results:
    logger.error("No factors produced valid results — skipping output")
    sys.exit(1)

# 同样在 cli_commands/mine.py 的 eval 调用点也要：
# 类似 if not eval_results or all(pd.isna(v.get("ic_mean")) for v in eval_results.values()):
#     return _emit_failure("ic computation produced no valid results")
```

##### 3.2 改用 RunContext（彻底解决，与 Bug 6 同步做，~30 分钟）

```python
# scripts/eval_tier_a_factors.py 改写：
from analysis_v2.core.run_context import init_run_context
ctx = init_run_context("mining", "tier_a_eval")
out_dir = ctx.output_dir(TEMP_MINE_EVAL_DIR)
# 写 result.json / report.md / manifest.json
ctx.write_result(all_results, TEMP_MINE_EVAL_DIR)
ctx.write_report(report, TEMP_MINE_EVAL_DIR)
ctx.write_manifest("mine tier_a_eval", TEMP_MINE_EVAL_DIR,
                   exit_code=0 if all_results else 1)
```

##### 3.3 加单测

`tests/scripts/test_eval_tier_a_factors.py`，mock `compute_gpa` 返回 `{}`，断言脚本退出码 1 且不写文件。

---

### Bug 4: IC pos_ratio always 1.0

#### 核查结果

- `analysis_v2/core/ic_core.py:110-112` `ic_positive_ratio()` **正确**：`(valid > 0).mean()`
- `analysis_v2/evaluation/unified.py` 等所有调用 `FactorEval.ic_summary` 都正确
- `data_cache/temp/comprehensive_5group_ic.csv` 是 **2026-06-29 的 stale 输出**，当前 codebase 已找不到生成它的脚本（`rg "comprehensive_5group_ic"` 全无匹配）

CSV 第一行 `circulating_market_cap, 小盘暴露, ①Q1震荡, 56, ic_mean=-0.0278, ic_pos_ratio=1.0` — `ic_mean` 负但 `pos_ratio=1.0` 不可能。推测生成代码做了 `abs(ic) > 0` 之类。

实测整个 CSV 867/868 行都是 `ic_pos_ratio=1.0`（仅 1 行不是），即使 `ic_mean` 强负。

#### 修复方案

##### 4.1 删 stale CSV（即时）

```bash
rm data_cache/temp/comprehensive_5group_ic.csv
```

##### 4.2 加 regression 测试（30 分钟）

新建 `tests/core/test_ic_pos_ratio_invariant.py`:

```python
def test_pos_ratio_invariant_when_mean_negative():
    """ic_mean < 0 时，ic_pos_ratio 必然 < 1.0（除非所有 IC 同号且非零）"""
    import numpy as np, pandas as pd
    from analysis_v2.core.ic_core import ic_summary
    # 构造一个 ic_mean=-0.05 但有正负混合的 IC 序列
    ic = pd.Series([-0.1, -0.05, 0.02, -0.08, 0.01, -0.03, -0.06, 0.04, -0.07, -0.02])
    summary = ic_summary(ic)
    assert summary["ic_mean"] < 0
    assert summary["ic_positive_ratio"] < 1.0, "pos_ratio=1.0 with negative mean is a bug"

def test_pos_ratio_zero_when_all_negative():
    ic = pd.Series([-0.1, -0.2, -0.05, -0.3])
    assert ic_summary(ic)["ic_positive_ratio"] == 0.0
```

##### 4.3 加 CI doctor 检查

`analysis-v2 doctor --scan-outputs`：扫描所有 CSV 中 `ic_mean < 0 且 ic_pos_ratio == 1.0` 的行报 warning。

---

### Bug 5: Degenerate walkforward fold 10

#### 核查结果

`analysis_v2/backtesting/walk_forward.py`：

- L69 `window_edges = np.linspace(0, total_n, n_windows + 1, dtype=int)` — 等距切分，最后一个 window 可能很短
- L81 `test_len = max(int(window_len * (1 - train_ratio)), min_test_days)` — `min_test_days` 默认值会让 `test_len` overshoot `window_len`
- L84-85 只 check `train_len < min_train_days`，**没 check `test_len >= window_len`**
- `purged_walk_forward_backtest()` L262-263 是 `break`（导致最后一折直接消失）
- L281 `len(test_idx) < 5` — **5 太小**，且 L353-368 即使 NaN 也 append 到 `window_results`

实测 ml/v3/rolling_backtest/ fold 10 有 `n_test_days: 1, ic_std: NaN, ic_ir: 0`。

#### 修复方案（约 2 小时）

```python
# analysis_v2/backtesting/walk_forward.py

# === 修复 walk_forward_backtest (L76-100) ===
for i in range(config.n_windows):
    window_start = window_edges[i]
    window_end = window_edges[i + 1]
    window_len = window_end - window_start

    # 新增：跳过退化窗口
    if window_len < config.min_train_days + config.min_test_days:
        logger.warning("Skip window %d: window_len=%d too small", i, window_len)
        continue

    test_len = max(int(window_len * (1 - config.train_ratio)), config.min_test_days)
    # 新增：test_len 不能超过 window_len - min_train_days
    test_len = min(test_len, window_len - config.min_train_days)
    if test_len <= 0:
        logger.warning("Skip window %d: test_len=%d non-positive", i, test_len)
        continue

    train_len = window_len - test_len
    if train_len < config.min_train_days:
        continue

    # ... 后续不变 ...

# === 修复 purged_walk_forward_backtest (L259-282) ===
for window in range(config.n_splits):
    if config.expanding:
        train_end = config.n_train + window * config.n_test
        # 改 break → continue + 设置最小测试集
        if train_end > n_total - config.n_test:
            # 最后一折剩余天数 < n_test — 跳过而非 break
            logger.info("Skip degenerate fold %d (test days < %d)", window, config.n_test)
            continue
        train_start = 0
    else:
        # ... 不变 ...

    test_start = train_end + config.purge
    test_end = min(test_start + config.n_test, n_total)

    # 新增：要求测试集至少有 20% n_test 或 max(5, n_test // 2)
    min_test_threshold = max(5, config.n_test // 2)
    if test_end - test_start < min_test_threshold:
        logger.info("Skip fold %d: only %d test days",
                    window, test_end - test_start)
        continue

# === 修复 NaN append (L353-373) ===
is_sharpe = train_result.sharpe_ratio
oos_sharpe = test_result.sharpe_ratio
oos_return = test_result.annual_return

# 新增：跳过 NaN 结果
if np.isnan(is_sharpe) or np.isnan(oos_sharpe) or np.isnan(oos_return):
    logger.warning("Skip fold %d: NaN metrics", window)
    continue

window_results.append({...})
oos_sharpes.append(oos_sharpe)
# ...
```

#### 验证

新增 `tests/backtesting/test_walkforward_edge_cases.py`：

```python
def test_last_fold_too_short():
    # total_n 刚好让最后一折只有 1-2 天 — 应被跳过
    ...
def test_purged_breaks_become_continues():
    # 旧 break 退出故只剩 9 folds；新 continue 后只剩 8 folds
    ...
def test_nan_results_not_appended():
    # mock backtest_fn 返回 NaN sharpe — fold 应被跳过
    ...
```

并把 `n_test_days` 字段加到 result dict，便于 CI 检测。

---

## Phase 2 — P1 输出约定（Bug 6-13）

### Bug 6-10: RunContext 强制执行

#### 核查结果

`analysis_v2/core/run_context.py` 已有 `RunContext` 实现，`write_result`/`write_report`/`write_manifest` 都正确。问题：

1. **多数 CLI 不用 RunContext** — `cli_commands/` 下 `os.makedirs` / `Path.mkdir` 直接建目录、用 `with open(...)` 直接写文件，没走 ctx
2. **RunContext 没有 contextmanager** — 不能用 `with RunContext(...) as ctx:` 保证 `__exit__` 时三件套都写了
3. **没有 CI 检查** — 仓库无机制检测空目录、缺失 manifest、缺失 result.json

实地统计：1,710/1,858 run 目录违反 3-file 约定。1,073 完全空目录，180 缺 manifest。

#### 修复方案（约 2-3 天）

##### 6.1 RunContext 改为 contextmanager（30 分钟）

```python
# analysis_v2/core/run_context.py
from contextlib import contextmanager

@dataclass
class RunContext:
    # ... 现有字段 ...
    _result_data: dict | None = None
    _report_text: str | None = None
    _manifest_extras: dict | None = None
    _exit_code: int = 0
    _elapsed: float = 0.0
    _category_dir: Path | None = None
    _closed: bool = False

    def set_result(self, data: dict, category_dir: Path) -> None:
        self._result_data = data
        self._category_dir = category_dir

    def set_report(self, text: str) -> None:
        self._report_text = text

    def set_exit_code(self, code: int) -> None:
        self._exit_code = code

    def __enter__(self) -> "RunContext":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._closed or self._category_dir is None:
            return
        # 强制三件套都写
        if self._result_data is not None:
            self.write_result(self._result_data, self._category_dir)
        if self._report_text is not None:
            self.write_report(self._report_text, self._category_dir)
        self.write_manifest(
            self.command, self._category_dir,
            exit_code=self._exit_code if exc_type is None else 1,
            elapsed=self._elapsed,
            extras=self._manifest_extras,
        )
        self._closed = True


@contextmanager
def run_scope(domain: str, command: str, category_dir: Path):
    """统一 context manager — 确保三件套落盘"""
    ctx = init_run_context(domain, command)
    ctx._category_dir = category_dir
    try:
        yield ctx
    finally:
        ctx.__exit__(None, None, None)
```

##### 6.2 批量替换 cli_commands（1-2 天）

按高优先级顺序替换：

1. `cli_commands/backtest.py` — L810-870 (compare 模式) 用 ctx
2. `cli_commands/evaluation.py` — L794-810 改 ctx
3. `cli_commands/beta.py` — L435-468, L558-605 改 ctx
4. `cli_commands/research.py` — L490, L1651, L1668, L1683 用 TEMP_BACKTEST_CHAMPIONS_DIR / ctx
5. `cli_commands/strategy_commands.py:842` 用 ctx
6. `evaluation/market_assessment/_pipeline.py:265-282` 用 ctx
7. `evaluation/reporting/market_assessment/four_dim_report.py:236-251` 用 ctx

具体改写模式（以 backtest.py compare 模式为例）：

```python
# 旧：
out_dir = TEMP_BACKTEST_DIR / run_id
out_dir.mkdir(parents=True, exist_ok=True)
# ... 计算 ...
with open(out_dir / "result.json", "w") as f:
    json.dump(result, f)
# 没写 manifest.json ...

# 新：
from analysis_v2.core.run_context import run_scope
with run_scope("backtest", "compare", TEMP_BACKTEST_DIR) as ctx:
    out_dir = ctx.output_dir(TEMP_BACKTEST_DIR) / run_id  # 子目录
    # ... 计算 ...
    ctx.set_result(result, TEMP_BACKTEST_DIR)
    ctx.set_report(report_markdown)
    # __exit__ 自动写 result.json + report.md + manifest.json
```

##### 6.3 CI 检查（1 小时）

新建 `analysis_v2/cli_commands/doctor.py` 子命令：

```bash
analysis-v2 doctor --check-convention data_cache/temp/
# 扫描所有 <domain>/<run_id>/ 目录，校验：
# 1. 必含 result.json 或 report.md（至少一个）
# 2. 必含 manifest.json
# 3. 不含 None 在路径里
# 4. 目录非空
# 退出码：0 干净，1 有违反
```

加到 `.pre-commit-config.yaml` 的 hook 里。

---

### Bug 11: Numeric-only domain dir `data_cache/temp/2026/`

#### 核查结果

实地核查 `data_cache/temp/2026/` 仅含一个 `2026-05-15/` 子目录，里面是 `factors.parquet` + `factors_financial.parquet`。是旧脚本直接写 `TEMP_DIR / str(year)` 留下的孤儿。

#### 修复方案（即时）

```bash
# 1. 创建替代目录
mkdir -p data_cache/temp/factors_backfill/2026/
# 2. 移动数据
mv data_cache/temp/2026/2026-05-15 data_cache/temp/factors_backfill/2026/
# 3. 删空目录
rmdir data_cache/temp/2026/
# 4. 加 config 常量（config.py 已有 TEMP_FACTORS_2020_2024_DIR，类似）
TEMP_FACTORS_BACKFILL_DIR = TEMP_DIR / "factors_backfill"
```

搜代码确认无引用：

```bash
rg "temp/2026" --type py
# 如果有引用，全部改成 TEMP_FACTORS_BACKFILL_DIR / "2026"
```

---

### Bug 12: `results.json` vs `result.json`

#### 核查结果

仓库有 **67 处** 写 `results.json`（多数在 `scripts/`，少数在 `analysis_v2/`）。框架只写 `result.json`（`run_context.py:51`）。

具体分布：
- `scripts/` 下 ~50 处（重复脚本各自重写）
- `analysis_v2/evaluation/cli/reporter.py:133` — `{prefix}_results.json`
- `analysis_v2/ml/platform/ml/train_lightgbm.py:328` — `ml_results.json`
- `analysis_v2/mining/walk_forward.py:359` — `walk_forward_results.json`
- `analysis_v2/mining/ensemble.py:291` — `ensemble_results.json`
- `analysis_v2/cli_commands/research.py:606,1651,1668,1683` — `*_results.json`
- `analysis_v2/cli_commands/pipeline/_cli_test/_runner.py:20` — `cli_audit_results.json`

#### 修复方案（约 1-2 小时）

##### 12.1 框架代码统一

框架内必须用 `result.json`：

| 文件 | 改动 |
|---|---|
| `evaluation/cli/reporter.py:133` | `{prefix}_results.json` → `{prefix}_result.json` |
| `ml/platform/ml/train_lightgbm.py:328` | `ml_results.json` → `ml_result.json` |
| `mining/walk_forward.py:359` | `walk_forward_results.json` → `walk_forward_result.json` |
| `mining/ensemble.py:291` | `ensemble_results.json` → `ensemble_result.json` |
| `cli_commands/research.py:606,1651,1668,1683` | `*_results.json` → `*_result.json` |
| `cli_commands/pipeline/_cli_test/_runner.py:20` | `cli_audit_results.json` → `cli_audit_result.json` |

##### 12.2 兼容读取

`analysis_v2/core/run_context.py` 加 fallback：

```python
def read_result(category_dir: Path) -> dict | None:
    """读取 result.json — 兼容历史 results.json"""
    for name in ("result.json", "results.json"):
        p = category_dir / name
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return None
```

##### 12.3 历史 `w_pattern/` 改名

```bash
find data_cache/temp/reports/w_pattern -name "results.json" -exec mv {} result.json \;
```

或写迁移脚本：

```python
# scripts/migrate/rename_results_to_result.py
from pathlib import Path
root = Path("data_cache/temp")
renamed = 0
for p in root.rglob("results.json"):
    target = p.parent / "result.json"
    if not target.exists():
        p.rename(target)
        renamed += 1
print(f"Renamed {renamed} files")
```

---

### Bug 13: Case-inconsistent factor reports (PBRATIO_report.html)

#### 核查结果

`PBRATIO` 是 `factors/style_quality.py:6534` 注册的真实因子名（全大写）。CLI 用 `f"{factor_name}_report.html"` 直接拼接 — `cli_commands/factor/_report_cmds.py:419`、`research.py:4058,4224`、`visualization/reports.py:432` 都按注册名生成文件名。

实地：
- `data_cache/temp/reports/PBRATIO_report.html` 存在
- `data_cache/temp/research/Price1M_report.html` 存在
- `data_cache/temp/research/Volume1M_report.html` 存在
- 同目录也有 `pb_ratio_report.html` 小写版

#### 修复方案（决策点）

**选项 A**（推荐）：把 `PBRATIO` 因子名改为 `pb_ratio` 注册（破坏性，但统一命名）

```python
# analysis_v2/factors/style_quality.py:6534
@register("pb_ratio", category="valuation", ...)
class PBRatioFactor: ...
# 同时删 PBRATIO 注册，或在 __init__.py 加 deprecated alias
```

**选项 B**：保留 `PBRATIO` 注册名，但在 report writer 里强制小写化：

```python
# analysis_v2/visualization/reports.py:432
html_path = output_dir / f"{factor_name.lower()}_report.html"
# 并在 _report_cmds.py:419, research.py:4058/4224 同步
```

修完后执行一次性清理：

```bash
for f in data_cache/temp/reports/PBRATIO_report.html \
         data_cache/temp/research/Price1M_report.html \
         data_cache/temp/research/Volume1M_report.html; do
  if [ -f "$f" ]; then
    mv "$f" "$(dirname $f)/$(echo $(basename $f) | tr 'A-Z' 'a-z')"
  fi
done
```

---

## Phase 3 — P2 资源清理（Bug 14-18）

### Bug 14: `factors_2020_2024/` 误名 + schema drift

#### 核查修正

实地核查 — 实际位于 `data_cache/temp/factors_2020_2024/`，**只有 2020** 一个子目录，共 243 个日子目录，685MB。每个日子目录结构一致（`_meta.json` + `factors.parquet`），schema 不一致问题在 parquet 内部。

#### 修复方案

**先与用户确认是否保留**（属于 Bug 红线 — 涉及 `data_cache/` 删除）。

方案 A — 删（推荐，因 2020 的因子已可能用现管道重算）：

```bash
rm -rf data_cache/temp/factors_2020_2024/
# 删除 config.py:147 的 TEMP_FACTORS_2020_2024_DIR
```

方案 B — 重命名 + 标记 deprecated：

```bash
mv data_cache/temp/factors_2020_2024 data_cache/temp/factors_2020_backfill
# 在 config.py 注释加 "# DEPRECATED 2026-04 — 用 factor_batch 重算替代"
```

方案 C — 完整补算 2021-2024：

```bash
analysis-v2 factor pool --all --start 2021-01-01 --end 2024-12-31
# 完成后用新数据覆盖，删旧 factor_verification 对比文件
```

---

### Bug 15: 5 empty `qlib_extract_*` directories

实地核查每个 `qlib_extract_*` 都是空目录：

```
data_cache/temp/qlib_extract_r6h125qt
data_cache/temp/qlib_extract_egd9fkvg
data_cache/temp/qlib_extract_4_pkea83
data_cache/temp/qlib_extract_bsfu4l2j
data_cache/temp/qlib_extract_spgwzt1f
```

```bash
find data_cache/temp -maxdepth 1 -type d -name "qlib_extract_*" -empty -delete
```

无任何代码引用，无风险。

---

### Bug 16: `comparison/factor_cache/` — 1.4 GB 重复

#### 修复方案（需用户确认 — `data_cache/` 删除红线）

```bash
# 1. 删 1.4GB 重复
rm -rf data_cache/temp/comparison/factor_cache/
# 2. 保留顶层 comparison_*.csv/.json/.md（这些是真正的对比结果）
# 3. 找出产生该目录的脚本
rg -l "comparison/factor_cache" --type py
# 修改对应脚本，让其直接 from analysis_v2.core import FactorCache
```

实测无脚本引用，可能是历史一次性对比脚本残留。

---

### Bug 17: `unified_reports/` — 5,722 files

#### 修复方案

```python
# analysis_v2/evaluation/reporting/unified.py:486
# 加 retention 逻辑
MAX_RUNS_PER_FACTOR = 3  # 每个因子最多保留 3 个最近 run

def cleanup_unified_reports(root: Path, max_age_days: int = 30):
    """清理超过 max_age_days 的 html/json 报告"""
    cutoff = datetime.now() - timedelta(days=max_age_days)
    for p in root.glob("*.html"):
        if datetime.fromtimestamp(p.stat().st_mtime) < cutoff:
            p.unlink()
            p.with_suffix(".json").unlink(missing_ok=True)
```

CLI 子命令：

```bash
analysis-v2 eval clean-unified-reports --max-age-days 30
```

一次性清理：

```bash
# 保留最近 30 天，删掉其他
find data_cache/temp/unified_reports -name "*.html" -mtime +30 -delete
find data_cache/temp/unified_reports -name "*.json" -mtime +30 -delete
```

---

### Bug 18: `output/live/` — 实测为空

实测 `output/live/` 已是空目录。直接删除：

```bash
rmdir output/live/
# 删 config 中相关引用（如有）
rg "output/live" --type py
```

---

## Phase 4 — P3 框架硬编码 + 空目录（Bug 19-20）

### Bug 19: 15 个 hardcoded paths

#### 修复方案

##### 19.1 新增缺失的 config 常量

```python
# analysis_v2/core/config.py 加：
TEMP_BETA_DIR = TEMP_DIR / "beta"
TEMP_THEME_DIR = TEMP_DIR / "theme"
TEMP_VIZ_DIR = TEMP_DIR / "viz"
TEMP_OPTIMIZATION_DIR = TEMP_DIR / "optimization"
TEMP_ETF_DIR = TEMP_DIR / "etf"
TEMP_LLM_CACHE_DIR = TEMP_DIR / "llm_cache"
TEMP_HSN300_INDUSTRY = TEMP_DIR / "hs300_industry.parquet"
```

##### 19.2 批量替换硬编码

| 文件 | 行 | 改动 |
|---|---|---|
| `cli_commands/beta.py` | 435, 558 | `Path("data_cache/temp") / "beta"` → `TEMP_BETA_DIR` |
| `cli_commands/beta.py` | 536 | `"data_cache/temp/hs300_industry.parquet"` → `TEMP_HSN300_INDUSTRY` |
| `cli_commands/mine.py` | 70 | `"data_cache/temp/mine_eval"` → `TEMP_MINE_EVAL_DIR` |
| `cli_commands/research.py` | 490 | `Path("data_cache/temp/backtest_champions")` → `TEMP_BACKTEST_CHAMPIONS_DIR` |
| `cli_commands/report_commands.py` | 169 | `CACHE_DIR / "temp"` → `TEMP_DIR` |
| `cli_commands/theme.py` | 22 | `"data_cache/temp/theme"` → `TEMP_THEME_DIR` |
| `cli_commands/factor/_eval_cmds.py` | 820 | `"temp/evaluation/by_index"` → `TEMP_EVALUATION_DIR / "by_index"` |
| `attribution/backtest.py` | 12 | `"data_cache/temp/theme/backtest.png"` → `TEMP_THEME_DIR / "backtest.png"` |
| `evaluation/statistics/cap_stratification.py` | 355 | `"temp/mining/..."` → `TEMP_MINING_DIR / ...` |
| `ml/platform/components/optimization/utils.py` | 23 | `"data_cache/temp/optimization"` → `TEMP_OPTIMIZATION_DIR` |
| `ml/platform/components/report.py` | 52 | `Path("data_cache/temp/reports")` → `TEMP_REPORTS_DIR` |
| `ml/platform/components/viz_adapter.py` | 42, 103 | `"data_cache/temp/viz"` → `TEMP_VIZ_DIR` |
| `scoring/etf/scorer.py` | 35 | `"data_cache/temp/evaluation"` → `TEMP_EVALUATION_DIR` |
| `factors/llm_factors.py` | 29 | `"temp/llm_cache"` → `TEMP_LLM_CACHE_DIR` |

##### 19.3 CI check

`pre-commit` 加禁字规则：

```yaml
- id: forbidden-paths
  name: no hardcoded data_cache/temp
  entry: '(?i)data_cache[/"'"'"']\s*temp'
  language: pygrep
  files: \.py$
  exclude: ^(analysis_v2/core/config\.py|tests/.*)
```

##### 19.4 删 config.py:185 重复 EVALUATION_DIR

```python
# analysis_v2/core/config.py:185 删掉
- EVALUATION_DIR = CACHE_DIR / "temp" / "evaluation"
# 同时在 __all__ 里删 EVALUATION_DIR
# 全局 rg "from .* import.*EVALUATION_DIR" — 确认 0 处引用后删除
```

实测：`TEMP_EVALUATION_DIR` 在 line 119 已定义并被 6 个模块引用；`EVALUATION_DIR` 在 line 185 是重复，仅出现在 `__all__` (line 921)，**无模块实际 import**。

---

### Bug 20: 106 empty directories + cleanup mechanism

#### 修复方案

##### 20.1 一次性清理

```bash
find data_cache/temp -type d -empty -delete
find data_cache/temp -type d -name "factor audit" -exec rm -rf {} + 2>/dev/null || true
```

##### 20.2 引入 tempfile pattern（与 Bug 6 同步）

任何新代码用：

```python
import tempfile
from pathlib import Path

out_dir = Path(tempfile.mkdtemp(prefix="run_", dir=TEMP_BACKTEST_DIR))
try:
    # ... 计算 ...
    final_dir = TEMP_BACKTEST_DIR / run_id
    out_dir.rename(final_dir)
except Exception:
    # 异常时清理临时目录
    import shutil
    shutil.rmtree(out_dir, ignore_errors=True)
    raise
```

或扩 RunContext：

```python
@dataclass
class RunContext:
    # ...
    _tmp_dir: Path | None = None

    def output_dir(self, category_dir: Path) -> Path:
        # 第一次调用时建临时目录
        self._tmp_dir = Path(tempfile.mkdtemp(
            prefix=f"{self.run_id}_", dir=category_dir))
        return self._tmp_dir

    def __exit__(self, ...):
        # 成功 → rename 到正式位置；失败 → rmtree
        if self._exit_code == 0 and self._tmp_dir and self._category_dir:
            final = self._category_dir / self.run_id
            self._tmp_dir.rename(final)
        elif self._tmp_dir:
            shutil.rmtree(self._tmp_dir, ignore_errors=True)
```

##### 20.3 加定期清理脚本

新增 `analysis-v2 cleanup --empty-dirs` 子命令：

```python
# analysis_v2/cli_commands/cleanup.py
def cleanup_empty_dirs(root: Path = TEMP_DIR) -> int:
    removed = 0
    while True:
        new_removed = sum(1 for d in root.rglob("*") if d.is_dir() and not any(d.iterdir()))
        if new_removed == 0:
            break
        for d in root.rglob("*"):
            if d.is_dir() and not any(d.iterdir()):
                d.rmdir()
                removed += 1
        logger.info("Removed %d empty dirs in this pass", new_removed)
    return removed
```

---

## Phase 5 — P4-5 杂项（Bug 21-28）

### Bug 21: `ml/v3/models/` 空目录

```bash
rmdir data_cache/temp/ml/v3/models/ 2>/dev/null
```

`data_cache/ml_models/v3/` 才是真正的稳定模型目录，包含 14 个 pkl/json，无需变更。

如果将来要实现 model 序列化，应在 `cli_commands/ml.py` 调用 ctx 自动 mkdir，无需预先建空目录占位。

---

### Bug 22: `fix_stock_valuation_results.json` — 0 行

```json
{"total_fixed": 0, "total_downloaded": 0}
```

#### 修复方案

1. **删**（已 stale）：
   ```bash
   rm data_cache/temp/fix_stock_valuation_results.json
   ```
2. **修脚本**：找 `scripts/data/fix_stock_valuation*.py`，在写入 result.json 时
   ```python
   if total_fixed == 0 and total_downloaded == 0:
       logger.warning("No data fixed/downloaded — likely API error or no records matched")
       manifest["reason"] = "no_data_matched"  # 或 "api_error"
       # 检查 API 是否返回了非空 batch；非空但全 0 行才记录
   ```
3. **加 RunContext manifest**，记录修复原因。

---

### Bug 23: `remaining_fixes_results.json` — dv_ratio/dv_ttm gap

```json
"stock_valuation": {"missing": ["dv_ratio", "dv_ttm"], "tushare_backfill_rows": 7300000}
```

#### 修复方案

```python
# scripts/data/fix_stock_valuation.py（或对应脚本）
# 加补算逻辑：
def backfill_dv_ratio():
    """补算 dv_ratio = 现金分红 / 总市值，dv_ttm = 12 个月滚动分红 TTM / 总市值"""
    # 1. 从 stock_dividend 表拉取现金分红历史
    # 2. 从 stock_valuation 拉取 total_market_cap
    # 3. 按报告期计算 dv_ratio, dv_ttm
    # 4. 写回 stock_valuation
```

或暂时文档化为已知限制：

```markdown
# AGENTS.md 加段
## Known Limitations
- `stock_valuation` 表 7.3M 行缺 `dv_ratio` / `dv_ttm` — 待 2026-Q4 数据补算管道完成后修
```

---

### Bug 24: 新闻因子 5/4 路重复

实测 `factors/news_sentiment_factor.py` 注册 `news_sentiment_score` / `news_sentiment_raw`（cat="sentiment"）；`factors/news_factors.py` 注册 `news_sentiment_trend`（cat="news"）；`factors/__init__.py:194` 还注册 `news_v2_factors` 63 个。

需实地核查重复数据文件路径 — 问题描述里"9 files containing 18 rows"指 CSV 输出文件而非源数据文件。

#### 修复方案

```bash
# 删 stale CSV 中间产物（保留 *_final.csv）
find data_cache/temp -name "news_factors_step*.csv" -delete
find data_cache/temp -name "news_text_*.csv" -delete
find data_cache/temp -name "news_raw_*.csv" -delete
find data_cache/temp -name "news_intermediate_*.csv" -delete
# 保留 news_factors_final.csv
```

---

### Bug 25: `symbols_aa_common.txt` ≡ `symbols_aa_2024.txt`

```bash
# 验证内容一致
diff data_cache/temp/symbols_aa_common.txt data_cache/temp/symbols_aa_2024.txt
# 如一致：
rm data_cache/temp/symbols_aa_common.txt
# 如需保留作为入口，改为 symlink：
ln -s symbols_aa_2024.txt data_cache/temp/symbols_aa_common.txt
```

实测两文件各 914 行，均未被代码引用。

---

### Bug 26: ML v3 missing IC on 3 dates

`ml/v3/rolling_backtest/rolling_ic_series.csv` 在 2025-09-30, 2025-10-31, 2025-12-31 IC 缺失。

#### 修复方案

```python
# analysis_v2/core/ic_core.py:cross_sectional_ic 已对齐，问题在 forward_returns 计算
# 检查 FactorCache.with_returns 在月末的 forward_returns 计算

# 修复方案：在 IC 计算前显式 dropna
# evaluation/unified.py 的 ic() 方法：
def ic(self, factor_panel, returns_panel, ...):
    # 新增对齐后的 dropna
    factor_panel, returns_panel = align_dates(factor_panel, returns_panel)
    returns_panel = returns_panel.dropna(how='all', axis=0)  # 删全 NaN 行
    # 月末调仓日返回可能因 shift 而产生 NaN — 显式 capture
    if returns_panel.isna().all(axis=1).any():
        nan_dates = returns_panel.index[returns_panel.isna().all(axis=1)].tolist()
        logger.warning("Missing forward returns on: %s", nan_dates)
        # manifest 中记录
```

或在 IC 序列保留 NaN，但生成 report 时主动 raise warning。

---

### Bug 27: Rank transforms identical metrics

不是 bug，是 rank-based long-short 的正确行为（单调变换不影响排序）。只需**文档化**：

```python
# analysis_v2/ml/__init__.py 或 v3 strategy 注册处加注释：
# Note: For cross-sectional long/short strategies, monotonic transforms
#       (rank, zscore, abs(rank)) produce identical backtest metrics.
#       This is expected behavior. To compare transforms meaningfully,
#       use a non-rank-based strategy or compare with directional exposure.
```

加 `tests/test_ml_v3_transform_equivalence.py` 显式测试+记录该结论。

---

### Bug 28: data_qa-compare Parquet schema errors

实测 `data_cache/temp/data_fix/fix_report_20260703_195955.json` 有 schema 错误；`200531` 第二次无错误。需补 schema 校验：

```python
# analysis_v2/data/storage.py 或 scripts/data/fix_*.py
def validate_parquet_schema(df: pd.DataFrame, expected_cols: list[str]) -> None:
    """Parquet 写入前 schema 校验"""
    missing = set(expected_cols) - set(df.columns)
    if missing:
        raise ValueError(f"Schema mismatch: missing {missing}")

def validate_date_field_dtype(df: pd.DataFrame, col: str) -> None:
    """日期字段必须是 datetime64[ns]"""
    if col in df.columns:
        if not pd.api.types.is_datetime64_any_dtype(df[col]):
            df[col] = pd.to_datetime(df[col], errors='coerce')  # 自动修复
            logger.warning("Auto-converted %s to datetime64", col)
```

加到 `pre-commit` 的 `pytest tests/data/test_schema.py` CI 检查。

---

## 执行顺序与依赖

```
Phase 1 (P0) — 顺序执行
  ┌─ Bug 1.1 类 A (正交化修复) → 重跑 factor pool → 与商业源 corr 复测
  ├─ Bug 5 (walkforward) [独立]
  ├─ Bug 3 (NaN eval) [独立]
  └─ Bug 4 (pos_ratio) [需 Bug 3 完成]
  Bug 1.2 类 B (年化) → Bug 1.3 类 C (文档化) [依赖 1.1]
  Bug 2 (cleanup) [最后做]

Phase 2 (P1) — 部分 Bug 依赖 Bug 3 的 RunContext 改进
  ┌─ Bug 6 (RunContext contextmanager)
  ├─ Bug 12 (results → result)
  └─ Bug 11, 13 [独立]
  批量替换 cli_commands → Bug 6 完成

Phase 3 (P2) [用户确认后批量执行]
Phase 4 (P3) [Phase 2 完成后]
Phase 5 (P4-5) [随时]
```

---

## 验收标准

| Phase | 验收检查 |
|---|---|
| Phase 1 | `pytest tests/` 全过；`factor_verification/comparison_2024-07-01.csv` UNCORRELATED 数从 38 → ≤ 10；新 walkforward 测试覆盖边界；新 IC pos_ratio 测试断言负 IC 时 ratio<1.0 |
| Phase 2 | `analysis-v2 doctor --check-convention data_cache/temp/` 退出码 0；新 run 目录 100% 含 result.json + report.md + manifest.json |
| Phase 3 | `du -sh data_cache/temp/` 从 ~3.5GB → ~1.5GB |
| Phase 4 | `rg "data_cache/temp" analysis_v2/ --type py -g '!config.py'` 返回 0 行 |
| Phase 5 | 所有 stale 文件清理完成 |

---

## 用户决策点（实施前需确认）

1. **Bug 1 类 A**：是否合并 `cube_of_size` 与 `cube_of_size_barra`（推荐）还是重命名保留 dual registration？
2. **Bug 1 类 B**：是否新增 `_annualized` 后缀因子（向后兼容）还是原地修公式（向后不兼容）？
3. **Bug 14**：`factors_2020_2024/` 删 / 重命名 / 完整补算 2021-2024？
4. **Bug 16**：`comparison/factor_cache/` 1.4GB 是否可删？（涉及红线 `data_cache/` 修改）
5. **Bug 13**：因子名 `PBRATIO` 改为 `pb_ratio`（影响所有 ML/backtest 引用），还是只在 report 文件名小写化？
6. **Phase 2 顺序**：是先做 Bug 6 的 RunContext contextmanager（基础设施），还是先批量替换 cli_commands（迁移）？

请确认这 6 个决策点后开始 Phase 1 修复。

---

## 附录：实地核查证据

### A.1 compare_None_vs_None 目录列表

```
data_cache/temp/backtest/backtest_run_20260704_170612_cd8368/compare_None_vs_None_20260704_170612_b183d1
data_cache/temp/backtest/backtest_run_20260704_170714_e65e38/compare_None_vs_None_20260704_170714_962807
data_cache/temp/backtest/backtest_run_20260704_170802_560c14/compare_None_vs_None_20260704_170802_7f286e
```

3 个目录创建于 Jul 4 17:06-17:08，均为空目录。守卫 `cli_commands/backtest.py:798-802` 是后加的。

### A.2 unified_reports 文件计数

```bash
$ ls data_cache/temp/unified_reports/ | wc -l
5722
```

### A.3 comparison/factor_cache 体积

```bash
$ du -sh data_cache/temp/comparison/factor_cache/
1.4G    data_cache/temp/comparison/factor_cache/
```

### A.4 qlib_extract 空目录

```
data_cache/temp/qlib_extract_r6h125qt
data_cache/temp/qlib_extract_egd9fkvg
data_cache/temp/qlib_extract_4_pkea83
data_cache/temp/qlib_extract_bsfu4l2j
data_cache/temp/qlib_extract_spgwzt1f
```

5 个空目录，无代码引用。

### A.5 output/live 实测

```bash
$ ls output/live/ | wc -l
0
```

已空，可直接 `rmdir`。

### A.6 comprehensive_5group_ic.csv 首行

```csv
factor,group,period,n_dates,ic_mean,ic_std,ic_ir,ic_pos_ratio
circulating_market_cap,小盘暴露,①Q1震荡,56,-0.02781182521451344,0.17935486850448962,-0.15506590619154145,1.0
```

`ic_mean=-0.0278` 但 `ic_pos_ratio=1.0` — 在 ic_core.py 计算逻辑下不可能。CSV 是 2026-06-29 stale 输出，无脚本生成。

### A.7 config.py 重复 EVALUATION_DIR

```
line 119: TEMP_EVALUATION_DIR = TEMP_DIR / "evaluation"  # 正确
line 185: EVALUATION_DIR = CACHE_DIR / "temp" / "evaluation"  # 重复，同值
line 921: "EVALUATION_DIR" in __all__  # 但无模块 import
```

### A.8 ml_models 实测

```
data_cache/ml_models/v3/            — 14 文件（6 实验 + 8 生产 pkl/json）
data_cache/temp/ml/v3/models/      — 0 文件（空目录）
```

---

## 变更历史

- **2026-07-08** 初版 — 28 bug 完整修复方案，等待 6 个用户决策点确认
