# Git Review — 2026-06-11

**分析对象**: `main` 分支 (HEAD: `710d641`)
**时间窗口**: 2026-05-26 → 2026-06-08（13 天，10 个提交）
**分析方式**: 隔离 worktree 内只读 git 审计（不修改代码）
**总变更规模**: 约 30,000+ 行新增，约 1,000 行删除

---

## 1. 本次提交清单

| # | Hash | 日期 | 标题 | 风险 | 关注点 |
|---|------|------|------|------|--------|
| 1 | `f509c01` | 05-26 22:17 | e | P1 | 对抗检验 + 反过拟合模块（1312 行新增） |
| 2 | `ea3d17e` | 05-27 09:06 | e | P3 | factor_batch loader 微调 + git-review doc |
| 3 | `92e6904` | 05-27 15:11 | eee | P1 | DuckDB 共享线程池 + SessionCache clear/close 分离 |
| 4 | `7a674c9` | 05-28 19:17 | dr | P2 | DuckDB 修复 + live-trading 设计文档（1540 行） |
| 5 | `07b6991` | 05-29 09:19 | dr | P3 | factors/base 微调 + 38 个 docs 文件 |
| 6 | `238382e` | 06-06 14:20 | merge | P0 | **因子验证修复合并** — 核心改动，影响面极大 |
| 7 | `147b36b` | 06-06 14:38 | merge | P0 | factor-validation 分支合并，176 文件变更 |
| 8 | `7d82418` | 06-06 15:27 | ere | P0 | merge 冲突收尾，6000+ 行测试 dump |
| 9 | `c81202b` | 06-08 09:16 | er | P0 | IC 半衰期重写 + safe_eval + A+ 阈值变更 + 8 个 scripts |
| 10 | `710d641` | 06-08 10:19 | er | P0 | ic_half_life 修复 + ST 涨跌停 + safe_eval 集成 + 边界测试 |

> **重要背景**: 与上一次 review (2026-06-08) 对比，本窗口新增了 2 个提交（`c81202b` 和 `710d641`），它们位于 `main` 上。上一次 review 覆盖的是 `pre-factor-vectorization` 分支，当时 HEAD 是 `7d82418`。现在 `main` 已追上 `pre-factor-vectorization`，说明该分支已被合并（或 main 被 fast-forward 到该分支）。

---

## 2. 风险分布总览

| 等级 | 数量 | 主要问题 |
|------|------|----------|
| **P0** | 7 | 脚本硬编码用户路径、ic_half_life 语义变更、A+ 阈值静默下调、测试文件 dump、ST 涨跌停遗漏、safe_eval None 静默、merge 冲突质量 |
| **P1** | 5 | DuckDB 全局线程池生命周期、session_cache close/clear 双重调用、safe_eval 导入脆弱性、expression_bank 无迁移删除、_denorm_to_factorall 重命名 |
| **P2** | 4 | pd.to_datetime format="mixed"、docs 文件泛滥、scripts 治理违规、RawBetaFactor 别名 |
| **P3** | 2 | 提交信息质量、测试目录不一致 |

---

## 3. 详细分析

### 3.1 P0 — 高风险

#### P0-1: 脚本硬编码用户路径（新发现）

**Commit**: `c81202b`
**文件**: `scripts/agent10_integrate_v2.py`, `scripts/agent10_integrate_v3.py`, `scripts/analyze_stocks_track.py`, `scripts/analyze_stocks_track_v2.py`
**性质**: **不可移植，在其他机器上必然崩溃**

这 4 个脚本的 `PROJECT_ROOT` 硬编码为 `/Users/fengzhi/Downloads/git2/analysis_v2`：

```python
PROJECT_ROOT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
```

其他脚本（`agent1_hs300_analysis.py`, `agent5_k8_eval.py`, `agent6_k12_eval.py`, `backtest_robotics_signal.py`）似乎使用相对导入或 `Path(__file__).resolve().parents[1]`，不存在此问题。

**风险**: 任何人在不同路径 clone 仓库后运行这 4 个脚本会直接 `FileNotFoundError`。这在 CI 环境、其他开发者机器、或路径变更后都会立即暴露。

**建议**: 统一改为 `Path(__file__).resolve().parents[1]`，或使用 `os.environ.get("ANALYSIS_V2_ROOT")` 作为 fallback。

---

#### P0-2: ic_half_life 语义变更 — 退化场景返回值翻转（新发现，2 次迭代）

**Commit**: `c81202b` (重写) → `710d641` (修复)
**文件**: `analysis_v2/core/ic_core.py`
**性质**: **默认行为静默变更，影响所有 IC 半衰期消费者**

`c81202b` 重写了 `ic_half_life`，从指数衰减拟合改为 Spearman 自相关插值法。关键语义变更：

| 场景 | 旧版返回值 | 新版返回值 | 影响 |
|------|-----------|-----------|------|
| lag-1 ACF ≤ 0.5 | `acf[0][0]` (即 1) | `0.0` | 因子被认为无持续性 |
| 所有 lag ACF > 0.5 | `acf[-1][0]` (即 20) | `0.0` | 强持续因子被判为不可估 |
| 正常衰减 | 插值 | 插值 | 数值可能轻微漂移 |

`710d641` 进一步修正了 `c81202b` 的一个问题：当 lag-1 ACF ≤ 0.5 时，原 `c81202b` 返回 `float(acf[0][0])`（即 1），现在改为返回 `0.0`。这更合理（衰减极快 = 半衰期不可靠估计），但又是一次静默行为变更。

**风险**: `ic_half_life` 被 A+ 评级（`APlusCriteria.min_ic_half_life`）、FactorEvalResult、pipeline 等多处消费。在 `c81202b` 中 A+ 的 `min_ic_half_life` 从 10 降到 0（balanced preset），配合这次重写，半衰期指标的语义已完全改变。

**建议**: 在 docstring 中明确标注 breaking change。下游消费者应检查 `ic_half_life` 返回值是否被用于排序/筛选。

---

#### P0-3: A+ 评级阈值静默大幅下调（新发现）

**Commit**: `c81202b`
**文件**: `analysis_v2/ml/alpha_lab/config.py`
**性质**: **默认行为变更，无 deprecation 周期**

`APlusCriteria` 类默认值和 preset 语义完全重构：

| 参数 | 旧默认 (strict) | 新默认 (balanced) | 变化 |
|------|----------------|-------------------|------|
| `min_total_score` | 95.0 | 85.0 | **-10** |
| `min_ir_per_year` | 0.5 | 0.3 | **-40%** |
| `min_anti_overfit_score` | 100.0 | 75.0 | **-25** |
| `min_ic_half_life` | 10.0 | 0.0 | **完全移除** |
| `min_pools_passed` | 3 | 2 | **-1** |
| `min_pool_ir` | 0.3 | 0.2 | **-33%** |
| `min_nw_p_value` | 0.01 | 0.05 | **放宽 5x** |

同时 `from_preset()` 默认参数从 `"strict"` 改为 `"balanced"`。这意味着任何未显式传 `criteria_preset="strict"` 的代码都会使用宽松得多的阈值，可能将之前不合格的因子标记为 A+。

**风险**: 已注册的 A+ 因子池可能被污染。如果 pipeline 重新运行，之前被拒绝的因子现在可能通过，而调用方没有意识到阈值变了。

---

#### P0-4: 测试文件集中 dump（延续）

**Commit**: `7d82418`
**文件**: 7 个新测试文件（`analysis_v2/tests/test_edge_case_20260530*.py` 等），约 6,000+ 行
**性质**: **测试质量无法保证，与代码版本可能不一致**

这些测试的日期标记为 2026-05-30/31，但提交日期是 2026-06-06。在 merge 冲突解决期间大量测试被一次性提交，没有对应的生产代码变更在同一 commit 中。测试可能针对的是 merge 前的旧代码状态。

**建议**: 运行这些测试确认它们仍然通过。如果有失败，评估是测试过时还是代码回归。

---

#### P0-5: ST 股票涨跌停比例遗漏修复 — 但旧 API 仍暴露

**Commit**: `710d641`
**文件**: `analysis_v2/data_download/fetcher.py`
**性质**: **修复了一个真实 bug，但 API 设计留下隐患**

`_limit_ratio` 原本不区分 ST 股票（ST 涨跌停 5% vs 正常 10%/20%），导致 limit_data 计算错误。修复添加了：
- `_get_st_set()` 懒加载 ST 集合（三级 fallback）
- `_limit_ratio_with_st()` 新方法
- `_limit_ratio` 保留但改名为"忽略 ST 状态"

**风险**: `_limit_ratio` 是 `@staticmethod` 且 public。外部调用方如果不知道有 `_limit_ratio_with_st`，仍会拿到错误的涨跌停比例。没有添加 deprecation 标记。

**建议**: 给 `_limit_ratio` 添加 `DeprecationWarning`，或在 docstring 中标注应使用 `_limit_ratio_with_st`。

---

#### P0-6: safe_eval 返回 None 的静默失败模式

**Commit**: `c81202b` (引入) → `710d641` (集成)
**文件**: `analysis_v2/ml/alpha_lab/evaluation/safe_eval.py`, `pipeline.py`
**性质**: **设计选择 — 需所有调用方正确检查 None**

`safe_eval_factor` 在以下情况返回 None（不抛异常）：
- 语法错误
- AST 白名单校验失败
- eval 运行时异常
- 结果无法归一化为 Series

`710d641` 中 pipeline.py 的 `_compute_wide` 和 `cmd_backtest` 正确检查了 None。但 `safe_eval_factor` 是公开 API — 任何未来调用方忘记检查 None 都会导致 `AttributeError: 'NoneType' object has no attribute 'index'`。

**建议**: 考虑添加一个 `strict: bool = False` 参数，strict 模式下抛出异常而非返回 None，便于调试。

---

#### P0-7: Merge 提交中残留的冲突标记

**Commit**: `7d82418`
**文件**: `analysis_v2/factor_batch/expr_evaluator.py`, `analysis_v2/factor_batch/pipeline.py`
**性质**: **代码清理不彻底**

`expr_evaluator.py` 中有一个孤立的 `)` 被删除（merge 冲突残留）。`pipeline.py` 中有 `<<<<<<< HEAD` / `>>>>>>> merge-factor-validation` 冲突标记已被清理，但 `_filter_existing_factors` 函数签名从旧实现完全替换为新实现 — 这种级别的函数替换在 merge commit 中应该被更仔细地审查。

---

### 3.2 P1 — 中高风险

#### P1-1: DuckDB 全局线程池生命周期

**Commit**: `92e6904`
**文件**: `analysis_v2/core/store/duckdb.py`
**性质**: **修复了一个真实问题，但引入新的生命周期风险**

`_QUERY_EXECUTOR` 是模块级全局 `ThreadPoolExecutor(max_workers=4)`，通过 `atexit.register` 清理。这个修复解决了"interpreter shutdown"错误（之前每次查询创建新线程池）。

**风险**:
- 模块导入即创建线程池（即使 DuckDB 从未被使用）
- `atexit` 的 `wait=True` 可能阻塞进程退出（如果查询卡住）
- `_shutdown_query_executor` 没有 try/except 保护 — 如果 shutdown 时抛异常，atexit 会静默吞掉

**建议**: 改为 lazy initialization，在首次查询时才创建线程池。

---

#### P1-2: SessionDataSource clear/close 分离 — 双重清理

**Commit**: `92e6904`
**文件**: `analysis_v2/data/session_cache.py`
**性质**: **设计改进，但 `__del__` 路径有多余操作**

`clear()` 现在只释放缓存，不关闭 DuckDB 引擎。`close()` 调用 `clear()` 后再关闭引擎。`__del__` 调用 `close()`。

**风险**: `close()` → `clear()` 会清理所有缓存，然后 `__del__` → `close()` → `clear()` 会尝试再次清理已为空的字典。功能上无害，但如果 `clear()` 未来有副作用（如日志、统计），会产生重复记录。

---

#### P1-3: safe_eval 对 core.transform 的脆弱导入

**Commit**: `c81202b`
**文件**: `analysis_v2/ml/alpha_lab/evaluation/safe_eval.py`
**性质**: **20+ 个显式导入，任一改名即 import 时崩溃**

```python
from analysis_v2.core.transform import safe_boll as _safe_boll
from analysis_v2.core.transform import safe_delta as _safe_delta
# ... 18 more
```

这些导入在模块加载时执行。如果 `core.transform` 中任何一个函数被重命名或删除，`import analysis_v2.ml.alpha_lab.evaluation.safe_eval` 就会抛出 `ImportError`，即使调用方根本没用到 safe_eval。

**建议**: 使用 `import analysis_v2.core.transform as _t` 然后通过 `getattr` 延迟访问，或至少用 try/except 包裹。

---

#### P1-4: expression_bank.py 无迁移删除

**Commit**: `c81202b`
**文件**: `analysis_v2/ml/alpha_lab/mining/expression_bank.py`（删除，73 行）
**性质**: **Breaking change，无 deprecation**

`expression_bank.py` 被直接删除，没有 deprecation warning，没有迁移指南。任何 `from analysis_v2.ml.alpha_lab.mining.expression_bank import ...` 会直接 `ImportError`。

---

#### P1-5: `_denorm_to_factorall` 本地副本删除

**Commit**: `710d641`
**文件**: `analysis_v2/ml/alpha_lab/grading/pool_grader.py`
**性质**: **代码去重，但依赖私有函数公开化**

`pool_grader.py` 中本地的 `_denorm_to_factorall` 被删除，改为导入 `universe.py` 中的 `_denormalize_to_factorall`。后者原本是私有函数（`_` 前缀），现在被跨模块引用。如果 `universe.py` 未来将该函数改为真正的内部实现，`pool_grader.py` 会再次断裂。

**建议**: 如果 `_denormalize_to_factorall` 被多处使用，去掉 `_` 前缀使其成为公开 API。

---

### 3.3 P2 — 中等风险

#### P2-1: pd.to_datetime format="mixed"

**Commit**: `92e6904`
**文件**: `analysis_v2/factors/base.py`
**性质**: **pandas 2.0+ 特性，性能影响不确定**

`pd.to_datetime(df["date"], format="mixed")` 允许混合格式解析（如部分行是 `YYYY-MM-DD`，部分是 `YYYYMMDD`）。`format="mixed"` 会逐元素推断格式，在大量行时可能显著降低性能。考虑到这是因子基类的 `_normalize_output` 方法（每个因子计算都会调用），需要关注。

---

#### P2-2: docs/ 文件泛滥

**Commit**: `07b6991`（38 个文件）、`710d641`（6 个文件）
**性质**: **仓库膨胀，文档质量参差不齐**

`docs/` 目录下存在大量中间工作文档，命名模式为 `{type}-{timestamp}.md`（如 `factor-validation-2026-06-07-2325.md`, `api-contract-audit-2026-05-28-1412.md`）。这些是 agent 自动生成的工作文档，包含分析中间结果。目前已累积 50+ 个此类文件。

**建议**: 定期清理超过 7 天的中间文档，或将它们移到 `docs/archive/`。

---

#### P2-3: scripts/ 目录治理违规

**Commit**: `c81202b`
**文件**: 8 个新脚本，共约 3,000 行
**性质**: **违反 scripts 治理规范**

新增的脚本（`agent10_integrate_v2.py`, `agent10_integrate_v3.py`, `agent1_hs300_analysis.py`, `agent5_k8_eval.py`, `agent6_k12_eval.py`, `analyze_stocks_track.py`, `analyze_stocks_track_v2.py`, `backtest_robotics_signal.py`）属于研究/分析类脚本。根据项目 CLAUDE.md 的 scripts 治理规范：

- 临时调试脚本应放 `scripts/debug/`（完成后删除）
- 长期脚本需要 docstring、类型注解
- 部分脚本有硬编码路径（见 P0-1）

`scripts/debug/eval_base_factors.py` 被放在 `debug/` 子目录符合规范。

---

#### P2-4: RawBetaFactor 别名缺少 deprecation 标记

**Commit**: `7d82418`
**文件**: `analysis_v2/factors/commercial/risk_extra.py`
**性质**: **向后兼容别名，但无迁移指引**

```python
# Backward-compatible alias
RawBetaFactor = RawBetaExtraFactor
```

只有一个注释，没有 `DeprecationWarning` 或 `__deprecated__` 标记。未来删除时可能再次造成 breakage。

---

### 3.4 P3 — 低风险

#### P3-1: 提交信息不可读

所有 10 个提交的消息都是无意义的占位符：`"er"`, `"ere"`, `"eee"`, `"dr"`, `"e"`。这使得 `git log --oneline` 和 `git bisect` 几乎不可用。考虑到这些提交包含大量实质性变更（3 万行+），可追溯性严重受损。

#### P3-2: 测试目录不一致

部分测试放在 `tests/`（如 `tests/test_edge_case_20260608.py`），部分放在 `analysis_v2/tests/`（如 `analysis_v2/tests/test_edge_case_20260530.py`）。两个目录的 `conftest.py` 和 pytest 配置可能不同，导致 CI 中某些测试被跳过或重复运行。

---

## 4. 模块影响面分析

| 模块 | 变更量 | 风险等级 | 说明 |
|------|--------|----------|------|
| `ml/alpha_lab/` | ~5,000 行 | **P0** | safe_eval 引入、pipeline 重构、A+ 阈值变更、expression_bank 删除 |
| `core/` | ~500 行 | **P0** | ic_half_life 重写、异常基类新增、config 路径常量、normalize 修复 |
| `scripts/` | ~3,000 行 | **P0** | 8 个新脚本，4 个有硬编码路径 |
| `data_download/` | ~350 行 | **P0** | ST 涨跌停修复、_limit_ratio API 设计 |
| `tests/` | ~7,000 行 | **P1** | 边界测试集中 dump，目录不一致 |
| `evaluation/` | ~600 行 | P1 | 对抗检验 + 反过拟合模块新增 |
| `backtesting/` | ~400 行 | P2 | chart_utils、runner 新增，merge 引入 |
| `factor_batch/` | ~30 行 | P2 | merge 冲突清理、_filter_existing_factors 替换 |
| `docs/` | ~10,000 行 | P3 | 中间文档泛滥 |

---

## 5. 与上次 review 的 P0 跟踪

上次 review (2026-06-08) 在 `pre-factor-vectorization` 分支上标记了 5 个 P0。现在 `main` 已追上该分支：

| 上次 P0 | 状态 | 说明 |
|---------|------|------|
| pandas 1.x→2.x 主版本升级 | **已落地** | pyproject.toml 要求 `pandas>=2.0`，需确认 CI 通过 |
| IC 计算 min_stocks 10→5 | **仍存在** | `cross_sectional_ic` 默认参数未恢复 |
| 测试文件 dump | **仍存在** | 本次新增更多测试文件 |
| merge 冲突解决质量 | **已清理** | `710d641` 和 `7d82418` 清理了残留标记 |
| 依赖变更 jqdatasdk 强依赖 | **仍存在** | jqdatasdk 仍在主依赖中 |

---

## 6. 建议优先级

1. **立即修复**: 4 个脚本的硬编码路径（P0-1）— 一行改动，影响面明确
2. **本周内**: A+ 阈值变更（P0-3）需通知所有使用者并更新文档
3. **本周内**: 清理 `docs/` 中间文件，保留最终版本
4. **下次发布前**: ic_half_life 语义变更需在 changelog 中明确标注
5. **持续**: 改进提交信息质量，至少包含模块名和简要描述
