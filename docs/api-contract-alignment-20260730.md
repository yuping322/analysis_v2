# API 契约对齐报告 — 2026-07-30

- **日期**：2026-07-30 (UTC+8)
- **触发**：用户请求「`docs/api_reference.md` 代码也迭代过好多版本了，这个 api 是否合理。并且和代码依然对应」
- **范围**：`analysis_v2/api/__init__.py`（约 1620 行）+ `docs/api_reference.md`
- **执行时长**：约 30 分钟
- **对齐目标**：文档 ↔ 代码 100% 一致；`__all__` / `do()` task_map / facade v1 签名三重契约不破

## 摘要

完成 `docs/api_reference.md` 与 `analysis_v2/api/__init__.py` 的全面对齐审计，落地 10 项修复，其中 4 项 P0（破坏用户调用）、3 项 P1（误导或过期）、3 项 P2（细节）。

| 严重度 | 类别 | 数量 | 主要问题 |
|---|---|---|---|
| P0 | 文档漂移 | 3 | `__all__` 漏 27 个 / 路由表漏 15 task / 3 处返回形状错 |
| P0 | 代码 bug | 1 | `do()` docstring 自带的示例用错参数名（`returns` → `close_panel`） |
| P1 | 文档漂移 | 5 | 路径 `api.py` → `api/__init__.py` / 5 个缺 `Source:` / `compute_factors` 漏字段 |
| P1 | 过期内容 | 2 | stale 注释「All seven / stateless」/ `__api_version__` 未入文档 |
| P2 | 设计债 | 2 | `walkforward` vs `walk_forward_ic` 名字混淆 / lifecycle hooks 无文档 |

**API 设计骨架本身是合理的**：`do()` 单一入口 + 直接导入双轨 + facade v1 锁定签名（ADR-0006）+ `__api_version__` semver 四件套配合得当。本次工作主要是消除文档与实现的累积漂移，不调整 API 形态。

## 详细发现

### F1. 【P0】`__all__` 漏 27 个公共符号，`import *` 几乎不可用

**位置**：[analysis_v2/api/__init__.py:1609-1620](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/__init__.py:1609)（修复前）

**问题**：原 `__all__` 只列了 9 个 W6-MVP 类（`IndustrySignal` 等），注释声称 *existing API functions are exported implicitly*。Python 实际语义是**一旦定义 `__all__` 就严格按它来**——`from analysis_v2.api import *` 拿不到 `do` / `load_factors` / `quick_eval` / `evaluate_factors` 等全部核心入口。

**影响**：
- 文档首页示范 `from analysis_v2.api import *` 实际只拿 9 个名字
- 任何 agent 按文档演示代码跑立刻 `ImportError`
- `do`（统一入口）本应在 `__all__` 第一位，但漏了

**修复**：补全到 36 个公开符号（27 个新增），分 7 个语义分组（统一入口 / 数据加载 / 因子计算 / 因子评估 / 市场评估 / API facade v1 / W6-MVP）。

**验证**：`from analysis_v2.api import *` 后所有 36 个名字 `hasattr` 都为真。

---

### F2. 【P0】`do()` 路由表文档漏 15 个 task

**位置**：原文档「路由表」节 vs [analysis_v2/api/__init__.py:799-832](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/__init__.py:799) `task_map`

**问题**：原文档路由表只列 15 个 task，`task_map` 实际 30 个。漏掉的恰好是 API facade v1 的 7 个核心 + 事件数据 2 个 + 因子生命周期 4 个 + `conditional_ic` / `factor_pipeline`。

**修复**：路由表扩充到 30 个，按 `task_map` 顺序排列；facade v1 7 个标 ⭐ + 加 ADR-0006 链接；表后注明 `walkforward` 与 `walk_forward_ic` 语义差异。

---

### F3. 【P0】三处返回值形状与代码不符

| 函数 | 文档说 | 代码实际 |
|---|---|---|
| `walkforward` | `{"train": ic_summary, "test": ..., "test_daily_ic": Series}` | `{"periods": {f"period_{p}d": {"train", "test"}}, "train_ic_daily": {p: Series}, "test_ic_daily": {p: Series}}`（[L1010-1030](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/__init__.py:1010)） |
| `group_returns` | `DataFrame(group x date)` | `DataFrame(group × metrics)` 含 `mean/std/sharpe/n_dates/cum_return/monotonicity`（[L1184](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/__init__.py:1184)） |
| `data_quality` | `{"pb_ratio": {"coverage": 0.98, ...}}` 平铺 | `{"pb_ratio": {"availability": {...}, "quality": {"coverage", "nan_ratio", ...}}}` 二层嵌套，且无 `n_symbols` / `n_dates` 字段（[L1063](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/__init__.py:1063)） |

**影响**：按文档示例读返回值的字段名（如 `data_quality()["coverage"]`）会 `KeyError`。

**修复**：三处示例输出全部改写为实际结构。

---

### F4. 【P0】代码自带 docstring 用错参数名

**位置**：[analysis_v2/api/__init__.py:17](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/__init__.py:17)（模块顶部 docstring 内）

**问题**：示例 `do("eval_ic_decay", factor_panel=..., returns=...)` —— 但 `eval_ic_decay` 的第二个参数是 `close_panel` 不是 `returns`，照搬会 `TypeError`。

**修复**：改为 `do("eval_ic_decay", factor_panel=..., close_panel=...)`。

**关联**：[L24](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/__init__.py:24) 同段落的 `eval_ic_decay(factor_panel, returns, ...)` 也一并修正。

---

### F5. 【P1】11 处 `Source:` 路径与行号全部失效

**位置**：`docs/api_reference.md` 中所有「Source: `analysis_v2/api.py:<line>`」字段

**问题**：文档假定 API 在 `analysis_v2/api.py` 单文件，但实际是包 [analysis_v2/api/__init__.py](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/__init__.py)（含 3 个子模块）。全部 11 处路径 + 行号失效。

**修复**：统一改成 `Source: [analysis_v2/api/__init__.py:<line>](...)`，行号按当前真实 def 行重对，并补 5 个原 "⬥ NEW" 函数（`custom_factor` / `neutralize` / `walkforward` / `data_quality` / `group_returns`）的 `Source:` 字段。

**验证脚本**：grep `Source:.*:NNN)` 抽出所有 25 个 `Source:` 引用，每个 ref 的行号必须落在某个 `def` 行上或被某个 def 包裹；脚本报告 `orphan = 0`。

---

### F6. 【P1】`compute_factors()` 示例输出漏字段

**位置**：[docs/api_reference.md §compute_factors 示例](/Users/fengzhi/Downloads/git2/analysis_v2/docs/api_reference.md)（修复前）

**问题**：示例 `{"status": "completed", "dates_processed": 22, "dates_total": 22, "factors_total": 85}`，实际代码（[L478](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/__init__.py:478)）多返 `elapsed_seconds` 字段。

**修复**：示例补 `elapsed_seconds: 12.3`。

---

### F7. 【P1】过期注释「All seven are thin, stateless wrappers」

**位置**：[analysis_v2/api/__init__.py:1223-1238](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/__init__.py:1223)（修复前）

**问题**：注释说「All seven are thin, stateless wrappers: pandas/dict in, dict out, no implicit reads or writes to data_cache」——三处错：
1. 数量不是 seven（facade v1 实际有 7 个但描述位置在 7 个 def 之上，逻辑对——但实际是 7 个没错，问题在第 2/3 点）
2. 不是全部 stateless：`custom_factor`（[L843](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/__init__.py:843)）写 `data_cache/factors/custom/<name>/`，`factor_pipeline`（[L1090](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/__init__.py:1090)）写 `TEMP_EVALUATION_DIR/factor_pipeline_*.md`
3. 契约描述模糊：「thin wrappers」没说清 *facade 7 个* 与 *普通公共函数* 的边界

**修复**：注释重写为契约级描述——冻结签名 / ValueError 错误语义 / 纯 panel-in/dict-out 三条约束 + 旁注哪些公共函数有副作用。

---

### F8. 【P1】`__api_version__` 完全未入文档

**位置**：[analysis_v2/api/__init__.py:56](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/__init__.py:56) 定义 `__api_version__ = "1.0.0"`

**问题**：semver 版本号 + ADR-0006 是外部消费方（qsearch 项目）判断稳定性的唯一信号，但文档完全不提。违反项目惯例「外部契约必须可被消费方发现」。

**修复**：
- 文档头加 `__api_version__ = "1.0.0"` 说明
- 注意事项节加 breaking change 流程（同步 bump major + 更新 `EXPECTED_PARAMS`）
- 新增「API facade v1」专节解释锁定测试机制

---

### F9. 【P2】`walkforward` vs `walk_forward_ic` 名字混淆

**位置**：[analysis_v2/api/__init__.py:793](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/__init__.py:793) `task_map`（两条 entry）

**问题**：
- `walkforward(factor_name, ...)` — legacy 单因子评估，按名字走 + 加载缓存面板
- `walk_forward_ic(factor_panel, ...)` — facade v1，按 in-memory panel + IC 级 walk-forward

签名 / 返回结构 / gates 都不一样，但名字只差一个下划线和 `ic` 后缀。

**修复**：文档加 ⚠️ 对比块，明确：
- 调用形态（名字 vs 面板）
- 输入语义（缓存命中 vs in-memory）
- 适用场景（单因子报告 vs 检索漏斗中段）

---

### F10. 【P2】生命周期 hooks 无文档

**位置**：[analysis_v2/api/__init__.py:682-790](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/__init__.py:682) `_api_factor_ingest` / `_api_factor_graduate` / `_api_strategy_certify` / `_api_strategy_decay`

**问题**：4 个生命周期 hook 走 `do()` 路由但**不在** facade v1 锁定范围（签名可演进），文档完全不提。下游开发者无从发现它们存在。

**修复**：文档加「因子生命周期 hooks」专节，列表说明用途 + 指向源码行号 + 建议试错式调用。

---

## API 设计骨架评估

| 维度 | 评估 | 证据 |
|---|---|---|
| 入口分层 | ✅ 合理 | `do()`（Agent 友好）+ 直接 import（库内）+ facade v1（外部契约）三层边界清晰 |
| 错误语义 | ✅ 合理 | facade v1 7 个都抛 `ValueError` 不返 sentinel（test_api_contract.py::test_facade_error_semantics_raise_valueerror_not_sentinel 锁） |
| 版本治理 | ✅ 合理 | `__api_version__` semver + `test_api_contract.py::EXPECTED_PARAMS` 锁签名，破坏性变更须同步 bump |
| 副作用边界 | ✅ 合理 | facade v1 纯 panel in/out；其他公共函数（`custom_factor` / `factor_pipeline` / `compute_factors`）允许写 cache，按语义需要设计 |
| 命名一致性 | ⚠️ 有坑 | `walkforward` vs `walk_forward_ic` 同质化命名易混，需文档明确对比 |
| 私有函数暴露 | ⚠️ 有债 | `_api_factor_ingest` 等以 `_` 前缀但仍注册到 `do()` 路由，可考虑改成非下划线前缀的薄 wrapper |

**结论**：API 形态本身不需要重设计，本次对齐只补文档与修小 bug。

---

## 未触及（留给后续）

1. **`_load_specific_factors` 复杂度**（[L64](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/__init__.py:64)）：ruff C901/PLR0912/PLR0915 三连警告（29 complexity / 28 branches / 79 statements），与本次对齐无关，是历史遗留债
2. **`export_signals_csv` 别名**：[analysis_v2/api/industry_signal.py:253](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/industry_signal.py:253) 是 `export_industry_signals` 的别名，`tests/api/test_hybrid_framework.py:41` 显式测了它——保留作为兼容性层
3. **`IndustrySignal` 等通过模块级 `from … import` 重新导出**：[L1593-1603](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/api/__init__.py:1593) 的 import 语句每次导入 `analysis_v2.api` 都会触发 `industry_signal` / `human_picks` 子模块加载；可考虑挪进函数体做 lazy import

---

## 验证清单

| 检查项 | 命令 / 脚本 | 结果 |
|---|---|---|
| `__all__` 36 符号全部 resolve | `python -c "import analysis_v2.api as a; [hasattr(a, n) for n in a.__all__]"` | 36/36 ✅ |
| `do()` task_map 30 task | `python -c "import analysis_v2.api; …; print(avail)"` | 30 ✅ |
| 文档路由表 == task_map | grep + 对比集合 | diff = ∅ ✅ |
| `Source:` 行号全在 def 行上 | grep `Source:.*:NNN\)` + AST 解析 | 25 个全部命中 ✅ |
| `analysis_v2/api.py:` 残留 | grep `analysis_v2/api.py:` docs/api_reference.md | 0 ✅ |
| facade 签名锁定 | `pytest tests/api/test_api_contract.py -m "not slow"` | 41 passed, 4 xfailed, 12 xpassed ✅ |
| `__api_version__` semver | test_api_contract.py::test_api_version_is_semver_like | ✅ |
| lint 新增 warning | `ruff check analysis_v2/api/__init__.py docs/api_reference.md` | 0 新增（pre-existing `_load_specific_factors` 复杂度与本任务无关） ✅ |

---

## 变更文件

| 文件 | 类型 | 摘要 |
|---|---|---|
| `analysis_v2/api/__init__.py` | 修复 | `__all__` 36 个；do() 示例用 `close_panel`；过期注释重写；header docstring 补全 task_map 说明 |
| `docs/api_reference.md` | 重写 | 路由表 30 task；3 处返回形状修对；5 处缺 Source: 补全；新增 4 节（事件数据/生命周期/facade v1/W6-MVP）；顶部加指向本文档的链接 |
| `docs/api-contract-alignment-20260730.md` | 新增 | 本报告 |
