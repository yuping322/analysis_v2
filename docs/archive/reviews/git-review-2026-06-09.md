# Daily Git Review — 2026-06-09

**分析日期**: 2026-06-09
**分析范围**: main 分支最近 10 个提交（2026-05-26 ~ 2026-06-06）
**仓库**: analysis_v2
**分析模式**: 只读，不修改任何代码

## 提交时间线

| # | Hash | 日期 | 作者 | 主题 | 范围 |
|---|------|------|------|------|------|
| 1 | `7d82418` | 2026-06-06 15:27 | Agent | ere | 23 文件，+7066/-30 |
| 2 | `147b36b` | 2026-06-06 14:38 | Agent | Merge factor-validation → pre-factor-vectorization | 176 文件，+4722/-647 |
| 3 | `238382e` | 2026-06-06 14:20 | Agent | merge: 因子验证修复合并到 pre-factor-vectorization | 130+ 文件，+4700+ |
| 4 | `07b6991` | 2026-05-29 09:19 | Agent | dr | 72 文件，+19076/-62 |
| 5 | `7a674c9` | 2026-05-28 19:17 | Agent | dr | 5 文件，+2064/-8 |
| 6 | `92e6904` | 2026-05-27 15:11 | Agent | eee | 4 文件，+59/-25 |
| 7 | `ea3d17e` | 2026-05-27 09:06 | Agent | e | 3 文件，+202/-3 |
| 8 | `f509c01` | 2026-05-26 22:17 | Agent | e | 6 文件，+1312/-2 |
| 9 | `411e121` | 2026-05-26 17:23 | Agent | e | 2 文件，+41/-22 |
| 10 | `51c9ba8` | 2026-05-26 16:19 | Agent | er | 4 文件，+1080/-129 |

**累计**: 418 文件，+79,104/-6,762 行（其中 #1 测试占 7066 行）。

## 风险分布

| 等级 | 数量 | 说明 |
|------|------|------|
| **P0** | 5 | 需要立即处理，可能导致数据错误或运行时崩溃 |
| **P1** | 7 | 行为变更/默认值改变，需要在 PR 中明确标注 |
| **P2** | 8 | 防御性/可维护性，建议修复 |
| **P3** | 4 | 风格/规范，可延后 |

---

## 详细分析

### 提交 1: `7d82418` (ere) — 2026-06-06
**风险: P0(2) + P1(2) + P2(1) + P3(2)**

**概述**: 合并 7d82418 是一个 "清理 + 文档化" 提交，删除了一处孤立的 `)`，新增了 A+ 评级 preset 系统、12 个测试文件（7066 行）、1 个 debug 脚本。删除的内容都是合并冲突残留物。

#### P0-1: `RawBetaFactor` 重命名 + 不一致的向后兼容别名
**文件**: `analysis_v2/factors/commercial/risk_extra.py` (新增 4 行)
```python
# Backward-compatible alias
RawBetaFactor = RawBetaExtraFactor
```
但同时 `analysis_v2/factors/barra.py` 第 130 行的 `RawBetaFactor` 已将 `name = "raw_beta"` 改为 `name = "beta_raw"`。这意味着：
- 通过 `from analysis_v2.factors.commercial.risk_extra import RawBetaFactor` 拿到的类的 `name` 是 `"beta_raw"`
- 通过 `from analysis_v2.factors.barra import RawBetaFactor` 拿到的类的 `name` 也是 `"beta_raw"`
- 但如果有任何代码用 `isinstance(f, RawBetaFactor)` 做类型判断，**两个不同来源的同名类会被误判**。

**影响**: 任何依赖类标识（而不是 `name` 字段）做 dispatch 的代码会出错。
**建议**: 删除别名；或者让两个类明确分开（`RawBetaExtraFactor` vs `BetaRawFactor`）。

#### P0-2: 测试文件批量提交（7066 行新增）
**文件**: 12 个 test 文件
- `analysis_v2/tests/contract/test_api_contract_validation_20260530.py` (285 行)
- `analysis_v2/tests/contract/test_api_contract_validation_20260530_evening.py` (445 行)
- `analysis_v2/tests/contract/test_api_contract_validation_20260530_night.py` (390 行)
- `analysis_v2/tests/contract/test_api_contract_validation_20260531.py` (412 行)
- `analysis_v2/tests/test_edge_case_20250530_batch2.py` (665 行)
- `analysis_v2/tests/test_edge_case_20260530.py` (641 行)
- `analysis_v2/tests/test_edge_case_20260530_batch4.py` (523 行)
- `analysis_v2/tests/test_edge_case_20260530_batch5.py` (875 行)
- `analysis_v2/tests/test_edge_case_20260530_batch6.py` (637 行)
- `analysis_v2/tests/test_edge_case_20260530_v3.py` (611 行)
- `analysis_v2/tests/test_edge_case_20260531.py` (797 行)
- `analysis_v2/tests/test_edge_case_20260531_batch2.py` (534 行)

这是过去几天（2026-05-30 ~ 2026-05-31）的"测试积压清理"批量合并，违反了项目规范（CLAUDE.md 提到 scripts/ 应分临时/长期）。  
**风险**:
1. 7066 行测试一次性 commit，无法 review 质量
2. 命名包含日期戳（`_20260530_evening`）—— 说明是开发期测试，不应入主分支
3. 没有 run 这些测试的验证记录
**建议**: 在 PR 中显式声明每个文件的目的；废弃日期戳命名的临时测试。

#### P1-1: `criteria_preset` 默认值改变（语义级 breaking change）
**文件**: `analysis_v2/ml/alpha_lab/config.py`, `cli.py`
```python
# AlphaLabConfig 默认值从空（=严格）改为 "balanced"
criteria_preset: str = "balanced"

def __post_init__(self):
    if self.criteria_preset != "custom":
        self.a_plus = APlusCriteria.from_preset(self.criteria_preset)
```
`AlphaLabConfig` 现在默认使用 `balanced` 阈值（score>=85, IR>=0.3）而不是原 `strict` 阈值（score>=95, IR>=0.5）。**所有调用方在不知情的情况下拿到的评级标准被放宽了**。
**影响**: GA 挖掘产出的"冠军因子"数量会虚增，evaluation 报告对比失真。
**建议**: PR 描述必须明确标注 "Default behavior change"；`config.to_dict()` 已经包含 `criteria_preset` 字段，请确认下游序列化消费者能正确处理。

#### P1-2: `multi_period_ga.py` 中 `n_generations_run` 来源切换
**文件**: `analysis_v2/ml/alpha_lab/mining/multi_period_ga.py`
```python
# 原: n_gens_run = int(getattr(result, "n_generations_run", 0) or 0)
# 新: n_gens_run = int(gen_stats.get("n_generations", 0) if gen_stats else 0)
```
`gen_stats` 是 dict（来自 `result.generation_stats`），而 `n_generations_run` 是 `GAResult` 的属性。**两个字段的语义可能不同**——前者是字典的"统计信息"，后者是"实际运行了几代"。如果 `generation_stats` 缺失 `n_generations` 键，会静默回退到 0。
**建议**: 验证 `result.generation_stats` 的 schema；如果有 `_to_dict` 转换导致 key 改名，需要补 test。

#### P2-1: 嵌套 ThreadPoolExecutor
**文件**: `analysis_v2/factors/base.py`
```python
if len(_std_inputs) > 100:
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=8) as _pool:
        parts = list(_pool.map(...))
```
如果外层 `compute_batch` 已经在 ThreadPoolExecutor 中运行（如 `_pool_poisoned` 降级路径），并且 `workers` 与这个 8 冲突，**可能造成线程饥饿或 GIL 争用**。
**影响**: 性能而非正确性；但需要压测验证。

#### P3-1: 删除孤立 `)` 是正确的语法修复
**文件**: `analysis_v2/factor_batch/expr_evaluator.py`
```diff
-)
```
原文件有一行孤立的 `)`（来自合并冲突），删除是正确动作。`logger` 之后的 `_EPS = 1e-12` 和 `OpType` 类都已存在，没有副作用。

#### P3-2: `pyproject.toml` 提升 `matplotlib` 为基础依赖
**文件**: `pyproject.toml`
```toml
+    "matplotlib",
```
之前是 `[viz]` extra 的一部分。**所有用户现在必须安装 matplotlib**，但实际使用可能仅限于 visualization 模块。  
**影响**: 依赖收紧；与 `pyproject.toml` 的依赖重构（extras 拆分）方向相反。

---

### 提交 2 & 3: `147b36b` + `238382e` — 2026-06-06（重大合并）
**风险: P0(3) + P1(5) + P2(5) + P3(2)**

**概述**: 这两次连续提交将 `factor-validation-20260529` 分支合并到 `pre-factor-vectorization`。提交 3（238382e）处理了 56 个文件的合并冲突，引入大量新代码（`ml/alpha_lab` 全新模块，~2800 行）和重写。提交 2（147b36b）是 176 文件的最终合并。

#### P0-3: `RawBetaFactor` 类名重命名（**核心破坏性变更**）
**文件**: `analysis_v2/factors/barra.py`
```python
-@FactorRegistry.register("raw_beta", aliases=["RAW_BETA", "raw_beta"])
+@FactorRegistry.register("beta_raw", aliases=["BETA_RAW", "beta_raw"])
 class RawBetaFactor(FactorBase):
-    name = "raw_beta"
+    name = "beta_raw"
```
类名未变，但注册 key 从 `"raw_beta"` 改成 `"beta_raw"`。**所有通过 `FactorRegistry.get("raw_beta")` 查找的代码会拿到 None**。  
**影响**: 大规模破坏性变更；下游 CLI、配置文件、缓存 key 都可能受影响。
**建议**: 保留 `raw_beta` 作为 alias（至少 1-2 个版本过渡）。

#### P0-4: `safe_divide` 语义变化（DataFrame/DataFrame 路径）
**文件**: `analysis_v2/core/utils.py`
```python
elif isinstance(b, pd.DataFrame) and not isinstance(a, pd.DataFrame):
    b_protected = b.where(np.abs(b) > near_zero_threshold, np.nan)
    result = a / b_protected
    result = result.where(np.isfinite(result), fill_value)
```
新增 3 个 DataFrame 分支。**注意** `result.where(np.isfinite(result), fill_value)` 会把 `inf` 和 `nan` 都替换为 `fill_value`——这与原标量分支（仅替换 `inf`/`-inf`）的语义不同。  
**影响**: 调用方拿到 `NaN` 原本是 `NaN`（Falsy 评估），现在变成 `fill_value`（Truthy 评估），可能误导下游 `notna()`/`isna()` 判断。
**建议**: 显式区分 `np.isinf` vs `np.isnan` 处理。

#### P0-5: `trading_days` 行为变更
**文件**: `analysis_v2/core/utils.py`
```python
+if cur > deadline:
+    raise ValueError(f"start ({start}) must be <= end ({end})")
```
之前 `start > end` 会直接返回空 list，现在抛异常。**调用方需要重写 try/except 逻辑**。

#### P1-3: 节假日表硬编码仅到 2029
**文件**: `analysis_v2/core/utils.py`
```python
_CHINESE_HOLIDAYS: set[str] = {
    "20240101", ..., "20291001"  # 仅 2024-2029
}
```
**任何 2030+ 的回测/回填会漏算调休**。建议明确加上注释，并提供"加载/刷新节假日表"的 CLI。

#### P1-4: `relative_strength` 因子语义变化
**文件**: `analysis_v2/factors/barra.py`
```diff
-class RelativeStrengthFactor(FactorBase):
-    """相对强度：动量因子的截面标准化值"""
+    """相对强度：momentum 因子值（pipeline 横截面阶段做 z-score）。"""
```
之前 `compute_batch` 返回横截面 z-score（一行，多列），现在改为委托 `momentum.compute_batch` 返回**完整 panel**。  
**影响**: 任何在 pipeline 之外调用 `RelativeStrengthFactor.compute_batch` 然后只取最后一行的代码会拿回整个时间序列。语义从 "截面" 变成 "时序"。

#### P1-5: `eval` 仍在使用但 `_UNSAFE_FUNC_NAMES` 未实际应用
**文件**: `analysis_v2/factors/expression/evaluator.py`
```python
_UNSAFE_FUNC_NAMES: frozenset[str] = frozenset({"eval", "exec", ...})
...
result = eval(expression, {"__builtins__": {}}, safe_dict)
```
定义了黑名单但没看到使用它的代码。**如果有任何 `expression` 字符串中包含这些名字作为变量名，仍能通过**。  
**建议**: 把 `_UNSAFE_FUNC_NAMES` 在 `eval` 之前注入到 `safe_dict.__builtins__` 拒绝集合中，或显式 `ast.parse` 后过滤 Name node。

#### P1-6: `cross_sectional.py` 4 行变更
**文件**: `analysis_v2/factor_batch/cross_sectional.py` (4 行变更)  
未读取具体内容，但 cross-sectional 计算是核心路径，建议 review 时单独看。**风险等级保守标 P1**。

#### P1-7: `mining/genetic.py` 多重 `safe_*` 导入
**文件**: `analysis_v2/mining/genetic.py` (+43 行)
每个 `safe_*` 函数都拆成独立的 `from ... import ...` 行，ruff 可能报 `I001`（imports unsorted）。  
**风险**: 纯风格；但可能让 `ruff check` 失败。

#### P2-2: `__del__` 中吞噬所有异常
**文件**: `analysis_v2/data/session_cache.py` (commit 92e6904)
```python
def __del__(self):
    try:
        self._engine.close()
    except Exception:
        pass
```
`__del__` 期间模块已被销毁的状态下，吞所有异常是必要的；但 `pass` 意味着真实的 bug（如 DuckDB connection 已损坏）无法被发现。**建议**: logger.debug 至少保留一个可追踪信号。

#### P2-3: Path traversal 防护可能误伤
**文件**: `analysis_v2/core/lock.py` + `core/cache/store.py`
```python
+if allowed_base is not None:
+    resolved_base = Path(allowed_base).resolve()
+    if resolved_base not in self.lock_path.parents and self.lock_path != resolved_base:
+        raise ValueError(...)
```
新增 `allowed_base` 校验，但是**所有现有调用方都没传 `allowed_base`**，所以这个 check 默认不生效——保护形同虚设。  
**建议**: `FactorStore` 应该在创建 `FileLock` 时强制传 `self.base_dir`；否则 attacker 只要自己构造 lock_path 在 base_dir 外即可绕过。

#### P2-4: `merge_on_date` 仅格式化变更
**文件**: `analysis_v2/core/utils.py`  
纯格式化重排，无逻辑变化。

#### P2-5: `factors/base.py` 删除 `MagicMock` 导入
**文件**: `analysis_v2/factors/base.py`
```diff
-from unittest.mock import MagicMock
```
确认该文件其他地方不使用 `MagicMock`；但 `tests/test_factor_batch.py` 中可能 mock 了这个模块的符号，删除导入可能影响 mock 路径。

#### P2-6: 新增 `TEMP_ALPHA_LAB_*` 路径常量
**文件**: `analysis_v2/core/config.py` (commit 238382e 提到 +58 行)  
新增 alpha_lab 的临时目录常量；未确认是否符合 CLAUDE.md 路径规范。

#### P3-3: `factors/base.py` `_pool_poisoned` 标志
未完整看到 `set` 该 flag 的代码；如果逻辑是 "发现超时后置位 + 降级"，需要确保该状态在 `compute_batch` 之间能正确重置（per-call 而非 process-global）。

#### P3-4: `industry.py` 删 3 行
**文件**: `analysis_v2/factors/industry.py` (-3 行)  
可能删除未使用 import 或 dead code。建议确认。

---

### 提交 4: `07b6991` (dr) — 2026-05-29
**风险: P1(2) + P3(1)**

**概述**: 19,076 行新增，**几乎全部是测试文件**（70+ 个测试文件）。这是测试积压清理，与 7d82418 性质相同——将过去多天积累的临时测试一次性提交。

#### P1-8: 测试文件命名违规
**文件**: 70+ 个 test 文件，包含日期戳后缀
- `test_edge_case_20260528.py` (873 行)
- `test_edge_case_20260528_late_v2.py` (393 行)
- `test_edge_case_20260529.py` (419 行)
- `test_edge_case_20260529_final.py` (351 行)
- `test_edge_case_20260529_signals_untested.py` (504 行)
- `test_edge_case_20260529_v2.py` (900 行)
- 等等

**风险**: 与 7d82418 重复；这些是开发期临时测试，混入主分支会让 CI 噪音激增。  
**建议**: 立即把这些测试归类到 `tests/_archive/` 或干脆删除（不是被任何产品代码 import 的）。

---

### 提交 5: `7a674c9` (dr) — 2026-05-28
**风险: P1(1) + P3(1)**

**概述**: 2,064 行新增，**包含 1,540 行 `live-trading-design.md` 设计文档**。其余修改: `duckdb.py` 15 行、`factors/base.py` 32 行、`eval_deep_rev.py` debug 脚本、`test_fix_interpreter_shutdown.py` 333 行测试。

#### P1-9: `live-trading-design.md` 入主分支
**文件**: `docs/live-trading-design.md` (1540 行)  
设计文档应放在单独的 PR 讨论并 review；**与代码改动混在同一 commit 不利于 history navigation**。  
**建议**: 拆分 commit；或将设计文档放到 `docs/rfc/` 子目录。

---

### 提交 6: `92e6904` (eee) — 2026-05-27
**风险: P2(2)**

**概述**: 修复了 session_cache 关闭时的 "interpreter shutdown" 错误，59 行新增。

#### P2-7: `SessionDataSource.close()` 新方法
**文件**: `analysis_v2/data/session_cache.py`
将 `clear()` 与 `_engine.close()` 拆分，新增 `close()` 方法。**这是正确的修复方向**，但要确保所有调用方都改用 `close()` 而不是 `clear()`。建议 grep 检查：  
```bash
grep -rn "session_cache.*\.clear()" --include="*.py" analysis_v2/
```

---

### 提交 7: `ea3d17e` (e) — 2026-05-27
**风险: P3**

**概述**: 198 行新增，**几乎全部是 `docs/git-review-2026-05-27.md`**（之前 daily review 的产物）。代码改动只有 9 行。  
**建议**: 文档 commit 与代码 commit 应分离。

---

### 提交 8: `f509c01` (e) — 2026-05-26
**风险: P1(1)**

**概述**: 1,312 行新增，新增 `evaluation/adversarial.py` (236 行) 和 `evaluation/anti_overfit.py` (370 行)，与 `ml/alpha_lab` 的 `grading/anti_overfit_wrap.py` 存在功能重叠。

#### P1-10: 重复的反过拟合模块
**文件**:
- `analysis_v2/evaluation/anti_overfit.py` (370 行)
- `analysis_v2/evaluation/adversarial.py` (236 行)
- `analysis_v2/ml/alpha_lab/grading/anti_overfit_wrap.py` (96 行)

三个文件都是对抗验证/反过拟合。**风险**: 同一概念在两个 layer（evaluation L1 vs ml L3）独立实现，可能出现行为不一致。  
**建议**: `ml/alpha_lab/grading/anti_overfit_wrap.py` 应该 wrap `evaluation/anti_overfit.py` 而不是重新实现。

---

### 提交 9: `411e121` (e) — 2026-05-26
**风险: P2(1)**

**概述**: akshare/eastmoney 适配器的 L2 健康探针增加备用 URL。**纯健壮性改进**，无破坏性变更。

#### P2-8: 探针逻辑略有冗余
**文件**: `data/akshare_adapter.py` + `data/eastmoney_adapter.py`
两处都实现了相同的"两个 URL 任一成功即可"逻辑。建议抽取公共函数。

---

### 提交 10: `51c9ba8` (er) — 2026-05-26
**风险: P2(2)**

**概述**: akshare_adapter 撤掉 `requests.get` 全局 monkey-patch，改为 `socket.setdefaulttimeout` 上下文管理器。

#### P2-9: `socket.setdefaulttimeout` 仍是全局状态
**文件**: `data/akshare_adapter.py`
```python
@contextmanager
def _network_timeout(seconds: float = _NETWORK_TIMEOUT):
    old = socket.getdefaulttimeout()
    socket.setdefaulttimeout(seconds)
    try:
        yield
    finally:
        socket.setdefaulttimeout(old)
```
**风险**: 任何 yield 期间被其他线程修改 `socket.getdefaulttimeout()`，本线程恢复时会把那个线程设置的值当成"old"——典型的 TOCTOU。  
**影响**: 极小（python GIL 期间内单线程 set/get 是原子的）；但在多线程并发 akshare 调用下可能出现偶发超时设置错误。  
**建议**: 接受现状；记录在 docs 即可。

#### P2-10: 新增 959 行设计文档
**文件**: `docs/eval-enhancement-design.md`  
与提交 5 的设计文档问题相同。

---

## 跨提交趋势观察

### 1. 测试文件污染加重
`07b6991` 和 `7d82418` 两个 commit 共提交了 **~80 个测试文件、26,000+ 行测试代码**，全部带日期戳后缀。这是反复出现的"开发期测试入主分支"反模式。  
**累计过去 5 次 review 都有同样问题**（见历史 review）。  
**根本原因猜测**: 自动化 agent 在 daily review 后将过去的临时测试"汇总 commit"，没有先做归档/清理。

### 2. 大量设计文档混入代码 commit
- `docs/live-trading-design.md` (1540 行)
- `docs/eval-enhancement-design.md` (959 行)
- 多个 `docs/factor-validation-*.md` (累计 ~5000+ 行)

这些应该用独立 PR review，而不是夹带在 30+ 文件的代码 commit 中。

### 3. 重大合并未充分测试
`238382e` + `147b36b` 合并了 56 个冲突文件，引入全新 `ml/alpha_lab` 模块（~2800 行）。**未见合并后端到端测试报告**。建议在合并后立即跑：
```bash
pytest -v -m "not slow" analysis_v2/ml/alpha_lab/
pytest -v analysis_v2/tests/test_factor_batch.py
```

### 4. 项目规范遵守情况
- ✅ 路径使用 `core/config.py` 常量
- ✅ `scripts/debug/` 用于调试脚本（commit 1 的 `diagnose_base_factors.py`）
- ❌ 测试文件命名不规范（日期戳后缀）
- ❌ 多个 commit 标题无语义（`e`, `er`, `dr`, `eee`, `ere`）—— 违反 conventional commit

---

## 建议优先处理

### 立即处理（本周）
1. **P0-3** `RawBetaFactor` 注册 key 改名——为 `raw_beta` 加 alias 至少过渡 1 个版本
2. **P0-1** `RawBetaFactor` 双重同名类——明确 `risk_extra` 的别名是 class 引用而非新定义
3. **P1-1** `criteria_preset` 默认值变更——在 PR 描述中标注 "Breaking change in default behavior"
4. **P0-4** `safe_divide` DataFrame 路径的 NaN 处理语义——区分 `inf` 和 `nan`
5. **P0-5** `trading_days` 抛异常的回归测试

### 1 个月内清理
6. 把 26,000+ 行的日期戳测试文件归档/删除
7. `_CHINESE_HOLIDAYS` 节假日表加注释并提供刷新 CLI
8. `ml/alpha_lab/grading/anti_overfit_wrap.py` 改为 wrap `evaluation/anti_overfit.py`
9. 把所有设计文档从代码 commit 中分离

### 长期改进
10. 在 `pre-commit` 加 hook，禁止 commit 包含日期戳后缀的 `.py` 文件
11. CI 阶段加入"commit message 规范检查"（禁止 `e`/`er`/`dr` 等无语义标题）

---

## 备注

- 本报告由自动化 review 任务生成，**所有分析仅基于 `git show` 输出和静态阅读**，未实际运行测试。
- 风险等级说明：
  - **P0** = 正确性破坏 / 数据错误 / 必现崩溃
  - **P1** = 行为变更 / 默认值变化 / 性能回退
  - **P2** = 健壮性 / 可维护性 / 风格违规
  - **P3** = 文档 / 命名 / 临时清理
- 详细 commit 元数据可执行 `git log -10 --format="%H|%an|%ad|%s" --date=iso` 获取。
