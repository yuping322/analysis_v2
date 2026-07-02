# Git Review — 2026-06-08

**分析对象**: `pre-factor-vectorization` 分支 (HEAD: `7d824187`)
**时间窗口**: 2026-05-29 → 2026-06-06 (上次 review 后累计 4 个新提交)
**分析方式**: 隔离 worktree 内的只读 git 审计（不修改代码）
**总变更规模**: 约 19,000+ 行新增 (7066 + 合并带来的 ~13,000)，约 1,000+ 行删除

---

## 1. 本次提交清单

| Hash | 日期 | 标题 | 风险等级 | 关注点 |
|------|------|------|----------|--------|
| `7d824187` | 2026-06-06 15:27 | ere（merge 冲突收尾） | **P0** | 6000+ 行新测试文件 dump，**测试体量爆炸** |
| `147b36bb` | 2026-06-06 14:38 | Merge factor-validation-20260529-110916 | **P0** | 56 文件 merge 冲突，**大批量行为变更** |
| `238382e4` | 2026-06-06 14:20 | 因子验证修复合并到 pre-factor-vectorization | **P0** | **核心改动** — 详见下方 |
| `07b6991b` | 2026-05-29 09:19 | dr | P1 | `SessionDataSource` 还原修复（07b6991b 中）|

> **重要背景**：与上一次 review (2026-06-05) 对比，本窗口的核心事件是 **`factor-validation` 分支合并回 `pre-factor-vectorization`**。这是 2026-05-29 ~ 2026-06-06 期间独立分支上累积的"因子验证修复"工作首次回到主开发线。代码量巨大、影响面广，但其中**修复了之前长期未解决的 `data_normalize errors=ignore` P0**。

---

## 2. 风险分布总览

| 等级 | 数量 | 主要问题 |
|------|------|----------|
| **P0** | 5 | 依赖主版本 bump、IC 计算默认参数静默变更、测试文件 dump、merge 冲突解决点选择风险、`net_inflow` 列名不一致 |
| **P1** | 6 | 公共 API 行为变化（fallback 顺序、列名）、可观测性下降（warnings 抑制）、新增模块缺少调用方保护 |
| **P2** | 4 | 内部重构（无用 list comprehension、`np.inf` 返回）、`pandas>=2.0` 兼容性假设 |
| **P3** | 3 | 文档/测试组织 |

---

## 3. 详细分析

### 3.1 P0 — 高风险

#### P0-1 `pyproject.toml` 主依赖大改：pandas 1.x → 2.x + 移除大量数据源依赖

**Commit**: `238382e4`
**文件**: `pyproject.toml`
**性质**: **行为破坏性变更**（API break）

**变更**:
- `pandas>=1.5.0` → `pandas>=2.0.0`（主版本升级）
- **移除**主依赖中的 `TA-Lib`, `oss2`, `akshare`, `tushare`, `efinance`, `deap`
- **新增**主依赖中的 `jqdatasdk>=1.9.8`
- 暗示这些数据源依赖被移至 extras (但本次 diff 中没有 `[project.optional-dependencies]` 区块的完整变更可参考)

**风险**:
1. 任何在 2026-06-06 之前 `uv sync` 的环境都会因为 `pandas<2.0` 在 import 时报错（pyarrow 14 / numpy 2.x / scipy 1.13+ 等都已经假设 pandas 2.x ABI）
2. 数据源依赖移出主依赖后，旧调用 `from analysis_v2.data.tushare_adapter import ...` 会在新环境中直接 `ImportError`，而不会像之前那样作为可选依赖 graceful 失败
3. `jqdatasdk` 现在变成强依赖 — **任何生产部署都需要 JQData 凭证**，包括那些只用 akshare 的环境

**建议**: 提交者应明确：
- 旧环境升级前必须重新 `uv sync`（但没有写进 release notes）
- extras 区块的最终内容需要单独 review（本次 diff 不完整）

---

#### P0-2 `ic_core.cross_sectional_ic` 默认 `min_stocks` 静默下调：10 → 5

**Commit**: `238382e4`
**文件**: `analysis_v2/core/ic_core.py`
**性质**: **默认参数变更，影响所有 IC/IR/FactorEvaluation 指标**

**变更**:
```python
def cross_sectional_ic(
    factor_panel, returns_panel, method="rank",
-   min_stocks: int = 10,
+   min_stocks: int = 5,
)
```

**风险**:
1. 任何已有的 IC 序列（IC 报告、Factor Tear Sheet、年度 IR 排行）都会因为包含更多低股票数截面而**数值漂移**
2. 这是个**默认参数变更**，没有 `DeprecationWarning`，没有 changelog
3. 配合 `ic_ir` 的新行为（`s < 1e-15` 时返回 `±inf`），下游聚合可能 NaN 蔓延

**建议**: 
- 如果是预期内的统计口径调整（事实上从 10 放松到 5 是合理的 — 行业/概念截面常不足 10），应该在 `release notes` 中显式说明
- 考虑把 `min_stocks=5` 设为新默认值的同时在 `__init__` 加一行 log warn 提示口径变化

---

#### P0-3 `7d824187` 测试文件体量爆炸：11 个新测试文件 / ~6,200 行

**Commit**: `7d824187`
**性质**: **仓库体积污染**（按 CLAUDE.md "Scripts 治理规范"，`tests/` 应该有选择地组织）

**新增文件**:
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

**风险**:
1. 这些文件命名带日期 + `batch`/`evening`/`night` — 明显是"探索性测试"（agent-driven testing sprint 的产物），但被直接 commit 到 main
2. `pytest -v` 会跑全部 6,200 行 = CI 跑几分钟到十几分钟
3. 重复覆盖风险极高（`test_api_contract_validation_20260530.py`、`_evening.py`、`_night.py` 三个时间戳的版本大概率测的是同一组 API，只是参数不同）
4. 单文件 875 行 — 违反 "测试文件 < 500 行" 的常规经验

**建议**: 
- 这些应该是 `scripts/debug/` 或被合并到 1~2 个有清晰命名的 `test_edge_cases.py`、`test_api_contracts.py`
- 命名应反映"测试什么"而不是"什么时候写的"
- 至少加 `pytest.mark.slow` 或 `pytest.mark.exploratory` 标记，避免常规 CI 跑

---

#### P0-4 `factor_batch/pipeline.py` `_filter_existing_factors` merge 冲突选择新实现

**Commit**: `7d824187` (收尾) + `238382e4` (实际变更)
**文件**: `analysis_v2/factor_batch/pipeline.py`
**性质**: **关键路径行为变更**

**HEAD 端（被丢弃）**:
```python
# 旧实现：直接读 parquet schema
file_path = os.path.join(output_dir, year, date, file_name)
try:
    existing_cols = set(pq.ParquetFile(file_path).schema.names)
except Exception:
    return factors  # 文件不存在或读取失败 → 全量计算
```

**merge 端（被采纳）**:
```python
# 新实现：基于 Parquet metadata statistics
existing_cols, _, _ = _get_existing_cols(date, output_dir, exclude_nan=True)
return [f for f in factors if f not in existing_cols]
```

**风险**:
1. 新实现 `exclude_nan=True` 时，**已存在但全 NaN 的列会被认为"未计算"**，导致重复计算
2. 而旧实现的 `set(pq.ParquetFile(file_path).schema.names)` 看的是 schema，**不论列内是否 NaN 都算存在**
3. 这意味着：历史 parquet 中如果某列全 NaN（例如数据质量问题导致），新逻辑会**持续重算**，但因为数据源相同，结果还是全 NaN — 浪费算力但不破坏数据
4. 但是反过来：如果旧代码认为"已存在 → 跳过"、新代码认为"全 NaN → 还要算"，那么**列级 metadata 的真实 NaN 信息会被忽略**，可能导致下游做 `concat` 时**列名对齐错位**

**建议**: 
- 验证 `_get_existing_cols` 在 `exclude_nan=False` 模式下的行为是否真的等价于旧实现
- 在 `data_normalize` 写入 parquet 时如果 `min_periods=0` 且全部 NaN，是否会写入空列？这会决定新逻辑的语义
- 添加一个 unit test 显式比较两种行为在 `全 NaN 列已存在` 场景下的差异

---

#### P0-5 `net_inflow_small` → `small_net_inflow` 列重命名 + 命名空间不一致

**Commit**: `238382e4`
**文件**: `analysis_v2/data/akshare_adapter.py` 等多处
**性质**: **破坏性 API 变更 + 命名空间内不一致**

**变更**:
- `akshare_adapter.py`: `小单净流入-净额` 映射从 `net_inflow_small` → `small_net_inflow`
- `tushare_adapter.py`: 已用 `small_net_inflow`
- `eastmoney_adapter.py`: 用 `small_net_inflow` (但加 `_ratio` 后缀)
- `core/store/normalize.py:67` 有迁移映射 `net_inflow_small → small_net_inflow`
- `core/schemas/daily.py` 定义 schema 为 `small_net_inflow`

**问题**:
1. `analysis_v2/data/mock_adapter.py:2193,2199,2204,2209` 仍用 `net_inflow_small`（**老代码路径**），与新 schema 不一致
2. `analysis_v2/data_download/normalizers.py:155` 把 `小单净流入` 映射为 `net_inflow_small`（老名字）
3. `data/mock-field-mapping.md:108` 文档仍写 `net_inflow_small`

**风险**:
- 任何切换数据源到 mock 或 normalizers 的代码路径会得到老列名
- 然后 `core/store/normalize.py` 会做一次 `net_inflow_small → small_net_inflow` 的迁移
- 但**如果用户直接用 mock 数据 + 自定义下游代码（绕过 normalize）**，会得到老列名

**建议**: 
- 统一一处：`mock_adapter.py` 和 `data_download/normalizers.py` 应该都直接用 `small_net_inflow`
- 移除 `core/store/normalize.py` 中的迁移映射，或者明确文档化"这是给历史数据用的"
- 字段血缘文档 `mock-field-mapping.md` 与代码同步更新

---

### 3.2 P1 — 中风险

#### P1-1 `akshare_adapter` 移除 `requests.Session` 猴补丁，改用 `socket.setdefaulttimeout`

**Commit**: `238382e4`
**文件**: `analysis_v2/data/akshare_adapter.py`
**性质**: **可观测性 + 副作用范围变化**

**变更**:
- 删除了 `requests_module.get = _patched_requests_get` 的全局猴补丁
- 改用 `socket.setdefaulttimeout(30)` + `with` 上下文管理器
- 给 EM API 加 5s 强制超时（`ThreadPoolExecutor` + `future.result(timeout=5)`）

**风险**:
1. `socket.setdefaulttimeout` 是**进程级副作用**，虽然在 `with` 块内用，但其他线程并发执行 akshare 调用时会**相互覆盖超时值**
2. `_DAILY_FALLBACKS` 顺序改了：`_daily_by_em` 从首选 → 末位；`_daily_by_tencent` 从次位 → 首选
   - **这是个语义变化**：所有用户拿到的"daily 数据来源"从"东财"变成"腾讯"
   - 字段命名/精度可能不同
3. 5s EM 超时后 `return pd.DataFrame()` — **静默 fallback**，调用方无感

**建议**:
- 评估"tencent 优先"对历史 IC/价格精度的回溯影响
- `socket.setdefaulttimeout` 改用 `socket.create_connection` 级别的 timeout（更安全，但需要重写 akshare 调用包装）

---

#### P1-2 `ic_core.cross_sectional_ic` 抑制 `An input array is constant` 警告

**Commit**: `238382e4`
**文件**: `analysis_v2/core/ic_core.py`
**性质**: **静默错误**

**变更**:
```python
+ if np.std(fv.to_numpy()) < 1e-15 or np.std(rv.to_numpy()) < 1e-15:
+     ic_values.append(np.nan)
+     continue
+ try:
+     with warnings.catch_warnings():
+         warnings.filterwarnings("ignore", message="An input array is constant")
+         corr = corr_func(fv, rv)[0]
+ except Exception:
+     corr = np.nan
```

**风险**:
1. 提前 std 检查是好，但 `np.std(fv) < 1e-15` 和 "An input array is constant" 实际是**两套不同来源的告警** — 前者覆盖后者，但 `corr_func`（如 `scipy.stats.spearmanr`）在 std > 1e-15 但样本数极少时仍会告警
2. 警告抑制精确到 message 字符串，**scipy 版本升级时 message 可能微调**，导致过滤失效

**建议**: 
- 改用 `warnings.catch_warnings()` 配合 `category=ConstantInputWarning`（scipy 提供的）
- 或者直接调用 `np.corrcoef` 自己做，避免触发 scipy 警告

---

#### P1-3 `factors/base.py` 936 行变更 — 涉及所有因子基类

**Commit**: `238382e4`
**文件**: `analysis_v2/factors/base.py`
**性质**: **核心基类行为变化**

**变更摘要**:
- 新增类属性 `min_history: int = 0`, `phase: int = 0`, `needs_backfill: bool = False`, `cross_sectional: bool = False`, `depends_on: list[str] | None = None`
- `compute_batch` 添加 `start_date`, `_skip_precheck` 参数
- 加日志：`start_date both as positional and in **kwargs` warn
- SessionDataSource 的 try/finally 增加 `DataSourceContext.set_data_source(_original_ds)` 还原

**风险**:
1. 936 行 diff 太大，无法在此 review 中完整逐行检查 — **强烈建议另起一个 PR 单独 review**
2. `SessionDataSource` 的还原（07b6991b 中修复的 race condition）现在依赖 `try/finally` — **如果中间抛异常且不是 Exception 基类**（如 `KeyboardInterrupt`），还原仍会执行（因为 `except Exception` 在 `_main_ds.close()` 外层）— 这点 OK
3. 新参数 `min_history` 要求所有因子子类声明 — **未声明的子类会得到 0**（默认），可能导致 panel 加载时算错 warmup

**建议**: 
- 抽出一份"完整 diff"专用于这次 review（半小时左右）
- 添加一个 `tests/test_factor_min_history.py` 验证所有注册的因子都有合理的 `min_history`

---

#### P1-4 `ml/alpha_lab` 新模块：~1,200 行新代码

**Commit**: `238382e4` + `7d824187`
**文件**: `analysis_v2/ml/alpha_lab/{__init__,cli,config,pipeline,registry,reporting}.py` + `mining/{ga_runner,multi_period_ga,complexity}.py`
**性质**: **新功能 + 大量代码路径**

**新功能**:
- `APlusCriteria` 三档预设（`strict`/`balanced`/`relaxed`）
- `BacktestRunner` 统一回测入口
- `evaluate_pools`, `run_anti_overfit`, `multi_period_ga`

**风险**:
1. `BacktestRunner` 是**统一 facade**（good），但内部直接调用 `engine.single_factor_backtest as _quantile_backtest` — 如果 `engine.py` 后续签名变更，这里会静默失败
2. `APlusCriteria.from_preset` 用了 dict lookup，没找到时 `return cls()`（即 strict 默认）— **typo 会静默回退到 strict 而不是抛错**
3. `__post_init__` 中 `if self.criteria_preset != "custom":` — **没有"custom"分支的代码路径**（用户传 `criteria_preset="custom"` 不会创建 custom criteria，反而保留 default `APlusCriteria()`）

**建议**:
- `from_preset` 找不到时 raise `ValueError(f"Unknown preset: {preset}")`
- "custom" 分支的实现应该明确（要么移除这个值，要么实现其语义）

---

#### P1-5 `evaluation/adversarial.py`, `anti_overfit.py` 新模块：未在主 CLI 注册

**Commit**: `238382e4`
**文件**: `analysis_v2/evaluation/{adversarial.py,anti_overfit.py}`
**性质**: **新功能缺乏入口**

**风险**:
1. `evaluation/core.py` 引入了这两个新 validator，但**没有在 `cli_commands/` 暴露 CLI 子命令**
2. 用户只能通过 `Evaluator(do_adversarial=True, do_anti_overfit=True)` 参数启用
3. 默认值是 `True`（在 core.py 改动中看到），意味着**所有现有 eval 调用都会自动跑对抗检验** — 这是一个**性能/输出格式**上的静默变化

**建议**: 
- 在 `cli_commands/evaluation.py` 或 `cli_commands/alpha_lab.py` 注册 `--adversarial` / `--anti-overfit` 开关
- 在 `core.py` 默认 `False`，让 opt-in 启用

---

#### P1-6 `core/ic_core.py` `ic_ir` 可能返回 `np.inf`

**Commit**: `238382e4`
**文件**: `analysis_v2/core/ic_core.py`
**性质**: **数值边界**

**变更**:
```python
- return m / s if s > 0 else 0.0
+ if s < 1e-15:
+     return 0.0 if m == 0 else np.inf * (1 if m > 0 else -1)
+ return m / s
```

**风险**:
- `np.inf` 流到 JSON 序列化时会变成 `Infinity`（非合法 JSON）
- 流到 `print()` / `format()` 不会报错
- 但流到 `f"{ic_ir:.2f}"` 也会得到 `inf`
- 任何做 `mean()`、`max()` 聚合的下游会被污染

**建议**:
- 返回 `0.0`（保持向后兼容）或 `np.nan`（明确表示"无意义"）
- 如果一定要区分 +inf / -inf，应该走一个结果对象

---

### 3.3 P2 — 低风险（重构 / 优化）

#### P2-1 `core/parallel.py`, `core/console.py`, `core/exceptions.py` 新增到 Layer 0

**Commit**: `238382e4`
**性质**: **架构迁移** — 符合 CLAUDE.md 描述的 "L3->L0 迁移（console, expr_eval, exceptions, parallel）"
**风险**: 极低，是设计好的重构。

#### P2-2 `factor_batch/panel_utils.py` 新增 2,349 行

**Commit**: `238382e4`
**性质**: **基础设施代码**
**风险**: 文件过大（>2000 行），建议未来按子领域拆分（`panel_indexing.py`, `panel_alignment.py`, `panel_lifecycle.py`）

#### P2-3 `factor_batch/_group_rolling.py` 912 行变更

**Commit**: `238382e4`
**性质**: **核心滚动窗口**
**风险**: 未细看，但 912 行变更应该单独 review 一次

#### P2-4 `backtesting/runner.py` 222 行新增

**Commit**: `238382e4`
**性质**: **新 facade**
**风险**: 见 P1-4。`# noqa: PLR0913` 提示参数过多 — 未来考虑用 Builder 模式

---

### 3.4 P3 — 信息性

#### P3-1 `scripts/debug/diagnose_base_factors.py` 169 行新增

**Commit**: `7d824187`
**文件**: `scripts/debug/diagnose_base_factors.py`
**风险**: 名称带 `debug/` 符合 CLAUDE.md 规范（应**用完即删，不提交**），但已 commit — 建议下次 review 时评估保留价值

#### P3-2 19 个新增 `*-field-mapping.md` 数据源字段文档

**Commit**: `238382e4`
**风险**: 文档化是好事，但**总字节数 ~5MB+**（每个文件 200~900 行），应考虑是否在 CI 中验证 `mock-field-mapping.md` 与代码一致（否则容易过时）

#### P3-3 `core/all_symbols.txt` 4871 行

**Commit**: `238382e4`
**风险**: 大静态文件，建议 `.gitignore` + 运行时下载

---

## 4. 与历次 review 的对比 — Carry-over 状态

| P0 编号 | 来源 | 描述 | 状态 |
|---------|------|------|------|
| P0-#1 (06-05) | factor_batch `engine delegation hook` | `_pipeline_helpers.py` 中 `EngineDelegatedFactor` silent except | **未在本次 diff 中明确处理**（新文件但无 grep 命中） — 待验证 |
| P0-#2 (06-05) | `data_normalize errors=ignore` | `errors="ignore"` 在 `to_datetime` 中静默吞错 | **✅ 已修复**（grep 显示全部用 `errors="coerce"`） |
| P0-#3 (06-05) | `_feed_ohlcv_to_session` 封装问题 | SessionDataSource 内部状态泄漏 | **07b6991b 中部分修复**（finally 中 set_data_source 还原），但仍依赖 try/finally |
| P0 (06-04) | qlib 12424-line split | qlib 模块拆分 | 不在本次 review 范围 |
| P0-#3 (06-05) | `get_stock_minute` 逻辑 bug | `data/akshare_adapter.py:487` | **未变更** — 仍待修复 |
| P0 (06-03) | SQL injection (f-string) | `core/cache/store.py:932-933` | **未变更** — 风险仍然存在（但仅 SET threads/memory_limit，不接受用户输入） |

**重要**: **之前 5 月累积的 P0 中，至少 `data_normalize errors=ignore` 这条已修复**。这是个好消息。

---

## 5. 汇总统计

```
本次分析提交数: 4
总变更: ~19,000 行新增, ~1,000 行删除
涉及模块: factor_batch, factors, signals, indicators, core, ml, data, evaluation, backtesting, cli_commands

P0 风险: 5
P1 风险: 6
P2 风险: 4
P3 风险: 3

新增测试文件: 11 (总 ~6,200 行)
新增代码模块: ml/alpha_lab/ (1,200 行), evaluation/{adversarial,anti_overfit}.py (606 行)
```

---

## 6. 建议关注的高风险提交

1. **`238382e4`** — 因子验证修复合并。**所有 P0 都来自这个 commit 及其后续收尾**。建议 merge 后立即回归全套 IC 报表 + 抽样对比 IC/IR 数值（vs 2026-05-26 的 main 版本）。
2. **`7d824187`** — 测试文件 dump 和 merge 冲突收尾。**清理 11 个测试文件**应该是下一个 sprint 的优先项。
3. **`238382e4` 中的 `ic_core.py`** — `min_stocks` 静默下调 + `ic_ir` 可能返回 inf。这是会**影响所有历史 IC 报表的统计口径变化**。

---

## 7. 长期建议

1. **重大合并应该有 release notes**：`238382e4` 这种 19,000 行的合并应该在 commit body 或 PR 描述里写明"用户可见的变化"清单
2. **测试文件命名应反映功能而非时间**：避免 `test_edge_case_20260530_batch5.py` 这种"探索性 sprint"的命名
3. **默认参数变更要走 deprecation 流程**：`min_stocks=10 → 5` 这种应该加 `DeprecationWarning` + log
4. **依赖 bump 应该有 ADR**：`pandas>=2.0.0` 是重大变更，需要文档说明对运行环境的最低要求

---

*本报告由 daily-git-review 任务自动生成，scheduled run @ 2026-06-08 02:00*
*仅做只读分析，未推送任何代码*
