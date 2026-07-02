# Git 提交评审 — 2026-06-17

**分析范围**: main 分支最近 10 个提交（2026-05-26 → 2026-06-08）
**总变更**: ~80,000 行新增 / ~7,000 行删除 / 涉及约 9 个核心模块
**评审方式**: 实际 diff 阅读（git show + 跨提交对比），非仅 commit message

---

## 概览

| 提交 | 日期 | 提交说明 | 涉及核心模块 | 风险等级 |
|------|------|---------|-------------|---------|
| `710d641` | 2026-06-08 | er | core/ic_core, data_download/fetcher, ml/alpha_lab/eval, ml/alpha_lab/grading, ml/alpha_lab/pipeline | **P0** |
| `c81202b` | 2026-06-08 | er | scripts/ 大量新增（一次性） | P3 |
| `7d82418` | 2026-06-06 | ere | ml/alpha_lab/config, ml/alpha_lab/pipeline, ml/alpha_lab/mining/multi_period_ga | **P0** |
| `147b36b` | 2026-06-06 | merge | signals/*, ml/v3, ml/v4, ml/shared | **P0** |
| `238382e` | 2026-06-06 | merge | signals/divergence, visualization, ml/v4, pyproject | P1 |
| `07b6991` | 2026-05-29 | dr | tests/* 新增多份契约/边界测试 | P3 |
| `7a674c9` | 2026-05-28 | dr | core/store/duckdb, factors/base, docs/live-trading-design | P1 |
| `92e6904` | 2026-05-27 | eee | core/store/duckdb, data/session_cache, factor_batch/pipeline, factors/base | P1 |
| `ea3d17e` | 2026-05-27 | e | factor_batch/_data_loaders, factors/base | P2 |
| `f509c01` | 2026-05-26 | e | evaluation/* (新增 adversarial + anti_overfit 模块) | P1 |

**风险分布**: 3×P0, 4×P1, 1×P2, 2×P3

---

## P0 — 需立即关注

### P0-1: `ic_half_life` 行为语义变更 (`710d641`)

**文件**: `analysis_v2/core/ic_core.py`
**问题**: `ic_half_life()` 在两种边界场景下返回值发生静默变化：

- 当 `lag=1` 处 ACF ≤ 0.5（旧返回 `acf[0][0]` ≈ 1.0，**新** 返回 0.0）
- 当所有 lag（1–20）ACF 都 > 0.5（旧返回 `acf[-1][0]`，**新** 返回 0.0）
- 文档说的"clamp 上限"从 60 天降为 20 天（注释更新，但函数内没有显式 clamp）

**影响**: 任何下游判断"半衰期 < 1 天"或"半衰期 > 60 天"的代码将不再命中分支。例如 A+ 评估 `min_ic_half_life` 阈值筛选，过去能拿到近似值的因子现在会直接判 0 → 失败。
**建议**: 调用方需明确：旧返回的"亚天半衰期"= 1.0 表示弱信号，新返回 0.0 是"无法估计"。建议加 `CHANGELOG.md` 条目并搜全仓调用方确认阈值含义。

### P0-2: `FactorEvalResult.to_dict()` 删除字段别名 (`710d641`)

**文件**: `analysis_v2/ml/alpha_lab/evaluation/full_evaluator.py`
**问题**: `to_dict()` 移除了 `spread_top_bottom = regime_spread` 的重命名逻辑（行 56-57）。下游若用 `d["spread_top_bottom"]` 取值会 `KeyError`。
**影响**: 任何序列化到 Parquet/JSON/ML 训练数据的地方，key 名变化会导致 schema 不一致。
**建议**: 二选一 — 保留别名（向后兼容）或在 `__init__` 顶部注释醒目标注 v2 schema break。

### P0-3: A+ 阈值静默下调 + 双重覆盖 (`7d82418`)

**文件**: `analysis_v2/ml/alpha_lab/config.py`
**问题**:

1. `AlphaLabConfig.criteria_preset: str = "balanced"` 成为新默认值 — 此前默认是 strict（A+ 极难），现在默认是 balanced（A- 可达）。这是**功能语义变更**，但没发版本号。
2. `__post_init__()` 写：`if self.criteria_preset != "custom": self.a_plus = APlusCriteria.from_preset(...)` — 这会**丢弃用户传入的 a_plus 参数**。例如：

```python
cfg = AlphaLabConfig(criteria_preset="strict", a_plus=APlusCriteria(min_total_score=70))
# 用户期望 70 阈值,实际 __post_init__ 覆盖回 preset 的 95
```

**影响**: 冠军因子筛选标准在不知不觉中变松 → 可能有伪 A+ 因子入库；用户自定义阈值被静默吃掉。
**建议**:
- 修 `__post_init__`：当 `criteria_preset="custom"` 时才用 `a_plus`，或新增 `a_plus_override` 字段
- 默认值回到 `"strict"` 并加迁移说明
- 写日志警告覆盖

### P0-4: signals metadata 字段静默重命名 (`147b36b`)

**文件**: `analysis_v2/signals/candlestick.py`, `events.py`, `intraday_signals.py`
**问题**: 5+ 处把 metadata 字典 key 从 `"prev_close"` 改为 `"pre_close"`（EngulfingSignal, HaramiSignal, DividendExDateSignal 等）。文档字段名也跟着改。
**影响**: 任何消费 `signal.metadata["prev_close"]` 的下游（信号后处理、回测 attribution、可视化）会拿到 `KeyError`。
**建议**: 二选一：
- 保留 key 名为 `prev_close`（旧）
- 保留双 key（兼容）：`metadata = {"prev_close": ..., "pre_close": ...}`

注意：与 `data_download/fetcher.py` 的 `pre_close` 命名空间统一其实是好事（`stock_daily` 表的列就叫 `pre_close`），所以正确做法是保留双 key 而不是回滚。

---

## P1 — 应当关注

### P1-1: ST 涨跌停集合懒加载容错过宽 (`710d641`)

**文件**: `analysis_v2/data_download/fetcher.py`
**问题**: `_get_st_set()` 双重降级（adapter → st_history 表 → 空集）。任何一端失败只 `logger.debug`，**空集等同于"无 ST 股"**，所有 ST/*ST 都会按 10%/20% 计算涨跌停，5% 限制失效。
**影响**: 在没有 Lixinger 数据源、又恰好没维护 `st_history` 表的环境下（用户常见情况），涨跌停识别会错。
**建议**: 至少一次失败时记 `logger.warning`；空集时 `logger.warning("ST set empty, falling back to 10%")`。

### P1-2: `SignalAccumulator.size` 语义变更 (`238382e`)

**文件**: `analysis_v2/timing_engine/signal_accumulator.py`
**问题**: `size` 属性从 `len(self._signals)`（symbol 数）改为 `sum(len(v) for v in self._signals.values())`（信号条目数）。**两个数字差几个数量级**。
**影响**: 监控/健康检查/单元测试若用 `acc.size == 0` 判空，依旧能正确判。但 `acc.size > 100` 这种阈值会全部误报或漏报。
**建议**: 文档明确 + 旧 API 改名 `n_signals`/`symbol_count`。

### P1-3: `MACDDivergenceSignal` 缩进混乱 (`238382e`)

**文件**: `analysis_v2/signals/divergence.py`
**问题**: 285-292 行 metadata 字典的缩进从 12 空格跳到 4 空格再跳到 0 空格 — 是 merge 冲突残留，代码能跑但 ruff 会爆 `E111`/`E117`。
**影响**: lint 红灯、可读性差、后续维护易出错。
**建议**: `ruff format analysis_v2/signals/divergence.py` 一键修复。

### P1-4: `_pool_poisoned` 仅捕获 RuntimeError ("interpreter shutdown") (`7a674c9`)

**文件**: `analysis_v2/factors/base.py`
**问题**: ThreadPool 串行回退只匹配精确字符串 `"interpreter shutdown"`。其他可能的并发错误（`BrokenThreadPool`、`_AtExit` 异常）不会触发回退。
**影响**: 边界场景下线程池挂掉后仍走并发路径，可能 OOM 或拖慢。
**建议**: 把判定换成 `isinstance(e, RuntimeError) and "shutdown" in str(e).lower()`，并加单元测试覆盖。

### P1-5: 共享 `_QUERY_EXECUTOR` 生命周期 (`92e6904`)

**文件**: `analysis_v2/core/store/duckdb.py`
**问题**: 模块级 `ThreadPoolExecutor` + `atexit.register`。`atexit` 在解释器关闭时调用，但如果 pytest 中模块被 reload，executor 会成为孤儿（已 shutdown 但引用还在）。
**影响**: 极少数情况下，关闭的 executor 被再次 submit 抛 `RuntimeError: cannot schedule new futures after shutdown`。
**建议**: 把 executor 挂到 `DuckDBEngine` 单例上，或用 lazy init + 引用计数。

### P1-6: `_symbol_to_instrument` 静默 .upper() (`147b36b`)

**文件**: `analysis_v2/ml/v4/factor_engineering.py`
**问题**: `code = code.upper()` 是新加的。这会让 `000001.sh` 之类的输入被改写为 `000001.SH`。如果上层有缓存（按原大小写 key），会出现 cache miss。
**影响**: 小 — 但 silent normalization 是 anti-pattern，建议显式规范化在调用方。
**建议**: 写一行 docstring 说明 case-insensitive。

### P1-7: 新增 evaluation 子模块（adversarial, anti_overfit）(`f509c01`)

**文件**: `analysis_v2/evaluation/{adversarial.py, anti_overfit.py}` (全新)
**问题**: 236 + 370 行新代码，已默认在 `Evaluator.evaluate()` 中执行（`do_adversarial=True, do_anti_overfit=True`）。每次评估都跑 4 套对抗检验 + 多套稳健性测试，**可能拖慢评估 5-10 倍**。
**影响**: 因子批量评估 pipeline 总时长可能从 30 分钟变 2 小时。
**建议**: 至少默认 `do_adversarial=False, do_anti_overfit=False`，让用户主动开启。

---

## P2 — 后续可优化

- `ea3d17e`：`pd.to_datetime(..., format="mixed")` 在多份 `_data_loaders.py` 加入。pandas < 2.0 不支持，但 pyproject 已 require `pandas>=2.0.0`，合规。但 `format="mixed"` 比默认更慢 2-3x，可以只在 date 列混乱时使用。
- `147b36b`：pyproject 改了一坨依赖（`pandas>=2.0.0`、新增 `duckdb`、`jqdatasdk`）。`jqdatasdk` 是商业服务，建议在 extras 里标 `optional = true`。

## P3 — 噪音/一次性

- `c81202b`：16 个一次性脚本 + 1 份大测试（`test_self_compute.py` 697 行），违反"用完即删"规范。
- `07b6991`：20+ 份 `test_*.py` 边角测试，文件名带日期 + 编号（`test_edge_case_20260529_v2.py`），违反"长期测试不带时间戳"原则。

---

## 按模块汇总

| 模块 | 改动提交数 | 关注点 |
|------|----------|--------|
| `ml/alpha_lab/` | 4 | P0 ×2（阈值覆盖、字段重命名）、P1 ×1（新评估模块） |
| `core/ic_core.py` | 1 | P0 ×1（半衰期语义） |
| `data_download/fetcher.py` | 1 | P1 ×1（ST 集合降级过宽） |
| `signals/` | 2 | P0 ×1（metadata 字段重命名）、P1 ×1（缩进） |
| `timing_engine/` | 1 | P1 ×1（size 语义） |
| `evaluation/` | 1 | P1 ×1（新模块默认开启） |
| `core/store/duckdb.py` | 2 | P1 ×1（共享 executor） |
| `factors/base.py` | 3 | P1 ×1（pool poisoned 判定窄） |
| `factor_batch/` | 2 | P2 ×1（format="mixed"） |

---

## 优先行动清单

| 优先级 | 行动 | 涉及文件 | 估计工作量 |
|--------|------|---------|----------|
| **P0** | 在 `FactorEvalResult.to_dict()` 恢复 `spread_top_bottom` 别名 | `ml/alpha_lab/evaluation/full_evaluator.py` | 5 分钟 |
| **P0** | 修 `AlphaLabConfig.__post_init__`，避免静默覆盖 | `ml/alpha_lab/config.py` | 30 分钟 + 测试 |
| **P0** | `ic_half_life` 加 CHANGELOG 条目并 grep 调用方 | `core/ic_core.py` | 20 分钟 |
| **P0** | signals metadata 保留双 key（prev_close + pre_close） | `signals/{candlestick,events,intraday_signals}.py` | 30 分钟 |
| **P1** | 把 adversarial/anti_overfit 默认改为 False | `evaluation/core.py` | 10 分钟 |
| **P1** | 跑 `ruff format` 修 divergence.py 缩进 | `signals/divergence.py` | 1 分钟 |
| **P1** | ST 集合 fallback 加 warning log | `data_download/fetcher.py` | 5 分钟 |

---

## 元信息

- **评审人**: scheduled-task `daily-git-commit-review`
- **执行时间**: 2026-06-17 01:15 UTC+8
- **worktree**: `/tmp/wt-git-review-20260617-0115` (基于 origin/main `710d641`)
- **未提交任何代码**，仅生成报告
- **下一次评审**: 2026-06-18 02:00 (scheduled)
