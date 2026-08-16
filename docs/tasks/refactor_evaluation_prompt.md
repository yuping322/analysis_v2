# evaluation 包分层重构任务提示词

> 用途：交给一个全新会话执行。假设执行者**没有**任何前置对话上下文，
> 所有必要事实都写在这里，但仍要求执行者自己去代码里核实，不要只信这份文档。
> 生成于 2026-08-16，基于 commit `cf2d6f6` 的仓库状态。
> 前置分析：`docs/design/evaluation_layering_design_20260807.md`（三层设计）、
> `docs/evaluation_module_review.md`（08-05 混乱度审计）、
> `docs/refactor_backlog_review_20260816.md`（R3）

---

## 0. 先做这件事：核实现状，并注意设计文档有一处已确认的错判

```bash
# 1. 包体量
find analysis_v2/evaluation -name "*.py" | wc -l
find analysis_v2/evaluation -name "*.py" | xargs cat | wc -l

# 2. 顶层散落的模块（本任务第 1 步要处理的）
ls analysis_v2/evaluation/*.py

# 3. SHIM 现状 —— 逐个数真实消费者，不要相信"零引用"的说法
for f in analysis_v2/evaluation/statistics/*.py; do
  b=$(basename $f .py)
  head -1 $f | grep -q "SHIM" || continue
  n=$(grep -rl "statistics\.$b\b\|statistics import $b\b" --include="*.py" \
        analysis_v2/ tests/ scripts/ 2>/dev/null | grep -v "statistics/$b.py" | wc -l)
  echo "$n consumers  $b"
done | sort -rn

# 4. robustness 双胞胎
ls analysis_v2/evaluation/robustness/ analysis_v2/evaluation/statistics/robustness/

# 5. 测试基线（跑得慢，约 8.5 分钟，先记下来）
uv run pytest tests/evaluation/ -q --no-cov -p no:randomly
```

### ⚠️ 设计文档 §6 的 P0 是错的，照做会打断生产代码

`evaluation_layering_design_20260807.md` §6 写：

> P0 | 删 13 个 statistics/ SHIM（grep 全仓无外部引用旧路径） | 风险：低

**2026-08-16 实测不成立**。23 个 SHIM 里 **21 个仍有真实消费者**，包括生产代码：

- `analysis_v2/evaluation/gates/dsr_gate.py:20` → `from ...statistics.dsr import compute_dsr`
- `analysis_v2/evaluation/gates/pbo_gate.py:13` → `from ...statistics.pbo import compute_pbo`
- `analysis_v2/evaluation/reporting/factor_report.py:32` → `from ...statistics.trace import ...`
- 另有 `scripts/data/run_satellites*.py` 等

消费者数量排名（实测）：`ledger` 10、`dimension_mapping` 9、`fdr` 7、
`trace`/`pit_audit`/`ic_stability`/`family_map`/`dsr` 各 5……

**真正零引用的只有 2 个**：`thresholds.py`、`decay_detection.py`。

所以正确做法是：**先批量改 import 点，再删 SHIM**。直接删是功能回退，不是重构。
开工第一件事就是把这个更正写回设计文档 §6。

**已知测试基线（2026-08-16 实测）**：`tests/evaluation/` → **22 failed / 907 passed
/ 25 skipped**（约 8 分 27 秒）。基线里的 22 个失败不要顺手修，但要知道它们是谁 ——
其中 `test_architecture_rules.py::test_no_new_root_modules` 跟本任务**直接相关**，见第 2 节第 1 步。

---

## 1. 当前状态

`analysis_v2/evaluation/` — 169 个 `.py` 文件，约 39,032 行，**全仓第二大包**
（仅次于 `factors/` 的 107,140 行）。

设计意图是清晰的五步单向管道：

```
statistics/ "量" → gates/ "判" → reporting/ "报" → pipeline/ "串"
```

对外只有两个入口：`FactorEval`（`statistics/facade.py`）和
`UnifiedEvaluator`（`reporting/unified.py`）。这个骨架**是成立的、被广泛复用的**，
本任务不推翻它。问题在于三层职责没有正交：

- `statistics/` 混了 L2 业务组件：`quality_gate.py`（632 行，带 config 的质量分析类）、
  `facade.py`（820 行）、`monitoring.py` / `registry.py` / `scoring/`
- `reporting/` 混了 L1 计算：`market_assessment/factor_loader.py`（1,849 行是数据加载）
- 顶层散落 14 个 `.py`，其中 4 个是 main 脚本
- `robustness/` 双胞胎：`evaluation/robustness/`（L1 纯函数）与
  `evaluation/statistics/robustness/`（L2 组件）同名不同层
- `reporting/unified.py`（813 行）一层兼两职：`evaluate()` 是 L2 证书生成，
  `evaluate_batch()` 是 L3 批量编排

---

## 2. 要做什么（按修正后的顺序，ROI 从高到低）

### 第 1 步 — 4 个 main 脚本迁出 `evaluation/` 顶层（风险零，顺带修一个红的测试）

要迁的 4 个（实测仍在顶层）：

```
analysis_v2/evaluation/consensus_revision_real_eval.py
analysis_v2/evaluation/etf_beta_real_eval.py
analysis_v2/evaluation/monitor_industry_reversal.py
analysis_v2/evaluation/monitor_prp_sign.py
```

目标位置 `scripts/`（按 CLAUDE.md 的 scripts 治理规范判断放 `scripts/` 还是
`scripts/data/`；长期脚本需要 docstring + 类型注解）。

**同步要改的**：`tests/evaluation/test_architecture_rules.py:55` 的
`ALLOWED_ROOT_MODULES` 白名单，把这 4 个名字删掉（注释已经写了"迁出一个删一行"）。

**顺带的收益**：`test_no_new_root_modules` 目前是**红的**，因为顶层的
`link_health.py` 和 `neutralization.py` 两个模块不在白名单里。你在这一步要么
把它们登记进白名单（附理由），要么按三层归位（`link_health` 是 L2、
`neutralization` 是 L2 壳 + 可下沉的 L1 计算）。**这是基线 22 个失败里
唯一一个本任务应该修的**。

### 第 2 步 — 删 2 个真正零引用的 SHIM（风险零）

`analysis_v2/evaluation/statistics/thresholds.py` 和 `decay_detection.py`。
删之前再 grep 一遍确认仍是 0 消费者（包括 `evaluation/__init__.py` 和
`_compat.py` 的转发表）。

### 第 3 步 — 其余 21 个 SHIM：改 import 点，再删（风险低，工作量真实）

每个 SHIM 都是 17 行左右的纯 re-export，内容形如：

```python
"""[SHIM] 已迁移至 analysis_v2.evaluation.statistics.significance.dsr — 计划下下个清理周期删除。"""
```

做法是逐个 SHIM：把消费者的 import 从旧路径改到真路径 → grep 确认 0 消费者 → 删 SHIM。
**建议按消费者数量从少到多做**（`pool_selection`/`pbo`/`overfitting`/`conditional_ic`/
`anti_overfit`/`adversarial`/`rolling_ic` 各 1 个消费者，从这些开始），
每 3~5 个 SHIM 一个 commit。

`evaluation/_compat.py` 里还有 80+ 个历史符号的转发（访问触发 DeprecationWarning），
它是另一层兼容面，**本步不动它**，避免一次性破坏太大。

### 第 4 步 — `robustness/` 双胞胎消歧（风险中）

两个同名包，且分属不同层：

| 包 | 内容 | 层 |
|---|---|---|
| `evaluation/robustness/`（6 文件） | bootstrap / stability / redundancy / walk_forward / metrics_daily / capacity | L1 纯函数 |
| `evaluation/statistics/robustness/`（6 文件） | overfitting / adversarial / anti_overfit / pbo / decay | L2 组件 |

设计文档建议把顶层的并入 L1（`compute/robustness/`）。
**关键约束**：`ml/` 有 12 处引用 `evaluation.robustness` 的 metrics。
迁移必须保留惰性转发 shim，不能硬切。

### 第 5 步 — 拆 `reporting/unified.py`（813 行）为 L2 + L3（风险中）

拆成 L2 `CertificateBuilder`（`evaluate()` 单因子证书生成）
+ L3 `UnifiedOrchestrator`（`evaluate_batch()` 批量编排 + Gate 串）。

**这一步必须顺带修掉 3 个已登记的 P0/P1 bug**（它们都在这个文件里，
拆的时候不修，拆完更难修）：

| 级别 | 问题 | 行号 |
|---|---|---|
| **P0** | `_load_close` 绕过 `FactorCache.load_market_panel` 手扫 stock_daily：不读 `adjust` 列、`s[~s.index.duplicated(keep="last")]` 去重、只读 `parquet_files[0]` → 2026-05-28~07-20 的三复权分区下会选中 hfq 变体（价格 ×1e4）污染全部评估结果 | `unified.py:484, 518, 538` |
| **P1** | 行业面板用单一快照 + dummy 日期：`drop_duplicates("symbol")` + `pd.Timestamp("2020-01-01")` → neutralized_ic 含未来信息（lookahead） | `unified.py:590, 596` |
| **P2** | ledger 写失败只 `logger.warning` 静默吞掉，`ledger_hash` 为 None 仍 exit 0 → DSR 的 N 被系统性低估 | `unified.py:316-333` |

P0 的正解是**改用 `FactorCache.load_market_panel`**（`core/factor_cache.py:634-646`
已经实现了 none>qfq>hfq 的正确优先级，2026-07-25 修的，`unified.py` 没同步）。
不要复刻一份第三份去重逻辑。

### 第 6 步 — `statistics/` 里的 L2 组件下放（风险中）

`quality_gate.py`（632 行）、`facade.py`（820 行）、`monitoring.py`、
`registry.py`、`scoring/` 迁到新的 L2 层（`components/` 或设计文档建议的
`model/`）。`statistics/` 只留纯计算，或直接改名为 `compute/`。

**约束**：外部 import 面约 **60+ 处**（`ml/` / `api/` / `backtesting/` /
`cli_commands/`），必须走 `_compat.py` 惰性转发过渡，不能一次性硬切。

### 顺带修：一个已断的 import 路径（10 分钟，随便哪个 PR 带上）

`analysis_v2/backtesting/strategy_compose.py:44` 写着
`from analysis_v2.evaluation.unified import FactorEval` —— 这个路径**不存在**
（`FactorEval` 实际在 `statistics/facade.py`，`reporting/unified.py` 里没有这个符号）。
已经有 3 个测试文件在注释里抱怨 "broken import in source code, can't modify"：
`tests/api/test_hybrid_framework.py:11`、`tests/monitor/test_industry_rotation_monitor.py:16`、
`tests/scripts/test_full_eval_v3_bugfix.py:82`。改对路径，并把那 3 处测试注释清理掉。

---

## 3. 这个项目踩过的坑

**① 静默返回空 / 静默降级是这个代码库最常见的失败模式。**
本任务的 P0（`_load_close` 选错复权变体）和 P2（ledger 静默失败）都是实例。
改完自检：有没有新引入"出错时返回空面板 / None / 继续往下算"。

**② 三复权数据是这个仓库反复出问题的地方。** `stock_daily` 写侧对每个
symbol/date 写 **3 行**（none/hfq/qfq，`data_download/config.py:18`），
靠读侧 `FactorCache` 去重兜底。任何绕过 `load_market_panel` 的裸
`pd.read_parquet` + `pivot` 都会中招。第 5 步的 P0 就是第二次踩这个坑
（第一次是 2026-07-25 的 `factor_cache.py`）。**不要写第三份去重逻辑。**

**③ 不要跑全量 `pytest`。** 沙箱里全量跑会稳定撞到 `py_mini_racer` +
akshare `demjson` 的线程竞争崩溃（SIGILL/SIGSEGV）。而且
`tests/evaluation/` 单独跑就要 8.5 分钟，安排好节奏。

**④ 仓库既有 lint convention 不要顺手"修"。** `TID252`（相对导入）900+ 处、
`PLC0415`（函数内 import）大量存在。判断标准是跟改动前基线逐文件对比不新增。

**⑤ 没有真实数据的情况下不要声称做了"数值正确性验证"。**
`data_cache/` 在这个环境里只有零星几张表有真实数据。能做的是路径一致性
验证（改前改后同一输入得同一输出），这跟数值正确性是两件事，不要混为一谈。

---

## 4. 验收要求

1. **失败数不倒退**：`tests/evaluation/` 基线 22 failed / 907 passed。
   第 1 步应该让它变成 **21 failed**（修好 `test_no_new_root_modules`）。
   其余 21 个不要顺手修。
2. **守护测试必须绿**：`tests/evaluation/test_protocol_is_wired.py`、
   `test_verdict_vocabulary.py`、`test_ledger_recording.py`、
   `test_ic_source_of_truth.py`、`test_architecture_rules.py`。
3. `tests/test_architecture.py` 保持 **27 passed / 0 failed**。
4. 跨包对拍：`tests/ml/` `tests/api/` `tests/backtesting/` 也要跟基线比
   （60+ 处外部 import 都在那边）。
5. `ruff check .` + `mypy analysis_v2/` 跟基线逐文件对比不新增错误。
6. **每一步单独提交**，第 3 步内部也要分批（每 3~5 个 SHIM 一个 commit）。
7. **如实记录**：把设计文档 §6 的 P0 错判更正写回
   `docs/design/evaluation_layering_design_20260807.md`，并在文末追加
   "实际执行记录"，写清每一步做到哪、哪些缩了范围。
   **不要把"没做"写成"已完成"。**

---

## 5. 明确不要做的事

1. **不要按设计文档 §6 的原始 P0 直接删 13 个 SHIM。** 见第 0 节，那是错的。
2. **不要动 `FactorEval` 和 `UnifiedEvaluator` 这两个对外入口的名字和签名。**
   它们是稳定 API，被 `api/` / `cli_commands/` / `ml/` 广泛引用。
   拆 `unified.py` 时 `UnifiedEvaluator` 这个名字必须还在原路径可导入。
3. **不要动 `_compat.py` 的 80+ 转发**（第 3 步只处理 `statistics/` 顶层的
   23 个 SHIM，两者是不同的兼容层）。清理 `_compat.py` 是下一个周期的事。
4. **不要一次做完 6 步。** 第 1~3 步（低风险）做完就是一个完整可交付的
   PR 序列，第 4~6 步（中风险）建议单独排期、单独评审。
5. **不要顺手修基线里另外 21 个失败**，尤其是
   `test_factor_loader_fixes.py` 的 12 个和 `test_market_assessment_*` 的 5 个 ——
   那些多半是缺本地数据导致的，跟分层重构无关。

---

## 6. 建议执行顺序

```
1. 核实现状（第 0 节 5 组命令）+ 更正设计文档 §6 的错判       [1 小时]
2. 第 1 步：4 个脚本迁 scripts/ + 白名单 + 修 no_new_root_modules [半天]
3. 顺带：修 strategy_compose.py:44 的断 import                  [10 分钟]
4. 第 2 步：删 thresholds.py + decay_detection.py 2 个 SHIM     [15 分钟]
5. 第 3 步：21 个 SHIM 改 import 再删，按消费者数从少到多       [2-3 天]
   ── 到这里是一个完整可交付的低风险 PR 序列，可以先停下评审 ──
6. 第 4 步：robustness 双胞胎消歧（注意 ml/ 12 处引用）         [1 天]
7. 第 5 步：拆 unified.py + 修 P0 三复权 + P1 lookahead         [2 天]
8. 第 6 步：statistics/ 的 L2 组件下放（60+ 处 import 面）      [3-5 天]
```

第 7 步是本任务里**唯一直接修数据正确性 bug** 的部分，价值最高；
第 8 步工作量最大、收益最偏"结构美观"，如果时间不够，砍它，不要砍第 7 步。
