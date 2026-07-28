# 代码 / 配置 / 文档 三层职责边界

> **状态**: Proposed（待拍板） | **类别**: 调研档 | **日期**: 2026-07-28
>
> 起因：`docs/plans/data_factor_lifecycle_plan_20260728.md` 的 P1/P2 没讲清楚
> 「哪些进代码、哪些进 docs/tasks」。本文补上这条边界，并回头审计 P0 放错的部分。
>
> 约束（用户提出）：**代码写好就不该再动**；不要把临时性的东西塞进代码。

---

## 0. 一句话判据

> 要改这个东西的时候，改的是**世界的规律**、**我们的做法**、还是**当下的判断**？

| 改的是 | 归属 | 特征 |
|---|---|---|
| 规律 | **代码** | 只有对/错，没有"调一调"的余地。改它 = 修 bug |
| 做法 | **配置** | 随数据源/市场/经验变。改它不该动代码，也不该跑测试逻辑 |
| 判断 | **docs/tasks** | 给 agent 读的，不可执行。随任务与系统能力演进变化 |

### 三个可操作的追问

写一样东西之前问：

1. **它错了，是"代码有 bug"还是"参数不合适"？**
   bug → 代码；参数 → 配置。
2. **改它需不需要重新跑测试？**
   需要 → 代码；不需要 → 配置。
3. **它是给机器执行的，还是给 agent 判断的？**
   机器 → 代码/配置；判断 → docs/tasks。

---

## 1. 现状：仓库没有配置层，所以一切都挤进了代码

这是问题的根因，先摆事实。

`config/` 目录下**只有一个** `strategies/industry_rotation_v1.yaml`，而且
grep 全库，**没有任何加载器在读它**——只有 `backtesting/risk_drawdown.py:259`
的 docstring 提到它。等于配置层不存在。

于是所有"做法"层的东西全变成了 Python 常量，散落在各模块：

| 常量 | 位置 | 性质 |
|---|---|---|
| `_NULL_RATIO_THRESHOLD = 0.8` | `core/store/quality_gate.py:58` | 策略 |
| `_ROW_COUNT_DROP_RATIO = 0.5` | `core/store/quality_gate.py` | 策略（**本次 P0 新增**） |
| `_ROW_COUNT_MIN_SAMPLES = 5` | `core/store/quality_gate.py` | 策略（**本次 P0 新增**） |
| `_ROW_COUNT_MAX_SAMPLES = 30` | `core/store/quality_gate.py` | 策略（**本次 P0 新增**） |
| `_THIN_OVERWRITE_RATIO = 0.5` | `factor_batch/_phase_write.py:46` | 策略 |
| `min_new_file_rows = 1000` | `factor_batch/_phase_write.py`（函数内字面量） | 策略 |
| `_DATE_VALID_RATIO = 0.3` | `core/store/normalize.py:361` | 策略 |
| `_NUMERIC_COERCE_RATIO = 0.8` | `core/store/normalize.py:362` | 策略 |
| `min_ratio_warn = 0.5` | `core/store/normalize.py:760`（函数内字面量） | 策略 |
| `min_expected = int(expected_count * 0.7)` | `data_download/fetcher.py:752,792` | 策略 + **单表特判** |
| `ic_threshold: 0.05` / `spread_threshold: 0.02` 等 12 项 | `core/eval_config.py::to_quality_gate_dict()` 内联 | 策略 |

最后一行尤其说明问题：`QualityGateConfig` 自称"评估参数的单一真相源"，
但它的 `to_quality_gate_dict()` 里直接内联了一堆字面量阈值——真相源本身
还是硬编码。

`fetcher.py` 那两处 `0.7` 更是反面教材：它是 07-25 事故之后**反应式**加进
某个具体函数（`_fetch_stock_valuation`）里的，既是策略又是单表特判，
结果全库其余 58 个写入点完全没被保护——这正是本次 P0-6 要把护栏下沉的原因。

### 1.1 P0 自查：我自己放错了什么

诚实归位（对照 §0 判据）：

| P0 项 | 内容 | 归属判定 |
|---|---|---|
| P0-1 | tmp 文件名加 pid+uuid | ✅ **代码**。POSIX 物理，无参数可调 |
| P0-2 | `column_coalesce` 合并语义 | ✅ **代码**。"新值非空才覆盖"是不变量，无中间态 |
| P0-3 | merge 失败重定向隔离 | ✅ **代码**。故障处置结构，不变量 |
| P0-4 | 跨进程 FileLock / pid 命名 | ✅ **代码**。物理 |
| P0-5 | release 不 unlink | ✅ **代码**。物理 |
| P0-6 | 行数护栏**机制**（滚动基线 + 结构化 issue + strict 拦截） | ✅ **代码** |
| P0-6 | 行数护栏的**三个阈值** | ❌ **应进配置**，我放进了代码 |
| P0-6 | 命中即 `severity = CRITICAL` 硬编码 | ⚠️ 半错。严重级别是策略，应可配 |
| P0-7 | `write_cache=False` + 原子写 | ✅ **代码**。写者收敛是结构决策，不变量 |

**结论：P0 的 7 条机制全部归位正确，但引入了 3 个新的策略常量到代码里。**
这些应该随 §3 的配置层一起迁走。在配置层落地前它们是可接受的临时状态
（有默认值总比没护栏强），但不该被当成终态。

---

## 2. 三层各放什么

### L1 代码 —— 不变量（写好不动）

判据：**没有"调"的余地，只有"对/错"。**

| 类别 | 具体内容 |
|---|---|
| 物理 / 系统语义 | 原子写（唯一 tmp 名 + `os.replace`）；`flock` 跨进程锁与 stale 回收；锁文件不 unlink |
| 数据语义 | `column_coalesce` 逐列合并；PK 去重规则；schema 对齐与类型强转 |
| 事务结构 | `open_run → gate → promote / quarantine` 四个动词；promote 的幂等与断点续传；ledger 的追加/读取 |
| 框架骨架 | gate 框架（跑检查 → 收集结构化 issue → 判定 → strict 拦截）；每个 check **函数本身**（怎么算中位数、怎么算空值率）；重试引擎的**执行机**（读策略表 → 退避 → 计数 → 终止） |
| 故障处置结构 | 失败即隔离、真实文件不被触碰、失败必须留痕（warnings / ledger） |

关键：**check 函数是代码，check 的阈值是配置**；**重试引擎是代码，重试次数是配置**。
把这两者切开，代码就真的不用再动了。

### L2 配置 —— 策略（随经验调，不动代码）

判据：**会随数据源、市场、经验变化；改它不需要理解代码。**

| 类别 | 具体内容 |
|---|---|
| 护栏阈值 | 行数骤降比例、最小/最大样本数、空值率上限、瘦身覆盖比例、小宇宙最小行数、日期有效率、数值强转率 |
| 严重级别映射 | 哪个 check 算 CRITICAL / WARNING / INFO（决定是否拦截写入） |
| 表级例外 | 哪些表用 `row_replace` 而非 `column_coalesce`；哪些表跳过行数护栏（低频/事件表） |
| 重试策略 | 各错误类型的重试次数与退避序列；`needs_human` 的终止条件（连续 N 次） |
| gate 启用集 | 每个域默认启用哪些 gate |
| 编排 | `daily` 各 stage 顺序、哪一步是闸门、失败是否中断 |
| 生命周期 | quarantine 保留天数、staging 清理策略、ledger 滚动窗口 |
| 并发 | 全局并发进程上限、每进程 worker 上限、锁超时 |

**存放形式（需拍板，见 §3）。**

### L3 docs/tasks —— 判断（agent 读，随能力演进）

判据：**不可执行，需要人/agent 做选择。**

| 类别 | 具体内容 |
|---|---|
| 分诊 | 用户说 X → 读哪本手册、跑哪条命令 |
| 归因解释 | `DATA_GAP` / `COMPUTE_BAD` / `FACTOR_WEAK` 各意味着什么、**该不该重跑** |
| 红线 | 不改 `.env`、不删 `market_data/`、配额耗尽停手、危险 git 操作 |
| 结果解读 | IC 不显著不是故障；`ic_ir` 口径坑；rank 变换单调性 |
| **临时纪律** | 机制未落地时的人工替代（**必须标注失效条件**，见 §4） |

**绝不进 docs/tasks 的**：可以被代码强制执行的东西。手册写"请不要同时跑两个
factor compute"是无奈之举；锁能拒绝它的时候，手册就该删掉这条。

### 反面清单：绝不进代码

- 具体表名 / 因子名 / 日期的特判（`fetcher.py` 的 `stock_valuation` 专属 0.7 就是反例）
- 事故驱动的一次性补丁（"07-25 之后在这个函数里加个阈值"）
- "先这样试试"的实验参数
- 任何需要写注释解释"这个数是怎么来的"的数字 —— 需要解释来源的就是策略

---

## 3. 配置层怎么落（需拍板）

现状是零配置层，必须先建一个，否则 L2 无处可去。两个选项：

### 方案 A：`core/policy.py` 纯常量模块（最小改动）

```python
# core/policy.py —— 只有数值声明，零逻辑，零 import 业务模块
ROW_COUNT_DROP_RATIO = 0.5
ROW_COUNT_MIN_SAMPLES = 5
THIN_OVERWRITE_RATIO = 0.5
...
```

- 优点：零新依赖、零加载器、改一个数就一行 diff
- 缺点：**改它严格说仍是"改代码"**，不满足"代码一辈子不动"

### 方案 B：`config/policy.yaml` + pydantic 加载器（推荐）

```yaml
# config/policy.yaml
write_guard:
  row_count_drop_ratio: 0.5
  row_count_min_samples: 5
  thin_overwrite_ratio: 0.5
  table_overrides:
    convert_bond_daily: {skip_row_count_guard: true}
recovery:
  network_timeout: {max_retry: 3, backoff: [5, 15, 45]}
  quota_exhausted: {max_retry: 0, action: stop_and_report}
```

- 优点：真正做到"改策略不动代码"；**agent 改 YAML 比改 `.py` 安全得多**
  （这点对本仓库尤其重要——docs/tasks 可以直接指导 agent 调阈值）；
  可按环境覆盖（生产 / 回测 / 测试用不同阈值）
- 缺点：多约 50 行加载器 + 校验；多一个"配置文件找不到"的失败模式
- 先例：`core/eval_config.py` 已在用 pydantic；`core/config.py` 已有
  `get_env()` + `ANALYSIS_` 前缀可做环境覆盖

**推荐 B**，理由是用户的核心诉求就是"代码不动"，而 A 不满足这条。
落地时 `core/config.py` 的路径常量保持不动（那是布局不是策略）。

### 迁移顺序（不要一次全搬）

1. 先建 `config/policy.yaml` + 加载器，**只搬本次 P0 新增的 3 个常量**（验证机制）
2. 再搬 `quality_gate` / `_phase_write` / `normalize` 的既有阈值
3. 最后处理 `fetcher.py` 的单表特判——它应该被 §2 的 `table_overrides` 取代，
   而不是原地搬走
4. `eval_config.py::to_quality_gate_dict()` 的内联字面量单独一批（影响面在评估侧）

每批独立可交付，每批跑一次回归。

---

## 4. docs/tasks 的收缩清单

**核心认识：docs/tasks 应该随代码增长而缩小。**

手册里凡是"机制没做好，先靠人守纪律"的条目，都是**临时**的。这类条目必须
显式标注失效条件，否则永远没人敢删。

建议统一标记格式：

```markdown
> ⏳ **临时纪律** — 失效条件：L3 范围锁落地后删除本节（见 plan §3.9）
```

### 当前的临时条目盘点

| 位置 | 内容 | 失效条件 | 届时动作 |
|---|---|---|---|
| `_common.md §一` | 并发红线（别同时跑两个 factor compute / 别与 sync 并行） | L3 范围锁 + L1 资源锁落地 | **整节删除**——锁会自己拒绝 |
| `_common.md §一` | `ps aux \| grep` 并发自查 | 同上 | 删除 |
| `_common.md §三` | 后台任务无查询入口，只能看日志 | `pipeline_cli` 注册进 `_DOMAIN_SPECS` | 改为正常的 `run status` 说明 |
| `error_recovery.md §八` | 重试规则表（次数 / 退避） | recovery 引擎落地 | 表**移入配置**；docs 只留"什么时候停手问人" |
| `error_recovery.md §四` | 三段分流的人工判定步骤 | `factor triage` 落地 | 改为"跑 `factor triage`，按 verdict 处理" |
| `data_sync.md §同步后校验` | 手工看 `data qa inventory` 查行数异常 | 行数护栏全覆盖 + ledger | 改为"看 `run ls --status quarantined`" |
| `factor_eval.md 场景 F` | 手工提醒"跑前确认没有别的在跑" | 同并发红线 | 删除 |

### 反过来：永远留在 docs/tasks 的

- 分诊表（这是 agent 的入口，代码替代不了）
- 归因**解释**（`FACTOR_WEAK` 意味着什么、为什么不该重跑）——
  即使 `triage` 落地输出 `retry_recommended: false`，"为什么"仍需文字
- 红线（涉及人的授权边界）
- 结果解读的坑（`ic_ir` 口径、rank 单调性）

---

## 5. 对 plan 文档 P1/P2 的重新归位

按三层重新切 `docs/plans/data_factor_lifecycle_plan_20260728.md` 的后续步骤：

| plan 原步骤 | 拆成 |
|---|---|
| P1-4 `core/lifecycle/` 四动词 + ledger | **L1 全部**（结构不变量） |
| P1-5 分层锁 | **L1** 机制 + **L2** 锁超时/并发上限 |
| P1-6 架构测试冻结写者收敛 | **L1**（测试即契约） |
| P1-7/8 `data sync` / `factor compute` 接入 | **L1** 接线 + **L2** 各域的 gate 启用集 |
| P1-9 `run ls/show/rerun/promote/gc` | **L1** 命令 + **L2** gc 保留策略 + **L3** 手册改写 |
| P2-10 `recovery.py` | **L1** 执行机 + **L2** 策略表（**这是关键切分**） |
| P2-11 快照读 | **L1** 全部 |
| P2-12 factor → 上游表依赖映射 | **L1**（从 registry 推导，不是人工维护的表） |
| P2-13 `factor triage` | **L1** 判定逻辑 + **L2** 判定阈值 + **L3** verdict 的解释文字 |
| P2-14 `daily` 编排 | **L1** 编排引擎 + **L2** stage 顺序/闸门配置 |
| P2-15 更新手册 | **L3**，且主要是**删除**（见 §4 收缩清单） |

---

## 6. 待拍板

1. **配置层选 A 还是 B**？（推荐 B：`config/policy.yaml` + pydantic）
2. **P0 新增的 3 个阈值**：现在就随配置层第一批迁走，还是等 P1 一起？
3. **docs/tasks 的临时标记**：是否采用 `⏳ 临时纪律 — 失效条件：…` 格式，
   并在下次改手册时补齐 §4 表里的 7 处？
4. 是否要给「临时条目必须写失效条件」加机械看守（扩展
   `tests/test_docs_task_commands.py`）——还是先靠人评审，避免过度设计？
