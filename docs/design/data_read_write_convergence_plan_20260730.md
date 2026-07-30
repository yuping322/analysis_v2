# 直读 parquet 收敛 与 fetcher 异常分级（F2）技术方案

> **创建**: 2026-07-30
> **来源**: `docs/plans/data_layer_workplan_20260729.md` 附录 B.6 末尾两项遗留
> **状态**: 待评审（本文只做梳理 + 提方案，未改任何代码）
> **前置**: Phase 0/1/2 + 附录 B 修复已合入（PR #40）

---

## 0. 摘要：两条结论先行

1. **直读 parquet 不能靠静态改写收敛**——156 个 `read_parquet` 调用点里
   **126 个（81%）的路径来自函数参数或局部变量，静态不可解析**。任何
   "grep 出来批量替换"的方案在源头就不成立。而且根因不是"大家偷懒"，
   而是**规范推荐的 `StorageDataSource` 覆盖不了主流用法（panel 读）**，
   绕行有正当性能理由。
2. **F2 的风险被我此前高估了**——`upsert_write` 是锁内 read-merge-write、
   按 primary_key 去重的**真幂等 upsert**，重试不会造成数据重复或半写。
   但真正该做的也不是"全面加重试"：74 个 handler 里只有 24 个结构上可重试，
   而 8.5M 缺行的成因是**逐 symbol 失败从不向上传递**（观测性问题），
   不是"没重试"。

---

## 1. 议题一：直读 parquet 收敛

### 1.1 先修正数字

此前记的"249 处"是行级 grep 的产物，混入了 `to_parquet`（写）、`glob`、
以及同一行多次匹配。按 AST 精确统计：

| 口径 | 数量 |
|---|---:|
| `read_parquet` 调用点（真实值） | **156** |
| `to_parquet`（写侧，不在本议题） | 45 |

### 1.2 决定性事实：81% 静态不可解析

对 156 个调用点按第一个实参的形态分类：

| 实参形态 | 数量 | 占比 | 能否静态判定读的是哪张表 |
|---|---:|---:|---|
| 裸变量（`old_path` / `fp` / `snap_path`…） | **126** | 81% | ❌ 路径来自函数参数或上游局部 |
| 内联路径拼接 | 10 | 6% | ✅ |
| glob 结果索引（`parq[0]`） | 8 | 5% | ⚠️ 需看 glob 模式 |
| 模块级常量 | 6 | 4% | ✅ 可解析常量后判定 |
| 其它表达式（`args.ic_file`…） | 6 | 4% | ❌ 运行期才知道 |

即便加上"回溯变量赋值 3 跳"的解析，也只能把 50 个确认为读
`data_cache/market_data` 注册表，**90 个仍然未定**。

> **方案含义**：不存在"静态列出全部待改点"的可能。第一步必须是
> **运行期采集真实清单**，而不是继续做静态 grep。

### 1.3 根因：读路径有三条，规范那条覆盖不了主流用法

| # | 读路径 | 形状 | 谁在用 | ADR-0011 定位 |
|---|---|---|---|---|
| 1 | `StorageDataSource.get_*(symbol, start, end)` | **逐 symbol**，返回单标的时序 | router / 因子按需取数 | ✅ 规范入口 |
| 2 | `FactorCache.load_market_panel(start, end, columns)` / `load_meta_panel(table, …)` | **panel**（date × symbol） | `factors/` 下 10+ 个模块 | ⚠️ 未被 ADR 提及 |
| 3 | 裸 `pd.read_parquet` | 任意 | 156 处，遍布 12 个模块 | ❌ 反模式 |

关键在于：**因子/评估层要的是 panel（全市场 × 日期 × 某列）**。用路径 1
就得对 5000 个 symbol 循环调用，比一次 `read_parquet` 慢一个数量级。所以
路径 3 的存在有正当理由，只是它绕过了 schema 对齐、类型强转、分区收敛。

`factors/strategy_a_novel.py::_load_panel` 就是活证据——它是私有的
panel 读实现，内部转调 `FactorCache`，说明"需要 panel"这件事已经被
各处各自解决了 N 次。

**只喊"改用 StorageDataSource"是错的建议**：对 panel 消费方而言那是性能倒退，
喊了也不会有人照做，只会继续绕。

### 1.4 建议方案：三步走，先补原语再谈收敛

#### 步骤 A — 补齐缺失的 panel 读原语（1.5 天）

在 `StoreManager` 增加一个 panel 级读接口，把 `FactorCache` 里已验证的
实现提上来作为唯一实现：

```python
# analysis_v2/core/store/manager.py
def read_panel(
    self,
    table: str,
    columns: list[str],
    start: str | None = None,
    end: str | None = None,
    symbols: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """返回 {column: DataFrame(index=date, columns=symbol)}。

    一次扫分区，走和 read() 相同的 schema 对齐 / 类型强转 / 分区收敛。
    """
```

并在 `StorageDataSource` 上暴露对应方法。`FactorCache.load_market_panel`
改为薄壳转调（保持向后兼容，不动现有调用方）。

> 这一步**不改任何调用点**，只是把"panel 读"变成一个有规范实现的能力。
> 做完之后"改用规范入口"才第一次成为对 panel 消费方也划算的建议。

#### 步骤 B — 运行期采集真实清单（0.5 天 + 一轮跑批）

加一个**只观测、不改行为**的采集钩子（临时、跑完即删）：

```python
# scripts/debug/trace_parquet_reads.py（一次性）
import pandas as pd, traceback, json
_orig = pd.read_parquet
def _traced(path, *a, **kw):
    p = str(path)
    if "market_data" in p:            # 只记注册表读
        _log({"path": p,
              "table": _infer_table(p),
              "columns": kw.get("columns"),
              "caller": traceback.extract_stack()[-2][:2]})
    return _orig(path, *a, **kw)
pd.read_parquet = _traced
```

跑三样东西收集：`pytest tests/`、一轮 `analysis-v2 eval full-scan`、
一轮典型回测。产出一份 `(caller_file:line, table, columns, 调用次数)` 的
真实清单——**这是静态分析永远拿不到的**。

#### 步骤 C — 按形状分批迁移（按清单排期，预计 3~5 天）

拿到清单后按**读的形状**决定迁移目标，而不是一刀切：

| 读的形状 | 迁移目标 | 预计占比 |
|---|---|---|
| 单表 + 单 symbol + 时间区间 | `StorageDataSource.get_*` | 小 |
| 单表 + 全市场 + 若干列 → panel | **步骤 A 新增的 `read_panel`** | **大** |
| 事件表 + 日期区间 | `event_live.load_event_panel`（已存在） | 中 |
| 读 factor cache / ML 产物 / temp 报告 | **不迁移**，进 allowlist | 中 |

每批迁移的验收：**同一份输入下新旧两条路径读出的 DataFrame 必须
`assert_frame_equal`**——这是唯一能证明"语义等价"的方式，也正是我之前说
"每处都要单独判断"的具体落地手段。

#### 步骤 D — 加护栏防复发（0.3 天）

仿照 `tests/test_architecture.py` 里已有的 spearmanr 收敛守护，加一条：

```python
def test_no_new_direct_parquet_reads_of_registered_tables():
    """新增读注册表的裸 read_parquet 必须走规范入口。

    allowlist 里每条都要写明豁免理由（读 factor cache / ML 产物 / 报告
    输出等非注册表存储）。
    """
```

关键设计：**allowlist 以"文件:行"为粒度并要求写理由**，让新增绕行必须
显式过审，而不是悄悄增加。存量 156 处一次性进 allowlist，随步骤 C 逐批移除。

### 1.5 为什么建议这个顺序

先做 A（补原语）再做 C（迁移），是因为反过来做的话，panel 消费方会被迫
在"照规范但慢 N 倍"和"继续绕行"之间选，结果必然是后者——这正是过去
它长到 156 处的原因。B 放在 A 之后是因为有了 `read_panel` 才知道清单里
每条该往哪迁。

---

## 2. 议题二：F2 — fetcher.py 异常分级

### 2.1 先修正我此前的风险判断

我在 Phase 2 执行记录里写过 F2 "直接管真实磁盘写入，写错重试范围有造成
数据重复/漏写的风险"。**读代码后确认这个判断是错的**：

`_upsert_write` → `StoreManager.upsert_write`（`manager.py:171-265`）是：

```
FileLock(该分区)
  → read 已有分区
  → 丢弃新数据里 PK 为空的行
  → 按 primary_key 做 column_coalesce merge
  → 写回（AtomicWriter，同分区收敛为单文件）
```

**同一份数据写两次结果完全相同**。重试在数据正确性上是安全的。之前的
风险陈述高估了。

### 2.2 74 个 handler 的真实分布

| 桶 | 数量 | 结构上能否原地重试 |
|---|---:|---|
| 0 已有 `classify_error` 分级 | 2 | 已完成（参考实现） |
| 1 循环内 + 所在函数会写盘 | **16** | ✅ 能 |
| 2 循环内 + 不写盘 | **8** | ✅ 能 |
| 3 非循环 + 所在函数会写盘 | 34 | ❌ 没有"下一次迭代"可言 |
| 4 非循环 + 不写盘 | 14 | ❌ 同上 |

**只有 24 个（16+8）结构上可以做局部重试**，另外 48 个非循环 handler 加
重试是无处可加的——它们要的是"如实上报失败"，不是重试。

### 2.3 真正的病根：逐 symbol 失败从不向上传递

`fetch_staged` 返回 `{stage: {"ok": [...], "fail": [{table, error}]}}`——
**表级**成败是有的。但 `_fetch_and_store`（`fetcher.py:1191-1232`）：

```python
for sym in symbols:
    for attempt in range(_MAX_RETRIES + 1):
        try:
            ...
        except Exception as e:
            retryable = classify_error(e) is ErrorType.RETRYABLE
            if retryable and attempt < _MAX_RETRIES: ...
            else:
                failed_syms.append(sym)      # ← 记下来了
                break
if failed_syms:
    logger.warning("%s: %d/%d symbols failed ...")   # ← 只打日志
return total                                          # ← 只返回行数
```

`failed_syms` **从不进返回值**。只要没抛异常，该表就被标成 `ok`。于是
"5000 只股票里 1500 只拉失败"表现为：`data sync` 报成功、日志里一行
warning、缺行要等几个月后审计才发现——这就是 8.5M 缺行的产生机制。

**结论：F2 的价值不在"加重试"，在"让 sync 说真话"。**

### 2.4 建议方案

#### 步骤 A — 让失败可见（1 天，最高优先级）

1. `_fetch_and_store` / `_fetch_and_store_concurrent` 返回结构化结果而非裸行数：
   ```python
   @dataclass
   class FetchOutcome:
       rows: int
       total_symbols: int
       failed_symbols: list[str]
       failure_reasons: dict[str, str]   # symbol -> ErrorType.value
   ```
2. `fetch_staged` 的 stage 结果里带上聚合后的 symbol 级失败率。
3. `data sync` 结束时打印**汇总表**并在失败率超阈值时以非零码退出：
   ```
   stock_daily        4832/5000 ok   168 failed (RETRYABLE 151 / API_ERROR 17)
   stock_valuation    5000/5000 ok
   ⚠ 1 张表 symbol 失败率 > 3%，退出码 1
   ```
4. 失败明细落 `data_cache/temp/audit/`，供下一次增量补齐直接消费。

> 这一步**不改任何重试逻辑**，纯观测性，风险极低，但直接解决"缺了不知道"。

#### 步骤 B — 把已验证的重试模式推广到 24 个可重试点（1 天）

`fetcher.py:1195-1211` 已经是经过实战的参考实现（retryable 才重试、
指数退避、非 retryable 立即放弃）。把它抽成一个小工具：

```python
def _with_retry(fn, *, max_retries=2, on_give_up=None):
    """只重试 classify_error(e) is RETRYABLE 的异常，指数退避。"""
```

然后套到桶 1 + 桶 2 的 24 个点上。因为 `upsert_write` 幂等（§2.1），
重试不需要额外的事务/回滚设计。

**限流护栏**：重试会放大对 tushare/akshare 的请求量。建议同时给
`_with_retry` 加一个进程级令牌桶（或复用现有 `_SOURCE_CALL_TIMEOUT` 那套
配置），避免退避风暴把配额打满——这是重试唯一真实的新风险。

#### 步骤 C — 剩余 48 个非循环 handler 只做分级上报（0.5 天）

不加重试，改成：

```python
except Exception as e:
    et = classify_error(e)
    outcome.record_failure(table_name, et, e)   # 进结构化结果
    logger.warning(...) if et is RETRYABLE else logger.debug(...)
    return 0
```

让它们的失败进入步骤 A 的汇总，而不是消失在 `logger.debug` 里。

### 2.5 验收标准

| 步骤 | 验收 |
|---|---|
| A | 构造一个"3 个 symbol 必失败"的 mock 源，断言 `data sync` 汇总里失败数 == 3 且退出码非零 |
| B | 构造一个"前 2 次抛 ConnectionError、第 3 次成功"的 mock，断言最终写入成功且总请求数 == 3 |
| B | 构造一个"抛 KeyError"的 mock，断言**不重试**（总请求数 == 1） |
| B | 同一份数据重复写两次，断言分区行数不变（幂等回归锁） |
| C | 断言非循环 handler 的失败也出现在汇总表里 |

---

## 3. 排期与依赖

```
议题二 A（让失败可见）      1 天    ← 建议最先做，风险最低收益最高
      │
      ├── 议题二 B（24 点重试）   1 天
      └── 议题二 C（48 点上报）   0.5 天

议题一 A（补 read_panel 原语）  1.5 天   ← 与议题二无依赖，可并行
      │
      ▼
议题一 B（运行期采集清单）      0.5 天 + 一轮跑批
      │
      ▼
议题一 C（按形状分批迁移）      3~5 天（按清单排）
      │
      ▼
议题一 D（架构守护 + allowlist） 0.3 天
```

**建议先做议题二 A**：一天工作量，纯观测性零行为变更，直接把"数据缺了
不知道"这个最贵的问题解决掉。议题一体量大得多，且必须先补原语才能真正
推动，适合单独立项。

---

## 4. 明确不建议做的事

| 不做 | 理由 |
|---|---|
| 静态 grep 批量替换 156 处 `read_parquet` | 81% 路径静态不可解析，方案在源头不成立 |
| 不补 `read_panel` 就推"改用 StorageDataSource" | 对 panel 消费方是性能倒退，推不动，只会继续绕 |
| 给全部 74 个 handler 加重试 | 48 个非循环 handler 无处可加；且重试不是病根 |
| 为重试设计事务/回滚 | `upsert_write` 已幂等，不需要 |

---

## 变更历史

- **2026-07-30 v1** 初版。基于 AST 统计（156 个 read_parquet 调用点、
  81% 静态不可解析、74 个 except 的四桶分布）与 `upsert_write` 幂等性
  代码验证，修正此前对 F2 风险的高估，提出两议题的分步方案。
