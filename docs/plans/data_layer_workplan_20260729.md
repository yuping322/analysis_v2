# 数据层工作方案：Bug 收尾 + Mixin 升级 + 数据源扩展

> **创建**: 2026-07-29
> **输入**: `docs/data_source_bug_audit_20260725.md`（23 bug）、`docs/data_quality_remediation_plan.md`（6 类问题）、
> `docs/research/sentiment_factor_data_availability_20260729.md`（41 缺口）
> **前置动作**: 已对三份文档做代码层复核，状态见 §1
> **目标**: 让"加一个数据源 + 做新因子"从 16 文件降到 4~9 文件，同时清掉真正未修的 bug

---

## 目录

1. [复核结论：哪些已修、哪些还在](#1-复核结论)
2. [根因：为什么每次改动都很大](#2-根因)
3. [方案总览与阶段依赖](#3-方案总览)
4. [Phase 0 — 基线护栏](#phase-0--基线护栏)
5. [Phase 1 — Mixin 升级](#phase-1--mixin-升级)
6. [Phase 2 — Bug 收尾](#phase-2--bug-收尾)
7. [Phase 3 — 数据源扩展](#phase-3--数据源扩展)
8. [Phase 4 — 因子实现](#phase-4--因子实现)
9. [风险与回退](#9-风险与回退)
10. [附录 A：加一张表的最小改动清单](#附录-a加一张表的最小改动清单)

---

## 1. 复核结论

复核环境说明：本次在干净克隆的容器中执行，`data_cache/` 不存在，因此**纯数据层的
三条无法验证**（T7 / F3 的 dv_ratio·pe·pb NaN 残留、dual-write 实际碎片数）。
其余全部为代码层实证。

### 1.1 `data_source_bug_audit_20260725.md` — 23 条

文档头写的"**0 行代码已改**"已过期，实际已修 12 条。

| 状态 | 条目 | 证据 |
|---|---|---|
| ✅ 已修（12） | T1, T2, T4, T5, A4, A5, R2, R3, R4, E2, E3, F1 | 见下表 |
| ⏸ 用户决定保留（5） | T3, T6, A1, A2 + T7/F3（数据层） | 代码原样，符合预期 |
| ❌ **仍在（3）** | **A3, F2, R1** | 见 §1.3 |
| ⚠️ 文档残留（1） | E1 | 见 §1.4 |

已修条目的代码证据：

| Bug | 证据 |
|---|---|
| T1 shareholder 双重 rename | `tushare_adapter.py:1218-1229` 单次 rename + 单次 `set_index` |
| T2 dividend_detail `ann_date→ex_date` | `tushare_adapter.py:3537-3543` col_map 中错位映射已删 |
| T4 tushare stub 进 router | `router.py:291,297` 已收敛为 `["akshare"]`（选项 a） |
| T5 analyst_forecast 吞异常 + rename 重名 | `tushare_adapter.py:1155-1190` 引入 `classify_error` 分级，rename 拆 if/else |
| A4 `_probe_available` | `akshare_adapter.py` 加 `logger.warning("akshare probe fatal: %s")` |
| A5 `_estimate_start_date` | `akshare_adapter.py:225` 加 warning |
| R2 `NotImplementedError` break | `router.py:1294` 已改 `continue` |
| R3 三张路由表不同步 | `tests/test_router_consistency.py` 已建 |
| R4 call_auction 归属 | `docs/adr/0006-call-auction-routing.md` 已写 |
| E2 `load_event_panel` 吞错 | `# noqa: S110` 全文已无 |
| E3 `get_block_trade` 缺条目 | `router.py:307` `["tushare"]` |
| F1 dry-run import bug | 文档已标注实测通过 |

### 1.2 `data_quality_remediation_plan.md` — 6 类问题

**修复层做了约 70%，预防层基本没做**——复发风险集中在此。

| 问题 | 状态 | 说明 |
|---|---|---|
| 一 schema 不一致 | ⚠️ 换了路线 | 实际走**方案 2-B 写侧回溯**（`scripts/migrate/backfill_pub_date_column.py`、`fix_all_data_schemas.py`），不是计划的 2-A 读侧防御。`_align_to_schema` 落在 `core/store/normalize.py:664`（**写侧** `normalize_for_storage` 内部），`data/storage.py` 读路径未挂载 |
| 二 注册列名不匹配 | ✅ 已修 | `STOCK_VALUATION.pe_ratio/pe_ttm`（`daily.py:56-57`）、`circulating_shares`（`:65`）已补；adapter rename 见 T2；`scripts/migrate/normalize_dividend_detail.py` 已建 |
| 三 高空值列 | ✅ 已修 | `analyst_report.target_price/author` 已删、`daily_basic.pe_lyr/pcf_ttm/float_share` 已删 |
| 四 dual-write 碎片 | ⚠️ 半修 | 合并脚本 `scripts/migrate/consolidate_partitions.py` ✅；但**写侧 `_cleanup_stale_files` 完全不存在** → 碎片会重新长出来 |
| 五 游离 parquet | ✅ 已修 | `scripts/migrate/cleanup_free_parquets.py` 已建 |
| 六 无数据表 | ❌ 未动 | 10 张仍全部注册；计划建议取消注册的 `policy_news`/`interactive_qa` 仍在 `news_event.py`；`stock_hot_rank` 注册但标 P2 未同步 |

计划中的三个新测试文件 `tests/test_schema_consistency.py`、`tests/test_store_parquet.py`、
`tests/test_data_availability.py` **一个都没建**，CI audit 检查也没加。

### 1.3 真正仍在的三条

| Bug | 实测数字 |
|---|---|
| **A3** adapter 全文吞异常 | `akshare_adapter.py`：`except Exception` **141**，`return pd.DataFrame()` **274**，`classify_error` 仅 **2**；`tushare_adapter.py`：**117 / 218 / 2** |
| **F2** fetcher retryable 分级未推广 | `fetcher.py`：`except` **70**，`classify_error` 仅 **3** —— 仍是"局部修补" |
| **R1** daemon 线程无法取消 | `router.py:1335` `daemon=True` 原样 |

A3 + F2 是同一个根因：**"接口炸了"与"今天确实没数据"在上游仍不可区分**。
这是审计文档判定的 8.5M 缺行成因，也是本方案 Phase 2 的重点。

### 1.4 文档残留

- E1 的 12 张表：`AGENTS.md:500` 已改，但 `AGENTS.md:713` 与
  `docs/adr/0006-data-adapter-vs-download-boundary.md:16` 仍写 11 张
- ADR 编号撞车：**三个 ADR-0006**（`api-facade-qsearch-boundary` /
  `call-auction-routing` / `data-adapter-vs-download-boundary`）、
  **两个 ADR-0009**（`ml-score-factory` / `qsearch-parity-contract`）

---

## 2. 根因

### 2.1 规模

| 指标 | 数字 |
|---|---|
| adapter 文件数 / 总行数 | 16 / **35,152** |
| `AbstractDataSource` 的 `get_*` 方法 | **216** |
| 其中 `@abstractmethod` | **134** |
| 死 stub（`raise NotImplementedError` 占位）总数 | **383** |
| 一张 `ah_premium` 散落文件数 | **21** |
| 一张 `margin_trading` 散落文件数 | **29** |

死 stub 分布（这些方法体只有一行 `raise NotImplementedError`，纯粹为满足 ABC）：

| adapter | `get_*` | 死 stub |
|---|---:|---:|
| `mootdx_adapter.py` | 73 | **66** |
| `efinance_adapter.py` | 69 | **64** |
| `bigquant_data_adapter.py` | 69 | **57** |
| `ricequant_adapter.py` | 69 | **48** |
| `joinquant_cli_adapter.py` | 69 | **41** |
| `baostock_adapter.py` | 69 | **35** |
| 其余 10 个 | — | 6 |

### 2.2 机制

`AbstractDataSource` 由 15 个 Mixin 组合而成，分两类：

```
硬 Mixin（含 @abstractmethod）→ 加一个方法，16 个 adapter 全要补 stub，否则 ABC 实例化直接炸
  MarketData(4)  Valuation(2)  Financial(3)  IndexIndustry(5)  Macro(14)
  MoneyFlow(3)   TradingEvent(8)  CorporateEvent(7)  Concept(5)  Fund(8)
  Shareholder(4) Auxiliary(4)  ESG(1)  + AbstractDataSource 自身(66)   合计 134

软 Mixin（0 个 @abstractmethod，基类直接 raise NotImplementedError）→ 只碰实现它的那一个 adapter
  ThemeMixin   NewsMixin   NewsEventMixin   RealTimeMixin
```

对照实证：commit `3495478` 新增 `industry_news_sentiment` + `concept_sentiment` **两张表**，
方法加在软 Mixin `NewsEventMixin`，最终只改 **4 个文件 / 99 行**。

**轻路径已经存在，只是没被写进任何文档**。下次不慎加进硬 Mixin，又是 16 个文件。

### 2.3 `@abstractmethod` 已经在和代码库对抗

`router.py:1385-1388`：

```python
if hasattr(AutoDataSource, "__abstractmethods__"):
    AutoDataSource.__abstractmethods__ = frozenset(
        m for m in AutoDataSource.__abstractmethods__ if m not in _ROUTER_CATEGORY
    )
```

`AutoDataSource` 必须**手工擦除 `__abstractmethods__`** 才能被实例化。这说明：

1. ABC 契约对本项目已无约束价值（真正的能力注册表是 `_ROUTER_CATEGORY`）
2. 却仍在向 16 个 adapter 收 383 个 stub 的"税"

同时，`analysis_v2/factors/` 中有 **20+ 处**用 `hasattr(ds, "get_xxx")` 判定能力
（如 `portfolio_industry_momentum.py:49,104`）。因为基类/stub 总会提供该方法，
`hasattr` **恒为 True** —— 这个判定当前就是失效的，与是否删 stub 无关，但应在
Phase 1 一并纠正为 `NotImplementedError` 捕获。

---

## 3. 方案总览

```
Phase 0  基线护栏         1 天    ← 必须先做，后续所有改动靠它守
   │
   ├─────────────┬──────────────────┐
   ▼             ▼                  ▼
Phase 1        Phase 2           （可并行）
Mixin 升级     Bug 收尾
2.5 天         4 天
   │             │
   └──────┬──────┘
          ▼
      Phase 3  数据源扩展   4 天
          │
          ▼
      Phase 4  因子实现     按缺口排期
```

| Phase | 内容 | 工时 | 依赖 |
|---|---|---:|---|
| 0 | 三个缺失测试 + `_cleanup_stale_files` | 1 天 | — |
| 1 | 去 `@abstractmethod`、能力注册表归一、删死 stub | 2.5 天 | 0 |
| 2 | A3/F2 异常分级、R1、文档残留、无数据表决策 | 4 天 | 0 |
| 3 | `fund_share` / `cb_basic` / 期权 / 期货基差 | 4 天 | 1 |
| 4 | 28 个就绪缺口的因子 | 另排 | 3 |

Phase 1 与 Phase 2 无代码交集（前者动 `abstract_data_source.py` + adapter 签名，
后者动 adapter 的 `except` 块），可并行；但**都必须在 Phase 0 之后**。

---

## Phase 0 — 基线护栏

**为什么先做**：Phase 1 要删 383 个方法、Phase 2 要把"吞异常"改成"抛异常"，
两者都可能改变 fallback 行为。当前测试有 157 个文件 / 6721 个 test，但
**数据存储层与 schema 一致性没有任何守护**。

### 任务

| ID | 任务 | 落点 | 验证 |
|---|---|---|---|
| 0.1 | `AtomicWriter._cleanup_stale_files` + 挂到 `write()` 末尾 | `core/store/parquet.py` | 同分区连写两次，文件数 == 1 |
| 0.2 | 新建 `tests/test_store_parquet.py` | tests | 覆盖 0.1；写入幂等、tmp 文件不残留 |
| 0.3 | 新建 `tests/test_schema_consistency.py` | tests | 遍历 `TABLES.list_all()`，断言注册 schema 与 adapter 输出列可对齐 |
| 0.4 | 新建 `tests/test_data_availability.py` | tests | 断言"已注册且非 P2 的表"在 `_table_handlers` 中有 handler |
| 0.5 | 基线快照：记录当前 `pytest -q` 通过数与耗时 | `docs/plans/` | 后续每 Phase 结束比对，不允许净减少 |

> 0.3 / 0.4 在没有 `data_cache/` 的环境下要能跑（用 mock_adapter + tmp_path），
> 否则 CI 上等于没有。

**产出**：3 个测试文件 + 1 个写侧修复，`docs/data_quality_remediation_plan.md`
的"问题四预防层"与"三个缺失测试"同时闭环。

---

## Phase 1 — Mixin 升级

**目标**：新增一个数据源方法的成本，从"最坏 16 文件"变成"恒定 1 文件（adapter）+ 2 行注册"。

### 1.1 去 `@abstractmethod`（核心，0.5 天）

把 13 个硬 Mixin 中的 **134 个 `@abstractmethod`** 全部降级为普通方法，
方法体统一为 `raise NotImplementedError(f"{type(self).__name__} 不支持 {方法名}")`。

**为什么安全**：`router.py:1292-1294` 已经是
```python
except NotImplementedError:
    continue          # 跳到下一个数据源
```
基类抛 `NotImplementedError` 与 adapter stub 抛 `NotImplementedError` 对 router
**完全等价**，fallback 链行为不变。

**同时删除** `router.py:1385-1388` 的 `__abstractmethods__` 擦除 hack —— 不再需要。

- 落点：`analysis_v2/data/abstract_data_source.py`、`analysis_v2/data/router.py`
- 验证：`pytest tests/test_router_consistency.py tests/data/ -v` 全绿；
  `python -c "from analysis_v2.data.router import AutoDataSource; AutoDataSource()"` 不报错

### 1.2 能力注册表归一（0.5 天）

明确 **`_ROUTER_CATEGORY` 是唯一的能力真相**，写进 ADR。

- 新增 `analysis_v2/data/abstract_data_source.py::supports(source, method) -> bool`：
  以"该 adapter 是否覆写了基类方法"判定，替代当前失效的 `hasattr`
- 修正 `factors/` 中 20+ 处 `hasattr(ds, "get_xxx")` 判定 —— 改为捕获
  `NotImplementedError`，或调用 `supports()`
- 扩展 `tests/test_router_consistency.py`：断言
  `_METHOD_PRIORITY` / `_METHOD_SOURCE_STRATEGY` / `_ROUTER_CATEGORY` 三表 key
  语义一致（R3 已有基础，此处补 `_ROUTER_CATEGORY` 为超集的断言）

> **执行时更正**：`hasattr(ds, "get_xxx")` 恒为 True 是**与 1.1 无关的独立
> 预存问题**——用 git stash 实测确认，@abstractmethod 移除前后 `hasattr` 行为
> 完全一致（Python 的 ABC 只挡实例化，不挡属性查找，`@abstractmethod` 方法
> 本来就在类字典里）。因此 1.1 不会让这 20+ 处 `hasattr` 判定变得"更差"，
> 只是没有让它变得更好。批量重写这些调用点属于改变各处 fallback 行为的真实
> 工作量（需逐处验证），已归为 Phase 2 或独立任务，不在本次 Mixin 机械改动
> 范围内。`supports()` 已实现并验证可用，留给后续调用方。

### 1.3 架构守护（0.2 天）

在 `tests/test_architecture.py` 新增：

```python
def test_no_new_abstractmethod_in_data_mixins():
    """数据源 Mixin 禁止使用 @abstractmethod —— 新增方法必须走软 Mixin 模式。
    否则每加一个数据源方法要改 16 个 adapter（见 docs/plans/data_layer_workplan_20260729.md §2）。
    """
```

这条测试是整个 Phase 1 的价值锚点：**防止一年后又长回 134 个**。

### 1.4 删死 stub（1.5 天，**可延后**）

删掉 6 个 adapter 中的 **383 个纯 stub 方法**（mootdx 66 / efinance 64 /
bigquant 57 / ricequant 48 / joinquant_cli 41 / baostock 35 + 其余 6）。

- 性质：**纯删除**，1.1 完成后这些 stub 与基类行为完全等价
- 手段：脚本识别"方法体仅 `raise NotImplementedError`"的 AST 节点后删除，
  再 `ruff format` + `mypy analysis_v2/`
- 收益：约 **-2,800 行**；`ah_premium` 类方法的散落文件数从 21 降到 ~7

> **可延后**：1.1~1.3 完成后，"加数据源改动大"的问题就已解决。1.4 是一次性
> 卫生清理，diff 大但风险低，可以单独一个 PR、任意时点做。

### Phase 1 验收

| 检查 | 标准 |
|---|---|
| `grep -c "@abstractmethod" analysis_v2/data/abstract_data_source.py` | `0` |
| `router.py` 中 `__abstractmethods__` hack | 已删除 |
| `pytest -q` | 通过数不低于 Phase 0 基线 |
| `mypy analysis_v2/` | 无新增错误 |
| 端到端验证 | 用 Phase 3.1 的 `fund_share` 实测：改动落在 4 文件内 |

### Phase 1 执行记录（2026-07-29）

**已完成 1.1-1.3，1.4 按计划延后。**

- **1.1**：134 个 `@abstractmethod` 全部移除（AST 精确转换，逐一验证三种
  方法体形态：同行 `: ...`、docstring+`...`、纯 docstring 无 `...`）。
  `router.py` 的 `__abstractmethods__` 擦除 hack 已删除。
  - **额外发现**：`storage.py::_auto_generate_storage_readers` 也有一段
    依赖 `__abstractmethods__` 的擦除+stub 逻辑（把无对应缓存表的方法 stub
    成返回空 DataFrame）——这不是"擦除后没用的 hack"，是**真实依赖
    ABC 状态的行为**：删掉 `@abstractmethod` 后该逻辑会静默失效，
    `StorageDataSource` 对这批方法会从"返回空表"变成"抛异常"，属未在原计划
    预见到的行为回归风险。处理方式：把原先 68 个唯一方法名冻结成显式常量
    `CACHE_STUB_TO_EMPTY_METHODS`（`abstract_data_source.py`），
    `storage.py` 改用这个常量而非 `__abstractmethods__` 驱动同一段 stub
    逻辑，行为零变化（已用三类方法各一个实例验证：表已注册→真实 reader、
    冻结集合内未注册→空 DataFrame、从未 abstract 的可选方法→仍抛
    NotImplementedError）。
  - **顺带清理**：16 个 Mixin 移除 `@abstractmethod` 后仍继承 `ABC`，
    触发 ruff `B024`（"抽象基类零抽象方法"），16 处全部去掉多余的 `(ABC)`
    继承（`AbstractDataSource` 自身保留 `ABC`，ruff 未对其报警，不在本次
    改动范围）。修复后该文件 ruff 违规数从 239 降到 237（净减少，
    含 3 处 Theme/News/NewsEvent 上原本就存在的同类违规一并修掉）。
- **1.2**：`supports()` 已实现于 `abstract_data_source.py`；`hasattr` 批量
  改造证实与 1.1 无关，已挪出本次范围（见上方"执行时更正"）。
- **1.3**：`tests/test_architecture.py` 新增两个守护测试
  （`test_no_abstractmethod_in_data_source_mixins`、
  `test_router_abstractmethods_erasure_hack_not_reintroduced`），均通过。
- **验证结果**：全部 15 个真实 adapter（含 mock/tickflow/thsquant 等）+
  `AutoDataSource` + `StorageDataSource` 逐一实例化通过；
  `tests/data/test_abstract_data_source_contract.py`、
  `tests/contract/test_datasource_contracts.py`、
  `tests/contract/test_datasource_*.py`（86 项）、`tests/test_architecture.py`
  （25 项）全绿。因这次改动而失败又修复的测试 5 个（3 个直接检查
  `__isabstractmethod__` 的契约测试改为检查"方法存在 + 默认体 raise
  NotImplementedError"；1 个方法计数下限测试改为直接断言 13 个 Mixin
  均在 MRO 内，避免用会随方法数正常增减而漂移的魔数阈值）。跑测试过程中
  另确认 3 个失败与本次改动无关（`Registry.__contains__` 对 class 而非
  instance 的预存 bug；`test_router_consistency.py` 的 R3 注册表漂移——
  `get_concept_sentiment`/`get_industry_news_sentiment` 等新方法未补
  `_METHOD_PRIORITY` 条目，留给 Phase 2.3；一个依赖真实网络的因子回测契约
  测试）。mypy 对三个改动文件的新增行零新增错误（全部既有错误均可在
  `git stash` 后的原始代码上复现）。
- **1.4 死 stub 清理**：未执行，按计划可延后到独立 PR。

---

## Phase 2 — Bug 收尾

### 2.1 A3 + F2：异常分级（3 天，**分两步走，不要一次改到位**）

涉及 **328 处** `except Exception`（akshare 141 / tushare 117 / fetcher 70），
审计文档判定"大改、可能把'确实没数据'改成'抛异常'破坏 fallback 链"。
因此拆成**观察期 → 切换**两步：

#### 2.1a 只观察，不改行为（1 天）

对全部 `except Exception as e:` 块，统一插入一行**不改变控制流**的分级日志：

```python
except Exception as e:
    if classify_error(e) is ErrorType.RETRYABLE:
        logger.warning("RETRYABLE swallowed in %s: %s", <method>, e)   # 新增，仅日志
    ...原有逻辑不动（依旧 return pd.DataFrame()）
```

- 手段：AST codemod 脚本（`scripts/migrate/` 下，一次性，用完删）
- 跑一轮完整 `data sync daily` + `data sync bulk`，收集日志
- **产出**：一份"哪些方法真的在吞 retryable 错误"的实测清单

这一步零行为变更，可以直接合入而不用担心 fallback 破坏。

#### 2.1b 按清单切换（2 天）

只对 2.1a 实测**确实命中 retryable** 的方法，把 `logger.warning` 改成 `raise`：

```python
except Exception as e:
    if classify_error(e) is ErrorType.RETRYABLE:
        raise
    logger.debug(...)
    return pd.DataFrame()
```

- 其余未命中的方法保持原样 —— 避免为假想场景改代码
- fetcher 侧同时把 `fetcher.py:1195-1211` 已有的 retryable 分级模式推广到
  2.1a 清单命中的位置（这就是 F2）
- 验证：`pytest -q` 全绿；`data sync daily --dry-run` 正常；对一张已知稀疏表
  （如 `stock_valuation` 的不派息股）确认仍走空 DF 而非抛异常

### 2.2 R1：daemon 线程无法取消（0.5 天）

`router.py:1335`。改用 `_get_call_pool()`（该 `ThreadPoolExecutor` 已存在于
`AutoDataSource:614-618`）+ `future.cancel()`，替代裸 `threading.Thread(daemon=True)`。

- 验证：新增测试——mock 一个 sleep 超时的 source，断言超时后线程池 active count 回落

### 2.3 文档与注册表残留（0.5 天）

| 任务 | 落点 |
|---|---|
| E1 残留：11 张表 → 12 张表 | `AGENTS.md:713`、`docs/adr/0006-data-adapter-vs-download-boundary.md:16` |
| ADR 编号撞车：三个 0006、两个 0009 重编号 | `docs/adr/`（重编号 + 更新 `README.md` 与所有引用） |
| 两份审计文档标注"已复核 + 状态更新" | `docs/data_source_bug_audit_20260725.md` 头部、`docs/data_quality_remediation_plan.md` 头部 |
| R3 新漂移：`_METHOD_PRIORITY` 缺 `get_concept_sentiment`/`get_industry_news_sentiment` 等 38 个条目，`_METHOD_SOURCE_STRATEGY` 多 10 个条目 | `router.py`（Phase 1 执行时用 `tests/test_router_consistency.py` 实测发现，R3 测试本身已建但当前是红的，需要按测试断言补/删条目） |

> 审计文档头部现写"**0 行代码已改**"，与实际（12 条已修）严重不符，是后续读者
> 的主要误导源，必须更新。

### 2.4 问题六：10 张无数据表决策（0.5 天 + 用户决策）

`data_quality_remediation_plan.md` §7.2 给了决策矩阵但**从未执行**。

| 表 | 决策 | 状态 | 依据 |
|---|---|---|---|
| `policy_news` / `interactive_qa` | **取消注册** | ✅ 已决策（2026-07-29） | 数据稀疏 + 需 NLP 管线，用户确认先做这条 |
| `stock_hot_rank` | 升 P0 并接入 sync？ | 待定 | 已注册 schema；akshare 直接可调；是 G24（搜索指数）的降级替代方案 |
| `call_auction` | 保持实时拉 | 待定 | ADR-0006 已定归属 |
| `stock_news` | 补 adapter | 待定 | G25 依赖 |
| `theme_meta` / `theme_stock` | 修下载 | 待定 | 已实现，失败在 pipeline |
| `index_minute` / `macro_series` / `news_flash` | 暂缓 | 待定 | 保持注册，标注 P3 |

**执行**（取消注册 `policy_news`/`interactive_qa`）：
1. `analysis_v2/core/schemas/news_event.py` 删除对应 `CacheTable` 定义
2. 检查 `data/event_live.py::_TABLE_TO_METHOD`、`data_download/plans.py` 是否有残留引用
3. 检查 `analysis_v2/data/abstract_data_source.py::CACHE_STUB_TO_EMPTY_METHODS`
   与相关 adapter 方法是否需要一并清理（若两表的 `get_*` 方法不在其他缺口
   因子的依赖路径上，方法本身可保留，仅去掉表注册）

验证：`tests/test_data_availability.py`（Phase 0.4 建）断言"注册且非 P2/P3 的表
必有 handler"，执行后该测试转绿。

### 2.5 明确不做

维持既有用户决定，不在本方案范围：
T3（`pledge_detail` 拉全量）、T6（`_DataApi__http_url`）、
A1（akshare monkey-patch）、A2（`socket.setdefaulttimeout`）、
T7/F3（dv_ratio·pe·pb NaN，留给 `data sync bulk --re-download`）。

---

## Phase 3 — 数据源扩展

用 Phase 1 打通的新路径落地 `sentiment_factor_data_availability_20260729.md`
里 7 个"需适配器扩展"的缺口。按性价比排序：

### 3.1 `fund_share`（G1/G7）—— 0.5 天，**作为模板先做**

- 现状：`tushare_adapter.get_fund_share()` **已存在**，仅缺 schema 注册与 sync
- 改动：档 B 的 3 个文件（`schemas/daily.py` CacheTable + `fetcher.py`
  `@register_handler` + `plans.py` DownloadStage）
- **额外产出**：这次改动的实际 diff 就是 Phase 1 的验收证据，同时写成
  `docs/reference/add_data_source_checklist.md`（内容见附录 A）
- 解锁因子：ETF 份额变动 / 申赎流、新发基金募集倍数

### 3.2 `cb_basic`（G22）—— 0.5 天

- 现状：`tushare_adapter.get_cb_basic()` 已存在
- 性质：meta 层静态表，**不需要日频 stage**，比 3.1 更省
- 解锁因子：转股溢价率、双低、可转债 delta、余额变化

### 3.3 期权 `option_basic` + `option_daily`（G18/G19/G36）—— 1.5 天

- 现状：`get_option_list(exchange)` / `get_option_hist()` 已存在
- 需要：两张 CacheTable（含 `call_put`/`exercise_price`/`maturity_date`/`oi_var`）
  + handler + stage
- 规模：400+ 合约/日，需 batch，建议独立 stage 且 `workers=2`
- 解锁因子：PCR Volume / PCR OI、期权持仓变动率、IV skew

### 3.4 期货基差 `index_futures_daily`（G20/G21）—— 1.5 天，**单独排**

- **这条与前三条性质不同**：不是加新表，而是给已有的
  `commodity_futures_daily` 补 `settle` / `pre_settle` / `open_interest` /
  `open_interest_chg` 字段 —— 牵扯**存量分区 backfill**
- 依赖 Phase 0.1 的 `_cleanup_stale_files` 与 Phase 0.3 的 schema 一致性测试先就位
- 另需区分股指期货主连（IF/IC/IH/IM）与商品期货，以及对应指数行情
- 建议：排在 3.1~3.3 之后，或视优先级推迟

### 3.5 不做（维持文档结论）

G24 百度/微信搜索指数（降级用 `stock_hot_rank`）、G26 微博/公众号（降级用
`news_raw` + LLM）、G32 一级市场、G35 信用利差、G37 中证登 —— 均无可得数据源。

---

## Phase 4 — 因子实现

`sentiment_factor_data_availability_20260729.md` 判定 **28 个缺口数据已就绪**，
不依赖本方案任何前置工作，可随时并行启动。建议先做"纯统计变换"那批
（`⭐⭐⭐ 直接做`）：

| 批次 | 缺口 | 性质 |
|---|---|---|
| 第一批 | G14 新闻情绪截面、G13/G40 概念·主题 rank、G39 集中度截面聚合 | 纯 `cross_section_ops` 变换，无新数据 |
| 第二批 | G2 融资融券、G4/G28 北向细颗粒、G5/G30 AH 溢价、G12 大宗溢价分布 | 单表派生 |
| 第三批 | G9 龙虎榜席位分类、G10 户均持股、G16 PE/PB/量联合、G27 龙虎榜/流通市值 | 需 join 两表 |
| 第四批 | 依赖 Phase 3 的 G1/G7/G22/G18/G19 | 等 Phase 3 |

因子侧接入点（附录 A 档 C）：市场/板块级走
`factors/_data_loaders.py::load_broadcast_columns` 加 `include_xxx` 分支；
个股事件级走 `load_events_columns`。

---

## 9. 风险与回退

| 风险 | 可能性 | 影响 | 缓解 |
|---|---|---|---|
| Phase 1.1 去 `@abstractmethod` 后，某处依赖 ABC 强制实现的隐式契约 | 低 | 中 | router 的 `except NotImplementedError: continue` 已是等价语义；Phase 0 测试先就位；`mypy strict` 兜底 |
| Phase 1.2 修 `hasattr` 判定后，某因子从"跳过"变成"抛错" | 中 | 中 | 逐个改并跑 `pytest -k factor`；`error_policy="tolerant"` 的因子基类已有兜底 |
| Phase 1.4 删 383 stub 误删非纯 stub 方法 | 低 | 高 | AST 精确匹配"方法体仅一条 `raise NotImplementedError`"；删除前后各跑一次全量测试对比通过数 |
| **Phase 2.1b 把"确实没数据"改成抛异常，破坏 fallback** | **中** | **高** | 这正是拆 2.1a/2.1b 的原因：只改实测命中 retryable 的方法，其余不动 |
| Phase 3.4 期货 schema 变更导致存量分区读取失败 | 中 | 中 | 先跑 Phase 0.3 schema 一致性测试；`normalize_for_storage` 的 `_align_to_schema` 已能补缺列 |
| ADR 重编号打断既有引用 | 低 | 低 | `grep -rn "ADR-0006\|ADR-0009" docs/ analysis_v2/ tests/` 全量替换 |

**回退**：每个 Phase 独立 commit，Phase 1.1 / 2.1b 这两个高风险步骤各自单独一个
commit，便于 `git revert` 单点回滚。

---

## 附录 A：加一张表的最小改动清单

> Phase 3.1 完成后，本附录应抽出为 `docs/reference/add_data_source_checklist.md`。

### 判定第一步：方法加在哪个 Mixin

**Phase 1 完成前**：必须加在软 Mixin（`ThemeMixin` / `NewsMixin` /
`NewsEventMixin` / `RealTimeMixin`）或直接加在 `AbstractDataSource` 上，
**绝不写 `@abstractmethod`**。

**Phase 1 完成后**：任意 Mixin 均可，`@abstractmethod` 已被架构测试禁止。

### 档 A —— 能拉到数据（4 个文件）

| # | 文件 | 改动量 |
|---|---|---|
| 1 | `data/abstract_data_source.py` | 加方法签名 + docstring，方法体 `raise NotImplementedError`（~12 行） |
| 2 | `data/tushare_adapter.py` 或 `akshare_adapter.py` | **唯一有真实逻辑的地方** |
| 3 | `data/router.py` | `_METHOD_PRIORITY` + `_ROUTER_CATEGORY` 各一行 |
| 4 | `data/event_live.py` | `_TABLE_TO_METHOD` 一行 → 立刻可 `data event --table xxx` 按需实时拉，**不落盘、不用注册 schema** |

到此为止即可用。`tests/test_router_consistency.py` 会守住第 3 步的三表一致性。

### 档 B —— 落盘并进 sync（+3 个文件）

| # | 文件 | 改动量 |
|---|---|---|
| 5 | `core/schemas/{daily,meta,event,...}.py` | `CacheTable` 注册（~15 行） |
| 6 | `data_download/fetcher.py` | `@register_handler("表名")` 装饰一个函数 —— 已有注册机制，**不用改 dispatch** |
| 7 | `data_download/plans.py` | `DownloadStage(tables=["表名"], ...)` 一行 |

### 档 C —— 接因子（+2 个文件）

| # | 文件 | 改动量 |
|---|---|---|
| 8 | `factors/_data_loaders.py` | 市场/板块级 → `load_broadcast_columns` 加 `include_xxx` 分支；个股事件级 → `load_events_columns` |
| 9 | `factors/xxx_factors.py` | 继承 `FactorBase` + `FactorRegistry` 注册 |

**合计 9 个文件，其中 6 个是 1~3 行的登记行**；真正写逻辑的只有第 2、6、9 三处。

### 反面清单（做了就会变成 16 文件）

- ❌ 在任何 Mixin 上写 `@abstractmethod`
- ❌ 用 `hasattr(ds, "get_xxx")` 判定能力（恒为 True，永远失效）
- ❌ 绕过 `@register_handler` 直接在 fetcher 里写 if/elif 分支
- ❌ 只在 `_ROUTER_CATEGORY` 注册而漏 `_METHOD_PRIORITY`（会静默走
  `_DEFAULT_PRIORITY` 兜底到非预期源 —— 这就是 Bug E3）

---

## 变更历史

- **2026-07-29 v2** Phase 1（Mixin 升级）执行完成，1.1-1.3 落地，1.4 按计划延后。
  记录 storage.py 的隐藏依赖（`CACHE_STUB_TO_EMPTY_METHODS`）、B024 ABC 清理、
  5 个契约测试更新、Phase 2.4 的取消注册决策已确认。详见 Phase 1 执行记录小节。
- **2026-07-29 v1** 初版。基于对三份文档的代码层复核（12 条 bug 已修、3 条仍在、
  预防层缺失），提出 Phase 0~4 方案。
