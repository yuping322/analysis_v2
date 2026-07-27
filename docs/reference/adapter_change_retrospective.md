# Tushare/AKShare Adapter 变更回顾与回归根因分析

> 审计时间：2026-07-26
> 范围：`analysis_v2/data/tushare_adapter.py`（3723 行，58 次提交）
>       `analysis_v2/data/akshare_adapter.py`（6148 行，83 次提交）
> 时间跨度：2026-04-25 ~ 2026-07-25
> 作者：Codex

---

## 目录

- [一、变更总览](#一变更总览)
- [二、回归事件根因分析](#二回归事件根因分析)
  - [事件 1：Pipeline hardening 宇宙回归（5c18803f → 834a586d）](#事件-1pipeline-hardening-宇宙回归5c18803f--834a586d)
  - [事件 2：end_date→date 重命名链代码退化（5c18803f 遗留）](#事件-2end_datedate-重命名链代码退化5c18803f-遗留)
  - [事件 3：money_flow standard_cols 过滤遗漏（583dc57a）](#事件-3money_flow-standard_cols-过滤遗漏583dc57a)
  - [事件 4：get_daily_basic 显式 fields + whitelist（988f06ee）](#事件-4get_daily_basic-显式-fields--whitelist988f06ee)
  - [事件 5：mini_racer 子进程隔离（49390245）](#事件-5mini_racer-子进程隔离49390245)
  - [事件 6：margin_trading API 迁移（ace0040e）](#事件-6margin_trading-api-迁移ace0040e)
  - [事件 7：get_ah_premium/get_limit_list 删除（82a0e3a7）](#事件-7get_ah_premiumget_limit_list-删除82a0e3a7)
- [三、系统性根因模式](#三系统性根因模式)
- [四、修复建议](#四修复建议)

---

## 一、变更总览

### tushare_adapter.py

| 维度 | 数据 |
|------|------|
| 代码规模 | 3723 行，单文件，单一类 `TushareDataSource` |
| 总提交 | 58 次 |
| 作者 | Claude Code Agent（大部分）+ Claude Fable + github-actions（最早） |
| 核心 bug 修复 | 约 6 组（Api 名字 20 个、HTTPS 强制、复权忽略、batch 路径不一致、end_date 列、schema 漂移） |
| 新增功能 | `get_stock_list()`、`_bar_with_adjust()` |
| 确认回归 | 1 项（pipeline hardening 宇宙回归，已修） |
| 遗留代码退化 | 2 项（get_shareholder_data 死代码、get_dividend_detail 字段错位 — 审计报告识别的遗留问题） |

### akshare_adapter.py

| 维度 | 数据 |
|------|------|
| 代码规模 | 6148 行，单文件，单一类 `AKShareDataSource` |
| 总提交 | 83 次 |
| 作者 | Claude Code Agent（大部分）+ Claude Fable + github-actions（最早） |
| 核心 bug 修复 | ~4 组（timeout 保护、子进程隔离、money_flow 列过滤、standard_cols 放宽） |
| 新增功能 | ESG 评级 5 源、QVIX 隐波、分析师预测、股东结构、投资者关注度因子、YH 波动率 |
| 确认回归 | 0 项（行为变化不构成回归） |
| 遗留 bug | 5 项（审计报告 A1-A5，均为已知未修） |

---

## 二、回归事件根因分析

### 事件 1：Pipeline hardening 宇宙回归（5c18803f → 834a586d）

**严重程度**：P0。同一天修复，中间态约 0 天，但包含多个可用性问题。

**表象**：
- 期货数据被用股票代码去拉 → 数据错误
- 可转债历史被全量股票过滤器污染
- `auto_update` 对非 stocks 表运行时 NameError
- `backfill` 永远报告 FAILED
- 含假期的日期范围永远在 refetch

**当时改了啥**：`5c18803f` 是一次大型 pipeline 加固提交，涉及 8 个文件、618 行新增。核心改动是将 `auto_update` 从过去每种数据源手工处理升级为 schema-driven 通用路由。fetcher 新增了 universe 概念（stocks/futures/bonds/etf 等）来区分不同数据来源。

**根因**：

1. **假设偏差**：作者假设所有表都有 `universe` 标注，但 `commodity_futures_daily` 的 schema 注册里缺少 `universe="futures"`。通用路由层查不到 → 使用默认 stocks universe（5782 只股票代码）。这是新增抽象层与旧 schema 配置不匹配的经典问题。

2. **隐性耦合**：completeness filter 用 `"symbol" in schema` 判断是否应用全量检查，而不是显式检查 `universe == "stocks"`。这导致 `convert_bond_hist`（也有 symbol 列）被 stocks 的全量逻辑命中。

3. **导入作用域问题**：`get_symbols_for_universe` 在 `_load_full_symbols` 内部 `import`，作者在外部调用时假设它已可访问。Python 的 `import` 在函数内部是惰性的——执行前不注册到模块命名空间。作者在编辑器中可能只跑了 stocks 表的路径（触发 `_load_full_symbols` → 导入生效），没覆盖到非 stocks 的首次调用。

4. **返回值被丢弃**：`backfill()` 之前有 `fetch()` 然后 `return True`。作者重构为 `if fetch(*args): return True` 但忘记给 `fetch()` 赋值给变量——`if fetch():` 检查 bool 结果后直接 `return True` 而不是 `return` 它的结果。

5. **中国假期忽略**：`_should_skip` 使用 `pd.bdate_range`（美国工作日期/周末），作者可能以为 `bdate_range` 就是 A 股的交易日历。实际上 A 股有自己的节假日体系（春节、国庆等），需要用 `self.get_trading_calendar()` 检查。

**模式总结**：一次大的重构（引入 universe 抽象层）覆盖了很多路径，但测试覆盖率不够——作者主要测试了 stocks 主路径，没有测试到 futures/bonds 的边界。新增抽象层假设旧 schema 已完整配置，旧 schema 没有，导致了级联失败。

---

### 事件 2：end_date→date 重命名链代码退化（5c18803f 遗留）

**严重程度**：中等。代码逻辑重复但不一定会导致运行时错误，取决于 API 实际返回的列组合。

**当时改了啥**：Tushare 部分财务 API（`fina_indicator`、`fina_mainbz` 等）返回 `end_date` 而非 `ann_date` 作为日期列。之前只有 `ann_date→date` 的重命名路径，`end_date` 列被完全忽略 → 下游看到没有 `date` 列的 DataFrame。

**改动的模式**（在约 15 个函数中重复）：

```python
# 改之前（干净）
if "ann_date" in df.columns:
    df = df.rename(columns={"ann_date": "date", ...})

# 改之后（嵌套死代码）
if "end_date" in df.columns:
    df = df.rename(columns={"end_date": "date"})
    if "ann_date" in df.columns:
        df = df.drop(columns=["ann_date"])
elif "ann_date" in df.columns:
    df = df.rename(columns={"ann_date": "date"})
if "date" in df.columns or "date" in df.index.names:  # ← 死代码
    df = df.rename(columns={"ann_date": "date", ...})  # ann_date 已掉/rename
    df = df.set_index("date")                          # 可能已是 index
```

**根因**：

1. **机械复制粘贴**：作者在 15 个函数中重复了相同的 if/elif 模板。没有抽取成一个 helper 函数（如 `_rename_date_column(df) → DataFrame`）。这本身就是代码坏味道。

2. **不懂提公用函数**：正确的修复应该是：
   ```python
   def _resolve_date_column(df: pd.DataFrame) -> pd.DataFrame:
       """统一处理 end_date/ann_date/trade_date 到 'date' 的 rename"""
       for src in ("end_date", "ann_date", "trade_date"):
           if src in df.columns and src != "date":
               df = df.rename(columns={src: "date"})
               break
       return df
   ```
   这样所有 15 个函数就变成一行 `df = _resolve_date_column(df)`。

3. **旧的 rename 没删干净**：作者在 `end_date/ann_date→date` 的 if/elif 之上增加了新逻辑，但没注意到下方的旧代码还在继续 rename `ann_date→date`（而 ann_date 已经被 drop 或 rename 过了）。这是典型的「粘贴新逻辑，忘清理旧逻辑」错误。

4. **`if "date" in df.index.names` 的保护条件**：这个条件可能看起来有用，但 `rename(columns={...})` 只影响列，不影响 index。这里说 `if "date" in df.index.names` 然后 `df.rename(columns=...)`——这两个操作完全不相关，所以条件是无效的。这是作者对 pandas 语义理解不够精细。

---

### 事件 3：money_flow standard_cols 过滤遗漏（583dc57a）

**严重程度**：P1。下游 DDX 风格因子已经注册了一年，但一直输出 NaN。这不是回归（功能从没工作过），但说明测试覆盖没发现问题。

**当时改了啥**：AKShare 的 `get_money_flow` 方法。`col_map` 明明映射了所有 `*_pct` 列（`net_inflow_pct`、`large_net_inflow_pct` 等），但紧接着的 `standard_cols` 白名单过滤把 `*_pct` 全给删掉了。

```python
# col_map 包含 *pct 列
col_map = {
    "主力净流入-净占比": "net_inflow_pct",  # ← 映射了
    "大单净流入-净占比": "large_net_inflow_pct",  # ← 映射了
    ...
}
# 但 standard_cols 只保留了绝对值列
standard_cols = ["date", "net_inflow", ..., "super_large_net_inflow"]
# 没有 *pct！
df = df[[c for c in standard_cols if c in df.columns]]
```

**根因**：

1. **列映射与过滤不同步**：`col_map` 和 `standard_cols` 在两个独立的地方维护。映射阶段作者可能觉得「先全部映射，回头再决定保留哪些」，但后来忘了把 `*_pct` 加进 `standard_cols`。

2. **没写按列名的测试**：如果有测试断言 `get_money_flow("000001.SZ")` 的输出包含 `net_inflow_pct` 列，这个 bug 在合并前就会被发现。但测试只检查了非空 DataFrame 和数值列类型。

3. **`defense_fund_flow.py` 已注册但从未验证**：下游因子注册在 `defense_fund_flow.py::FlowNetPctFactor`，但它从没被端到端验证过——测试 mock 了数据，但不验证列是否真实通过管道。

---

### 事件 4：get_daily_basic 显式 fields + whitelist（988f06ee）

**严重程度**：低-中等。当前效果正确，但有回归风险。

**当时改了啥**：
```python
# 改之前
batch = self._pro.daily_basic(trade_date=ts_date)

# 改之后
batch = self._pro.daily_basic(
    trade_date=ts_date,
    fields="trade_date,pe,pe_ttm,pb,ps,ps_ttm,pcf_ttm,total_mv,circ_mv,turnover_rate,dv_ratio,dv_ttm",
)
```
同时加了一个 `expected_cols` hard-coded whitelist，tushare 返回的任何不在 whitelist 里的列都丢弃。

**根因**：

1. **tushare SDK 默认返回不稳定**：没有 `fields` 时，tushare 返回的默认列集合随时间可能变化。作者过去遇到过 `close`、`change_pct` 等无关列泄漏到 `daily_basic` 输出导致 schema 漂移。

2. **补丁式修复**：作者选择加 `fields=` + whitelist 而非修 schema 验证层。如果将来需要某个列（例如 `pe_ttm_fq`），就要手动更新这个硬编码列表。

3. **`expected_cols` 是手写的而不是从 schema 注册表读取的**：项目已经有 `core/schemas/daily.py` 定义了 `STOCK_VALUATION` schema，但没有被引用。如果 schema 变化，whitelist 不会自动同步。

---

### 事件 5：mini_racer 子进程隔离（49390245）

**严重程度**：低。修复了 P0 crash，子进程隔离实现合理。

**当时改了啥**：`py_mini_racer` 在 ARM macOS/Python 3.12 环境下，真实新浪解密调用会 SIGSEGV（C 级段错误，Python except 无法捕获）。22+ 个 akshare 调用点改为 `call_akshare_in_subprocess()`。

**根因**（为什么原来的探测不工作）：

1. **探测与真实负载差异**：原来的 `_is_py_mini_racer_broken()` 构造 `MiniRacer()` 并执行 trivial JavaScript eval，在 ARM 环境下能通过。但真实新浪日线解密会加载特定 JavaScript 代码，触发 mini_racer 内部 V8 引擎的 SIGSEGV。探测的「轻量级」未能复现「重量级」负载的崩溃条件。

2. **C 级错误的不可捕获性**：SIGSEGV 是操作系统信号，不是 Python 异常。Python 的 `try/except` 无法捕获。除非用 `signal.signal()` 或子进程隔离，否则进程直接死掉。作者可能没有第一时间意识到这是个 C 级崩溃，尝试了 try/except 后以为修好了。

3. **子进程通信的成本**：`call_akshare_in_subprocess` 通过 pickle 序列化 args + 反序列化结果。对于大数据集的返回，pickle 反序列化在 64 位 macOS 上有已知的 2GB 限制（`SystemError: node buffer too small`）。子进程隔离的通路可能与直调用不完全等价——异常变成 None、性能变差。

---

### 事件 6：margin_trading API 迁移（ace0040e）

**严重程度**：低。从死循环迁移到高效实现。

**当时改了啥**：
- 旧实现：20 个交易日循环调用 per-day API（`stock_margin_sse/szse`）
- 新实现：一次调用 per-market API（`stock_margin_detail_sse/szse`）
- 旧列名：`营业部名称`、`买入金额`、`卖出金额`、`净买入金额`
- 新列名：`交易营业部名称`、`买入金额`、`卖出金额`、`净额`

**根因**：

1. **旧 API 可能被弃用**：`stock_margin_sse(symbol.date)` 迭代模式非常低效（20 次 API 调用 vs 1 次）。作者发现更好的 API 后改用了新 API。

2. **列名随 API 改变**：新 API（`stock_margin_detail_sse`）返回不同的列名，col_map 需要更新。作者更新了 `net_amount` 的 col_map 但从 `净买入金额` 改成 `净额`——如果旧 adapters 测试依赖旧列名，它们会静默拿到全空 `net_amount`。

---

### 事件 7：get_ah_premium/get_limit_list 删除（82a0e3a7）

**严重程度**：低-中。如果被引用则运行时 NameError。

**当时改了啥**：代码清理提交中删除了 `get_ah_premium()` 和 `get_limit_list()` 两个方法。

**根因**：
1. 这些方法是临时添加的（见 `1924cbfe`），功能有限（`get_limit_list` 只用实时行情 >9.9% 判断涨跌停，无历史数据），在后续迭代中作者判断为死代码。
2. 如果通过 `AutoDataSource` 的接口调用这些方法，router 会回退到 akshare_adapter（如果有实现其他 adapter），或者抛 `NotImplementedError`。适配层自身不会因为方法被删而崩溃。

---

## 三、系统性根因模式

回顾以上 7 个事件，可以看到一些重复出现的根因模式：

### 模式 A：新增抽象层 × 旧配置不完整（事件 1）

```
新通用逻辑（universe routing）→ 假设旧 schema 已配置 → 旧 schema 缺字段 → 级联失败
```

**次数**：2+ 次（事件 1 中有 universe 遗漏 + schema filter 隐性耦合）
**应对**：新增抽象层时，对所有旧注册表做一遍完全的 config audit，确保没有遗漏的字段。

### 模式 B：机械复制粘贴 × 不提取公用函数（事件 2）

```
修复 1 个函数 → 复制到 15 个函数 → 粘了新逻辑没删旧逻辑 → 死代码 + 潜在冲突
```

**次数**：1 次，但影响面极广（15 个方法被同一模式污染）
**应对**：15 处重复 → 强制抽取 helper 函数。`ruff` 的 `duplicate-code` 规则可以检测。

### 模式 C：映射 × 过滤不同步（事件 3）

```
col_map 映射了列 → standard_cols 没包含 → 列被静默丢弃
```

**次数**：至少有 2 起（money_flow + get_stock_comment 的早期版本也有类似问题）
**应对**：映射 → 过滤的管道应该用一个来源（schema 或相同配置），而不是两个独立列表。

### 模式 D：补丁式修复 × 不引用已有 schema（事件 4）

```
硬编码列列表 → 直接嵌在 adapter 代码中 → schema 变化时不自动同步
```

**次数**：至少 2 起（daily_basic fields + expected_cols whitelist）
**应对**：优先引用 `core/schemas.get_table_schema()` 而非手写列列表。项目已有 schema 注册表。

### 模式 E：测试覆盖不到真正路径（事件 1, 3, 5）

- 事件 1：只测了 stocks 主路径，没测 futures/bonds
- 事件 3：mock 数据验证了数值但没验证列存在性
- 事件 5：mini_racer 探测测试是轻量级的，不能复现真实负载崩溃

**应对**：边界路径需要独立的回归测试。列存在性应该作为每个 adapter 方法的公共测试套件的一部分。

---

## 四、修复建议

### 短期（P0/P1）

| 问题 | 建议 | 难度 |
|------|------|------|
| end_date→date 重命名链 | 抽取 `_resolve_date_column()` helper，15 处调用行替换 | 低（纯重构，无行为变化） |
| money_flow 列的测试 | 加测试断言 `get_money_flow` 输出包含所有 `*_pct` 列 | 低 |
| get_daily_basic whitelist | 改为从 `get_table_schema("daily_basic")` 读取 | 中 |

### 长期（P2）

| 问题 | 建议 | 难度 |
|------|------|------|
| 重复代码检测 | 启用 ruff 的 `duplicate-code` 规则 | 低 |
| adapter 测试骨架 | 为每个公共方法做 最小回归测试（列存在性 + 非空 + 类型） | 中 |
| schema-driven adapter | out-of-the-box: adapter 方法从 schema 推断 fields/columns 需求 | 高 |
| 结构化错误处理 | 系统性消灭 `except Exception: return pd.DataFrame()` 反模式 | 高 |

---

## 附录：回归检索方法

- `git log --oneline --grep="regression" — analysis_v2/data/` → 2 个命中
- `git log --oneline -S "ann_date.*ex_date" — "*.py"` → 无命中（已修复或不存在）
- `git log --oneline --diff-filter=D — analysis_v2/data/tushare_adapter.py analysis_v2/data/akshare_adapter.py` → 无删除（0 commit 删过文件内容）
- 没有 `revert` 类型的 commit 命中

所有回归都是「修复引入 + 修复另一修复」的级联模式，没有被拖延超过一次提交的未修回归。
