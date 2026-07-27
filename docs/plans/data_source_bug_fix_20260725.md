# 数据源 Bug 修复方案（基于 audit 20260725）

> 关联审计：`docs/data_source_bug_audit_20260725.md`
> 范围：23 个 bug → 实际修复 13 个（B 阶段 4 个 + C 阶段 9 个），其余 10 个按用户既有决定保留现状或独立 PR。
> 总工时估算：~12-14h（1.5 个工作日）
> 状态：**方案待用户确认；任何代码改动开工前需先批准 A 阶段红线**

---

## 0. 修复范围矩阵

| 阶段 | Bug | 类型 | 工时 | 风险 |
|---|---|---|---|---|
| **A. 前置验证** | — | dry-run + 基线测试 | 0.5h | 必须先做 |
| **B. P0 数据正确性** | T2 / T1 / E2 | 真 bug | 3h | 高 |
| **C. P1 路由 + 文档** | T4 / E3 / E1 / R2 | 路由漏写 + 文档 | 1.5h | 中 |
| **D. P2 异常分级** | T5 / A4 / A5 / F4 | 中低风险 | 3.5h | 中 |
| **E. P3 fetcher 推广 + 一致性** | F2 / R3 / R4 | 改进项 | 4h | 低 |
| **不修** | T3 / T6 / T7 / A1 / A2 / A3 / R1 / F3 | 用户已决定兜底 / 独立 PR | — | — |
| **已修** | F1 | 已验证 | — | — |

---

## A. 前置验证（必须先做，0.5h）

修复前必跑，确认基线绿，否则改完无法归因失败。

```bash
# A1. dry-run 仍可跑通（F1 已修，确认未退化）
uv run analysis-v2 data sync daily --dry-run

# A2. data 相关测试基线
uv run pytest tests/test_data_quality_fixes.py -v --no-cov
uv run pytest tests/test_factor_cache_extended.py -v --no-cov

# A3. dividend_detail 当前 schema 状态快照（修复前对照）
uv run python3 -c "
import pandas as pd
from pathlib import Path
root = Path('data_cache/market_data/event/dividend_detail')
parts = list(root.glob('ex_date=*/data.parquet'))
bad = [p.parent.name for p in parts[:200] if 'ann_date' in pd.read_parquet(p).columns]
print(f'samples={len(parts)}, partitions_still_with_ann_date={len(bad)}')
print('first_few:', bad[:5])
"
```

**A 阶段输出**：基线测试 PASS 数 + dividend_detail 当前 schema 一致性快照。如果 A3 还能看到 `ann_date` 列，说明有分区尚未跑过 normalize，需要在 B 阶段前先补跑迁移脚本。

---

## B. P0 数据正确性（3h）

### B1. Bug T2 — `get_dividend_detail` ann_date↔ex_date 错位

**这是最高优先级，因为已经在 dividend_detail 实仓里污染过分区**（2026-07-04 质量门日志 `missing cols: ['ex_date']` 多达数千行）。虽然 `scripts/migrate/normalize_dividend_detail.py` 后续用 `div_listdate` 把历史分区洗成了 9 列规范 schema，但**代码 bug 没修**，下次 `data sync bulk --re-download` 会重新写入错的 `ex_date`，再触发 normalize 又得跑一遍。

**改文件**：`analysis_v2/data/tushare_adapter.py:3544-3577`

**代码 diff**（伪）：
```python
# 现状：把 ann_date 当 ex_date，第二次 if 还会重复 rename
col_map = {
    "ann_date": "ex_date",          # ← 删
    "stk_div": "stock_div",
    "stk_bo_rate": "transfer_div",
    "stk_co_rate": "bonus_distribution",
    "div_proc": "div_describe",
    "cash_div": "cash_div",
}
df = df.rename(columns={...})
if "ann_date" in df.columns and "ex_date" not in df.columns:
    df = df.rename(columns={"ann_date": "ex_date"})  # ← 删

# 改成：
col_map = {
    "stk_div": "stock_div",
    "stk_bo_rate": "transfer_div",
    "stk_co_rate": "bonus_distribution",
    "div_proc": "div_describe",
    "cash_div": "cash_div",
    # ann_date 保留为 announce_date（不映射为 ex_date）
    "ann_date": "announce_date",
}
df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
# ex_date 列原样保留（tushare pro.dividend 真的会返回 ex_date 列）
# 没有兜底 rename。schema 不收 announce_date，下游 normalizer 自动丢多余列。
```

**配套**：
- 修改后跑迁移脚本[^mig] 的 dry-run 模式，确认对新拉取的分区不再做无意义重写
- 在 `tests/test_data_quality_fixes.py` 新增用例：mock tushare `pro.dividend` 返回包含 `ann_date` + `ex_date` 两列的 DF，断言 adapter 输出的 `ex_date` 列 = tushare 原始 `ex_date` 列（不是 ann_date）

**风险**：announce_date 信息丢失（schema 也没收这列）。如果未来需要公告日，要么扩 schema，要么单独存 `dividend_announce.parquet`。本次不扩，按 audit 决定保留schema 9 列。

[^mig]: `scripts/migrate/normalize_dividend_detail.py` 已运行过一次（pyproject.toml 已注册），历史分区已是 9 列规范形态。代码修完后再次 `data sync bulk --re-download` 才能避免再次污染。

---

### B2. Bug T1 — `get_shareholder_data` 双重 rename 死代码

**改文件**：`analysis_v2/data/tushare_adapter.py:1157-1198`

**改法**：合并成单 col_map + 单次 set_index。去掉外层 line 1185-1193 的死代码块。

```python
# 改后骨架
df = self._pro.stk_holdernumber(ts_code=ts_symbol, start_date=..., end_date=...)
if df is None or df.empty:
    return pd.DataFrame()

# tushare stk_holdernumber 实际返回 trade_date + holder_num；end_date 在 ann_date 路径上不存在
col_map = {
    "trade_date": "date",
    "holder_num": "shareholder_count",
}
df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
# ann_date 路径（如果出现）单独处理：保留为 announce_date，不与 date 混
if "ann_date" in df.columns and "date" not in df.columns:
    df = df.rename(columns={"ann_date": "date"})
elif "ann_date" in df.columns:
    df = df.drop(columns=["ann_date"], errors="ignore")

df["date"] = pd.to_datetime(df["date"])
df = df.set_index("date")
df.index = pd.DatetimeIndex(df.index)
return df.sort_index()
```

**测试**：`tests/test_data_quality_fixes.py` 新增用例：mock 返回 `trade_date + holder_num`，断言输出含 `shareholder_count` 列且 index 是 date。

---

### B3. Bug E2 — `load_event_panel` 吞错为 None

**改文件**：`analysis_v2/data/event_live.py:113-170`（聚焦 161-162）

```python
# 现状
except Exception:  # noqa: S110
    pass  # corrupt/missing file, skip silently

# 改成
except FileNotFoundError:
    continue  # 该日期无缓存，正常跳过
except PermissionError as e:
    logger.warning("load_event_panel: permission denied for %s: %s", fpath, e)
    continue
except Exception as e:
    # corrupt parquet — 上抛，不能静默；上游可决定 try/except 跳过
    raise RuntimeError(f"corrupt parquet: {fpath}") from e
```

**风险**：上游调用者（factors/defense_event、signals/smart_money、timing_engine 等）当前依赖"坏分区跳过、继续读下一个"。改后会抛 `RuntimeError`。需要 **B3 配套**：grep 所有 `load_event_panel` 调用者，逐处加 `try/except RuntimeError → logger.error + continue`，避免破坏 fallback 链。

---

## C. P1 路由 + 文档（1.5h）

### C1. Bug T4 + R2 — router 移除 tushare 不实现的方法 + 修 fallback 语义

**互斥说明**：audit 说"T4 选项 a 移除 tushare 后 R2 不需要改"——只在 T4 不留任何 stub 时成立。本方案选 **T4 选项 a**：从 `_METHOD_PRIORITY` 移除 tushare（保留 akshare 单源）。R2 仍单独修，因为 routes 里可能还有其它源在未来出现类似情况，break 应统一改 continue（防御性）。

**改文件**：`analysis_v2/data/router.py:291, 297, 1285-1287`

```python
# C1a. _METHOD_PRIORITY: 移除 tushare（其方法未实现）
"get_stock_news": ["akshare"],          # 现状 ["akshare", "tushare"]
"get_stock_hot_rank": ["akshare"],      # 现状 ["akshare", "tushare"]

# C1b. R2: NotImplementedError break → continue
except NotImplementedError:
    if method_name == func_name:
        continue   # 不再 break；让 _try_single_source 试下一个源
```

**测试**：
- `tests/test_router_fallback.py`（新建）：mock tushare get_stock_hot_rank raise NotImplementedError，akshare 返回非空 DF，断言 router 走到 akshare 不再返回空
- 既有测试全过

---

### C2. Bug E3 — `_METHOD_PRIORITY` 补 `get_block_trade`

**改文件**：`analysis_v2/data/router.py:230-307`

```python
# 在 _METHOD_PRIORITY 加（位置无关）
"get_block_trade": ["tushare"],
```

**理由**：tushare_adapter 已实现 `get_block_trade`（line 3179），eastmoney/akshare 都没有此方法；当前 fallback 到 `_priority["trading_events"]=["eastmoney"]`，每次都白调一次 eastmoney 才回退。

**测试**：`fetch_event("block_trade", date="2026-07-08")` 期望非空（需 tushare token 配置）。

---

### C3. Bug E1 — AGENTS.md 文档同步 12 张表

**改文件**：`AGENTS.md`

```diff
> **核心约定**：以下 11 类事件型数据**默认不再每日同步到本地缓存**...
+ 下述 12 类事件型数据...
  ...
- print(list_event_tables())                            # 11 张表
+ print(list_event_tables())                            # 12 张表
  ...
- **新增 `analysis_v2/data/event_live.py`**：...封装 10 类事件表的实时拉取
+ **新增 `analysis_v2/data/event_live.py`**：...封装 12 类事件表的实时拉取（block_trade 已补实现）
```

同时把变更历史里"`block_trade AutoDataSource 当前未暴露，标 NotImplementedError`"补一条更新备注。

**验证**：`uv run python3 -c "from analysis_v2.data.event_live import supported_tables; print(len(supported_tables()))"` 应输出 12。

---

## D. P2 异常分级（3.5h）

### D1. Bug T5 — `get_analyst_forecast` rename 重名冲突 + 异常分级

**改文件**：`analysis_v2/data/tushare_adapter.py:1111-1155`

```python
def get_analyst_forecast(self, symbol, start_date=None, end_date=None):
    try:
        self._ensure_pro()
        ts_symbol = self._normalize_symbol(symbol)
        norm_start = self._normalize_date(start_date) if start_date else None
        norm_end = self._normalize_date(end_date) if end_date else None
        try:
            df = self._pro.consensus(ts_code=ts_symbol, start_date=norm_start, end_date=norm_end)
        except Exception as e:
            # 分级：限频/网络 → 上抛；license/permission → NotImplementedError
            err = classify_error(e)
            if err is ErrorType.RETRYABLE:
                raise   # 让 router 重试
            # 进 RUNTIME_ERROR 时不抛 NotImplementedError
            raise RuntimeError(f"tushare consensus API failed for {symbol}: {e}") from e

        if df is None or df.empty:
            raise NotImplementedError("Tushare consensus returned empty; license likely missing")

        # 改 rename：单次 col_map，去掉嵌套 if 重名
        col_map = {}
        if "trade_date" in df.columns:
            col_map["trade_date"] = "date"
        if "end_date" in df.columns:
            col_map["end_date"] = "report_date"  # 直接定名，不再先改 date 再改 report_date
        if "ann_date" in df.columns:
            col_map["ann_date"] = "announce_date"  # 保留语义，不争夺 date 列
        # date 优先级：trade_date > ann_date > 其它
        if "trade_date" not in df.columns and "ann_date" in df.columns:
            col_map["ann_date"] = "date"
            # 同时不能又改 announce_date，二选一
        df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
            df = df.set_index("date")
            df.index = pd.DatetimeIndex(df.index)
        return df.sort_index()
    except NotImplementedError:
        raise
    except Exception as e:
        logger.error(f"get_analyst_forecast for {symbol}: {e}")
        return pd.DataFrame()
```

**测试**：
- mock `pro.consensus` 抛 tushare pro license 错误 → 断言 NotImplementedError
- mock `pro.consensus` 抛 TimeoutError → 断言 RuntimeError 不被吞
- mock `pro.consensus` 返回包含 `end_date + ann_date + trade_date` 三列 → 断言输出列名不冲突

---

### D2. Bug A4 — `_probe_available` 探测吞错无日志

**改文件**：`analysis_v2/data/akshare_adapter.py:166-196`

```python
# 内层每个 url 的 except 改为
except Exception as e:
    # 网络抖动 → 假阳性，需要可见
    logger.debug("akshare probe %s failed: %s", url, e)
    continue
# 外层 except Exception 改为
except Exception as e:
    logger.warning("akshare _probe_available fatal: %s", e)
    self._probe_ok = False
```

---

### D3. Bug A5 — `_estimate_start_date` 静默 fallback

**改文件**：`analysis_v2/data/akshare_adapter.py:212-223`

```python
except Exception as e:
    logger.warning("_estimate_start_date: calendar check failed, fallback to BDay: %s", e)
start_dt = pd.Timestamp(end_date) - pd.offsets.BDay(count * 2)
return start_dt.strftime("%Y-%m-%d")
```

`logger.debug` → `logger.warning`，让 `data sync` 能看到。

---

### D4. Bug F4 — `_DAILY_FALLBACKS` 全 continue 不区分 retryable

**改文件**：`analysis_v2/data/akshare_adapter.py:519-535`

```python
from ._error import classify_error, ErrorType   # 已 import

for fallback in self._DAILY_FALLBACKS:
    try:
        df = fallback(self, symbol, sd, ed, adjust)
        ...
        return df.sort_index()
    except Exception as e:
        fn = fallback.__name__
        err = classify_error(e)
        if err is ErrorType.RETRYABLE and retries < 1:   # 当前源重试一次
            log_api_error(f"akshare {fn} for {symbol} (retryable)", e, level="warning")
            try:
                df = fallback(self, symbol, sd, ed, adjust)
                if df is not None and not df.empty:
                    return df.sort_index()
            except Exception as e2:
                log_api_error(f"akshare {fn} retry failed for {symbol}", e2, level="warning")
                continue
        else:
            log_api_error(f"akshare {fn} for {symbol}", e, level="warning")
            continue
return pd.DataFrame()
```

注意：本函数已有 `_error.py` 工具；本方案只是把它真正用起来，没有引入新依赖。

---

## E. P3 fetcher 推广 + 注册表一致性（4h）

### E1. Bug F2 — 推广 retryable 分级到 fetcher 全文

**改文件**：`analysis_v2/data_download/fetcher.py` 全文 70+ 处 except

**策略**：分两步
1. 先做 grep audit：列出 `_fetch_and_store_*` 之外的 70 余处 except 块
2. 改造原则：
   - 解析路径（normalize/validate）→ 失败上抛（让 quality_gate 拦截）
   - 拉取 path（fetch_fn 调用）→ 全部复用 `classify_error(e) is ErrorType.RETRYABLE` 模式
   - 单 symbol 失败不阻塞整批 → put failed_syms，最后 logger.warning 汇总（已有 1195-1211 范式）

**风险**：高，需配套 28 个测试全过 + data sync daily dry-run + 一次小范围真跑（拉 5 个 symbol 5 天）验证。

**测试**：
- 新增 `tests/test_fetcher_error_handling.py`：mock `fetch_fn` 抛 TimeoutError → 断言重试 3 次后失败、`failed_syms` 有该 symbol
- mock `fetch_fn` 抛 ValueError（解析错）→ 断言不重试直接 break

---

### E2. Bug R3 — 三张路由表一致性单测

**改文件**：`tests/test_router_consistency.py`（新建）

```python
def test_method_priority_is_superset_of_router_category():
    """_METHOD_PRIORITY 应包含 _ROUTER_CATEGORY 的全部 key。"""
    mp = set(_METHOD_PRIORITY.keys())
    rc = set(_ROUTER_CATEGORY.keys())
    missing = rc - mp
    assert not missing, f"_METHOD_PRIORITY 缺条目: {sorted(missing)}"

def test_source_strategy_subset_of_priority():
    """_METHOD_SOURCE_STRATEGY 的 key 应是 _METHOD_PRIORITY 的子集。"""
    mp = set(_METHOD_PRIORITY.keys())
    ss = set(_METHOD_SOURCE_STRATEGY.keys())
    extra = ss - mp
    assert not extra, f"_METHOD_SOURCE_STRATEGY 多余: {sorted(extra)}"
```

**首次跑**预期失败（E3 中 `get_block_trade` 缺条目就是落点之一）；先 fix E3 让它过。

---

### E3. Bug R4 — `get_call_auction` 归属写 ADR

**改文件**：`docs/adr/0006-call-auction-routing.md`（新建）

内容写明：
- `call_auction` 已列入"事件驱动 11 类按需实时拉"（AGENTS.md），但同时 router 优先级给 eastmoney
- tushare adapter 实际有 `get_call_auction` 实现
- 决策：保持按需实时拉，不进 daily sync；router 优先级 `["eastmoney", "tushare"]` 保留作 failover

ADR 留作后续 P3 工作不打断当前 PR。

---

## F. 不修条目（明确登记理由）

| Bug | 不修理由 | 责任人决定日 |
|---|---|---|
| T3 | tushare `pledge_detail` 接口 start/end_date 参数无效，前端过滤兜底已最佳 | 2026-07-25 |
| T6 | `_DataApi__http_url` 强改 SDK 私有属性；升级风险已知但当前兜底必需 | 2026-07-25 |
| T7 / F3 | dv_ratio / pe / pb NaN 残留，留给 `data sync bulk --re-download` | 2026-07-25 |
| A1 / A2 | 全局 monkey-patch + socket timeout 全局副作用；属结构性兜底，独立 PR | 2026-07-25 |
| A3 | akshare 全文 146 处 except；结构性反模式独立 PR | 2026-07-25 |
| R1 | daemon thread 无法取消；改 ThreadPoolExecutor/cancel 涉及并发模型重构 | 2026-07-25 |
| F1 | 已修复（dry-run 实测通过） | 2026-07-25 |

---

## G. 提交计划（建议两个 PR）

### PR-1：B + C 阶段（数据正确性 + 路由文档，~4.5h）

**分支策略**：按 AGENTS.md 禁分支规范，全部直接提交到 main。

**Commit 序列**：
1. `fix(tushare): dividend_detail ann_date↔ex_date rename错位 (Bug T2)` — tushare_adapter + test
2. `fix(tushare): shareholder_data 双重 rename 死代码 (Bug T1)` — tushare_adapter + test
3. `fix(event_live): load_event_panel 区分 FileNotFoundError vs corrupt parquet (Bug E2)` — event_live + 调用者配套
4. `fix(router): 移除 tushare 未实现方法的 priority + NotImplementedError break→continue (Bug T4+R2)` — router + test
5. `fix(router): _METHOD_PRIORITY 补 get_block_trade (Bug E3)` — router + test
6. `docs(AGENTS): 11 张表 → 12 张表 + esg_rating + block_trade 补实现 (Bug E1)` — AGENTS.md

**验证清单**：
- [ ] `uv run pytest tests/test_data_quality_fixes.py tests/test_router_fallback.py -v`
- [ ] `uv run pytest tests/test_factor_cache_extended.py -v`
- [ ] `uv run analysis-v2 data sync daily --dry-run` 跑通 9 stage
- [ ] `uv run ruff check . && ruff format --check .`
- [ ] `uv run mypy analysis_v2/data/`
- [ ] dividend_detail 抽 5 个分区 schema 9 列保持
- [ ] `analysis-v2 data event block_trade --date 2026-07-08 --json`（需 tushare token）非空

---

### PR-2：D + E 阶段（异常分级 + 一致性，~7.5h）

**Commit 序列**：
1. `fix(tushare): analyst_forecast rename 重名 + 异常分级 (Bug T5)`
2. `fix(akshare): _probe_available 加 logger.debug/warning (Bug A4)`
3. `fix(akshare): _estimate_start_date debug→warning (Bug A5)`
4. `fix(akshare): _DAILY_FALLBACKS retryable 重试一次 (Bug F4)`
5. `refactor(fetcher): retryable 分级推广到全文 70+ except (Bug F2)`
6. `test(router): 三张路由表 key 一致性 (Bug R3)`
7. `docs(adr): 0006 call_auction 路由归属 (Bug R4)`

**验证清单**：
- [ ] `uv run pytest tests/test_data_quality_fixes.py tests/test_router_consistency.py tests/test_fetcher_error_handling.py -v`
- [ ] `uv run pytest -v -m "not slow"` 全过
- [ ] 跑 `analysis-v2 data sync daily`（小范围 5 symbol 5 day smoke）确认无回归

---

## H. 风险与回滚

### H1. T2 修复后旧数据是否需要回填？

**不需要**。`scripts/migrate/normalize_dividend_detail.py` 已用 `div_listdate` 把历史分区洗成 9 列规范 schema，且幂等（已是 9 列的分区 skip）。代码 bug 修了之后：
- 旧分区不动（9 列已规范）
- 新分区直接由修复后的 adapter 写入正确的 `ex_date` 列
- 仅当未来 `data sync bulk --re-download` 触发 re-fetch 时才走新代码

### H2. E2 上抛 RuntimeError 会不会破坏 fallback 链？

会，所以 B3 必须配套改动**所有 `load_event_panel` 调用者**。grep:
```bash
rg -n "load_event_panel" analysis_v2/ | grep -v event_live.py
```
预计 ≤10 处，逐处加 `try: ... except RuntimeError as e: logger.error(...); continue`。

### H3. R2 改 break→continue 会不会触发原本被压住的潜在异常？

会，这正是修复目的之一。但要 watch：
- 旧行为：tushare raise NotImplementedError → break → 该源全失败
- 新行为：tushare raise NotImplementedError → continue → 尝试 akshare

新增 fallback 调用如果 akshare 也未实现，会自然失败，不会比原来更坏。但需 mock 测试覆盖。

### H4. 回滚方案

任一 commit 隔离失败 → `git revert <sha>` 即可。B / C 阶段 6 个 commit 互相独立，单 commit revert 不影响其它。D / E 阶段 commit 7 互相独立。F2 改 fetcher 全文面广，单独 revert。

---

## I. 工时与排期

| 阶段 | 子项 | 工时（最乐观） | 工时（含测试 + 自检） |
|---|---|---|---|
| A | dry-run + 基线 | 0.3h | 0.5h |
| B | T2+T1+E2 | 1.5h | 3h |
| C | T4+R2+E3+E1 | 0.7h | 1.5h |
| D | T5+A4+A5+F4 | 1.5h | 3.5h |
| E | F2+R3+R4 | 2h | 4h |
| **合计** | | **6h** | **12.5h** |

排期建议：周一 PR-1（4.5h），周二 PR-2（7.5h）。每个 PR 完成后人工 smoke 拉 5 symbol 5 day 验证。

---

## J. 用户决策点（开工前需确认）

1. ✅ / ❌ 是否同意 B + C + D + E 全做（13 个）？
2. ✅ / ❌ 是否同意 PR-1 / PR-2 两段式提交？
3. ✅ / ❌ E2 上抛 RuntimeError 后配套改 10 处调用方是否本次内一并做？
4. ✅ / ❌ T2 修复后是否需要再跑一次 `normalize_dividend_detail.py`（幂等，现实风险 0；但确认下）？
5. ✅ / ❌ ADR-0006 R4 是否本次写？还是 R3 跑通后单独写？

如 1-3 全 ✅ 即可开工 A 阶段。
