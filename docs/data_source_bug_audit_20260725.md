# 数据源 BUG 审计报告

> 审计时间：2026-07-25
> 审计范围：`analysis_v2/data/` + `analysis_v2/data_download/`
> 审计聚焦：仅 tushare / akshare（其它 adapter 全部不可用或未实现，不在范围）
> 审计方法：grep + Read 抽样 + AST 统计 + 对照 AGENTS.md "Known Limitations" / "变更历史"
> Bug 总数：23（已修 1 / 严重 3 / 已知未修兜底 8 / 反模式系统性 2 / 路由/未实现 4 / 文档不同步 3 / 用户决定保留现状 6）
>
> **2026-07-29 复核更新**：上面这行"0 行代码已改"已过期。代码层复核确认
> 23 条中已有 12 条修复（T1/T2/T4/T5/A4/A5/R2/R3/R4/E2/E3/F1），本文档
> 底部"综合判断与修复优先级"表格中标"未修"的条目已不再准确，实际状态见
> `docs/plans/data_layer_workplan_20260729.md` §1.1（含逐条代码行号证据）。
> 该工作方案的 Phase 2 已进一步处理 A3/F2（异常分级）、R1（daemon 线程）、
> E1/R3/ADR 编号等剩余项，详情同样见该文档。

---

## 目录

- [统计性事实](#统计性事实)
- [Tushare Adapter BUG（T1-T7）](#tushare-adapter-bugt1-t7)
- [AKShare Adapter BUG（A1-A5）](#akshare-adapter-buga1-a5)
- [Router 共用 BUG（R1-R4）](#router-共用-bugr1-r4)
- [data_download 共用 BUG（F1-F4）](#data_download-共用-bugf1-f4)
- [event_live BUG（E1-E3）](#event_live-buge1-e3)
- [综合判断与修复优先级](#综合判断与修复优先级)
- [用户决策点](#用户决策点实施前需确认)
- [附：代码层验证清单](#附代码层验证清单)

---

## 统计性事实

通过 AST 解析统计 `except Exception` + `return pd.DataFrame()` 的反模式密度：

| 文件 | `except` handler | `return pd.DataFrame()` | `return None` | 风险 |
|---|---:|---:|---:|---|
| `data/tushare_adapter.py` | 119 | 221 | 1 | API 失败一律吞成空 DF，上游无法区分"没数据"vs"接口炸了" |
| `data/akshare_adapter.py` | 146 | 276 | 0 | 几乎每方法都吞异常，更严重 |
| `data/router.py` | 8 | 2 | 2 | 主路由层也吞异常 |
| `data_download/fetcher.py` | 75 | 1 | 2 | 同步管道 `logger.debug` 打发，质量门无法分辨 |

**结构性反模式**：解码路径全部"异常 → 空 DF"，使 `data sync daily` 失败时上游看到"空数据"而非"出错"。`QualityGate`、`data sync`、`FactorCache` 都无法分辨"该股今天确实没数据"vs"接口限频返空"，与 AGENTS.md "失败必须上报" 红线冲突。这是 Bug 23 之所以累积出 8.5M 缺行的根因。

**例外**：`fetcher.py:1195-1211` 已有 retryable 分级（`classify_error(e) is ErrorType.RETRYABLE`），属局部修补，并非系统性反模式统一改造。

---

## Tushare Adapter BUG（T1-T7）

### Bug T1 — `get_shareholder_data` 双重 rename 死代码（严重 / 未修）

**位置**：`analysis_v2/data/tushare_adapter.py:1157-1198`

**现状**：
```python
if "trade_date" in df.columns:
    df = df.rename(columns={"trade_date": "date", "holder_num": "shareholder_count"})
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date")
if "end_date" in df.columns:
    df = df.rename(columns={"end_date": "date"})
    if "ann_date" in df.columns:
        df = df.drop(columns=["ann_date"])
elif "ann_date" in df.columns:
    df = df.rename(columns={"ann_date": "date"})
if "date" in df.columns or "date" in df.index.names:
    df = df.rename(columns={"ann_date": "date", "holder_num": "shareholder_count"})  # ← 死代码
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date")
```

**问题**：
1. 第一个 if 已把 `holder_num→shareholder_count`、`trade_date→date`，外层 if 再次 rename 同名列已不存在
2. `ann_date` 已被上面 drop 或 rename，外层再 rename 也是死代码
3. 当 `trade_date` 缺失而 `ann_date` 存在的分支出现时，逻辑会走到错误路径，rename 可能命中空列
4. 外层 `if "date" in df.columns` 内又调一次 `set_index("date")`，与 line 1178 冲突

**修复建议**：合并成单次 col_map rename，去掉嵌套 if，去重 set_index。

**关联**：与 AGENTS.md Bug 6 同源（normalize_symbol method-not-function 已修，字段映射未修）。

---

### Bug T2 — `get_dividend_detail` 字段映射错位（严重 / 未修）

**位置**：`analysis_v2/data/tushare_adapter.py:3534-3567`

**现状**：
```python
col_map = {
    "ann_date": "ex_date",          # 公告日映射成除权日 — 错误
    "stk_div": "stock_div",
    "stk_bo_rate": "transfer_div",
    "stk_co_rate": "bonus_distribution",
    "div_proc": "div_describe",
    "cash_div": "cash_div",
}
df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
if "ts_code" in df.columns:
    df["symbol"] = df["ts_code"].apply(self._normalize_symbol)
if "ann_date" in df.columns and "ex_date" not in df.columns:
    df = df.rename(columns={"ann_date": "ex_date"})   # 再次把 ann_date 当 ex_date
```

**问题**：
- 公告日 (`ann_date`) 和除权除息日 (`ex_date`) 是不同日期
- tushare `pro.dividend` 实际返回列含 `ann_date`（公告日）、`ex_date`（除权日）、`div_proc` 等；这里把 `ann_date→ex_date` 等于把公告日当除权日
- 下游分红分析、复权因子计算若按 `ex_date` 计算前复权会算错
- line 3562 的兜底 if 再次错位 rename

**修复建议**：删除 col_map 中 `"ann_date": "ex_date"`，保留 ann_date 列原样或重命名为 `announce_date`；让真正的 `ex_date` 列保留。

**关联**：AGENTS.md Bug 6 仅修了同函数的 `normalize_symbol` 调用形式（unbound method bug），**字段错位未修**。

---

### Bug T3 — `get_pledge_detail` 接口 bug 拉全量兜底（已知 / 用户决定不动）

**位置**：`analysis_v2/data/tushare_adapter.py:3574-3583`

**现状**：
```python
# tushare pledge_detail 的 start_date/end_date 参数实际不限制 ann_date
# 范围（接口 bug，传 date 偶发返空）。直接拉全量 ts_code，再在前端按
# announce_date 过滤。
df = self._pro.pledge_detail(ts_code=ts_symbol)
```

**问题**：tushare `pledge_detail` 接口本身的 start_date/end_date 参数无效；当前采用"拉全量 + 前端按 announce_date 过滤"的兜底方案，每次拉全表慢且无意义。

**用户决定**：保留现状不动。

**理由**：注释已承认是 tushare 接口 bug；当前兜底方案是已知最佳。改成全量落本地需独立任务，且 tushare 接口 bug 仍在。

---

### Bug T4 — 多个事件型方法未实现但 router 已注册路由（已知 / 未修）

**位置**：
- `analysis_v2/data/tushare_adapter.py:3667-3681`
- `analysis_v2/data/router.py:291, 297`

**现状**：
```python
# tushare_adapter.py:3667-3681
def get_stock_hot_rank(self, date: str | None = None) -> pd.DataFrame:
    raise NotImplementedError
def get_stock_news(self, symbol: str, ...) -> pd.DataFrame:
    raise NotImplementedError

# router.py:291, 297
_METHOD_PRIORITY["get_stock_news"] = ["akshare", "tushare"]
_METHOD_PRIORITY["get_stock_hot_rank"] = ["akshare", "tushare"]
```

**问题**：
- tushare adapter 上有方法 stub 但 `raise NotImplementedError`
- router 把 tushare 排第二，每次主源失败后会再触发一次 tushare 的 NotImplementedError
- 但触发路径实际经过 `_try_single_source` 的 `except NotImplementedError: break`（router.py:1285-1287），**不会**继续到 fallback — 是死循环无效调用，不会白白等 timeout
- AutoDataSource 走 `__getattr__` 委托可以触发到这些 stub

**修复建议**：选项 a / b 二选一即可，**不要同时改**：
- 选项 a：从 `_METHOD_PRIORITY` 里把 tushare 移除（保留 R2 break 不动）
- 选项 b：实现真正的 tushare 调用（需 tushare 高积分 token 支持 `news` 接口）

---

### Bug T5 — `get_analyst_forecast` consensus 路径吞异常 + rename 重名冲突（已知 / 未修）

**位置**：`analysis_v2/data/tushare_adapter.py:1111-1155`

**现状**：
```python
try:
    df = self._pro.consensus(...)
    if df is not None and not df.empty:
        rename = {}
        if "trade_date" in df.columns:
            rename["trade_date"] = "date"
        if "end_date" in df.columns:
            df = df.rename(columns={"end_date": "date"})      # 已经 rename
            if "ann_date" in df.columns:
                df = df.drop(columns=["ann_date"])
        elif "ann_date" in df.columns:
            df = df.rename(columns={"ann_date": "date"})
        if "date" in df.columns or "date" in df.index.names:
            rename["ann_date"] = "date"                       # ← 还会再次 rename，与 line 1128 冲突
        if "end_date" in df.columns:
            rename["end_date"] = "report_date"
        df = df.rename(columns=rename)
        ...
except Exception:
    pass    # ← 静默吞所有 API 错误
msg = "Tushare get_analyst_forecast requires pro license for consensus API ..."
raise NotImplementedError(msg)
```

**问题**：
1. 内部 `except Exception: pass` 把限频/网络异常也吞成"无 consensus license"的 NotImplementedError
2. **更深 BUG**：line 1128 已把 `end_date→date`，line 1134 还会把 `ann_date→date`，导致 rename 字典里 `"ann_date": "date"` 与已有的 `date` 列重名冲突（pandas rename 会保留先到的）
3. rename 嵌套分支复杂（5 个 if/elif 嵌套）很容易早返，覆盖不全

**修复建议**：
- 把 `except Exception` 拆成两类：限频/网络 → 上抛或重试；license/permission → 才抛 NotImplementedError
- 简化内部 rename 嵌套分支，合并 col_map
- 修 line 1134 重名冲突

---

### Bug T6 — `_ensure_pro` 强改 tushare SDK 私有属性（已知 / 用户决定不动）

**位置**：`analysis_v2/data/tushare_adapter.py:39-55`

**现状**：
```python
self._pro._DataApi__http_url = "https://api.waditu.com/dataapi"
```

**问题**：
- 直接改 tushare SDK 的 name-mangled 私有属性 `_DataApi__http_url`
- tushare 升级版本后属性名变化会直接 `AttributeError`
- 注释承认是绕过 403 静默吞的兜底（部分网络出口只放行 https，http 会被静默吞成空 DF）

**用户决定**：保留现状不动（属于兜底改造范畴）。

---

### Bug T7 — Bug 23 残留：dv_ratio/dv_ttm ~10%/32% 永久 NaN（已知 / 用户决定不修）

**位置**：`data_cache/market_data/daily/stock_valuation/` 的 8.5M 新增行

**现状**：AGENTS.md 已记录：
- tushare `daily_basic` 对不派息/亏损股票返回 NaN 是接口下限，无法靠 backfill 再降
- 新增的 8.5M 行仅有 `dv_ratio / dv_ttm / symbol / date` 四列非空
- pe_ratio / pb_ratio / market_cap / pe_ttm 等仍 NaN
- 需 `data sync bulk --re-download` 重拉补全

**用户决定**：留给 `data sync bulk` 重拉，本次不动。

---

## AKShare Adapter BUG（A1-A5）

### Bug A1 — 模块全局 monkey-patch akshare 内部函数（已知 / 用户决定不动）

**位置**：`analysis_v2/data/akshare_adapter.py:17-33`

**现状**：
```python
import akshare as ak
_orig_stock_research_report_em = ak.stock_research_report_em

def _safe_stock_research_report_em(symbol: str = "000001") -> "pd.DataFrame":
    try:
        return _orig_stock_research_report_em(symbol=symbol)
    except (KeyError, IndexError) as _e:
        if "infoCode" in str(_e) or "index" in str(_e).lower():
            return pd.DataFrame()
        raise

ak.stock_research_report_em = _safe_stock_research_report_em
```

**问题**：
1. import 时全局替换 akshare 内部函数，副作用扩散到所有用户（不只是 adapter）
2. `symbol="000001"` 作为默认值，调用方没传 symbol 时会获到平安银行的研报数据
3. monkey-patch 跨进程时不可序列化，与 `call_akshare_in_subprocess` 冲突

**修复建议**：
- 把 patch 收敛到 adapter 内部的 wrapper 函数，不要写回 ak 模块
- 默认改为必传 symbol（去掉默认值）

**用户决定**：保留现状不动（属于兜底改造范畴）。

---

### Bug A2 — `socket.setdefaulttimeout` 全局副作用（已知 / 用户决定不动）

**位置**：`analysis_v2/data/akshare_adapter.py:79-86`

**现状**：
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

**问题**：
- context manager 内套 `yield` 后再恢复，但 yield 内若启动并发线程/进程，timeout 状态会被继承到子线程
- 恢复时机不确定（异常路径不一定走 finally）
- 多线程不安全：A 协程 yield 中，B 协程已 set 新 timeout，A finally 把 A 的 old（其实是 B 设的值）恢复

**用户决定**：保留现状不动（属于兜底改造范畴）。

---

### Bug A3 — `except Exception` 滥用 146 处（系统性反模式 / 未修）

**位置**：`analysis_v2/data/akshare_adapter.py` 全文

**统计数据**：
- `except` handler: 146
- `return pd.DataFrame()`: 276
- `return None`: 0

**问题**：几乎每个 getter 方法都吞 RuntimeError / KeyError / ImportError / JSON 解析错误 / 限频 403 → 当成"该股没数据"。下游 `data sync daily` 看到"空 DataFrame"以为该股当天确实没数据，不会重试。

**修复建议**：结构性反模式，需要拆 `except Exception` 为：
- 限频 / 网络 / retryable → 上抛或重试（带 logger.warning）
- 解析 / 数据格式 / 真的没数据 → 兜底返空 DF（带 logger.debug）

**风险**：大改，340 处全改会和 28 个测试 / AGENTS.md Bug 23 修复脚本冲突，可能把"确实没数据"改成"抛异常"破坏 fallback 链。

**用户决定**：保留现状不动（属于结构性反模式）。

---

### Bug A4 — `_probe_available` 网络探测 5s timeout 吞错（已知 / 未修）

**位置**：`analysis_v2/data/akshare_adapter.py:156-196`

**现状**：
```python
except Exception:
    self._probe_ok = False
```

**问题**：
- 探测时把超时/异常都吞成 `_probe_ok=False`，无错误日志
- 网络抖动会把"今天 akshare 不可用"假阳性，让 router 在所有方法上 fallback
- `_probe_last_time` 缓存导致 false 状态会持续到下次探测窗口
- **代码从未修过** — 上文标题写"修但脆弱"是错的，实际一直如此

**修复建议**：分级处理，超时仍记 `_probe_ok=False` 但 logger.warning；其它异常上抛。

---

### Bug A5 — `_estimate_start_date` 在交易日历为空时静默 fallback BDay（已知 / 未修）

**位置**：`analysis_v2/data/akshare_adapter.py:205-223`

**现状**：
```python
try:
    cal = self.get_trading_calendar(end_date=end_date)
    if len(cal) > 0:
        ...
except Exception as e:
    logger.debug("_estimate_start_date: calendar check failed: %s", e)
start_dt = pd.Timestamp(end_date) - pd.offsets.BDay(count * 2)
return start_dt.strftime("%Y-%m-%d")
```

**问题**：
- 注释承认 BDay 会忽略节假日，导致 count 估算偏差
- 下游拉取范围错位（节假日多的月份少拉几天）
- `get_trading_calendar` 失败时无告警直接 fallback
- debug 日志下游看不到，问题被埋

**修复建议**：fallback 时 logger.warning；同时校验返回的交易日数与预期 count 的差。

---

## Router 共用 BUG（R1-R4）

### Bug R1 — `_call_with_timeout` daemon 线程无法取消（已知 / 用户决定不动）

**位置**：`analysis_v2/data/router.py:1322-1348`

**现状**：
```python
t = threading.Thread(target=_wrapper, daemon=True)
t.start()
t.join(timeout=timeout)
if t.is_alive():
    logger.warning("... timed out ... could not be cancelled — thread still running")
    raise FutureTimeoutError(f"{source_name}.{method_name} timed out")
```

**问题**：
- 超时后子线程仍在跑，泄漏资源
- 底层 HTTP 请求不能中断，长时间挂起会累积连接池占用
- akshare EM 慢接口、tushare 限频接口都吃过这个亏
- daemon=True 不会阻止 interpreter 退出，但运行中泄漏仍真实

**修复建议**：
- 改用 `concurrent.futures.ThreadPoolExecutor` + future.cancel()
- 或在底层 HTTP call 上设置 timeout（更彻底，但需改 adapter）

**用户决定**：保留现状不动（属于结构性反模式）。

---

### Bug R2 — `NotImplementedError` 被当成普通错误处理（部分修）

**位置**：`analysis_v2/data/router.py:1285-1287`

**现状**：
```python
except NotImplementedError:
    if method_name == func_name:
        break    # 不 continue 到下一源
```

**问题**：
- 对内层 `_call_method_internal` 是 OK 的
- 但外层对 fallback 链中的 `NotImplementedError` 是 `break` 而非 `continue` 到下一源
- 看 Bug T4：tushare 不实现的方法会 break 而非 fallback akshare — 与 fallback 语义不一致

**修复建议**：把 `break` 改 `continue`，让 fallback 链继续到下一源。

**注意**：与 Bug T4 修复建议互斥 — 改一个即可（T4 选项 a 移除 tushare 不需要改 R2；T4 选项 b 实现方法后 R2 自然不需要改）。

---

### Bug R3 — 三张路由表注册表不同步（已知 / 未修）

**位置**：
- `analysis_v2/data/router.py:230-307` (`_METHOD_PRIORITY`)
- `analysis_v2/data/router.py:309-...` (`_METHOD_SOURCE_STRATEGY`)
- `analysis_v2/data/router.py:465-...` (`_ROUTER_CATEGORY`)

**问题**：
- `get_fund_portfolio` 在 `_METHOD_PRIORITY = ["tushare", "eastmoney"]`
- `get_block_trade` 仅在 `_ROUTER_CATEGORY` 注册（line 468），**`_METHOD_PRIORITY` 没有条目**
- `_get_sources_for_method` (line 782-797) 优先读 `_METHOD_SOURCE_STRATEGY`，fallback `_METHOD_PRIORITY`，最后 fallback `_priority[data_type]`
- 三张表 60+ 方法，每张要手对，遗漏无告警
- 单测断言三张表 key 一致性缺失

**修复建议**：单元测试断言三张表 key 集合语义一致（例如 `_METHOD_PRIORITY` 应为 `_ROUTER_CATEGORY` 的超集，或至少每张表的 key 都能在另一张表里找到）。

---

### Bug R4 — `get_call_auction` 血统不一致（已知）

**位置**：`analysis_v2/data/router.py:272`

**现状**：
```python
_METHOD_PRIORITY["get_call_auction"] = ["eastmoney", "tushare"]
```

**问题**：
- AGENTS.md "事件驱动 11 张表" 把 `call_auction` 列入"实时按需拉"
- router 把优先级给 eastmoney
- tushare adapter 实际有 `get_call_auction` 实现（line 309）
- 统一规划不一致：到底实时拉还是落本地、谁优先

**修复建议**：明确归属，写到 ADR。

---

## data_download 共用 BUG（F1-F4）

### Bug F1 — ~~`compute_index_valuation.py` import bug 阻塞 dry-run~~（**已修复**）

**位置**：`analysis_v2/data_download/compute_index_valuation.py`

**历史**：AGENTS.md 变更史 2026-07-09 第 8 条记录：
> `data sync daily --dry-run` 因 `compute_index_valuation.py` pre-existing import bug 跑不动，与本次改动无关

**实测验证（2026-07-25）**：
```bash
$ uv run analysis-v2 data sync daily --dry-run
=== Download Plan: daily ===
...
Total: 9 stages, 14 tables
(dry-run mode: no data was downloaded)
```

dry-run 完整跑出 9 个 stage、14 张表，正常退出，**已修复**。可能是后续重构连带修了 import，或当时的环境问题已不存在。

---

### Bug F2 — `fetcher.py` 75 处 `except Exception` 吞错，但已有 retryable 分级局部修补（系统性反模式 / 未修 / 描述修正）

**位置**：`analysis_v2/data_download/fetcher.py` 全文

**统计数据**：
- `except` handler: 75
- `return pd.DataFrame()`: 1
- `return None`: 2

**例外 — 已有 retryable 分级局部修补**：line 1195-1211
```python
except Exception as e:
    # 只重试瞬态错误（网络/限频）；解析类错误重试无意义
    retryable = classify_error(e) is ErrorType.RETRYABLE
    if retryable and attempt < _MAX_RETRIES:
        ...
        time.sleep(delay)
    else:
        failed_syms.append(sym)
        logger.debug("  %s: %s failed (%s, attempt %d): %s", ...)
        break
```

**问题**：
- retryable 分级**只在 `_fetch_and_store_*` 局部**实现，其它 70+ 处 except 仍是无差别 `logger.debug` + `continue`/`return None`
- 同步管道里把限频异常、网络异常、解析异常绝大部分仍 `logger.debug` 打发
- 导致 `data sync daily` 看似成功，实际只拉到一半数据
- 质量门触发 WARN 不阻断

**修复建议**：把 line 1195-1211 的 retryable 分级**推广到 fetcher 全文**，作为统一模式。

---

### Bug F3 — stock_valuation backfill 残留缺列（已知 / 用户决定不修）

**位置**：`data_cache/market_data/daily/stock_valuation/` 8.5M 新增行

**现状**：AGENTS.md Bug 23 记录：
- 8.5M 新增行仅有 `dv_ratio / dv_ttm / symbol / date` 四列非空
- `pe_ratio / pb_ratio / market_cap / pe_ttm` 等仍 NaN
- 需 `data sync bulk --re-download` 重拉补全

**用户决定**：留给 `data sync bulk` 重拉，本次不动。

---

### Bug F4 — `_DAILY_FALLBACKS` 不区分 retryable / fatal（已知 / 未修）

**位置**：`analysis_v2/data/akshare_adapter.py:519-535`

**现状**：
```python
for fallback in self._DAILY_FALLBACKS:
    try:
        df = fallback(self, symbol, sd, ed, adjust)
        if df is not None and not df.empty:
            ...
            return df.sort_index()
    except Exception as e:
        fn = fallback.__name__
        log_api_error(f"akshare {fn} for {symbol}", e, level="warning")
        continue   # 不区分 retryable / fatal，全部 continue

return pd.DataFrame()
```

**问题**：
- fallback 链中任一源 retryable 失败也不会重试
- 全部 continue 到下一源，可能错过最佳源

**修复建议**：retryable 异常重试当前源一次，再 continue；fatal 才直接 continue。

---

## event_live BUG（E1-E3）

### Bug E1 — 文档/代码不同步：12 表 vs 11 表（文档 / 未修）

**位置**：`analysis_v2/data/event_live.py:38-51`

**现状**：
```python
_TABLE_TO_METHOD: dict[str, str] = {
    "limit_up_pool": "get_limit_up_pool",
    "limit_down_pool": "get_limit_down_pool",
    "dragon_tiger": "get_dragon_tiger_list",
    "dragon_tiger_detail": "get_dragon_tiger_summary",
    "block_deal_summary": "get_block_deal_summary",
    "block_trade": "get_block_trade",
    "fund_portfolio": "get_fund_portfolio",
    "call_auction": "get_call_auction",
    "market_spot": "get_market_spot",
    "industry_daily": "get_industry_daily",
    "eco_calendar": "get_eco_calendar",
    "esg_rating": "get_esg_rating",          # ← 第 12 张
}
```

**问题**：
- AGENTS.md "事件驱动数据按需实时拉"章节说"11 张表"
- `list_event_tables()` 实际返回 12 张
- `do("fetch_event")` dispatch 也按 11 张暴露
- 用户从 `analysis-v2 data event --list` 看到 12 张但文档不准

**修复建议**：把 AGENTS.md 中"11 张表"统一改为"12 张表"，或确认 `esg_rating` 不应进 event_live。

---

### Bug E2 — `load_event_panel` 吞错为 None（已知 / 未修）

**位置**：`analysis_v2/data/event_live.py:161-162`

**现状**：
```python
except Exception:  # noqa: S110
    pass  # corrupt/missing file, skip silently
```

**问题**：
- 读 Parquet 出错直接 pass（外层 return None）
- 上游分不清"没缓存"vs"损坏的 Parquet"
- `# noqa: S110` 是显式压制 linter，故意吞错

**修复建议**：
- 区分 `FileNotFoundError`/`PermissionError` → 静默跳过
- 其它异常 → 上抛（损坏的 Parquet 不能静默）

---

### Bug E3 — `block_trade` 在 `_METHOD_PRIORITY` 缺条目（已知 / 未修）

**位置**：
- `analysis_v2/data/router.py:468` (`_ROUTER_CATEGORY` 已注册)
- `analysis_v2/data/router.py:230-307` (`_METHOD_PRIORITY` 未注册)

**现状**：
- AGENTS.md 2026-07-09 第 8 条：tushare_adapter.py 已新增 `get_block_trade(date)` 实现
- `_ROUTER_CATEGORY` 注册了 `get_block_trade` (line 468)
- 但 `_METHOD_PRIORITY` **没有** `get_block_trade` 条目
- AutoDataSource 走 `__getattr__` 委托时，`_get_sources_for_method` (router.py:782-797) 找不到 `_METHOD_PRIORITY` 条目，会 fallback 到 `_priority["trading_events"]`，可能不是预期源

**问题**：路由策略不完整，每次 `fetch_event("block_trade")` 走兜底而非显式 priority。

**修复建议**：往 `_METHOD_PRIORITY` 添加 `"get_block_trade": ["tushare", "akshare"]`。

---

## 综合判断与修复优先级

| 类别 | Tushare 计 | AKShare 计 | 共用计 | 总计 |
|---|---:|---:|---:|---:|
| 已修复 | 0 | 0 | 1（F1） | 1 |
| 严重（数据正确性错） | 2（T1, T2） | 0 | 1（E2） | 3 |
| 已知未修兜底 | 3（T5, T6, T7） | 3（A1, A2, A5） | 2（R1, F2） | 8 |
| 用户决定保留现状 | T3 | A1, A2 | R1 | 6 |
| 系统性反模式（不可单次修） | — | A3 | F2 | 2 |
| 路由/未实现/文档不同步 | T4 | 0 | R2-R4, E1, E3, F4 | 6 |

注：A4 在"已知未修兜底"计 1，状态从未修（原 audit 标"修但脆弱"是错的）。

### 推荐修复优先级

| 优先级 | Bug | 风险 | 工时 | 说明 |
|---|---|---|---|---|
| **P0** | T2 | 高（数据正确性） | 1h | dividend_detail ann_date↔ex_date 错位 |
| **P0** | T1 | 高（数据正确性 + 死代码） | 1h | shareholder_data 双重 rename 重构 |
| **P1** | T4 | 中（无效 fallback 调用） | 0.5h | 移除 router 中 tushare 不实现的方法（选项 a） |
| **P1** | E1 | 中（文档/代码不一致） | 0.5h | 11 表 vs 12 表文档同步 |
| **P1** | E3 | 中（路由策略不完整） | 0.2h | 补 `_METHOD_PRIORITY["get_block_trade"]` |
| **P2** | T5 | 中（错误信息误导 + rename 重名冲突） | 1h | get_analyst_forecast 异常分级 + rename 简化 |
| **P2** | R2 | 中（fallback 语义错） | 0.5h | NotImplementedError break→continue（**与 T4 选项 a 互斥**） |
| **P2** | A4, A5 | 低（探测假阳 + 静默 fallback） | 1h | 加 logger.warning |
| **P2** | E2 | 低（吞错为 None） | 0.5h | 分级 except |
| **P2** | F4 | 低（fallback 全 continue） | 1h | retryable 重试一次 |
| **P2** | F2 | 中（retryable 分级局部） | 2-3h | 推广 line 1195-1211 模式到全文 |
| **P3** | R3 | 低（注册表无校验） | 1h | 加单测断言三张表 key 一致 |
| **P3** | R4 | 低（规划归属不清） | 0.5h | 写 ADR 明确 |
| **P3** | A3, R1 | 高（结构性反模式） | 数天 | 340 处异常处理 + daemon thread 重构，**留独立 PR** |
| **不修** | T3 | 用户保留现状 | — | tushare 接口 bug 兜底 |
| **不修** | T6 | 用户保留现状 | — | _DataApi__http_url 兜底 |
| **不修** | T7, F3 | 留给 data sync bulk | — | dv_ratio / pe / pb NaN 残留 |
| **不修** | A1, A2 | 用户保留现状 | — | 全局 monkey-patch / socket 兜底 |
| **已修复** | F1 | — | — | dry-run 已可正常跑通（2026-07-25 实测） |

---

## 用户决策点（实施前需确认）

### 决策 1：修复范围

**「全部修复」的边界**（2026-07-25 用户决定写入文档，待用户最终检查）：

| 范围 | 内容 | 工时 |
|---|---|---|
| **P0 数据正确性** | T1（shareholder_data 双重 rename）+ T2（dividend_detail ann_date↔ex_date）+ E2（load_event_panel 吞错分级） | 2.5h |
| **P1 路由/文档** | T4 选项 a（从 _METHOD_PRIORITY 移除 tushare 不实现的 get_stock_hot_rank/get_stock_news）+ E1（AGENTS.md 11 表→12 表）+ E3（补 _METHOD_PRIORITY["get_block_trade"]） | 1.2h |
| **P2 异常分级 + 中低风险** | T5（analyst_forecast rename 重名冲突 + 异常分级）+ R2（NotImplementedError break→continue，**与 T4 选项 a 互斥**，T4 选了 a 后 R2 可不动或一并改）+ A4+A5（加 logger.warning）+ F4（fallback retryable 重试一次） | 4h |
| **P3 fetcher 推广 + 注册表一致性** | F2（推广 line 1195-1211 retryable 分级到 fetcher 全文）+ R3（加单测断言三张表 key 一致）+ R4（写 ADR 明确 call_auction 归属） | 3.5-4h |

**不在本次范围（用户已决定保留现状）**：
- T3 pledge_detail 拉全量（tushare 接口 bug，兜底已合理）
- T6 _DataApi__http_url 兜底（SDK 私有属性改写）
- T7 / F3 dv_ratio / pe / pb NaN 残留（留给 data sync bulk 重拉）
- A1 全局 monkey-patch（收敛到 adapter wrapper 属兜底改造）
- A2 socket.setdefaulttimeout 全局副作用（兜底改造）
- A3 akshare 全文 146 处 except（结构性反模式，需独立 PR）
- R1 daemon thread 无法取消（结构性反模式，需独立 PR）

**已修复**：F1（dry-run 实测可跑通，2026-07-25）

**估算总工时**：P0+P1+P2+P3 ≈ **11-12h**，预计 1-1.5 天

### 决策 2：Bug T3（get_pledge_detail）处理方式

- [x] **不动，保留现状**（已决定）
- [ ] 改成全量拉后落本地再过滤
- [ ] 把 start_date/end_date 改回传给 tushare，注释标注"不可靠"

### 决策 3：Bug T7 / F3（dv_ratio / pe / pb NaN 残留）

- [x] **不修，留给 data sync bulk**（已决定）
- [ ] 顺手修（只调代码，不重拉数据）

### 决策 4：结构性反模式（A3 + R1 + fetcher 全文）

- [ ] 本次一并修（高风险，需配套测试）
- [x] **本次不修，留独立 PR**（隐含决定）

### 决策 5：兜底改造（T6 + A1 + A2）

- [ ] 修（_DataApi__http_url / monkey-patch / setdefaulttimeout 重构）
- [x] **不修**（已决定）

### 决策 6：tushare 接口 bug 数量登记

- 当前 audit 给出"3 个 tushare 接口 bug"已绕过：pledge_detail (T3), daily_basic dv_ratio NaN (T7), consensus license required (T5)
- 是否在 AGENTS.md "Known Limitations" 章节统一登记这些"上游 bug 已绕过"清单？

---

## 附：代码层验证清单

每个 BUG 都回到代码定位验证：

| Bug | 文档行号 | 实际行号 | 是否仍存在 | 状态修正 |
|---|---|---|---|---|
| T1 | 1139-1177 | **1157-1198** | ✅ 存在 | 行号修正 |
| T2 | 3531-3545 | **3534-3567** | ✅ 存在 | 行号修正 |
| T3 | 3562-3565 | **3574-3583** | ✅ 存在 | 行号修正 |
| T4 | 3649, 3663 | **3667-3681** | ✅ 存在 | 行号修正 + 补充 R2 关联 |
| T5 | 1101-1137 | **1111-1155** | ✅ 存在 | 行号修正 + 补充 line 1134 rename 重名冲突 |
| T6 | 50-53 | **39-55** | ✅ 存在 | 行号修正 |
| T7 | — | — | ✅ 存在（数据层） | — |
| A1 | 21-33 | **17-33** | ✅ 存在 | 行号修正 |
| A2 | 79-86 | **79-86** | ✅ 存在 | — |
| A3 | 全文 | 全文 | ✅ 存在 | — |
| A4 | 160-196 | **156-196** | ✅ 存在 | 行号修正 + 状态从未修 |
| A5 | 205-223 | **205-223** | ✅ 存在 | — |
| R1 | 1322-1339 | **1322-1348** | ✅ 存在 | 行号修正 |
| R2 | 1285-1287 | **1285-1287** | ✅ 存在 | — |
| R3 | 230-307 | **230-307 + 309-… + 465-…** | ✅ 存在 | 补充三张表 |
| R4 | 272 | **272** | ✅ 存在 | — |
| F1 | — | — | ❌ **已修复**（dry-run 实测可跑通 9 stage/14 表） | 改成已修复 |
| F2 | 全文 | 全文 + **1195-1211** | ⚠️ 存在但已有局部 retryable 分级 | 描述修正 |
| F3 | — | — | ✅ 存在（数据层） | — |
| F4 | 519-532 | **519-535** | ✅ 存在 | 行号修正 |
| E1 | 38-51 | **38-51** | ✅ 存在 | — |
| E2 | 161 | **161-162** | ✅ 存在 | 行号修正 |
| E3 | — | **router.py:468 + _METHOD_PRIORITY 缺条目** | ✅ 存在 | 状态从未修 |

---

## 变更历史

- **2026-07-25 v2** 全部 BUG 代码层验证；修正行号、状态、F1 已修、F2 已有局部 retryable 分级、A4/E3 状态从未修、T4 与 R2 互斥说明、决策 1 方案 A 缩到 2 个 BUG
- **2026-07-25 v1** 初版审计，21 个 BUG，0 行代码已改
