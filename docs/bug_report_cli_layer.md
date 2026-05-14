# CLI 命令层 & Pipeline 层 BUG 报告

**检查时间**: 2026-05-14 (第5轮终版)  
**Agent**: Agent 9 (CLI 命令层)  
**审查轮次**: 5轮（常规3轮 + 并发10子agent 2轮）  
**负责模块**: `analysis_v2/cli_commands/` (6,983行) + `analysis_v2/pipeline/` (2,105行) + `analysis_v2/cli.py` (85行)  
**合计**: 19 文件, 9,173 行  
**发现 BUG**: 49 个

---

## P0 — 致命错误（必须立即修复）

### BUG-1: Backfill 因子数据损坏
**文件**: `cli_commands/data.py:1054-1057`  
**类型**: 数据损坏

```python
for col in missing_cols:
    if col in baseline_df.columns:
        df[col] = baseline_df[col]  # ← 不同日期的数据按位置不对齐赋值！
```

**问题**: `_cmd_backfill_internal` 将 `baseline_df`（如2026-04-01）的完整因子面板按**位置对齐**赋值给当前日期（如2026-03-15）的 df。两天股票数量/顺序不同时，股票 A 的因子值被写入股票 B 的行。数据损坏不可逆。

**修复**: 按 symbol 对齐后赋值。

---

### BUG-2: Background 模式 `--json` 触发 AttributeError 崩溃
**文件**: `cli_commands/research.py:1123→1657`  
**类型**: 运行时崩溃

```python
kwargs = {"json_output": getattr(args, "json", False)}   # key = json_output
# ...
if args.json:   # ← background 重建的 Namespace 无此属性！
```

**问题**: kwargs 使用 `"json_output"` 但内部代码访问 `args.json`。Background 模式 AttributeError。

---

### BUG-21: viz.py parquet + equity-curve 解包 ValueError
**文件**: `cli_commands/viz.py:85→102-104`  
**类型**: 运行时崩溃

```python
data = pd.read_parquet(args.input)        # DataFrame
if args.type == "equity-curve":
    equity, benchmark = data              # ValueError: too many values to unpack
```

**问题**: Parquet 路径返回 DataFrame，但 equity-curve 代码期待 `(equity, benchmark)` 元组。csv/json 路径正确处理了 equity 格式但 parquet 路径遗漏。

---

## P1 — 影响结果准确性

### BUG-3: Callable 任务返回值被丢弃，失败误报 SUCCEEDED
**文件**: `pipeline/_worker.py:172-176`

```python
if task_type == "callable":
    _run_callable(spec)   # ← 返回值被丢弃！
    exit_code = 0          # ← 永远为 0！
```

**问题**: 所有 CLI callback（`_run_*_impl`）返回 `int`，但返回值被丢弃，exit_code 硬编码 0。失败任务永远被报告为 SUCCEEDED。

---

### BUG-4: `run_stage` 部分任务失败误报 SUCCESS
**文件**: `pipeline/_runner.py:83-89`

```python
else:
    status = StageStatus.SUCCESS  # 部分失败也被标记为成功！
```

**问题**: 10 个审计命令 9 个失败 1 个成功，stage 仍为 SUCCESS。审计 pipeline 静默吞没失败。

---

### BUG-5: 8 处 `except:` 裸捕获截获 KeyboardInterrupt
**文件**: `cli_commands/research.py:L2544, L2651, L2682, L2697, L2725, L2927, L3038, L3069`

**问题**: 裸 `except:` 捕获 `KeyboardInterrupt` 和 `SystemExit`。长达数小时的 GA 回测中 Ctrl+C 无效。

---

### BUG-11: `_load_returns` 丢弃日期索引 → 基准比较错误
**文件**: `cli_commands/backtest.py:736-753`

```python
return rets.reset_index(drop=True)                # JSON: 丢日期
return pd.Series(rets[col].dropna().values)       # CSV: 剥索引
```

**问题**: `calculate_benchmark_comparison` 依赖 `.align(join="inner")` 对齐索引。无日期索引变成位置匹配，产生错误 alpha/beta/信息比率。

---

### BUG-12: Phase1/Phase2 全局配置泄漏
**文件**: `cli_commands/data.py:703-708, 856-859`

```python
os.environ["ANALYSIS_DEFAULT_DATA_SOURCE"] = "tushare"
_cfg.DEFAULT_DATA_SOURCE = "tushare"            # 从不恢复！
```

**问题**: `os.environ` 和模块级 `_cfg` 修改在函数退出后持续污染进程全局状态。

---

### BUG-13: `matplotlib.use("Agg")` 调用太晚
**文件**: `cli_commands/viz.py:12-44`

```python
from analysis_v2.visualization.charts import (...)  # L12: 触发 import matplotlib.pyplot
import matplotlib                                     # L41
matplotlib.use("Agg")                                 # L44: 后端已锁定！
```

**问题**: `charts.py:5` 有模块级 `import matplotlib.pyplot`，在 L12 导入时就初始化了默认后端。L44 的 `use("Agg")` 无效。无头服务器上报 `Invalid DISPLAY variable`。

---

### BUG-15: symbols=None 致因子-价格数据不一致
**文件**: `cli_commands/backtest.py:371-374, 509-526`

```python
api.get_factors(securities=symbols, ...)    # None → 全量证券
for sym in symbols or []:                    # [] → 不循环，close_dfs 为空
```

**问题**: 当 `--symbols` 未提供时，因子数据拉全市场而价格数据为空。回测计算错误。同时出现在 `compare` 模式和 `walk-forward` 模式。

---

### BUG-18: Background 模式 date 无 fallback
**文件**: `cli_commands/backtest.py:371-418`

```python
# 同步路径 (L450): start or DEFAULT_EARLIEST_DATE
# Background 路径 (L384): kwargs.get("start")  # 可能 None，无 fallback
```

**问题**: `_run_backtest_compare_impl` 不应用 `DEFAULT_EARLIEST_DATE`/`DEFAULT_BACKTEST_END` 默认值。同步与异步行为不同。

---

### BUG-25: `heartbeat()` 覆盖 `update_status()` 写入 → SUCCEEDED 丢失
**文件**: `pipeline/_store.py:144-169, 172-176`

```python
# update_status (L144): 读 → 改 status=SUCCEEDED → 写
# heartbeat (L172):     读旧状态 → 改 heartbeat_at → 写覆盖！
```

**问题**: 两处同时做 read-modify-write 无锁。worker 主线程写 SUCCEEDED 后心跳线程写入旧版本（`{status:"RUNNING"}`），SUCCEEDED 永久丢失。

---

### BUG-26: `result.data[factor]` 无 guard → KeyError
**文件**: `cli_commands/backtest.py:162, 516`

```python
factor_data = api.get_factors(...).data[factor]   # KeyError 当因子不存在
# 同一文件 L306 有正确 guard: if f in result.data:
```

**问题**: `_run_backtest_single_impl` 和 `_run_backtest_walk_forward_impl` 不检查 `factor in result.data`。同一文件其他函数（L306, L467）都有 guard。

---

### BUG-27: `FactorRegistry.get(n)` 返回 None → AttributeError
**文件**: `cli_commands/research.py:156-158`

```python
f = FactorRegistry.get(n)
deps = f.dependencies       # ← AttributeError when get() returns None
```

**问题**: `get()` 可能返回 None，后续 `f.dependencies`、`f.expression` 无防御。只有 `_derived_refs` 用了 `getattr`。

---

### BUG-28: Champion 排序方向颠倒——选了最老代（最差）的
**文件**: `cli_commands/research.py:2509`

```python
champions = sorted(champions, key=lambda c: c.get("generation", 0))[:args.top_k]
```

**问题**: 按 `generation` 升序排列取前 `top_k`，选了**最早代**（最不成熟、fitness 最低）的 champion。应 `reverse=True`。

---

### BUG-29: SIGTERM handler 不中断执行 → 取消无效
**文件**: `pipeline/_worker.py:94-98, 173-184`

```python
_handle_sigterm: _cancelled = True           # 只设 flag
# ...
_run_callable(spec)                           # 可能运行数小时
if _cancelled: ...                            # 只在完成后检查！
```

**问题**: SIGTERM handler 设 flag，但 `_cancelled` 只在 callable 完成后才检查。长时间任务（GA mining、批量下载）取消完全无效。心跳线程的 `os._exit(0)` 需 30s 间隔且跳过所有清理。

---

### BUG-30: `data fetch` manual 模式在 background 中完全无效
**文件**: `cli_commands/data.py:306-318`

```python
kwargs = {
    "method": args.method,       # ← 没有 --method，永远是 None
    "positional": args.positional,  # ← 没有 --positional，永远是 None
    "kwargs": args.kwargs,       # ← 没有 --kwargs，永远是 None
    # 缺少 args.args !           # ← manual 模式实际需要的参数
}
```

**问题**: Background kwargs 传递了 3 个不存在的属性（全为 None），却遗漏了真正需要的 `args.args`（`nargs="*"` 位置参数）。Manual 模式（`data fetch stock_daily 000001.SZ`）在 background 中静默什么都不做。

---

### BUG-31: Phase1/Phase2 全部 fetch 失败仍返回 0 "ALL DONE"
**文件**: `cli_commands/data.py:815-816, 933-934`

```python
logger.info("=== PHASE 1 ALL DONE ===")
return 0   # 即使所有 fetch 都失败
```

**问题**: 内部 `_fetch()` 的异常被 `except Exception: logger.error(...)` 捕获，函数始终返回 0。用户看到 "ALL DONE" 但可能没有任何数据。

---

### BUG-32: `_cmd_live` 中 KeyboardInterrupt 被当作 success
**文件**: `cli_commands/timing.py:259-265`

```python
except KeyboardInterrupt:
    print("\n已停止")
    # 没有 return 1，直接落入后面的 return 0
```

**问题**: KeyboardInterrupt 仅打印消息，之后直接落入 `return 0`。用户 Ctrl+C 终止的进程被报告为成功。

---

### BUG-33: 3 处 DuckDB 连接无 context manager，异常时泄漏
**文件**: `cli_commands/research.py:1267, 2575, 2963`

```python
conn = duckdb.connect()   # ← 不使用 with
try:
    ...
finally:  # 不存在
    conn.close()          # 中间任何异常跳过此 close
```

**问题**: 三处相同的 DuckDB connect/close 模式，中间代码如果没有 try/finally 保护，任何 SQL 或 IO 异常都会导致连接泄漏。

---

### BUG-34: `AuditOptions.cmd_timeout` 配置从未传递给 `_task()`
**文件**: `pipeline/audit/_builder.py:34-36, 各处`

```python
def _task(task_id: str, argv: list[str], timeout: int = 600) -> Task:
    ...
```

**问题**: `_task()` 默认 `timeout=600` 硬编码。`AuditOptions.cmd_timeout` 被正确定义（L27）但在整个 builder 中从未使用。用户修改 `cmd_timeout` 配置毫无效果。

---

### BUG-35: safe_eval 白名单缺少 `**`、比较运算符、布尔运算符
**文件**: `cli_commands/research.py:1311-1326, 2631-2646, 3018-3033`（3 处相同的 `_ALLOWED`）

```python
_ALLOWED = {ast.Expression, ast.BinOp, ..., ast.Call, ast.Subscript}
# 缺少: ast.Pow, ast.Compare, ast.Eq, ast.Lt, ast.Gt, ast.BoolOp, ast.And, ast.Or
```

**问题**: 缺少 `**`（幂运算）、`==`、`<`、`>`、`and`、`or` 等。表达式 `close**2`、`close > sma(close,20)`、`volume > 1e6 and close > open` 全被静默拒绝。

---

## P2 — 性能与鲁棒性

### BUG-7: `assert` 在生产代码中
**文件**: `pipeline/_worker.py:120-121`

```python
assert proc.stdout is not None   # ← -O 模式下被移除
```

### BUG-8: `os._exit(0)` 绕过资源清理
**文件**: `pipeline/_worker.py:85`

### BUG-14: `_validate_symbol` 用 `sys.exit(1)` 终止进程
**文件**: `cli_commands/timing.py:18-26`

```python
def _validate_symbol(symbol):
    if not _VALID_SYMBOL_RE.match(symbol):
        sys.exit(1)   # ← 在推导式中使用时杀死进程，不写 FINAL 状态
```

### BUG-16: 用户传入的 extra kwargs 被静默丢弃
**文件**: `cli_commands/data.py:162-216`

```python
# force=True 被解析但从不传递给 fetcher.fetch
fetcher.fetch(force=False,   # 硬编码！
```

### BUG-17: 相对路径/绝对路径混用，依赖 CWD
**文件**: `cli_commands/research.py:L477, L656, L888 vs L1176, L2489, L2872`

### BUG-20: `run_stage_parallel` TimeoutError 传播为未捕获异常
**文件**: `pipeline/_runner.py:42`

```python
for fut in as_completed(futures, timeout=timeout):  # ← 超时抛出，无捕获
```

### BUG-22: Walk-forward 缺少 `--pool` 参数
**文件**: `cli_commands/backtest.py:969-982`

### BUG-36: `sys.argv` 进程全局突变永不恢复
**文件**: `cli_commands/data.py:584-592`

```python
def _cmd_scan_internal(args):
    ...
    sys.argv = ["scan"]        # ← 替换进程全局变量
    sys.argv.extend(...)
    return scan_main()
    # sys.argv 永不恢复
```

**问题**: `sys.argv` 替换后永不恢复。若 background 任务改为 in-process 运行，子任务看到被篡改的参数。

### BUG-37: 空输入 `""` 被 split 成 `[""]` 而非 `[]`
**文件**: `cli_commands/backtest.py:L88, L274, L372, L448, L509`

```python
[ s.strip() for s in source.split(",") ]   # source="" → [""]
```

**问题**: 空字符串拆分产生 `[""]` 而非 `[]`。后续用 `""` 作股票代码或因子名，静默传递错误数据。

### BUG-38: `_worker_io = (out_fh, err_fh)` 赋值无效，fd 可能被 GC
**文件**: `pipeline/_worker.py:65`

```python
_worker_io = (out_fh, err_fh)   # 局部变量，函数返回后可能被 GC
```

**问题**: 注释说 "Keep the file objects alive"，但赋值给局部变量。虽然 dup2 保留了系统 fd，但 Python 的文件对象可能在函数返回后被垃圾回收，导致缓冲区丢失/flush 异常。

### BUG-39: `timing_golden` audit 任务引用不存在的文件，必然失败
**文件**: `pipeline/audit/_builder.py:613-623`

```python
Task(id="timing_golden",
     argv=[..., "--input", str(TEMP_CALIBRATION_DIR / "pipeline_result.json")])
```

**问题**: `pipeline_result.json` 只由 `timing calibrate` 命令完整执行生成。并行阶段虽然包含 `timing_calibrate_quick`，但它的输出路径是 `TEMP_CALIBRATION_DIR`（目录），不是 `pipeline_result.json`。依赖阶段必然因找不到文件而失败。

### BUG-40: `open()` 无 `encoding="utf-8"`，依赖系统编码
**文件**: `cli_commands/research.py:1739`

```python
with open(args.input) as f:   # ← 无 encoding
```

**问题**: 写入端全部使用 `encoding="utf-8"`，此读取端用系统默认编码。在非 UTF-8 系统（如 Windows GBK）上解析含中文的 JSON 会崩溃。

### BUG-41: `_dedup_quick` 对 None 指标调用 `float(None)` → TypeError
**文件**: `cli_commands/research.py:954`

```python
vec = np.array([float(m.get(k, 0)) for k in metrics])
```

**问题**: 当 `m[k]` 存在但值为 `None` 时，`float(None)` 触发 `TypeError`。`m.get(k, 0)` 仅在 key 不存在时返回 0，key 存在但 value 为 None 时返回 None。

### BUG-42: `--auto` flag 定义但从未被任何代码读取
**文件**: `cli_commands/data.py:1147-1149`

```python
pf.add_argument("--auto", action="store_true", help="自动补全模式")
```

**问题**: `--auto` 已定义。但 `_cmd_fetch` 和 `_cmd_fetch_internal` 均不检查 `args.auto`。自动模式仅由 `--type` 存在触发。

### BUG-43: `"dag"` runner 声明在 type hint 中但从未实现
**文件**: `pipeline/_core.py:102`

```python
runner: Literal["sequential", "parallel", "dag"]
```

**问题**: `_runner.py:run_stage()` 的 `else` 分支只接受 sequential/parallel，`dag` 直接 raise `ValueError`。

---

## P3 — 代码异味

### BUG-6-REDUCED: `_cmd_meta` 忽略子函数返回码
**文件**: `cli_commands/data.py:1125-1128`

```python
def _cmd_meta(args):
    _cmd_list_sources(args)      # 返回值丢弃
    print()
    _cmd_list_providers(args)    # 返回值丢弃
    return 0                     # 永远成功
```

**问题**: 仅当 `analysis-v2 data meta`（无子命令）时触发。

### BUG-9: 6 处硬编码默认日期
**文件**: `cli_commands/research.py:L464-465, L3356-3363, L3584, L3587, L3612, L3615`

### BUG-10: 异常被静默吞掉
**文件**: `cli_commands/research.py:L646, L672, L766, L2544, L2927`

### BUG-23: `_cmd_report_markdown` 非 dict JSON 传给 BacktestResult
**文件**: `cli_commands/research.py:1739-1743`

### BUG-24: `_cmd_champion_mine` 默认输出 `/tmp` 违反项目规范
**文件**: `cli_commands/research.py:L78, L3228-3230`

### BUG-44: `_iso_now()` 死函数
**文件**: `pipeline/_store.py:32-34`

```python
def _iso_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime())
```

**问题**: 定义但从未被调用。仅 `_now()`（返回 float timestamp）被使用。

### BUG-45: `from pathlib import Path` 未使用
**文件**: `pipeline/__init__.py:30`

### BUG-46: `black_litterman` 列在 choices 中但 handler 永远返回 1
**文件**: `cli_commands/backtest.py:635-638, 985-992`

```python
# choices 包含 black_litterman (L989)
# 但 handler 打印 "requires --views" 后 return 1 (L635-638)
```

**问题**: `black_litterman` 是 `--method` 的合法选择，但 handler 从不执行优化。这是一个虚假选项。

### BUG-47: `filled_cols_total` 递增但从不读取
**文件**: `cli_commands/data.py:1031, 1063`

```python
filled_cols_total = 0     # 声明
filled_cols_total += len(missing_cols)   # 递增
# 从未被读取！统计使用的是 stats["filled"]
```

### BUG-48: `_run_champion_backtest` 中 close_df 第一次加载完全浪费
**文件**: `cli_commands/research.py:777`

```python
close_df = _load_close_from_market_data(dates)   # 第一次加载
# ... 中间不用 close_df ...
close_df = _load_close_from_market_data(dates)   # L803: 覆盖！
```

**问题**: 第一次 `_load_close_from_market_data` 调用的结果从未使用，被 L803 的第二次调用完全覆盖。浪费 IO。

### BUG-49: error message 前缀不一致（6+ 种格式）
**文件**: 多处

| 格式 | 位置 |
|------|------|
| `Error:` | 大多数函数 |
| `Test failed:` | `data.py:373` |
| `Quality check failed:` | `data.py:396` |
| `[WARN]` | `timing.py:52, 63, 75` |
| `Error detecting ...` | `signal.py:88` |
| `ERROR:` (大写) | `data.py:225` |

---

## 已确认为误报

### ~~BUG-6 (原): `_cmd_meta` 忽略子命令~~ [确认非 BUG]
**文件**: `cli_commands/data.py:1125-1128`

**更正**: argparse 嵌套 subparser 时最深层 handler 正确覆盖父级。`analysis-v2 data meta list-sources` 正确调用 `_cmd_list_sources`。原 BUG-6 降级为 BUG-6-REDUCED（仅无子命令时丢弃返回码）。

---

## 汇总表

| 编号 | 严重 | 类型 | 文件 | 行号 |
|------|------|------|------|------|
| BUG-1 | **P0** | 数据损坏 | `data.py` | 1054-1057 |
| BUG-2 | **P0** | 运行时崩溃 | `research.py` | 1123→1657 |
| BUG-21 | **P0** | 运行时崩溃 | `viz.py` | 85→102-104 |
| BUG-3 | **P1** | 错误报告 | `_worker.py` | 172-176 |
| BUG-4 | **P1** | 错误报告 | `_runner.py` | 83-89 |
| BUG-5 | **P1** | 进程管理 | `research.py` | 2544等8处 |
| BUG-11 | **P1** | 数据错误 | `backtest.py` | 736-753 |
| BUG-12 | **P1** | 全局污染 | `data.py` | 703-708,856-859 |
| BUG-13 | **P1** | 运行时错误 | `viz.py` | 12-44 |
| BUG-15 | **P1** | 逻辑错误 | `backtest.py` | 371-374,509-526 |
| BUG-18 | **P1** | 逻辑错误 | `backtest.py` | 371-418 |
| BUG-25 | **P1** | 并发竞争 | `_store.py` | 144-169,172-176 |
| BUG-26 | **P1** | 运行时崩溃 | `backtest.py` | 162,516 |
| BUG-27 | **P1** | 运行时崩溃 | `research.py` | 156-158 |
| BUG-28 | **P1** | 逻辑错误 | `research.py` | 2509 |
| BUG-29 | **P1** | 进程管理 | `_worker.py` | 94-98,173-184 |
| BUG-30 | **P1** | 功能失效 | `data.py` | 306-318 |
| BUG-31 | **P1** | 错误报告 | `data.py` | 815-816,933-934 |
| BUG-32 | **P1** | 错误报告 | `timing.py` | 259-265 |
| BUG-33 | **P1** | 资源泄漏 | `research.py` | 1267,2575,2963 |
| BUG-34 | **P1** | 配置失效 | `audit/_builder.py` | 34-36 |
| BUG-35 | **P1** | 功能缺失 | `research.py` | 1311等3处 |
| BUG-7 | **P2** | 鲁棒性 | `_worker.py` | 120-121 |
| BUG-8 | **P2** | 资源管理 | `_worker.py` | 85 |
| BUG-14 | **P2** | 进程管理 | `timing.py` | 18-26 |
| BUG-16 | **P2** | 健壮性 | `data.py` | 162-216 |
| BUG-17 | **P2** | 环境相关 | `research.py` | 477/888 vs 1176 |
| BUG-20 | **P2** | 崩溃 | `_runner.py` | 42 |
| BUG-22 | **P2** | 功能缺失 | `backtest.py` | 969-982 |
| BUG-36 | **P2** | 进程管理 | `data.py` | 584-592 |
| BUG-37 | **P2** | 数据错误 | `backtest.py` | 88,274,372,448,509 |
| BUG-38 | **P2** | 鲁棒性 | `_worker.py` | 65 |
| BUG-39 | **P2** | 功能失效 | `audit/_builder.py` | 613-623 |
| BUG-40 | **P2** | 编码问题 | `research.py` | 1739 |
| BUG-41 | **P2** | 运行时崩溃 | `research.py` | 954 |
| BUG-42 | **P2** | 功能缺失 | `data.py` | 1147-1149 |
| BUG-43 | **P2** | 代码异味 | `_core.py` | 102 |
| BUG-6-R | **P3** | 错误报告 | `data.py` | 1125-1128 |
| BUG-9 | **P3** | 可维护性 | `research.py` | 多处 |
| BUG-10 | **P3** | 可调试性 | `research.py` | 多处 |
| BUG-23 | **P3** | 可维护性 | `research.py` | 1739-1743 |
| BUG-24 | **P3** | 路径规范 | `research.py` | 78,3228-3230 |
| BUG-44 | **P3** | 死代码 | `_store.py` | 32-34 |
| BUG-45 | **P3** | 死导入 | `pipeline/__init__.py` | 30 |
| BUG-46 | **P3** | 虚假选项 | `backtest.py` | 635-638 |
| BUG-47 | **P3** | 死变量 | `data.py` | 1031,1063 |
| BUG-48 | **P3** | 浪费 IO | `research.py` | 777 |
| BUG-49 | **P3** | 一致性 | `data.py, timing.py` | 多处 |

**总计**: 49 个真 BUG（P0×3, P1×17, P2×16, P3×13）

---

## 按子模块分布

| 子模块 | 行数 | BUG 数 | P0 | P1 | P2 | P3 |
|--------|------|--------|----|----|----|----|
| `cli_commands/research.py` | 3,661 | 14 | 1 | 6 | 3 | 4 |
| `cli_commands/data.py` | 1,360 | 10 | 1 | 4 | 4 | 1 |
| `cli_commands/backtest.py` | 1,022 | 9 | - | 5 | 3 | 1 |
| `cli_commands/timing.py` | 497 | 3 | - | 1 | 1 | 1 |
| `cli_commands/viz.py` | 144 | 2 | 1 | 1 | - | - |
| `cli_commands/signal.py` | 217 | 0 | - | - | - | - |
| `pipeline/_worker.py` | 234 | 5 | - | 1 | 4 | - |
| `pipeline/_runner.py` | 91 | 2 | - | 1 | 1 | - |
| `pipeline/_store.py` | 251 | 2 | - | 1 | - | 1 |
| `pipeline/_core.py` | 153 | 1 | - | - | 1 | - |
| `pipeline/__init__.py` | 248 | 1 | - | - | - | 1 |
| `pipeline/_serialize.py` | 60 | 0 | - | - | - | - |
| `pipeline/_handle.py` | 174 | 0 | - | - | - | - |
| `pipeline/audit/_builder.py` | 670 | 2 | - | 1 | 1 | - |
| `pipeline/audit/_runner.py` | 126 | 0 | - | - | - | - |
| `pipeline/audit/cli.py` | 75 | 0 | - | - | - | - |
| `cli.py` | 85 | 0 | - | - | - | - |

---

## 审查方法论

| 轮次 | 范围 | 发现 |
|------|------|------|
| 第1轮 | 危险模式扫描（正则/grep） | 10 BUG |
| 第2轮 | 逐文件深度阅读 | +7 BUG, -1 误报 |
| 第3轮 | `_impl` vs `_internal` 双路径核对 | +7 BUG |
| 第4轮 | ─ (与核心 agent 同步) | (无独立新发现) |
| 第5轮 | 10子agent并发（并发/类型/异常/解析/背景kwargs/死代码/数据突变/边 界/输出/argparse） | +26 BUG |
