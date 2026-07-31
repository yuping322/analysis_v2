# CLI 冒烟测试 16 Bug 修复方案

> 来源：167 条 CLI 冒烟测试（120 rc=0 / 34 rc=1 / 5 rc=2 / 8 rc=124），冒烟明细见
> `/tmp/cli_smoke_help/CLI_SMOKE_RESULTS.md`（167 行结果 + 每命令全量输出 `run_results/agent_01..10.md`）。
> 每条给出：现象 → 根因（file:line）→ 修复 diff → 影响面 → 验证命令。
> 全部为**代码修改**，需用户确认后实施（冒烟阶段硬约束「不改任何代码」不适用于本轮）。

---

## 1. `dim scores` — pd.concat InvalidIndexError（rc=1）

- **现象**：`analysis-v2 dim scores` 在 `get()` 面板拼接处抛 `InvalidIndexError: Reindexing only valid with uniquely valued Index objects`。
- **根因**（双重）：
  1. `core/dim_score_cache.py:15` `FACTORS_DIR = CACHE_DIR.parent / "data_cache/ml_data/factors_all"` — 目录不存在（真实数据在 `data_cache/factors/factors_all`）。
  2. `dim_scores/<date>.parquet` 每 symbol **2 行重复 index**（`20170101.parquet` 2744 行、dup=1372）。`get()`（~:110）`day_df[dim].rename(ds)` → `pd.DataFrame(series).T` → `pd.concat(panels)`（:119）遇重复索引崩。重复行来自 `_compute_single_day` 写入时 `df.index = df["symbol"]` 未去重。
- **修复**：
  - `:15` → `FACTORS_DIR = CACHE_DIR / "factors" / "factors_all"`（fallback 分支同步）。
  - `get()` 中 `pd.read_parquet(cp)` 后加 `day_df = day_df[~day_df.index.duplicated(keep="first")]`。
  - `_compute_single_day` 写盘前同样去重（治本）。
- **影响面**：`dim score` / `dim get` 全链路；不改数据只改读取，存量重复缓存自动兼容。
- **验证**：`analysis-v2 dim scores`；`pytest tests/ -k dim -q`。

## 2. `pipeline list` — `{elapsed:.1f}s` 遇 None（rc=1）

- **现象**：列表打印到某行崩溃 `cannot format NoneType`。
- **根因**：`cli_commands/pipeline_cli.py:148` `elapsed = getattr(task, "elapsed", 0)` — `TaskHandle.elapsed` 未启动时返回 `None`。
- **修复**：`:148` → `elapsed = getattr(task, "elapsed", 0) or 0`。
- **影响面**：仅 `pipeline list` 打印。
- **验证**：`analysis-v2 pipeline list`（无后台任务时）。

## 3. `pipeline wait` — TaskHandle 传给 wait_for（rc=1）

- **现象**：`analysis-v2 pipeline wait <id>` 抛 `TypeError` / `PosixPath / TaskHandle`。
- **根因**：`pipeline_cli.py:128-137` `_cmd_wait` 先 `task = get_task(args.run_id)` 拿到 TaskHandle，再 `wait_for(task, ...)`；而 `_background.py:164` `wait_for(task_id: str)` 期望字符串，内部再 `get_task(task_id)` → 类型错乱。
- **修复**：`:134` → `result = wait_for(args.run_id, timeout=args.timeout)`（删除提前 get_task，保留存在性检查：`wait_for` 对未知 id 会 `ValueError`，可 try/except 转友好报错）。
- **影响面**：仅 `pipeline wait`。
- **验证**：起一个 `--background` 任务后 `analysis-v2 pipeline wait <run_id>`。

## 4. `score crowding` / `market score crowding` — 首参错位（rc=1）

- **现象**：`AttributeError: 'CrowdingConfig' object has no attribute 'weight_concentration_score'`。
- **根因**：`scoring/crowding/dashboard.py:36` `compute_crowding_score(metrics, config=None, region_scores=None)` **首参是 metrics**；`cli_commands/score.py:189` 却 `compute_crowding_score(cfg)` 把 config 传成 metrics。`CrowdingMetrics` 是普通类，无默认构造。
- **修复**（推荐把 metrics 做成可空，让 CLI 无需造数据）：
  - `dashboard.py:36` → `compute_crowding_score(metrics: CrowdingMetrics | None = None, config=None, region_scores=None)`，函数体内 `metrics = metrics or CrowdingMetrics(hhi=0.0, cr3=0.0, cr5=0.0, max_style_exposure=0.0, style_exposures={}, r_avg=0.0, r_inflate=0.0, r_max=0.0, ve=0.0, overlap_ratio=0.0)`（空数据得分全 0 的合理默认），docstring 注明。
  - 或最小改动：`score.py:189` → 构造空 `CrowdingMetrics(...)` 传首参。
- **影响面**：crowding dashboard / 评分 CLI；API 调用方需保持兼容（metrics 仍可传）。
- **验证**：`analysis-v2 score crowding`、`analysis-v2 market score crowding`。

## 5. `etf run` — TEMP_ETF_DIR 未导入（rc=1）

- **现象**：`NameError: name 'TEMP_ETF_DIR' is not defined`。
- **根因**：`cli_commands/etf.py:28` 只导入 `TEMP_DIR, MARKET_DATA_DIR`；`:610` 用到 `TEMP_ETF_DIR`（`config.py:196` 已定义）。
- **修复**：`:28` → `from analysis_v2.core.config import TEMP_DIR, MARKET_DATA_DIR, TEMP_ETF_DIR`。
- **影响面**：仅 etf 域。
- **验证**：`analysis-v2 etf run --help` + `analysis-v2 etf run`。

## 6. `etf backtest` — 空 universe 时 pd.concat 崩溃（rc=1）

- **现象**：`ValueError: No objects to concatenate`；日志显示 `Stock close: (133, 0)`。
- **根因**：`cli_commands/etf.py:~279` `min_obs` 过滤后 `gs` 为空 → `stock_close` 0 列 → `svl_list` 空 → `:287` `pd.concat(svl_list)` 崩（HS300 PIT 成分与 stock_daily parquet 无交集或数据不足）。
- **修复**：`:281` `stock_close = stock_close[gs]` 后加守卫：
  ```python
  if stock_close.shape[1] == 0:
      return _etf_err(f"Universe 为空：min_obs={min_obs} 过滤后无股票（检查 PIT 成分与 stock_daily 数据）")
  ```
  （`_etf_err` 为文件内既有错误出口，返回 rc=1 友好信息）。
- **影响面**：etf backtest 各 universe；不改变正常路径。
- **验证**：`analysis-v2 etf backtest --mode beta_alpha --universe hs300`（有数据时）与无数据模拟。

## 7. `backtest risk size`（含 report 模式）— kelly 参数错位（rc=1）

- **现象**：`TypeError: kelly_criterion() got an unexpected keyword argument 'win_rate' / 'fraction'`。
- **根因**：真实签名 `backtesting/risk_position.py:276` `kelly_criterion(win_prob, win_loss_ratio)`；调用点用了 `win_rate=`（`backtest.py:1828` `_cmd_risk_size`）和 `fraction=`（`backtest.py:349-353` 报告里 half/quarter Kelly）。
- **修复**：
  - `backtest.py:1828` → `kelly_criterion(win_prob=args.win_rate, win_loss_ratio=args.avg_win / args.avg_loss)`。
  - `backtest.py:349-353` → 去掉 `fraction=`，改为乘系数：
    ```python
    kelly = kelly_criterion(result.win_rate, payoff)
    half = kelly * 0.5
    quarter = kelly * 0.25
    ```
- **影响面**：risk-size CLI + backtest 报告 Kelly 段。
- **验证**：`analysis-v2 backtest risk-size --win-rate 0.6 --avg-win 2 --avg-loss 1 --json`。

## 8. `backtest strategy-a` — ex_date 含 NaT 导致 resample 崩溃（rc=1）

- **现象**：`factors/portfolio_dividend.py:473` `sdf.resample("B")` 抛错（NaT 索引）。
- **根因**：该文件内 `dropna` 只过滤 `cash_dividend` 列，`ex_date` 列仍含 NaT，`set_index("ex_date")` 后索引含 NaT → `resample` 崩。
- **修复**：`:473` 之前加 `sdf = sdf.dropna(subset=["ex_date"])`（或 `set_index` 前 `sdf["ex_date"] = pd.to_datetime(sdf["ex_date"], errors="coerce")` 后 dropna）。
- **影响面**：分红事件因子 / strategy-a 路径。
- **验证**：`analysis-v2 backtest strategy-a`。

## 9. `factor factor-batch` — pd.NA 传入 np.array(dtype=float) 崩溃（rc=1，60+ 因子全挂）

- **现象**：`TypeError: float() argument must be a string or a real number, not 'NAType'`。
- **根因**：`factors/_data_loaders.py:192` `_broadcast_to_ref` 用 `lookup.get(d, np.nan)` 构建 `np.array([...], dtype=float)`；当 lookup 值为 `pd.NA`（NaN）时强制 float 失败。
- **修复**：`:192` 构建数组前清洗：
  ```python
  vals = []
  for d in keys:
      v = lookup.get(d, np.nan)
      vals.append(np.nan if (v is None or pd.isna(v)) else v)
  arr = np.array(vals, dtype=float)
  ```
  （先 `import pandas as pd`）。
- **影响面**：factor-batch 依赖 `_broadcast_to_ref` 的全部向量化因子（volatility/momentum/technical 等）。
- **验证**：`analysis-v2 factor factor-batch --categories momentum --chunk-days 5 --window-months 1 --workers 1`。

## 10. `mine ml` — PROJECT_ROOT 路径错层（rc=1）

- **现象**：`FileNotFoundError: .../analysis_v2/ml/data_cache/temp/evaluation/factor_pool_scan/composite_data.pkl`。
- **根因**：`ml/platform/ml/train_lightgbm.py:77-83` `SCRIPT_DIR=…/analysis_v2/ml/platform/ml`；`PROJECT_ROOT = dirname(dirname(SCRIPT_DIR))` = `analysis_v2/ml` → `OUT_DIR = analysis_v2/ml/data_cache/...`（错一层，应为仓库根）。
- **修复**：`:78-79` →
  ```python
  PROJECT_ROOT = Path(__file__).resolve().parents[3]  # platform/ml → ml → analysis_v2 → repo root
  ```
- **影响面**：`mine ml` 训练、load_data 路径。
- **验证**：`analysis-v2 mine ml --train-end 2026-07-01 --test-end 2026-07-31`（或单测覆盖 `OUT_DIR` 解析）。

## 11. `eval tear-sheet` / `research tear-sheet` — 常量未导入（rc=1）

- **现象**：`NameError: name 'TEMP_FACTOR_POOL_SCAN_DIR' is not defined`。
- **根因**：`cli_commands/research.py:14-17` config import 只含 `DEFAULT_POOL_END, DEFAULT_POOL_START`；`:430` 使用 `TEMP_FACTOR_POOL_SCAN_DIR`（`config.py:205` 已定义）。
- **修复**：`:14-17` 加入 `TEMP_FACTOR_POOL_SCAN_DIR`。
- **影响面**：tear-sheet 相关命令（eval/research 两域共用 `research.py` 里的 `_cmd_tear_sheet`）。
- **验证**：`analysis-v2 eval tear-sheet --factor qlib_alpha158_MA5`。

## 12. `factor external import --dry-run` — 退出码反转（rc=1，但输出成功）

- **现象**：dry-run 报告无 errors 却 rc=1。
- **根因**：`cli_commands/external.py:60` `return 0 if report.errors else 1` — 逻辑写反。
- **修复**：`:60` → `return 1 if report.errors else 0`。
- **影响面**：仅 external import 退出码。
- **验证**：`analysis-v2 factor external import --dry-run`（rc=0）。

## 13. `strategy parity` — scripts/ 不在 sys.path（rc=1）

- **现象**：`ModuleNotFoundError: No module named 'scripts'`。
- **根因**：`cli_commands/strategy_commands.py:788` `from scripts.parity.check_qsearch_parity import run_check`；安装为 console script 运行时仓库根 `scripts/` 不在 `sys.path`（脚本 `uv run` 依赖 cwd 才碰巧可导入）。
- **修复**（三选一，推荐 a）：
  - a) 仓库根注入：`:788` 前
    ```python
    import sys
    _root = str(Path(__file__).resolve().parents[2])
    if _root not in sys.path:
        sys.path.insert(0, _root)
    from scripts.parity.check_qsearch_parity import run_check
    ```
  - b) 把 `run_check` 迁入 `analysis_v2` 包内再 import（更彻底，改动大）。
  - c) `importlib.util.spec_from_file_location` 按文件路径加载。
- **影响面**：`strategy parity`；不改变 `scripts/parity/check_qsearch_parity.py` 逻辑（run_check 位于 :272）。
- **验证**：`analysis-v2 strategy parity <config.json>`（rc=0）。

## 14. `market sentiment tushare` — TEMP_REPORTS_DIR 未导入（rc=1）

- **现象**：`NameError: name 'TEMP_REPORTS_DIR' is not defined`。
- **根因**：`cli_commands/sentiment_debug/tushare.py:29` `OUTDIR = TEMP_REPORTS_DIR`，但顶部 import（json/logging/sys/uuid/datetime/Path/duckdb/numpy/pandas/scipy）无 config。
- **修复**：顶部加 `from analysis_v2.core.config import TEMP_REPORTS_DIR`。
- **影响面**：sentiment tushare 命令输出路径。
- **验证**：`analysis-v2 market sentiment tushare`。

## 15. `news afterhours-scan` — storage 实现与抽象签名不一致（rc=1）

- **现象**：`TypeError: get_stock_announcement() got an unexpected keyword argument 'start_date'`（且缺必填 symbol）。
- **根因**：`data/abstract_data_source.py:1061` 签名 `(symbol=None, category=None, start_date=None, end_date=None, limit=500)`；`data/storage.py:1677` 实现仅 `(symbol, end_date=None, limit=500)`。`news.py:147` 按抽象签名调用 `ds.get_stock_announcement(end_date=scan_date, start_date=scan_date, limit=2000)`（无 symbol）→ AutoDataSource 路由到 StorageDataSource 崩。
- **修复**：`storage.py:1677` 对齐抽象签名：
  ```python
  def get_stock_announcement(
      self,
      symbol: str | None = None,
      category: str | None = None,
      start_date: str | None = None,
      end_date: str | None = None,
      limit: int = 500,
  ) -> pd.DataFrame:
      where = {}
      if symbol:
          where = _add_symbol_where(where, symbol)
      if start_date or end_date:
          where["announce_date"] = (start_date, end_date)
      df = self._manager.read(
          "stock_announcement",
          where=where,
          order_by=["announce_date DESC"],
          limit=limit,
      )
      return df
  ```
  注意：原逻辑用 `(None, end_date)`，改为 `(start_date, end_date)` 范围对既有单 `end_date` 调用保持兼容（start=None）。若 `_manager.read` 的 where 元组语义为 `(min,max)`，传 `(None, end_date)` 时 start 为 None 不变。
- **影响面**：afterhours-scan / market news / 其它走 announcement 的下游；需跑该表既有单测确认。
- **验证**：`analysis-v2 news afterhours-scan --date 2026-07-30`。

## 16. `etf score` — handler 返回 dict，主入口未归一化（rc=1，输出却正常）

- **现象**：排名/推荐打印完整，进程仍 rc=1（`sys.exit()` 把 dict 打到 stderr）。
- **根因**：`cli_commands/etf.py:764` `_cmd_score`（及 `:604` `_cmd_run`、`:448` `_dispatch`）返回 `{"exit_code": 0, ...}` **dict**；`cli.py:82` `return handler(args)` 把 dict 交给 `sys.exit(main())` → 非 int 对象被打印到 stderr 并 exit 1。同类隐患：`report_commands._cmd_market`、`_weekly_cmds` 两个 handler。
- **修复**（系统级，一处修复全部 dict-return handler）：`cli.py:82` →
  ```python
  result = handler(args)
  if isinstance(result, dict):
      return int(result.get("exit_code", 1))
  return int(result) if result is not None else 0
  ```
  （保持既有 int 型 handler 不变；dict 型只取其 exit_code。）
- **影响面**：所有 dict-return 型 CLI（etf run/score、report market、weekly…）；行为对齐文档「退出码：0 成功 / 1 失败 / 2 部分失败」。
- **验证**：`analysis-v2 etf score`（rc=0）；`analysis-v2 etf run`；`analysis-v2 report market`。

---

## 修复优先级建议

| 级别 | Bug | 理由 |
|---|---|---|
| P0 阻塞全库 | 9 (factor-batch) | 60+ 因子全挂，最广 |
| P0 数据可用 | 1 (dim scores) | 因子维度面板不可读 |
| P0 契约 | 16 (cli 主入口) | 一处修复解掉多个 dict-return 反码 |
| P1 系统性 | 7, 13, 15 | 参数/接口错位，多处调用点 |
| P1 单点 | 2, 3, 4, 5, 6, 8, 10, 11, 12, 14 | 独立小修，各 1-3 行 |
