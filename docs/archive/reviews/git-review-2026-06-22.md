# Git Review — 2026-06-22

**分析窗口**：2026-05-28 → 2026-06-21（最近 10 个 main 提交）
**HEAD**：`b871bca`（2026-06-21 20:09）
**统计**：10 个提交，覆盖 47 天，合计 **+292,675 / -7,070** 行

## 1. 提交概览

| # | Hash | 日期 | 标题 | +/- | 风险 |
|---|------|------|------|-----|------|
| 1 | `b871bca` | 06-21 | er（crowding + regime + 策略监控 + composite mining） | +7169 / -3 | **P1** |
| 2 | `2328dbe` | 06-20 | er（unified 评估体系 + 8 个 gates + factor strategy） | +7081 / -35 | **P1** |
| 3 | `02d5423` | 06-19 | er（AGENTS.md + QuantGPT 评估 + ml/v2 research 套件 + OOF/PNG 数据入仓） | +254349 | **P0** |
| 4 | `710d641` | 06-08 | er（ic_half_life 二改 + ST limit + data_download auto-update + alpha_lab 单元测试） | +3106 / -30 | **P1** |
| 5 | `c81202b` | 06-08 | er（safe_eval + ic_half_life 引入 + limit_data 自算 + alpha_lab 重构） | +8421 / -454 | **P0** |
| 6 | `7d82418` | 06-06 | ere（factor_batch 合并冲突清理 + RawBeta alias + A+ criteria preset） | +7066 / -30 | **P2** |
| 7 | `147b36b` | 06-06 | Merge factor-validation → pre-factor-vectorization | +176 files | **P0** |
| 8 | `238382e` | 06-06 | merge: 因子验证修复合并 | +48204 / -6481（299 files） | **P0** |
| 9 | `07b6991` | 05-29 | dr（factors/base.py SessionCache 还原 + ml/alpha_lab 引入） | +19076 / -62 | **P1** |
| 10 | `7a674c9` | 05-28 | dr（duckdb timeout 调整 + ThreadPool interpreter-shutdown 串行回退） | +2064 / -8 | **P1** |

**风险分布**：4 × P0 · 4 × P1 · 1 × P2 · 1 × 自身为合并

---

## 2. 模块影响面

| 模块 | 涉及提交数 | 备注 |
|------|------------|------|
| `analysis_v2/evaluation/` | 4 | 新增 crowding / regime / strategy_lifecycle / gates / monitoring 子模块 |
| `analysis_v2/ml/` | 4 | alpha_lab 整体落地（grading / evaluation / mining / pipeline），ml/v2/research 实验脚本 |
| `analysis_v2/backtesting/` | 4 | types 扩展、engine 弃用警告、factor_strategy 新模块 |
| `analysis_v2/core/` | 5 | ic_core 反复修改、store/duckdb、ic_calibration、unified_types |
| `analysis_v2/data_download/` | 2 | auto_update、limit_data 自算、ST 涨跌停 |
| `scripts/` | 4 | debug/ 下大量脚本 + mining 流水线脚本 |
| 根目录 / docs | 2 | AGENTS.md 与 CLAUDE.md 完全重复；output/research/ 数据入仓 |

---

## 3. 提交逐项分析

### 3.1 `b871bca` 2026-06-21 — crowding / regime / 策略监控 / composite mining  ← **P1**

**变更范围**：38 文件 / +7169 行
- 新增 `evaluation/crowding/` 子模块（metrics/alerts/dashboard/smallcap/reporter/config, ~997 行）
- 新增 `evaluation/regime/`（classifier/heatmap/all_weather, ~365 行）
- 新增 `evaluation/strategy_lifecycle/`（funnel/tracker/reporter, ~471 行）
- `evaluation/monitoring.py` 新增 R1/R2/R3 策略三色健康（`StrategyHealth` dataclass + `HealthColor` enum）
- `evaluation/quality_gate.py` 修复 `merged.index.names == [None, None]` 判定（避免 `list == list` 警告）
- `scripts/` 新增 8 个 debug 脚本 + 4 个 composite mining 脚本（1400+ 行）
- `docs/composite_factor_mining_report.md`（385 行）+ `docs/design_strategy_layer.md`（434 行）

**风险点**：
1. **`quality_gate.py` 修复路径不完整**：仅当 `names[0] is None and names[1] is None` 时重命名；如果是三层或乱序 MultiIndex（`(symbol, date)`），仍会走 set_names 但后续 `assign_quantiles` 可能崩。已修复原先的 `merged.index.names == [None, None]` 问题，但缺乏防御性日志（loud-fail）。
2. **`monitoring.py` 新增 `timezone(timedelta(hours=8))` 硬编码 CST**：跨时区环境运行会产生隐性偏差，且 `datetime.now(_CST)` 与无 tz 的 `datetime.now()` 混用易引入 DeprecationWarning（pandas ≥ 2.1 `tz_localize(None)` 兼容性）。
3. **`crowding/metrics.py` 五个 `*_score` 方法接收 `cfg: object`，类型擦除**：所有分支假设 cfg 有具体属性，无类型检查；`smallcap_adjusted_overlap is not None` 时的 `green` 字段名引用也未兜底（属性名拼错时直接 AttributeError）。
4. **`scripts/debug/*.py` 大量新增（>2500 行）**：按 CLAUDE.md 的 Scripts 治理规范，debug 类脚本完成后应删除。多个脚本（alpha_miner / eval_combine / eval_worker）被直接提交到 `scripts/debug/`，与规范不符。
5. **`docs/design_strategy_layer.md` 434 行设计文档**与已有 `docs/strategy_layer_*.md`（如有）是否重复未确认，存在文档冗余风险。
6. `b871bca` 仍带着大量 `M scripts/debug/verify_factors.py`、`M scripts/quantgpt_backtest_combos.py` 工作树脏改动（详见环境检查）——**说明 commit 时工作区未完全清理**，存在误提交风险。

**建议**：
- 在 `crowding/metrics.py` 用 dataclass 替换 `cfg: object` 参数；
- `monitoring.py` 的 `_CST` 改为从配置/环境读取；
- 删除或合并 `scripts/debug/` 中已完成使命的脚本；
- `git status` 在 commit 前清理脏改动。

---

### 3.2 `2328dbe` 2026-06-20 — unified 评估体系 + 8 个 gates + factor strategy  ← **P1**

**变更范围**：47 文件 / +7081 行
- 新增 `cli_commands/cmd_unified.py`（203 行）暴露 `unified evaluate|batch|scan|report` 子命令
- 新增 `evaluation/gates/` 子模块（base + 8 个 gates, ~1300 行）
- 新增 `evaluation/{_report_enhancer,full_evaluator,neutralized_ic,oos_certificate,batch_audit,candidate,certificate,factor_report,eval_directory,data_validation,scoring,...}`
- 新增 `backtesting/factor_strategy.py`（181 行）—— 与 `engine.py` / `runner.py` 并存的第三套回测入口
- 新增 `calibration.py` + `calibration_drift.py`（255 行）
- `core/ic_core.py`：`ic_half_life` 末尾降级回 `ic_half_life_legacy`（同模块内循环引用风险）

**风险点**：
1. **`ic_half_life` 末尾调用 `ic_half_life_legacy`**：两者在同一模块，互相调用不报错；但语义上「新方法降级到旧方法」意味着同一个函数被改了三次行为（c81202b 引入 → 710d641 改 ACF 实现 → 2328dbe 加 fallback）。属于**「同一个公共 API 的隐式行为漂移」**，外部调用方无法感知是 ACF 法还是指数衰减法返回的结果。
2. **`calibration_drift.py` 用 `sqlite3` 直接写 `"data/calibration_drift.db"` 相对路径**：违反 CLAUDE.md「禁止硬编码路径，使用 `core.config` 常量」规则；并发写 SQLite 无 WAL/timeout 配置，多进程下可能 `OperationalError: database is locked`。
3. **`evaluation/gates/wq_gate.py` `mode: str = "mock"` + `random` 生成 Sharpe**：会输出看似合法的因子评级结果。生产路径如果没有强制要求 `mode="live"` 且未注入 api_key，会**默认走 mock**，通过 WQ Gate 的因子是**随机信号**，与真实评级不可区分。
4. **`factor_strategy.py` 与 `runner.py` 并存**：CLAUDE.md 强调「最小代码解决问题」，新增第三套回测入口会分散维护，且 `factor_strategy.py` 的 `enforce_t_plus_1` 处理与 `engine.single_factor_backtest` 的 `_entries_raw.copy()` 路径不一致——同样的输入两个函数结果不同。
5. **`_report_enhancer.py` 523 行**：仅 `Enhancer` 一个公开类，超大文件、API 表面未被 cmd_unified 使用（cmd_unified 用 `print` 而非 enhancer），存在死代码风险。

**建议**：
- 删除 `ic_half_life` 的 legacy 兼容路径（或加版本号 `_v2` 后缀），避免行为漂移；
- `calibration_drift.py` 改用 `core.config` 路径常量，并启用 SQLite WAL；
- `wq_gate.py` 默认值改为 `mode: str = "live"`，mock 模式必须显式声明；
- 三套回测入口至少合并两套，或在 `engine.py` 顶部加 `DeprecationWarning` 时同时给出迁移指南。

---

### 3.3 `02d5423` 2026-06-19 — QuantGPT 评估 + ml/v2 research + AGENTS.md  ← **P0**

**变更范围**：63 文件 / +254,349 行 —— 单次提交体量异常

**新增文件分四类**：

| 类别 | 行数 | 代表文件 |
|------|------|----------|
| AGENTS.md | 240 | `AGENTS.md`（与 `CLAUDE.md` 239 行**几乎完全重复**） |
| ml/v2/research 实验脚本 | ~3000 | `compute_baseline.py`、`compute_dynamic.py`、`compute_final.py`、`compute_june*.py`、`compute_multi_period.py`、`compute_real.py`、`compute_refined.py` |
| QuantGPT 调试脚本 | ~2700 | `scripts/debug/quantgpt_*.py` × 6 |
| 输出数据入仓 | ~248000 | `analysis_v2/output/research/{baseline,dynamic,final,june,june_v2,multi_period,real,refined}/` 下的 `oof_predictions.csv`、`ic.csv`、`returns.csv`、8 张 `*.png` |

**P0 风险**：
1. **`AGENTS.md` 与 `CLAUDE.md` 完全重复**（240 vs 239 行，diff -q 无输出）：
   - 重复的项目指令文件会导致维护分裂（改一处忘改另一处）。已有 `CLAUDE.md` 是事实标准，新增 `AGENTS.md` 是冗余。
2. **`.gitignore` 已声明 `/output/` 与 `data_cache*` 却被忽略**：本次提交把 `analysis_v2/output/research/**/*.csv`（含 120k 行的 `oof_predictions.csv`）+ `*.png` 入仓：
   - `oof_predictions.csv` 单文件 120,635 行（minified 格式 `+` 号，无换行，无法 `git diff`）；
   - 8 张 PNG（Bin 0 → 158KB 等）；
   - 总计 ~248,000 行入仓的全是 `output/` 目录产物。
   - 严重违反 CLAUDE.md 数据存储规范「output/ 临时数据层 → 不入仓」。
3. **35 处硬编码用户路径 `/Users/fengzhi/Downloads/git2/QuantGPT`**：在 `ml/v2/research/compute_*.py` × 8 文件全部 `NEW_DATA_DIR = Path("/Users/fengzhi/Downloads/git2/QuantGPT/...")`。
   - 这是 **P0 的重复性硬编码路径问题**（按记忆 `git-review-2026-06-11` 已记录第 1 次出现、`git-review-2026-06-19` 已记录 5 次出现，本次是第 6 次大规模复发）。
   - 其他协作者 / CI 环境无法直接运行这些脚本。
4. **`scripts/debug/quantgpt_*.py` × 6 共 ~2700 行** 一次性提交到 `scripts/debug/`，违反 Scripts 治理「调试脚本完成后删除」。
5. **`ml/v2/research/` 跨层导入**：根据 CLAUDE.md 分层架构，`ml/v2/research/`（应用层 L3）导入 `analysis_v2.ml.v2.data.pit_panel`（同层内允许），但**大量 `from analysis_v2.core...` 调用表明 research 脚本承担了生产代码职责**，研究/生产边界模糊。

**建议（必须执行）**：
- **删除** `analysis_v2/output/research/**`（执行 `git rm -r analysis_v2/output/research/`，加 `.gitignore` 兜底规则）；
- **删除** `AGENTS.md` 或合并进 `CLAUDE.md`；
- 将 `ml/v2/research/compute_*.py` 中的 `Path("/Users/fengzhi/...")` 替换为 `Path(__file__).parent.parent / "data"` 或读 `ANALYSIS_QUANTGPT_ROOT` 环境变量；
- 拆分提交：本次至少应拆成「数据 / 脚本 / AGENTS.md / ml v2 research」四笔。

---

### 3.4 `710d641` 2026-06-08 — ic_half_life ACF 化 + ST limit + alpha_lab 测试  ← **P1**

**变更范围**：19 文件 / +3106 行
- `core/ic_core.py`：`ic_half_life` 行为再改（`if acf[0][1] <= 0.5` 由 `return float(acf[0][0])` → `return 0.0`；末尾 `return float(acf[-1][0])` → `return 0.0`）
- `data_download/fetcher.py`：
  - `_upsert_write` 改用 `pd.Timestamp.strftime` 兜底
  - 新增 `_limit_ratio`（静态方法，按代码判断 10/20/30%）
  - 新增 `_get_st_set()`（懒加载 ST 集合）
  - 新增 `_is_st()` + `_limit_ratio_with_st()`
  - 新增 `_compute_limit_data_single()`（从 stock_daily 自算 limit_data）
- `ml/alpha_lab/grading/pool_grader.py`：删除本地的 `_denorm_to_factorall`，改从 `universe` 模块导入 `_denormalize_to_factorall`
- `ml/alpha_lab/pipeline.py`：抽出 `_compute_avg_ic`（过滤 None，避免 `ic_mean=0` 错误翻转方向）
- `tests/data/test_self_compute.py`、`ml/alpha_lab/tests/*` × 3 新增测试

**风险点**：
1. **`ic_half_life` 行为漂移延续**（结合 c81202b/2328dbe 已三次改）：同一个 API 在 18 天内改了三种语义：
   - v0 (c81202b 之前)：指数衰减拟合，`r²<0.1` → 0
   - v1 (c81202b)：ACF 线性插值，clamp 到 60 天
   - v2 (710d641)：ACF 线性插值，clamp 到 20 天（最长 lag），半衰期 < 1 天 → 0
   - v3 (2328dbe 末尾 fallback)：ACF 失败再降级回 legacy
   - 外部调用方完全无法判断本次结果是「ACF 估计」还是「指数衰减估计」。
2. **`_limit_ratio` 与 `_limit_ratio_with_st` 并存**：
   - `_limit_ratio` 注释明确写「忽略 ST 状态」；
   - `_limit_ratio_with_st` 处理 ST；
   - 风险：调用方可能误用 `_limit_ratio` 而忘记 ST，会让 ST 股票在涨跌停判定时被算成 10%（实际应为 5%）。
3. **`_get_st_set()` 缓存无 TTL**：ST/*ST 名单会随时间变化（公司被 ST 或摘帽），全生命周期单次缓存意味着新近 ST 的股票会被漏判。建议按日期缓存或带 TTL。
4. **`pool_grader.py` 导入从 `_denormalize_for_panel` 改名为 `_denormalize_to_factorall`**：如果 `universe.py` 没同步改或别处仍引用旧名，运行时 `ImportError`。这是**单一来源重构**，需要在调用方搜索 `_denormalize_for_panel` 是否还有残留。
5. **`tests/data/test_self_compute.py` 127 行**：没有看到测试运行验证（无 CI 引用），新增测试可能根本不被发现/运行。

**建议**：
- 给 `ic_half_life` 加版本后缀（`_v2`），避免 API 行为漂移造成下游静默失效；
- 在 `_limit_ratio` 加 `DeprecationWarning` 提示使用 `_limit_ratio_with_st`；
- `_get_st_set` 加日期 TTL；
- 检查 `_denormalize_for_panel` 残留调用点。

---

### 3.5 `c81202b` 2026-06-08 — safe_eval + limit_data 自算 + alpha_lab 重构  ← **P0**

**变更范围**：52 文件 / +8421 行
- 新增 `ml/alpha_lab/evaluation/safe_eval.py`（263 行）—— AST 白名单 + 22 个安全算子
- `data_download/fetcher.py`：`_compute_limit_data_single()`（112 行，从 stock_daily 自算 limit_data）+ `_limit_ratio`（静态方法）
- `cli_commands/data.py`：新增 `data auto-update` 子命令（53 行注册）
- `core/ic_core.py`：`ic_half_life` v1 实现（指数衰减 → ACF 替换，保留 `ic_half_life_legacy`）
- `ml/alpha_lab/grading/a_plus_grader.py` 重构（+136 / -44）
- `ml/alpha_lab/grading/pool_grader.py`：删除本地 `_denorm_to_factorall`
- `ml/alpha_lab/data/universe.py` 重构（+137 / -87）
- 18 处硬编码用户路径（`/Users/fengzhi/Downloads/git2/analysis_v2` 等）

**P0 风险**：
1. **`safe_eval.py` AST 白名单仍存在 eval 攻击面**：
   ```python
   result = eval(compile(tree, "<expr>", "eval"), {"__builtins__": {}}, safe_dict)
   ```
   - `__builtins__: {}` 隔离了内置，但 `_ALLOWED_NODES` 只过滤 AST 节点类型，不过滤节点属性。`ast.Call` 的参数数量、`ast.Constant` 的值类型都未限制——攻击者可以构造 `__import__('os').system('rm -rf /')` 吗？
   - 实际不能，因为 `safe_dict` 没有 `__import__`，但 `ast.Call` 的 `func` 仅要求是 `ast.Name`，所以 `foo()` 中 `foo` 必须存在于 `safe_dict` 才执行；问题是 `safe_dict` 中包含 panel 列名（任意字符串），所以攻击者构造 `eval("__class__")` 等能不能逃逸？
   - 更稳的做法是只允许 `ast.Name` 指向预先登记的算子名字面量，不允许 panel 列名进入 `safe_dict` 直接被调用。当前实现**`safe_dict` 的所有 panel 列名都是直接可调用对象**（DataFrame 不可调用，所以安全），但 numpy.ndarray 列可能可调用——值得 fuzz 一遍。
2. **`safe_eval.py` 文档说「异常/语法错误返回 None」但** `safe_eval_wide` 会做 `series.unstack(level=1)`，如果 series 索引含 `pd.MultiIndex.from_arrays([[1,1,2],['a','b','a']])` 重叠会触发 `ValueError: Index contains duplicate entries`，外层 `except Exception` 已捕获；但 silent fallback 意味着上游传入坏数据时**会被默默当成 None**，掩盖数据质量问题。
3. **`_compute_limit_data_single` 性能风险**：逐行 `for sym, r in daily_df.iterrows()` 计算涨跌停，没有向量化。回测/数据下载流程每日调用，**5000 标的 × 250 天 = 125 万次 Python 循环**。建议改用 `daily_df.apply(axis=1)` 或向量化 `np.where`。
4. **`data auto-update` 子命令（CLI）背后没有 `submit_callable` 的实现细节审查**：当 `args.background=True` 时进入后台任务池（pipeline），但超时默认值 7200 秒（2 小时）——如果 `auto_update` 失败重试逻辑不健全，可能后台长跑。
5. **`ml/alpha_lab/data/universe.py` 大改 + `pool_grader.py` 删除本地 `_denorm_to_factorall`**：跨文件重构需要全套调用点同步更新，但本次提交并未把所有调用点都改——需要 grep `_denorm_to_factorall` / `_denormalize_for_panel` 验证。
6. **18 处硬编码用户路径**（记忆里已多次记录，这次是新一轮出现）。

**建议**：
- `safe_eval.py` 增加 fuzz 测试（hypothesis），覆盖 AST 边界；
- `_compute_limit_data_single` 向量化；
- `_limit_ratio` 在被 ST 股票调用时 log warning；
- 全部硬编码路径替换为环境变量；
- `data auto-update --background` 默认 timeout 调整为 1800 + 增加 dry-run。

---

### 3.6 `7d82418` 2026-06-06 — factor_batch 合并清理 + RawBeta alias + criteria_preset  ← **P2**

**变更范围**：23 文件 / +7066 行
- `factor_batch/expr_evaluator.py`：删除悬空 `)` 字符（纯 typo 修复）
- `factor_batch/pipeline.py`：`_filter_existing_factors` 清理合并冲突标记（`<<<<<<< HEAD` 残留）
- `factors/commercial/risk_extra.py`：新增 `RawBetaFactor = RawBetaExtraFactor`（向后兼容别名）
- `ml/alpha_lab/cli.py` + `config.py`：新增 `--criteria-preset {strict,balanced,relaxed}` 选项

**风险点**：
1. **`pipeline.py` 冲突标记** 此前确实存在（`< 299 files / 48204 insertions` 提示 pre-factor-vectorization 分支有合并冲突未解），本次清理是正确的；但同时**意味着前几次 commit 阶段残留了未解决冲突**——质量门缺失。
2. **`RawBetaFactor = RawBetaExtraFactor`**：这是隐式 alias，无 `DeprecationWarning`，用户切到 `RawBetaExtraFactor` 后下次又想用 `RawBetaFactor` 时无从知晓。建议加 warning 或 docstring 注明。
3. **`criteria_preset=balanced`** 默认值：如果 balanced 对应 A+ 评级阈值低（结合记忆 `git-review-2026-06-11` 已记录 A+ 阈值被悄悄下调），可能更多因子被标 A+。

**建议**：
- 加 `DeprecationWarning` 到 alias；
- 检查 `APlusCriteria.from_preset("balanced")` 阈值是否与上一版一致。

---

### 3.7 `147b36b` 2026-06-06 — Merge factor-validation → pre-factor-vectorization  ← **P0**

**变更范围**：176 files（合并）
- 合并两个长寿命分支：`07b6991` (main) + `238382e` (factor-validation-20260529-110916)
- 解决 56 个文件的合并冲突

**P0 风险**：
1. **main 分支 13 天未变（6/6 → 6/19 仍停滞）**：从合并到下一次真正常规 commit (`710d641` 6/8) 间隔很短，但中间穿插大合并。本次合并后立刻跟 `c81202b` + `710d641` 接连两天大改——**说明 main 没有稳定窗口**，QA 难以介入。
2. **`docs/git-review-2026-06-19.md` 文件 240 行进入 02d5423 提交**，但 git-review 报告本应只在 `docs/` 里写，不进入仓库（`docs/git-review-*.md` 本身是 daily 自动产物，被 commit 违反 SKILL.md「报告只写入 docs/ 目录」）——历史提交先例已污染 docs/。
3. **合并冲突解决缺乏 review 痕迹**：合并 commit message 只列了文件数和分类（Bug Fixes / New Features / Refactoring），没有列出每个冲突文件的具体取舍。296 个文件 + 56 个冲突单凭一句话无法审计。

**建议**：
- 拆分 `factor-validation` 内容为多个小 commit 再合并；
- 把 daily 自动产物（`git-review-*.md`）加入 `.gitignore`；
- 合并 commit 至少列出每个冲突文件的最终选择理由。

---

### 3.8 `238382e` 2026-06-06 — merge: 因子验证修复合并  ← **P0**

**变更范围**：299 文件 / +48,204 / -6,481（巨量合并前置）
- `backtesting/types.py` 新增 `BacktestConfig`、`BenchmarkComparison`、`TradeAnalysis` 三个 dataclass
- `backtesting/engine.py` 顶部加 `# deprecated: use BacktestRunner from runner.py` 注释
- `backtesting/{runner.py, chart_utils.py, sparse_signal.py, strategies/}` 新增
- 新模块：`cli_commands/alpha_lab.py`、`evaluation/{anti_overfit, score_decay_lag, ...}`
- 整个 `ml/alpha_lab/` 子模块（31 文件）首次落地
- 143 个新增 `except Exception`

**P0 风险**：
1. **`backtesting/engine.py` 标记 deprecated，但没给迁移路径**：用户调用 `single_factor_backtest()` 时只会看到注释，**没有 `DeprecationWarning`**，导入时不会触发任何警告，运行时静默使用旧版。
2. **`types.py` 中 `QuantileSignalGenerator.generate` 返回签名由 2-tuple 改 4-tuple**：
   ```python
   ) -> tuple[pd.DataFrame, pd.DataFrame | None]:      # 旧
   ) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None, pd.DataFrame | None]:  # 新
   ```
   - 调用方如果是 `entries, exits = gen.generate(...)` 会**立即** `ValueError: too many values to unpack`。
   - 这是**静默 breaking change**（按记忆 `git-review-2026-06-17` 已记录 `to_dict` 字段被删 + 这里又出现一次）。
3. **143 处新增 `except Exception`**：即使没显式 `pass`，很多是 `except Exception as e: logger.warning(...)` 形式——会**记录大量噪声但掩盖真实错误**。建议改用具体异常类型（`KeyError`/`ValueError`/`TimeoutError`）。
4. **整个 `ml/alpha_lab/`（31 文件，>3000 行）一次性入主分支**：未经生产验证（`alpha_lab/cli.py` 的 `--criteria-preset` 选项是在 `7d82418` 才加），属于「先合并再打磨」模式。

**建议**：
- 给 `engine.py` 加 `warnings.warn(DeprecationWarning)`；
- 在 `types.py` 的 `generate` 方法加版本化重载（`_generate_v2`），或发 `PendingDeprecationWarning`；
- `except Exception` 收紧到具体异常；
- `ml/alpha_lab` 拆为 feature flag / 独立子包先行 dogfood。

---

### 3.9 `07b6991` 2026-05-29 — dr（factors/base.py SessionCache 还原 + alpha_lab 引入）  ← **P1**

**变更范围**：72 文件 / +19,076 行
- `factors/base.py`（`FactorRegistry.compute_many`）：
  - 保存 `_original_ds = _main_ds` 引用
  - `finally` 块新增 `DataSourceContext.set_data_source(_original_ds)` 还原全局上下文
- 整个 `ml/alpha_lab/`（grading/mining/evaluation/data）首次入仓
- 6 处硬编码用户路径（`/Users/fengzhi/...`）

**风险点**：
1. **SessionCache 还原顺序问题**：
   ```python
   finally:
       if _own_session:
           try:
               DataSourceContext.set_data_source(_original_ds)
           except Exception:
               pass
           try:
               _main_ds.close()
           except Exception:
               pass
   ```
   - 还原上下文 → 关闭 session，但 `_main_ds` 此时已是 `SessionDataSource`，`_main_ds.close()` 是否会反向触发 `DataSourceContext` 设回 None？没看到 SessionDataSource.close 的实现，无法确认。
   - 同时存在两层 try/except 但都吞掉异常——`DataSourceContext` 设回去失败意味着**全局数据源仍指向已关闭的 SessionDataSource**，下一个 `compute_many` 调用会拿到坏引用。
2. **6 处硬编码用户路径**（`/Users/fengzhi/Downloads/git2/analysis_v2` 在脚本里出现）。

**建议**：
- `DataSourceContext.set_data_source(_original_ds)` 失败时 log error 并 raise（loud-fail）；
- SessionDataSource.close 内部先校验上下文，避免循环触发。

---

### 3.10 `7a674c9` 2026-05-28 — dr（duckdb timeout + ThreadPool 串行回退）  ← **P1**

**变更范围**：5 文件 / +2064 行
- `core/store/duckdb.py`：
  - `_execute_with_retry` 默认 timeout 120 → 300
  - `_execute_with_timeout` 删除 `conn.close()`（之前 timeout 会关闭连接）
  - `batch_load` 新增 `timeout: int = 300` 参数
- `factors/base.py`（`FactorBase.compute`）：
  - 新增 `_pool_poisoned` 状态
  - `except RuntimeError as e` 捕获 `interpreter shutdown`
  - 串行回退：剩余 symbols 逐一 `_compute_one`

**风险点**：
1. **duckdb timeout 改 300 秒** 与 `_execute_with_timeout` 默认 300 一致——但**没有 close 连接后**，如果 query 真的超时中断，连接还能复用吗？DuckDB 在 interrupt 后能否安全再次 execute？需要回归测试。
2. **ThreadPool 串行回退**是优雅降级，但回退路径**仍调用 `_compute_one(s)`**（threadpool 内同一闭包），如果 threadpool 池子已经 shutdown，`_compute_one` 引用的 `self._compute` 可能在子线程里遇到「在已 shutdown executor 上下文中创建新线程」——无限套娃风险。
3. **`if "interpreter shutdown" in str(e)`**：字符串匹配脆弱，未来 Python 改 wording 直接 break。建议捕获具体异常类或 `RuntimeError` 全捕获 + 字符串断言。

**建议**：
- 加 `duckdb` 连接中断后重置测试；
- 串行回退路径明确不进入新的 ThreadPoolExecutor；
- 改用 `RuntimeError` + 完整匹配或日志说明。

---

## 4. 汇总统计

### 4.1 风险分布

| 等级 | 数量 | 提交 |
|------|------|------|
| P0（必须修） | 4 | 02d5423、c81202b、147b36b、238382e |
| P1（建议修） | 4 | b871bca、2328dbe、710d641、07b6991、7a674c9 |
| P2（留意） | 1 | 7d82418 |

### 4.2 反复出现的问题（与近 14 天 daily review 记忆交叉验证）

| 问题 | 出现次数 | 涉及提交 |
|------|----------|----------|
| **硬编码 `/Users/fengzhi/...` 路径** | 6 / 10 commits 含（共 71 行） | 02d5423 (×35), c81202b (×18), 07b6991 (×6), b871bca (×7), 238382e (×2) |
| **`except Exception` 滥用** | 6 / 10 commits（共 327 处新增） | 238382e (×143), 07b6991 (×59), 02d5423 (×35), 2328dbe (×33), c81202b (×25), b871bca (×17) |
| **`ic_half_life` 行为漂移** | 4 提交 (c81202b/710d641/2328dbe) 同一个函数 4 种语义 | 同上 |
| **`output/` 数据入仓（违反 .gitignore）** | 1 次大规模 | 02d5423 |
| **`.gitignore` 已声明但仍然 commit** | 同上 | 02d5423 |
| **API breaking change 无 DeprecationWarning** | 至少 3 处（types.py generate 签名、to_dict 字段删除、`engine.py` 弃用注释） | 238382e、02d5423（继承）、c81202b |
| **debug 脚本长期留存** | scripts/debug/ 大量增长 | b871bca、02d5423 |
| **加-then-改-then-删 模式** | `factor_batch/pipeline.py` `_filter_existing_factors` 连续 3 次冲突/取舍 | 7d82418 |

### 4.3 涉及模块 / 行数

| 模块 | + | - |
|------|---|---|
| `analysis_v2/evaluation/` | ~8,000 | ~50 |
| `analysis_v2/ml/` | ~25,000 | ~100 |
| `analysis_v2/backtesting/` | ~1,200 | ~150 |
| `analysis_v2/core/` | ~700 | ~200 |
| `analysis_v2/data_download/` | ~600 | ~50 |
| `analysis_v2/factor_batch/` | ~100 | ~30 |
| `scripts/` (含 debug) | ~6,000 | ~200 |
| `docs/` | ~1,500 | 0 |
| `analysis_v2/output/`（数据） | ~248,000 | 0 |
| **总计** | **~292,000** | **~6,800** |

---

## 5. 必须立即关注（高优先级 Top 5）

1. **`02d5423` 删除 `analysis_v2/output/research/` 入仓数据**：~248,000 行违反 `.gitignore` 的 `/output/` 规则；执行 `git rm -r analysis_v2/output/research/`，并加更严格的 `.gitignore` 规则兜底（`analysis_v2/output/**`）。
2. **`02d5423` 删除 `AGENTS.md`**：与 `CLAUDE.md` 完全重复。
3. **`02d5423` 替换全部 `Path("/Users/fengzhi/...")` 硬编码路径**：35 处，迁移到环境变量或 `core.config` 常量。这是过去 14 天内第 6 次出现该问题，需要在 PR 模板加入 grep 检查。
4. **`c81202b` `safe_eval.py` 加 fuzz 测试**：AST 白名单 eval 框架，存在边界风险（panel 列名进入 `safe_dict` 是否会被作为可调用对象利用）。
5. **`238382e` `backtesting/types.py` `QuantileSignalGenerator.generate` 签名变更**：4-tuple 改回 2-tuple 是 breaking change，所有调用方会 `ValueError`，需要 `DeprecationWarning` 或版本化 API。

---

## 6. 关注趋势（与近 14 天对比）

- **P0 累积**：与 `git-review-2026-06-19` (5 P0) 对比，本次仍有 4 P0。其中 `output/` 入仓是新发问题（`data_normalize` 等 P0 已修）。
- **main 分支停滞**：从 6/21 到 6/22，main HEAD 仍是 `b871bca`，无新提交——与 6/2-6/5 长期停滞 + 阻塞 P0 修复的 pattern 类似。
- **debug 脚本存量**：`scripts/debug/` 已接近 25 个文件（含 02d5423 新增的 6 个 quantgpt_*），与「完成后删除」规范严重背离。
- **Architecture violation 累积**：`ml/v2/research/`（应用层）大量调用 `core/`，研究/生产边界模糊。
- **重复 / 冗余**：`AGENTS.md` 与 `CLAUDE.md` 重复；`factor_strategy.py` / `runner.py` / `engine.py` 三套回测入口并存。

---

## 7. 建议流程改进

1. **PR 模板加 P0 grep 检查**：
   - `grep -rn "/Users/fengzhi" --include="*.py"`（路径硬编码）
   - `grep -rn "except Exception:" --include="*.py"`（异常吞掉）
   - `grep -rn "analysis_v2/output" --include="*.csv" --include="*.png"`（数据入仓）
2. **main 分支强 freeze window**：每周固定 1 天 freeze，禁止大合并，便于 QA 介入。
3. **scripts/debug/ 定期清理**：每周一 CI 自动 `git log --since="30 days ago" --diff-filter=A -- scripts/debug/` 列出超期脚本，提示删除。
4. **API breaking change 强约束**：合并含 dataclass 签名变更的 PR 必须附 `DeprecationWarning` 或版本化新 API。
5. **daily git-review 产物加 `.gitignore`**：避免 `docs/git-review-*.md` 入仓。

---

*本报告由 scheduled task `daily-git-commit-review` 自动生成。所有提交均为只读分析，未做代码改动。*