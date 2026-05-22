# Known Bugs & Fix Plans

> 生成时间: 2026-05-22
> 来源: 日志分析 (logs/) + 代码审查 + Ruff/Mypy 静态检查

---

## 优先级规则

| 级别 | 含义 | 响应时间 |
|------|------|----------|
| **P0** | 数据损坏 / 运行时崩溃 | 立即 |
| **P1** | 功能异常 / 关键路径错误 | 24h |
| **P2** | 逻辑不完善 / 稳健性风险 | 本周 |
| **P3** | 代码质量 / 可维护性 | 积压 |

---

## P0 — 必须立即修复

### P0-1: `signal_accumulator.clear()` 字符串前缀匹配 (位置: `timing_engine/signal_accumulator.py:118`)

**现象**: `clear("000001.SZ")` 会用 `key[0] == "000001.SZ"` 比较，但 `key[0]` 只是 key 的第一个字符（如 `"0"`），导致误删所有以 `"0"` 开头的持仓记录。

**影响**: 回测/实盘时清空单个股票会把同交易所所有股票一起清掉，`_signals` / `_ages` 数据损坏。

**修复**:
```python
# 当前 (错误)
if key[0] == symbol:
# 修复
if key == symbol:
```

---

### P0-2: `fast_batch_evaluator._load_cached_factors()` 变量覆盖 (位置: `evaluation/fast_batch_evaluator.py:507-512`)

**现象**: 106 行 `c` 是价格 DataFrame（`c, o, h, l, v, a = [x... for x in [c, o, h, l, v, a]]`），507 行列表生成式 `[c for c in fdf.columns if ...]` 覆盖了 `c` 变量。512 行 `c.index` / `c.columns` 变成了字符串的 `str.index` 方法，触发 `AttributeError`。

**影响**: 任何有缓存因子的评估任务都会崩溃。

**修复**:
```python
cached_cols = [col for col in fdf.columns if col not in raw_cols]  # 改名
```

---

### P0-3: `_norm_symbol` 类型注解撒谎 (位置: `data/storage.py:33-40`)

**现象**: `def _norm_symbol(sym: str) -> str:` 标注 `-> str`，但在 `sym is None` 时返回 `None`。调用方在类型检查及运行时都不会意识到可能拿到 `None`。

**影响**: 下游字符串操作引发 `AttributeError`，难以排查。

**修复**: 签名改为 `-> str | None`，或调用方保证不传 `None`。

---

### P0-4: factor_batch 管道中因子类被当作上下文管理器 (日志: `factor_batch_20260521_214357`, `221030`)

**现象**: 日志反复出现 `'function' object does not support the context manager protocol`，影响 `beta`, `residual_volatility`, `momentum`, `historical_sigma`, `liquidity_barra` 等 17+ 个因子。

**影响**: 这些因子完全无法计算，factor_batch 核心管道不可用。

**原因**: 因子类缺少 `__enter__` / `__exit__` 方法，但管道代码用 `with func():` 调用。

**修复方案**:
- **方案 A（推荐）**: 修改 `factor_batch/pipeline.py`，去掉 `with` 语法，改用 `.compute(data)` 直接调用
- **方案 B**: 为受影响因子类批量添加 `__enter__` / `__exit__` 方法

---

### P0-5: `mining/genetic.py` eval() 沙箱失效 (位置: `mining/genetic.py:248`)

**现象**: `eval(compile(tree, "<expr>", "eval"), {"__builtins__": {}}, safe_dict)` — CPython 中 `{"__builtins__": {}}`（少一个 's'）不生效，`().__class__.__bases__[0].__subclasses__()` 可绕过。

**影响**: 当表达式由外部/用户提供时是安全漏洞。当前表达式来自随机生成，风险可控但仍需修复。

**修复**: 使用项目中已存在的 `ExprEvaluator` 替代裸 `eval()`。

---

## P1 — 高优先级

### P1-1: `_cached_ttm` 未定义 (日志: `factor_batch_20260521_182828`, `182916`)

**影响因子**: `roa_ebit_ttm`, `rnoa_ttm`, `roa_ttm`, `roic_ttm`

**现象**: `name '_cached_ttm' is not defined`。重构中 TT M缓存变量被移除或作用域错误。

**修复**: 在 `calc_ttm` 函数前恢复模块级 `_cached_ttm: dict[str, pd.DataFrame] = {}`。

---

### P1-2: 表达式引擎缺少 `ts_mean` / `volatility_*` (日志: 所有3次批量运行)

**影响因子**: `Volume1M`, `Variance20`, `Variance60`, `Variance120`

**现象**: `name 'ts_mean' is not defined` — 表达式因子引用了评估环境中不存在的函数。

**修复**: 在 `factors/expression/functions.py` 中注册缺失函数：
```python
def ts_mean(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window, min_periods=1).mean()
```

---

### P1-3: 5个因子类别产出 0 行 (日志: `compute_all_factors_20260516_200724`)

**影响类别**: `financial`, `growth`, `gs_quant`, `news`, `return_derived`

**现象**: 这些类别计算后写入 0 行数据（空填充率 100%），因子缓存完全为空。

**原因**:
- `financial`: 数据立方体未生成 / `finance_indicators` 表为空
- `gs_quant`: 期权数据源问题
- `news`: 数据源未注册（见 P1-4）
- `growth` / `return_derived`: 依赖上游数据缺失

**修复**: 逐个类别排查，在 `compute_all_factors.py` 中加产出断言。

---

### P1-4: 未注册数据源 `events` / `news` (日志: `factor_batch_20260520_152001`, `152014`)

**现象**: `未知 inputs 来源: events` / `未知 inputs 来源: news`

**原因**: `_fetch_inputs_batch()` 路由表缺少 `events` 和 `news` 的分支。

**修复**:
```python
if source == "events":
    return self._fetch_events(symbols, dates, fields)
elif source == "news":
    return self._fetch_news(symbols, dates, fields)
```

---

### P1-5: `residual_volatility` 时间比较类型错误 (日志: 多个批处理日志)

**现象**: `'<=' not supported between instances of 'numpy.ndarray' and 'Timestamp'`

**原因**: barra residual_volatility 因子表达式或代码中将 numpy ndarray 与 pd.Timestamp 直接比较。

**修复**: 确保日期列比较前转换为 `pd.Series`，或在表达式中用 `.values` 替代裸数组。

---

### P1-6: DuckDB `statement_timeout` 兼容性 (日志: `factor_batch_20260521_214013` 等)

**现象**: `Session preload stock_daily failed after retries: Catalog Error: unrecognized configuration parameter "statement_timeout"`

**原因**: `session_cache.py` 发送了 PostgreSQL 的 `SET statement_timeout`，DuckDB 后端不识别。

**修复**: 在 `session_cache.py` 中加入后端类型判断，DuckDB 时跳过该语句。

---

### P1-7: `backtesting/engine.py:162` — `import warnings` 埋在函数体内

**现象**: `single_factor_backtest()` 函数体内执行 `import warnings`。

**影响**: 每次调用重复 import，低效且 import sort 工具不可见。

**修复**: 移到文件顶部。

---

## P2 — 中优先级

### P2-1: `get_factors_by_family` 无 KeyError 保护 (位置: `core/config.py:767`)

**修复**: 用 `.get(family, [])` 替代裸 `[family]`，或抛出自定义异常。

### P2-2: DuckDB 连接泄漏 (位置: `core/cache/store.py:908-913`)

**影响**: ThreadPoolExecutor 中线程复用，创建的 DuckDB 内存连接永不释放。

**修复**: `close()` 方法中遍历清理 `threading.local()` 中所有连接。

### P2-3: `signals/base.py` 裸 `except Exception` 吞掉所有错误 (位置: `signals/base.py:194,208`)

**影响**: 信号出错时静默返回空 DataFrame，完全无法调试。

**修复**: 加 `logger.exception()` 记录完整堆栈。

### P2-4: `overfitting.py` 未使用 random_state (位置: `evaluation/overfitting.py:185`)

**影响**: `np.random.random()` 不使用 `config["random_state"]`，结果不可复现。

**修复**: 用 `np.random.RandomState(self.config["random_state"])`。

### P2-5: `train_lightgbm.py:329` 文件句柄泄漏

```python
# 泄漏
json.dump(results, open(results_path, "w"), indent=2, default=str)
# 修复
with open(results_path, "w") as f:
    json.dump(results, f, indent=2, default=str)
```

### P2-6: `data/router.py:1117-1144` inflight 条目永不释放

**影响**: 请求中途异常（非 try 块内）导致 inflight 条目永远存在，其他线程等待 30s 超时。

**修复**: `try/finally` 确保 `_unregister_inflight` 执行。

### P2-7: `train_lightgbm.py:166` `y_val` 条件分支可能未定义

**修复**: 函数顶部提前声明 `y_val: pd.Series | None = None`。

### P2-8: `evaluation/core.py:217-223` FDR config 状态污染

**修复**: 用 `try/finally` 或 `contextlib.contextmanager` 保护。

### P2-9: 嵌套 ThreadPoolExecutor 线程爆炸

**影响**: `timing_engine` → `orchestrator` → `detect_all` 三层嵌套线程池。

**修复**: 统一线程池配置或改用 asyncio。

### P2-10: `utils.py:336` calc_ttm._warned 非线程安全

**修复**: 使用 `threading.Lock` + 实例级标志。

---

## P3 — 低优先级

### P3-1: 日志洪泛 — `TTM calculation may be incorrect` (400+ 行/次)

**修复**: 改为按股票汇总后单次 `logger.debug`。

### P3-2: 日志洪泛 — `long_term_predicted_earnings_growth not available` (700+ 行/次)

**修复**: 汇总统计后单次输出。

### P3-3: 根目录脚本语法错误 (`validate_factors.py`)

**修复**: f-string 兼容性问题（Python 3.10 反斜杠）。

### P3-4: `config.py:836,871` TUSHARE_TOKEN 在 `__all__` 中重复

**修复**: 去重。

### P3-5: `backtesting/engine.py:119-120` enforce_t_plus_1 隐含 2天最小持有期

**修复**: 增加文档注释说明行为。

### P3-6: `risk_drawdown.py:90` 浮点比较可能 IndexError

**修复**: 用 `idxmax()` 替代 `==` 比较。

### P3-7: `fast_batch_evaluator.py:392-396` 评分公式中的魔法数字

**修复**: 提取为命名常量。

### P3-8: `types.py:308-329` `import numpy` / `import pandas` 埋在方法内

**修复**: 移到文件顶部。

---

## Ruff 临时跳过规则

已在 `pyproject.toml` 中全局跳过以下高噪规则：

| 规则 | 原因 | 估计数 |
|------|------|--------|
| E501 | line too long | 4000+ |
| Q000 | quotes style | 3000+ |
| NPY002 | legacy numpy random | 150+ |
| PD011 | .values → .to_numpy() | 300+ |
| ERA001 | commented-out code | — |
| N814/N801 | naming style | — |
| BLE001 | blind except | 200+ |
| F841 | unused variable | — |
| ARG002 | unused arg | — |
| SLF001 | private member access | — |
| T201 | print statement | — |
| PLR2004 | magic numbers | — |
| SIM | simplify style | — |

---

## Mypy 临时跳过规则

已在 `pyproject.toml` 中跳过：

| 配置 | 原因 | 估计数 |
|------|------|--------|
| `ignore_missing_imports = true` | 第三方库无 stub | 3000+ |
| `analysis_v2.*` override: `disallow_untyped_defs = false` | 大规模未标注代码 | 1500+ |
| `analysis_v2.*` override: `disallow_incomplete_defs = false` | 非完整类型标注 | 大量 |
| `analysis_v2.*` override: `warn_return_any = false` | 返回 Any 未标注 | 大量 |

---

## 修复路线图

```
Week 1:  P0-1 ~ P0-5 (数据损坏 + 运行时崩溃)
Week 2:  P1-1 ~ P1-4 (功能异常)
Week 3:  P1-5 ~ P1-7 + P2-1 ~ P2-5
Week 4:  P2-6 ~ P2-10 + P3 积压
```

P0 修复后应优先清理 P1-1~P1-4（因子不可用问题），恢复 factor_batch 核心管道功能。

---

## P5 — 2026-05-22 批量运行新发现 (日志分析)

> 来源: 4个批量运行日志 + 因子数据扫描
> 日志: `factor_batch_20260521_221030.log`, `224409.log`, `20260522_091011.log`, `093057.log`

### 数据质量总览

| 指标 | 数值 |
|------|------|
| 因子数 | 1,075 (2021-22), 677 (2023-24), 648 (2025-26) |
| 总行数 | 3,537,929 (2021-22), 1,921,812 (2023-24) |
| 平均 null 率 | 10.11% (中位数 2.23%) |
| 高 null 因子 (>10%) | 118 个 |
| inf 值 | 0 (全部历史数据) |
| 极端异常值 | <0.5% |

### P5-1: `talib_BETA/CORREL` 缺失 high/low 数据 (5874次)

**位置**: `factors/base.py:769-805`

**现象**: `talib_CORREL_5/10/20`, `talib_BETA_5/10/20` 等因子报错 `Missing required data keys: high, low`

**根因**: 数据源只提供 `open, close, volume`，talib 指标需要 `high, low`

**影响因子**: `talib_CORREL_*`, `talib_BETA_*`, `talib_TRIX_*`, `talib_CMO_*`, `talib_ROCR_*` (共4500+次)

**修复**:
```python
# base.py _fetch_inputs_batch 中添加 fallback
if "high" not in df.columns:
    df["high"] = df["close"]  # 用 close 替代
if "low" not in df.columns:
    df["low"] = df["close"]
```

### P5-2: `_batch_lock` 类型错误 (4因子失败)

**位置**: `data/session_cache.py:912, 834`

**现象**: `TypeError: 'function' object does not support the context manager protocol`

**影响因子**: `beta`, `residual_volatility`, `gs_ivol_60`, `gs_ivr_60`

**根因**: `self._batch_lock` 是函数引用而非 `threading.Lock()` 对象

**修复**: 确认 `_batch_lock` 属性是 `threading.Lock()` 实例

### P5-3: 表达式变量 `ts_mean` / `volatility_*` 未定义 (4因子失败)

**位置**: `factors/expression/evaluator.py`

**现象**: `NameError: name 'ts_mean' is not defined`, `name 'volatility_20' is not defined`

**影响因子**: `Volume1M`, `Variance20`, `Variance60`, `Variance120`

**根因**: `restricted_globals` 缺少这些函数映射

**修复**: 在 `expression/functions.py` 中注册缺失函数或修改因子表达式

### P5-4: CrossSectionalFactor `data_source` 参数重复 (3因子失败)

**位置**: `factor_batch/pipeline.py:1256`

**现象**: `TypeError: transform_relative_strength() got multiple values for argument 'data_source'`

**影响因子**: `cs_relative_strength`, `cs_gs_ivol_60`, `cs_gs_ivr_60`

**根因**: `cs_transform(data_source, data_source=self.ds)` 同时传位置和关键字参数

**修复**: 移除重复的参数传递

### P5-5: Barra `residual_volatility` index 类型不匹配

**位置**: `data/session_cache.py:1071`

**现象**: `'<' not supported between instances of 'numpy.ndarray' and 'Timestamp'`

**影响因子**: `residual_volatility`, 其他 Barra 因子

**根因**: `cached.index` 是 numpy array 而非 DatetimeIndex

**修复**: `df = cached.loc[cached.index <= pd.Timestamp(end_date)]`

### P5-6: 9个财务数据表完全为空

**位置**: 数据源层

| 表名 | 缓存symbols | 空填充 |
|------|-------------|--------|
| performance_forecast | 0 | 913 |
| audit_opinion | 0 | 913 |
| analyst_forecast | 0 | 913 |
| shareholder | 0 | 913 |
| finance_indicators | 0 | 913 |
| restricted_release | 0 | 913 |
| dividend | 21 | 892 |
| equity_pledge | 125 | 788 |
| repurchase | 245 | 668 |

**修复**: 需要 Tushare Pro API 或其他数据源补充

### P5-7: 财务因子 null 率极高

| 类型 | 2025-2026 null率 | 说明 |
|------|------------------|------|
| factors_financial | 78-81% | 季报发布延迟 |
| factors_gs_quant | ~50% | GS量化因子 |
| factors_raw | 1.82-10.44% | 技术/量价 |

**高 null 财务因子 TOP**:
- `capital_reserve_fund_per_share`: 91.68%
- `surplus_reserve_fund_per_share`: 91.68%
- `DEGM, DSRI, GMI, SGAI` (Beneish M-Score): ~94%

### P5-8: signal_* 因子 99%+ null

**说明**: 信号类因子 (signal_golden_cross, signal_wr_ob_os, signal_boll_break 等) 数据基本为空

**修复**: 改进计算逻辑或从库中移除

### P5-9: 286个因子 0% null (高质量)

```
talib_BETA_*, talib_ADXR_*, talib_APO, talib_ADOSC
volatility_20, volatility_250, parkinson_vol_20
gdp_yoy, m1_m2_gap, yield_spread_10y_1y, inflation_regime
```

---

## P4 — 因子数据质量问题 (2026-05-22 新增)

> 来源: `data_cache/tmp/factors_test` 全量数据扫描 + `factor_batch/` 代码审查

### 数据总览

| 指标 | 数值 |
|------|------|
| 总计 parquet 文件 | 5,926 (457 MB) |
| 日期范围 | 2021-04-06 ~ 2026-05-15 (1,233 个交易日) |
| 总因子值 | 6,988,048 |
| **总 NaN 率** | **35.26%** (2,463,687) |
| 异常值率 (3×IQR) | 2.51% (175,184) |
| 零值率 | 2.86% (199,864) |

### P4-1: `stack(dropna=True)` + `outer merge` 引入 35% NaN

**位置**: `factor_batch/pipeline.py:929,979,956,998`

**现象**: 每次 `panel.stack()` 默认 `dropna=True`，NaN 的 (date, symbol) 对消失。后续 `how="outer"` merge 重新创建该行但填入 NaN。这是 35% NaN 率的首要代码成因。

**影响**: 任何面板不完全稠密的因子都会引入 NaN。金融因子覆盖 symbol 集合 A、技术因子覆盖集合 B，outer merge 后两边各有多余 NaN。

**修复**:
```python
# 当前 (错误)
long_df = panel.stack().reset_index()
# 修复
long_df = panel.stack(dropna=False).reset_index()
```

### P4-2: 增量写入 outer merge 产生永久 NaN

**位置**: `factor_batch/pipeline.py:1706`

**现象**: Batch 1 写入 factor_A 覆盖 [S1,S2,S3]，Batch 2 写入 factor_B 仅覆盖 [S1,S2]。outer merge → factor_B[S3]=NaN，永不被填充。

**影响**: 多次增量运行累积永久 NaN。

**修复**: merge 后对新增列做 `fillna(df[col].median())` 或只 merge 共有 symbols。

### P4-3: 回填不做去重，增量运行产生重复行

**位置**: `factor_batch/backfill.py:99-101`

**现象**: `pd.concat` 后不 `drop_duplicates`。同一个 (symbol, date) 跨多次增量运行后出现重复行，行数指数增长。

**影响**: 下游评估/信号检测读到重复数据，结果不可预测。

**修复**:
```python
combined = pd.concat([d for d in dfs if not d.empty], ignore_index=True)
combined = combined.drop_duplicates(subset=["symbol", "date"], keep="last")  # 新增
```

### P4-4: `pd.to_numeric(errors="coerce")` 静默破坏非数值数据

**位置**: `factor_batch/data_normalize.py:187`

**现象**: 对所有因子列强制 `pd.to_numeric`，非数值列（如 label encoding、categoricals）被静默转为 NaN，然后 `dropna(axis=1, how="all")` 整列删除。

**影响**: 因子值被静默消灭，无告警。

**修复**: 检测 coercion 量并 `logger.warning`。

### P4-5: Barra 行业哑变量被错误标记为慢变回填

**位置**: `factor_batch/config.py:117`

**现象**: `barra` 类别被 `_LEGACY_MAP` 映射到 `financial` 文件组，其行业暴露（industry dummy）每日变化不应 ffill/bfill。

**影响**: 行业暴露被错误向后向前填充，破坏因子值。

**修复**: 从 `BACKFILL_CATEGORIES` 移除 `barra`，或在回填逻辑中排除行业哑变量列。

### P4-6: `raw_industry_industry` 100% NaN 死列

**位置**: `data_cache/tmp/factors_test/raw/` 下 1,211 个 parquet 文件

**现象**: `raw_industry_industry` 列在所有文件中全部为 NaN，占存储空间且无任何用途。

**影响**: 浪费存储，下游计算无意义。

**修复**: 全量扫描并删除该列。

### P4-7: 日期不在面板中时静默产生全 NaN 行

**位置**: `factor_batch/pipeline.py:970-978`

**现象**: `panel.iloc[-1:]` 回退 — 若面板为空则产生全 NaN 行，不告警。

**影响**: 部分日期因子全 NaN 但不被察觉。

**修复**: 检查结果是否全 NaN，跳过并告警。

### P4-8: 两套输出格式并存

**位置**: `factor_batch/_pipeline_io.py:20-86` vs `factor_batch/pipeline.py:1631`

**现象**: `_pipeline_io.py` 写 `{category}/YYYY/MM-DD/{col}.parquet`（每个因子一个文件），主流程写 `YYYY/MM-DD/factors_{category}.parquet`（合并文件）。两套格式并行写入同一 `output_dir`。

**影响**: 数据分散在两种目录结构，读取方需处理两种格式。2026-05-06 出现 656 列的巨型 `factors.parquet` 合并文件，包含所有 raw 数据。

**修复**: 删除 `_pipeline_io.py` 或加 `deprecated` 告警。

### 各分类 NaN/异常率明细

| 分类 | NaN 率 | 异常率 | 零值率 | 说明 |
|------|--------|--------|--------|------|
| financial | **70.79%** | 5.95% | 0.55% | 财报数据天然稀疏，`adm_exp_ratio` 92.78% |
| sentiment | 60.99% | 4.12% | 0.06% | 信号因子几乎全空 |
| gs_quant | 44.37% | 0.89% | 0.14% | 期权数据仅部分日期有 |
| raw | 22.37% | 4.27% | 0.10% | 含 P4-6 死列 |
| alpha | 19.89% | 2.01% | 0.46% | |
| market | 17.69% | 0.03% | **48.04%** | 换手率零值极高 |
| talib | 16.34% | 1.53% | 1.09% | |
| technical | 5.91% | 2.46% | 1.75% | 相对干净 |
| momentum | 7.20% | 1.91% | 0.15% | |
| return_derived | **0%** | 0.84% | 0.85% | **完美**，纯价格计算 |

### 异常值最高因子 (3×IQR)

| 因子 | 异常率 | NaN 率 |
|------|--------|--------|
| `retained_earnings` | 33.16% | 53.56% |
| `operating_profit_ttm` | 33.10% | 52.73% |
| `total_profit_ttm` | 33.10% | 52.73% |
| `net_invest_cash_flow_ttm` | 32.99% | 64.28% |
| `roic_ttm` | 19.93% | 58.44% |
| `roa_ebit_ttm` | 19.93% | 52.76% |
| `roa_ttm` | 19.87% | 58.44% |

TTM 类财务因子天然跨市值差异巨大，建议用 rank 或 winsorize 处理。

### 修复优先级

```
P4-1: stack(dropna=False)                    → 预计减少 NaN 率 35%→<20%    优先级: P0
P4-3: backfill 加 drop_duplicates            → 消除重复行膨胀               优先级: P0
P4-2: 增量 merge 保护                        → 阻止新增 NaN                 优先级: P1
P4-5: Barra 回填修复                         → 避免行业暴露误填充           优先级: P1
P4-4: pd.to_numeric 告警                     → 发现数据问题                 优先级: P2
P4-6: 删除 raw_industry_industry 死列        → 释放存储                     优先级: P2
P4-7: 日期缺失行检查                         → 阻止静默全 NaN               优先级: P2
P4-8: 统一输出格式                           → 消除两套格式并存             优先级: P3
TTM 因子 winsorize                           → 降低异常率                   优先级: P3
```

---

## P6 — 日志分析新发现 (2026-05-22 批量分析)

> 来源: 10个子agent并行分析272个factor_batch日志 + 多个compute_all_factors/backtest/factor_eval/factor_list/data_sync日志

### 数据来源统计

| 指标 | 数量 |
|------|------|
| 分析的日志文件 | 272个(factor_batch) + 多个其他 |
| ERROR级别日志 | 46条(factor_eval) + 多个其他 |
| WARNING级别日志 | 1124条(TTM) + 多个其他 |
| compute_all_factors成功率 | 89.5% (17/19类别) |
| 失败类别 | Barra, Macro |

---

### P6-1: 表达式引擎 - 负数解析缺失 (高)

**严重程度**: 高
**文件**: `analysis_v2/factors/expression/lexer.py` 第56-69行, `parser.py`
**问题**: `NUMBER` 正则只匹配正数，负数表达式如 `-CLOSE + 1` 会导致解析失败
**原因**: `-` 被识别为 OP 运算符，但解析器不处理一元负号

**修复方案**:
```python
# 在 parser.py 的 parse_factor() 开头添加:
if t[0] == "OP" and t[1] == "-":
    consume()
    operand = parse_factor()
    return FormulaNode("unary_op", "UMINUS", [operand])
```

---

### P6-2: 表达式引擎 - `_to_scalar` 空Series处理 (高)

**严重程度**: 高
**文件**: `analysis_v2/factors/expression/functions.py` 第45-49行
**问题**: 空Series时返回空Series对象而非标量，导致后续 `int()` 调用失败

**修复方案**:
```python
def _to_scalar(v: Any) -> Any:
    if isinstance(v, pd.Series):
        if len(v) > 0:
            return v.iloc[0]
        return np.nan  # 返回nan而非空Series
    return v
```

---

### P6-3: DuckDB - 超时不清理连接 (高)

**严重程度**: 高
**文件**: `analysis_v2/core/store/duckdb.py`
**问题**: 超时后 `interrupt()` 不重新创建连接，重试可能继续使用损坏连接

**修复方案**:
```python
# 在 _execute_with_retry 中，超时后关闭并重新创建:
except TimeoutError as e:
    if hasattr(self._local, 'conn') and self._local.conn:
        self._local.conn.close()
        self._local.conn = None
    raise
```

---

### P6-4: DuckDB - 缺少上下文管理器 (高)

**严重程度**: 高
**文件**: `analysis_v2/core/store/duckdb.py`
**问题**: 无法使用 `with` 语句确保连接正确关闭，可能导致连接泄漏

**修复方案**:
```python
def __enter__(self):
    return self

def __exit__(self, exc_type, exc_val, exc_tb):
    self.close()
    return False
```

---

### P6-5: DuckDB - 路径缓存竞态条件 (高)

**严重程度**: 高
**文件**: `analysis_v2/core/store/duckdb.py` `_resolve_cached`
**问题**: get和set不是原子操作，多线程可能多次解析同一路径

**修复方案**:
```python
@staticmethod
def _resolve_cached(p: Path) -> str:
    key = str(p)
    with DuckDBEngine._path_cache_lock:
        cached = DuckDBEngine._path_cache.get(key)
        if cached is not None:
            return cached
        resolved = str(p.resolve())
        DuckDBEngine._path_cache[key] = resolved
        return resolved
```

---

### P6-6: commercial_bridge - `where` 语法无效 (高)

**严重程度**: 高
**文件**: `analysis_v2/factors/commercial_bridge.py` 第434、445行
**问题**: WVAD/MAWVAD 使用 `where high != low`，但这是 Python eval 不支持的语法

**修复方案**:
```python
# WVAD改为:
"WVAD": {
    "expr": "(close - open) / (high - low).replace(0, np.nan) * volume",
}
# MAWVAD类似
```

---

### P6-7: compound因子 - AST重复编译 (高)

**严重程度**: 高
**文件**: `analysis_v2/factors/compound.py`
**问题**: 每次 compute 都重新解析和编译AST，效率低下

**修复方案**:
```python
class CompoundExpressionFactor(ExpressionFactor):
    def __init__(self, ...):
        super().__init__(...)
        # 在__init__时缓存编译结果
        self._compiled_code = compile(
            ast.parse(expression, mode="eval"),
            "<expression>", "eval"
        )

    def compute(self, ...):
        # 直接使用self._compiled_code
```

---

### P6-8: compound因子 - 循环依赖风险 (高)

**严重程度**: 高
**文件**: `analysis_v2/factors/compound.py`
**问题**: 没有循环检测，运行时会 RecursionError

**修复方案**:
```python
# 在注册时添加拓扑排序检测
def detect_cycle(name, deps, visited=None):
    if visited is None:
        visited = set()
    if name in visited:
        raise ValueError(f"Circular dependency detected: {name}")
    visited.add(name)
    for dep in deps:
        detect_cycle(dep, get_deps(dep), visited)
```

---

### P6-9: 回测 - Strategy 'run' 属性缺失 (高)

**严重程度**: 高
**文件**: `analysis_v2/cli_commands/backtest.py` 第1143行
**问题**: `strategy.run()` 调用失败，策略模式完全不可用

**修复方案**:
```python
# 检查strategy对象类型并调用正确方法:
result = strategy.execute() if hasattr(strategy, 'execute') else strategy.run()
```

---

### P6-10: data_sync - stock_daily API返回None (高)

**严重程度**: 高
**文件**: `analysis_v2/data_download/fetcher.py`
**问题**: API返回None导致 `len()` 报错，data_fetch模式完全失败

**修复方案**:
```python
raw = self._ds.get_stock_daily(...)
if raw is None:
    logger.warning("stock_daily API returned None, possible rate limit")
    continue  # 跳过而非报错
```

---

### P6-11: data_sync - block_deal_summary变量错误 (高)

**严重程度**: 高
**文件**: `analysis_v2/data_download/fetcher.py` 第1342行
**问题**: `rows` 变量未初始化就被访问，导致86个日期数据丢失

**修复方案**:
```python
result = self._upsert_write("block_deal_summary", df)
total += result if result else 0
```

---

### P6-12: 表达式引擎 - IF函数类型不一致 (中)

**文件**: `analysis_v2/factors/expression/functions.py` 第218-222行
**问题**: `true_value`/`false_value` 与 condition 长度不同可能产生意外行为
**修复**: 添加广播逻辑或类型检查

---

### P6-13: 表达式引擎 - ts_rank效率问题 (中)

**文件**: `analysis_v2/factors/expression/functions.py` 第376-381行
**问题**: `raw=False` 比 `raw=True` 慢很多
**修复**: 改为 `raw=True`

---

### P6-14: DuckDB - 日期检测过于宽松 (中)

**文件**: `analysis_v2/core/store/duckdb.py` `_looks_like_date`
**问题**: `\d{8}` 会匹配 `12345678` 等非日期数字
**修复**: 改进正则表达式

---

### P6-15: commercial_bridge - 除零风险(多处) (中)

**文件**: `analysis_v2/factors/commercial_bridge.py` 第434、445、583、773行
**问题**: WVAD、MAWVAD、money_flow_20、fifty_two_week_close_rank 存在除零风险
**修复**: 对分母添加 `replace(0, np.nan)` 或条件判断

---

### P6-16: commercial_bridge - _r函数异常处理宽松 (中)

**文件**: `analysis_v2/factors/commercial_bridge.py` 第244-259行
**问题**: 只捕获 ValueError，其他异常静默吞掉
**修复**:
```python
except Exception as e:
    logger.warning(f"Failed to register factor '{name}': {e}")
```

---

### P6-17: commercial_bridge - 私有属性直接访问 (中)

**文件**: `analysis_v2/factors/commercial_bridge.py` 第247行等
**问题**: 访问 `__aliases` 和 `__factors` 私有属性脆弱
**修复**: 使用公开方法如 `list_factors()`

---

### P6-18: compound因子 - zscore未处理NaN (中)

**文件**: `analysis_v2/factors/compound.py` 第98行
**问题**: `x.mean()` 默认 skipna=True 可能产生意外结果
**修复**: 使用 `x.mean(skipna=False)`

---

### P6-19: compound因子 - 估值失败只有debug日志 (中)

**文件**: `analysis_v2/factors/compound.py` 第422-425行
**问题**: get_valuation() 失败时只用 debug 级别，难以排查
**修复**: 改为 `logger.warning`

---

### P6-20: factor_eval - IC计算返回空 (中)

**文件**: `analysis_v2/evaluation/cli/engine.py`
**问题**: 因子通过 QualityGate 但 IC 计算返回空
**修复**: 添加详细调试日志记录每个因子失败原因

---

### P6-21: data_sync - index_daily字段映射失败 (中)

**文件**: `analysis_v2/data_download/normalizers.py`
**问题**: API 返回字段名与 schema 不一致
**修复**: 检查并更新字段映射配置

---

### P6-22: DuckDB - 冗余连接配置 (低)

- 线程/内存设置在重试循环中重复设置
- 应移至 `_get_connection()`

---

### P6-23: DuckDB - 缺少查询缓存 (低)

- 重复查询相同数据时性能浪费

---

### P6-24: commercial_bridge - historical_sigma缺少年化处理 (低)

- 应乘以 `sqrt(252)`

---

### P6-25: commercial_bridge - 代码重复 (低)

- BIAS/VEMA/TVMA 等因子定义重复，可使用生成函数

---

### P6-26: compound因子 - 子列匹配可能错误 (低)

- 优先匹配更长名称的因子

---

### P6-27: data_sync - high < close数据质量 (低)

- 3行数据异常

---

### 日志问题汇总(需数据层修复)

| 问题 | 影响范围 | 根本原因 | 解决方案 |
|------|----------|----------|----------|
| TTM计算不正确 | 111个财务因子 | 只有年报数据(12月) | 切换到季度财务数据 |
| 指数成分股回退到未来日期 | 所有按指数评估 | 历史成分股未存储 | 实现历史成分股存储 |
| shibor_beta参数缺失 | 宏因子失败 | get_macro_indicator()调用缺少参数 | 补充 indicator_type |
| finance_indicators 100%缺失 | 多个因子不可用 | Tushare API权限问题 | 检查API订阅 |
| Barra/Macro超时 | 2个类别失败 | 计算量大 | 优化或增加超时 |
| talib BETA/CORREL缺少数据 | 技术因子失败 | high/low数据未提供 | 检查数据源配置 |
| analyst_forecast全缺失 | 913只股票 | 需要Tushare Pro | 订阅或使用替代数据 |

---

### P6 新问题修复优先级排序

```
P6-1 ~ P6-11: P0 级别 (高优先级)
P6-12 ~ P6-21: P1 级别 (中优先级)
P6-22 ~ P6-27: P2 级别 (低优先级)
```

---

### 验证方式

1. 运行测试: `pytest tests/ -v`
2. 运行ruff检查: `ruff check analysis_v2/`
3. 运行mypy: `mypy analysis_v2/`
4. 执行回测: `analysis-v2 backtest --strategy test --start 2025-01 --end 2025-03`
5. 因子计算: `analysis-v2 factor-batch --categories barra --dry-run`
