# 刁钻角度测试用例报告

> Status: frozen

**执行时间**: 2026-05-18 17:25 UTC
**测试文件**: `tests/test_edge_case_20260518.py`
**测试框架**: 自定义 runner（无 pytest 依赖）

---

## 选择的测试角度

本次测试选择了 3 个此前测试套件完全未覆盖的角度：

### 角度 1: 连续涨停/跌停后的技术指标溢出

**选择原因**: A 股市场特有的涨跌停制度（±10% 每日限价）会导致极端的价格序列。当股票连续 20+ 天涨停时，价格呈指数增长，RSI、MACD、布林带等技术指标面临独特的数值压力。此前测试覆盖了全 NaN、全 inf、全 0，但未测试"所有值都不同且以固定增长率变化"的场景——这比全相同值更危险，因为 rolling std 不为 0，所有计算路径都被激活。

### 角度 2: 表达式引擎防崩溃

**选择原因**: `factors/expression/` 模块是公式编译和求值的核心引擎，支持 MyLanguage 语法和 Python 表达式两种前端。它包含编译器、求值器、安全校验器等组件，但此前完全没有任何 edge case 测试。公式中除以 0、REF 越界引用、深层嵌套 IF、空数据求值等场景都是高风险区域。

### 角度 3: 多股票面板极端数据

**选择原因**: `factors/batch_compute.py` 提供了对 MultiIndex (date, symbol) DataFrame 进行批量因子计算的函数。此类函数涉及 groupby 操作，在单行/单组、跨数量级价格区间、部分列全 NaN 等退化场景下容易出现静默失败。

---

## 测试结果摘要

| 测试类 | 通过 | 失败 | 错误 | 总计 |
|--------|------|------|------|------|
| TestLimitUpDownCascadeIndicators | 9 | 0 | 0 | 9 |
| TestFormulaExpressionEdgeCases | 8 | 1 | 2 | 11 |
| TestMultiSymbolPanelDegenerateCases | 1 | 0 | 8 | 9 |
| **总计** | **18** | **1** | **10** | **29** |

---

## 各测试用例详情

### 测试 1: 连续涨停/跌停后的指标溢出 (9/9 通过)

| 测试用例 | 测试内容 | 预期行为 | 实际结果 |
|----------|----------|----------|----------|
| `test_rsi_limit_up_approaches_100` | RSI 在 30 天连续涨停后 | RSI 应接近 100，不超出 [0, 100] | **PASS** — RSI 正确接近 100 |
| `test_rsi_limit_down_approaches_0` | RSI 在 30 天连续跌停后 | RSI 应接近 0，不产生负值 | **PASS** — RSI 正确接近 0 |
| `test_macd_limit_up_extreme` | MACD 在连续涨停后 | DIF 应为大正值，无 inf | **PASS** — 无溢出 |
| `test_macd_limit_down_extreme` | MACD 在连续跌停后 | DIF 应为大负值，无 inf | **PASS** — 无溢出 |
| `test_bollinger_on_limit_up_constantly_expanding` | 布林带在连续涨停后 | 带宽扩展但有限，upper≥mid≥lower | **PASS** — 排序正确 |
| `test_ema_on_limit_up_no_overflow` | EMA 在 200 天极低价（1e-10）涨停后 | 无 underflow | **PASS** — EMA 保持正值 |
| `test_atr_on_limit_up_series` | ATR 在涨停序列上 | ATR > 0，无 inf | **PASS** — 正常 |
| `test_cci_on_limit_up_series` | CCI 在连续涨停后 | 可能极端但有限 | **PASS** — 无 inf |
| `test_mfi_on_limit_up_with_normal_volume` | MFI 在涨停+正常成交量下 | 应在 [0, 100] 范围 | **PASS** — 范围正确 |

**结论**: 所有 9 个技术指标在连续涨停/跌停极端场景下表现良好，未发现溢出、inf 或静默错误。

### 测试 2: 表达式引擎防崩溃 (8 通过 / 1 失败 / 2 环境错误)

| 测试用例 | 测试内容 | 预期行为 | 实际结果 |
|----------|----------|----------|----------|
| `test_formula_division_by_zero_constant` | 公式 `CLOSE / 0` | 不应抛异常 | **ERROR** — duckdb 缺失（环境问题） |
| `test_formula_ref_past_data_boundary` | `REF(CLOSE, 100)` 在 5 行数据上 | 返回全 NaN，不崩溃 | **PASS** — 正确处理 |
| `test_formula_on_empty_dataframe` | 空 DataFrame 上计算公式 | 返回空 Series | **PASS** — 正确处理 |
| `test_formula_on_single_row_dataframe` | 单行数据上计算公式 | 返回单值结果 | **PASS** — 正确处理 |
| `test_formula_nested_if_chain_deep` | 10 层嵌套 IF 条件 | 不触发递归错误 | **PASS** — 正确求值 |
| `test_formula_log_of_negative` | `LN(CLOSE - 200)` | 产生 NaN，不抛异常 | **PASS** — 正确处理 |
| `test_formula_sqrt_of_negative` | `SQRT(CLOSE - 200)` | 产生 NaN，不抛异常 | **PASS** — 正确处理 |
| `test_formula_compile_validation_on_empty_string` | 空字符串公式验证 | 应返回 invalid | **ERROR** — duckdb 缺失（环境问题） |
| `test_formula_evaluate_on_all_nan_data` | close 全 NaN 时求值 | 返回全 NaN | **PASS** — 正确处理 |
| `test_formula_pow_large_exponent` | `POW(CLOSE, 1000)` | 不抛溢出异常 | **PASS** — 正确处理 |
| `test_panel_expression_with_unsafe_code_rejected` | `exec('print(1)')` 安全检查 | 应被标记为 unsafe | **FAIL** — 见下方分析 |

#### 发现: `is_safe()` 白名单绕过 ⚠️

**问题**: `is_safe("exec('print(1)')")` 返回 `True`，将危险的函数调用标记为安全。

**根因**: `is_safe()` 在 `evaluator.py:241` 中仅检查 AST 节点类型是否在白名单 `_PANEL_ALLOWED_NODES` 中。`exec('print(1)')` 的 AST 为 `Expression → Call → Name('exec')`，所有节点类型（Expression, Call, Name, Constant）都在白名单中。函数不检查具体的函数名称。

**实际风险**: 低。因为 `evaluate_panel_expression` 在实际执行时使用 `{"__builtins__": {}}` 作为全局命名空间，`exec` 不可用。但 `is_safe()` 的语义与行为不一致——它声称检查安全性，但放行了危险函数名。

**建议**: 在 `is_safe()` 中添加函数名黑名单，至少包含 `eval`, `exec`, `compile`, `open`, `__import__`, `globals`, `locals` 等。

### 测试 3: 多股票面板极端数据 (0 通过 / 8 环境错误)

所有 8 个 `TestMultiSymbolPanelDegenerateCases` 测试因 `ModuleNotFoundError: No module named 'duckdb'` 而错误终止。`analysis_v2.factors.batch_compute` 模块的导入链最终触发 `core/store/duckdb.py` 导入，当前 VM 环境未安装 duckdb。

**测试设计验证**: 测试代码结构正确，导入路径有效，测试逻辑合理。在完整环境中应能正常执行。

**设计的测试场景**:
- `compute_ma`/`compute_ema` 在 50 只股票 × 1 行数据上
- `compute_rsi` 在 2 只股票 × 2 行数据上
- 价格区间跨越 4 个数量级（1 元 vs 5000 元）的因子计算
- 部分股票全 NaN close 列的批量计算
- 全零 volume 的批量 OBV/vol_ratio
- 空 MultiIndex DataFrame
- 单股票 MultiIndex DataFrame

---

## 发现的 Bug

### Bug 1: `is_safe()` 白名单绕过 (P2)

| 属性 | 值 |
|------|-----|
| **严重等级** | P2（实际风险低但信任边界模糊） |
| **位置** | `factors/expression/evaluator.py:241` `is_safe()` |
| **复现** | `is_safe("exec('print(1)')")` → True |
| **影响** | `is_safe()` 未能拒绝危险函数调用，依赖 `__builtins__: {}` 兜底 |

**问题代码**:
```python
def is_safe(expr: str) -> bool:
    tree = ast.parse(expr, mode="eval")
    for node in ast.walk(tree):
        if type(node) not in _PANEL_ALLOWED_NODES:
            return False
        # 缺少: 检查 Call 节点的 func 是否为危险函数名
    return True
```

**建议修复**: 在 Call 节点检查中添加函数名验证。

---

## 代码薄弱环节分析

1. **`is_safe()` 安全性检查不完整** — 仅做结构白名单，不做语义检查。虽然 `evaluate_panel_expression` 有 `{"__builtins__": {}}` 兜底，但 `is_safe()` 作为独立 API 可能被其他代码路径调用而未加保护。

2. **表达式引擎缺乏独立测试** — `factors/expression/` 目录下 7 个文件，仅 `tests/formula/test_compiler.py` 有正常路径测试，没有任何边缘条件测试。

3. **batch_compute 重度依赖完整环境** — 简单的因子计算需要导入 duckdb、cache、store 等全套基础设施，导致轻量测试无法进行。考虑将纯计算部分与存储/缓存解耦。

4. **指标层质量良好** — 9 个连续涨停/跌停测试全部通过，说明 `indicators/indicators.py` 的数值鲁棒性较好，RSI、MACD、布林带等核心指标边界处理得当。

---

## 环境说明

测试在隔离的 git worktree 中执行（基于 main branch，commit `121df0d`）。duckdb 缺失导致 10 个测试无法执行，原因是 VM 环境未安装完整的项目依赖。1 个语义级 bug 被成功发现，18 个测试通过。

测试文件位置: `tests/test_edge_case_20260518.py`
