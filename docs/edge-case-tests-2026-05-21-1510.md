# 边界测试报告 - 表达式引擎与 Parser
**日期**: 2026-05-21  
**测试人员**: Agent (Scheduled Task)  
**测试角度**: 表达式引擎（Lexer、Parser、Evaluator、AST 验证、Panel 安全）

---

## 1. 测试角度选择

选择了**表达式引擎**作为测试目标，原因如下：
- 表达式求值是量化系统的核心基础设施
- 直接处理用户输入的公式/表达式
- 安全漏洞（如代码注入）可能导致严重后果
- 与已有 edge case 测试（主要是技术指标）不重复

### 角度池分析
- 已有测试覆盖：技术指标（MA, RSI, MACD 等）、数据类型、极端数值
- **未覆盖**：表达式解析、AST 安全验证、Panel 表达式安全

---

## 2. 测试用例摘要

### 测试类别 1: Lexer 词法分析器边界条件

| 测试 | 描述 | 预期 | 实际 | 结果 |
|------|------|------|------|------|
| `test_empty_expression_tokenize` | 空字符串 | 返回 [] | 返回 [] | PASS |
| `test_whitespace_only_tokenize` | 仅空白字符 | 返回 [] | 返回 [] | PASS |
| `test_scientific_notation_number` | 科学计数法 1.5e-10 | 正确解析 | 正确解析 | PASS |
| `test_negative_number_tokenize` | 负数 -42 | OP + NUMBER | OP + NUMBER | PASS |
| `test_dot_prefixed_number_rejected` | .5 开头小数 | 报错 | 报 Unexpected character | PASS |

### 测试类别 2: Parser 语法分析器边界条件

| 测试 | 描述 | 预期 | 实际 | 结果 |
|------|------|------|------|------|
| `test_parse_empty_tokens` | 空 token 列表 | 报错 | 报 Unexpected end | PASS |
| `test_unbalanced_right_parentheses` | 多个右括号 | 报错 | 报 Unexpected tokens | PASS |
| `test_missing_comma_between_args` | 缺少逗号 | 报错 | 报 Expected COMMA | PASS |
| `test_extra_tokens_after_expression` | 多余 token | 报错 | 报 Unexpected tokens | PASS |
| `test_invalid_operator_combination` | ++ 操作符 | 报错 | 报 Unexpected token | PASS |
| `test_nested_function_call_depth` | 5 层嵌套 | 正确解析 | 正确解析 | PASS |
| `test_logical_operators_conversion` | && 转换为 & | 正确 | 正确 | PASS |
| `test_parser_bug_unbalanced_left_paren` | 缺少右括号 | **报错** | **不报错** | **FAIL (BUG)** |

### 测试类别 3: AST 验证

| 测试 | 描述 | 预期 | 实际 | 结果 |
|------|------|------|------|------|
| `test_private_attribute_rejected` | `df._private` | 报错 | 报私有属性 | PASS |
| `test_lambda_rejected` | lambda 表达式 | 报错 | 报禁止 | PASS |
| `test_function_def_rejected` | def 函数定义 | 报错 | 报禁止 | PASS |
| `test_ast_validate_bug_exec` | exec() 调用 | **报错** | **不报错** | **FAIL (BUG)** |
| `test_ast_validate_bug_import` | __import__() | **报错** | **不报错** | **FAIL (BUG)** |

### 测试类别 4: Panel is_safe() 安全检查

| 测试 | 描述 | 预期 | 实际 | 结果 |
|------|------|------|------|------|
| `test_safe_check_import_rejected` | import os | False | False | PASS |
| `test_safe_check_subscript_allowed` | df['close'] | True | 正确 | PASS |
| `test_panel_safe_bug_exec` | exec('...') | **False** | **True** | **FAIL (BUG)** |
| `test_panel_safe_bug_open` | open('...') | **False** | **True** | **FAIL (BUG)** |

### 测试类别 5: Evaluator 求值器

| 测试 | 描述 | 预期 | 实际 | 结果 |
|------|------|------|------|------|
| `test_division_by_zero_returns_nan` | close / 0 | 返回 nan | inf 被替换为 nan | PASS |
| `test_large_result_clipped` | close * 1e20 | 裁剪到 1e15 | 正确裁剪 | PASS |
| `test_build_context_includes_shortcuts` | 上下文包含 C/O/H/L/V | 全包含 | 全包含 | PASS |

---

## 3. 发现的 Bug 列表

### BUG 1: Parser 接受不平衡的括号

**位置**: `analysis_v2/factors/expression/parser.py`

**问题**: 表达式 `(CLOSE + OPEN`（缺少右括号）被成功解析为 `(close + open)` 而不报错。

**影响**: 
- 用户输入不完整的表达式不会得到即时反馈
- 可能导致后续计算结果不符合预期
- 错误的公式会静默通过

**复现**:
```python
tokens = tokenize("(CLOSE + OPEN")
result = parse(tokens)
print(result.to_python())  # 输出: (close + open)
```

**根因**: `parse_factor()` 中对括号的处理逻辑不完整，没有在表达式结束时检查是否所有括号都已匹配。

---

### BUG 2: AST 验证不拦截危险的 Builtin 函数

**位置**: `analysis_v2/factors/expression/evaluator.py` 中的 `_validate_ast()` 函数

**问题**: 以下危险函数没有被 `_AST_FORBIDDEN` 拦截：
- `exec()`
- `__import__()`
- `open()`
- `eval()`
- `locals()`
- `globals()`

**影响**:
- 虽然 `__builtins__` 被限制，但这些函数通过其他方式仍可能被利用
- Panel 模式的 `is_safe()` 函数也存在同样问题

**复现**:
```python
# 表达式求值
evaluate_expression('exec("print(1)")', df)  # 不报错

# Panel 模式
is_safe("exec('print(1)')")  # 返回 True (应该返回 False)
```

**根因**: `_AST_FORBIDDEN` 只包含了 AST 节点类型（Import, FunctionDef 等），但没有包含特定的危险函数调用。

---

### BUG 3: Panel is_safe() 白名单不完整

**位置**: `analysis_v2/factors/expression/evaluator.py` 中的 `_PANEL_ALLOWED_NODES`

**问题**: `is_safe()` 函数使用白名单验证 AST 节点，但允许了任何函数调用（包括危险函数）。

**影响**: Panel 模式下用户可以执行任意代码

**根因**: `is_safe()` 只验证了 AST 节点类型和调用方式，但没有验证函数名。

---

## 4. 代码薄弱环节分析

### 4.1 表达式引擎整体架构

**问题**:
1. Lexer/Parser/Evaluator 三层分离，但验证不一致
2. Parser 阶段的验证较弱，主要依赖顶层表达式解析
3. AST 验证与 Parser 验证没有关联

**建议**:
- 在 Parser 阶段添加括号平衡检查
- 统一 AST 验证逻辑，不要在多个地方重复定义

### 4.2 安全模型

**问题**:
1. 当前安全模型依赖 `__builtins__ = {}` 的限制，但这不是银弹
2. `is_safe()` 的白名单过于宽松
3. 没有函数名黑名单

**建议**:
- 添加函数名黑名单（`exec`, `eval`, `open`, `__import__`, `locals`, `globals` 等）
- 在 `is_safe()` 中检查函数名，不仅仅是节点类型
- 考虑使用 ` RestrictedUnpickler` 等更安全的反序列化方式

### 4.3 错误处理

**问题**:
- Parser 对于不完整表达式的处理不一致
- 某些边界情况会静默失败而不是抛出明确错误

**建议**:
- 在 Parser 中添加"括号栈"来跟踪括号平衡
- 在表达式结束时检查是否有未匹配的括号

---

## 5. 测试文件位置

- 测试文件: `tests/test_edge_case_20260521.py`
- 报告文件: `docs/edge-case-tests-2026-05-21-1510.md`

---

## 6. 附录：测试环境

- Python: 3.x
- numpy: 2.2.6
- pandas: 2.3.3
- 测试方法: 直接加载模块单元测试（绕过完整依赖链）
