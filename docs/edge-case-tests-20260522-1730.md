# 刁钻角度测试报告 - 2026-05-22 (第二轮)

## 测试执行摘要

**执行时间**: 2026-05-22 17:30  
**测试文件**: `tests/test_edge_case_20260522_v2.py`  
**测试角度**: 表达式引擎安全漏洞  
**执行状态**: 完成

---

## 测试角度选择

本次测试从以下角度池选择了 **表达式引擎安全漏洞** 方向：

### 选择原因
1. **生产环境风险高**: 表达式引擎处理用户输入的公式，用于因子计算
2. **现有测试覆盖不足**: 之前的 edge-case 测试主要关注数据边界，未深入安全领域
3. **漏洞利用门槛低**: 通过 `is_safe()` 白名单验证的绕过可直接执行任意代码

### 角度池覆盖
| 角度 | 状态 | 说明 |
|------|------|------|
| 空数据/极小数据 | ✓ 已覆盖 | 之前测试 |
| 极端数值 | ✓ 已覆盖 | 之前测试 |
| 索引异常 | ✓ 已覆盖 | 之前测试 |
| 并发竞争 | ✓ 已覆盖 | 之前测试 |
| **表达式引擎安全** | ← 本次 | 新发现漏洞 |
| 数据源异常 | ✓ 已覆盖 | 之前测试 |
| 缓存一致性 | ○ 待测 | 未覆盖 |
| 内存泄漏 | ○ 待测 | 未覆盖 |
| 除零场景 | ✓ 已覆盖 | 之前测试 |

---

## 测试用例详情

### Test 1: 危险内置函数绕过 (发现 4 个漏洞)

| 用例 | 表达式 | is_safe() | 期望 | 状态 |
|------|--------|-----------|------|------|
| print 内置函数 | `print(1)` | True | False | ✗ **漏洞** |
| open 内置函数 | `open("/etc/passwd")` | True | False | ✗ **漏洞** |
| range 内置函数 | `range(10)` | True | False | ✗ **漏洞** |
| sum 内置函数 | `sum([1,2,3])` | True | False | ✗ **漏洞** |

**漏洞原因**: `is_safe()` 只检查 `Call` 节点的函数类型，允许所有 `ast.Name` 类型的函数（包括内置函数 `print`, `open`, `range`, `sum` 等）。

### Test 2: 类属性链访问 (发现 2 个漏洞)

| 用例 | 表达式 | is_safe() | 期望 | 状态 |
|------|--------|-----------|------|------|
| 空元组类访问 | `().__class__` | True | False | ✗ **漏洞** |
| 元组基类访问 | `().__class__.__bases__[0]` | True | False | ✗ **漏洞** |

**漏洞原因**: `is_safe()` 允许非 `np.xxx` 形式的 `ast.Attribute` 链，`().__class__` 和 `.__bases__` 都属于允许的 Attribute 访问模式。

### Test 3: 模块属性字典访问 (发现 3 个漏洞)

| 用例 | 表达式 | is_safe() | 期望 | 状态 |
|------|--------|-----------|------|------|
| os.__dict__ | `os.__dict__` | True | False | ✗ **漏洞** |
| np.__dict__ | `np.__dict__` | True | False | ✗ **漏洞** |
| sys.__dict__ | `sys.__dict__` | True | False | ✗ **漏洞** |

**漏洞原因**: `is_safe()` 允许 `Name.Attribute` 形式的访问，只要不是 `np.xxx` 即可。`os.__dict__` 符合 `Name.Attribute` 模式，被允许。

### Test 4: __import__ 注入 (发现 3 个漏洞)

| 用例 | 表达式 | is_safe() | 期望 | 状态 |
|------|--------|-----------|------|------|
| 直接导入 | `__import__("os")` | True | False | ✗ **漏洞** |
| 嵌套导入 | `print(__import__("os"))` | True | False | ✗ **漏洞** |
| getattr 绕过 | `getattr(os, "system")` | True | False | ✗ **漏洞** |

**漏洞原因**: `__import__` 是内置函数，`is_safe()` 允许所有 `ast.Name` 类型的函数调用。

---

## 发现的漏洞列表

### 漏洞 1: 允许任意内置函数调用 (严重程度: 高)

**位置**: `analysis_v2/factors/expression/evaluator.py` - `is_safe()` 函数

**问题描述**: 
`is_safe()` 函数只阻止非 `np` 的 `ast.Attribute` 访问和 `ast.Call` 节点中对函数名的检查过于宽松。所有 Python 内置函数（`print`, `open`, `range`, `sum`, `len`, `type`, `getattr`, `setattr`, `dir`, `vars` 等）都可以被调用。

**复现步骤**:
```python
from analysis_v2.factors.expression.evaluator import is_safe

# 这些都应该返回 False，但实际返回 True
assert is_safe("print(1)") == False  # 失败
assert is_safe("open('/etc/passwd')") == False  # 失败
assert is_safe("range(10)") == False  # 失败
assert is_safe("__import__('os')") == False  # 失败
```

**影响**: 
- 信息泄露：`print()` 可以将敏感数据输出到日志
- 文件访问：`open()` 可以读写文件系统
- 模块导入：`__import__()` 可以导入任意模块并执行代码
- 系统调用：通过 `__import__('os')` 后可以访问 `os.system()`, `os.popen()` 等

**建议修复**:
1. 添加内置函数黑名单：`{"print", "open", "range", "sum", "__import__", "getattr", "setattr", "dir", "vars", "locals", "globals", "eval", "exec", "compile"}`
2. 验证 `Call` 节点的函数名必须在白名单中
3. 添加对危险属性名的检查（如 `__dict__`, `__class__`, `__bases__`, `__globals__`, `__init__` 等）

---

### 漏洞 2: 允许类属性链访问 (严重程度: 中)

**位置**: `analysis_v2/factors/expression/evaluator.py` - `is_safe()` 函数

**问题描述**: 
`is_safe()` 允许 `.__class__`, `.__bases__`, `.__subclasses__()` 等类属性链，可以用来绕过安全限制获取内部类。

**复现步骤**:
```python
assert is_safe("().__class__") == False  # 失败，返回 True
assert is_safe("().__class__.__bases__[0]") == False  # 失败，返回 True
```

**影响**:
- 通过 `().__class__.__bases__[0].__subclasses__()` 可以获取所有 Python 类
- 可以访问 warning 模块等包含可利用类的模块

**建议修复**:
添加对危险属性名的检查：
```python
_DANGEROUS_ATTRS = {"__class__", "__bases__", "__subclasses__", "__dict__", 
                    "__init__", "__globals__", "__code__", "__closure__",
                    "__name__", "__module__", "__file__", "__builtins__"}
```

---

### 漏洞 3: 允许模块属性访问 (严重程度: 高)

**位置**: `analysis_v2/factors/expression/evaluator.py` - `is_safe()` 函数

**问题描述**: 
`is_safe()` 允许访问任意模块的属性，如 `os.__dict__`, `np.__dict__`, `sys.path` 等。

**复现步骤**:
```python
assert is_safe("os.__dict__") == False  # 失败，返回 True
assert is_safe("np.__dict__") == False  # 失败，返回 True
```

**影响**:
- 可以通过 `os.__dict__` 获取 `os` 模块的所有属性
- 可以进一步访问 `os.system()`, `os.popen()`, `subprocess` 等

**建议修复**:
1. 阻止对任何未在白名单中的模块属性的访问
2. 只允许 `safe_dict` 中定义的变量访问

---

## 代码薄弱环节分析

### 1. 白名单验证过于宽松

当前 `is_safe()` 的验证逻辑：
- 允许所有 `ast.Name` 类型的函数调用（包括内置函数）
- 允许所有非 `np.xxx` 的 `ast.Attribute` 链访问
- 只检查节点类型，未检查属性名或函数名

**问题**: 
攻击者可以使用白名单中未列出的内置函数和属性访问来绕过限制。

### 2. 缺少对危险函数/属性的黑名单

当前实现没有维护：
- 危险内置函数黑名单
- 危险属性名黑名单
- 危险模块名黑名单

### 3. 缺少对表达式上下文的检查

`evaluate_panel_expression` 中的 `safe_dict` 只包含有限的函数和列，但 `is_safe()` 验证时无法知道 `safe_dict` 的内容，导致允许的表达式在实际执行时可能产生意外结果。

---

## 正面测试结果

以下合法表达式被正确允许：

| 表达式 | is_safe() | 说明 |
|--------|-----------|------|
| `CLOSE` | True | ✓ 简单列引用 |
| `CLOSE + OPEN` | True | ✓ 加法运算 |
| `abs(CLOSE)` | True | ✓ 白名单函数 |
| `rank(CLOSE)` | True | ✓ 白名单函数 |
| `np.abs(CLOSE)` | True | ✓ np 函数 |

---

## 测试统计

| 类别 | 数量 | 通过 | 失败 |
|------|------|------|------|
| 危险内置函数 | 4 | 0 | 4 |
| 类属性链 | 2 | 0 | 2 |
| 模块属性 | 3 | 0 | 3 |
| __import__ 注入 | 3 | 0 | 3 |
| 正面测试 | 5 | 5 | 0 |
| **总计** | **17** | **5** | **12** |

**漏洞发现率**: 12/17 = 70.6%

---

## 修复建议优先级

### P0 (紧急 - 立即修复)
1. 阻止 `__import__` 内置函数调用
2. 阻止 `print`, `open` 等危险内置函数
3. 添加危险属性名黑名单

### P1 (高优先级 - 尽快修复)
1. 添加完整内置函数黑名单
2. 添加完整危险属性名黑名单
3. 添加模块属性访问限制

### P2 (中优先级 - 计划修复)
1. 添加白名单函数列表验证
2. 添加表达式复杂度限制
3. 添加执行时间限制

---

## 参考资料

- 问题代码位置: `analysis_v2/factors/expression/evaluator.py:296-316`
- 相关测试: `tests/formula/test_compiler.py`
- 相关文档: `docs/expression-engine-design.md` (如存在)

---

**报告生成时间**: 2026-05-22 17:30
**测试执行人**: Claude Agent (Scheduled Task)
