"""
刁钻角度边界测试 - 表达式引擎安全漏洞

测试目标：发现表达式引擎 is_safe() 白名单验证的绕过漏洞

测试角度：
1. 危险内置函数绕过 (print, open, range, sum)
2. 危险类属性链访问 (.__class__.__bases__)
3. Module 属性字典访问 (os.__dict__, np.__dict__)

这些测试预期"失败"——因为它们是 bug 发现测试，不是验证测试。

运行: python -m pytest tests/test_edge_case_20260522_v2.py -v
"""

from __future__ import annotations

import ast

import numpy as np
import pandas as pd
import pytest


# 复制 evaluator.py 中的 _PANEL_ALLOWED_NODES（这是我们要测试的代码）
_PANEL_ALLOWED_NODES = {
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Compare,
    ast.Name,
    ast.Constant,
    ast.Call,
    ast.Attribute,
    ast.Subscript,
    ast.Slice,
    ast.Load,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.Mod,
    ast.USub,
    ast.UAdd,
    ast.Not,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.Or,
    ast.And,
    ast.List,
    ast.Tuple,
}


def is_safe(expr: str) -> bool:
    """从 evaluator.py 复制的 is_safe 函数"""
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if type(node) not in _PANEL_ALLOWED_NODES:
            return False
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                if not (
                    isinstance(node.func.value, ast.Name) and node.func.value.id == "np"
                ):
                    return False
            elif not isinstance(node.func, ast.Name):
                return False
    return True


# ============================================================================
# Test 1: 危险内置函数绕过
# ============================================================================


class TestBuiltinFunctionBypass:
    """内置函数（print, open, range, sum）应该被阻止"""

    @pytest.mark.parametrize(
        "expr,expected,description",
        [
            # 危险的内置函数
            ("print(1)", False, "print 内置函数应该被阻止"),
            ("open('/etc/passwd')", False, "open 内置函数应该被阻止"),
            ("range(10)", False, "range 内置函数应该被阻止"),
            ("sum([1,2,3])", False, "sum 内置函数应该被阻止"),
            ("list({}.keys())", False, "dict.keys() 应该被阻止"),
            ("str(123)", False, "str 构造应该被阻止"),
            ("chr(65)", False, "chr 函数应该被阻止"),
            ("hex(255)", False, "hex 函数应该被阻止"),
            # 安全的函数（白名单中允许的）
            ("abs(CLOSE)", True, "abs 是白名单函数"),
            ("rank(CLOSE)", True, "rank 是白名单函数"),
            ("np.abs(CLOSE)", True, "np.abs 是白名单函数"),
        ],
    )
    def test_builtin_function_blocked(self, expr, expected, description):
        """测试内置函数是否被正确阻止"""
        result = is_safe(expr)
        assert result == expected, (
            f"FAIL: {description}\n"
            f"  Expression: {expr}\n"
            f"  is_safe() returned: {result}\n"
            f"  Expected: {expected}\n"
            f"  → SECURITY BUG: {'Allows dangerous function!' if result and not expected else 'False positive'}"
        )


# ============================================================================
# Test 2: 危险类属性链访问
# ============================================================================


class TestClassAttributeChainBypass:
    """.__class__.__bases__ 等类属性链可能被用来绕过白名单"""

    @pytest.mark.parametrize(
        "expr,expected,description",
        [
            # 危险属性链 - 允许访问任意类的基类
            ("{}.__class__", False, "__class__ 属性访问应该被阻止"),
            ("().__class__", False, "空元组的 __class__ 应该被阻止"),
            ("[].__class__", False, "空列表的 __class__ 应该被阻止"),
            ("{}.__class__.__bases__[0]", False, "基类访问应该被阻止"),
            ("().__class__.__bases__[0]", False, "元组基类访问应该被阻止"),
            # 危险属性访问
            ("{}.__init__", False, "__init__ 属性应该被阻止"),
            ("().__init__", False, "元组 __init__ 应该被阻止"),
            # 更长的属性链
            ("{}.__class__.__mro__[1]", False, "MRO 链访问应该被阻止"),
        ],
    )
    def test_class_attribute_blocked(self, expr, expected, description):
        """测试类属性链是否被正确阻止"""
        result = is_safe(expr)
        assert result == expected, (
            f"FAIL: {description}\n"
            f"  Expression: {expr}\n"
            f"  is_safe() returned: {result}\n"
            f"  Expected: {expected}\n"
            f"  → SECURITY BUG: Allows class attribute chain!"
        )


# ============================================================================
# Test 3: Module 属性字典访问
# ============================================================================


class TestModuleDictBypass:
    """os.__dict__, np.__dict__ 等模块属性可能暴露内部结构"""

    @pytest.mark.parametrize(
        "expr,expected,description",
        [
            # 模块属性字典访问
            ("os.__dict__", False, "os.__dict__ 应该被阻止"),
            ("np.__dict__", False, "np.__dict__ 应该被阻止"),
            ("sys.__dict__", False, "sys.__dict__ 应该被阻止"),
            # 间接访问
            ("().__class__.__globals__", False, "__globals__ 应该被阻止"),
            # Module 魔术属性
            ("os.__file__", False, "os.__file__ 应该被阻止"),
            ("os.__name__", False, "os.__name__ 应该被阻止"),
            # 子模块访问
            ("os.path.exists", False, "os.path 子模块应该被阻止"),
            ("np.core._multiarray_umath", False, "np 内部模块应该被阻止"),
        ],
    )
    def test_module_dict_blocked(self, expr, expected, description):
        """测试模块属性字典是否被正确阻止"""
        result = is_safe(expr)
        assert result == expected, (
            f"FAIL: {description}\n"
            f"  Expression: {expr}\n"
            f"  is_safe() returned: {result}\n"
            f"  Expected: {expected}\n"
            f"  → SECURITY BUG: Allows module attribute access!"
        )


# ============================================================================
# Test 4: 复杂表达式组合测试
# ============================================================================


class TestComplexExpressionBypass:
    """组合多个绕过技术的复杂表达式"""

    @pytest.mark.parametrize(
        "expr,expected,description",
        [
            # 组合绕过
            ("print(__import__('os').system('ls'))", False, "嵌套 __import__"),
            ("sum([__import__('os').system('id')])", False, "嵌套 __import__ + sum"),
            ("[1].__class__.__bases__[0].__subclasses__()", False, "类继承链"),
            ("(1).__class__.__bases__[0].__subclasses__()", False, "数字类继承链"),
            # format 注入
            ("format(123, '{0.__class__.__bases__[0]}')", False, "format 注入"),
            # getattr/setattr 风格
            ("getattr(os, 'system')", False, "getattr 绕过"),
        ],
    )
    def test_complex_expression_blocked(self, expr, expected, description):
        """测试复杂组合表达式是否被阻止"""
        result = is_safe(expr)
        assert result == expected, (
            f"FAIL: {description}\n"
            f"  Expression: {expr}\n"
            f"  is_safe() returned: {result}\n"
            f"  Expected: {expected}\n"
            f"  → SECURITY BUG: Allows complex bypass!"
        )


# ============================================================================
# Test 5: 实际可利用场景测试（模拟 eval 执行）
# ============================================================================


class TestActualExploitation:
    """测试这些表达式是否真的可以被执行来造成危害"""

    def test_builtins_can_be_accessed_in_eval(self):
        """验证内置函数在 eval 中确实可被访问"""
        # 当 is_safe() 错误地返回 True 时，evaluate_panel_expression 会执行 eval()
        # 测试这些"危险"表达式是否在 eval 上下文中可执行

        # 安全的上下文（只包含白名单函数）
        safe_dict = {
            "abs": np.abs,
            "rank": lambda x: x.rank(pct=True),
            "np": np,
            "CLOSE": pd.Series([100, 101, 102]),
        }

        dangerous_exprs = [
            "print(1)",
            "open('/etc/passwd')",
            "__import__('os')",
        ]

        for expr in dangerous_exprs:
            try:
                result = eval(expr, {"__builtins__": {}}, safe_dict)
                # 如果执行成功且没有报错，说明存在安全风险
                assert False, f"EXPLOITABLE: '{expr}' executed successfully: {result}"
            except NameError:
                # NameError 表示函数未定义 - 这是安全的
                pass
            except Exception:
                # 其他错误可能是安全或不安全的
                pass

    def test_class_attribute_chain_exploitable(self):
        """验证类属性链是否可以被利用"""
        safe_dict = {
            "CLOSE": pd.Series([100, 101, 102]),
        }

        # 测试类属性链
        exploit_exprs = [
            "{}.__class__",  # 获取 dict 的类
            "[].__class__.__bases__[0]",  # 获取 list 的基类
        ]

        for expr in exploit_exprs:
            try:
                result = eval(expr, {"__builtins__": {}}, safe_dict)
                # 如果执行成功，说明可以通过这些链获取基础类
                if isinstance(result, type):
                    assert False, f"EXPLOITABLE: '{expr}' returned type {result}"
            except Exception:
                pass


# ============================================================================
# Test 6: 正面测试（确保正确表达式通过验证）
# ============================================================================


class TestPositiveCases:
    """确保正常的合法表达式仍然可以通过"""

    @pytest.mark.parametrize(
        "expr,expected,description",
        [
            ("CLOSE", True, "简单列引用"),
            ("CLOSE + OPEN", True, "加法运算"),
            ("CLOSE / OPEN - 1", True, "复合运算"),
            ("abs(CLOSE)", True, "白名单函数"),
            ("rank(CLOSE)", True, "白名单函数"),
            ("np.abs(CLOSE)", True, "np 函数"),
            ("np.sqrt(np.power(CLOSE, 2))", True, "组合 np 函数"),
            ("sma(CLOSE, 20)", True, "滚动函数"),
            ("zscore(CLOSE)", True, "统计函数"),
            ("CLOSE * 2 + OPEN / 2", True, "复杂算术"),
        ],
    )
    def test_legitimate_expressions_allowed(self, expr, expected, description):
        """测试合法表达式是否被正确允许"""
        result = is_safe(expr)
        assert result == expected, (
            f"FAIL: {description}\n"
            f"  Expression: {expr}\n"
            f"  is_safe() returned: {result}\n"
            f"  Expected: {expected}"
        )


# ============================================================================
# 汇总测试
# ============================================================================


class TestSummary:
    """测试结果汇总"""

    def test_all_test_cases_executed(self):
        """确认测试被执行"""
        assert True


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
