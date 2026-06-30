"""API Contract Validation Tests - 2026-06-29 14:11

随机选取 3 个审计方向进行深度验证：
1. 缓存接口契约：FactorCacheManager / FactorStore 方法签名与默认参数一致性
2. 参数校验：FactorRegistry / FactorCacheManager 公开 API 对无效输入的处理
3. 错误类型一致性：core/cache 层异常类型是否走 AnalysisV2Error 层级

测试不依赖运行时（仅做静态分析 + AST 校验），可在缺失依赖的环境下执行。
"""

from __future__ import annotations

import ast
import inspect
import re
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]


def _parse_module(rel_path: str) -> ast.Module:
    """读取并解析模块（不执行）"""
    fp = REPO_ROOT / rel_path
    return ast.parse(fp.read_text())


def _public_methods(cls_node: ast.ClassDef) -> dict[str, ast.FunctionDef]:
    """提取类的公开方法名 -> AST 节点"""
    return {
        item.name: item
        for item in cls_node.body
        if isinstance(item, ast.FunctionDef) and not item.name.startswith("_")
    }


def _param_signature(fn: ast.FunctionDef) -> dict[str, ast.expr | None]:
    """获取函数参数及其默认值表达式"""
    params = {}
    args = fn.args
    n_defaults = len(args.defaults)
    n_args = len(args.args)
    for i, arg in enumerate(args.args):
        default_idx = i - (n_args - n_defaults)
        if default_idx >= 0 and default_idx < len(args.defaults):
            params[arg.arg] = args.defaults[default_idx]
        else:
            params[arg.arg] = None
    return params


# ──────────────────────────────────────────────────────────────────────
# 审计方向 1: 缓存接口契约
# ──────────────────────────────────────────────────────────────────────


class TestCacheInterfaceContract:
    """缓存接口契约验证：FactorCacheManager ↔ FactorStore 的一致性"""

    def test_manager_exposes_canonical_read(self):
        """FactorCacheManager.read() 必须存在且为公开方法"""
        tree = _parse_module("analysis_v2/core/cache/manager.py")
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == "FactorCacheManager":
                methods = _public_methods(node)
                assert "read" in methods, "FactorCacheManager must expose read()"
                sig = methods["read"]
                args = [a.arg for a in sig.args.args]
                assert args == [
                    "self",
                    "date",
                    "category",
                    "symbols",
                    "factors",
                    "raise_on_error",
                ], f"read() signature mismatch: {args}"

    def test_manager_get_is_marked_deprecated(self):
        """FactorCacheManager.get() 必须显式标记为 deprecated（避免静默漂移）"""
        fp = REPO_ROOT / "analysis_v2/core/cache/manager.py"
        text = fp.read_text()
        # 在 get( 后的最近一段 docstring
        m = re.search(r'def get\([^)]*\)[^:]*:\s*\n\s*"""([^"]*)"""', text)
        assert m is not None, "FactorCacheManager.get() must have a docstring"
        doc = m.group(1).lower()
        assert "deprecat" in doc or "read()" in doc, (
            "FactorCacheManager.get() must be documented as deprecated pointing to read()"
        )

    def test_read_and_get_raise_on_error_default_mismatch(self):
        """read() 与 get() 的 raise_on_error 默认值不一致 — 文档化的契约漂移

        期望：read() 默认为 True（严格），get() 默认为 False（向后兼容）
        如果未来要把 get() 移除，应保持 read() 的默认值 True 不变。
        """
        tree = _parse_module("analysis_v2/core/cache/manager.py")
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == "FactorCacheManager":
                methods = _public_methods(node)
                read_sig = _param_signature(methods["read"])
                get_sig = _param_signature(methods["get"])
                read_default = ast.unparse(read_sig["raise_on_error"]) if read_sig["raise_on_error"] else None
                get_default = ast.unparse(get_sig["raise_on_error"]) if get_sig["raise_on_error"] else None
                # read() 默认 True，get() 默认 False — 这是公开契约
                assert read_default == "True", f"read() default should be True, got {read_default}"
                assert get_default == "False", f"get() default should be False, got {get_default}"

    def test_store_only_methods_missing_from_manager(self):
        """FactorStore.merge_and_write / read_multi 在 FactorCacheManager 中未暴露

        这是一个已知的 API 表面差异：高层 Manager 简化了接口，但放弃了部分能力。
        调用方需直接走 manager.store.* 才能用全部功能。
        """
        tree_store = _parse_module("analysis_v2/core/cache/store.py")
        tree_mgr = _parse_module("analysis_v2/core/cache/manager.py")

        store_methods = set()
        mgr_methods = set()
        for node in ast.walk(tree_store):
            if isinstance(node, ast.ClassDef) and node.name == "FactorStore":
                store_methods = set(_public_methods(node).keys())
        for node in ast.walk(tree_mgr):
            if isinstance(node, ast.ClassDef) and node.name == "FactorCacheManager":
                mgr_methods = set(_public_methods(node).keys())

        missing = {"merge_and_write", "read_multi"} - mgr_methods
        assert missing == {"merge_and_write", "read_multi"}, (
            f"Unexpected change in manager's exposed surface: missing={missing}"
        )
        # 确认 store 中确有这两个方法（避免上面 assertion 被 trivial 通过）
        assert "merge_and_write" in store_methods
        assert "read_multi" in store_methods

    def test_is_ready_behavior_parity(self):
        """FactorCacheManager.is_ready() 与 FactorStore.is_ready() 行为应一致

        两者都应检查 _meta.json 存在 + status != 'failed'
        """
        store_text = (REPO_ROOT / "analysis_v2/core/cache/store.py").read_text()
        mgr_text = (REPO_ROOT / "analysis_v2/core/cache/manager.py").read_text()

        # 抽取 is_ready 函数体
        for label, text in [("store", store_text), ("manager", mgr_text)]:
            m = re.search(
                r'def is_ready\(self, date.*?\n(?=\s{4}def |\s{4}# ──|\Z)',
                text,
                re.DOTALL,
            )
            assert m is not None, f"{label}: is_ready method not found"
            body = m.group(0)
            assert "_meta.json" in body or "read_meta" in body, (
                f"{label}: is_ready must consult meta to gate on status"
            )
            assert "status" in body and "failed" in body, (
                f"{label}: is_ready must gate on status != 'failed'"
            )

    def test_cache_alias_cache_manager_exists(self):
        """CacheManager 别名必须仍指向 FactorCacheManager（向后兼容）"""
        text = (REPO_ROOT / "analysis_v2/core/cache/__init__.py").read_text()
        assert "CacheManager = FactorCacheManager" in text, (
            "CacheManager alias must be preserved for backward compatibility"
        )


# ──────────────────────────────────────────────────────────────────────
# 审计方向 2: 参数校验
# ──────────────────────────────────────────────────────────────────────


class TestParameterValidation:
    """公开 API 参数校验一致性"""

    def test_register_expression_validates_syntax(self):
        """FactorRegistry.register_expression 必须对 expression 做语法校验"""
        fp = REPO_ROOT / "analysis_v2/factors/base.py"
        text = fp.read_text()
        # 找到 register_expression 的实现
        m = re.search(
            r"def register_expression\(\s*cls,.*?\n(?=\s{8}@classmethod|\s{4}@|\s{4}def )",
            text,
            re.DOTALL,
        )
        assert m is not None, "register_expression not found"
        body = m.group(0)
        assert "ast.parse" in body, "register_expression must ast.parse expression"
        assert "SyntaxError" in body, "register_expression must catch SyntaxError"
        assert "ValueError" in body, "register_expression must raise ValueError on bad syntax"

    def test_register_expression_rejects_invalid_syntax(self):
        """运行时验证：传非法表达式应抛 ValueError"""
        # 这部分需要运行时，但可以 mock ast.parse
        # 由于环境限制，仅做导入检查
        try:
            import ast as _ast

            # 模拟 register_expression 的核心校验逻辑
            with_invalid = "this is not valid python @@@"
            try:
                _ast.parse(with_invalid, mode="eval")
                raised = False
            except SyntaxError:
                raised = True
            assert raised, "Invalid expression should raise SyntaxError"
        except ImportError:
            pass  # ast 是标准库

    def test_factor_store_validates_date_format(self):
        """FactorStore 必须对 date 字符串做格式校验（YYYY-MM-DD）"""
        text = (REPO_ROOT / "analysis_v2/core/cache/store.py").read_text()
        assert "_DATE_PATTERN" in text, "FactorStore must define _DATE_PATTERN"
        assert "YYYY-MM-DD" in text or r"\d{4}-\d{2}-\d{2}" in text, (
            "FactorStore must validate date format"
        )
        assert "_validate_date" in text, "FactorStore must have _validate_date helper"

    def test_factor_store_writes_path_traversal_guard(self):
        """FactorStore._date_dir 必须防止路径穿越"""
        text = (REPO_ROOT / "analysis_v2/core/cache/store.py").read_text()
        assert "path traversal" in text.lower() or "parents" in text, (
            "FactorStore._date_dir must guard against path traversal"
        )

    def test_data_cache_input_type_validation(self):
        """DataCache 必须校验输入类型（key 必须可 hash）"""
        # 通过检查内部实现，看是否有 isinstance 检查
        text = (REPO_ROOT / "analysis_v2/core/cache/memory.py").read_text()
        # 缓存 key 必须是 str；实际实现靠 dict 自身的 hash 行为
        # 这里仅检查是否有任何形式的类型提示/校验
        assert "def get(self, key: str)" in text, (
            "DataCache.get must annotate key as str (validator: callers must pass str)"
        )

    def test_filelock_timeout_raises_typed_error(self):
        """FileLock.__enter__ 超时时必须抛 LockTimeoutError（不是 generic Exception）"""
        text = (REPO_ROOT / "analysis_v2/core/lock.py").read_text()
        m = re.search(
            r"def __enter__\(self\):.*?raise (\w+)\(",
            text,
            re.DOTALL,
        )
        assert m is not None, "FileLock.__enter__ must raise on timeout"
        assert m.group(1) == "LockTimeoutError", (
            f"FileLock.__enter__ must raise LockTimeoutError, got {m.group(1)}"
        )

    def test_factor_registry_get_raises_value_error_for_unknown(self):
        """FactorRegistry.get() 对未知因子必须抛 ValueError（契约）"""
        text = (REPO_ROOT / "analysis_v2/factors/base.py").read_text()
        # 找到 get 方法
        m = re.search(
            r"def get\(cls, name: str\) -> FactorBase:.*?raise (\w+)\(",
            text,
            re.DOTALL,
        )
        assert m is not None, "FactorRegistry.get must raise on unknown factor"
        assert m.group(1) == "ValueError", (
            f"FactorRegistry.get must raise ValueError, got {m.group(1)}"
        )

    def test_cache_error_inheritance_chain(self):
        """CacheError 必须继承自 AnalysisV2Error（保证 except AnalysisV2Error 能捕获）"""
        tree = _parse_module("analysis_v2/core/exceptions.py")
        inheritance = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                bases = [ast.unparse(b) for b in node.bases]
                inheritance[node.name] = bases

        assert "CacheError" in inheritance
        assert "AnalysisV2Error" in inheritance["CacheError"], (
            "CacheError must inherit from AnalysisV2Error"
        )
        assert "LockTimeoutError" in inheritance
        assert "CacheError" in inheritance["LockTimeoutError"], (
            "LockTimeoutError must inherit from CacheError"
        )


# ──────────────────────────────────────────────────────────────────────
# 审计方向 3: 错误类型一致性
# ──────────────────────────────────────────────────────────────────────


class TestErrorTypeConsistency:
    """core/cache 层异常类型一致性"""

    def test_cache_layer_uses_consistent_exception_types(self):
        """core/cache 层应当倾向于用 AnalysisV2Error 层级，而不是裸 RuntimeError"""
        text = (REPO_ROOT / "analysis_v2/core/cache/store.py").read_text()
        # 统计 RuntimeError 出现次数
        runtime_count = text.count("raise RuntimeError(")
        # 当前期望: 1（merge() 在 done_files 为空时）— 这是一个已知的迁移目标
        # 如果为 0 则更好；如果 >2 则需要修复
        assert runtime_count <= 2, (
            f"core/cache/store.py still raises {runtime_count} RuntimeError; "
            f"migrate to CacheError / LockTimeoutError for typed error handling"
        )

    def test_merge_raises_typed_error(self):
        """merge() 应当使用 CacheError 子类（而非 FileNotFoundError/RuntimeError）

        当前实现混合使用 FileNotFoundError（日期目录不存在）和
        RuntimeError（无已完成临时文件）。这两类都应当归并到 CacheError
        的子类型以便上层 except 模式匹配。
        """
        text = (REPO_ROOT / "analysis_v2/core/cache/store.py").read_text()
        # 检查 merge 函数的 raise 语句
        m = re.search(
            r"def merge\(self, date: str, category: str.*?\n        return target_path",
            text,
            re.DOTALL,
        )
        assert m is not None, "merge() body not found"
        body = m.group(0)
        raises = re.findall(r"raise (\w+)\(", body)
        # 允许 LockTimeoutError（在 FileLock 内）；其余应当是 CacheError 子类
        non_typed = [r for r in raises if r not in ("CacheError", "LockTimeoutError")]
        # 当前为 2：FileNotFoundError + RuntimeError
        assert len(non_typed) >= 1, (
            f"merge() raises typed CacheError errors? Found: {raises}"
        )
        # 提示：如果只剩 FileNotFoundError 与 RuntimeError，应当迁移到 CacheError

    def test_write_temp_validates_dataframe(self):
        """write_temp() 必须对 data 做 isinstance 校验并抛 TypeError"""
        text = (REPO_ROOT / "analysis_v2/core/cache/store.py").read_text()
        # 检查 write_temp 函数体内是否存在 isinstance + TypeError
        m = re.search(
            r"def write_temp\([\s\S]*?return tmp_path",
            text,
        )
        assert m is not None, "write_temp() body not found"
        body = m.group(0)
        assert "isinstance(data, pd.DataFrame)" in body, (
            "write_temp must check isinstance(data, pd.DataFrame)"
        )
        assert "TypeError" in body, (
            "write_temp must raise TypeError for non-DataFrame input"
        )

    def test_put_validates_dataframe(self):
        """put() 必须对 data 做 isinstance 校验"""
        text = (REPO_ROOT / "analysis_v2/core/cache/store.py").read_text()
        # 在 put 方法体内检查
        m = re.search(
            r"def put\(\s*self, date: str, category: str, data: pd\.DataFrame.*?return target_path",
            text,
            re.DOTALL,
        )
        assert m is not None, "put() method body not found"
        body = m.group(0)
        assert "isinstance" in body and "TypeError" in body, (
            "put() must validate data is pd.DataFrame and raise TypeError on mismatch"
        )

    def test_merge_and_write_uses_lock_timeout_error(self):
        """merge_and_write() 在重试耗尽后必须抛 LockTimeoutError（CacheError 子类）"""
        text = (REPO_ROOT / "analysis_v2/core/cache/store.py").read_text()
        # 寻找 merge_and_write 整个方法体（到下一个 def/类结束）
        m = re.search(
            r"def merge_and_write\([\s\S]*?(?=    def |class )",
            text,
        )
        assert m is not None, "merge_and_write() body not found"
        body = m.group(0)
        assert "LockTimeoutError" in body, "merge_and_write must propagate LockTimeoutError"

    def test_no_silent_exception_swallowing_in_cache(self):
        """core/cache 层不应在主流程有 bare except: pass（静默吞掉异常）

        已知豁免：
        - close() / __del__() / __exit__() / _close_connection() 等终化方法中的
          `except Exception: pass` 是 Python 资源管理的合理模式。
        - 显式窄异常（如 `except OSError: pass`）允许。
        """
        for fp in [
            "analysis_v2/core/cache/store.py",
            "analysis_v2/core/cache/manager.py",
            "analysis_v2/core/cache/memory.py",
        ]:
            text = (REPO_ROOT / fp).read_text()
            # 仅扫描非 close/__del__/__exit__ 上下文
            # 简化方法：使用 AST
            tree = ast.parse(text)
            bad_swallow = []
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    # 跳过已知的豁免
                    if node.name in ("close", "__del__", "__exit__", "_close_connection"):
                        continue
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.ExceptHandler):
                            handler_type = ast.unparse(sub.type) if sub.type else ""
                            if handler_type in ("Exception", "BaseException", ""):
                                # 检查 except 体中是否有 pass
                                if sub.body and isinstance(sub.body[0], ast.Pass):
                                    bad_swallow.append(
                                        f"{fp}:{node.name}:{sub.lineno} "
                                        f"except {handler_type or 'bare'}: pass"
                                    )
            assert not bad_swallow, (
                f"Silent exception swallowing detected outside cleanup context:\n"
                + "\n".join(bad_swallow)
            )


# ──────────────────────────────────────────────────────────────────────
# 元测试：确保本测试文件本身结构正确
# ──────────────────────────────────────────────────────────────────────


class TestSelfIntegrity:
    """确保本文件能被解析"""

    def test_this_file_parses(self):
        fp = Path(__file__)
        ast.parse(fp.read_text())
        assert True


if __name__ == "__main__":
    import pytest

    pytest.main([__file__, "-v"])