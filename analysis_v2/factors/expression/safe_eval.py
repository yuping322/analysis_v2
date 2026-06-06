"""Safe AST evaluator — DEPRECATED: 功能已迁移至 evaluator.py

保留此模块仅为向后兼容，新代码应直接导入 evaluator。
"""

from .evaluator import evaluate_panel_expression as eval_on_extended_panel
from .evaluator import evaluate_panel_expression as eval_on_panel
from .evaluator import is_safe

__all__ = ["eval_on_extended_panel", "eval_on_panel", "is_safe"]
