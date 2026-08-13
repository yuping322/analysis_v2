"""每个 Mixin 的 TableDef/OperationDef 契约，按领域拆成独立文件。

旧栈 abstract_data_source.py 里的 Mixin 类曾只 import 这里的 TABLES/OPERATIONS
常量（该文件已于 2026-08-13 删除）
并赋给 __tables__/__operations__，不在 Mixin 类体里内联定义，避免那个已经
很大的文件继续膨胀（docs/design/mixin_schema_unification_plan_20260730.md
「边界情况 7」）。
"""
