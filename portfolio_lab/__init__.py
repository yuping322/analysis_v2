"""portfolio_lab — 组合构建层暂存包（待迁出到独立项目）。

按 ADR-0014《项目定位收敛为「单策略研究平台」》，组合优化 / 风险模型 /
因子归因不属于本项目范围。它们不是被删除，而是整体移到这个与
``analysis_v2`` 平行的暂存包，等待迁出。

两条规则：

1. ``analysis_v2`` **不得** import 本包（由
   ``tests/test_architecture.py::test_no_portfolio_lab_import`` 强制）。
2. 本包**可以** import ``analysis_v2``——它是因子平台的消费方，
   与 ADR-0006 里 qsearch 消费 ``analysis_v2/api/`` 的关系同构。

迁出时：``git mv portfolio_lab/ <新项目>/`` + 改 import 前缀，一步完成。
"""
