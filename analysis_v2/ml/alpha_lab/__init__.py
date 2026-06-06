"""alpha_lab — 非 ML A+ 级因子挖掘与评估管线。

目录约定:
    data/         从 factors_all/ 加载面板
    grading/      A+ 复合评级
    mining/       多周期 GA 挖掘
    evaluation/   评估与回测包装
    pipeline.py   主流程编排
    registry.py   A+ 冠军注册表
    reporting.py  markdown 报告
    cli.py        CLI 子命令
"""

from __future__ import annotations

from analysis_v2.ml.alpha_lab.config import AlphaLabConfig, APlusCriteria

__all__ = [
    "APlusCriteria",
    "AlphaLabConfig",
]
