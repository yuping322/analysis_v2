"""契约测试：四个 Provider 实现类满足 `strategies/context.py` 里对应的
`@runtime_checkable` Protocol（任务文档 §6 "契约测试"）。

`isinstance(obj, Protocol)` 是结构化匹配（方法名 + 参数个数），不要求
`data/providers/` 显式继承或 import `strategies.context`——两者分属
Layer 0 / Layer 2.5，单向依赖规则不允许反向 import（CLAUDE.md）。
"""

from __future__ import annotations

from analysis_v2.data.providers import AShareStatus, AShareUniverse, IndexWeights
from analysis_v2.data.providers.industry import MultiIndustry
from analysis_v2.strategies.context import (
    BenchmarkProvider,
    IndustryProvider,
    SecurityStatusProvider,
    UniverseProvider,
)


def test_ashare_universe_satisfies_universe_provider(manager):
    assert isinstance(AShareUniverse(store=manager), UniverseProvider)


def test_ashare_status_satisfies_security_status_provider(manager):
    assert isinstance(AShareStatus(store=manager), SecurityStatusProvider)


def test_multi_industry_satisfies_industry_provider(manager):
    assert isinstance(MultiIndustry(store=manager), IndustryProvider)


def test_index_weights_satisfies_benchmark_provider(manager):
    assert isinstance(IndexWeights(store=manager), BenchmarkProvider)


def test_data_providers_do_not_import_strategies():
    """Layer 0 不得反向依赖 Layer 2.5（单向依赖规则，CLAUDE.md）。"""
    import pathlib
    import re

    providers_dir = (
        pathlib.Path(__file__).resolve().parents[3]
        / "analysis_v2"
        / "data"
        / "providers"
    )
    import_re = re.compile(
        r"^\s*(?:from|import)\s+(?:\.\.?)*(?:analysis_v2\.)?strategies\b"
    )
    offenders = []
    for path in sorted(providers_dir.glob("*.py")):
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if import_re.match(line):
                offenders.append(f"{path.name}:{lineno}: {line.strip()}")
    assert not offenders, "data/providers/ must not import strategies:\n" + "\n".join(
        offenders
    )
