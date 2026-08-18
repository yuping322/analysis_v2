"""pytest 插件：抓"哪条用例把 FactorRegistry 改坏了并且没还原"。

用法
----
仓库根目录不在 venv 的 sys.path 上（editable 安装只暴露 `analysis_v2`），
所以要显式带上 `PYTHONPATH=.`：

    PYTHONPATH=. pytest tests/ -p tools.audit.pytest_registry_drift -q

或只跑可疑范围：

    PYTHONPATH=. pytest tests/contract tests/test_registration.py \\
        -p tools.audit.pytest_registry_drift -q

能查什么、不能查什么
--------------------
本插件查的是**用例执行期间**对注册表的改动（register / unregister / clear
之类）。它查**不到**"收集阶段 import 顺序不同导致注册结果不同"这一类——那种
情况下每条用例自己什么都没改，注册表从第一条用例开始就已经是另一个样子了。

区分办法：如果本插件报"没有用例让 FactorRegistry 偏离基线"，但换个文件组合
跑结果就变，那问题多半在 import 顺序。例如实测

    pytest tests/commercial tests/test_registration.py

必然让 `test_all_commercial_aliases_resolve` 红（`tests/commercial/*` 提早
import 了 `commercial/financial_ratios`，其中的 `@register("sales_growth")`
抢在 `style_growth.py` 的同名别名之前落地），而本插件全程报"无漂移"。

为什么需要它
------------
`FactorRegistry` 是进程级可变全局。测试之间靠它互相污染时，症状是最难查的
那一类：**单跑全过、全量跑红、红的是哪几条每次还不一样**（xdist `--dist load`
按用例分发，"谁排在污染源后面"每次都变）。子集二分对这种问题往往原理上就复现
不了——换一批文件，worker 分配整个变。

2026-08-17 用这个插件定位到两处真实问题：

1. `tests/contract/` 下 17 次无隔离的 `FactorRegistry.clear()`
   （`clear()` 是不可逆的，见 `FactorRegistry.snapshot()` 的 docstring）。
2. `sales_growth` 在产品代码里既被注册成因子（`commercial/financial_ratios.py`）
   又被声明成别名（`style_growth.py`），谁先注册谁赢。

对照基线而不是前一条用例
------------------------
早先的版本拿"前一条用例结束时的状态"当基线，对**连续**破坏会漏报：第一条用例
把注册表清空后，第二条用例的 before 已经是空的，diff 为零，不报。所以这里改成
对照**会话开始时拍的那一份基线**，任何一条用例只要让注册表偏离基线就会被记下，
不管它前面已经有多少条把它带偏了。
"""

from __future__ import annotations

import pytest

_BASELINE: tuple | None = None
_DRIFTS: list[tuple[str, str]] = []


def _snapshot() -> tuple | None:
    try:
        # 延迟 import：插件在 pytest 启动期就被加载，这里不能把
        # analysis_v2 的导入副作用提前到那时候，否则就成了被测对象的一部分。
        from analysis_v2.factors.base import FactorRegistry  # noqa: PLC0415
    except Exception:
        return None
    factors = FactorRegistry._FactorRegistry__factors
    aliases = FactorRegistry._FactorRegistry__aliases
    return (
        frozenset(factors),
        frozenset(aliases.items()),
        # 类名一起记：强实现被占位实例顶掉时名字集合不变，只有类型变
        frozenset((k, type(v).__name__) for k, v in factors.items()),
    )


def _describe(base: tuple, cur: tuple) -> str:
    parts: list[str] = []
    if base[0] != cur[0]:
        lost = sorted(base[0] - cur[0])
        gained = sorted(cur[0] - base[0])
        if lost:
            parts.append(f"丢失因子 {len(lost)} 个 例:{lost[:3]}")
        if gained:
            parts.append(f"新增因子 {len(gained)} 个 例:{gained[:3]}")
    if base[1] != cur[1]:
        b, c = dict(base[1]), dict(cur[1])
        lost = sorted(b.keys() - c.keys())
        remapped = sorted(k for k in b.keys() & c.keys() if b[k] != c[k])
        if lost:
            parts.append(f"丢失别名 {len(lost)} 个 例:{lost[:3]}")
        if remapped:
            parts.append(f"别名改指向 {len(remapped)} 个 例:{remapped[:3]}")
    if base[2] != cur[2] and not parts:
        changed = sorted(n for n, _ in cur[2] - base[2])
        parts.append(f"实现类型变化 {len(changed)} 个 例:{changed[:3]}")
    return "; ".join(parts) or "内容有变但未能归类"


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item, nextitem):  # noqa: ARG001
    global _BASELINE  # noqa: PLW0603 — 会话级基线，pytest hook 没有实例可挂
    yield
    cur = _snapshot()
    if cur is None:
        return
    if _BASELINE is None:
        # 第一条真正加载过注册表的用例之后才建立基线，避免把"惰性加载"本身
        # 记成漂移。
        if cur[0]:
            _BASELINE = cur
        return
    if cur != _BASELINE:
        _DRIFTS.append((item.nodeid, _describe(_BASELINE, cur)))


def pytest_sessionfinish(session, exitstatus):  # noqa: ARG001
    if _BASELINE is None:
        return
    if not _DRIFTS:
        print("\n[registry-drift] 没有用例让 FactorRegistry 偏离基线")
        return
    print(f"\n[registry-drift] {len(_DRIFTS)} 条用例结束时 FactorRegistry 偏离基线：")
    for nodeid, what in _DRIFTS:
        print(f"  {nodeid}\n      {what}")
    print(
        "\n提示：偏离本身不一定是 bug，但它意味着后续用例看到的注册表与单跑时"
        "不同。修法是让用例自己还原——`FactorRegistry.snapshot()` / `restore()`"
        "（见 tests/contract/conftest.py 的用法）。"
    )
