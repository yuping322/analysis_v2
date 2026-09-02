"""portfolio_lab 的分层守卫（ADR-0014 从 tests/test_architecture.py 迁入）。

两条规则，都是原来 T2/T3 定下的，搬包后路径改了、语义不变：

1. `portfolio_lab/portfolio/` 不得 import `strategies` / `ml`——求解器是计算原语。
2. `portfolio_lab/portfolio/constraints.py` 不得 import 求解器包——
   "可行域描述"与"怎么解"必须分开（T3 §5 判据 2）。

另加 ADR-0014 的新规则：本包的**运行时代码**不得 import
`analysis_v2.strategies`（消费因子平台可以，消费策略层不行——策略层是主链的
应用层）。测试代码不受此限，见该测试的 docstring。
"""

from __future__ import annotations

import pathlib
import re

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_PKG = _REPO_ROOT / "portfolio_lab"
_IMPORT_RE = re.compile(r"^\s*(?:from|import)\s+analysis_v2\.(\w+)")
_SOLVER_IMPORT_RE = re.compile(r"^\s*(?:from|import)\s+(cvxpy|scipy\.optimize)\b")


def _scan(directory: pathlib.Path, forbidden: tuple[str, ...]) -> list[str]:
    offenders = []
    for path in sorted(directory.rglob("*.py")):
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            m = _IMPORT_RE.match(line)
            if m and m.group(1) in forbidden:
                offenders.append(
                    f"{path.relative_to(_REPO_ROOT)}:{lineno}: {line.strip()}"
                )
    return offenders


def test_portfolio_does_not_import_strategies_or_ml():
    """原 T2 守卫：求解器是计算原语，不得依赖策略层或 ml。"""
    offenders = _scan(_PKG / "portfolio", ("strategies", "ml"))
    assert not offenders, (
        "portfolio_lab/portfolio/ must not import strategies/ml:\n"
        + "\n".join(offenders)
    )


def test_constraint_set_has_no_solver_dependency():
    """原 T3 §5 判据 2：constraints.py 描述可行域，不得 import 求解器。"""
    path = _PKG / "portfolio" / "constraints.py"
    offenders = [
        f"{path.relative_to(_REPO_ROOT)}:{lineno}: {line.strip()}"
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if _SOLVER_IMPORT_RE.match(line)
    ]
    assert not offenders, (
        "portfolio_lab/portfolio/constraints.py must not import cvxpy or "
        "scipy.optimize (T3 §5 判据 2):\n" + "\n".join(offenders)
    )


def test_portfolio_lab_runtime_does_not_import_strategies():
    """ADR-0014：本包**运行时代码**消费因子平台可以，消费策略层不行。

    `tests/` 不在此规则内——`test_portfolio_product_lines.py` 故意组合
    `PortfolioBuilder` + `strategies.risk.min_holdings.enforce_min_holdings`
    来验证 builder.py docstring 里那套两段式 min_holdings（solve 时的
    abs_stock_floor + 事后兜底），那是一条真实的集成用法。
    """
    offenders = [
        o
        for o in _scan(_PKG, ("strategies",))
        if not o.startswith("portfolio_lab/tests/")
    ]
    assert not offenders, (
        "portfolio_lab 不得 import analysis_v2.strategies（ADR-0014）:\n"
        + "\n".join(offenders)
    )
