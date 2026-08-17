"""vectorbt 可选依赖的探测与 skip 标记。

vectorbt 是 `backtesting` extra 里的可选依赖（pyproject.toml），CI 只装
`.[dev]`，所以任何真正驱动 vectorbt 引擎的测试都必须挂 `requires_vectorbt`，
否则在默认安装下必红。

放在独立模块而不是 conftest 里：tests/ 下有多个 conftest.py（含
tests/data/conftest.py），裸 `from conftest import ...` 在全量收集时会解析到
被 pytest 先插入 sys.path 的那一个，导致 ImportError。
"""

from __future__ import annotations

import pytest

try:  # pragma: no cover - 取决于安装的 extra
    import vectorbt  # noqa: F401

    VECTORBT_AVAILABLE = True
except ImportError:  # pragma: no cover
    VECTORBT_AVAILABLE = False

requires_vectorbt = pytest.mark.skipif(
    not VECTORBT_AVAILABLE,
    reason="需要可选依赖 vectorbt（pip install analysis_v2[backtesting]）",
)
