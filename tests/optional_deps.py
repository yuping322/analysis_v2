"""可选依赖的探测与 skip 标记。

`vectorbt`（backtesting extra）和 `TA-Lib`（talib extra）都不在默认安装里，
CI 的 lint/types job 只装 `.[dev]`。任何真正需要它们的测试都必须挂对应标记，
否则在默认安装下必红——红久了就没人看，CI 也就失去了拦回归的意义。

放在独立模块而不是 conftest 里：tests/ 下有多个 conftest.py（含
tests/data/conftest.py），裸 `from conftest import ...` 在全量收集时会解析到
被 pytest 先插入 sys.path 的那一个，导致 ImportError。
"""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

import pytest


def _installed(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):  # pragma: no cover - 取决于安装的 extra
        return False


VECTORBT_AVAILABLE = _installed("vectorbt")
TALIB_AVAILABLE = _installed("talib")

requires_vectorbt = pytest.mark.skipif(
    not VECTORBT_AVAILABLE,
    reason="需要可选依赖 vectorbt（pip install analysis_v2[backtesting]）",
)

requires_talib = pytest.mark.skipif(
    not TALIB_AVAILABLE,
    reason="需要可选依赖 TA-Lib（pip install analysis_v2[talib]，另需系统 ta-lib C 库）",
)


# launchd 布线测试里的 `zsh -n` 语法检查：launchd 本身是 macOS 专有，Linux CI
# 上既没有 zsh 也没有 launchctl。plist XML 校验部分与平台无关，仍然照常跑，
# 只有真的要调 zsh 的用例挂这个标记。
ZSH_AVAILABLE = Path("/bin/zsh").exists() or shutil.which("zsh") is not None

requires_zsh = pytest.mark.skipif(
    not ZSH_AVAILABLE,
    reason="需要 zsh（launchd 脚本语法检查，macOS 专有链路）",
)
