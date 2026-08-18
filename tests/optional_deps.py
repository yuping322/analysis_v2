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


# 因子缓存数据：data_cache/factors/ 下的 parquet（consolidated_v3 等）。
# scripts/make_test_data_cache.py 只生成 market_data 三张表，不生成因子缓存，
# 所以全新 clone / CI 上这批测试没有数据可读。装了真实缓存的机器照常执行。
#
# 已知的相邻问题（未修，见 D 阶段报告）：该生成器的日期窗口写死为
# `bdate_range(end="2025-12-31", periods=n_days)`，随时间推移会与测试请求的
# "近 N 天" 窗口脱节；改成延到今天需要重新验证 29 个依赖数据的测试文件。
def _has_factor_cache() -> bool:
    """是否存在这批测试真正需要的 consolidated_v3 因子面板。

    判据必须精确到 consolidated_v3，不能只看 `data_cache/factors/` 下有没有
    parquet：因子批量计算类的测试会把产物写进 `data_cache/factors/<年>/<日期>/`，
    于是"目录非空"在全量运行中途就被满足，这批测试从 skip 变成运行，再对着
    没有的 consolidated_v3 数据报一片 Empty DataFrame——判据被自己的测试副作用
    污染了。（顺带记录：测试往真实缓存目录写产物本身也是个问题，另案。）
    """
    root = Path("data_cache/factors/consolidated_v3")
    return root.is_dir() and any(root.rglob("*.parquet"))


FACTOR_CACHE_AVAILABLE = _has_factor_cache()

requires_factor_cache = pytest.mark.skipif(
    not FACTOR_CACHE_AVAILABLE,
    reason="需要 data_cache/factors/ 下的真实因子缓存数据",
)
