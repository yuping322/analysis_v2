"""ModelBackendUnavailable 异常路径测试（T8 判据 2）。

用 monkeypatch 把 ``sys.modules["torch"]`` 钉成 None 来模拟"未装 torch"，
这样测试在 torch 已安装/未安装的环境下结论一致——不依赖当前沙箱是否真的
装了 torch。这是标准的 CPython import 机制：``sys.modules[name] is None``
会让后续 ``import name`` 直接抛 ``ImportError``。
"""

from __future__ import annotations

import sys

import pytest

from analysis_v2.core.exceptions import ModelBackendUnavailable
from analysis_v2.ml.contracts import EstimatorSpec
from analysis_v2.ml.models.factory import build_estimator


def _torch_submodule_names() -> list[str]:
    return [
        name for name in sys.modules if name == "torch" or name.startswith("torch.")
    ]


@pytest.fixture
def torch_unavailable(monkeypatch: pytest.MonkeyPatch):
    """在这个测试期间让所有 `import torch` 失败，并在结束后恢复原状。"""
    removed = {}
    for name in _torch_submodule_names():
        removed[name] = sys.modules[name]
        monkeypatch.delitem(sys.modules, name, raising=False)
    # 清掉本包内已经缓存的、依赖 torch 的子模块，确保下面的 import 重新触发
    for name in [
        "analysis_v2.ml.models.torch_backend.sequence",
        "analysis_v2.ml.models.torch_backend.trainer",
        "analysis_v2.ml.models.torch_backend._runtime",
    ]:
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setitem(sys.modules, "torch", None)
    yield
    # monkeypatch 会自动撤销 delitem/setitem，但被删掉的子模块需要手动放回
    # sys.modules，避免污染同一进程里跑的其它测试。
    for name, module in removed.items():
        sys.modules[name] = module


def test_build_estimator_gru_raises_when_torch_missing(torch_unavailable):
    spec = EstimatorSpec(kind="gru", random_seed=42)
    with pytest.raises(ModelBackendUnavailable, match="torch"):
        build_estimator(spec)


def test_build_estimator_gru_does_not_silently_fall_back(torch_unavailable):
    """未装 torch 时请求 gru，绝不能悄悄返回其他模型（如 ridge/lightgbm）。"""
    spec = EstimatorSpec(kind="gru", random_seed=42)
    try:
        model = build_estimator(spec)
    except ModelBackendUnavailable:
        return
    pytest.fail(f"expected ModelBackendUnavailable, but got a model instead: {model!r}")
