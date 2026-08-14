"""`require_columns` 收的是 varargs，不能传列表。

实测（2026-08-14，用真实行情重算因子时报出来的）：

    ERROR factor 'atr_6_norm' FAILED:
          Factor 'atr_6_norm' compute failed: 'list' object has no attribute 'lower'

`volatility_extended.py` 写的是 `require_columns(df, ["high","low","close"])`，
而签名是 `require_columns(df, *required: str)`——传列表时 `required` 变成
`(["high","low","close"],)`，里面唯一的元素是个 list，`col.lower()` 直接炸。

后果是这个因子**每次都抛异常、从来没产出过值**（batch 把它降级成一行 ERROR
日志 + 计入 bad_factors 继续跑，所以没人发现）。仓库里其余 100+ 处
`require_columns` 都是正确的 varargs 写法，只有这一处传了列表。

修复后实测：单 symbol 100/100 非空，样本值 0.026055（ATR/close ≈ 2.6%，
A 股正常量级）。
"""

from __future__ import annotations

import ast
import pathlib

import pandas as pd
import pytest

from analysis_v2.core.field_mapping import require_columns

_REPO = pathlib.Path(__file__).resolve().parents[2]


def test_varargs_form_works():
    df = pd.DataFrame({"high": [1.0], "low": [0.5], "close": [0.8]})
    require_columns(df, "high", "low", "close")  # 不该抛


def test_list_form_raises_attributeerror():
    """确认这不是"以后可能坏"，是当前确定会炸——锁住这条调用约定。"""
    df = pd.DataFrame({"high": [1.0], "low": [0.5], "close": [0.8]})

    with pytest.raises(AttributeError, match="lower"):
        require_columns(df, ["high", "low", "close"])  # type: ignore[arg-type]


def test_missing_column_still_reported():
    """护栏不能把正常的"缺列"报错弄丢。"""
    df = pd.DataFrame({"high": [1.0]})

    with pytest.raises(KeyError, match="close"):
        require_columns(df, "high", "close")


def test_no_source_file_passes_a_list_to_require_columns():
    """门禁：全仓库禁止再给 `require_columns` 传列表/元组字面量。

    这类错误跑测试发现不了——出事的因子没有覆盖，只有真跑批算才炸，
    而批算把它降级成一行 ERROR 继续跑。只能靠静态检查守住。
    """
    offenders: list[str] = []
    for path in _REPO.rglob("*.py"):
        rel = path.relative_to(_REPO)
        if rel.parts[0] not in {"analysis_v2", "scripts"}:
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(rel))
        except (SyntaxError, UnicodeDecodeError):
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            fname = (
                fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", None)
            )
            if fname != "require_columns":
                continue
            # 第 0 个位置参数是 df，从第 1 个起都该是字符串
            offenders.extend(
                f"{rel}:{node.lineno}"
                for arg in node.args[1:]
                if isinstance(arg, ast.List | ast.Tuple)
            )

    assert not offenders, (
        "以下位置给 require_columns 传了列表/元组，它收的是 varargs，"
        "会抛 'list' object has no attribute 'lower'：\n  "
        + "\n  ".join(offenders)
        + '\n改成 require_columns(df, "a", "b") 或 require_columns(df, *cols)。'
    )
